"""Name table for the Vietnamese medicinal plant part of Pilot C (Viet Medi Species 2026).

Input: datasets/vn_medicinal/raw_meta/merged_species_with_gbif_metadata.csv, the species
metadata published in github.com/trientran/VietMediSpecies (branch feature/update).
For every accepted Plantae species with at least one Vietnamese name it writes:
  Latin canonical name, English vernacular name (from the CSV), the list of Vietnamese names
  (split on ';' and ','), family, genus, and Latin synonyms from the GBIF backbone
  (GET https://api.gbif.org/v1/species/<key>/synonyms, public API, cached per species).
Output: datasets/vn_medicinal/names.csv and names_summary.json. No images are touched.
"""
import csv
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import write_json, sha256  # noqa: E402

BASE = ROOT / 'datasets/vn_medicinal'
SOURCE = BASE / 'raw_meta/merged_species_with_gbif_metadata.csv'
CACHE = BASE / 'gbif_synonyms_cache'


def synonyms(key):
    path = CACHE / f'{key}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf8'))
    names, offset = [], 0
    while True:
        url = f'https://api.gbif.org/v1/species/{key}/synonyms?limit=100&offset={offset}'
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-name-table'}), timeout=30) as r:
                    page = json.loads(r.read().decode())
                break
            except Exception:  # network hiccup: back off and retry
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f'GBIF synonyms failed for {key}')
        names += [x.get('canonicalName') for x in page.get('results', []) if x.get('canonicalName')]
        if page.get('endOfRecords', True):
            break
        offset += 100
    names = sorted(set(names))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(names, ensure_ascii=False), encoding='utf8')
    time.sleep(0.15)
    return names


def main():
    rows = [r for r in csv.DictReader(SOURCE.open(encoding='utf-8'))
            if r['kingdom'] == 'Plantae' and r['taxonomicStatus'] == 'ACCEPTED' and r['vietnameseName'].strip()]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:  # fill the cache with 4 parallel requests; cached keys return at once
        for n, _ in enumerate(pool.map(synonyms, [r['speciesKey'] for r in rows]), 1):
            if n % 250 == 0:
                print(f'fetched {n}/{len(rows)}', flush=True)
    out = []
    for n, r in enumerate(rows, 1):
        vn = [x.strip() for x in re.split(r'[;,]', r['vietnameseName']) if x.strip()]
        syn = [s for s in synonyms(r['speciesKey']) if s != r['canonicalName']]
        out.append({'speciesKey': r['speciesKey'], 'latin': r['canonicalName'], 'english': r['vernacularName'].strip(),
                    'vietnamese': ' | '.join(vn), 'latin_synonyms': ' | '.join(syn),
                    'family': r['family'], 'genus': r['genus']})
        if n % 250 == 0:
            print(f'{n}/{len(rows)}', flush=True)
    with (BASE / 'names.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    write_json(BASE / 'names_summary.json', {
        'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': sha256(SOURCE), 'species': len(out),
        'with_english_name': sum(bool(r['english']) for r in out),
        'with_latin_synonyms': sum(bool(r['latin_synonyms']) for r in out),
        'mean_vietnamese_names': sum(len(r['vietnamese'].split(' | ')) for r in out) / len(out),
        'mean_latin_synonyms': sum(len(r['latin_synonyms'].split(' | ')) if r['latin_synonyms'] else 0 for r in out) / len(out),
        'families': len({r['family'] for r in out}), 'genera': len({r['genus'] for r in out})})
    print(f'wrote {len(out)} species')


if __name__ == '__main__':
    main()

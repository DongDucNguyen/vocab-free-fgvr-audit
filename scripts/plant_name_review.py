"""Review of the plant name checks (vnmed, plantnet; balanced3 and longtail), 16/12/2026.

The automatic check in scripts/vnmed_run.py is exact string matching, so its 'khac' (other) class also holds
correct names the table lacks: other synonyms, common names, spelling variants. This script:
  1. resolves every distinct (ground truth, prediction) pair in 'khac' with the public GBIF name matcher
     (GET https://api.gbif.org/v1/species/match?name=..., cached in datasets/*/gbif_match_cache.json);
  2. auto-classifies: same accepted GBIF species -> dung_dong_nghia_gbif; same genus -> dung_chi;
     resolved to another genus with confidence >= 90 -> sai_auto; otherwise -> can_duyet (needs review);
  3. writes outputs/<dataset>/name_review_pairs.csv. Pairs left as can_duyet are reviewed by Claude
     (an AI assistant, not a botanist) and the verdicts go into outputs/<dataset>/name_review_claude.csv;
  4. `summary` recomputes the per-image percentages with the reviewed categories.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import write_json  # noqa: E402

DATA = {'vnmed': ROOT / 'datasets/vn_medicinal', 'plantnet': ROOT / 'datasets/plantnet300k'}
SCENARIOS = ['balanced3', 'longtail']
CORRECT = {'dung_latin', 'dung_ten_dong_nghia_latin', 'dung_ten_anh', 'dung_ten_viet', 'dung_ten_anh_khac', 'dung_dong_nghia_gbif', 'dung_ten_thuong'}


def table(dataset):
    rows = list(csv.DictReader((DATA[dataset] / 'names.csv').open(encoding='utf-8-sig')))
    return {r['latin']: r for r in rows}


def match(name, cache):
    if name in cache:
        return cache[name]
    url = 'https://api.gbif.org/v1/species/match?kingdom=Plantae&name=' + urllib.parse.quote(name)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-name-check'}), timeout=30) as r:
                obj = json.loads(r.read().decode())
            break
        except Exception:
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f'GBIF unreachable for {name}')
    keep = {k: obj.get(k) for k in ['matchType', 'confidence', 'rank', 'status', 'canonicalName', 'usageKey',
                                     'acceptedUsageKey', 'speciesKey', 'species', 'genus', 'family']}
    cache[name] = keep
    return keep


def gt_key(row):
    return int(row.get('gbif_key') or row['speciesKey'])


def resolve(args):
    for dataset in args.datasets:
        cache_path = DATA[dataset] / 'gbif_match_cache.json'
        cache = json.loads(cache_path.read_text(encoding='utf8')) if cache_path.exists() else {}
        t = table(dataset)
        pairs = {}
        for scenario in SCENARIOS:
            for r in csv.DictReader((ROOT / f'outputs/{dataset}/{scenario}/name_check.csv').open(encoding='utf-8-sig')):
                if r['category'] == 'khac':
                    pairs.setdefault((r['latin_gt'], r['prediction']), 0)
                    pairs[(r['latin_gt'], r['prediction'])] += 1
        out = []
        for n, ((gt, pred), count) in enumerate(sorted(pairs.items()), 1):
            g, m = t[gt], match(pred, cache)
            gt_species = match(gt, cache)
            same_species = m.get('speciesKey') is not None and m.get('speciesKey') in {gt_key(g), gt_species.get('speciesKey')}
            if same_species and m.get('rank') in ('SPECIES', 'SUBSPECIES', 'VARIETY', 'FORM'):
                auto = 'dung_dong_nghia_gbif'
            elif m.get('genus') and m['genus'] == g['genus']:
                auto = 'dung_chi'
            elif m.get('matchType') in ('EXACT', 'FUZZY') and (m.get('confidence') or 0) >= 90 and m.get('genus'):
                auto = 'sai_auto'
            else:
                auto = 'can_duyet'
            out.append({'latin_gt': gt, 'english_gt': g.get('english', ''), 'genus_gt': g['genus'], 'family_gt': g['family'],
                        'prediction': pred, 'images': count, 'gbif_match': m.get('matchType'), 'gbif_confidence': m.get('confidence'),
                        'gbif_name': m.get('canonicalName'), 'gbif_species': m.get('species'), 'gbif_genus': m.get('genus'),
                        'gbif_family': m.get('family'), 'auto': auto})
            if n % 50 == 0:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf8')
                print(dataset, n, '/', len(pairs), flush=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf8')
        with (ROOT / f'outputs/{dataset}/name_review_pairs.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        counts = {}
        for r in out:
            counts[r['auto']] = counts.get(r['auto'], 0) + 1
        print(dataset, len(out), 'pairs', counts)


def summary(args):
    result = {}
    for dataset in args.datasets:
        pairs = {(r['latin_gt'], r['prediction']): r['auto'] for r in csv.DictReader(
            (ROOT / f'outputs/{dataset}/name_review_pairs.csv').open(encoding='utf-8-sig'))}
        review_path = ROOT / f'outputs/{dataset}/name_review_claude.csv'
        if review_path.exists():
            for r in csv.DictReader(review_path.open(encoding='utf-8-sig')):
                pairs[(r['latin_gt'], r['prediction'])] = r['verdict']
        result[dataset] = {}
        for scenario in SCENARIOS:
            counts, n = {}, 0
            for r in csv.DictReader((ROOT / f'outputs/{dataset}/{scenario}/name_check.csv').open(encoding='utf-8-sig')):
                cat = pairs.get((r['latin_gt'], r['prediction']), r['category']) if r['category'] == 'khac' else r['category']
                cat = 'sai' if cat == 'sai_auto' else cat
                counts[cat] = counts.get(cat, 0) + 1
                n += 1
            correct = sum(v for k, v in counts.items() if k in CORRECT)
            genus = counts.get('dung_chi', 0)
            result[dataset][scenario] = {'images': n, 'counts': counts, 'correct_pct': 100 * correct / n,
                                         'genus_only_pct': 100 * genus / n, 'unresolved': counts.get('can_duyet', 0)}
            print(dataset, scenario, f'đúng loài {100*correct/n:.1f}%, chỉ đúng chi {100*genus/n:.1f}%, còn chưa duyệt {counts.get("can_duyet", 0)}')
    write_json(ROOT / 'outputs/plant_name_review_summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['resolve', 'summary'])
    parser.add_argument('--datasets', nargs='+', choices=list(DATA), default=list(DATA))
    args = parser.parse_args()
    {'resolve': resolve, 'summary': summary}[args.stage](args)

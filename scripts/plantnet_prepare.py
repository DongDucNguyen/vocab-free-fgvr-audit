"""Pl@ntNet-300K control subset for the medicinal-plant part of Pilot C (plantnet v1).

Purpose: the same design as vnmed v1 (scripts/vnmed_prepare.py) on a plant benchmark that is
closer to what CLIP and Qwen have seen (mostly European flora from the Pl@ntNet app), to tell
"Vietnamese medicinal plants are unfamiliar" apart from "plants are hard".

Source: Hugging Face mirror mikehemberger/plantnet300K (parquet; splits equal to Zenodo v1.1:
243,916 / 31,118 / 31,112 images, 1,081 class ids). Species names come from its metadata.csv.
Stages:
  protocol  BEFORE any image is opened: eligible classes = species name used by only one class id
            (57 names are shared by 2-3 ids in the mirror's name list, so they are ambiguous),
            >= MIN_TRAIN official-train and >= MIN_TEST official-test images. Draw N_SPECIES at
            random (seed SEED). Fix per class a random train pool (<= TRAIN_CAP files) and test
            set (<= TEST_CAP files) by file name. Writes configs/plantnet_v1.json.
  names     name table for the chosen species from the public GBIF API: match (kingdom Plantae),
            accepted name, Latin synonyms of the accepted key, preferred English name and all
            English vernacular names. Writes datasets/plantnet300k/names.csv.
  extract   write only the fixed files from the parquet shards; drop files PIL cannot decode,
            duplicates inside a class and SHA256s shared by two classes; then build
              outputs/manifests/plantnet_balanced3.json  3 train images per class
              outputs/manifests/plantnet_longtail.json   round(30/sqrt(rank)) per class, min 2,
                                                         random class order (seed)
            exactly as vnmed v1. Ground-truth names are the mirror's Latin names.
Licence: Pl@ntNet-300K images are CC BY (per the dataset paper); research use, not redistributed.
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256  # noqa: E402

BASE = ROOT / 'datasets/plantnet300k'
MIRROR = BASE / 'hf_mirror/data'
IMAGES = BASE / 'images'
PROTOCOL = ROOT / 'configs/plantnet_v1.json'
CACHE = BASE / 'gbif_cache'
SEED = 20261206
N_SPECIES = 100
MIN_TRAIN, MIN_TEST = 25, 16
TRAIN_CAP, TEST_CAP = 75, 50
HEAD = 30


def metadata(split):
    return list(csv.DictReader((MIRROR / split / 'metadata.csv').open(encoding='utf8')))


def protocol(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/plantnet_v1.json deliberately to redo.')
    rows = {s: metadata(s) for s in ['train', 'test']}
    name_of, files = {}, {}
    for s, items in rows.items():
        for r in items:
            name_of[r['class']] = r['species']
            files.setdefault((r['class'], s), []).append(r['file_name'])
    ids_per_name = {}
    for c, n in name_of.items():
        ids_per_name.setdefault(n, []).append(c)
    eligible = sorted(c for c, n in name_of.items() if len(ids_per_name[n]) == 1
                      and len(files.get((c, 'train'), [])) >= MIN_TRAIN and len(files.get((c, 'test'), [])) >= MIN_TEST)
    chosen = sorted(random.Random(SEED).sample(eligible, N_SPECIES), key=lambda c: name_of[c])
    rng = random.Random(f'{SEED}:files')
    species = []
    for c in chosen:
        train = sorted(files[(c, 'train')])
        test = sorted(files[(c, 'test')])
        species.append({'speciesKey': c, 'latin': name_of[c], 'official_train': len(train), 'official_test': len(test),
                        'train_pool': sorted(rng.sample(train, min(TRAIN_CAP, len(train)))),
                        'test_files': sorted(rng.sample(test, min(TEST_CAP, len(test))))})
    genera = {}
    for s in species:
        g = s['latin'].split()[0]
        genera[g] = genera.get(g, 0) + 1
    write_json(PROTOCOL, {
        'version': 'plantnet_v1', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
        'description': __doc__.strip(), 'seed': SEED, 'n_species': N_SPECIES, 'min_train': MIN_TRAIN, 'min_test': MIN_TEST,
        'train_cap': TRAIN_CAP, 'test_cap': TEST_CAP, 'eligible_species': len(eligible),
        'ambiguous_names_excluded': sum(1 for v in ids_per_name.values() if len(v) > 1),
        'metadata_sha256': {s: sha256(MIRROR / s / 'metadata.csv') for s in ['train', 'test']},
        'species': species, 'genera_with_2plus_species': {g: n for g, n in genera.items() if n > 1}})
    print(f'{len(eligible)} eligible classes; chose {N_SPECIES}; genera with 2+ chosen species: '
          f'{sum(1 for n in genera.values() if n > 1)}')


def gbif(path):
    cache = CACHE / (hashlib.sha1(path.encode()).hexdigest() + '.json')
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf8'))
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request('https://api.gbif.org/v1/' + path,
                                                               headers={'User-Agent': 'research-name-table'}), timeout=30) as r:
                data = json.loads(r.read().decode())
            break
        except Exception:  # network hiccup: back off and retry
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f'GBIF failed: {path}')
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    return data


def paged(path):
    out, offset = [], 0
    while True:
        page = gbif(f'{path}{"&" if "?" in path else "?"}limit=300&offset={offset}')
        out += page.get('results', [])
        if page.get('endOfRecords', True):
            return out
        offset += 300


def name_row(s):
    m = gbif('species/match?' + urllib.parse.urlencode({'name': s['latin'], 'kingdom': 'Plantae'}))
    if m.get('matchType') == 'HIGHERRANK':
        # the backbone could not decide between homonyms and fell back to a genus or family: take the
        # species-rank alternative with exactly this name, or leave the names empty (never genus names)
        v = gbif('species/match?' + urllib.parse.urlencode({'name': s['latin'], 'kingdom': 'Plantae', 'verbose': 'true'}))
        alt = [a for a in v.get('alternatives', []) if a.get('rank') == 'SPECIES' and a.get('canonicalName') == s['latin']]
        alt.sort(key=lambda a: (a.get('status') != 'ACCEPTED', -a.get('confidence', 0)))
        m = dict(alt[0], matchType='ALTERNATIVE') if alt else {'matchType': 'HIGHERRANK_DROPPED', 'family': m.get('family', '')}
    key = m.get('acceptedUsageKey') or m.get('usageKey')
    row = {'speciesKey': s['speciesKey'], 'latin': s['latin'], 'english': '', 'english_all': '', 'vietnamese': '',
           'latin_synonyms': '', 'family': m.get('family', ''), 'genus': s['latin'].split()[0],
           'gbif_key': key or '', 'gbif_match': f"{m.get('matchType')}/{m.get('status')}", 'gbif_accepted': ''}
    if not key:
        return row
    info = gbif(f'species/{key}')
    accepted = info.get('canonicalName', '')
    syn = {x.get('canonicalName') for x in paged(f'species/{key}/synonyms') if x.get('canonicalName')}
    if accepted:
        syn.add(accepted)
    english = []
    for v in paged(f'species/{key}/vernacularNames'):
        n = (v.get('vernacularName') or '').strip()
        if v.get('language') == 'eng' and n and n.lower() not in {e.lower() for e in english}:
            english.append(n)
    preferred = (info.get('vernacularName') or '').strip()
    row.update({'english': preferred if preferred.lower() in {e.lower() for e in english} else (english[0] if english else ''),
                'english_all': ' | '.join(english), 'latin_synonyms': ' | '.join(sorted(syn - {s['latin']})),
                'gbif_accepted': accepted, 'family': info.get('family', row['family'])})
    return row


def names(args):
    from concurrent.futures import ThreadPoolExecutor
    species = read_json(PROTOCOL)['species']
    with ThreadPoolExecutor(4) as pool:
        out = list(pool.map(name_row, species))
    with (BASE / 'names.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    summary = {'species': len(out), 'gbif_matched': sum(bool(r['gbif_key']) for r in out),
               'name_is_gbif_synonym': sum(bool(r['gbif_accepted']) and r['gbif_accepted'] != r['latin'] for r in out),
               'with_english_name': sum(bool(r['english']) for r in out),
               'mean_english_names': sum(len(r['english_all'].split(' | ')) if r['english_all'] else 0 for r in out) / len(out),
               'with_latin_synonyms': sum(bool(r['latin_synonyms']) for r in out),
               'protocol_sha256': sha256(PROTOCOL)}
    write_json(BASE / 'names_summary.json', summary)
    print(json.dumps(summary, indent=1))


def extract(args):
    import pyarrow.parquet as pq
    from PIL import Image
    protocol = read_json(PROTOCOL)
    chosen = [s['speciesKey'] for s in protocol['species']]
    wanted = {}
    for s in protocol['species']:
        for f in s['train_pool']:
            wanted[('train', f)] = s['speciesKey']
        for f in s['test_files']:
            wanted[('test', f)] = s['speciesKey']
    rows, dropped = {k: [] for k in chosen}, {'undecodable': [], 'duplicate_in_species': [], 'shared_between_species': []}
    seen = {k: set() for k in chosen}
    found = set()
    for split in ['train', 'test']:
        for shard in sorted(glob.glob(str(MIRROR / f'{split}-*.parquet'))):
            pf = pq.ParquetFile(shard)
            for g in range(pf.num_row_groups):
                for r in pf.read_row_group(g, columns=['image']).column('image').to_pylist():
                    key = wanted.get((split, r['path']))
                    if key is None:
                        continue
                    found.add((split, r['path']))
                    data = r['bytes']
                    ident = f'{key}/{split}/{r["path"]}'
                    try:
                        with Image.open(io.BytesIO(data)) as image:
                            image.convert('RGB').load()
                    except Exception:
                        dropped['undecodable'].append(ident)
                        continue
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in seen[key]:
                        dropped['duplicate_in_species'].append(ident)
                        continue
                    seen[key].add(digest)
                    target = IMAGES / key / split / r['path']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(data)
                    rows[key].append({'path': str(target.relative_to(ROOT)).replace('\\', '/'), 'sha256': digest,
                                      'id': ident, 'split': split})
            print(f'{Path(shard).name}: {len(found)}/{len(wanted)} files found', flush=True)
    missing = sorted(f'{s}/{f}' for s, f in set(wanted) - found)
    owners = {}
    for key, items in rows.items():
        for r in items:
            owners.setdefault(r['sha256'], set()).add(key)
    shared = {h for h, k in owners.items() if len(k) > 1}
    for key in chosen:
        dropped['shared_between_species'] += [r['id'] for r in rows[key] if r['sha256'] in shared]
        rows[key] = [r for r in rows[key] if r['sha256'] not in shared]
    # a train image identical to a test image of the same class would leak: drop the train copy
    leak = []
    for key in chosen:
        test_hash = {r['sha256'] for r in rows[key] if r['split'] == 'test'}
        leak += [r['id'] for r in rows[key] if r['split'] == 'train' and r['sha256'] in test_hash]
    dropped['train_equal_to_test'] = leak
    leak = set(leak)
    class_names = [s['latin'] for s in protocol['species']]
    train, test = [], []
    for label, key in enumerate(chosen):
        for r in sorted(rows[key], key=lambda r: r['id']):
            if r['id'] in leak:
                continue
            item = {k: r[k] for k in ['path', 'sha256', 'id']}
            if r['split'] == 'train':
                train.append(dict(item, label=label, split='train', key=f'plantnet/{r["id"]}'))
            else:
                test.append(dict(item, label=label, split='test'))
    by_class = {}
    for r in train:
        by_class.setdefault(r['label'], []).append(r)
    rng = random.Random(f'{SEED}:discovery')
    balanced = sorted((r for label in sorted(by_class) for r in rng.sample(by_class[label], min(3, len(by_class[label])))),
                      key=lambda r: (r['label'], r['id']))
    order = list(range(len(chosen)))
    random.Random(f'{SEED}:order').shuffle(order)
    longtail = []
    for rank, label in enumerate(order, 1):
        n = min(len(by_class[label]), max(2, round(HEAD / math.sqrt(rank))))
        longtail += rng.sample(by_class[label], n)
    longtail.sort(key=lambda r: (r['label'], r['id']))
    test_per_class = [sum(1 for r in test if r['label'] == i) for i in range(len(chosen))]
    stats = {'images_kept': len(train) + len(test), 'train_pool': len(train), 'test': len(test), 'missing_in_parquet': len(missing),
             'dropped': {k: len(v) for k, v in dropped.items()},
             'min_train_per_class': min(len(v) for v in by_class.values()), 'min_test_per_class': min(test_per_class)}
    for scenario, discovery in [('balanced3', balanced), ('longtail', longtail)]:
        write_json(ROOT / f'outputs/manifests/plantnet_{scenario}.json', {
            'dataset': 'plantnet', 'discovery': discovery, 'test': test, 'class_names': class_names,
            'provenance': {'dataset': 'plantnet', 'source': 'plantnet300k_v1.1_hf_mirror_mikehemberger', 'scenario': scenario,
                           'discovery_images': len(discovery), 'classes_with_images': len({r['label'] for r in discovery}),
                           'test_images': len(test), 'classes': len(class_names), 'comparable_to_table1': False,
                           'protocol_sha256': sha256(PROTOCOL), 'api_calls_made': 0, **stats}})
    write_json(BASE / 'extract_report.json', dict(stats, missing=missing, dropped_files=dropped,
                                                  class_order_longtail=[class_names[i] for i in order],
                                                  test_per_class=dict(zip(class_names, test_per_class))))
    print(json.dumps(stats, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['protocol', 'names', 'extract'])
    args = parser.parse_args()
    {'protocol': protocol, 'names': names, 'extract': extract}[args.stage](args)


if __name__ == '__main__':
    main()

"""Vietnamese medicinal plants (Viet Medi Species 2026) benchmark subset for Pilot C, v1.

Stages:
  index     list the Kaggle archive (no extraction): images per GBIF speciesKey, other files.
  protocol  fix the subset BEFORE any image is opened, and write configs/vnmed_v1.json:
              eligible = Plantae, ACCEPTED, >= 1 Vietnamese name, >= MIN_IMAGES images in the
              archive; draw N_SPECIES at random (seed SEED).
  extract   extract only the chosen species; drop files PIL cannot decode, exact duplicates
            inside a species (same SHA256, keep the first by name) and any image whose SHA256
            occurs in two species (both copies); split each species 60/40 train/test (seed);
            write the manifests:
              outputs/manifests/vnmed_balanced3.json   3 train images per class (FiNDR setting)
              outputs/manifests/vnmed_longtail.json    round(30/sqrt(rank)) per class, min 2,
                                                       random class order (seed), from train
            Both use the same test set. Ground-truth names are Latin canonical names; the other
            names (Latin synonyms, English, Vietnamese) come from datasets/vn_medicinal/names.csv.
Image licences: each image keeps its GBIF publisher licence (CC0 / CC BY / CC BY-NC); images are
used for research only and are not redistributed.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import random
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256  # noqa: E402

BASE = ROOT / 'datasets/vn_medicinal'
ARCHIVE = BASE / 'kaggle/archive.zip'
IMAGES = BASE / 'images'
PROTOCOL = ROOT / 'configs/vnmed_v1.json'
SEED = 20261206
N_SPECIES = 100
MIN_IMAGES = 40
TRAIN_FRACTION = 0.6
HEAD = 30
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.webp')


def index(args):
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
    counts, other = {}, []
    for name in names:
        p = PurePosixPath(name)
        if p.suffix.lower() in IMAGE_EXT and len(p.parts) >= 2:
            counts[p.parts[-2]] = counts.get(p.parts[-2], 0) + 1
        elif not name.endswith('/'):
            other.append(name)
    write_json(BASE / 'zip_index.json', {'archive_bytes': ARCHIVE.stat().st_size, 'entries': len(names),
                                         'images': sum(counts.values()), 'species_folders': len(counts),
                                         'images_per_species': counts, 'other_files': other})
    print(f'{sum(counts.values())} images in {len(counts)} folders; other files: {other[:20]}')


def protocol(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/vnmed_v1.json deliberately to redo.')
    counts = read_json(BASE / 'zip_index.json')['images_per_species']
    names = {r['speciesKey']: r for r in csv.DictReader((BASE / 'names.csv').open(encoding='utf-8-sig'))}
    eligible = sorted(k for k, r in names.items() if counts.get(k, 0) >= MIN_IMAGES)
    chosen = sorted(random.Random(SEED).sample(eligible, N_SPECIES), key=lambda k: names[k]['latin'])
    genera = {}
    for k in chosen:
        genera[names[k]['genus']] = genera.get(names[k]['genus'], 0) + 1
    write_json(PROTOCOL, {
        'version': 'vnmed_v1', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
        'description': __doc__.strip(), 'names_csv_sha256': sha256(BASE / 'names.csv'),
        'zip_index_sha256': sha256(BASE / 'zip_index.json'), 'eligible_species': len(eligible),
        'seed': SEED, 'min_images': MIN_IMAGES, 'n_species': N_SPECIES,
        'species': [{'speciesKey': k, 'latin': names[k]['latin'], 'images_in_archive': counts[k],
                     'has_english': bool(names[k]['english'])} for k in chosen],
        'genera_with_2plus_species': {g: n for g, n in genera.items() if n > 1}})
    print(f'{len(eligible)} eligible species; chose {N_SPECIES}; genera with 2+ chosen species: '
          f'{sum(1 for n in genera.values() if n > 1)}')


def extract(args):
    from PIL import Image
    protocol = read_json(PROTOCOL)
    chosen = [s['speciesKey'] for s in protocol['species']]
    names = {r['speciesKey']: r for r in csv.DictReader((BASE / 'names.csv').open(encoding='utf-8-sig'))}
    rows, dropped = {}, {'undecodable': [], 'duplicate_in_species': [], 'shared_between_species': []}
    with zipfile.ZipFile(ARCHIVE) as z:
        members = {}
        for name in z.namelist():
            p = PurePosixPath(name)
            if p.suffix.lower() in IMAGE_EXT and len(p.parts) >= 2 and p.parts[-2] in chosen:
                members.setdefault(p.parts[-2], []).append(name)
        for key in chosen:
            seen = set()
            rows[key] = []
            for name in sorted(members.get(key, [])):
                data = z.read(name)
                digest = hashlib.sha256(data).hexdigest()
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        image.convert('RGB').load()
                except Exception:
                    dropped['undecodable'].append(name)
                    continue
                if digest in seen:
                    dropped['duplicate_in_species'].append(name)
                    continue
                seen.add(digest)
                target = IMAGES / key / PurePosixPath(name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(data)
                rows[key].append({'path': str(target.relative_to(ROOT)).replace('\\', '/'), 'sha256': digest,
                                  'id': f'{key}/{PurePosixPath(name).name}'})
    owners = {}
    for key, items in rows.items():
        for r in items:
            owners.setdefault(r['sha256'], set()).add(key)
    shared = {h for h, k in owners.items() if len(k) > 1}
    for key in chosen:
        keep = [r for r in rows[key] if r['sha256'] not in shared]
        dropped['shared_between_species'] += [r['id'] for r in rows[key] if r['sha256'] in shared]
        rows[key] = keep
    class_names = [names[k]['latin'] for k in chosen]
    rng = random.Random(f'{SEED}:split')
    train, test = [], []
    for label, key in enumerate(chosen):
        items = sorted(rows[key], key=lambda r: r['id'])
        rng.shuffle(items)
        cut = round(TRAIN_FRACTION * len(items))
        train += [dict(r, label=label, split='train', key=f'vnmed/{r["id"]}') for r in items[:cut]]
        test += [dict(r, label=label, split='test') for r in items[cut:]]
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
    stats = {'images_kept': sum(len(v) for v in rows.values()), 'train': len(train), 'test': len(test),
             'dropped': {k: len(v) for k, v in dropped.items()},
             'min_images_per_class_after_cleaning': min(len(v) for v in rows.values())}
    for scenario, discovery in [('balanced3', balanced), ('longtail', longtail)]:
        write_json(ROOT / f'outputs/manifests/vnmed_{scenario}.json', {
            'dataset': 'vnmed', 'discovery': discovery, 'test': test, 'class_names': class_names,
            'provenance': {'dataset': 'vnmed', 'source': 'viet_medi_species_2026_kaggle_v2', 'scenario': scenario,
                           'discovery_images': len(discovery), 'classes_with_images': len({r['label'] for r in discovery}),
                           'test_images': len(test), 'classes': len(class_names), 'comparable_to_table1': False,
                           'protocol_sha256': sha256(PROTOCOL), 'api_calls_made': 0, **stats}})
    write_json(BASE / 'extract_report.json', dict(stats, dropped_files=dropped, class_order_longtail=[class_names[i] for i in order],
                                                  images_per_class={class_names[i]: len(rows[k]) for i, k in enumerate(chosen)}))
    print(json.dumps(stats, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['index', 'protocol', 'extract'])
    args = parser.parse_args()
    {'index': index, 'protocol': protocol, 'extract': extract}[args.stage](args)


if __name__ == '__main__':
    main()

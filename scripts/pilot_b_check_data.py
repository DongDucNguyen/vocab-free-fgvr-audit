"""Audit the downloaded Flowers-102 and Cars-196 data against the FiNDR published discovery keys.

Writes outputs/pilot_b/data_check.json and outputs/manifests/{flowers,cars}_published.json
(discovery = the author-published images, test = official test split minus any discovery image).
No network, no model calls.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream' / 'FiNDR' / 'data'
FLOWERS = ROOT / 'datasets' / 'flowers'
CARS = ROOT / 'datasets' / 'cars' / 'cars_196'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).relative_to(ROOT)).replace('\\', '/')


def stats(name):
    tree = ast.parse((UPSTREAM / 'data_stats.py').read_text(encoding='utf8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value)['class_names']
    raise KeyError(name)


def published(folder, filename):
    return json.loads((UPSTREAM / 'guessed_classnames' / folder / filename).read_text(encoding='utf8'))


def check(cond, msg, problems):
    if not cond:
        problems.append(msg)


def flowers():
    problems = []
    names = stats('FLOWER_STATS')
    labels = loadmat(FLOWERS / 'imagelabels.mat', squeeze_me=True)['labels'].tolist()
    setid = loadmat(FLOWERS / 'setid.mat', squeeze_me=True)
    split = {}
    for key, s in [('trnid', 'train'), ('valid', 'val'), ('tstid', 'test')]:
        for i in setid[key].tolist():
            split[i] = s
    jpgs = sorted((FLOWERS / 'jpg').glob('image_*.jpg'))
    check(len(jpgs) == 8189 == len(labels) == len(split), f'flowers counts {len(jpgs)}/{len(labels)}/{len(split)}', problems)
    check(set(labels) == set(range(1, 103)), 'flowers labels not 1..102', problems)
    rows = {i: {'id': f'image_{i:05d}', 'path': rel(FLOWERS / 'jpg' / f'image_{i:05d}.jpg'),
                'label': labels[i - 1] - 1, 'split': split[i]} for i in range(1, len(labels) + 1)}
    records = published('flower102', 'flowers_qwen.json')
    discovery = []
    for key in sorted(records):
        folder, fname = key.split('/')
        i = int(re.search(r'image_(\d{5})\.jpg$', fname).group(1))
        row = dict(rows[i], key=key, sha256=sha256(ROOT / rows[i]['path']))
        check(int(folder[:3]) == row['label'], f'{key}: folder label != imagelabels {row["label"]}', problems)
        norm = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())
        check(norm(folder[4:]) == norm(names[row['label']]),
              f'{key}: folder name vs class name {names[row["label"]]}', problems)
        discovery.append(row)
    test = [r for r in rows.values() if r['split'] == 'test']
    disc_ids = {r['id'] for r in discovery}
    report = {'images': len(jpgs), 'classes': len(set(labels)),
              'split_sizes': dict(Counter(split.values())),
              'discovery_images': len(discovery),
              'discovery_per_class': sorted(set(Counter(r['label'] for r in discovery).values())),
              'discovery_split': dict(Counter(r['split'] for r in discovery)),
              'test_images_official': len(test),
              'test_images_heldout': sum(r['id'] not in disc_ids for r in test),
              'problems': problems}
    return report, {'dataset': 'flowers', 'class_names': names, 'discovery': discovery,
                    'test': [r for r in test if r['id'] not in disc_ids]}


def cars():
    problems = []
    names = stats('CAR_STATS')
    meta = [str(x) for x in loadmat(CARS / 'devkit' / 'cars_meta.mat', squeeze_me=True)['class_names'].tolist()]
    check(len(names) == len(meta) == 196, f'cars class counts {len(names)}/{len(meta)}', problems)
    mismatched = [(i, a, b) for i, (a, b) in enumerate(zip(names, meta)) if a != b]
    train = {str(a['fname']): int(a['class']) - 1 for a in
             loadmat(CARS / 'devkit' / 'cars_train_annos.mat', squeeze_me=True)['annotations']}
    test_annos = {str(a['fname']): int(a['class']) - 1 for a in
                  loadmat(CARS / 'devkit' / 'cars_test_annos_withlabels.mat', squeeze_me=True)['annotations']}
    test_files = sorted((CARS / 'cars_test').glob('*.jpg'))
    check(len(test_files) == len(test_annos) == 8041, f'cars test counts {len(test_files)}/{len(test_annos)}', problems)
    check({p.name for p in test_files} == set(test_annos), 'cars test files != annotations', problems)
    test_hash = {sha256(p): p.name for p in test_files}
    records = published('car196', 'cars_qwen.json')
    discovery = []
    disc_dir = CARS / 'images_discovery_all_3'
    on_disk = {rel(p)[len(rel(disc_dir)) + 1:] for p in disc_dir.rglob('*.jpg')}
    check(on_disk == set(records), f'cars discovery files != published keys ({len(on_disk)} vs {len(records)})', problems)
    for key in sorted(records):
        folder, fname = key.split('/')
        train_name = fname[-9:]  # ..._03975.jpg -> 03975.jpg in cars_train
        label = int(folder[:3])
        path = disc_dir / key
        h = sha256(path)
        check(train.get(train_name) == label, f'{key}: cars_train_annos class {train.get(train_name)} != folder {label}', problems)
        discovery.append({'id': train_name, 'path': rel(path), 'label': label, 'split': 'train', 'key': key,
                          'sha256': h, 'identical_test_image': test_hash.get(h)})
    test = [{'id': n, 'path': rel(CARS / 'cars_test' / n), 'label': c, 'split': 'test'} for n, c in sorted(test_annos.items())]
    leaks = [r['key'] for r in discovery if r['identical_test_image']]
    report = {'classes': len(meta), 'class_name_mismatch_vs_cars_meta': mismatched,
              'train_annotations': len(train), 'train_images_on_disk': 0,
              'test_images': len(test_files), 'test_classes': len(set(test_annos.values())),
              'discovery_images': len(discovery),
              'discovery_per_class': sorted(set(Counter(r['label'] for r in discovery).values())),
              'discovery_byte_identical_to_test': leaks,
              'note': 'authors zip has cars_test + devkit + images_discovery_all_3; cars_train images are not included',
              'problems': problems}
    held = {r['identical_test_image'] for r in discovery if r['identical_test_image']}
    return report, {'dataset': 'cars', 'class_names': names, 'discovery': discovery,
                    'test': [r for r in test if r['id'] not in held]}


def main():
    out = {}
    for name, fn in [('flowers', flowers), ('cars', cars)]:
        report, manifest = fn()
        out[name] = report
        manifest['provenance'] = {'source': 'author_published_discovery_keys', 'api_calls_made': 0,
                                  'test_images': len(manifest['test']), 'check': 'outputs/pilot_b/data_check.json'}
        path = ROOT / 'outputs' / 'manifests' / f'{name}_published.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf8')
    out['archives'] = {key: json.loads((ROOT / 'assets' / f'{key}.provenance.json').read_text(encoding='utf8'))
                       for key in ['flowers_images', 'flowers_labels', 'flowers_setid', 'cars']}
    (ROOT / 'outputs' / 'pilot_b' / 'data_check.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'problems'} | {'problems': len(v.get('problems', []))}
                      for k, v in out.items() if k != 'archives'}, indent=1, ensure_ascii=False))
    for k in ['flowers', 'cars']:
        for p in out[k]['problems'][:15]:
            print(k, 'PROBLEM', p)
    return 1 if any(out[k]['problems'] for k in ['flowers', 'cars']) else 0


if __name__ == '__main__':
    sys.exit(main())

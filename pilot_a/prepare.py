"""Reconstruct released discovery samples from official image files, audit splits."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import random

from .common import ROOT, DATASETS, COMMIT, class_names, published_path, read_json, write_json, sha256, top1, vocabulary


def source_index(dataset):
    if dataset == 'birds':
        root = ROOT / 'datasets/birds/CUB_200_2011'
        images = dict(line.split(maxsplit=1) for line in (root / 'images.txt').read_text().splitlines())
        labels = dict(line.split() for line in (root / 'image_class_labels.txt').read_text().splitlines())
        splits = dict(line.split() for line in (root / 'train_test_split.txt').read_text().splitlines())
        return [{'id': k, 'path': str((root / 'images' / v).relative_to(ROOT)).replace('\\', '/'),
                 'label': int(labels[k]) - 1, 'split': 'train' if splits[k] == '1' else 'test'} for k, v in images.items()]
    root = ROOT / 'datasets/pets'
    rows = []
    for split, filename in [('train', 'trainval.txt'), ('test', 'test.txt')]:
        for line in (root / 'annotations' / filename).read_text().splitlines():
            image, label, *_ = line.split()
            rows.append({'id': image, 'path': str((root / 'images' / (image + '.jpg')).relative_to(ROOT)).replace('\\', '/'),
                         'label': int(label) - 1, 'split': split})
    return rows


def original_filename(dataset, key):
    parent, filename = key.replace('\\', '/').rsplit('/', 1)
    if dataset == 'birds':
        prefix = parent + '_'
        if not filename.startswith(prefix):
            raise ValueError(f'Unexpected bird path: {key}')
        return filename[len(prefix):].lower()
    return re.sub(r'^\d+\.', '', filename).lower()


def prepare(dataset):
    records = read_json(published_path(dataset))
    names = class_names(dataset)
    rows = source_index(dataset)
    index = {}
    for row in rows:
        key = Path(row['path']).name.lower()
        if key in index:
            raise ValueError(f'Ambiguous image: {key}')
        index[key] = row
    discovery = []
    for key in sorted(records):
        row = dict(index[original_filename(dataset, key)])
        path = ROOT / row['path']
        if not path.is_file():
            raise FileNotFoundError(path)
        row.update(key=key, sha256=sha256(path))
        discovery.append(row)
    counts = Counter(r['label'] for r in discovery)
    if len(counts) != DATASETS[dataset][3] or set(counts.values()) != {3}:
        raise ValueError(f'Not 3 images per class: {counts}')
    if len({r['path'] for r in discovery}) != len(discovery):
        raise ValueError('Duplicate discovery image')
    test = sorted((r for r in rows if r['split'] == 'test'), key=lambda r: r['path'])
    overlap = [r['key'] for r in discovery if r['split'] == 'test']
    # Preserve evidence but refuse to proceed with a leaking benchmark.
    report = {'dataset': dataset, 'upstream_commit': COMMIT, 'published_json_sha256': sha256(published_path(dataset)),
              'discovery_images': len(discovery), 'test_images': len(test), 'classes': len(counts),
              'train_test_overlap': overlap, 'vocabulary_size': len(vocabulary(records)),
              'failed_outputs': sum(top1(r) is None for r in records.values()),
              'api_calls_made': 0, 'source': 'author_published_vlm_outputs_not_fresh_generation'}
    write_json(ROOT / f'outputs/audit/{dataset}_data.json', report)
    if overlap:
        discovery_paths = {r['path'] for r in discovery}
        heldout_test = [r for r in test if r['path'] not in discovery_paths]
        write_json(ROOT / f'outputs/manifests/{dataset}_published_holdout.json', {
            'dataset': dataset, 'discovery': discovery, 'test': heldout_test, 'class_names': names,
            'provenance': dict(report, evaluation_protocol='published_discovery_excluded_from_test',
                               test_images=len(heldout_test), comparable_to_table1=False)})
        # A fresh, train-only discovery set is required for a clean Pilot A.
        rng = random.Random(1)
        discovery = []
        for label in range(DATASETS[dataset][3]):
            candidates = sorted((r for r in rows if r['label'] == label and r['split'] == 'train'), key=lambda r: r['path'])
            for item in rng.sample(candidates, 3):
                row = dict(item)
                row.update(key=f'clean_{dataset}/{row["id"]}', sha256=sha256(ROOT / row['path']))
                discovery.append(row)
        clean_report = dict(report, source='fresh_train_only_discovery_vlm_pending', train_test_overlap=[],
                            published_overlap_count=len(overlap), vocabulary_size=None, failed_outputs=None,
                            selection='uniform_3_per_class_python_random_seed_1', comparable_to_table1=True)
    else:
        clean_report = dict(report, comparable_to_table1=True)
    manifest = {'dataset': dataset, 'discovery': discovery, 'test': test,
                'class_names': names, 'provenance': clean_report}
    write_json(ROOT / f'outputs/manifests/{dataset}.json', manifest)
    path = ROOT / f'outputs/audit/{dataset}_name_review.csv'
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['image_key', 'ground_truth', 'predicted_top1', 'auto_exact_normalized', 'human_category', 'evidence']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in discovery:
            prediction = top1(records[row['key']]) if row['key'] in records else None
            gt = names[row['label']]
            norm = lambda text: re.sub(r'[^a-z0-9]', '', text.lower())
            exact = prediction is not None and norm(prediction) == norm(gt)
            writer.writerow(dict(image_key=row['key'], ground_truth=gt, predicted_top1=prediction,
                                 auto_exact_normalized=exact, human_category='pending', evidence=''))
    print({k: (len(v) if k == 'train_test_overlap' else v) for k, v in report.items()}, flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['birds', 'pets', 'all'], default='all')
    args = parser.parse_args()
    for dataset in DATASETS if args.dataset == 'all' else [args.dataset]:
        prepare(dataset)

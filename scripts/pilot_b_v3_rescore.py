"""Pilot B, 29/11/2026: rescore CLIP / FiNDR / E-FineR / FineR with the reviewed synonym lists.

Lists: Flowers v2 (AI), v3_label (non-image verdicts only), v3 (all verdicts, names judged against
the photos); Cars v2, v3. Same protocol as pilot_b_week3_analysis.py: per test image, mean over the
10 seeds; paired bootstrap over test images (1000 reps, seed 20261124, same indices for every
list and method). Metrics per list: multi-name sACC, name acceptance (rule category dung or
dong_nghia), hierarchical score (Flowers: group/genus/full, Cars: make/model/generation/full).
Single-name sACC does not depend on the list and is reported once.

Outputs: outputs/pilot_b/v3/rescore.json, rescore.md, changed_classes.json. No network, no API.
"""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, deny_network  # noqa: E402
from pilot_b.replay import Scorer, category, ACCEPTED  # noqa: E402

B = 1000
SEED = 20261124
OUT = ROOT / 'outputs/pilot_b/v3'
METHODS = ['CLIP', 'FiNDR', 'E-FineR', 'FineR']
VERSIONS = {'flowers': ['v2', 'v3_label', 'v3'], 'cars': ['v2', 'v3']}
PAIRS = [('CLIP', 'FiNDR'), ('FiNDR', 'E-FineR'), ('FiNDR', 'FineR'), ('E-FineR', 'FineR')]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W3 = load('w3', 'scripts/pilot_b_week3_analysis.py')
FH = load('fh', 'scripts/pilot_b_flowers_hierarchy.py')


def levels(dataset, entry, pred, cat):
    if dataset == 'cars':
        return W3.car_levels(entry, pred, cat)
    return FH.flower_levels(entry, pred, cat)


def per_image(dataset, scorer, vocab, files, versions):
    """Per test image, mean over seeds of: single cosine, then for each version
    [multi cosine, accepted, level_1..level_k, hierarchical]. Also per (class, version) the
    mean acceptance, for the changed-classes report."""
    import numpy as np
    emb = scorer.encode(vocab)
    acc, labels = None, None
    for f in files:
        z = np.load(f)
        p, y = z['predictions'].astype(int), z['labels'].astype(int)
        pairs, inv = np.unique(np.stack([p, y], 1), axis=0, return_inverse=True)
        cols = []
        for pi, yi in pairs:
            row = [float(emb[pi] @ scorer.gt_emb[yi])]
            for v in versions:
                entries = scorer.lists[v]
                cat = category(dataset, entries, int(yi), vocab[pi])
                lv = levels(dataset, entries[yi], vocab[pi], cat)
                row += [float((scorer.accepted[v][yi] @ emb[pi]).max()), float(cat in ACCEPTED), *lv, sum(lv) / len(lv)]
            cols.append(row)
        values = np.array(cols)[inv.reshape(-1)]
        acc = values if acc is None else acc + values
        if labels is not None and not np.array_equal(labels, y):
            raise ValueError('test order differs between seeds')
        labels = y
    return acc / len(files), labels


def main():
    deny_network()
    import numpy as np
    from sentence_transformers import SentenceTransformer
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device='cuda', local_files_only=True)
    result = {'bootstrap_reps': B, 'seed': SEED, 'api_calls': 0, 'datasets': {}}
    changed = {}
    md = []
    fmt = lambda x: f'{x["mean"]:.2f} [{x["ci95"][0]:.1f}; {x["ci95"][1]:.1f}]'
    for dataset, versions in VERSIONS.items():
        gt = read_json(ROOT / f'outputs/manifests/{dataset}_published.json')['class_names']
        scorer = Scorer(dataset, gt, semantic, versions=tuple(versions))
        lvl = ['make', 'model', 'gen', 'full'] if dataset == 'cars' else ['group', 'genus', 'full']
        per_v = ['sACC_multi', 'name_accept'] + lvl + ['hierarchical']
        cols = ['sACC'] + [f'{c}@{v}' for v in versions for c in per_v]
        data, labels = {}, None
        for m, (vocab, files) in W3.sources(dataset).items():
            data[m], y = per_image(dataset, scorer, vocab, files, versions)
            if labels is not None and not np.array_equal(labels, y):
                raise ValueError('test order differs between methods')
            labels = y
        n = len(labels)
        idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
        ci = lambda v: {'mean': 100 * float(v.mean()), 'ci95': [100 * float(np.percentile(v[idx].mean(1), q)) for q in (2.5, 97.5)]}
        j = {c: i for i, c in enumerate(cols)}
        info = {'test_images': n, 'versions': versions,
                'metrics': {m: {c: ci(data[m][:, j[c]]) for c in cols} for m in METHODS},
                'differences': {}, 'list_effect': {}}
        for a, b in PAIRS:
            for c in cols:
                info['differences'][f'{a} - {b} | {c}'] = ci(data[a][:, j[c]] - data[b][:, j[c]])
        base = versions[0]
        for v in versions[1:]:
            for c in ['sACC_multi', 'name_accept', 'hierarchical']:
                for m in METHODS:
                    info['list_effect'][f'{m} | {c} | {v} - {base}'] = ci(data[m][:, j[f'{c}@{v}']] - data[m][:, j[f'{c}@{base}']])
                for a, b in PAIRS[:2]:
                    gap = lambda ver: data[a][:, j[f'{c}@{ver}']] - data[b][:, j[f'{c}@{ver}']]
                    info['list_effect'][f'gap ({a} - {b}) | {c} | {v} - {base}'] = ci(gap(v) - gap(base))
        # Which classes move, per method: mean acceptance per class under each list.
        ch = {}
        for m in METHODS:
            for v in versions[1:]:
                d = data[m][:, j[f'name_accept@{v}']] - data[m][:, j[f'name_accept@{base}']]
                for k in np.unique(labels[np.abs(d) > 1e-9]):
                    sel = labels == k
                    ch.setdefault(gt[k], {})[f'{m} {v}-{base}'] = round(100 * float(d[sel].mean()), 1)
        changed[dataset] = ch
        result['datasets'][dataset] = info

        md.append(f'## {dataset.capitalize()} ({n} ảnh test, trung bình 10 seed, KTC 95% bootstrap {B} lần)\n')
        md.append('| Phương pháp | sACC đơn tên | ' + ' | '.join(f'sACC đa tên {v}' for v in versions) + ' |')
        md.append('|---|---:|' + '---:|' * len(versions))
        md += [f'| {m} | {fmt(info["metrics"][m]["sACC"])} | ' + ' | '.join(fmt(info['metrics'][m][f'sACC_multi@{v}']) for v in versions) + ' |' for m in METHODS]
        md.append('\n| Phương pháp | ' + ' | '.join(f'Tỷ lệ tên đúng {v}' for v in versions) + ' | ' + ' | '.join(f'Điểm phân cấp {v}' for v in versions) + ' |')
        md.append('|---|' + '---:|' * (2 * len(versions)))
        md += [f'| {m} | ' + ' | '.join(fmt(info['metrics'][m][f'name_accept@{v}']) for v in versions) + ' | '
               + ' | '.join(fmt(info['metrics'][m][f'hierarchical@{v}']) for v in versions) + ' |' for m in METHODS]
        md.append('\n| Hiệu giữa hai phương pháp | ' + ' | '.join(f'{c} {v}' for v in versions for c in ['sACC đa tên', 'tên đúng', 'phân cấp']) + ' |')
        md.append('|---|' + '---:|' * (3 * len(versions)))
        for a, b in PAIRS:
            md.append(f'| {a} − {b} | ' + ' | '.join(fmt(info['differences'][f'{a} - {b} | {c}@{v}'])
                                                     for v in versions for c in ['sACC_multi', 'name_accept', 'hierarchical']) + ' |')
        md.append(f'\n| Ảnh hưởng của danh sách (so với {base}) | Giá trị | KTC 95% |\n|---|---:|---:|')
        md += [f'| {k} | {v["mean"]:.2f} | [{v["ci95"][0]:.2f}; {v["ci95"][1]:.2f}] |' for k, v in info['list_effect'].items()]
        md.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'rescore.json', result)
    write_json(OUT / 'changed_classes.json', changed)
    (OUT / 'rescore.md').write_text('\n'.join(md) + '\n', encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

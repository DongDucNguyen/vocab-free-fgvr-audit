"""Pilot B week 3: paired bootstrap over test images for CLIP / FiNDR / E-FineR / FineR on
Flowers and Cars, and a structured (hierarchical) Cars metric.

Per image, each score is averaged over the 10 seeds of a method; bootstrap resamples test
images (same indices for all methods, so differences are paired). Synonym list v2.

Cars hierarchical score per prediction (0..1, mean of four nested levels):
  brand   predicted make is the GT make (or the rule matched the model line / a rebadge twin)
  model   rule category != 'sai' (right model line)
  gen     model and category != 'sai_doi' (no year outside the GT generation)
  full    category in {dung, dong_nghia} (same car, same generation, compatible body)

Outputs: outputs/pilot_b/week3/analysis.json, tables.md. No network, no API.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, deny_network  # noqa: E402
from pilot_b.matching import cnorm  # noqa: E402
from pilot_b.replay import Scorer, category, ACCEPTED  # noqa: E402

B = 1000
SEED = 20261124
OUT = ROOT / 'outputs/pilot_b/week3'
METHODS = ['CLIP', 'FiNDR', 'E-FineR', 'FineR']
TWO_WORD = ('am general', 'aston martin', 'land rover', 'rolls royce')


def sources(dataset):
    r = ROOT / 'outputs/pilot_b'
    return {'CLIP': (read_json(ROOT / f'outputs/manifests/{dataset}_published.json')['class_names'],
                     [r / f'replay/{dataset}/predictions_clip_gt.npz']),
            'FiNDR': (read_json(r / f'replay/{dataset}/vocabulary.json')['candidates'],
                      [r / f'replay/{dataset}/predictions_{s:02d}.npz' for s in range(1, 11)]),
            'E-FineR': (read_json(r / f'replay_efiner/{dataset}/vocabulary.json')['candidates'],
                        [r / f'replay_efiner/{dataset}/predictions_{s:02d}.npz' for s in range(1, 11)]),
            'FineR': (read_json(r / f'replay_finer/{dataset}/vocabulary.json')['candidates'],
                      [r / f'replay_finer/{dataset}/predictions_{s:02d}.npz' for s in range(1, 11)])}


def brand(name):
    text = cnorm(name)
    for b in TWO_WORD:
        if text.startswith(b + ' '):
            return b
    return text.split()[0]


def car_levels(entry, pred, cat):
    model = cat != 'sai'
    make = model or brand(pred) == brand(entry['class'])
    gen = model and cat != 'sai_doi'
    full = cat in ACCEPTED
    return [float(make), float(model), float(gen), float(full)]


def per_image(dataset, scorer, vocab, files):
    """Mean over seeds of per-image single cosine, multi cosine (v2), acceptance (v2) and,
    for Cars, the four hierarchical levels."""
    import numpy as np
    emb = scorer.encode(vocab)
    entries = scorer.lists['v2']
    acc = None
    for f in files:
        z = np.load(f)
        p, y = z['predictions'].astype(int), z['labels'].astype(int)
        pairs, inv = np.unique(np.stack([p, y], 1), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cols = []
        for pi, yi in pairs:
            cat = category(dataset, entries, int(yi), vocab[pi])
            row = [float(emb[pi] @ scorer.gt_emb[yi]), float((scorer.accepted['v2'][yi] @ emb[pi]).max()), float(cat in ACCEPTED)]
            if dataset == 'cars':
                row += car_levels(entries[yi], vocab[pi], cat)
            cols.append(row)
        values = np.array(cols)[inv]
        acc = values if acc is None else acc + values
        labels = y
    return acc / len(files), labels


def main():
    deny_network()
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from pilot_a.metrics import clustering_accuracy  # noqa: F401  (cACC is reported by the replays)
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device='cuda', local_files_only=True)
    rng = np.random.default_rng(SEED)
    result, md = {'bootstrap_reps': B, 'seed': SEED, 'synonyms': 'v2', 'api_calls': 0, 'datasets': {}}, []
    for dataset in ['flowers', 'cars']:
        gt = read_json(ROOT / f'outputs/manifests/{dataset}_published.json')['class_names']
        scorer = Scorer(dataset, gt, semantic, versions=('v2',))
        cols = ['sACC', 'sACC_multi', 'name_accept'] + (['brand', 'model', 'gen', 'full'] if dataset == 'cars' else [])
        data, labels = {}, None
        for m, (vocab, files) in sources(dataset).items():
            data[m], y = per_image(dataset, scorer, vocab, files)
            if labels is not None and not np.array_equal(labels, y):
                raise ValueError('test order differs between methods')
            labels = y
        if dataset == 'cars':
            for m in METHODS:
                data[m] = np.column_stack([data[m], data[m][:, 3:7].mean(1)])
            cols.append('hierarchical')
        n = len(labels)
        idx = rng.integers(0, n, size=(B, n))
        def ci(vec):
            boots = vec[idx].mean(1)
            return {'mean': 100 * float(vec.mean()), 'ci95': [100 * float(np.percentile(boots, 2.5)), 100 * float(np.percentile(boots, 97.5))]}
        info = {'test_images': n, 'metrics': {m: {c: ci(data[m][:, j]) for j, c in enumerate(cols)} for m in METHODS}, 'differences': {}}
        pairs = [('CLIP', 'FiNDR'), ('FiNDR', 'E-FineR'), ('FiNDR', 'FineR'), ('E-FineR', 'FineR')]
        for a, b in pairs:
            for j, c in enumerate(cols):
                info['differences'][f'{a} - {b} | {c}'] = ci(data[a][:, j] - data[b][:, j])
        # Does the CLIP-FiNDR gap shrink when synonyms are accepted? (paired, per image)
        for a, b in pairs:
            d_single = data[a][:, 0] - data[b][:, 0]
            d_multi = data[a][:, 1] - data[b][:, 1]
            info['differences'][f'gap change ({a} - {b}): single - multi'] = ci(d_single - d_multi)
        result['datasets'][dataset] = info
        md.append(f'### {dataset.capitalize()} ({n} ảnh test, trung bình 10 seed, KTC 95% bootstrap {B} lần)\n')
        md.append('| Phương pháp | ' + ' | '.join(cols) + ' |\n|---|' + '---:|' * len(cols))
        for m in METHODS:
            md.append(f'| {m} | ' + ' | '.join(f'{info["metrics"][m][c]["mean"]:.2f} [{info["metrics"][m][c]["ci95"][0]:.1f}; {info["metrics"][m][c]["ci95"][1]:.1f}]' for c in cols) + ' |')
        md.append('\n| Hiệu | Giá trị | KTC 95% |\n|---|---:|---:|')
        for k, v in info['differences'].items():
            md.append(f'| {k} | {v["mean"]:.2f} | [{v["ci95"][0]:.2f}; {v["ci95"][1]:.2f}] |')
        md.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'analysis.json', result)
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

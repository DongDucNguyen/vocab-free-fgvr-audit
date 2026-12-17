"""Pilot C (offline): how much cACC does FiNDR lose because one class is split over several
synonymous names? Post-hoc merge of the predicted names on the saved replay predictions
(10 seeds), then cACC again. No network, no API, no re-run of CLIP.

  string   merge names equal after lower-casing / punctuation / plural normalisation (fkey)
  oracle   merge names that the synonym rules (list v2) accept for exactly one and the same GT
           class. Uses the labels' class lists -> an UPPER BOUND, not a method (Flowers, Cars)
  sbert@t  average-linkage clustering of the predicted names on all-mpnet-base-v2 cosine,
           cut at similarity t. Label-free; reported as a full sweep, no t is tuned on test

Outputs: outputs/pilot_c/merge_headroom.json and merge_headroom.md
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, deny_network, published_path, vocabulary  # noqa: E402
from pilot_a.metrics import clustering_accuracy  # noqa: E402
from pilot_b.matching import fkey  # noqa: E402
from pilot_b.replay import synonym_entries, category, ACCEPTED  # noqa: E402

OUT = ROOT / 'outputs/pilot_c'
THRESHOLDS = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6]


def sources(dataset):
    if dataset == 'pets':
        return vocabulary(read_json(published_path('pets'))), [ROOT / f'outputs/results/pets/published/predictions_{s:02d}.npz' for s in range(1, 11)]
    return (read_json(ROOT / f'outputs/pilot_b/replay/{dataset}/vocabulary.json')['candidates'],
            [ROOT / f'outputs/pilot_b/replay/{dataset}/predictions_{s:02d}.npz' for s in range(1, 11)])


def main():
    deny_network()
    import numpy as np
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist
    from sentence_transformers import SentenceTransformer
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device='cuda', local_files_only=True)
    result, md = {'api_calls': 0, 'thresholds': THRESHOLDS, 'datasets': {}}, []
    for ds in ['flowers', 'cars', 'pets']:
        vocab, files = sources(ds)
        runs = [np.load(f) for f in files]
        used = sorted(set(np.concatenate([r['predictions'] for r in runs]).tolist()))
        maps = {'none': {i: i for i in used}, 'string': {i: fkey(vocab[i]) for i in used}}
        if ds != 'pets':
            entries = synonym_entries(ds, 'v2')
            owner = {}
            for i in used:
                hits = [c for c in range(len(entries)) if category(ds, entries, c, vocab[i]) in ACCEPTED]
                owner[i] = ('class', hits[0]) if len(hits) == 1 else ('name', i)
            maps['oracle'] = owner
        emb = semantic.encode([vocab[i] for i in used], normalize_embeddings=True, convert_to_numpy=True)
        tree = linkage(pdist(emb, 'cosine'), 'average')
        for t in THRESHOLDS:
            ids = fcluster(tree, 1 - t, 'distance')
            maps[f'sbert@{t}'] = dict(zip(used, ids.tolist()))
        info = {'names_used': len(used)}
        for key, mapping in maps.items():
            accs = []
            for r in runs:
                keys = [mapping[i] for i in r['predictions'].tolist()]
                _, merged = np.unique(np.array([str(k) for k in keys]), return_inverse=True)
                accs.append(100 * clustering_accuracy(merged, r['labels']))
            info[key] = {'cACC_mean': float(np.mean(accs)), 'cACC_std': float(np.std(accs, ddof=1)),
                         'groups': len({str(v) for v in mapping.values()})}
        result['datasets'][ds] = info
        md.append(f'### {ds.capitalize()} ({len(used)} tên được dự đoán ít nhất một lần, 10 seed)\n')
        md.append('| Cách hợp nhất | Số nhóm tên | cACC | Thay đổi so với không hợp nhất |')
        md.append('|---|---:|---:|---:|')
        base = info['none']['cACC_mean']
        for key in maps:
            md.append(f'| {key} | {info[key]["groups"]} | {info[key]["cACC_mean"]:.2f} ± {info[key]["cACC_std"]:.2f} | {info[key]["cACC_mean"] - base:+.2f} |')
        md.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'merge_headroom.json', result)
    (OUT / 'merge_headroom.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

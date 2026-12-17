"""Unified scoring of every cell of the project with every post-hoc method (17/12/2026).

Reads the study cache (scripts/study_cells.py cache) and writes outputs/study/scores_<backbone>.json:
per cell, per method, cACC / sACC / NMI (mean, sample std and per-seed values). B/16: 10 augmentation seeds;
L/14: 3 seeds. Labels are used only to score.

Methods (names from FiNDR's LMM step in every case; "merge" = v2 lexical rule + one text-only LLM call):
  v1          FiNDR as published (unnormalised prototypes)
  v3          + merge + L2-normalised prototypes
  v4          v3 + anchored refinement, anchor 0.5
  v5          v3 + anchored refinement, anchor 0.7
  v5_nomerge  v5 without the merge
  v6          v3 + zero-shot TransCLIP (published defaults)  <- pre-registered method of configs/pilot_c_v6.json
  v6_nomerge  v6 without the merge
  v6_guard    POST-HOC (added after the pets/balanced_fresh_run1 collapse, not pre-registered): v6 with LLM merge
              groups of more than GUARD names ignored (largest group in the 33 other merge calls: 7 names)
  kmeans      spherical k-means on the test images, K = number of v3 prototypes (no names; sACC undefined)
Cells without an LLM merge call use the lexical rule only for v3/v4/v5/v6 (flagged merge_available = false).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import normalized_mutual_info_score  # noqa: E402
from pilot_a.common import read_json  # noqa: E402
from pilot_a.metrics import clustering_accuracy, semantic_score  # noqa: E402
from scripts.study_methods import refine, kmeans, transclip  # noqa: E402
from scripts.study_cells import registry, CACHE  # noqa: E402

METHODS = ['v1', 'v3', 'v4', 'v5', 'v5_nomerge', 'v6', 'v6_nomerge', 'v6_guard', 'kmeans']
GUARD = 8


def main(backbone, only=None):
    from scripts.pilot_c_v2 import semantic_model
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = 'cuda'
    sem = semantic_model(dev)
    target = ROOT / f'outputs/study/scores_{backbone}.json'
    out = json.loads(target.read_text()) if target.exists() else {}
    cells = registry()
    for name, cell in cells.items():
        if (only and not any(s in name for s in only)) or (name in out and not only):
            continue
        path = CACHE / backbone / (name.replace('/', '__') + '.pt')
        if not path.exists():
            print(name, 'no cache'); continue
        it = torch.load(path, weights_only=False)
        X = F.normalize(it['X'].to(dev).float(), dim=1)
        y = it['labels'].numpy()
        gt = read_json(cell['manifest'])['class_names']
        pred_sem = sem.encode(it['names'], normalize_embeddings=True, convert_to_numpy=True)
        gt_sem = sem.encode(gt, normalize_embeddings=True, convert_to_numpy=True)
        merged = 'llm' if it['merge_available'] else 'lexical'
        guard_key = merged
        if it['merge_available']:
            groups = read_json(cell['merge'])['groups']
            kept = [g for g in groups if len(g) <= GUARD]
            if len(kept) < len(groups):
                if kept:
                    raise NotImplementedError('partial guard: rebuild the cache with the kept groups')
                guard_key = 'lexical'
        runs = {m: [] for m in METHODS}

        def record(method, pred, names_known=True):
            runs[method].append({'cACC': 100 * clustering_accuracy(pred, y), 'NMI': 100 * normalized_mutual_info_score(y, pred),
                                 'sACC': 100 * semantic_score(pred, y, pred_sem, gt_sem) if names_known else None})

        for seed, maps in sorted(it['seeds'].items()):
            clf, sel = maps['none']
            record('v1', sel[(X.to(clf.dtype) @ clf.to(dev).T).argmax(1).cpu()].numpy())
            for suffix, key in [('', merged), ('_nomerge', 'none')]:
                clf, sel = maps[key]
                C0 = F.normalize(clf.to(dev).float(), dim=1)
                if suffix == '':
                    record('v3', sel[(X @ C0.T).argmax(1).cpu()].numpy())
                    record('v4', sel[(X @ refine(X, C0, 0.5).T).argmax(1).cpu()].numpy())
                    record('kmeans', kmeans(X, len(C0), seed=seed).cpu().numpy(), names_known=False)
                record('v5' + suffix, sel[(X @ refine(X, C0, 0.7).T).argmax(1).cpu()].numpy())
                p6 = sel[transclip(X, C0).cpu()].numpy()
                record('v6' + suffix, p6)
                if suffix == '' and guard_key == merged:
                    runs['v6_guard'].append(dict(runs['v6'][-1]))
            if guard_key != merged:
                clf, sel = maps[guard_key]
                record('v6_guard', sel[transclip(X, F.normalize(clf.to(dev).float(), dim=1)).cpu()].numpy())
        summary = {}
        for m, rs in runs.items():
            summary[m] = {}
            for k in ['cACC', 'sACC', 'NMI']:
                vals = [r[k] for r in rs if r[k] is not None]
                if vals:
                    summary[m][k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                     'runs': [round(v, 4) for v in vals]}
        out[name] = {'group': cell['group'], 'dataset': cell['dataset'], 'merge_available': it['merge_available'],
                     'test_images': int(len(y)), 'classes': int(len(np.unique(y))), 'candidate_names': len(it['names']),
                     'seeds': len(it['seeds']), 'methods': summary}
        s = summary
        print(f"{name:36s} {cell['group']:10s} v1 {s['v1']['cACC']['mean']:6.2f} | v3 {s['v3']['cACC']['mean'] - s['v1']['cACC']['mean']:+6.2f} "
              f"v4 {s['v4']['cACC']['mean'] - s['v1']['cACC']['mean']:+6.2f} v5 {s['v5']['cACC']['mean'] - s['v1']['cACC']['mean']:+6.2f} "
              f"v6 {s['v6']['cACC']['mean'] - s['v1']['cACC']['mean']:+6.2f} km {s['kmeans']['cACC']['mean'] - s['v1']['cACC']['mean']:+6.2f}", flush=True)
        target.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--backbone', choices=['B16', 'L14'], default='B16')
    p.add_argument('--cells', nargs='*', help='re-score cells whose name contains any of these')
    a = p.parse_args()
    main(a.backbone, a.cells)

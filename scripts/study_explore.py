"""Exploration on all cached cells (development only): anchor sweep, baselines and label-free signals (17/12/2026).

Writes outputs/study/explore_<backbone>.json. Labels are used only to score.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import normalized_mutual_info_score as nmi  # noqa: E402
from pilot_a.metrics import clustering_accuracy  # noqa: E402
from scripts.study_methods import refine, kmeans, transclip  # noqa: E402

BACKBONE = sys.argv[1] if len(sys.argv) > 1 else 'B16'
SEEDS = [1, 2, 3]
ANCHORS = [0.0, 0.3, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]
dev = 'cuda'
out = {}
for path in sorted((ROOT / 'outputs/study/cache' / BACKBONE).glob('*.pt')):
    it = torch.load(path, weights_only=False)
    name = path.stem.replace('__', '/')
    X = F.normalize(it['X'].to(dev).float(), dim=1)
    y = it['labels'].numpy()
    K_true = len(np.unique(y))
    acc = lambda pred: 100 * clustering_accuracy(pred, y)
    res, sig = {}, {}
    merges = ['none', 'llm'] if it['merge_available'] else ['none']
    for seed in SEEDS:
        if seed not in it['seeds']:
            continue
        clf, sel = it['seeds'][seed]['none']
        res.setdefault('v1', []).append(acc(sel[(X.to(clf.dtype) @ clf.to(dev).T).argmax(1).cpu()].numpy()))
        for mg in merges:
            clf, sel = it['seeds'][seed][mg]
            C0 = F.normalize(clf.to(dev).float(), dim=1)
            p3 = (X @ C0.T).argmax(1)
            res.setdefault(f'v3|{mg}', []).append(acc(sel[p3.cpu()].numpy()))
            for a in ANCHORS:
                C = refine(X, C0, a)
                res.setdefault(f'a{a}|{mg}', []).append(acc(sel[(X @ C.T).argmax(1).cpu()].numpy()))
            res.setdefault(f'transclip|{mg}', []).append(acc(sel[transclip(X, C0).cpu()].numpy()))
            if seed == SEEDS[0]:
                # label-free signals
                P = torch.softmax(100 * X @ C0.T, 1)
                km = kmeans(X, len(C0), seed=0).cpu().numpy()
                C5 = refine(X, C0, 0.5)
                sig[mg] = {'text_conf': float(P.max(1).values.mean()),
                           'text_entropy': float((-(P * P.clamp_min(1e-12).log()).sum(1)).mean() / np.log(len(C0))),
                           'nmi_kmeans_v3': float(nmi(km, p3.cpu().numpy())),
                           'changed_a05': float(((X @ C5.T).argmax(1) != p3).float().mean()),
                           'cos_drift_a0': float((refine(X, C0, 0.0) * C0).sum(1).mean()),
                           'n_protos': len(C0)}
                res.setdefault(f'kmeans_K|{mg}', []).append(acc(km))
        if seed == SEEDS[0]:
            res.setdefault('kmeans_true_K', []).append(acc(kmeans(X, K_true, seed=0).cpu().numpy()))
    out[name] = {'group': it['group'], 'dataset': it['dataset'], 'merge_available': it['merge_available'],
                 'acc': {k: float(np.mean(v)) for k, v in res.items()}, 'signals': sig}
    a = out[name]['acc']
    print(f"{name:38s} v1 {a['v1']:.2f} v3 {a['v3|none']:+.2f} a.5 {a['a0.5|none'] - a['v1']:+.2f} a.7 {a['a0.7|none'] - a['v1']:+.2f} "
          f"TC {a['transclip|none'] - a['v1']:+.2f} kmK {a['kmeans_K|none'] - a['v1']:+.2f} kmT {a['kmeans_true_K'] - a['v1']:+.2f} "
          f"conf {sig['none']['text_conf']:.2f} nmi {sig['none']['nmi_kmeans_v3']:.2f}", flush=True)
(ROOT / f'outputs/study/explore_{BACKBONE}.json').write_text(json.dumps(out, indent=1))

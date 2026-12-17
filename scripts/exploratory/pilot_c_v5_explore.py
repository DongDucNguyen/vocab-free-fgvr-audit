"""Try label-free post-hoc variants on cached cells. Gains vs FiNDR v1 (mean over 10 seeds)."""
import sys, json
from pathlib import Path
sys.path.insert(0, 'C:/Users/Admin/Desktop/Nexus')
import numpy as np
import torch
import torch.nn.functional as F
from pilot_a.metrics import clustering_accuracy

dev = 'cuda'
CELLS = sorted(Path(sys.argv[1]).glob('*.pt'))
SEEDS = range(1, 11) if '--all' in sys.argv else range(1, 4)


def refine(X, C0, steps=10, anchor=0.5, tau=None, conf=None, soft=None):
    C = C0
    for _ in range(steps):
        S = X @ C.T
        if soft is not None:
            W = torch.softmax(S / soft, 1)
            M = F.normalize(W.T @ X, dim=1)
            n = W.sum(0)
        else:
            a = S.argmax(1)
            W = F.one_hot(a, len(C0)).float()
            if conf is not None:  # keep only images whose margin is in the top `conf` fraction of their cluster
                top2 = S.topk(2, 1).values
                margin = top2[:, 0] - top2[:, 1]
                keep = torch.zeros_like(margin, dtype=torch.bool)
                for j in a.unique():
                    idx = (a == j).nonzero().squeeze(1)
                    k = max(1, int(round(conf * len(idx))))
                    keep[idx[margin[idx].topk(k).indices]] = True
                W = W * keep[:, None]
            n = W.sum(0)
            M = F.normalize(W.T @ X, dim=1)
        if tau is not None:  # per-row shrinkage: weight of the image mean grows with cluster size
            lam = (n / (n + tau))[:, None]
        else:
            lam = torch.full((len(C0), 1), 1 - anchor, device=X.device)
        lam = torch.where(n[:, None] > 0, lam, torch.zeros_like(lam))
        C = F.normalize((1 - lam) * C0 + lam * M, dim=1)
    return C


VARIANTS = {
    'v3': lambda X, C0: C0,
    'v4': lambda X, C0: refine(X, C0),
    'a0.7': lambda X, C0: refine(X, C0, anchor=0.7),
    'a0.8': lambda X, C0: refine(X, C0, anchor=0.8),
    'tau5': lambda X, C0: refine(X, C0, tau=5),
    'tau20': lambda X, C0: refine(X, C0, tau=20),
    'tau50': lambda X, C0: refine(X, C0, tau=50),
    'conf0.5': lambda X, C0: refine(X, C0, conf=0.5),
    'conf0.3': lambda X, C0: refine(X, C0, conf=0.3),
    'soft0.01': lambda X, C0: refine(X, C0, soft=0.01),
    'soft0.02': lambda X, C0: refine(X, C0, soft=0.02),
}
if len(sys.argv) > 2 and sys.argv[2] not in ('--all',):
    keep = sys.argv[2].split(',')
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in keep}
MERGES = ['False', 'lex', 'True']

table = {}
for path in CELLS:
    item = torch.load(path, weights_only=False)
    X = item['X'].to(dev).float()
    labels = item['labels'].numpy()
    row = {}
    for seed in SEEDS:
        clf, sel = item['seeds'][seed]['False']
        p1 = sel[(X.to(clf.dtype) @ clf.to(dev).T).argmax(1).cpu()].numpy()
        row.setdefault('v1', []).append(100 * clustering_accuracy(p1, labels))
        for mg in MERGES:
            clf, sel = item['seeds'][seed][mg]
            C0 = F.normalize(clf.to(dev).float(), dim=1)
            for name, fn in VARIANTS.items():
                C = fn(X, C0)
                pred = sel[(X @ C.T).argmax(1).cpu()].numpy()
                row.setdefault(f'{name}|{mg}', []).append(100 * clustering_accuracy(pred, labels))
    base = np.mean(row['v1'])
    table[path.stem] = {k: float(np.mean(v) - base) for k, v in row.items() if k != 'v1'} | {'v1': float(base)}
    print(path.stem, f"v1 {base:.2f}", flush=True)

keys = [k for k in next(iter(table.values())) if k != 'v1']
print('\n%-36s' % 'variant|merge', ' '.join('%7s' % c.replace('fresh_', 'F:').replace('dev_', 'D:').replace('v4x_', 'X:')[:7] for c in table), '   mean    min')
for k in keys:
    vals = [table[c][k] for c in table]
    print('%-36s' % k, ' '.join('%+7.2f' % v for v in vals), '%+7.2f %+7.2f' % (np.mean(vals), np.min(vals)))
print('cells:', list(table))
Path(sys.argv[1]).parent.joinpath('explore_out.json').write_text(json.dumps(table, indent=1))

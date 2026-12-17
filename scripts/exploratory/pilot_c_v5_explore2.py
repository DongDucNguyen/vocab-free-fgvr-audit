import sys, json
from pathlib import Path
sys.path.insert(0, 'C:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch, torch.nn.functional as F
from pilot_a.metrics import clustering_accuracy
from explore_v5 import refine
dev='cuda'
def trust(X, C0, max_change):
    # largest anchor-weight (1-anchor) on a grid such that <= max_change of test predictions move vs v3
    a0 = (X @ C0.T).argmax(1)
    best = C0
    for w in [0.1, 0.2, 0.3, 0.4, 0.5]:
        C = refine(X, C0, anchor=1-w)
        if ((X @ C.T).argmax(1) != a0).float().mean() > max_change: break
        best = C
    return best
def ens(X, C0, anchor=0.5):
    C = refine(X, C0, anchor=anchor); return F.normalize(C + C0, dim=1)
V = {'a0.6': lambda X,C0: refine(X,C0,anchor=0.6), 'a0.65': lambda X,C0: refine(X,C0,anchor=0.65),
     'a0.7': lambda X,C0: refine(X,C0,anchor=0.7), 'ens0.5': ens,
     'trust0.10': lambda X,C0: trust(X,C0,0.10), 'trust0.15': lambda X,C0: trust(X,C0,0.15), 'trust0.20': lambda X,C0: trust(X,C0,0.20)}
out = {}
for path in sorted(Path(sys.argv[1]).glob('*.pt')):
    item = torch.load(path, weights_only=False); X = item['X'].to(dev).float(); y = item['labels'].numpy()
    row = {}; diag = []
    for seed in range(1, 11):
        clf, sel = item['seeds'][seed]['False']
        row.setdefault('v1', []).append(100*clustering_accuracy(sel[(X.to(clf.dtype)@clf.to(dev).T).argmax(1).cpu()].numpy(), y))
        for mg in ['False', 'True']:
            clf, sel = item['seeds'][seed][mg]; C0 = F.normalize(clf.to(dev).float(), dim=1)
            if mg == 'True':
                C5 = refine(X, C0); a0=(X@C0.T).argmax(1); a5=(X@C5.T).argmax(1)
                diag.append([(a0!=a5).float().mean().item(), (C5*C0).sum(1).mean().item()])
            for n, fn in V.items():
                C = fn(X, C0); row.setdefault(f'{n}|{mg}', []).append(100*clustering_accuracy(sel[(X@C.T).argmax(1).cpu()].numpy(), y))
    b = np.mean(row['v1'])
    out[path.stem] = {k: float(np.mean(v)-b) for k, v in row.items() if k!='v1'} | {'v1': float(b), 'v1_sd': float(np.std(row['v1'], ddof=1)), 'changed_v4': float(np.mean([d[0] for d in diag])), 'cos_v4': float(np.mean([d[1] for d in diag]))}
    print(path.stem, {k: round(v, 2) for k, v in out[path.stem].items()}, flush=True)
keys = [k for k in next(iter(out.values())) if '|' in k]
for k in keys:
    vals=[out[c][k] for c in out]; print('%-16s mean %+.2f min %+.2f  n<0 %d' % (k, np.mean(vals), min(vals), sum(v<0 for v in vals)))
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))

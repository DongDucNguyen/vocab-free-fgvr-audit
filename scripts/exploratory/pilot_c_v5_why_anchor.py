import sys, json, math
from pathlib import Path
sys.path.insert(0, 'C:/Users/Admin/Desktop/Nexus')
import numpy as np, torch, torch.nn.functional as F
from sklearn.cluster import KMeans
from pilot_a.metrics import clustering_accuracy
dev = 'cuda'
def refine(X, C0, anchor, steps=10):
    C = C0
    for _ in range(steps):
        a = (X @ C.T).argmax(1)
        C = torch.stack([F.normalize(anchor*C0[j] + (1-anchor)*F.normalize(X[a==j].mean(0), dim=0), dim=0) if (a==j).any() else C0[j] for j in range(len(C0))])
    return C
out = {}
for path in sorted(Path(sys.argv[1]).glob('*.pt')):
    it = torch.load(path, weights_only=False); X = it['X'].to(dev).float(); y = it['labels'].numpy(); K = len(set(y.tolist()))
    clf, sel = it['seeds'][1]['True']; C0 = F.normalize(clf.to(dev).float(), dim=1)
    clf1, sel1 = it['seeds'][1]['False']
    v1 = 100*clustering_accuracy(sel1[(X.to(clf1.dtype)@clf1.to(dev).T).argmax(1).cpu()].numpy(), y)
    v3 = 100*clustering_accuracy(sel[(X@C0.T).argmax(1).cpu()].numpy(), y)
    Xn = F.normalize(X, dim=1).cpu().numpy()
    km = np.mean([100*clustering_accuracy(KMeans(K, n_init=3, random_state=s).fit(Xn).labels_, y) for s in range(2)])
    row = {'v1': v1, 'v3': v3, 'kmeans_gt': km}
    for a in [0.5, 0.7]:
        C = refine(X, C0, a)
        ang = torch.rad2deg(torch.acos((C*C0).sum(1).clamp(-1, 1))).cpu().numpy()
        row[f'acc_{a}'] = 100*clustering_accuracy(sel[(X@C.T).argmax(1).cpu()].numpy(), y)
        row[f'angle_mean_{a}'] = float(ang.mean()); row[f'angle_max_{a}'] = float(ang.max())
        row[f'changed_{a}'] = float(((X@C.T).argmax(1) != (X@C0.T).argmax(1)).float().mean())
    out[path.stem] = row
    print(path.stem, {k: round(v, 2) for k, v in row.items()}, flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))

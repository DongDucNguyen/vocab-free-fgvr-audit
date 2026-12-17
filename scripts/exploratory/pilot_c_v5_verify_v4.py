"""Independent re-check of Pilot C v4 fresh cells (read-only on project outputs)."""
import json, sys
from pathlib import Path
ROOT = Path('C:/Users/Admin/Desktop/Nexus')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from pilot_a.common import read_json, vocabulary
from pilot_a.run_local import text_features, combine
from pilot_a.metrics import clustering_accuracy
import scripts.pilot_c_v4 as v4
from scripts.pilot_c_v2 import Groups, lexical, apply_llm, canonical_map, models

torch.backends.cuda.matmul.allow_tf32 = False
dev = 'cuda'
m = models(dev)
cells = [('fresh', d, s) for d in v4.FRESH for s in v4.SCENARIOS]
if '--dev' in sys.argv:
    cells += [('dev', d, s) for d, s in v4.DEV_PRIMARY]
out = {}


def refine(X, C0, steps=10, anchor=0.5):
    C = C0
    for _ in range(steps):
        a = (X @ C.T).argmax(1)
        C = torch.stack([F.normalize(anchor * C0[j] + (1 - anchor) * F.normalize(X[a == j].mean(0), dim=0), dim=0)
                         if (a == j).any() else C0[j] for j in range(len(C0))])
    return (X @ C.T).argmax(1)


for kind, d, s in cells:
    if kind == 'fresh':
        paths, groups_src = v4.fresh_paths(d, s), v4.OUT / d / 'merge_call.json'
        saved = v4.OUT / d / s
    else:
        paths, groups_src = v4.v1_paths(d, s), v4.V2_OUT / d / 'merge_call.json'
        saved = v4.OUT / 'dev' / d / s
    mg = read_json(groups_src)['groups']
    man, rec = read_json(paths['manifest']), read_json(paths['records'])
    names = vocabulary(rec)
    labels = np.array([r['label'] for r in man['test']])
    K = len(set(labels.tolist()))
    with torch.inference_mode():
        vt = text_features(m['L14'], names, dev)
        vi = torch.load(paths['votes'], map_location='cpu', weights_only=True)
        asg = torch.cat([(row.unsqueeze(0).to(dev) @ vt.T).argmax(1) for row in vi])
        text = text_features(m['B16'], names, dev)
        X = torch.load(paths['test'], map_location=dev, weights_only=True).float()
        Xn = F.normalize(X, dim=1)
        res = {}
        for merge in [False, True]:
            g = Groups(names)
            if merge:
                lexical(g); apply_llm(g, mg)
            mapped = torch.tensor(canonical_map(g, asg.cpu().tolist(), rec), device=dev)[asg]
            for seed in range(1, 11):
                views = torch.load(paths['views'](seed), map_location=dev, weights_only=True)
                clf, sel = combine(text, views, mapped, alpha=0.7)
                C0 = F.normalize(clf.float(), dim=1)
                variants = {
                    'v1': (X.to(clf.dtype) @ clf.T).argmax(1) if not merge else None,
                    'v3': (X @ C0.T).argmax(1),
                    'v4': refine(X, C0),
                    'v4_a0.3': refine(X, C0, anchor=0.3),
                    'v4_a0.7': refine(X, C0, anchor=0.7),
                    'v4_s5': refine(X, C0, steps=5),
                    'v4_s20': refine(X, C0, steps=20),
                    'refine_unit_test': refine(Xn, C0),
                }
                tag = 'merge' if merge else 'nomerge'
                for name, local in variants.items():
                    if local is None:
                        continue
                    pred = sel[local].cpu().numpy()
                    res.setdefault(f'{name}|{tag}', []).append((100 * clustering_accuracy(pred, labels), len(np.unique(pred))))
                if seed == 1:
                    res['n_selected|' + tag] = [(int(len(sel)), 0)]
        # Transductive baseline with no names at all: k-means on test features
        for k_name, k in [('kmeans_K=gt', K), ('kmeans_K=v1sel', res['n_selected|nomerge'][0][0])]:
            accs = []
            for seed in range(3):
                km = KMeans(k, n_init=3, random_state=seed).fit(Xn.cpu().numpy())
                accs.append((100 * clustering_accuracy(km.labels_, labels), k))
            res[k_name] = accs
    summ = {k: {'cACC': float(np.mean([a for a, _ in v])), 'std': float(np.std([a for a, _ in v], ddof=1)) if len(v) > 1 else 0.0,
                'clusters': float(np.mean([c for _, c in v]))} for k, v in res.items()}
    v1 = np.array([a for a, _ in res['v1|nomerge']]); v4a = np.array([a for a, _ in res['v4|merge']])
    summ['paired_v4_minus_v1'] = {'mean': float((v4a - v1).mean()), 'sd': float((v4a - v1).std(ddof=1)), 'min': float((v4a - v1).min())}
    summ['saved_v1'] = read_json(saved / 'v1.json')['metrics']['cACC']['mean']
    summ['saved_v4'] = read_json(saved / 'v4.json')['metrics']['cACC']['mean']
    summ['K_gt'] = K; summ['n_test'] = len(labels)
    out[f'{kind}:{d}/{s}'] = summ
    print(f'{kind}:{d}/{s}', json.dumps({k: (round(v['cACC'], 2), round(v['clusters'], 1)) if isinstance(v, dict) and 'cACC' in v else v for k, v in summ.items()}), flush=True)

Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding='utf8')

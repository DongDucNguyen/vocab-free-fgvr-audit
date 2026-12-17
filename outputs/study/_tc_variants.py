import sys, json
from pathlib import Path
ROOT = Path('C:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F
from pilot_a.metrics import clustering_accuracy
from scripts.study_methods import transclip
V = {'tc': {}, 'tc_mu0.3': dict(mu_anchor=0.3), 'tc_mu0.5': dict(mu_anchor=0.5), 'tc_mu0.7': dict(mu_anchor=0.7),
     'tc_l0.5': dict(lambda_value=0.5), 'tc_l2': dict(lambda_value=2.0), 'tc_k10': dict(n_neighbors=10)}
out = {}
for path in sorted((ROOT/'outputs/study/cache/B16').glob('*.pt')):
    it = torch.load(path, weights_only=False); X = F.normalize(it['X'].cuda().float(), dim=1); y = it['labels'].numpy()
    res = {}
    for seed in [1, 2, 3]:
        clf, sel = it['seeds'][seed]['none']
        res.setdefault('v1', []).append(100*clustering_accuracy(sel[(X.to(clf.dtype)@clf.cuda().T).argmax(1).cpu()].numpy(), y))
        for mg in (['none','llm'] if it['merge_available'] else ['none']):
            clf, sel = it['seeds'][seed][mg]; C0 = F.normalize(clf.cuda().float(), dim=1)
            for n, kw in V.items():
                res.setdefault(f'{n}|{mg}', []).append(100*clustering_accuracy(sel[transclip(X, C0, **kw).cpu()].numpy(), y))
    out[path.stem] = {k: float(np.mean(v)) for k, v in res.items()}
    print(path.stem, {k: round(v - out[path.stem]['v1'], 2) for k, v in out[path.stem].items() if k != 'v1'}, flush=True)
(ROOT/'outputs/study/tc_variants_B16.json').write_text(json.dumps(out, indent=1))
for k in [k for k in next(iter(out.values())) if k != 'v1']:
    g = [v[k]-v['v1'] for v in out.values() if k in v]
    print('%-14s n=%d mean %+.2f min %+.2f neg %d' % (k, len(g), np.mean(g), min(g), sum(x < 0 for x in g)))

"""Cache, per cell and seed, everything needed to try new post-hoc classifiers: X, v1 classifier, C0 (merge / no merge), labels."""
import sys
from pathlib import Path
ROOT = Path('C:/Users/Admin/Desktop/Nexus')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from pilot_a.common import read_json, vocabulary
from pilot_a.run_local import text_features, combine
import scripts.pilot_c_v4 as v4
import scripts.pilot_v4x as vx
from scripts.pilot_c_v2 import Groups, lexical, apply_llm, canonical_map, models

torch.backends.cuda.matmul.allow_tf32 = False
dev = 'cuda'
OUTDIR = Path(sys.argv[1]); OUTDIR.mkdir(exist_ok=True)
m = models(dev)
cells = []
for d, s in [(d, s) for d in v4.FRESH for s in v4.SCENARIOS]:
    cells.append((f'fresh_{d}_{s}', v4.fresh_paths(d, s), v4.OUT / d / 'merge_call.json'))
for d in v4.DEV_CELLS:
    for s in v4.DEV_CELLS[d]:
        cells.append((f'dev_{d}_{s}', v4.v1_paths(d, s), v4.V2_OUT / d / 'merge_call.json'))
for c in vx.CELLS:
    cells.append(('v4x_' + c.replace('/', '_'), vx.paths(c), vx.merge_path(c)))

for tag, paths, mpath in cells:
    target = OUTDIR / f'{tag}.pt'
    if target.exists():
        continue
    mg = read_json(mpath)['groups']
    man, rec = read_json(paths['manifest']), read_json(paths['records'])
    names = vocabulary(rec)
    labels = torch.tensor([r['label'] for r in man['test']])
    with torch.inference_mode():
        vt = text_features(m['L14'], names, dev)
        vi = torch.load(paths['votes'], map_location='cpu', weights_only=True)
        asg = torch.cat([(row.unsqueeze(0).to(dev) @ vt.T).argmax(1) for row in vi])
        text = text_features(m['B16'], names, dev)
        X = torch.load(paths['test'], map_location=dev, weights_only=True)
        item = {'X': X.cpu(), 'labels': labels, 'names': names, 'text': text.cpu(), 'seeds': {}}
        maps = {}
        for merge in [False, True]:
            g = Groups(names)
            if merge:
                lexical(g); apply_llm(g, mg)
            maps[merge] = torch.tensor(canonical_map(g, asg.cpu().tolist(), rec), device=dev)[asg]
        # lexical-only merge too
        g = Groups(names); lexical(g)
        maps['lex'] = torch.tensor(canonical_map(g, asg.cpu().tolist(), rec), device=dev)[asg]
        for seed in range(1, 11):
            views = torch.load(paths['views'](seed), map_location=dev, weights_only=True)
            entry = {}
            for k, mp in maps.items():
                clf, sel = combine(text, views, mp, alpha=0.7)
                entry[str(k)] = (clf.cpu(), sel.cpu())
            item['seeds'][seed] = entry
    torch.save(item, target)
    print(tag, len(names), 'names', len(labels), 'test', flush=True)

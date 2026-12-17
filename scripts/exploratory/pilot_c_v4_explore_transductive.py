import sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
ROOT = Path(r'c:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(ROOT))
from scripts.pilot_c_v2 import v1_paths, CELLS, models, Groups, lexical, apply_llm, canonical_map, OUT as V2
from pilot_a.common import read_json, vocabulary
from pilot_a.run_local import text_features, combine
from pilot_a.metrics import clustering_accuracy
dev='cuda'; m=models(dev); torch.manual_seed(0)
def skm(X, C, iters):
  for _ in range(iters):
    a=(X@C.T).argmax(1)
    C=torch.stack([F.normalize(X[a==j].mean(0),dim=0) if (a==j).any() else C[j] for j in range(len(C))])
  return (X@C.T).argmax(1)
rows=[]
for ds in CELLS:
  for sc in CELLS[ds]:
    p=v1_paths(ds,sc); man=read_json(p['manifest']); rec=read_json(p['records']); names=vocabulary(rec)
    lab=np.array([r['label'] for r in man['test']])
    with torch.inference_mode():
      vt=text_features(m['L14'],names,dev); vi=torch.load(p['votes'],weights_only=True)
      asg=torch.cat([(r.unsqueeze(0).to(dev)@vt.T).argmax(1) for r in vi])
      g=Groups(names); lexical(g); apply_llm(g, read_json(V2/ds/'merge_call.json')['groups'])
      mp=torch.tensor(canonical_map(g,asg.cpu().tolist(),rec),device=dev)[asg]
      text=text_features(m['B16'],names,dev); X=torch.load(p['test'],map_location=dev,weights_only=True).float()
      res={k:[] for k in ['v1','v3','v3+skm1','v3+skm5','v3+skm20','kmeans_k=sel(random)']}
      for seed in range(1,11):
        views=torch.load(p['views'](seed),map_location=dev,weights_only=True)
        C,sel=combine(text,views,asg); res['v1'].append(clustering_accuracy(sel[(X.half()@C.T).argmax(1)].cpu().numpy(),lab))
        C,sel=combine(text,views,mp); Cn=F.normalize(C.float(),dim=1)
        res['v3'].append(clustering_accuracy((X@Cn.T).argmax(1).cpu().numpy(),lab))
        for it in [1,5,20]: res[f'v3+skm{it}'].append(clustering_accuracy(skm(X,Cn,it).cpu().numpy(),lab))
        g_=torch.Generator(device='cpu').manual_seed(seed); init=X[torch.randperm(len(X),generator=g_)[:len(sel)].to(dev)]
        res['kmeans_k=sel(random)'].append(clustering_accuracy(skm(X,init,30).cpu().numpy(),lab))
    r={k:round(100*np.mean(v),2) for k,v in res.items()}
    print(ds,sc,r,{k:round(v-r['v1'],2) for k,v in r.items() if k!='v1'},flush=True); rows.append((ds,sc,r))
prim=[('pets','longtail'),('pets','longtail_missing20'),('birds','longtail'),('birds','longtail_missing20'),('plantnet','longtail'),('vnmed','longtail')]
for k in rows[0][2]:
  print('MEAN6',k, round(np.mean([r[k]-r['v1'] for d,s,r in rows if (d,s) in prim]),2))

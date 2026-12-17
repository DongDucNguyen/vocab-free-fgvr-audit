import sys, numpy as np, torch
from collections import Counter
from pathlib import Path
ROOT = Path(r'c:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(ROOT))
from scripts.pilot_c_v2 import v1_paths, CELLS, models
from pilot_a.common import read_json, vocabulary, write_json
from pilot_a.run_local import text_features, combine
from pilot_a.metrics import clustering_accuracy
dev='cuda'; m=models(dev); out={}
for ds in CELLS:
  for sc in CELLS[ds]:
    p=v1_paths(ds,sc); man=read_json(p['manifest']); rec=read_json(p['records']); names=vocabulary(rec)
    lab=np.array([r['label'] for r in man['test']]); dl=np.array([r['label'] for r in man['discovery']])
    with torch.inference_mode():
      vt=text_features(m['L14'],names,dev); vi=torch.load(p['votes'],weights_only=True)
      asg=torch.cat([(r.unsqueeze(0).to(dev)@vt.T).argmax(1) for r in vi]); a=asg.cpu().numpy()
      sup=Counter(a.tolist())
      maj={k:Counter(dl[a==k]).most_common(1)[0][0] for k in sup}
      # O1: merge names with same discovery-majority label; canonical = most support
      canon={}
      for k in sup:
        best=max([j for j in sup if maj[j]==maj[k]], key=lambda j:(sup[j],-j)); canon[k]=best
      a1=torch.tensor([canon[k] for k in a],device=dev)
      # O3: reassign each discovery image to the name whose majority is its own label (perfect per-image naming among existing names)
      text=text_features(m['B16'],names,dev); test=torch.load(p['test'],map_location=dev,weights_only=True)
      r={'v1':[], 'O1_disc_merge':[]}
      for seed in range(1,11):
        views=torch.load(p['views'](seed),map_location=dev,weights_only=True)
        for key,aa in [('v1',asg),('O1_disc_merge',a1)]:
          C,sel=combine(text,views,aa); pr=sel[(test@C.T).argmax(1)].cpu().numpy(); r[key].append(100*clustering_accuracy(pr,lab))
    res={k:float(np.mean(v)) for k,v in r.items()}; res['gain_O1']=res['O1_disc_merge']-res['v1']
    res['merged_away']=int(sum(1 for k in sup if canon[k]!=k)); res['selected']=len(sup)
    out[f'{ds}/{sc}']=res; print(ds,sc,{k:round(v,2) if isinstance(v,float) else v for k,v in res.items()},flush=True)
write_json(ROOT/'outputs/pilot_c_v3_analysis/oracle_discovery_merge.json',out)

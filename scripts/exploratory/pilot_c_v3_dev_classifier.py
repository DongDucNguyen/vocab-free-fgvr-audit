import sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
ROOT = Path(r'c:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(ROOT))
from scripts.pilot_c_v2 import v1_paths, models
from pilot_a.common import read_json, vocabulary
from pilot_a.run_local import text_features, combine
from pilot_a.metrics import clustering_accuracy
dev='cuda'; m=models(dev)
for ds,sc in [('pets','longtail'),('pets','longtail_missing20'),('birds','longtail'),('birds','longtail_missing20')]:
  p=v1_paths(ds,sc); man=read_json(p['manifest']); names=vocabulary(read_json(p['records'])); lab=np.array([r['label'] for r in man['test']])
  with torch.inference_mode():
    vt=text_features(m['L14'],names,dev); vi=torch.load(p['votes'],weights_only=True)
    asg=torch.cat([(r.unsqueeze(0).to(dev)@vt.T).argmax(1) for r in vi])
    text=text_features(m['B16'],names,dev); test=torch.load(p['test'],map_location=dev,weights_only=True)
    res={}
    for a in [0.3,0.5,0.7,0.85,1.0]:
      for norm in [False,True]:
        acc=[]
        for seed in range(1,11):
          views=torch.load(p['views'](seed),map_location=dev,weights_only=True)
          C,sel=combine(text,views,asg,alpha=a)
          if norm: C=F.normalize(C.float(),dim=1).half()
          acc.append(100*clustering_accuracy(sel[(test@C.T).argmax(1)].cpu().numpy(),lab))
        res[f'a{a}{"n" if norm else ""}']=round(float(np.mean(acc)),2)
  print(ds,sc,res,flush=True)

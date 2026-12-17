import sys, numpy as np, torch
from pathlib import Path
ROOT = Path(r'c:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(ROOT))
from scripts.pilot_c_v2 import v1_paths, CELLS, models
from pilot_a.common import read_json, vocabulary, write_json
from pilot_a.run_local import text_features, combine
from pilot_a.metrics import clustering_accuracy
dev='cuda'; m=models(dev); out=read_json(ROOT/'outputs/pilot_c_v3_analysis/oracles.json')
for ds,sc in [('pets','longtail_missing20'),('birds','longtail_missing20'),('pets','longtail'),('birds','longtail')]:
    p=v1_paths(ds,sc); man=read_json(p['manifest']); rec=read_json(p['records']); names=vocabulary(rec)
    gt=man['class_names']; lab=np.array([r['label'] for r in man['test']]); dl=set(r['label'] for r in man['discovery'])
    missing=[c for c in range(len(gt)) if c not in dl]
    other=[c for c in range(len(gt)) if c in dl]
    with torch.inference_mode():
      vt=text_features(m['L14'],names,dev); vi=torch.load(p['votes'],weights_only=True)
      asg=torch.cat([(r.unsqueeze(0).to(dev)@vt.T).argmax(1) for r in vi])
      text=text_features(m['B16'],names,dev); test=torch.load(p['test'],map_location=dev,weights_only=True)
      res={}
      for label,extra in [('add_missing_gt',missing),('add_all_gt',list(range(len(gt))))]:
        et=text_features(m['B16'],[gt[c] for c in extra],dev)
        for w in [0.0,1.0]:
          acc=[]
          for seed in range(1,11):
            views=torch.load(p['views'](seed),map_location=dev,weights_only=True)
            C,sel=combine(text,views,asg); b=(test@C.T).max(1).values.float().mean()-(test@text[torch.unique(asg)].T).max(1).values.float().mean(); S=torch.cat([(test@C.T).float(), (test@et.T).float()+b*w],1); 
            pr=S.argmax(1).cpu().numpy()
            ids=np.concatenate([sel.cpu().numpy(), 10000+np.arange(len(extra))]); acc.append(100*clustering_accuracy(ids[pr],lab))
          res[f'{label}_w{w}']=float(np.mean(acc))
    key=f'{ds}/{sc}'; o=out[key]; o.update({k:v for k,v in res.items()}); 
    print(key,'v1',round(o['v1'],2),{k:round(v-o['v1'],2) for k,v in res.items()},flush=True)
write_json(ROOT/'outputs/pilot_c_v3_analysis/oracles.json',out)

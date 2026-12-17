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
    lab=np.array([r['label'] for r in man['test']])
    with torch.inference_mode():
      vt=text_features(m['L14'],names,dev); vi=torch.load(p['votes'],weights_only=True)
      asg=torch.cat([(r.unsqueeze(0).to(dev)@vt.T).argmax(1) for r in vi])
      text=text_features(m['B16'],names,dev); test=torch.load(p['test'],map_location=dev,weights_only=True)
      c,a,mo=[],[],[]
      for seed in range(1,11):
        views=torch.load(p['views'](seed),map_location=dev,weights_only=True)
        C,sel=combine(text,views,asg); pr=sel[(test@C.T).argmax(1)].cpu().numpy()
        c.append(100*clustering_accuracy(pr,lab))
        mo.append(100*sum(Counter(lab[pr==k]).most_common(1)[0][1] for k in np.unique(pr))/len(lab))
    dl=np.array([r['label'] for r in man['discovery']])
    out[f'{ds}/{sc}']={'cACC':float(np.mean(c)),'many_to_one':float(np.mean(mo)),'ceiling_gain':float(np.mean(mo)-np.mean(c)),
       'classes':len(man['class_names']),'classes_with_images':int(len(set(dl))),'selected_names':int(len(torch.unique(asg)))}
    print(ds,sc,{k:round(v,2) if isinstance(v,float) else v for k,v in out[f'{ds}/{sc}'].items()},flush=True)
write_json(ROOT/'outputs/pilot_c_v2/merge_ceiling.json',out)

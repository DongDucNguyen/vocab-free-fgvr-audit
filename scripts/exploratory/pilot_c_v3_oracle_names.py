import sys, numpy as np, torch
from collections import Counter
from pathlib import Path
ROOT = Path(r'c:/Users/Admin/Desktop/Nexus'); sys.path.insert(0, str(ROOT))
from scripts.pilot_c_v2 import v1_paths, CELLS, models
from pilot_a.common import read_json, vocabulary, write_json, top1
from pilot_a.run_local import text_features, combine
from pilot_a.metrics import clustering_accuracy
dev='cuda'; m=models(dev); out=read_json(ROOT/'outputs/pilot_c_v3_analysis/oracle_discovery_merge.json')
for ds in CELLS:
  for sc in CELLS[ds]:
    p=v1_paths(ds,sc); man=read_json(p['manifest']); rec=read_json(p['records']); names=vocabulary(rec)
    gt=man['class_names']; lab=np.array([r['label'] for r in man['test']]); dl=np.array([r['label'] for r in man['discovery']])
    seen=sorted(set(dl.tolist()))
    with torch.inference_mode():
      test=torch.load(p['test'],map_location=dev,weights_only=True)
      gtt=text_features(m['B16'],gt,dev)
      # O4: perfect VLM: text = GT name, images assigned by true label
      a4=torch.tensor(dl,device=dev)
      # O5: VLM names kept, but each image's vote restricted... (perfect clustering, vlm name of majority) -> use canonical per class: most frequent VLM name among its images
      vn=[top1(rec[r['key']]) for r in man['discovery']]
      nidx={n:i for i,n in enumerate(names)}
      cname={c:Counter(vn[i] for i in range(len(vn)) if dl[i]==c and vn[i]).most_common(1)[0][0] for c in seen}
      a5=torch.tensor([nidx[cname[c]] for c in dl],device=dev)
      text=text_features(m['B16'],names,dev)
      r={'O4_perfect_names':[], 'O5_perfect_grouping_vlm_names':[], 'text_only_gt_seen':[]}
      for seed in range(1,11):
        views=torch.load(p['views'](seed),map_location=dev,weights_only=True)
        C,sel=combine(gtt,views,a4); r['O4_perfect_names'].append(100*clustering_accuracy(sel[(test@C.T).argmax(1)].cpu().numpy(),lab))
        C,sel=combine(text,views,a5); r['O5_perfect_grouping_vlm_names'].append(100*clustering_accuracy(sel[(test@C.T).argmax(1)].cpu().numpy(),lab))
    o=out[f'{ds}/{sc}']
    for k,v in r.items():
      if v: o[k]=float(np.mean(v)); o['gain_'+k]=o[k]-o['v1']
    print(ds,sc,{k:round(v,2) for k,v in o.items() if isinstance(v,float)},flush=True)
write_json(ROOT/'outputs/pilot_c_v3_analysis/oracles.json',out)

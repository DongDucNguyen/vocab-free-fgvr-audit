"""Check saved trial completeness and recompute cACC from saved predictions."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from pilot_a.common import read_json,write_json,sha256
from pilot_a.metrics import clustering_accuracy
from pilot_a.vlm_boundary import parse_name


def verify(quant):
    directory=BASE/f'qwen35_9b_{quant}'
    protocol=read_json(directory/'protocol_ollama.json')
    assert protocol['code_sha256']==sha256(BASE/'run_ollama.py')
    assert protocol['helper_sha256']==sha256(BASE/'run.py')
    checks={}
    for dataset in ['pets','birds']:
        target=directory/dataset
        manifest_path=ROOT/f'outputs/manifests/{dataset}.json'
        assert protocol['manifests'][dataset]==sha256(manifest_path)
        manifest=read_json(manifest_path)
        records=read_json(target/'records.json')
        responses=read_json(target/'responses.json')
        result=read_json(target/'evaluation.json')
        vocab=read_json(target/'vocabulary.json')['candidates']
        assert set(records)=={r['key'] for r in manifest['discovery']}
        assert len(responses)==len(records)
        for row in manifest['discovery']:
            key=hashlib.sha256((dataset+':'+row['key']).encode()).hexdigest()[:24]
            r=responses[key]
            assert r['provider']=='local_ollama'
            assert r['image_sha256']==[row['sha256']]
            assert records[row['key']]['guessed_classnames']['1']==parse_name(r['raw_text'])
        assert result['records_sha256']==sha256(target/'records.json')
        assert result['manifest_sha256']==sha256(manifest_path)
        assert result['inference_protocol_sha256']==sha256(directory/'protocol_ollama.json')
        labels=np.array([r['label'] for r in manifest['test']])
        assert len(result['runs'])==10
        for run in result['runs']:
            saved=np.load(target/f"predictions_{run['seed']:02d}.npz")
            assert np.array_equal(saved['labels'],labels)
            pred=saved['predictions']
            assert pred.shape==labels.shape and pred.min()>=0 and pred.max()<len(vocab)
            assert abs(100*clustering_accuracy(pred,labels)-run['cACC'])<1e-10
        for key in ['cACC','sACC']:
            values=[r[key] for r in result['runs']]
            assert abs(np.mean(values)-result['metrics'][key]['mean'])<1e-10
            assert abs(np.std(values,ddof=1)-result['metrics'][key]['std_sample'])<1e-10
        checks[dataset]={'discovery':len(records),'test':len(labels),'runs':10,
                         'response_and_image_ids_match':True,'saved_cACC_recomputed':True}
    write_json(directory/'verification.json',{'passed':True,'checks':checks})
    print(quant,checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--quant',choices=['q4','q8'],required=True)
    verify(parser.parse_args().quant)

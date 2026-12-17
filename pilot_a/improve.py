"""Validation-selected local improvements. Keep reference replay untouched.

Stages: prepare (no test scoring), select (validation only), test (frozen choices).
All models/files are local. Supervised validation tuning is explicitly declared.
"""
import argparse
from collections import Counter
import gc
import itertools
from pathlib import Path
import random
import time

from .common import ROOT, read_json, write_json, sha256, deny_network
from .prepare import source_index
from .run_local import (load_clip, transforms_for, image_features, augmented_features,
                        cache_tensor, text_features, validate_manifest)
from .metrics import clustering_accuracy, semantic_score

OUT = ROOT / 'outputs/improvement/pets_v1'
PROTOCOL = ROOT / 'configs/improve_pets_v1.json'


def setup():
    deny_network()
    import torch
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this registered experiment')
    OUT.mkdir(parents=True, exist_ok=True)


def stamp():
    return {'implementation_sha256': sha256(__file__), 'protocol_sha256': sha256(PROTOCOL),
            'reference_manifest_sha256': sha256(ROOT/'outputs/manifests/pets.json'),
            'models_provenance_sha256': sha256(ROOT/'assets/models/provenance.json')}


def check_stamp(saved):
    if saved != stamp():
        raise ValueError('Experiment inputs/code changed; create a new version, do not reuse this experiment')


def config_id(cfg):
    return '_'.join([cfg['encoder'], cfg['preprocessing'], cfg['prompt'], cfg['retention'],
                     'cos' if cfg['normalize_mixed'] else 'dot', f'a{cfg["alpha"]:.1f}'])


def grid(protocol):
    keys = ['encoder', 'preprocessing', 'prompt', 'retention', 'normalize_mixed', 'alpha']
    values = [protocol['encoders'], protocol['preprocessing'], protocol['prompts'],
              protocol['retention'], protocol['normalize_mixed'], protocol['alpha']]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def select_configuration(rows, baseline_sacc, encoder=None):
    eligible = [r for r in rows if r['sACC_mean'] >= baseline_sacc - .1 and
                (encoder is None or r['config']['encoder'] == encoder)]
    if not eligible:
        raise ValueError('No configuration satisfies the registered sACC constraint')
    return sorted(eligible, key=lambda r: (-r['cACC_mean'], -r['sACC_mean'], r['id']))[0]


def make_classifier(text, views, assignments, config):
    import torch
    import torch.nn.functional as F
    text, views = text.float(), views.float()
    selected = torch.unique(assignments, sorted=True) if config['retention'] == 'voted' else torch.arange(len(text), device=text.device)
    rows = []
    for k in selected:
        mask = assignments == k
        # Unvoted names retain their text prototype, never an invented visual mean.
        vec = text[k] if not mask.any() else config['alpha']*text[k] + (1-config['alpha'])*views[mask].flatten(0,1).mean(0)
        rows.append(vec)
    classifier = torch.stack(rows)
    if config['normalize_mixed']:
        classifier = F.normalize(classifier, dim=1)
    return classifier, selected


def encoding_text(model, names, prompt, protocol):
    import torch
    import torch.nn.functional as F
    if prompt == 'raw':
        return text_features(model, names, 'cuda').float().cpu()
    chunks = [text_features(model, [t.format(n) for n in names], 'cuda').float() for t in protocol['templates']]
    return F.normalize(torch.stack(chunks).mean(0), dim=1).cpu()


def transform(mode):
    return transforms_for('pets' if mode == 'legacy' else 'birds')


def prepare():
    setup()
    import torch
    from sentence_transformers import SentenceTransformer
    protocol = read_json(PROTOCOL)
    reference = read_json(ROOT/'outputs/manifests/pets.json')
    validate_manifest(reference)
    if (OUT/'prepared.json').exists():
        check_stamp(read_json(OUT/'prepared.json')['stamp'])
        print('Prepared artifacts already complete', flush=True)
        return
    if (OUT/'registration.json').exists():
        check_stamp(read_json(OUT/'registration.json')['stamp'])
    else:
        write_json(OUT/'registration.json', {'stamp': stamp(), 'protocol': protocol, 'status': 'registered_before_validation_scoring'})
    discovery_paths = {r['path'] for r in reference['discovery']}
    blocked_hashes = {r['sha256'] for r in reference['discovery']}
    blocked_hashes.update(sha256(ROOT/r['path']) for r in reference['test'])
    pool = []
    for row in source_index('pets'):
        if row['split'] == 'train' and row['path'] not in discovery_paths:
            h = sha256(ROOT/row['path'])
            if h not in blocked_hashes:
                pool.append(dict(row, sha256=h))
    rng = random.Random(protocol['selection_seed'])
    validation = []
    for label in range(len(reference['class_names'])):
        candidates = sorted((r for r in pool if r['label'] == label), key=lambda r:r['path'])
        validation.extend(rng.sample(candidates, protocol['images_per_class']))
    validation.sort(key=lambda r:r['path'])
    write_json(OUT/'validation.json', {'rows': validation, 'per_class': dict(Counter(r['label'] for r in validation)),
                                      'images': len(validation), 'test_used_for_selection': False})
    names = read_json(ROOT/'outputs/results/pets/published/vocabulary.json')['candidates']
    write_json(OUT/'names.json', names)
    model = SentenceTransformer(str(ROOT/'assets/models/all-mpnet-base-v2'), device='cuda', local_files_only=True)
    cache_tensor(OUT/'features/semantic.pt', lambda: {
        'pred': model.encode(names, normalize_embeddings=True, convert_to_tensor=True).cpu(),
        'gt': model.encode(reference['class_names'], normalize_embeddings=True, convert_to_tensor=True).cpu()})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ref_summary = read_json(ROOT/'outputs/results/pets/published/summary.json')
    old_features = ROOT/'outputs/features/pets'/ref_summary['features_signature']
    with torch.inference_mode():
        for encoder, model_name in [('B16','ViT-B/16'), ('L14','ViT-L/14')]:
            print(f'Preparing {encoder} discovery/validation only', flush=True)
            model = load_clip(model_name, 'cuda')
            for prompt in protocol['prompts']:
                cache_tensor(OUT/f'features/{encoder}_text_{prompt}.pt', lambda: encoding_text(model, names, prompt, protocol))
            for mode in protocol['preprocessing']:
                cache_tensor(OUT/f'features/{encoder}_validation_{mode}.pt', lambda: image_features(model, validation, transform(mode), 'cuda', 32))
                if encoder == 'L14':
                    cache_tensor(OUT/f'features/L14_discovery_{mode}.pt', lambda: image_features(model, reference['discovery'], transform(mode), 'cuda', 1))
            for seed in protocol['augmentation_seeds']:
                if encoder == 'B16':
                    cache_tensor(OUT/f'features/{encoder}_views_{seed}.pt', lambda: torch.load(old_features/f'discovery_B16_views_seed{seed}.pt', weights_only=True))
                else:
                    cache_tensor(OUT/f'features/{encoder}_views_{seed}.pt', lambda: augmented_features(model, reference['discovery'], 'pets', 'cuda', 32, seed))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    write_json(OUT/'prepared.json', {'stamp': stamp(), 'validation_images': len(validation), 'api_calls':0})


def load(path):
    import torch
    return torch.load(OUT/'features'/path, map_location='cuda', weights_only=True)


def assignments_for(config):
    import torch
    images = load(f'L14_discovery_{config["preprocessing"]}.pt').float()
    text = load(f'L14_text_{config["prompt"]}.pt').float()
    return (images @ text.T).argmax(1)


def score(pred, labels, semantic):
    return {'cACC': 100*clustering_accuracy(pred, labels),
            'sACC': 100*semantic_score(pred, labels, semantic['pred'].cpu().numpy(), semantic['gt'].cpu().numpy())}


def summarize(scores):
    import numpy as np
    return {f'{k}_{stat}': float(fn([x[k] for x in scores])) for k in ['cACC','sACC'] for stat,fn in
            [('mean',np.mean),('std',lambda x:np.std(x,ddof=1))]}


def reference_validation(labels, semantic):
    import torch
    names = read_json(OUT/'names.json')
    features = load('B16_validation_legacy.pt')
    scores=[]
    for seed in read_json(PROTOCOL)['augmentation_seeds']:
        saved = torch.load(ROOT/f'outputs/classifiers/pets/published/run_{seed:02d}.pt', map_location='cuda', weights_only=True)
        index = torch.tensor([names.index(n) for n in saved['names']], device='cuda')
        pred = index[(features @ saved['classifier'].T).argmax(1)].cpu().numpy()
        scores.append(score(pred, labels, semantic))
    return summarize(scores)


def select():
    setup()
    import numpy as np
    import torch
    check_stamp(read_json(OUT/'prepared.json')['stamp'])
    if (OUT/'frozen_selection.json').exists():
        check_stamp(read_json(OUT/'frozen_selection.json')['stamp'])
        print('Selection already frozen; no reselection', flush=True)
        return
    labels = np.array([r['label'] for r in read_json(OUT/'validation.json')['rows']])
    semantic = load('semantic.pt')
    reference = reference_validation(labels, semantic)
    protocol = read_json(PROTOCOL)
    rows = []
    # 160 candidates, fixed before any validation scores; no new names/GT classifier.
    with torch.inference_mode():
        for encoder in protocol['encoders']:
            views = [load(f'{encoder}_views_{seed}.pt') for seed in protocol['augmentation_seeds']]
            for config in [c for c in grid(protocol) if c['encoder']==encoder]:
                text = load(f'{encoder}_text_{config["prompt"]}.pt')
                images = load(f'{encoder}_validation_{config["preprocessing"]}.pt').float()
                assignments = assignments_for(config)
                scores=[]
                for v in views:
                    classifier, indices = make_classifier(text,v,assignments,config)
                    prediction = indices[(images @ classifier.T).argmax(1)].cpu().numpy()
                    scores.append(score(prediction,labels,semantic))
                row = {'id':config_id(config),'config':config,**summarize(scores)}
                rows.append(row)
                print(row,flush=True)
            del views
        write_json(OUT/'validation_leaderboard.json',sorted(rows,key=lambda r:-r['cACC_mean']))
        selected = {'B16':select_configuration(rows,reference['sACC_mean'],'B16'),
                    'overall':select_configuration(rows,reference['sACC_mean'])}
        write_json(OUT/'frozen_selection.json', {'stamp':stamp(),'reference_validation':reference,'selected':selected,
                                               'candidates':len(rows),'validation_images':len(labels),
                                               'test_scores_read':False,'protocol':protocol})
        print('Frozen selection:',selected,flush=True)


def test():
    setup()
    import numpy as np
    import torch
    frozen = read_json(OUT/'frozen_selection.json')
    check_stamp(frozen['stamp'])
    if (OUT/'test_results.json').exists():
        raise RuntimeError('Test report already exists; preserve it. New work requires a new registered experiment.')
    reference = read_json(ROOT/'outputs/manifests/pets.json')
    labels = np.array([r['label'] for r in reference['test']])
    semantic = load('semantic.pt')
    protocol = read_json(PROTOCOL)
    results = {}
    with torch.inference_mode():
        for group, selection in frozen['selected'].items():
            config = selection['config']
            encoder, mode = config['encoder'],config['preprocessing']
            model = load_clip('ViT-B/16' if encoder=='B16' else 'ViT-L/14','cuda')
            start=time.perf_counter()
            images=cache_tensor(OUT/f'features/{encoder}_test_{mode}.pt',lambda:image_features(model,reference['test'],transform(mode),'cuda',32)).to('cuda').float()
            elapsed=time.perf_counter()-start
            del model
            gc.collect()
            torch.cuda.empty_cache()
            text=load(f'{encoder}_text_{config["prompt"]}.pt')
            assignments=assignments_for(config)
            scores=[]
            predictions=[]
            for seed in protocol['augmentation_seeds']:
                views=load(f'{encoder}_views_{seed}.pt')
                classifier,indices=make_classifier(text,views,assignments,config)
                pred=indices[(images @ classifier.T).argmax(1)].cpu().numpy()
                scores.append(score(pred,labels,semantic))
                predictions.append(pred)
                names=read_json(OUT/'names.json')
                savedir=OUT/f'classifiers/{group}'
                savedir.mkdir(parents=True,exist_ok=True)
                torch.save({'classifier':classifier.cpu(),'names':[names[k] for k in indices.cpu().tolist()],
                            'config':config,'seed':seed},savedir/f'seed_{seed}.pt')
            np.savez_compressed(OUT/f'predictions_{group}.npz',predictions=np.stack(predictions),labels=labels)
            results[group]={'config':config,**summarize(scores),'per_seed':scores,'test_encoding_seconds':elapsed,
                            'selected_names':len(indices)}
            print(group,results[group],flush=True)
    baseline=read_json(ROOT/'outputs/results/pets/published/summary.json')
    write_json(OUT/'test_results.json',{'stamp':stamp(),'frozen_selection_sha256':sha256(OUT/'frozen_selection.json'),
                                      'test_images':len(labels),'results':results,'reference':baseline['metrics'],
                                      'api_calls':0,'supervised_validation_tuning':True,
                                      'fresh_vlm_generation':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','select','test'])
    args=parser.parse_args()
    {'prepare':prepare,'select':select,'test':test}[args.stage]()

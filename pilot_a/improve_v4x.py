"""Local classifier improvements (Pets v1 / Birds v2 grid) on Dogs and Cars, 16/12/2026.

Same registered recipe as pilot_a/improve.py (Pets) and improve_birds_v2.py (Birds), so the paper can report
one improvement row for all five datasets. Inputs are the Table-1-style manifests of scripts/pilot_v4x.py:
  * dogs: outputs/manifests/v4x_dogs_b3.json (published 3/class discovery, all train), fresh Qwen names (b3_fresh)
  * cars: outputs/manifests/cars_published.json (Pilot B), the authors' published names (no fresh balanced run)
Preprocessing grid as Pets (legacy ImageNet mean/std and CLIP), because upstream car196.py / dog120.py use
ImageNet mean/std like pet37.py. The reference (FiNDR v1) is the grid point B16_legacy_raw_voted_dot_a0.7,
i.e. the upstream classifier; its validation score sets the sACC constraint.
Validation: 10 images/class from the official train split, excluding discovery images and any image
byte-identical to a discovery or test image. Stages: prepare, select (validation only), test (frozen).
"""
import argparse
from collections import Counter
import gc
import random
import sys

from .common import ROOT, read_json, write_json, sha256, deny_network, vocabulary
from .run_local import load_clip, image_features, augmented_features, cache_tensor, validate_manifest
from .improve import config_id, grid, select_configuration, make_classifier, encoding_text, summarize, transform
from .metrics import clustering_accuracy, semantic_score

PROTOCOL = ROOT / 'configs/improve_v4x.json'
INPUTS = {'dogs': {'manifest': 'outputs/manifests/v4x_dogs_b3.json', 'records': 'outputs/pilot_v4x/dogs/b3_fresh/records.json',
                   'views': 'outputs/pilot_v4x/features/dogs/b3'},
          'cars': {'manifest': 'outputs/manifests/cars_published.json', 'records': 'outputs/pilot_v4x/cars/b3_published/records.json',
                   'views': 'outputs/pilot_v4x/features/cars/b3'}}
REFERENCE = {'encoder': 'B16', 'preprocessing': 'legacy', 'prompt': 'raw', 'retention': 'voted', 'normalize_mixed': False, 'alpha': 0.7}
TABLE1 = {'dogs': 58.1, 'cars': 56.1}


class Ctx:
    def __init__(self, dataset):
        self.dataset = dataset
        self.out = ROOT / f'outputs/improvement/{dataset}_v1'
        self.inputs = {k: ROOT / v for k, v in INPUTS[dataset].items()}

    def stamp(self):
        return {'implementation_sha256': sha256(__file__), 'shared_code_sha256': sha256(ROOT/'pilot_a/improve.py'),
                'protocol_sha256': sha256(PROTOCOL), 'manifest_sha256': sha256(self.inputs['manifest']),
                'records_sha256': sha256(self.inputs['records']),
                'models_provenance_sha256': sha256(ROOT/'assets/models/provenance.json')}

    def check(self, saved):
        if saved != self.stamp():
            raise ValueError('Experiment inputs/code changed; create a new version, do not reuse this experiment')

    def load(self, name):
        import torch
        return torch.load(self.out/'features'/name, map_location='cuda', weights_only=True)


def setup(ctx):
    deny_network()
    import torch
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    ctx.out.mkdir(parents=True, exist_ok=True)


def train_rows(dataset):
    sys.path.insert(0, str(ROOT))
    from scripts.pilot_v4x import dogs_lists, cars_train_labels, rel, DOGS, CARS_TRAIN
    if dataset == 'dogs':
        return [{'id': f, 'path': rel(DOGS/'Images'/f), 'label': l, 'split': 'train'} for f, l in sorted(dogs_lists()['train'])]
    return [{'id': f, 'path': rel(CARS_TRAIN/f), 'label': l, 'split': 'train'} for f, l in sorted(cars_train_labels())]


def prepare(ctx):
    setup(ctx)
    import torch
    from sentence_transformers import SentenceTransformer
    protocol = read_json(PROTOCOL)
    manifest = read_json(ctx.inputs['manifest'])
    validate_manifest(manifest)
    if (ctx.out/'prepared.json').exists():
        ctx.check(read_json(ctx.out/'prepared.json')['stamp'])
        print('Prepared artifacts already complete', flush=True)
        return
    if (ctx.out/'registration.json').exists():
        ctx.check(read_json(ctx.out/'registration.json')['stamp'])
    else:
        write_json(ctx.out/'registration.json', {'stamp': ctx.stamp(), 'protocol': protocol, 'status': 'registered_before_validation_scoring'})
    blocked_paths = {r['path'] for r in manifest['discovery'] + manifest['test']}
    blocked_hashes = {r['sha256'] for r in manifest['discovery']} | {sha256(ROOT/r['path']) for r in manifest['test']}
    pool = []
    for row in train_rows(ctx.dataset):
        if row['path'] not in blocked_paths:
            h = sha256(ROOT/row['path'])
            if h not in blocked_hashes:
                pool.append(dict(row, sha256=h))
    rng = random.Random(protocol['selection_seed'])
    validation = []
    for label in range(len(manifest['class_names'])):
        candidates = sorted((r for r in pool if r['label'] == label), key=lambda r: r['path'])
        validation.extend(rng.sample(candidates, protocol['images_per_class']))
    validation.sort(key=lambda r: r['path'])
    write_json(ctx.out/'validation.json', {'rows': validation, 'per_class': dict(Counter(r['label'] for r in validation)),
                                          'images': len(validation), 'pool_images': len(pool), 'test_used_for_selection': False})
    names = vocabulary(read_json(ctx.inputs['records']))
    write_json(ctx.out/'names.json', names)
    model = SentenceTransformer(str(ROOT/'assets/models/all-mpnet-base-v2'), device='cuda', local_files_only=True)
    cache_tensor(ctx.out/'features/semantic.pt', lambda: {
        'pred': model.encode(names, normalize_embeddings=True, convert_to_tensor=True).cpu(),
        'gt': model.encode(manifest['class_names'], normalize_embeddings=True, convert_to_tensor=True).cpu()})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        for encoder, model_name in [('B16', 'ViT-B/16'), ('L14', 'ViT-L/14')]:
            print(f'{ctx.dataset}: preparing {encoder}', flush=True)
            model = load_clip(model_name, 'cuda')
            for prompt in protocol['prompts']:
                cache_tensor(ctx.out/f'features/{encoder}_text_{prompt}.pt', lambda: encoding_text(model, names, prompt, protocol))
            for mode in protocol['preprocessing']:
                cache_tensor(ctx.out/f'features/{encoder}_validation_{mode}.pt', lambda: image_features(model, validation, transform(mode), 'cuda', 32))
                if encoder == 'L14':
                    cache_tensor(ctx.out/f'features/L14_discovery_{mode}.pt', lambda: image_features(model, manifest['discovery'], transform(mode), 'cuda', 1))
            for seed in protocol['augmentation_seeds']:
                if encoder == 'B16':
                    cache_tensor(ctx.out/f'features/B16_views_{seed}.pt', lambda: torch.load(
                        ctx.inputs['views']/f'discovery_B16_views_seed{seed}.pt', weights_only=True))
                else:
                    cache_tensor(ctx.out/f'features/L14_views_{seed}.pt', lambda: augmented_features(
                        model, manifest['discovery'], ctx.dataset, 'cuda', 32, seed))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    write_json(ctx.out/'prepared.json', {'stamp': ctx.stamp(), 'validation_images': len(validation), 'api_calls': 0})


def assignments_for(ctx, config):
    # Votes as upstream: L/14 discovery features (preprocessing of the config) against L/14 text.
    images = ctx.load(f'L14_discovery_{config["preprocessing"]}.pt').float()
    text = ctx.load(f'L14_text_{config["prompt"]}.pt').float()
    return (images @ text.T).argmax(1)


def score(pred, labels, semantic):
    return {'cACC': 100*clustering_accuracy(pred, labels),
            'sACC': 100*semantic_score(pred, labels, semantic['pred'].cpu().numpy(), semantic['gt'].cpu().numpy())}


def evaluate(ctx, config, images, labels, semantic, protocol):
    text = ctx.load(f'{config["encoder"]}_text_{config["prompt"]}.pt')
    assignments = assignments_for(ctx, config)
    scores, predictions = [], []
    for seed in protocol['augmentation_seeds']:
        classifier, indices = make_classifier(text, ctx.load(f'{config["encoder"]}_views_{seed}.pt'), assignments, config)
        pred = indices[(images @ classifier.T).argmax(1)].cpu().numpy()
        scores.append(score(pred, labels, semantic))
        predictions.append(pred)
    return scores, predictions


def select(ctx):
    setup(ctx)
    import numpy as np
    import torch
    ctx.check(read_json(ctx.out/'prepared.json')['stamp'])
    if (ctx.out/'frozen_selection.json').exists():
        print('Selection already frozen; no reselection', flush=True)
        return
    protocol = read_json(PROTOCOL)
    labels = np.array([r['label'] for r in read_json(ctx.out/'validation.json')['rows']])
    semantic = ctx.load('semantic.pt')
    rows = []
    with torch.inference_mode():
        for config in grid(protocol):
            images = ctx.load(f'{config["encoder"]}_validation_{config["preprocessing"]}.pt').float()
            scores, _ = evaluate(ctx, config, images, labels, semantic, protocol)
            rows.append({'id': config_id(config), 'config': config, **summarize(scores)})
            print(rows[-1]['id'], round(rows[-1]['cACC_mean'], 2), flush=True)
    write_json(ctx.out/'validation_leaderboard.json', sorted(rows, key=lambda r: -r['cACC_mean']))
    byid = {r['id']: r for r in rows}
    reference = byid[config_id(REFERENCE)]
    selected = {'reference': reference, 'B16': select_configuration(rows, reference['sACC_mean'], 'B16'),
                'overall': select_configuration(rows, reference['sACC_mean'])}
    for group, config in protocol['transfer_configs'].items():
        selected[group] = byid[config_id(config)]
    write_json(ctx.out/'frozen_selection.json', {'stamp': ctx.stamp(), 'selected': selected, 'candidates': len(rows),
                                               'validation_images': len(labels), 'test_scores_read': False, 'protocol': protocol})
    print('Frozen selection:', {k: v['id'] for k, v in selected.items()}, flush=True)


def test(ctx):
    setup(ctx)
    import numpy as np
    import torch
    frozen = read_json(ctx.out/'frozen_selection.json')
    ctx.check(frozen['stamp'])
    if (ctx.out/'test_results.json').exists():
        raise RuntimeError('Test report already exists; preserve it.')
    protocol = read_json(PROTOCOL)
    manifest = read_json(ctx.inputs['manifest'])
    labels = np.array([r['label'] for r in manifest['test']])
    semantic = ctx.load('semantic.pt')
    needed = sorted({(s['config']['encoder'], s['config']['preprocessing']) for s in frozen['selected'].values()})
    results = {}
    with torch.inference_mode():
        for encoder, mode in needed:
            model = load_clip('ViT-B/16' if encoder == 'B16' else 'ViT-L/14', 'cuda')
            cache_tensor(ctx.out/f'features/{encoder}_test_{mode}.pt', lambda: image_features(model, manifest['test'], transform(mode), 'cuda', 32))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        for group, selection in frozen['selected'].items():
            config = selection['config']
            images = ctx.load(f'{config["encoder"]}_test_{config["preprocessing"]}.pt').float()
            scores, predictions = evaluate(ctx, config, images, labels, semantic, protocol)
            np.savez_compressed(ctx.out/f'predictions_{group}.npz', predictions=np.stack(predictions), labels=labels)
            results[group] = {'id': selection['id'], 'config': config, **summarize(scores), 'per_seed': scores,
                              'validation': {k: selection[k] for k in ['cACC_mean', 'sACC_mean']}}
            print(group, selection['id'], round(results[group]['cACC_mean'], 2), round(results[group]['sACC_mean'], 2), flush=True)
    write_json(ctx.out/'test_results.json', {'stamp': ctx.stamp(), 'frozen_selection_sha256': sha256(ctx.out/'frozen_selection.json'),
                                           'test_images': len(labels), 'results': results, 'table1_cACC': TABLE1[ctx.dataset],
                                           'api_calls': 0, 'supervised_validation_tuning': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'select', 'test'])
    parser.add_argument('--dataset', choices=['dogs', 'cars'], required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'select': select, 'test': test}[args.stage](Ctx(args.dataset))

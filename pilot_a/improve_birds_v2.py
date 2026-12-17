"""Birds improvement v2 (16/12/2026): birds_v1 rerun on the CLEAN discovery set with fresh names.

Copy of pilot_a/improve_birds.py (v1, left untouched) with only the inputs changed:
manifest = outputs/manifests/birds.json (600 train-only discovery images, full official test, 5,794),
names = the fresh Qwen2.5-VL answers of 06/12 (outputs/results/birds/fresh), reference = that run.
Same grid, same validation rule, same Pets transfer configs; comparable to Table 1.
Stages: prepare (no test scoring), select (validation only), test (frozen choices).
"""
import argparse
from collections import Counter
import gc
import random
import time

from .common import ROOT, read_json, write_json, sha256, deny_network
from .prepare import source_index
from .run_local import load_clip, transforms_for, image_features, augmented_features, cache_tensor, validate_manifest
from .improve import config_id, grid, select_configuration, make_classifier, encoding_text, summarize
from .metrics import clustering_accuracy, semantic_score

OUT = ROOT / 'outputs/improvement/birds_v2'
PROTOCOL = ROOT / 'configs/improve_birds_v2.json'
MANIFEST = ROOT / 'outputs/manifests/birds.json'
CLEAN = ROOT / 'outputs/manifests/birds.json'
REFERENCE = ROOT / 'outputs/results/birds/fresh'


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
    return {'implementation_sha256': sha256(__file__), 'shared_code_sha256': sha256(ROOT/'pilot_a/improve.py'),
            'protocol_sha256': sha256(PROTOCOL), 'manifest_sha256': sha256(MANIFEST),
            'clean_manifest_sha256': sha256(CLEAN), 'reference_summary_sha256': sha256(REFERENCE/'summary.json'),
            'models_provenance_sha256': sha256(ROOT/'assets/models/provenance.json')}


def check_stamp(saved):
    if saved != stamp():
        raise ValueError('Experiment inputs/code changed; create a new version, do not reuse this experiment')


def transform():
    return transforms_for('birds')


def load(name):
    import torch
    return torch.load(OUT/'features'/name, map_location='cuda', weights_only=True)


def prepare():
    setup()
    import torch
    from sentence_transformers import SentenceTransformer
    protocol = read_json(PROTOCOL)
    manifest = read_json(MANIFEST)
    validate_manifest(manifest)
    if (OUT/'prepared.json').exists():
        check_stamp(read_json(OUT/'prepared.json')['stamp'])
        print('Prepared artifacts already complete', flush=True)
        return
    if (OUT/'registration.json').exists():
        check_stamp(read_json(OUT/'registration.json')['stamp'])
    else:
        write_json(OUT/'registration.json', {'stamp': stamp(), 'protocol': protocol, 'status': 'registered_before_validation_scoring'})
    clean = read_json(CLEAN)
    blocked_paths = {r['path'] for r in manifest['discovery'] + manifest['test'] + clean['discovery'] + clean['test']}
    blocked_hashes = {r['sha256'] for r in manifest['discovery'] + clean['discovery']}
    blocked_hashes.update(sha256(ROOT/r['path']) for r in clean['test'])
    pool = []
    for row in source_index('birds'):
        if row['split'] == 'train' and row['path'] not in blocked_paths:
            h = sha256(ROOT/row['path'])
            if h not in blocked_hashes:
                pool.append(dict(row, sha256=h))
    rng = random.Random(protocol['selection_seed'])
    validation = []
    for label in range(len(manifest['class_names'])):
        candidates = sorted((r for r in pool if r['label'] == label), key=lambda r: r['path'])
        validation.extend(rng.sample(candidates, protocol['images_per_class']))
    validation.sort(key=lambda r: r['path'])
    write_json(OUT/'validation.json', {'rows': validation, 'per_class': dict(Counter(r['label'] for r in validation)),
                                      'images': len(validation), 'pool_images': len(pool), 'test_used_for_selection': False})
    names = read_json(REFERENCE/'vocabulary.json')['candidates']
    write_json(OUT/'names.json', names)
    model = SentenceTransformer(str(ROOT/'assets/models/all-mpnet-base-v2'), device='cuda', local_files_only=True)
    cache_tensor(OUT/'features/semantic.pt', lambda: {
        'pred': model.encode(names, normalize_embeddings=True, convert_to_tensor=True).cpu(),
        'gt': model.encode(manifest['class_names'], normalize_embeddings=True, convert_to_tensor=True).cpu()})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    reference = read_json(REFERENCE/'summary.json')
    old_features = ROOT/'outputs/features/birds'/reference['features_signature']
    with torch.inference_mode():
        for encoder, model_name in [('B16', 'ViT-B/16'), ('L14', 'ViT-L/14')]:
            print(f'Preparing {encoder} discovery/validation only', flush=True)
            model = load_clip(model_name, 'cuda')
            for prompt in protocol['prompts']:
                cache_tensor(OUT/f'features/{encoder}_text_{prompt}.pt', lambda: encoding_text(model, names, prompt, protocol))
            cache_tensor(OUT/f'features/{encoder}_validation_clip.pt', lambda: image_features(model, validation, transform(), 'cuda', 32))
            if encoder == 'L14':
                cache_tensor(OUT/'features/L14_discovery_clip.pt', lambda: image_features(model, manifest['discovery'], transform(), 'cuda', 1))
            for seed in protocol['augmentation_seeds']:
                if encoder == 'B16':
                    cache_tensor(OUT/f'features/B16_views_{seed}.pt', lambda: torch.load(old_features/f'discovery_B16_views_seed{seed}.pt', weights_only=True))
                else:
                    cache_tensor(OUT/f'features/L14_views_{seed}.pt', lambda: augmented_features(model, manifest['discovery'], 'birds', 'cuda', 32, seed))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    write_json(OUT/'prepared.json', {'stamp': stamp(), 'validation_images': len(validation), 'api_calls': 0})


def assignments_for(config):
    images = load('L14_discovery_clip.pt').float()
    text = load(f'L14_text_{config["prompt"]}.pt').float()
    return (images @ text.T).argmax(1)


def score(pred, labels, semantic):
    return {'cACC': 100*clustering_accuracy(pred, labels),
            'sACC': 100*semantic_score(pred, labels, semantic['pred'].cpu().numpy(), semantic['gt'].cpu().numpy())}


def reference_validation(labels, semantic):
    import torch
    names = read_json(OUT/'names.json')
    features = load('B16_validation_clip.pt')
    scores = []
    for seed in read_json(PROTOCOL)['augmentation_seeds']:
        saved = torch.load(ROOT/f'outputs/classifiers/birds/fresh/run_{seed:02d}.pt', map_location='cuda', weights_only=True)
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
    with torch.inference_mode():
        for encoder in protocol['encoders']:
            views = [load(f'{encoder}_views_{seed}.pt') for seed in protocol['augmentation_seeds']]
            images = load(f'{encoder}_validation_clip.pt').float()
            for config in [c for c in grid(protocol) if c['encoder'] == encoder]:
                text = load(f'{encoder}_text_{config["prompt"]}.pt')
                assignments = assignments_for(config)
                scores = []
                for v in views:
                    classifier, indices = make_classifier(text, v, assignments, config)
                    prediction = indices[(images @ classifier.T).argmax(1)].cpu().numpy()
                    scores.append(score(prediction, labels, semantic))
                row = {'id': config_id(config), 'config': config, **summarize(scores)}
                rows.append(row)
                print(row, flush=True)
            del views
    write_json(OUT/'validation_leaderboard.json', sorted(rows, key=lambda r: -r['cACC_mean']))
    byid = {r['id']: r for r in rows}
    selected = {'B16': select_configuration(rows, reference['sACC_mean'], 'B16'),
                'overall': select_configuration(rows, reference['sACC_mean'])}
    for group, config in protocol['pets_transfer_configs'].items():
        selected[group] = byid[config_id(config)]
    write_json(OUT/'frozen_selection.json', {'stamp': stamp(), 'reference_validation': reference, 'selected': selected,
                                           'candidates': len(rows), 'validation_images': len(labels),
                                           'test_scores_read': False, 'protocol': protocol})
    print('Frozen selection:', {k: v['id'] for k, v in selected.items()}, flush=True)


def test():
    setup()
    import numpy as np
    import torch
    frozen = read_json(OUT/'frozen_selection.json')
    check_stamp(frozen['stamp'])
    if (OUT/'test_results.json').exists():
        raise RuntimeError('Test report already exists; preserve it. New work requires a new registered experiment.')
    manifest = read_json(MANIFEST)
    labels = np.array([r['label'] for r in manifest['test']])
    semantic = load('semantic.pt')
    protocol = read_json(PROTOCOL)
    names = read_json(OUT/'names.json')
    results = {}
    encoding_seconds = {}
    with torch.inference_mode():
        for encoder in sorted({s['config']['encoder'] for s in frozen['selected'].values()}):
            model = load_clip('ViT-B/16' if encoder == 'B16' else 'ViT-L/14', 'cuda')
            start = time.perf_counter()
            cache_tensor(OUT/f'features/{encoder}_test_clip.pt', lambda: image_features(model, manifest['test'], transform(), 'cuda', 32))
            encoding_seconds[encoder] = time.perf_counter() - start
            del model
            gc.collect()
            torch.cuda.empty_cache()
        for group, selection in frozen['selected'].items():
            config = selection['config']
            encoder = config['encoder']
            images = load(f'{encoder}_test_clip.pt').float()
            text = load(f'{encoder}_text_{config["prompt"]}.pt')
            assignments = assignments_for(config)
            scores, predictions = [], []
            savedir = OUT/f'classifiers/{group}'
            savedir.mkdir(parents=True, exist_ok=True)
            for seed in protocol['augmentation_seeds']:
                views = load(f'{encoder}_views_{seed}.pt')
                classifier, indices = make_classifier(text, views, assignments, config)
                pred = indices[(images @ classifier.T).argmax(1)].cpu().numpy()
                scores.append(score(pred, labels, semantic))
                predictions.append(pred)
                torch.save({'classifier': classifier.cpu(), 'names': [names[k] for k in indices.cpu().tolist()],
                            'config': config, 'seed': seed}, savedir/f'seed_{seed}.pt')
            np.savez_compressed(OUT/f'predictions_{group}.npz', predictions=np.stack(predictions), labels=labels)
            results[group] = {'id': selection['id'], 'config': config, **summarize(scores), 'per_seed': scores,
                              'selected_names': len(indices), 'validation': {k: selection[k] for k in ['cACC_mean', 'sACC_mean']}}
            print(group, {k: v for k, v in results[group].items() if k != 'per_seed'}, flush=True)
    baseline = read_json(REFERENCE/'summary.json')
    write_json(OUT/'test_results.json', {'stamp': stamp(), 'frozen_selection_sha256': sha256(OUT/'frozen_selection.json'),
                                       'test_images': len(labels), 'results': results, 'reference': baseline['metrics'],
                                       'test_encoding_seconds': encoding_seconds, 'api_calls': 0,
                                       'supervised_validation_tuning': True, 'fresh_vlm_generation': True,
                                       'comparable_to_table1': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'select', 'test'])
    args = parser.parse_args()
    {'prepare': prepare, 'select': select, 'test': test}[args.stage]()

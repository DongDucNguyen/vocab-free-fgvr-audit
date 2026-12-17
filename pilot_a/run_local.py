"""Local-only code-faithful FiNDR evaluation, with reusable image features.

Differences from upstream: stable sample/name order, bounded batches, per-run seeds,
Windows paths, cached features; see docs/PILOT_A_ANALYSIS.md.
"""
import argparse
import gc
import hashlib
import json
import time
import platform

from .common import ROOT, COMMIT, read_json, write_json, sha256, published_path, vocabulary, deny_network


def transforms_for(dataset, augmentation=False, plain=False):
    from torchvision import transforms as T
    norm = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    if dataset == 'pets' and not (augmentation or plain):
        norm = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    operations = [T.Resize(240 if (augmentation or plain) else 224, interpolation=T.InterpolationMode.BICUBIC),
                  T.RandomCrop(224, padding=16) if augmentation else T.CenterCrop(224)]
    if augmentation:
        operations.append(T.RandomHorizontalFlip(0.5))
    return T.Compose(operations + [T.ToTensor(), T.Normalize(*norm)])


def load_clip(name, device):
    import clip
    path = ROOT / 'assets/models' / (name.replace('/', '-').replace('ViT-', 'ViT-') + '.pt')
    if not path.is_file():
        raise FileNotFoundError(f'{path}; run scripts/download_assets.py --only models first')
    model, _ = clip.load(str(path), device=device, jit=False)
    model.eval().requires_grad_(False)
    return model


def text_features(model, names, device, batch_size=64):
    import clip
    import torch
    import torch.nn.functional as F
    # Upstream encodes the full vocabulary together. Preserve this batch shape:
    # FP16 rounding can change near-tied L/14 votes.
    return F.normalize(model.encode_text(clip.tokenize(names).to(device)), dim=1)


def image_features(model, rows, transform, device, batch_size):
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm
    output = []
    for start in tqdm(range(0, len(rows), batch_size), desc='Images'):
        tensors = []
        for row in rows[start:start+batch_size]:
            with Image.open(ROOT / row['path']) as image:
                tensors.append(transform(image.convert('RGB')))
        batch = torch.stack(tensors).to(device)
        output.append(F.normalize(model.encode_image(batch), dim=1).cpu())
    return torch.cat(output)


def augmented_features(model, rows, dataset, device, batch_size, seed):
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm
    torch.manual_seed(seed)
    plain, aug = transforms_for(dataset, plain=True), transforms_for(dataset, augmentation=True)
    result, pending = [], []
    for row in tqdm(rows, desc=f'11 views/image seed={seed}'):
        with Image.open(ROOT / row['path']) as image:
            image = image.convert('RGB')
            pending.append(plain(image))
            pending.extend(aug(image) for _ in range(10))
        while len(pending) >= batch_size:
            batch = torch.stack(pending[:batch_size]).to(device)
            result.append(F.normalize(model.encode_image(batch), dim=1).cpu())
            pending = pending[batch_size:]
    if pending:
        batch = torch.stack(pending).to(device)
        result.append(F.normalize(model.encode_image(batch), dim=1).cpu())
    return torch.cat(result).reshape(len(rows), 11, -1)


def combine(text, views, assignments, alpha=0.7):
    import torch
    selected = torch.unique(assignments, sorted=True)
    classifier = torch.stack([alpha * text[k] + (1-alpha) * views[assignments == k].flatten(0, 1).mean(0)
                              for k in selected])
    # Deliberately NOT normalized after mixing: matches released eval.py.
    return classifier, selected


def cache_tensor(path, compute):
    import torch
    if path.is_file():
        return torch.load(path, map_location='cpu', weights_only=True)
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)
    return value


def feature_signature(manifest_path, device):
    import torch
    code_hash = sha256(__file__)
    model_hashes = {p.name: sha256(p) for p in (ROOT / 'assets/models').glob('*.pt')}
    signature = hashlib.sha256(json.dumps([sha256(manifest_path), code_hash, model_hashes, torch.__version__, device]).encode()).hexdigest()[:16]
    return signature, code_hash, model_hashes


def validate_manifest(manifest):
    discovery = manifest['discovery']
    test = manifest['test']
    if not discovery or not test:
        raise ValueError('Discovery and test must both be nonempty')
    dpaths = [r['path'] for r in discovery]
    tpaths = [r['path'] for r in test]
    if len(set(dpaths)) != len(dpaths) or len(set(tpaths)) != len(tpaths):
        raise ValueError('Duplicate image paths')
    if set(dpaths) & set(tpaths):
        raise ValueError('Discovery/test overlap: refuse evaluation')
    for row in discovery:
        if sha256(ROOT / row['path']) != row['sha256']:
            raise ValueError(f'Discovery image changed: {row["path"]}')


def precompute(dataset, runs=10, batch_size=32):
    deny_network()
    import torch
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    manifest_path = ROOT / f'outputs/manifests/{dataset}.json'
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    signature, code_hash, model_hashes = feature_signature(manifest_path, device)
    feature_dir = ROOT / f'outputs/features/{dataset}/{signature}'
    with torch.inference_mode():
        voter = load_clip('ViT-L/14', device)
        cache_tensor(feature_dir / 'discovery_L14.pt', lambda: image_features(voter, manifest['discovery'], transforms_for(dataset), device, 1))
        del voter
        if device == 'cuda':
            torch.cuda.empty_cache()
        base = load_clip('ViT-B/16', device)
        cache_tensor(feature_dir / 'test_B16.pt', lambda: image_features(base, manifest['test'], transforms_for(dataset), device, batch_size))
        for seed in range(1, runs+1):
            cache_tensor(feature_dir / f'discovery_B16_views_seed{seed}.pt', lambda: augmented_features(
                base, manifest['discovery'], dataset, device, batch_size, seed))
    write_json(ROOT / f'outputs/audit/{dataset}_precomputed.json', {
        'dataset': dataset, 'runs': runs, 'features_signature': signature, 'api_calls_made': 0,
        'network_disabled': True, 'manifest_sha256': sha256(manifest_path),
        'code_sha256': code_hash, 'model_sha256': model_hashes,
        'status': 'image_features_ready_waiting_for_vlm_names'})


def evaluate(dataset, runs=10, batch_size=32, records_path=None, tag='published', manifest_path=None):
    deny_network()
    import numpy as np
    import torch
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    from sentence_transformers import SentenceTransformer
    from .metrics import clustering_accuracy, semantic_score
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    start = time.time()
    manifest_path = manifest_path or ROOT / f'outputs/manifests/{dataset}.json'
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    records_path = records_path or published_path(dataset)
    records = read_json(records_path)
    expected = {r['key'] for r in manifest['discovery']}
    if set(records) != expected:
        raise ValueError('VLM response keys must exactly match the frozen discovery manifest')
    names, gt = vocabulary(records), manifest['class_names']
    if not names:
        raise ValueError('Empty vocabulary')
    # Hash all local code + weights + manifest to prevent stale feature reuse.
    signature, code_hash, model_hashes = feature_signature(manifest_path, device)
    feature_dir = ROOT / f'outputs/features/{dataset}/{signature}'
    output_dir = ROOT / f'outputs/results/{dataset}/{tag}'
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = np.array([r['label'] for r in manifest['test']])
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    pred_sem = semantic.encode(names, normalize_embeddings=True, convert_to_numpy=True)
    gt_sem = semantic.encode(gt, normalize_embeddings=True, convert_to_numpy=True)
    del semantic
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    def metrics(prediction):
        return {'cACC': 100 * clustering_accuracy(prediction, labels),
                'sACC': 100 * semantic_score(prediction, labels, pred_sem, gt_sem),
                'NMI': 100 * normalized_mutual_info_score(labels, prediction),
                'ARI': 100 * adjusted_rand_score(labels, prediction)}
    with torch.inference_mode():
        print(f'{dataset}: local CLIP L/14, {len(names)} candidate names', flush=True)
        voter = load_clip('ViT-L/14', device)
        vote_text = text_features(voter, names, device)
        vote_images = cache_tensor(feature_dir / 'discovery_L14.pt', lambda: image_features(
            voter, manifest['discovery'], transforms_for(dataset), device, 1))
        # Preserve the per-image matmul shape of upstream, too.
        assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in vote_images])
        del voter, vote_text, vote_images
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
        base = load_clip('ViT-B/16', device)
        text = text_features(base, names, device)
        gt_text = text_features(base, gt, device)
        test = cache_tensor(feature_dir / 'test_B16.pt', lambda: image_features(
            base, manifest['test'], transforms_for(dataset), device, batch_size)).to(device)
        gt_pred = (test @ gt_text.T).argmax(1).cpu().numpy()
        baseline = {'cACC': 100 * clustering_accuracy(gt_pred, labels),
                    'sACC': 100 * semantic_score(gt_pred, labels, gt_sem, gt_sem),
                    'exact_top1_accuracy': 100 * float((gt_pred == labels).mean())}
        write_json(output_dir / 'baseline_clip_gt.json', baseline)
        run_results = []
        for run in range(runs):
            seed = run + 1
            views = cache_tensor(feature_dir / f'discovery_B16_views_seed{seed}.pt', lambda: augmented_features(
                base, manifest['discovery'], dataset, device, batch_size, seed)).to(device)
            classifier, selected = combine(text, views, assignments)
            pred_local = (test @ classifier.T).argmax(1)
            prediction = selected[pred_local].cpu().numpy()
            result = dict(run=run + 1, seed=seed, selected_names=len(selected), **metrics(prediction))
            run_results.append(result)
            write_json(output_dir / f'run_{run+1:02d}.json', result)
            np.savez_compressed(output_dir / f'predictions_{run+1:02d}.npz', predictions=prediction, labels=labels)
            target = ROOT / f'outputs/classifiers/{dataset}/{tag}'
            target.mkdir(parents=True, exist_ok=True)
            torch.save({'classifier': classifier.cpu(), 'names': [names[i] for i in selected.cpu().tolist()],
                        'seed': seed, 'alpha': 0.7, 'normalize_classifier': False}, target / f'run_{run+1:02d}.pt')
            print(result, flush=True)
            del views, classifier
        reference = {'birds': {'cACC': 58.8, 'sACC': 76.9}, 'pets': {'cACC': 86.5, 'sACC': 83.7}}[dataset]
        aggregate = {k: {'mean': float(np.mean([r[k] for r in run_results])),
                         'std_sample': float(np.std([r[k] for r in run_results], ddof=1)) if runs > 1 else None}
                     for k in ['cACC', 'sACC', 'NMI', 'ARI']}
        comparable = manifest['provenance'].get('comparable_to_table1', True)
        result = {'dataset': dataset, 'tag': tag, 'runs': runs, 'upstream_commit': COMMIT,
                  'vlm_source': 'author_published_outputs' if records_path == published_path(dataset) else 'imported_outputs',
                  'api_calls_made': 0, 'network_disabled': True, 'metrics': aggregate, 'reference_table1': reference,
                  'comparable_to_table1': comparable,
                  'cACC_absolute_difference': abs(aggregate['cACC']['mean'] - reference['cACC']) if comparable else None,
                  'within_1_5_points': abs(aggregate['cACC']['mean'] - reference['cACC']) <= 1.5 if comparable else None,
                  'data_provenance': manifest['provenance'],
                  'baseline': baseline, 'candidate_names': len(names), 'selected_names': int(len(selected)),
                  'elapsed_seconds': time.time()-start, 'python': platform.python_version(), 'torch': torch.__version__,
                  'device': torch.cuda.get_device_name(0) if device == 'cuda' else device,
                  'manifest_sha256': sha256(manifest_path), 'records_sha256': sha256(records_path),
                  'code_sha256': code_hash, 'clip_sha256': model_hashes, 'features_signature': signature,
                  'models_provenance_sha256': sha256(ROOT / 'assets/models/provenance.json'),
                  'limitations': ['Published VLM outputs reused; no fresh VLM reproduction.',
                                  'Stable ordering and independent augmentation seeds differ from upstream RNG stream.',
                                  'Modern CUDA/PyTorch required by RTX 5070 Ti.']}
        write_json(output_dir / 'summary.json', result)
        write_json(output_dir / 'vocabulary.json', {'candidates': names, 'selected': [names[i] for i in selected.cpu().tolist()],
                                                   'assignments': assignments.cpu().tolist()})
        print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['birds', 'pets'], required=True)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--records')
    parser.add_argument('--tag', default='published')
    parser.add_argument('--manifest')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.runs < 1 or args.batch_size < 1:
        parser.error('runs and batch-size must be positive')
    if not args.tag.replace('_', '').replace('-', '').isalnum():
        parser.error('tag must contain only letters, digits, hyphens or underscores')
    if args.records and args.tag == 'published':
        parser.error('Custom records require a distinct --tag')
    if args.prepare_only:
        precompute(args.dataset, args.runs, args.batch_size)
    else:
        evaluate(args.dataset, args.runs, args.batch_size, args.records, args.tag, args.manifest)

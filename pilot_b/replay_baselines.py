"""Pilot B, week 3: local replay of FineR and E-FineR on Flowers-102 / Cars-196 with the
names their authors published, scored with paper sACC, multi-name sACC and name acceptance.

FineR  (upstream/FineR grouping.py, commit in week3 README): names from
       experiments/<ds>/guess/<x>_llm_gussed_names_3.json; L/14 voting with raw names;
       B/16 raw-name text; TTA from FineR data/utils.py (ImageNet mean/std, RandomChoice of
       crops / colour / geometric ops); alpha 0.7; unnormalised mix.
E-FineR (upstream/E-FineR eval.py, run/eval_<ds>.sh): same names; voting text and classifier
       text = normalised mean of the in-context sentences of each name (CLIP encoders);
       TTA = FiNDR's (identical data/utils.py); alpha 0.7; config expts/ (ViT-B/16).
Both use the same discovery images and test split as pilot_b/replay.py, so the L/14 discovery
features, B/16 test features and (for E-FineR) the B/16 TTA views are reused from its cache.
No network, no LLM/VLM calls.

    python -m pilot_b.replay_baselines --dataset flowers|cars|all --method finer|efiner|all
"""
import argparse
import gc
import json
import platform
import random
import time

from pilot_a.common import ROOT, read_json, write_json, sha256, deny_network
from pilot_a.run_local import load_clip, text_features, combine, cache_tensor, validate_manifest
from pilot_b.replay import Scorer

UP = {'finer': ROOT / 'upstream/FineR', 'efiner': ROOT / 'upstream/E-FineR'}
NAMES = {'flowers': 'experiments/flower102/guess/flower_llm_gussed_names_3.json',
         'cars': 'experiments/car196/guess/car_llm_gussed_names_3.json'}
SENTENCES = {'flowers': 'data/incontext_sentences/flowers/flowers_guessed_100.json',
             'cars': 'data/incontext_sentences/cars/cars_guessed_100.json'}
TABLE1 = {'flowers': {'finer': {'cACC': 63.8, 'sACC': 51.3}, 'efiner': {'cACC': 64.8, 'sACC': 54.0}},
          'cars': {'finer': {'cACC': 49.2, 'sACC': 63.5}, 'efiner': {'cACC': 51.2, 'sACC': 64.0}}}


def finer_transforms():
    """Verbatim copy of upstream/FineR/data/utils.py plain_augmentation / tta (n_px=224)."""
    import torchvision.transforms as T
    imagenet = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    plain = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                       lambda image: image.convert('RGB'), T.ToTensor(), T.Normalize(*imagenet)])
    aug = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        lambda image: image.convert('RGB'),
        T.RandomChoice([T.CenterCrop(224), T.RandomCrop(224, padding=16), T.RandomResizedCrop(224, (0.5, 1.0))]),
        T.RandomChoice([T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.5),
                        T.RandomApply([T.RandomAdjustSharpness(sharpness_factor=2)], p=0.5)]),
        T.RandomChoice([T.RandomApply([T.RandomHorizontalFlip()], p=0.6),
                        T.RandomApply([T.RandomRotation(30)], p=0.6),
                        T.RandomApply([T.RandomPerspective()], p=0.6)]),
        T.ToTensor(), T.Normalize(*imagenet)])
    return plain, aug


def finer_views(model, rows, device, batch_size, seed):
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm
    torch.manual_seed(seed)
    random.seed(seed)  # RandomChoice draws from Python's random module
    plain, aug = finer_transforms()
    result, pending = [], []
    for row in tqdm(rows, desc=f'FineR 11 views seed={seed}'):
        with Image.open(ROOT / row['path']) as image:
            image = image.convert('RGB')
            pending.append(plain(image))
            pending.extend(aug(image) for _ in range(10))
        while len(pending) >= batch_size:
            result.append(F.normalize(model.encode_image(torch.stack(pending[:batch_size]).to(device)), dim=1).cpu())
            pending = pending[batch_size:]
    if pending:
        result.append(F.normalize(model.encode_image(torch.stack(pending).to(device)), dim=1).cpu())
    return torch.cat(result).reshape(len(rows), 11, -1)


def sentence_features(model, names, sentences, device):
    """E-FineR eval.py: per class, encode its sentences, normalise, average, normalise."""
    import clip
    import torch
    out = []
    for name in names:
        texts = sentences[name]  # all names are covered (checked in week3 README); no fallback path
        emb = model.encode_text(clip.tokenize(texts).to(device))
        emb = emb / emb.norm(dim=-1, keepdim=True)
        mean = emb.mean(dim=0)
        out.append(mean / mean.norm())
    return torch.stack(out)


def evaluate(dataset, method, runs=10, batch_size=64):
    deny_network()
    import numpy as np
    import torch
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    from sentence_transformers import SentenceTransformer
    from pilot_a.metrics import clustering_accuracy
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    start = time.time()
    manifest_path = ROOT / f'outputs/manifests/{dataset}_published.json'
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    findr = read_json(ROOT / f'outputs/pilot_b/replay/{dataset}/summary.json')
    if findr['manifest_sha256'] != sha256(manifest_path):
        raise ValueError('FiNDR replay used a different manifest; rerun pilot_b.replay first')
    feature_dir = ROOT / f'outputs/features/pilot_b/{dataset}/{findr["features_signature"]}'
    names_path = UP['finer'] / NAMES[dataset]
    names = [n.strip() for n in read_json(names_path)]  # unify_cnames; upstream keeps file order
    if len(set(names)) != len(names):
        raise ValueError('duplicate names')
    gt = manifest['class_names']
    labels = np.array([r['label'] for r in manifest['test']])
    out_dir = ROOT / f'outputs/pilot_b/replay_{method}/{dataset}'
    out_dir.mkdir(parents=True, exist_ok=True)
    sentences_path = UP['efiner'] / SENTENCES[dataset]
    sentences = read_json(sentences_path) if method == 'efiner' else None

    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    scorer = Scorer(dataset, gt, semantic)

    def metrics(pred_idx):
        scores, cats = scorer.score(names, pred_idx, labels)
        if dataset == 'cars':
            scores['sACC_upstream_label_minus1'] = scorer.single(names, pred_idx, (labels - 1) % len(gt))
        return {'cACC': 100 * clustering_accuracy(pred_idx, labels), **scores,
                'NMI': 100 * normalized_mutual_info_score(labels, pred_idx),
                'ARI': 100 * adjusted_rand_score(labels, pred_idx)}, cats

    with torch.inference_mode():
        print(f'{method} {dataset}: {len(names)} names', flush=True)
        voter = load_clip('ViT-L/14', device)
        vote_text = (sentence_features(voter, names, sentences, device) if method == 'efiner'
                     else text_features(voter, names, device))
        vote_images = torch.load(feature_dir / 'discovery_L14.pt', map_location='cpu', weights_only=True)
        assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in vote_images])
        del voter, vote_text
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
        base = load_clip('ViT-B/16', device)
        text = (sentence_features(base, names, sentences, device) if method == 'efiner'
                else text_features(base, names, device))
        test = torch.load(feature_dir / 'test_B16.pt', map_location='cpu', weights_only=True).to(device)
        run_results = []
        for seed in range(1, runs + 1):
            if method == 'efiner':
                views = torch.load(feature_dir / f'discovery_B16_views_seed{seed}.pt', map_location='cpu', weights_only=True)
            else:
                views = cache_tensor(feature_dir / f'finer_B16_views_seed{seed}.pt', lambda: finer_views(
                    base, manifest['discovery'], device, batch_size, seed))
            classifier, selected = combine(text, views.to(device), assignments)
            prediction = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
            result, cats = metrics(prediction)
            result = dict(run=seed, seed=seed, selected_names=len(selected), **result)
            run_results.append(result)
            write_json(out_dir / f'run_{seed:02d}.json', dict(result, categories=cats))
            np.savez_compressed(out_dir / f'predictions_{seed:02d}.npz', predictions=prediction, labels=labels)
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in result.items()}, flush=True)
    keys = [k for k in run_results[0] if k not in ('run', 'seed', 'selected_names')]
    aggregate = {k: {'mean': float(np.mean([r[k] for r in run_results])),
                     'std_sample': float(np.std([r[k] for r in run_results], ddof=1)) if runs > 1 else None} for k in keys}
    ref = TABLE1[dataset][method]
    summary = {
        'dataset': dataset, 'method': method, 'runs': runs, 'api_calls_made': 0, 'network_disabled': True,
        'names_source': str(names_path.relative_to(ROOT)).replace('\\', '/'), 'names_sha256': sha256(names_path),
        'sentences_source': str(sentences_path.relative_to(ROOT)).replace('\\', '/') if sentences else None,
        'sentences_sha256': sha256(sentences_path) if sentences else None,
        'upstream_commits': {'FineR': '6a98db0a487726f1b2ccb2fdc982af0882e766d5',
                             'E-FineR': '341559586366d4cde59dc4b7331b92e1208675aa'},
        'metrics': aggregate, 'reference_table1': ref,
        'cACC_absolute_difference': abs(aggregate['cACC']['mean'] - ref['cACC']),
        'within_1_5_points': abs(aggregate['cACC']['mean'] - ref['cACC']) <= 1.5,
        'candidate_names': len(names), 'selected_names': [r['selected_names'] for r in run_results],
        'test_images': int(len(labels)), 'features_reused_from': str(feature_dir.relative_to(ROOT)).replace('\\', '/'),
        'elapsed_seconds': time.time() - start, 'python': platform.python_version(), 'torch': torch.__version__,
        'device': torch.cuda.get_device_name(0) if device == 'cuda' else device,
        'code_sha256': {'pilot_b/replay_baselines.py': sha256(__file__), 'pilot_b/replay.py': sha256(ROOT / 'pilot_b/replay.py'),
                        'pilot_a/run_local.py': sha256(ROOT / 'pilot_a/run_local.py')},
        'limitations': ['Discovery images: the FiNDR authors set (FineR describe keys are class_index, not file names, '
                        'so identity with the FineR discovery set cannot be checked directly).',
                        'Stable seeds differ from upstream RNG stream.']}
    write_json(out_dir / 'summary.json', summary)
    write_json(out_dir / 'vocabulary.json', {'candidates': names, 'assignments': assignments.cpu().tolist()})
    print(json.dumps({k: summary[k] for k in ['metrics', 'reference_table1', 'within_1_5_points']}, indent=1), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['flowers', 'cars', 'all'], required=True)
    parser.add_argument('--method', choices=['finer', 'efiner', 'all'], required=True)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    for m in ['finer', 'efiner'] if args.method == 'all' else [args.method]:
        for ds in ['flowers', 'cars'] if args.dataset == 'all' else [args.dataset]:
            evaluate(ds, m, args.runs, args.batch_size)

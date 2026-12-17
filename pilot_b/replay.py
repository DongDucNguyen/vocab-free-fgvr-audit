"""Pilot B: local FiNDR replay + CLIP-with-GT-names baseline on Flowers-102 and Cars-196,
scored with the single-name sACC of the paper AND with multi-name sACC from the synonym lists.

Same classifier as pilot_a/run_local.py (imported, not modified): L/14 voting on the published
discovery images, B/16 raw-name text + 11-view TTA prototypes, alpha 0.7, unnormalised mix,
10 seeds. Flowers/Cars follow the Pets normalisation rule of upstream (data/flower102.py and
data/car196.py use ImageNet mean/std for discovery voting and test; TTA uses CLIP mean/std), so
transforms_for('pets', ...) is reused. No network, no VLM/API calls.

    python -m pilot_b.replay --dataset flowers|cars|all [--runs 10] [--batch-size 64]
"""
import argparse
import gc
import hashlib
import importlib
import json
import platform
import time

from pilot_a.common import ROOT, COMMIT, UPSTREAM, read_json, write_json, sha256, vocabulary, deny_network
from pilot_a.run_local import (load_clip, text_features, image_features, augmented_features, combine,
                               cache_tensor, validate_manifest, transforms_for)
from pilot_b.matching import car_category, flower_category

PUBLISHED = {'flowers': UPSTREAM / 'data/guessed_classnames/flower102/flowers_qwen.json',
             'cars': UPSTREAM / 'data/guessed_classnames/car196/cars_qwen.json'}
TABLE1 = {'flowers': {'FiNDR': {'cACC': 79.8, 'sACC': 56.5}, 'CLIP_GT': {'cACC': 69.7, 'sACC': 77.8}},
          'cars': {'FiNDR': {'cACC': 56.1, 'sACC': 64.4}, 'CLIP_GT': {'cACC': 63.1, 'sACC': 66.3}}}
ACCEPTED = {'dung', 'dong_nghia'}
FEATURES_VERSION = 'pilot_b_features_v1'


def synonym_entries(dataset, version):
    suffix = '' if version == 'v1' else '_' + version
    module = importlib.import_module(f'pilot_b.{dataset}_synonyms{suffix}')
    return module.FLOWERS if dataset == 'flowers' else module.CARS


def accepted_names(dataset, entry):
    # Same definition as scripts/pilot_b_synonyms.py (sbert_multi).
    if dataset == 'flowers':
        return [entry['class']] + entry['scientific'] + entry['common']
    return [entry['class']] + entry['alt_names']


def category(dataset, entries, label, name):
    if dataset == 'flowers':
        return flower_category(entries[label], name, [e for i, e in enumerate(entries) if i != label])[0]
    return car_category(entries[label], name)[0]


class Scorer:
    """Name-level scores against the GT class: single-name cosine (paper sACC), multi-name cosine
    (max over GT + accepted synonyms) and the rule-based category, for v1 and v2 lists."""

    def __init__(self, dataset, gt_names, semantic, versions=('v1', 'v2')):
        import numpy as np
        self.np, self.dataset, self.gt = np, dataset, gt_names
        self.lists = {v: synonym_entries(dataset, v) for v in versions}
        for v, entries in self.lists.items():
            if [e['class'].strip() for e in entries] != [g.strip() for g in gt_names]:
                raise ValueError(f'{dataset} {v}: synonym list order differs from upstream class names')
        self.semantic = semantic
        self.gt_emb = self.encode(gt_names)
        self.accepted = {v: [self.encode(accepted_names(dataset, e)) for e in entries]
                         for v, entries in self.lists.items()}
        self.cat_cache = {}

    def encode(self, texts):
        return self.semantic.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, batch_size=128)

    def single(self, pred_names, pred_idx, labels):
        emb = self.encode(pred_names)
        return 100 * float(self.np.einsum('ij,ij->i', emb[pred_idx], self.gt_emb[labels]).mean())

    def score(self, pred_names, pred_idx, labels):
        """pred_names: vocabulary list; pred_idx[i] indexes it; labels[i] is the GT class."""
        np = self.np
        emb = self.encode(pred_names)
        pairs, inverse = np.unique(np.stack([pred_idx, labels], 1), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        single = np.einsum('ij,ij->i', emb[pairs[:, 0]], self.gt_emb[pairs[:, 1]])
        out = {'sACC': 100 * float(single[inverse].mean())}
        cats = {}
        for v, entries in self.lists.items():
            multi = np.array([float((self.accepted[v][y] @ emb[p]).max()) for p, y in pairs])
            out[f'sACC_multi_{v}'] = 100 * float(multi[inverse].mean())
            pc = []
            for p, y in pairs:
                key = (v, pred_names[p], int(y))
                if key not in self.cat_cache:
                    self.cat_cache[key] = category(self.dataset, entries, int(y), pred_names[p])
                pc.append(self.cat_cache[key])
            pc = np.array(pc)[inverse]
            out[f'name_accept_{v}'] = 100 * float(np.isin(pc, list(ACCEPTED)).mean())
            values, counts = np.unique(pc, return_counts=True)
            cats[v] = {str(c): 100 * int(n) / len(pc) for c, n in zip(values, counts)}
        return out, cats


def evaluate(dataset, runs=10, batch_size=64):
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
    records = read_json(PUBLISHED[dataset])
    if set(records) != {r['key'] for r in manifest['discovery']}:
        raise ValueError('Published keys must exactly match the discovery manifest')
    names, gt = vocabulary(records), manifest['class_names']
    labels = np.array([r['label'] for r in manifest['test']])
    model_hashes = {p.name: sha256(p) for p in (ROOT / 'assets/models').glob('*.pt')}
    signature = hashlib.sha256(json.dumps([sha256(manifest_path), sha256(ROOT / 'pilot_a/run_local.py'), model_hashes,
                                           torch.__version__, device, FEATURES_VERSION]).encode()).hexdigest()[:16]
    feature_dir = ROOT / f'outputs/features/pilot_b/{dataset}/{signature}'
    out_dir = ROOT / f'outputs/pilot_b/replay/{dataset}'
    out_dir.mkdir(parents=True, exist_ok=True)
    tf_eval = transforms_for('pets')  # ImageNet mean/std, as upstream flower102/car196 _transform

    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    scorer = Scorer(dataset, gt, semantic)

    def metrics(pred_idx, vocab):
        scores, cats = scorer.score(vocab, pred_idx, labels)
        if dataset == 'cars':
            # Upstream data/car196.py subtracts 1 from the label twice (line 100 and line 111), so its
            # sACC compares each prediction with the name of class (label - 1). Reproduce for reference.
            scores['sACC_upstream_label_minus1'] = scorer.single(vocab, pred_idx, (labels - 1) % len(gt))
        return {'cACC': 100 * clustering_accuracy(pred_idx, labels), **scores,
                'NMI': 100 * normalized_mutual_info_score(labels, pred_idx),
                'ARI': 100 * adjusted_rand_score(labels, pred_idx)}, cats

    with torch.inference_mode():
        print(f'{dataset}: {len(names)} candidate names, {len(manifest["discovery"])} discovery, {len(labels)} test', flush=True)
        voter = load_clip('ViT-L/14', device)
        vote_text = text_features(voter, names, device)
        vote_images = cache_tensor(feature_dir / 'discovery_L14.pt', lambda: image_features(
            voter, manifest['discovery'], tf_eval, device, 1))
        assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in vote_images])
        del voter, vote_text, vote_images
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
        base = load_clip('ViT-B/16', device)
        text = text_features(base, names, device)
        gt_text = text_features(base, gt, device)
        test = cache_tensor(feature_dir / 'test_B16.pt', lambda: image_features(
            base, manifest['test'], tf_eval, device, batch_size)).to(device)
        gt_pred = (test @ gt_text.T).argmax(1).cpu().numpy()
        baseline, baseline_cats = metrics(gt_pred, gt)
        baseline['exact_top1_accuracy'] = 100 * float((gt_pred == labels).mean())
        write_json(out_dir / 'baseline_clip_gt.json', {'metrics': baseline, 'categories': baseline_cats})
        np.savez_compressed(out_dir / 'predictions_clip_gt.npz', predictions=gt_pred, labels=labels)
        run_results = []
        for run in range(runs):
            seed = run + 1
            views = cache_tensor(feature_dir / f'discovery_B16_views_seed{seed}.pt', lambda: augmented_features(
                base, manifest['discovery'], 'pets', device, batch_size, seed)).to(device)
            classifier, selected = combine(text, views, assignments)
            prediction = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
            result, cats = metrics(prediction, names)
            result = dict(run=seed, seed=seed, selected_names=len(selected), **result)
            run_results.append(result)
            write_json(out_dir / f'run_{seed:02d}.json', dict(result, categories=cats))
            np.savez_compressed(out_dir / f'predictions_{seed:02d}.npz', predictions=prediction, labels=labels)
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in result.items()}, flush=True)
            del views, classifier
    keys = [k for k in run_results[0] if k not in ('run', 'seed', 'selected_names')]
    aggregate = {k: {'mean': float(np.mean([r[k] for r in run_results])),
                     'std_sample': float(np.std([r[k] for r in run_results], ddof=1)) if runs > 1 else None} for k in keys}
    ref = TABLE1[dataset]
    summary = {
        'dataset': dataset, 'runs': runs, 'upstream_commit': COMMIT, 'vlm_source': 'author_published_outputs',
        'api_calls_made': 0, 'network_disabled': True, 'comparable_to_table1': True,
        'metrics': aggregate, 'baseline_clip_gt': baseline, 'reference_table1': ref,
        'cACC_absolute_difference': abs(aggregate['cACC']['mean'] - ref['FiNDR']['cACC']),
        'within_1_5_points': abs(aggregate['cACC']['mean'] - ref['FiNDR']['cACC']) <= 1.5,
        'baseline_cACC_absolute_difference': abs(baseline['cACC'] - ref['CLIP_GT']['cACC']),
        'candidate_names': len(names), 'selected_names': [r['selected_names'] for r in run_results],
        'discovery_images': len(manifest['discovery']), 'test_images': int(len(labels)),
        'multi_name_definition': 'max SBERT cosine over GT name + accepted synonyms (flowers: class+scientific+common; '
                                 'cars: class+alt_names); name_accept = rule category dung/dong_nghia',
        'elapsed_seconds': time.time() - start, 'python': platform.python_version(), 'torch': torch.__version__,
        'device': torch.cuda.get_device_name(0) if device == 'cuda' else device,
        'manifest_sha256': sha256(manifest_path), 'records_sha256': sha256(PUBLISHED[dataset]),
        'code_sha256': {'pilot_b/replay.py': sha256(__file__), 'pilot_a/run_local.py': sha256(ROOT / 'pilot_a/run_local.py'),
                        'pilot_b/matching.py': sha256(ROOT / 'pilot_b/matching.py')},
        'clip_sha256': model_hashes, 'features_signature': signature,
        'limitations': ['Published VLM outputs reused; no fresh VLM reproduction.',
                        'Synonym lists are AI-authored (v2 cross-checked with Wikidata/Wikipedia), not expert-reviewed.',
                        'Stable ordering and independent augmentation seeds differ from upstream RNG stream.']}
    write_json(out_dir / 'summary.json', summary)
    write_json(out_dir / 'vocabulary.json', {'candidates': names, 'assignments': assignments.cpu().tolist()})
    print(json.dumps({k: summary[k] for k in ['metrics', 'baseline_clip_gt', 'within_1_5_points']}, indent=1), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['flowers', 'cars', 'all'], required=True)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    for ds in ['flowers', 'cars'] if args.dataset == 'all' else [args.dataset]:
        evaluate(ds, args.runs, args.batch_size)

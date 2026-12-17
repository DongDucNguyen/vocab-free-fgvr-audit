"""Pilot C (offline part): how does FiNDR behave when the discovery set is NOT 3 balanced
images per class? No VLM/API call: the names are the authors' published per-image Qwen
outputs, so a smaller / imbalanced discovery set is simulated by dropping discovery images
(and therefore their names). Everything downstream is the replayed FiNDR pipeline
(pilot_a/run_local.py, imported unchanged): L/14 voting of the KEPT images over the names of
the KEPT images, B/16 text + 11-view prototypes of the kept images, alpha 0.7.

FiNDR never uses the number of classes K (the vocabulary is whatever the kept images voted
for), so "K unknown" is already the default; what changes here is the class distribution.

Scenarios (each 10 draws; draw d uses augmentation seed d and its own subset RNG):
  balanced_3     all 3 images/class (= the paper setting; reproduces the replay)
  balanced_2/1   2 or 1 image/class
  missing_10/25/50  that share of classes has NO discovery image; others keep 3
  longtail_3210  classes split in quarters with 3/2/1/0 images

Reference per draw: CLIP with the GT names of the classes that HAVE a discovery image
("CLIP_seen"), i.e. an oracle that knows exactly the discovered classes, and CLIP with all
GT names (fixed). Outputs: outputs/pilot_c/offline_discovery/. No network.

    python -m pilot_c.offline_discovery --dataset flowers|cars|pets|all [--draws 10]
"""
import argparse
import json
import time
from collections import defaultdict

from pilot_a.common import ROOT, read_json, write_json, sha256, published_path, top1, deny_network
from pilot_a.run_local import load_clip, text_features, combine, feature_signature
from pilot_b.replay import Scorer, category, ACCEPTED

SEED = 20261125
OUT = ROOT / 'outputs/pilot_c/offline_discovery'
SCENARIOS = ['balanced_3', 'balanced_2', 'balanced_1', 'missing_10', 'missing_25', 'missing_50', 'longtail_3210']
RECORDS = {'flowers': ROOT / 'upstream/FiNDR/data/guessed_classnames/flower102/flowers_qwen.json',
           'cars': ROOT / 'upstream/FiNDR/data/guessed_classnames/car196/cars_qwen.json'}


def class_counts(scenario, k, rng):
    import numpy as np
    if scenario.startswith('balanced_'):
        return np.full(k, int(scenario.split('_')[1]))
    if scenario.startswith('missing_'):
        counts = np.full(k, 3)
        counts[rng.permutation(k)[:round(k * int(scenario.split('_')[1]) / 100)]] = 0
        return counts
    if scenario == 'longtail_3210':
        order = rng.permutation(k)
        counts = np.zeros(k, dtype=int)
        for q, c in enumerate([3, 2, 1, 0]):
            counts[order[q * k // 4:(q + 1) * k // 4]] = c
        return counts
    raise ValueError(scenario)


def draw_subset(by_class, counts, rng):
    kept = []
    for c, idx in enumerate(by_class):
        kept.extend(rng.choice(idx, size=min(int(counts[c]), len(idx)), replace=False).tolist())
    return sorted(kept)


def feature_dir(dataset):
    if dataset == 'pets':
        return ROOT / f'outputs/features/pets/{feature_signature(ROOT / "outputs/manifests/pets.json", "cuda")[0]}'
    dirs = [p for p in (ROOT / f'outputs/features/pilot_b/{dataset}').iterdir() if p.is_dir()]
    if len(dirs) != 1:
        raise ValueError(f'expected one feature cache for {dataset}, found {dirs}')
    return dirs[0]


class NameScores:
    """Per-image name scores with cached SBERT embeddings: single cosine (paper sACC), multi-name
    cosine and rule acceptance with synonym list v2 (Flowers/Cars only)."""

    def __init__(self, dataset, gt, semantic, all_names):
        self.dataset, self.np = dataset, __import__('numpy')
        self.scorer = Scorer(dataset, gt, semantic, versions=('v2',)) if dataset != 'pets' else None
        enc = lambda t: semantic.encode(list(t), normalize_embeddings=True, convert_to_numpy=True, batch_size=128)
        self.gt_emb = self.scorer.gt_emb if self.scorer else enc(gt)
        names = sorted(set(all_names) | set(gt))
        self.emb = dict(zip(names, enc(names)))
        self.cats = {}

    def per_image(self, vocab, pred_idx, labels):
        np = self.np
        pairs, inv = np.unique(np.stack([pred_idx, labels], 1), axis=0, return_inverse=True)
        rows = []
        for p, y in pairs:
            e = self.emb[vocab[p]]
            row = [float(e @ self.gt_emb[y])]
            if self.scorer:
                key = (vocab[p], int(y))
                if key not in self.cats:
                    self.cats[key] = category(self.dataset, self.scorer.lists['v2'], int(y), vocab[p])
                row += [float((self.scorer.accepted['v2'][y] @ e).max()), float(self.cats[key] in ACCEPTED)]
            rows.append(row)
        return np.array(rows)[inv.reshape(-1)]


def evaluate(dataset, draws=10):
    deny_network()
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from pilot_a.metrics import clustering_accuracy
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda'
    start = time.time()
    manifest_path = ROOT / ('outputs/manifests/pets.json' if dataset == 'pets' else f'outputs/manifests/{dataset}_published.json')
    manifest = read_json(manifest_path)
    records_path = published_path('pets') if dataset == 'pets' else RECORDS[dataset]
    records = read_json(records_path)
    disc, gt = manifest['discovery'], manifest['class_names']
    k = len(gt)
    names_per_image = [top1(records[r['key']]) for r in disc]
    by_class = [[i for i, r in enumerate(disc) if r['label'] == c] for c in range(k)]
    if any(len(x) != 3 for x in by_class):
        raise ValueError('expected exactly 3 discovery images per class')
    labels = np.array([r['label'] for r in manifest['test']])
    fdir = feature_dir(dataset)
    vote_images = torch.load(fdir / 'discovery_L14.pt', weights_only=True).to(device)
    test = torch.load(fdir / 'test_B16.pt', weights_only=True).to(device)
    views = {s: torch.load(fdir / f'discovery_B16_views_seed{s}.pt', weights_only=True).to(device) for s in range(1, draws + 1)}
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    ns = NameScores(dataset, gt, semantic, [n for n in names_per_image if n])
    cols = ['sACC'] + (['sACC_multi', 'name_accept'] if dataset != 'pets' else [])

    def metrics(pred, vocab, seen_mask):
        values = ns.per_image(vocab, pred, labels)
        out = {'cACC': 100 * clustering_accuracy(pred, labels)}
        for j, c in enumerate(cols):
            out[c] = 100 * float(values[:, j].mean())
            if not seen_mask.all():
                out[c + '_seen_classes'] = 100 * float(values[seen_mask, j].mean())
                out[c + '_missing_classes'] = 100 * float(values[~seen_mask, j].mean())
        if not seen_mask.all():
            out['cACC_seen_classes'] = 100 * clustering_accuracy(pred[seen_mask], labels[seen_mask])
        return out

    rows = []
    with torch.inference_mode():
        voter, base = load_clip('ViT-L/14', device), load_clip('ViT-B/16', device)
        gt_text = text_features(base, gt, device)
        gt_logits = test @ gt_text.T
        clip_all_pred = gt_logits.argmax(1).cpu().numpy()
        clip_all = metrics(clip_all_pred, gt, np.ones(len(labels), bool))
        for si, scenario in enumerate(SCENARIOS):
            for d in range(1, draws + 1):
                rng = np.random.default_rng([SEED, si, d])
                counts = class_counts(scenario, k, rng)
                kept = draw_subset(by_class, counts, rng)
                kept_names = [names_per_image[i] for i in kept]
                vocab = sorted({n for n in kept_names if n is not None})
                # images whose VLM call failed have no name but still vote (as upstream)
                vote_text = text_features(voter, vocab, device)
                assignments = torch.cat([(vote_images[i].unsqueeze(0) @ vote_text.T).argmax(1) for i in kept])
                text = text_features(base, vocab, device)
                classifier, selected = combine(text, views[d][kept], assignments)
                pred = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
                seen = np.flatnonzero(counts > 0)
                seen_mask = np.isin(labels, seen)
                findr = metrics(pred, vocab, seen_mask)
                oracle_pred = seen[gt_logits[:, torch.as_tensor(seen, device=device)].argmax(1).cpu().numpy()]
                oracle = metrics(oracle_pred, gt, seen_mask)
                rows.append({'scenario': scenario, 'draw': d, 'aug_seed': d, 'discovery_images': len(kept),
                             'classes_with_images': int(len(seen)), 'candidate_names': len(vocab),
                             'selected_names': int(len(selected)), 'FiNDR': findr, 'CLIP_seen': oracle})
                print(scenario, d, len(kept), len(vocab), int(len(selected)),
                      {m: round(v, 2) for m, v in findr.items() if '_' not in m}, flush=True)
    summary = {'dataset': dataset, 'draws': draws, 'seed': SEED, 'api_calls': 0, 'network_disabled': True,
               'test_images': int(len(labels)), 'classes': k, 'CLIP_all_gt_names': clip_all,
               'scenarios': {}, 'elapsed_seconds': None,
               'records_sha256': sha256(records_path), 'manifest_sha256': sha256(manifest_path),
               'code_sha256': {'pilot_c/offline_discovery.py': sha256(__file__),
                               'pilot_a/run_local.py': sha256(ROOT / 'pilot_a/run_local.py')},
               'synonyms': None if dataset == 'pets' else 'v2'}
    for scenario in SCENARIOS:
        group = [r for r in rows if r['scenario'] == scenario]
        agg = defaultdict(dict)
        for field in ['discovery_images', 'classes_with_images', 'candidate_names', 'selected_names']:
            agg['setup'][field] = float(np.mean([r[field] for r in group]))
        for method in ['FiNDR', 'CLIP_seen']:
            for m in group[0][method]:
                v = np.array([r[method][m] for r in group])
                agg[method][m] = {'mean': float(v.mean()), 'std': float(v.std(ddof=1))}
        for m in group[0]['FiNDR']:
            v = np.array([r['FiNDR'][m] - r['CLIP_seen'][m] for r in group])
            agg['FiNDR_minus_CLIP_seen'][m] = {'mean': float(v.mean()), 'std': float(v.std(ddof=1))}
        summary['scenarios'][scenario] = dict(agg)
    summary['elapsed_seconds'] = time.time() - start
    out = OUT / dataset
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'summary.json', summary)
    write_json(out / 'draws.json', rows)
    return summary


def table(summaries):
    lines = []
    for ds, s in summaries.items():
        multi = ds != 'pets'
        lines.append(f'### {ds.capitalize()} ({s["classes"]} lớp, {s["test_images"]} ảnh test, {s["draws"]} lần rút)\n')
        lines.append('CLIP với toàn bộ tên đúng: cACC {:.2f}, sACC {:.2f}{}\n'.format(
            s['CLIP_all_gt_names']['cACC'], s['CLIP_all_gt_names']['sACC'],
            f', sACC đa tên {s["CLIP_all_gt_names"]["sACC_multi"]:.2f}' if multi else ''))
        head = '| Kịch bản | Ảnh KP | Lớp có ảnh | Tên giữ | FiNDR cACC | CLIP_seen cACC | FiNDR sACC | CLIP_seen sACC |'
        if multi:
            head += ' FiNDR đa tên | CLIP_seen đa tên | FiNDR − CLIP_seen đa tên |'
        lines.append(head)
        lines.append('|' + '---|' * (head.count('|') - 1))
        for sc, a in s['scenarios'].items():
            f, o, g = a['FiNDR'], a['CLIP_seen'], a['FiNDR_minus_CLIP_seen']
            pm = lambda x: f'{x["mean"]:.2f} ± {x["std"]:.2f}'
            row = (f'| {sc} | {a["setup"]["discovery_images"]:.0f} | {a["setup"]["classes_with_images"]:.0f} | '
                   f'{a["setup"]["selected_names"]:.0f} | {pm(f["cACC"])} | {pm(o["cACC"])} | {pm(f["sACC"])} | {pm(o["sACC"])} |')
            if multi:
                row += f' {pm(f["sACC_multi"])} | {pm(o["sACC_multi"])} | {pm(g["sACC_multi"])} |'
            lines.append(row)
        lines.append('')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['flowers', 'cars', 'pets', 'all'], required=True)
    parser.add_argument('--draws', type=int, default=10)
    args = parser.parse_args()
    done = {}
    for ds in ['flowers', 'cars', 'pets'] if args.dataset == 'all' else [args.dataset]:
        done[ds] = evaluate(ds, args.draws)
    if args.dataset == 'all':
        (OUT / 'tables.md').write_text(table(done), encoding='utf8')
        print(table(done))

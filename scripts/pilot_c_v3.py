"""Pilot C, method v3: v2 name consolidation + a cosine (row-normalised) FiNDR classifier. No API.

Why (analysis of 09/12/2026, outputs/pilot_c_v3_analysis/):
  * Oracle ceilings (labels used, analysis only), mean cACC gain over the 6 long-tail cells:
    perfect merge of names by discovery-image class +2.86; perfect VLM names for every discovery
    image +4.15. Image-verified merging (the idea proposed after v2) therefore cannot reach +3 on the
    primary endpoint even if it were perfect, so it is not run.
  * Upstream FiNDR does not normalise the mixed classifier rows alpha*text + (1-alpha)*mean(views)
    (released eval.py). The norm of a row then depends on how many and how varied its discovery
    images are, which the long-tailed sets make very uneven. On the development cells (Pets, Birds;
    alpha kept at 0.7, not tuned) normalising the rows gave +0.7 to +2.4 cACC.

Method v3 (fixed in `plan`, written to configs/pilot_c_v3.json before v3 is scored on Pl@ntNet or the
medicinal plants): exactly v2 "full" (scripts/pilot_c_v2.py: v1 per-image names, since the multi-image
metadata matched v1 everywhere; lexical consolidation; the LLM groups already returned in
outputs/pilot_c_v2/<dataset>/merge_call.json, applied as returned), then every classifier row is
L2-normalised before the test images are scored. Nothing else changes (L/14 votes, B/16 features,
10 augmentation seeds, alpha 0.7).
Primary endpoint as v2: mean cACC gain over FiNDR v1 on the 6 long-tail cells; passes if >= 3.0.
Ablation: normalisation alone (v1 names, no merge).
Development note: normalisation (alone) was tried on the 4 Pets/Birds cells before this protocol was
fixed; Pl@ntNet and the medicinal plants are the confirmation cells.

Stages: plan, eval, report.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, vocabulary, deny_network  # noqa: E402
from scripts.pilot_c_v2 import (CELLS, PRIMARY, THRESHOLD, OUT as V2_OUT, v1_paths, models, semantic_model,  # noqa: E402
                                Groups, lexical, apply_llm, canonical_map)

OUT = ROOT / 'outputs/pilot_c_v3'
PROTOCOL = ROOT / 'configs/pilot_c_v3.json'
ALPHA = 0.7


def score(dataset, scenario, merge, normalise, runs=10):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import normalized_mutual_info_score
    from pilot_a.run_local import text_features, combine
    from pilot_a.metrics import clustering_accuracy, semantic_score
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    paths = v1_paths(dataset, scenario)
    manifest, records = read_json(paths['manifest']), read_json(paths['records'])
    names, gt = vocabulary(records), manifest['class_names']
    labels = np.array([r['label'] for r in manifest['test']])
    m = models(device)
    with torch.inference_mode():
        vote_text = text_features(m['L14'], names, device)
        vote_images = torch.load(paths['votes'], map_location='cpu', weights_only=True)
        assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in vote_images])
        groups = Groups(names)
        if merge:
            lexical(groups)
            apply_llm(groups, read_json(V2_OUT / dataset / 'merge_call.json')['groups'])
        canon = canonical_map(groups, assignments.cpu().tolist(), records)
        mapped = torch.tensor(canon, device=device)[assignments]
        text = text_features(m['B16'], names, device)
        test = torch.load(paths['test'], map_location=device, weights_only=True)
        sem = semantic_model(device)
        pred_sem = sem.encode(names, normalize_embeddings=True, convert_to_numpy=True)
        gt_sem = sem.encode(gt, normalize_embeddings=True, convert_to_numpy=True)
        results = []
        for seed in range(1, runs + 1):
            views = torch.load(paths['views'](seed), map_location=device, weights_only=True)
            classifier, selected = combine(text, views, mapped, alpha=ALPHA)
            if normalise:
                classifier = F.normalize(classifier.float(), dim=1).to(classifier.dtype)
            prediction = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
            results.append({'seed': seed, 'cACC': 100 * clustering_accuracy(prediction, labels),
                            'sACC': 100 * semantic_score(prediction, labels, pred_sem, gt_sem),
                            'NMI': 100 * normalized_mutual_info_score(labels, prediction),
                            'selected_names': int(len(selected))})
    return {'dataset': dataset, 'scenario': scenario, 'merge': merge, 'normalise': normalise, 'runs': results,
            'metrics': {k: {'mean': float(np.mean([r[k] for r in results])),
                            'std_sample': float(np.std([r[k] for r in results], ddof=1))} for k in ['cACC', 'sACC', 'NMI']},
            'selected_names': results[0]['selected_names']}


VARIANTS = {'v1': (False, False), 'norm': (False, True), 'v2': (True, False), 'v3': (True, True)}


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_c_v3.json deliberately to re-plan.')
    write_json(PROTOCOL, {
        'version': 'pilot_c_v3', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
        'description': __doc__.strip(), 'alpha': ALPHA, 'threshold_cACC': THRESHOLD, 'primary_cells': PRIMARY,
        'variants': VARIANTS, 'merge_calls_sha256': {d: sha256(V2_OUT / d / 'merge_call.json') for d in CELLS},
        'v2_script_sha256': sha256(ROOT / 'scripts/pilot_c_v2.py'),
        'scored_before_fixing': {'norm': ['pets/longtail', 'pets/longtail_missing20', 'birds/longtail', 'birds/longtail_missing20']}})
    print('Protocol fixed:', PROTOCOL.relative_to(ROOT))


def eval_stage(args):
    protocol = read_json(PROTOCOL)
    for d, h in protocol['merge_calls_sha256'].items():
        if sha256(V2_OUT / d / 'merge_call.json') != h:
            raise ValueError(f'{d} merge groups changed after the protocol was fixed')
    deny_network()
    for dataset in CELLS:
        for scenario in CELLS[dataset]:
            for variant, (merge, normalise) in VARIANTS.items():
                result = score(dataset, scenario, merge, normalise)
                write_json(OUT / dataset / scenario / f'{variant}.json', result)
                print(dataset, scenario, variant, {k: round(v['mean'], 2) for k, v in result['metrics'].items()}, flush=True)


def report(args):
    import numpy as np
    data, rows = {'protocol_sha256': sha256(PROTOCOL), 'cells': {}}, []
    for dataset in CELLS:
        for scenario in CELLS[dataset]:
            cell = {v: read_json(OUT / dataset / scenario / f'{v}.json') for v in VARIANTS}
            base = cell['v1']['metrics']['cACC']['mean']
            data['cells'][f'{dataset}/{scenario}'] = {v: {'cACC': r['metrics']['cACC']['mean'], 'sACC': r['metrics']['sACC']['mean'],
                                                         'gain_cACC': r['metrics']['cACC']['mean'] - base} for v, r in cell.items()}
            c = data['cells'][f'{dataset}/{scenario}']
            mark = '✓' if [dataset, scenario] in [list(p) for p in PRIMARY] else ''
            rows.append(f"| {dataset} | `{scenario}` {mark} | {base:.2f} | " + ' | '.join(
                f"{c[v]['cACC']:.2f} ({c[v]['gain_cACC']:+.2f})" for v in ['norm', 'v2', 'v3']) +
                f" | {c['v3']['sACC'] - c['v1']['sACC']:+.2f} |")
    for v in ['norm', 'v2', 'v3']:
        data[f'primary_mean_gain_{v}'] = float(np.mean([data['cells'][f'{d}/{s}'][v]['gain_cACC'] for d, s in PRIMARY]))
    confirm = [('plantnet', 'longtail'), ('vnmed', 'longtail')]
    data['confirmation_mean_gain_v3'] = float(np.mean([data['cells'][f'{d}/{s}']['v3']['gain_cACC'] for d, s in confirm]))
    data['pilot_c_pass'] = data['primary_mean_gain_v3'] >= THRESHOLD
    write_json(OUT / 'report.json', data)
    md = ['| Bộ | Kịch bản (✓ = ô chính) | FiNDR v1 | chỉ chuẩn hoá | v2 | v3 = v2 + chuẩn hoá | sACC v3 − v1 |',
          '|---|---|---:|---:|---:|---:|---:|'] + rows + ['']
    for v in ['norm', 'v2', 'v3']:
        md.append(f"Chênh cACC trung bình trên 6 ô chính, `{v}`: {data[f'primary_mean_gain_{v}']:+.2f}")
    md.append(f"Chênh trên 2 ô xác nhận (Pl@ntNet, cây thuốc longtail), v3: {data['confirmation_mean_gain_v3']:+.2f}")
    md.append(f"Tiêu chí Pilot C (≥ +{THRESHOLD}): {'ĐẠT' if data['pilot_c_pass'] else 'KHÔNG ĐẠT'}")
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'eval', 'report'])
    args = parser.parse_args()
    {'plan': plan, 'eval': eval_stage, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

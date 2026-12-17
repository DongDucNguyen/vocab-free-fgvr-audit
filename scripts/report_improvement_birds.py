"""Post-selection analysis for outputs/improvement/birds_v1; never changes the frozen selection."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256  # noqa: E402
from pilot_a.metrics import semantic_score  # noqa: E402
from report_improvement import align, paired_bootstrap  # noqa: E402  (same procedure as Pets)

OUT = ROOT / 'outputs/improvement/birds_v1'
REF = ROOT / 'outputs/results/birds/published_holdout'


def main():
    import torch
    from pilot_a.improve_birds import check_stamp
    result = read_json(OUT/'test_results.json')
    check_stamp(result['stamp'])
    assert result['frozen_selection_sha256'] == sha256(OUT/'frozen_selection.json')
    frozen = read_json(OUT/'frozen_selection.json')
    manifest = read_json(ROOT/'outputs/manifests/birds_published_holdout.json')
    validation = read_json(OUT/'validation.json')
    names = read_json(OUT/'names.json')
    classes = manifest['class_names']
    sem = torch.load(OUT/'features/semantic.pt', map_location='cpu', weights_only=True)
    pred_emb, gt_emb = sem['pred'].numpy(), sem['gt'].numpy()
    labels = np.array([r['label'] for r in manifest['test']])
    used = {r['path'] for r in manifest['discovery'] + manifest['test']}
    assert not {r['path'] for r in validation['rows']} & used
    baseline = np.stack([np.load(REF/f'predictions_{i:02d}.npz')['predictions'] for i in range(1, 11)])
    base_aligned = np.stack([align(p, labels) for p in baseline])
    reports = {}
    for group in result['results']:
        saved = np.load(OUT/f'predictions_{group}.npz')
        improved = saved['predictions']
        assert np.array_equal(saved['labels'], labels)
        aligned = np.stack([align(p, labels) for p in improved])
        perclass = []
        for label, gt in enumerate(classes):
            mask = labels == label
            perclass.append({'class': gt, 'test_images': int(mask.sum()),
                             'baseline_cluster_recall': 100*float((base_aligned[:, mask] == label).mean()),
                             'improved_cluster_recall': 100*float((aligned[:, mask] == label).mean()),
                             'baseline_sACC': 100*float(np.mean([semantic_score(p[mask], labels[mask], pred_emb, gt_emb) for p in baseline])),
                             'improved_sACC': 100*float(np.mean([semantic_score(p[mask], labels[mask], pred_emb, gt_emb) for p in improved])),
                             'predicted_names_seed1': {names[int(k)]: int(v) for k, v in Counter(improved[0, mask]).most_common(4)}})
        for r in perclass:
            r['change'] = r['improved_cluster_recall'] - r['baseline_cluster_recall']
        boot = paired_bootstrap(baseline, improved, labels)
        r = result['results'][group]
        reports[group] = {'id': r['id'], 'cACC_mean': r['cACC_mean'], 'sACC_mean': r['sACC_mean'],
                          'cACC_gain': r['cACC_mean'] - result['reference']['cACC']['mean'],
                          'sACC_gain': r['sACC_mean'] - result['reference']['sACC']['mean'],
                          'bootstrap_cACC_gain': boot,
                          'classes_improved': sum(x['change'] > 0 for x in perclass),
                          'classes_worse': sum(x['change'] < 0 for x in perclass),
                          'per_class': sorted(perclass, key=lambda x: x['improved_cluster_recall'])}
        write_json(OUT/f'error_analysis_{group}.json', reports[group])
        print(group, r['id'], f"gain cACC {reports[group]['cACC_gain']:+.2f} sACC {reports[group]['sACC_gain']:+.2f}",
              'CI', [round(x, 2) for x in boot['percentile_95_interval']],
              'classes +/-', reports[group]['classes_improved'], reports[group]['classes_worse'], flush=True)
    write_json(OUT/'analysis.json', {'baseline_test': result['reference'], 'baseline_validation': frozen['reference_validation'],
                                    'selected': {k: v['id'] for k, v in frozen['selected'].items()},
                                    'test': {k: {kk: vv for kk, vv in v.items() if kk != 'per_class'} for k, v in reports.items()},
                                    'api_calls': 0, 'comparable_to_table1': False})


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT/'scripts'))
    main()

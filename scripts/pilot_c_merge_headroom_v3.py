"""29/11/2026: oracle-merge ceiling of pilot_c_merge_headroom.py recomputed with the reviewed
synonym lists (Flowers v2 / v3_label / v3, Cars v2 / v3). Same saved FiNDR predictions (10 seeds).
Outputs: outputs/pilot_b/v3/merge_headroom_v3.json. No network, no API."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import write_json, deny_network  # noqa: E402
from pilot_a.metrics import clustering_accuracy  # noqa: E402
from pilot_b.replay import synonym_entries, category, ACCEPTED  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location('mh', ROOT / 'scripts/pilot_c_merge_headroom.py')
MH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MH)
VERSIONS = {'flowers': ['v2', 'v3_label', 'v3'], 'cars': ['v2', 'v3']}


def main():
    deny_network()
    import numpy as np
    out = {'api_calls': 0, 'datasets': {}}
    for ds, versions in VERSIONS.items():
        vocab, files = MH.sources(ds)
        runs = [np.load(f) for f in files]
        used = sorted(set(np.concatenate([r['predictions'] for r in runs]).tolist()))
        base = np.mean([100 * clustering_accuracy(r['predictions'], r['labels']) for r in runs])
        info = {'none': float(base)}
        for v in versions:
            entries = synonym_entries(ds, v)
            owner = {}
            for i in used:
                hits = [c for c in range(len(entries)) if category(ds, entries, c, vocab[i]) in ACCEPTED]
                owner[i] = f'class{hits[0]}' if len(hits) == 1 else f'name{i}'
            accs = []
            for r in runs:
                _, merged = np.unique(np.array([owner[i] for i in r['predictions'].tolist()]), return_inverse=True)
                accs.append(100 * clustering_accuracy(merged, r['labels']))
            info[f'oracle_{v}'] = {'cACC_mean': float(np.mean(accs)), 'gain': float(np.mean(accs) - base),
                                   'groups': len(set(owner.values()))}
        out['datasets'][ds] = info
        print(ds, {k: (round(v['cACC_mean'], 2), round(v['gain'], 2), v['groups']) if isinstance(v, dict) else round(v, 2) for k, v in info.items()})
    write_json(ROOT / 'outputs/pilot_b/v3/merge_headroom_v3.json', out)


if __name__ == '__main__':
    main()

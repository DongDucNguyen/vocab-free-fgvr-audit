"""Pilot B week 3: a structured (hierarchical) name score for Flowers-102, the analogue of the
Cars brand/model/generation score. Per prediction, three nested levels (0/1):

  group   the name points at the class's taxon or something around it: rule category in
          {dung, dong_nghia, hep_hon, cung_chi, rong_hon}, or the genus test below passes
  genus   the class genus is right: category in {dung, dong_nghia, hep_hon, cung_chi}, or the
          prediction contains the class genus (scientific) as a word - this also credits a
          species of the same genus that happens to be another class (e.g. Iris germanica for
          Yellow Iris), which the rule labels 'sai'
  full    category in {dung, dong_nghia}

hierarchical = mean of the three. Classes whose rank is 'unknown' get 0 on group/genus unless
the name is accepted. Genus is tested only on the scientific genus name, so a common-name
genus ("passion flower") is not credited: the genus level is a lower bound for common names.

Same paired bootstrap as pilot_b_week3_analysis.py (1000 reps, seed 20261124, per-image
mean over the 10 seeds, synonym list v2). Outputs: outputs/pilot_b/week3/flowers_hierarchy.json
and flowers_hierarchy.md. No network, no API.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, deny_network  # noqa: E402
from pilot_b.matching import fkey, has_phrase  # noqa: E402
from pilot_b.replay import synonym_entries, category, ACCEPTED  # noqa: E402

B = 1000
SEED = 20261124
OUT = ROOT / 'outputs/pilot_b/week3'
METHODS = ['CLIP', 'FiNDR', 'E-FineR', 'FineR']
GENUS_CATS = {'dung', 'dong_nghia', 'hep_hon', 'cung_chi'}


def flower_levels(entry, pred, cat):
    full = cat in ACCEPTED
    genus_name = fkey(entry['genus']) if entry.get('genus') else None
    genus = full or (entry['rank'] != 'unknown' and (cat in GENUS_CATS or bool(genus_name and has_phrase(fkey(pred), genus_name))))
    group = genus or (entry['rank'] != 'unknown' and cat == 'rong_hon')
    return [float(group), float(genus), float(full)]


def main():
    deny_network()
    import numpy as np
    import importlib.util
    spec = importlib.util.spec_from_file_location('w3', ROOT / 'scripts/pilot_b_week3_analysis.py')
    w3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w3)
    entries = synonym_entries('flowers', 'v2')
    data, labels, cats = {}, None, {}
    for m, (vocab, files) in w3.sources('flowers').items():
        acc = None
        for f in files:
            z = np.load(f)
            p, y = z['predictions'].astype(int), z['labels'].astype(int)
            pairs, inv = np.unique(np.stack([p, y], 1), axis=0, return_inverse=True)
            rows = []
            for pi, yi in pairs:
                c = category('flowers', entries, int(yi), vocab[pi])
                rows.append(flower_levels(entries[yi], vocab[pi], c))
            values = np.array(rows)[inv.reshape(-1)]
            acc = values if acc is None else acc + values
        data[m] = acc / len(files)
        data[m] = np.column_stack([data[m], data[m].mean(1)])
        if labels is not None and not np.array_equal(labels, y):
            raise ValueError('test order differs')
        labels = y
    cols = ['group', 'genus', 'full', 'hierarchical']
    n = len(labels)
    idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
    ci = lambda v: {'mean': 100 * float(v.mean()), 'ci95': [100 * float(np.percentile(v[idx].mean(1), q)) for q in (2.5, 97.5)]}
    result = {'bootstrap_reps': B, 'seed': SEED, 'synonyms': 'v2', 'api_calls': 0, 'test_images': n,
              'metrics': {m: {c: ci(data[m][:, j]) for j, c in enumerate(cols)} for m in METHODS}, 'differences': {}}
    for a, b in [('CLIP', 'FiNDR'), ('FiNDR', 'E-FineR'), ('FiNDR', 'FineR'), ('E-FineR', 'FineR')]:
        for j, c in enumerate(cols):
            result['differences'][f'{a} - {b} | {c}'] = ci(data[a][:, j] - data[b][:, j])
    fmt = lambda x: f'{x["mean"]:.2f} [{x["ci95"][0]:.1f}; {x["ci95"][1]:.1f}]'
    md = [f'### Flowers: điểm phân cấp ({n} ảnh test, trung bình 10 seed, KTC 95% bootstrap {B} lần)\n',
          '| Phương pháp | Đúng nhóm | Đúng chi | Đúng hẳn | Điểm phân cấp |', '|---|---:|---:|---:|---:|']
    md += [f'| {m} | ' + ' | '.join(fmt(result['metrics'][m][c]) for c in cols) + ' |' for m in METHODS]
    md += ['', '| Hiệu | Giá trị | KTC 95% |', '|---|---:|---:|']
    md += [f'| {k} | {v["mean"]:.2f} | [{v["ci95"][0]:.2f}; {v["ci95"][1]:.2f}] |' for k, v in result['differences'].items()]
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'flowers_hierarchy.json', result)
    (OUT / 'flowers_hierarchy.md').write_text('\n'.join(md) + '\n', encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

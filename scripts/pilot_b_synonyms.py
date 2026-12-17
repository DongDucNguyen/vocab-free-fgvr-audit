"""Pilot B step 1: export the Flowers/Cars synonym lists and apply them to the
author-published Qwen discovery names (no API calls, no images needed).

Outputs in outputs/pilot_b/:
  synonyms/flowers102_synonyms_v1.json, synonyms/cars196_synonyms_v1.json
  {flowers,cars}_published_name_match_v1.csv   per discovery image
  summary_v1.json, tables_v1.md
"""
import ast
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import UPSTREAM, read_json, write_json, sha256, top1, deny_network  # noqa: E402
import importlib  # noqa: E402
from pilot_b.matching import flower_category, car_category  # noqa: E402

OUT = ROOT / 'outputs/pilot_b'
VERSION = sys.argv[1] if len(sys.argv) > 1 else 'v1'
SUFFIX = '' if VERSION == 'v1' else '_' + VERSION
FLOWERS = importlib.import_module(f'pilot_b.flowers_synonyms{SUFFIX}').FLOWERS
CARS = importlib.import_module(f'pilot_b.cars_synonyms{SUFFIX}').CARS
SOURCES = {'flowers': ('FLOWER_STATS', 'flower102/flowers_qwen.json', FLOWERS),
           'cars': ('CAR_STATS', 'car196/cars_qwen.json', CARS)}
ORDER = {'flowers': ['dung', 'dong_nghia', 'hep_hon', 'rong_hon', 'cung_chi', 'chua_ro', 'sai'],
         'cars': ['dung', 'dong_nghia', 'cung_dong', 'sai_doi', 'sai_kieu', 'sai']}
TITLES = {'dung': 'Đúng tên lớp', 'dong_nghia': 'Đồng nghĩa (cùng lớp)', 'hep_hon': 'Hẹp hơn (loài/giống trong lớp)',
          'rong_hon': 'Rộng hơn', 'cung_chi': 'Loài khác cùng chi', 'chua_ro': 'Chưa rõ (cần xem ảnh)', 'sai': 'Sai',
          'cung_dong': 'Đúng dòng xe, thiếu/khác phiên bản hoặc năm', 'sai_doi': 'Đúng dòng xe, sai đời',
          'sai_kieu': 'Đúng dòng xe, sai kiểu thân/cabin'}
ACCEPTED = {'flowers': {'dung', 'dong_nghia'}, 'cars': {'dung', 'dong_nghia'}}


def class_names(stats):
    tree = ast.parse((UPSTREAM/'data/data_stats.py').read_text(encoding='utf8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == stats:
            return ast.literal_eval(node.value)['class_names']
    raise KeyError(stats)


def accepted_names(dataset, entry):
    if dataset == 'flowers':
        return [entry['class']] + entry['scientific'] + entry['common']
    return [entry['class']] + entry['alt_names']


def main():
    deny_network()
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(ROOT/'assets/models/all-mpnet-base-v2'), device='cpu', local_files_only=True)
    summary, md = {'version': VERSION, 'labeler': f'Claude (AI) synonym lists {VERSION}; rule-based matching; needs expert/Wikidata check',
                   'api_calls': 0, 'datasets': {}}, []
    for dataset, (stats, rel, entries) in SOURCES.items():
        names = [n.strip() for n in class_names(stats)]
        assert [e['class'] for e in entries] == names, f'{dataset}: synonym list order/names differ from upstream'
        doc = {'dataset': dataset, 'version': VERSION, 'classes': len(entries), 'source_class_order': f'upstream data_stats.py {stats}',
               'author': 'Claude (AI), chưa đối chiếu Wikidata/chuyên gia', 'entries': entries}
        write_json(OUT/f'synonyms/{dataset}{len(entries)}_synonyms_{VERSION}.json', doc)
        records = read_json(UPSTREAM/'data/guessed_classnames'/rel)
        rows = []
        for key in sorted(records):
            pred = top1(records[key])
            label = int(key.split('.')[0])
            entry = entries[label]
            if pred is None:
                category, reason = 'sai', 'VLM lỗi'
            elif dataset == 'flowers':
                category, reason = flower_category(entry, pred, [e for i, e in enumerate(entries) if i != label])
            else:
                category, reason = car_category(entry, pred)
            rows.append({'image_key': key, 'ground_truth': entry['class'], 'prediction': pred or '',
                         'category': category, 'reason': reason})
        texts = sorted({r['prediction'] for r in rows} | {n for e in entries for n in accepted_names(dataset, e)})
        emb = dict(zip(texts, model.encode(texts, normalize_embeddings=True, batch_size=64)))
        for r in rows:
            entry = entries[names.index(r['ground_truth'])]
            single = float(np.dot(emb[r['prediction']], emb[entry['class']]))
            multi = max(float(np.dot(emb[r['prediction']], emb[n])) for n in accepted_names(dataset, entry))
            r.update(sbert_gt=round(single, 4), sbert_multi=round(multi, 4))
        with (OUT/f'{dataset}_published_name_match_{VERSION}.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        n = len(rows)
        counts = Counter(r['category'] for r in rows)
        by = defaultdict(list)
        for r in rows:
            by[r['category']].append(r)
        cats = {c: {'images': counts.get(c, 0), 'percent': 100*counts.get(c, 0)/n,
                    'mean_sbert_gt': float(np.mean([r['sbert_gt'] for r in by[c]])) if by[c] else None,
                    'mean_sbert_multi': float(np.mean([r['sbert_multi'] for r in by[c]])) if by[c] else None}
                for c in ORDER[dataset]}
        exact = sum(r['category'] == 'dung' for r in rows)
        accepted = sum(r['category'] in ACCEPTED[dataset] for r in rows)
        info = {'images': n, 'classes': len(entries), 'published_json_sha256': sha256(UPSTREAM/'data/guessed_classnames'/rel),
                'exact_percent': 100*exact/n, 'exact_or_synonym_percent': 100*accepted/n,
                'mean_sbert_gt': float(np.mean([r['sbert_gt'] for r in rows])),
                'mean_sbert_multi': float(np.mean([r['sbert_multi'] for r in rows])),
                'synonym_counts': {k: sum(len(e[k]) for e in entries) for k in
                                   (['scientific', 'common', 'broader', 'ambiguous'] if dataset == 'flowers' else ['names', 'twins', 'broader', 'alt_names'])},
                'low_confidence_entries': [e['class'] for e in entries if e['confidence'] == 'low'],
                'categories': cats}
        summary['datasets'][dataset] = info
        md.append(f'### {dataset.capitalize()} ({n} ảnh discovery, {len(entries)} lớp)\n')
        md.append('| Loại | Số ảnh | % | SBERT với tên GT | SBERT max với GT + đồng nghĩa |\n|---|---:|---:|---:|---:|')
        for c in ORDER[dataset]:
            s = cats[c]
            fmt = lambda v: f'{v:.3f}' if v is not None else '—'
            md.append(f'| {TITLES[c]} | {s["images"]} | {s["percent"]:.1f} | {fmt(s["mean_sbert_gt"])} | {fmt(s["mean_sbert_multi"])} |')
        md.append(f'| **Tổng** | {n} | 100 | {info["mean_sbert_gt"]:.3f} | {info["mean_sbert_multi"]:.3f} |\n')
        md.append(f'Khớp đúng tên lớp: {info["exact_percent"]:.1f}%. Đúng hoặc đồng nghĩa: {info["exact_or_synonym_percent"]:.1f}%.\n')
    write_json(OUT/f'summary_{VERSION}.json', summary)
    (OUT/f'tables_{VERSION}.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

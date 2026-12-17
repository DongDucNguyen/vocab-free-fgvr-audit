"""Week 3: build review sheets for human experts (no network, no API).

outputs/review/flowers_synonyms_review.csv   one row per name in the v2 Flowers list
outputs/review/cars_synonyms_review.csv      one row per Cars class (v2)
outputs/review/name_audit_sample.csv         stratified sample of AI audit labels (Pets, Birds)
Priority 1 rows are those the AI/Wikimedia check could not settle; reviewers should start there.
"""
import csv
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json  # noqa: E402
from pilot_b.cars_synonyms import CARS as CARS1  # noqa: E402
from pilot_b.cars_synonyms_v2 import CARS as CARS2  # noqa: E402
from pilot_b.flowers_synonyms_v2 import FLOWERS as FLOWERS2, CHANGES  # noqa: E402

OUT = ROOT / 'outputs/review'
FIELDS = ['scientific', 'common', 'narrower', 'broader', 'ambiguous', 'same_genus']
REVIEW = ['reviewer_verdict', 'reviewer_correct_name', 'reviewer_note', 'reviewer']


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def flowers():
    check = {r['class']: r for r in read_json(ROOT / 'outputs/pilot_b/wiki_check_flowers_v1.json')}
    changed = {(c, n): (a, ev) for c, _, a, names, ev in CHANGES for n in names}
    rows = []
    for e in FLOWERS2:
        wiki = {n['name']: n for n in check[e['class']]['names']}
        for field in FIELDS:
            for name in e.get(field, []):
                w = wiki.get(name, {})
                action, evidence = changed.get((e['class'], name), ('', ''))
                status = w.get('status', 'v2_them' if action == 'add' else 'chua_kiem')
                low = e.get('confidence') == 'low' or e['class'] == 'Bolero Deep Blue'
                prio = 1 if low or status in ('khong_tim_thay', 'muc_khac', 'v2_them') or action.startswith('move') else 2
                rows.append({'priority': prio, 'class': e['class'], 'class_rank': e['rank'], 'genus': e.get('genus') or '',
                             'field': field, 'name': name, 'wiki_status': status, 'wiki_item': w.get('item_label') or '',
                             'v2_change': action, 'v2_evidence': evidence, 'class_confidence': e.get('confidence', ''),
                             **{k: '' for k in REVIEW}})
    rows.sort(key=lambda r: (r['priority'], r['class'], FIELDS.index(r['field'])))
    return write(OUT / 'flowers_synonyms_review.csv', rows)


def final_range(r):
    if r['range_check'] == 'khop':
        return 'khop', r['article'], r['spans']
    if (r.get('pass2') or {}).get('range_check') == 'khop':
        return 'khop', r['pass2']['article'], [r['pass2']['span']]
    if r.get('pass3'):
        return r['pass3']['range_check'], '; '.join(r['pass3']['articles']), r['pass3']['spans']
    p2 = r.get('pass2') or {}
    return p2.get('range_check', r['range_check']), p2.get('article', r['article']), [p2['span']] if p2.get('span') else r['spans']


def cars():
    check = {r['class']: r for r in read_json(ROOT / 'outputs/pilot_b/wiki_check_cars_v1.json')}
    v1 = {e['class']: e for e in CARS1}
    rows = []
    for e in CARS2:
        status, article, spans = final_range(check[e['class']])
        changed = v1[e['class']]['years'] != e['years']
        prio = 1 if status != 'khop' or changed or e.get('confidence') == 'low' else 2
        rows.append({'priority': prio, 'class': e['class'], 'years_v2': f'{e["years"][0]}-{e["years"][1]}',
                     'years_v1': f'{v1[e["class"]]["years"][0]}-{v1[e["class"]]["years"][1]}' if changed else '',
                     'body': e['body'], 'body_alt': ', '.join(e['body_alt']), 'cab': e['cab'] or '',
                     'twins_rebadge': ', '.join(e['twins']), 'alt_names': '; '.join(e['alt_names']),
                     'wiki_range_check': status, 'wiki_article': article,
                     'wiki_spans': '; '.join(f'{a}-{b}' for a, b in spans[:6]), 'note': e.get('note', ''),
                     'class_confidence': e.get('confidence', ''), **{k: '' for k in REVIEW}})
    rows.sort(key=lambda r: (r['priority'], r['class']))
    return write(OUT / 'cars_synonyms_review.csv', rows)


def audit_sample(per_stratum=40, seed=20261124):
    rng = random.Random(seed)
    rows = []
    for ds, manifest in [('pets', 'outputs/manifests/pets.json'), ('birds', 'outputs/manifests/birds_published_holdout.json')]:
        paths = {r['key']: r['path'] for r in read_json(ROOT / manifest)['discovery']}
        with (ROOT / f'outputs/audit/{ds}_published_name_audit_v1.csv').open(encoding='utf-8-sig') as f:
            audit = list(csv.DictReader(f))
        by = {}
        for r in audit:
            by.setdefault(r['human_category'], []).append(r)
        for cat, items in sorted(by.items()):
            pick = items if len(items) <= per_stratum else rng.sample(items, per_stratum)
            for r in pick:
                rows.append({'dataset': ds, 'image_path': paths[r['image_key']], 'ground_truth': r['ground_truth'],
                             'prediction': r['prediction'], 'ai_category': cat, 'ai_evidence': r['evidence'],
                             'sbert_cosine': r['sbert_cosine'], 'stratum_size': len(items),
                             **{k: '' for k in REVIEW}})
    return write(OUT / 'name_audit_sample.csv', rows)


if __name__ == '__main__':
    print({'flowers_rows': flowers(), 'cars_rows': cars(), 'audit_rows': audit_sample()})

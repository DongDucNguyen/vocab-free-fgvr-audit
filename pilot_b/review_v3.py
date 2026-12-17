"""Synonym lists v3 = v2 + the reviewers' verdicts (29/11/2026).

Source of truth: the reviewed sheets in outputs/review/reviewed/ (copies of the files sent back;
the originals in the Nexus root are not touched). Every change is derived from one CSV row; the
few things a verdict implies but does not spell out are in the explicit tables below, each with
its reason, so the v2 -> v3 diff stays auditable (see changes()).

Flowers verdicts:
  dung        keep
  khong_chac  keep (not enough evidence to change; listed as pending)
  sai         remove the name; names in reviewer_correct_name (';'-separated) are added to the
              same field (field 'ambiguous' -> 'common'; TARGET overrides), unless the class
              already has that name in some field
  chuyen      move the name to the field in reviewer_correct_name

Rows whose note starts with '[THEO ẢNH]' are verdicts on what the photos of the class actually
show (e.g. 'Watercress' photos are Tropaeolum majus). Two Flowers variants are built:
  v3        all verdicts: names are judged against the photos (image-faithful)
  v3_label  only the non-image verdicts: names are judged against the nominal class taxon

Cars verdicts ('sai' rows carry 'field=value' edits; 'alt_names thêm: X' appends an alt name).
"""
import copy
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / 'outputs/review/reviewed'
FLOWERS_CSV = REVIEWED / 'flowers_synonyms_review_reviewed_v2.csv'
CARS_CSV = REVIEWED / 'cars_synonyms_review_DA_DUYET.csv'
FIELDS = ['scientific', 'common', 'narrower', 'broader', 'ambiguous', 'same_genus']
IMAGE_TAG = '[THEO ẢNH]'

# (class, name) -> field, where the default field for an added correct name is wrong.
TARGET = {
    ('Orange Dahlia', 'Tithonia rotundifolia'): 'scientific',  # species of the photos, given on the 'dahlia' (broader) row
}
# Image-faithful variant only: the class taxon the verdicts point at (rank, genus). Implied by
# the verdicts (the new scientific/broader names), not written in a single cell.
IMAGE_TAXON = {
    'Ball Moss': ('species', 'Tillandsia'),        # Tillandsia cyanea
    'Bromelia': ('genus', 'Guzmania'),             # 'Guzmania' -> scientific
    'Mallow': ('genus', 'Abutilon'),               # 'Abutilon' -> scientific
    'Prince Of Wales Feathers': ('species', 'Celosia'),  # Celosia argentea (Plumosa) -> scientific
    'Watercress': ('species', 'Tropaeolum'),       # Tropaeolum majus -> scientific
    'Geranium': ('species', 'Pelargonium'),        # Pelargonium x hortorum -> scientific, 'Pelargonium' -> broader
    'Pelargonium': ('species', 'Alyogyne'),        # Alyogyne huegelii -> scientific
    'Orange Dahlia': ('species', 'Tithonia'),      # Tithonia rotundifolia
    'Tree Poppy': ('species', 'Romneya'),          # Romneya coulteri (genus was empty)
}
# Additions the reviewers proposed in a note rather than as a row of their own.
EXTRA = [
    # (class, field, name, image_based, reason)
    ('Bishop of Llandaff', 'broader', 'Dahlia × hortensis', False,
     "ghi chú dòng 'Dahlia pinnata': giống này là D. ×hortensis, gợi ý thêm vào broader"),
    ('Thorn Apple', 'scientific', 'Datura inoxia', True,
     "ghi chú [THEO ẢNH]: phần lớn ảnh là D. inoxia/D. wrightii; 'nên thêm Datura inoxia'"),
    ('Thorn Apple', 'common', 'downy thorn-apple', True, "ghi chú [THEO ẢNH]: 'nên thêm downy thorn-apple'"),
]
# Cars: a pattern the matching rule needs so that a reviewer-added alt name is recognised.
CARS_PATTERNS = {
    'Infiniti G Coupe IPL 2012': ('twins', 'infinitiq60ipl', 'alt name Infiniti Q60 IPL Coupe 2014 (đổi tên từ đời 2014)'),
}


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def _split(text):
    return [t.strip() for t in text.split(';') if t.strip()]


def _where(entry, name):
    return next((f for f in FIELDS if name in entry[f]), None)


def apply_flowers(v2, rows, image_based=True):
    """Return (entries, log). log: one dict per applied change."""
    entries = copy.deepcopy(v2)
    by = {e['class']: e for e in entries}
    log = []
    use = [r for r in rows if image_based or not r['reviewer_note'].startswith(IMAGE_TAG)]
    # 1) moves and removals
    for r in use:
        e, field, name, verdict = by[r['class']], r['field'], r['name'], r['reviewer_verdict']
        if verdict not in ('sai', 'chuyen'):
            continue
        if name not in e[field]:
            raise ValueError(f'{r["class"]}.{field}: {name!r} not in v2')
        e[field].remove(name)
        if verdict == 'chuyen':
            target = r['reviewer_correct_name'].strip()
            if target not in FIELDS:
                raise ValueError(f'bad target field {target!r} for {r["class"]} / {name}')
            e[target].append(name)
            log.append({'class': r['class'], 'action': f'move {field}->{target}', 'name': name, 'image': r['reviewer_note'].startswith(IMAGE_TAG)})
        else:
            log.append({'class': r['class'], 'action': f'remove {field}', 'name': name, 'image': r['reviewer_note'].startswith(IMAGE_TAG)})
    # 2) correct names given on 'sai' rows
    for r in use:
        if r['reviewer_verdict'] != 'sai':
            continue
        e = by[r['class']]
        for name in _split(r['reviewer_correct_name']):
            if _where(e, name) or name == e['class']:
                continue
            field = TARGET.get((r['class'], name), 'common' if r['field'] == 'ambiguous' else r['field'])
            e[field].append(name)
            log.append({'class': r['class'], 'action': f'add {field}', 'name': name, 'image': r['reviewer_note'].startswith(IMAGE_TAG)})
    # 3) proposals from notes, and the class taxon implied by the image verdicts
    for cls, field, name, img, reason in EXTRA:
        if (image_based or not img) and not _where(by[cls], name):
            by[cls][field].append(name)
            log.append({'class': cls, 'action': f'add {field}', 'name': name, 'image': img, 'reason': reason})
    if image_based:
        for cls, (rank, genus) in IMAGE_TAXON.items():
            e = by[cls]
            if (e['rank'], e['genus']) != (rank, genus):
                log.append({'class': cls, 'action': f'taxon {e["rank"]}/{e["genus"]} -> {rank}/{genus}', 'name': '', 'image': True})
                e['rank'], e['genus'] = rank, genus
            e['note'] = (e['note'] + '; ' if e['note'] else '') + 'v3: tên đối chiếu với ảnh thực tế của lớp (người duyệt xem ảnh)'
    for e in entries:
        for f in FIELDS:
            if len(set(e[f])) != len(e[f]):
                raise ValueError(f'{e["class"]}.{f}: duplicate names')
        seen = [n for f in FIELDS for n in e[f]]
        if len(seen) != len(set(seen)):
            raise ValueError(f'{e["class"]}: a name sits in two fields')
    return entries, log


def _parse_car_edit(text):
    edits = []
    for part in _split(text):
        if part.startswith('alt_names thêm:'):
            edits.append(('alt_names+', part.split(':', 1)[1].strip()))
        elif '=' in part:
            key, value = (s.strip() for s in part.split('=', 1))
            edits.append((key, value))
        else:
            raise ValueError(f'cannot parse cars edit {part!r}')
    return edits


def apply_cars(v2, rows):
    entries = copy.deepcopy(v2)
    by = {e['class']: e for e in entries}
    log = []
    for r in rows:
        if r['reviewer_verdict'] != 'sai':
            continue
        e = by[r['class']]
        for key, value in _parse_car_edit(r['reviewer_correct_name']):
            if key == 'years_v2':
                lo, hi = (int(x) for x in value.split('-'))
                log.append({'class': e['class'], 'action': f'years {e["years"][0]}-{e["years"][1]} -> {lo}-{hi}', 'name': ''})
                e['years'] = [lo, hi]
            elif key == 'twins_rebadge':
                for t in (x.strip() for x in value.split(',')):
                    if t not in e['twins']:
                        e['twins'].append(t)
                        log.append({'class': e['class'], 'action': 'add twin', 'name': t})
            elif key == 'alt_names+':
                e['alt_names'].append(value)
                log.append({'class': e['class'], 'action': 'add alt_name', 'name': value})
            else:
                raise ValueError(f'unknown cars field {key!r}')
        e['note'] = (e['note'] + '; ' if e['note'] else '') + 'v3: ' + r['reviewer_note']
    for cls, (field, pattern, reason) in CARS_PATTERNS.items():
        if pattern not in by[cls][field]:
            by[cls][field].append(pattern)
            log.append({'class': cls, 'action': f'add {field} pattern', 'name': pattern, 'reason': reason})
    return entries, log

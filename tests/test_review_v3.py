"""v3 synonym lists built from the reviewed sheets (29/11/2026)."""
import pytest

from pilot_b.review_v3 import CARS_CSV, FLOWERS_CSV, FIELDS, IMAGE_TAG, read_rows

pytestmark = pytest.mark.skipif(not FLOWERS_CSV.exists() or not CARS_CSV.exists(), reason='reviewed sheets missing')


def _flowers(variant):
    import importlib
    return importlib.import_module(f'pilot_b.flowers_synonyms_{variant}').FLOWERS


def _cat(entries, gt, pred):
    from pilot_b.matching import flower_category
    entry = next(e for e in entries if e['class'] == gt)
    return flower_category(entry, pred, [e for e in entries if e is not entry])[0]


def test_v3_applies_every_verdict():
    from pilot_b.flowers_synonyms_v2 import FLOWERS as V2
    v3 = {e['class']: e for e in _flowers('v3')}
    assert [e['class'] for e in _flowers('v3')] == [e['class'] for e in V2]
    for r in read_rows(FLOWERS_CSV):
        e, name = v3[r['class']], r['name']
        if r['reviewer_verdict'] == 'chuyen':
            assert name in e[r['reviewer_correct_name']], r
        elif r['reviewer_verdict'] == 'sai':
            assert name not in e[r['field']], r
        else:
            assert name in e[r['field']], r
        assert sum(name in e[f] for f in FIELDS) <= 1


def test_v3_label_ignores_image_verdicts():
    label = {e['class']: e for e in _flowers('v3_label')}
    rows = read_rows(FLOWERS_CSV)
    assert any(r['reviewer_note'].startswith(IMAGE_TAG) for r in rows)
    assert 'Nasturtium officinale' in label['Watercress']['scientific']
    assert label['Watercress']['genus'] == 'Nasturtium'
    assert 'Rhododendron' in label['Azalea']['broader']   # non-image verdict still applied


def test_v3_matching_follows_photos():
    v3, label = _flowers('v3'), _flowers('v3_label')
    assert _cat(v3, 'Watercress', 'Nasturtium') == 'dong_nghia'
    assert _cat(label, 'Watercress', 'Nasturtium') != 'dong_nghia'
    assert _cat(v3, 'Geranium', 'Zonal Geranium') == 'dong_nghia'
    assert _cat(v3, 'Osteospermum', 'African Daisy') == 'chua_ro'


def test_cars_v3():
    from pilot_b.cars_synonyms_v3 import CARS
    from pilot_b.matching import car_category
    c = {e['class']: e for e in CARS}
    assert c['Daewoo Nubira Wagon 2002']['years'] == [1997, 2002]
    assert c['Fisker Karma Sedan 2012']['years'] == [2011, 2012]
    assert car_category(c['GMC Savana Van 2012'], 'Chevrolet Express Van 2012')[0] == 'dong_nghia'
    assert car_category(c['Chevrolet Express Van 2007'], 'GMC Savana Van 2007')[0] == 'dong_nghia'
    assert car_category(c['Infiniti G Coupe IPL 2012'], 'Infiniti Q60 IPL Coupe 2014')[0] == 'dong_nghia'

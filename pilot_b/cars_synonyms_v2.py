"""Cars synonym list v2 = v1 + corrections from the enwiki cross-check
(outputs/pilot_b/wiki_check_cars_v1.json, passes 1-3, 22/11/2026)."""
import copy

from .cars_synonyms import CARS as V1

# (class, field, new value, evidence)
PATCHES = [
    ('Chevrolet Monte Carlo Coupe 2007', 'years', [2000, 2007],
     'enwiki Chevrolet Monte Carlo: thế hệ thứ sáu 2000–2007 (2006 chỉ là facelift); v1 ghi 2006–2007 là sai'),
    ('Dodge Caliber Wagon 2012', 'years', [2007, 2012], 'enwiki Dodge Caliber: một thế hệ 2007–2012; v1 tách theo facelift không có căn cứ'),
    ('Dodge Caliber Wagon 2007', 'years', [2007, 2012], 'enwiki Dodge Caliber: một thế hệ 2007–2012; v1 tách theo facelift không có căn cứ'),
    ('Infiniti QX56 SUV 2011', 'years', [2011, 2024], 'enwiki Infiniti QX80: đời Z62 2011–2024'),
    ('Mitsubishi Lancer Sedan 2012', 'years', [2007, 2019], 'enwiki Mitsubishi Lancer: đời CY 2007–2019'),
]


def build():
    entries = copy.deepcopy(V1)
    by = {e['class']: e for e in entries}
    for cls, field, value, evidence in PATCHES:
        by[cls][field] = value
        by[cls]['note'] = (by[cls]['note'] + '; ' if by[cls]['note'] else '') + 'v2: ' + evidence
    for cls in ('Dodge Caliber Wagon 2012', 'Dodge Caliber Wagon 2007'):
        by[cls]['note'] = 'cùng một thế hệ 2007–2012 với lớp Caliber còn lại; tên không phân biệt được hai lớp. ' + by[cls]['note']
    return entries


CARS = build()

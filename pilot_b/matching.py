"""Rule-based matching of a predicted class name against a synonym entry.

Flowers categories: dung, dong_nghia, hep_hon, rong_hon, cung_chi, chua_ro, sai
Cars categories:    dung, dong_nghia, cung_dong, sai_doi, sai_kieu, sai
"""
import re

NEUTRAL = {'flower', 'flowers', 'plant', 'plants', 'bloom', 'blossom', 'red', 'white', 'yellow', 'pink', 'purple',
           'blue', 'orange', 'scarlet', 'violet', 'lilac', 'cream'}


def singular(word):
    if word.endswith('ies') and len(word) > 4:
        return word[:-3] + 'y'
    if word.endswith('s') and len(word) > 3 and not word.endswith(('ss', 'us', 'is', 'os')):
        return word[:-1]
    return word


def fkey(text):
    text = text.lower().replace('×', ' x ').replace("'", '').replace('’', '')
    words = re.sub(r'[^a-z0-9]+', ' ', text).split()
    return ' '.join(singular(w) for w in words)


def has_phrase(text, phrase):
    return bool(phrase) and f' {phrase} ' in f' {text} '


def flower_category(entry, pred, others):
    p, g = fkey(pred), fkey(entry['class'])
    if p == g:
        return 'dung', 'khớp tên lớp'
    if entry['rank'] == 'unknown':
        return 'chua_ro', 'chưa xác định loài của lớp'
    sci = {fkey(x) for x in entry['scientific']}
    common = {fkey(x) for x in entry['common']}
    same = {g} | sci | common
    lists = [('dong_nghia', sci, 'tên khoa học'), ('dong_nghia', common, 'tên thường gọi khác'),
             ('chua_ro', {fkey(x) for x in entry['ambiguous']}, 'tên mơ hồ, cần xem ảnh'),
             ('hep_hon', {fkey(x) for x in entry['narrower']}, 'thành viên của nhóm'),
             ('cung_chi', {fkey(x) for x in entry['same_genus']}, 'loài khác cùng chi'),
             ('rong_hon', {fkey(x) for x in entry['broader']}, 'tên nhóm rộng hơn')]
    for category, names, reason in lists:
        if p in names:
            return category, reason
    stripped = ' '.join(w for w in p.split() if w not in NEUTRAL)
    if stripped in same:
        return 'dong_nghia', 'chỉ thêm từ chung/màu'
    for other in others:
        if p in {fkey(other['class'])} | {fkey(x) for x in other['scientific'] + other['common']}:
            return 'sai', f'tên của lớp khác ({other["class"]})'
    if entry['rank'] == 'species' and any(has_phrase(p, s) for s in sci):
        return 'dong_nghia', 'chứa tên khoa học đúng'
    genus = fkey(entry['genus']) if entry['genus'] else None
    if genus and p.startswith(genus + ' '):
        if entry['rank'] in ('genus', 'group'):
            return 'hep_hon', 'loài/giống trong chi của lớp'
        return 'cung_chi', 'loài khác cùng chi'
    if any(has_phrase(p, n) for n in same if n):
        return 'hep_hon', 'tên lớp kèm định ngữ'
    return 'sai', 'không khớp danh sách'


NUMBERS = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen '
                                      'fourteen fifteen sixteen seventeen eighteen nineteen'.split())}
NUMBERS.update({w: 10 * (i + 2) for i, w in enumerate('twenty thirty forty fifty sixty seventy eighty ninety'.split())})


def words_to_numbers(words):
    out, current, total, active = [], 0, 0, False
    def flush():
        nonlocal current, total, active
        if active:
            out.append(str(total + current))
        current, total, active = 0, 0, False
    for w in words:
        if w in NUMBERS:
            current += NUMBERS[w]; active = True
        elif w == 'hundred' and active:
            current *= 100
        elif w == 'thousand' and active:
            total += current * 1000; current = 0
        else:
            flush(); out.append(w)
    flush()
    return out


def cnorm(text):
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text).lower()
    text = text.replace('mercedes-benz', 'mercedes').replace('mercedes benz', 'mercedes')
    words = re.sub(r'[^a-z0-9]+', ' ', text).split()
    words = ['chevrolet' if w == 'chevy' else 'volkswagen' if w == 'vw' else w for w in words]
    return ' '.join(words_to_numbers(words))


BODY = {'convertible': {'convertible', 'cabriolet', 'cabrio', 'roadster', 'spyder', 'spider', 'volante', 'drophead', 'landaulet'},
        'coupe': {'coupe'}, 'sedan': {'sedan', 'saloon'}, 'wagon': {'wagon', 'estate', 'avant'},
        'hatchback': {'hatchback', 'hatch', 'liftback'}, 'suv': {'suv', 'crossover'}, 'van': {'van', 'minivan'},
        'pickup': {'pickup', 'truck'}}
CABS = [('crew', r'\bcrew ?cab\b|\bsupercrew\b|\bcrewmax\b'), ('quad', r'\bquad ?r?a? ?cab\b'),
        ('extended', r'\bextended cab\b|\bsuper ?cab\b|\bclub cab\b|\bdouble cab\b|\bking cab\b|\baccess cab\b'),
        ('regular', r'\bregular cab\b|\bsingle cab\b|\bstandard cab\b')]


def bodies(spaced):
    tokens = set(spaced.split())
    found = {b for b, words in BODY.items() if tokens & words}
    if 'convertible' in found:
        found.discard('coupe')
    cab = next((c for c, rx in CABS if re.search(rx, spaced)), None)
    if cab or 'cab' in tokens:
        found.add('pickup')
    return found, cab


def years(spaced):
    return [int(y) for y in re.findall(r'\b(19[5-9]\d|20[0-3]\d)\b', spaced)]


def car_category(entry, pred):
    spaced = cnorm(pred)
    compact = spaced.replace(' ', '')
    if compact == cnorm(entry['class']).replace(' ', ''):
        return 'dung', 'khớp tên lớp'
    excluded = any(re.search(rx, spaced) for rx in entry['exclude'])
    hit_name = not excluded and any(n in compact for n in entry['names'])
    hit_twin = any(n in compact for n in entry['twins'])
    hit_broad = any(n in compact for n in entry['broader'])
    if not (hit_name or hit_twin or hit_broad):
        return 'sai', 'khác dòng xe'
    ys = years(spaced)
    lo, hi = entry['years']
    if ys and not any(lo <= y <= hi for y in ys):
        return 'sai_doi', f'năm {ys} ngoài đời {lo}–{hi}'
    found, cab = bodies(spaced)
    allowed = {entry['body'], *entry['body_alt']}
    if found - allowed:
        return 'sai_kieu', f'kiểu thân {sorted(found - allowed)} khác {entry["body"]}'
    if cab and entry['cab']:
        ok = {entry['cab']} | ({'quad'} if entry['cab'] == 'extended' or 'quad' in entry['body_alt'] else set())
        if cab not in ok:
            return 'sai_kieu', f'kiểu cabin {cab} khác {entry["cab"]}'
    if not (hit_name or hit_twin):
        return 'cung_dong', 'đúng dòng xe nhưng thiếu/khác phiên bản'
    if not ys:
        return 'cung_dong', 'đúng xe nhưng thiếu năm'
    return 'dong_nghia', 'xe rebadge/đổi tên cùng đời' if hit_twin and not hit_name else 'cùng xe, cùng đời'

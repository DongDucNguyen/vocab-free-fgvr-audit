"""Pilot B step 2: cross-check the v1 synonym lists against Wikidata / English Wikipedia.

Network is used only to read public Wikimedia APIs; every raw response is cached under
outputs/pilot_b/wiki_cache/ (re-runs are offline). Only plant/car names are sent.

Flowers: anchor each class on its Wikidata taxon (P225 = first scientific name, else the
class name via enwiki), then check every listed name: same item / listed taxon synonym
(P1420) / ancestor (P171 chain) / other item / not found. Wikidata English aliases and
common names (P1843) not in v1 are reported as candidate additions.
Cars: find the class's enwiki article (search by class name), parse every
{{Infobox automobile}}, compare the class year and our generation range with the
production / model-year spans, and look for the twins in the article text.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import write_json  # noqa: E402
from pilot_b.flowers_synonyms import FLOWERS  # noqa: E402
from pilot_b.cars_synonyms import CARS  # noqa: E402
from pilot_b.matching import fkey, cnorm  # noqa: E402

CACHE = ROOT / 'outputs/pilot_b/wiki_cache'
OUT = ROOT / 'outputs/pilot_b'
UA = 'PilotB-synonym-check/1.0 (academic research script; low volume)'
WP = 'https://en.wikipedia.org/w/api.php'
WD = 'https://www.wikidata.org/w/api.php'
SPARQL = 'https://query.wikidata.org/sparql'
STATS = {'requests': 0, 'cache_hits': 0}


def get(url, params):
    query = urllib.parse.urlencode(params)
    key = hashlib.sha256((url + '?' + query).encode()).hexdigest()[:32]
    path = CACHE / f'{key}.json'
    if path.exists():
        STATS['cache_hits'] += 1
        return json.loads(path.read_text(encoding='utf8'))['response']
    for attempt in range(10):
        try:
            request = urllib.request.Request(url + '?' + query, headers={'User-Agent': UA, 'Accept': 'application/json'})
            with urllib.request.urlopen(request, timeout=60) as r:
                data = json.loads(r.read().decode())
            break
        except urllib.error.HTTPError as error:
            if attempt == 9 or error.code not in (429, 500, 502, 503, 504):
                raise
            wait = int(error.headers.get('retry-after') or 10) + 5
            STATS['rate_limited'] = STATS.get('rate_limited', 0) + 1
            print(f'  HTTP {error.code}, waiting {wait}s', flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 9:
                raise
            print('  retry', error, flush=True)
            time.sleep(10)
    STATS['requests'] += 1
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'url': url, 'params': params, 'fetched_unix': time.time(), 'response': data},
                               ensure_ascii=False), encoding='utf8')
    time.sleep(1.5)
    return data


def chunks(items, n=50):
    items = list(items)
    for i in range(0, len(items), n):
        yield items[i:i + n]


def resolve_titles(names):
    """enwiki title -> (final title, wikidata QID) following redirects. enwiki titles are case-sensitive
    after the first letter, so a sentence-case variant ("Fire lily") is tried when "Fire Lily" is missing."""
    names = set(names)
    out = _resolve(names)
    variants = {n[:1].upper() + n[1:].lower(): n for n in names if n not in out}
    for v, (title, qid) in _resolve(set(variants)).items():
        out[variants[v]] = (title, qid)
    return out


def _resolve(names):
    out = {}
    for batch in chunks(sorted(set(names))):
        data = get(WP, {'action': 'query', 'titles': '|'.join(batch), 'redirects': 1, 'prop': 'pageprops',
                        'ppprop': 'wikibase_item', 'format': 'json'})['query']
        mapping = {n: n for n in batch}
        for kind in ('normalized', 'redirects'):
            for step in data.get(kind, []):
                for n, cur in mapping.items():
                    if cur == step['from']:
                        mapping[n] = step['to']
        pages = {p['title']: p for p in data.get('pages', {}).values()}
        for n, title in mapping.items():
            page = pages.get(title)
            if page and 'missing' not in page and 'invalid' not in page:
                out[n] = (title, page.get('pageprops', {}).get('wikibase_item'))
    return out


def taxon_items(names):
    """scientific name -> list of QIDs with that P225."""
    # WDQS (SPARQL) rate-limited this client; use Wikidata's search index instead.
    out = {}
    for name in sorted(set(names)):
        clean = name.replace("'", '').replace('"', '')
        hits = get(WD, {'action': 'query', 'list': 'search', 'srsearch': f'haswbstatement:"P225={clean}"',
                        'srlimit': 5, 'format': 'json'})['query']['search']
        if hits:
            out[name] = [h['title'] for h in hits]
    return out


ENTITIES = {}


def entities(qids):
    need = [q for q in set(qids) if q and q not in ENTITIES]
    for batch in chunks(sorted(need)):
        data = get(WD, {'action': 'wbgetentities', 'ids': '|'.join(batch), 'props': 'labels|aliases|claims|sitelinks',
                        'languages': 'en', 'sitefilter': 'enwiki', 'format': 'json'})
        ENTITIES.update(data.get('entities', {}))
    return {q: ENTITIES.get(q, {}) for q in qids if q}


def claim_values(entity, prop):
    vals = []
    for c in entity.get('claims', {}).get(prop, []):
        v = c.get('mainsnak', {}).get('datavalue', {}).get('value')
        if isinstance(v, dict) and 'id' in v:
            vals.append(v['id'])
        elif isinstance(v, dict) and 'text' in v:
            if v.get('language') == 'en':
                vals.append(v['text'])
        elif isinstance(v, str):
            vals.append(v)
    return vals


def names_of(entity):
    names = set()
    if 'en' in entity.get('labels', {}):
        names.add(entity['labels']['en']['value'])
    names.update(a['value'] for a in entity.get('aliases', {}).get('en', []))
    names.update(claim_values(entity, 'P1843'))
    names.update(claim_values(entity, 'P225'))
    if 'enwiki' in entity.get('sitelinks', {}):
        names.add(entity['sitelinks']['enwiki']['title'])
    return names


def ancestors_batch(qids, depth=8):
    """First-parent (P171) chains for many items, fetched level by level in batches."""
    chains = {q: [] for q in qids}
    current = {q: q for q in qids}
    for _ in range(depth):
        entities(list(current.values()))
        nxt = {}
        for q, cur in current.items():
            parents = claim_values(ENTITIES.get(cur, {}), 'P171')
            if parents:
                chains[q].append(parents[0])
                nxt[q] = parents[0]
        if not nxt:
            break
        current = nxt
    entities([p for c in chains.values() for p in c])
    return chains


def label(q):
    e = ENTITIES.get(q, {})
    return e.get('labels', {}).get('en', {}).get('value', q)


def verify_flowers():
    all_names = {n for e in FLOWERS for n in [e['class']] + e['scientific'] + e['common'] + e['broader'] + e['ambiguous']}
    titles = resolve_titles(all_names)
    sci_names = {n for e in FLOWERS for n in e['scientific'] + e['broader'] + ([e['genus']] if e['genus'] else [])}
    taxa = taxon_items(sci_names)
    entities([q for qs in taxa.values() for q in qs] + [q for _, q in titles.values()])
    # Search hits are ranked by relevance; keep only items whose P225 is exactly the name.
    taxa = {n: [q for q in qs if n in claim_values(ENTITIES.get(q, {}), 'P225')] or qs for n, qs in taxa.items()}
    other_keys = {}
    for e in FLOWERS:
        for n in [e['class']] + e['scientific'] + e['common']:
            other_keys.setdefault(fkey(n), set()).add(e['class'])
    report = []
    anchors = {}
    for e in FLOWERS:
        if e['scientific'] and taxa.get(e['scientific'][0]):
            anchors[e['class']] = taxa[e['scientific'][0]][0]
        elif e['class'] in titles:
            anchors[e['class']] = titles[e['class']][1]
    all_chains = ancestors_batch([q for q in anchors.values() if q])
    for e in FLOWERS:
        anchor = anchors.get(e['class'])
        row = {'class': e['class'], 'rank': e['rank'], 'confidence_v1': e['confidence'], 'anchor': anchor,
               'anchor_label': None, 'names': [], 'wikidata_new_names': []}
        if not anchor:
            row['status'] = 'khong_neo_duoc'
            report.append(row)
            continue
        ent = entities([anchor])[anchor]
        row['anchor_label'] = label(anchor)
        known = {fkey(n) for n in names_of(ent)}
        synonyms = set(claim_values(ent, 'P1420'))
        chain = all_chains[anchor]
        def check(name, kind):
            item = (taxa.get(name) or [None])[0] if kind in ('scientific', 'broader') else None
            item = item or (titles.get(name) or (None, None))[1]
            if fkey(name) in known or item == anchor:
                status = 'cung_muc'
            elif item and item in synonyms:
                status = 'ten_dong_nghia_wikidata'
            elif item and item in chain:
                status = 'to_tien'
            elif item:
                status = 'muc_khac'
            else:
                status = 'khong_tim_thay'
            return {'name': name, 'kind': kind, 'status': status, 'item': item, 'item_label': label(item) if item else None}
        row['names'].append(check(e['class'], 'class'))
        row['names'] += [check(n, 'scientific') for n in e['scientific'][1:]]
        row['names'] += [check(n, 'common') for n in e['common']]
        row['names'] += [check(n, 'broader') for n in e['broader']]
        if e['genus']:
            g = (taxa.get(e['genus']) or [None])[0]
            row['genus_check'] = 'khop' if g and (g == anchor or g in chain) else ('khong_tim_thay' if not g else 'khong_khop')
        v1 = {fkey(n) for n in [e['class']] + e['scientific'] + e['common'] + e['broader'] + e['ambiguous']}
        for n in sorted(names_of(ent)):
            k = fkey(n)
            if k and k not in v1:
                clash = sorted(other_keys.get(k, set()) - {e['class']})
                row['wikidata_new_names'].append({'name': n, 'clashes_with_class': clash})
        bad = [x for x in row['names'] if x['kind'] in ('class', 'scientific', 'common') and x['status'] == 'muc_khac']
        row['status'] = 'can_xem' if bad else 'on'
        report.append(row)
    return report


INFOBOX = re.compile(r'\{\{\s*Infobox automobile', re.I)
FIELD = re.compile(r'^\s*\|\s*(production|model_years|model years|aka|related|name|body_style|class)\s*=\s*(.*)$', re.I | re.M)


def infoboxes(text):
    boxes = []
    for m in INFOBOX.finditer(text):
        depth, i = 0, m.start()
        while i < len(text) - 1:
            if text[i:i+2] == '{{':
                depth += 1; i += 2; continue
            if text[i:i+2] == '}}':
                depth -= 1; i += 2
                if depth == 0:
                    break
                continue
            i += 1
        body = text[m.start():i]
        fields = {}
        for f, v in FIELD.findall(body):
            fields.setdefault(f.lower().replace(' ', '_'), v.strip())
        boxes.append(fields)
    return boxes


def spans(text):
    text = re.sub(r'<ref.*?(</ref>|/>)', ' ', text or '', flags=re.S)
    text = text.replace('&ndash;', '–').replace('{{snd}}', '–').replace('{{ndash}}', '–')
    out = []
    for a, b in re.findall(r'((?:19|20)\d\d)\s*(?:–|-|—|to|\{\{\s*ndash\s*\}\})\s*((?:19|20)\d\d|present)', text, re.I):
        out.append((int(a), 2026 if b.lower() == 'present' else int(b)))
    if not out:
        out += [(int(y), int(y)) for y in re.findall(r'\b((?:19|20)\d\d)\b', text)]
    return out


def verify_cars():
    report = []
    for e in CARS:
        query = re.sub(r'\b(19|20)\d\d\b', '', e['class']).replace('Conv.', '').strip()
        hits = get(WP, {'action': 'query', 'list': 'search', 'srsearch': query, 'srlimit': 3, 'format': 'json'})['query']['search']
        cls_year = int(re.findall(r'\b((?:19|20)\d\d)\b', e['class'])[-1])
        row = {'class': e['class'], 'search': query, 'years_v1': e['years'], 'confidence_v1': e['confidence'],
               'article': None, 'spans': [], 'class_year_in_article': None, 'range_check': None, 'twins': {}, 'aka': []}
        for hit in hits:
            data = get(WP, {'action': 'query', 'prop': 'revisions', 'rvprop': 'content', 'rvslots': 'main',
                            'titles': hit['title'], 'redirects': 1, 'format': 'json'})
            page = next(iter(data['query']['pages'].values()))
            text = page.get('revisions', [{}])[0].get('slots', {}).get('main', {}).get('*', '')
            boxes = infoboxes(text)
            if not boxes:
                continue
            row['article'] = page['title']
            for b in boxes:
                for s in spans(b.get('production', '')) + spans(b.get('model_years', '')):
                    row['spans'].append(list(s))
                if b.get('aka'):
                    row['aka'].append(re.sub(r'<.*?>|\[\[|\]\]|\{\{.*?\}\}', ' ', b['aka'])[:300].strip())
            compact = cnorm(text).replace(' ', '')
            row['twins'] = {t: t in compact for t in e['twins']}
            break
        lo, hi = e['years']
        if row['spans']:
            row['class_year_in_article'] = any(a <= cls_year <= b for a, b in row['spans'])
            containing = [s for s in row['spans'] if s[0] <= cls_year <= s[1]] or row['spans']
            best = min(containing, key=lambda s: abs(s[0] - lo) + abs(s[1] - hi))
            row['closest_span'] = best
            row['range_check'] = 'khop' if abs(best[0] - lo) <= 1 and abs(best[1] - hi) <= 1 else 'lech'
        else:
            row['range_check'] = 'khong_doc_duoc'
        report.append(row)
        print(f"{e['class'][:45]:45s} -> {row['article']} {row['range_check']} {row.get('closest_span')}", flush=True)
    return report


def verify_cars_pass2(report):
    """For rows that did not match: search 5 candidates with the class year, fetch all in one call,
    and pick the article whose infobox span contains the class year most narrowly."""
    by = {e['class']: e for e in CARS}
    for row in report:
        if row['range_check'] == 'khop':
            continue
        e = by[row['class']]
        year = int(re.findall(r'\b((?:19|20)\d\d)\b', e['class'])[-1])
        query = re.sub(r'\b(19|20)\d\d\b', '', e['class']).replace('Conv.', '').strip() + f' {year}'
        hits = get(WP, {'action': 'query', 'list': 'search', 'srsearch': query, 'srlimit': 5, 'format': 'json'})['query']['search']
        if not hits:
            continue
        data = get(WP, {'action': 'query', 'prop': 'revisions', 'rvprop': 'content', 'rvslots': 'main',
                        'titles': '|'.join(h['title'] for h in hits), 'redirects': 1, 'format': 'json'})
        best = None
        order = {h['title']: i for i, h in enumerate(hits)}
        for page in data['query']['pages'].values():
            text = page.get('revisions', [{}])[0].get('slots', {}).get('main', {}).get('*', '')
            for b in infoboxes(text):
                for s in spans(b.get('production', '')) + spans(b.get('model_years', '')):
                    if s[0] <= year <= s[1]:
                        key = (s[1] - s[0], order.get(page['title'], 9))
                        if best is None or key < best[0]:
                            best = (key, page['title'], list(s), cnorm(text).replace(' ', ''))
        if best:
            lo, hi = e['years']
            row['pass2'] = {'query': query, 'article': best[1], 'span': best[2],
                            'range_check': 'khop' if abs(best[2][0] - lo) <= 1 and abs(best[2][1] - hi) <= 1 else 'lech',
                            'twins': {t: t in best[3] for t in e['twins']}}
        else:
            row['pass2'] = {'query': query, 'article': None, 'range_check': 'khong_doc_duoc'}
        print(f"pass2 {e['class'][:45]:45s} -> {row['pass2'].get('article')} {row['pass2']['range_check']} {row['pass2'].get('span')}", flush=True)
    return report


def main():
    flowers = verify_flowers()
    write_json(OUT/'wiki_check_flowers_v1.json', flowers)
    if '--flowers-only' in sys.argv:
        print(STATS)
        return
    cars = verify_cars_pass2(verify_cars())
    write_json(OUT/'wiki_check_cars_v1.json', cars)
    write_json(OUT/'wiki_check_stats.json', dict(STATS, cache_dir=str(CACHE.relative_to(ROOT))))
    print(STATS)


if __name__ == '__main__':
    main()

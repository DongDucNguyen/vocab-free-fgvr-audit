"""Pilot C, method v5: v4 with a stronger anchor (0.7 instead of 0.5), confirmed on FRESH data (17/12/2026).

Goal set by the team: a gain over FiNDR v1 that is never negative (cACC, mean of 10 seeds, every cell).

Why (exploration of 17/12/2026 on ALL 19 cells already scored: 8 Pilot C dev, 4 v4 fresh, 7 v4x; all are now
development data, so none of this is evidence):
  * v4 (anchor 0.5) is negative on Dogs long-tail (-1.97 / -1.02). Its prototypes drift toward image clusters
    that do not follow breeds.
  * Tried, label-free: anchor 0.6/0.65/0.7/0.8; per-row shrinkage n/(n+tau); margin-filtered and soft
    (temperature) refinement; logit ensemble of C0 and refined C; a trust region on the share of changed
    predictions; merge none/lexical/LLM.
  * Anchor 0.7 with the v2 LLM merge was the only simple rule with every cell >= 0: mean gain +2.99, minimum
    +0.87 (Dogs long-tail missing20). Anchor 0.65: mean +3.06, minimum +0.59. Anchor 0.7 was already one of the
    three settings in the v4 protocol (dev mean +3.81). The mean is about the same as v4 (+2.95) and the
    worst cell is better by ~2.9 points; the price is ~1-2 points less on Flowers and PlantNet.
  * Shrinkage and margin filtering made Dogs much worse (down to -18). Soft refinement and ensembles stayed
    negative on Dogs.

Method v5 (frozen here): exactly scripts/pilot_c_v4.py (names, votes, v2 merge, alpha 0.7, L2 rows,
10 refinement steps) with anchor 0.7. Baseline FiNDR v1 with the same names. Ablations: v3, v4 (anchor 0.5),
v5 without the merge (`v5_nomerge`).

Fresh confirmation (never scored in this project; protocol fixed before any of their images is opened or any
request is sent; same long-tail design as v4: random class order, round(H/sqrt(rank)) images, min 2, H = 20,
`longtail_missing20` drops the last ceil(20%) classes and reuses the same VLM answers):
  * FGVC-Aircraft 2013b, variant level (100 classes): pool = trainval, test = test (3,333). Images used as
    released (copyright banner not cropped), CLIP mean/std.
  * Food-101 (101 classes): pool = official train, test = 50 images per class drawn (seed) from the official
    test split (5,050). CLIP mean/std.
  Train images byte-identical to a test image are removed from the pool before sampling.
Stress test (secondary, test images already seen): Stanford Dogs long-tail (v4x manifests) with a NEW Qwen
  answer per discovery image and a new meta and merge call (`dogs_r2`), cells longtail and longtail_missing20.

Primary endpoint: on each of the 4 fresh cells, the mean (10 seeds) cACC gain of v5 over FiNDR v1 is >= 0.
Reported as well: mean gain on the fresh cells, Dogs r2 cells, all 19 development cells, sACC, ablations.

Stages: plan, prepare, meta, main, import, merge, features, eval, seen, report.
`meta`, `main`, `merge` need --send and OPENROUTER_API_KEY (otherwise dry run).
"""
import argparse
import functools
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, vocabulary, deny_network  # noqa: E402
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_json_response, parse_name  # noqa: E402
from scripts.pilot_c_v2 import MERGE_PROMPT  # noqa: E402
import scripts.pilot_c_v4 as v4  # noqa: E402
import scripts.pilot_v4x as vx  # noqa: E402

SEED = 20261217
OUT = ROOT / 'outputs/pilot_c_v5'
PROTOCOL = ROOT / 'configs/pilot_c_v5.json'
ANCHOR_V5 = 0.7
HEAD = 20
FOOD_TEST_PER_CLASS = 50
LT = ['longtail', 'longtail_missing20']
FRESH = ['aircraft', 'food']
AIR = ROOT / 'datasets/aircraft/fgvc-aircraft-2013b/data'
FOOD = ROOT / 'datasets/food101/food-101'
# name run -> (dataset, manifest used for the VLM)
RUNS = {'aircraft': ('aircraft', 'longtail'), 'food': ('food', 'longtail'), 'dogs_r2': ('dogs', 'longtail')}
CELLS = {f'{d}/{s}': (d, s, d) for d in FRESH for s in LT}
CELLS.update({f'dogs_r2/{s}': ('dogs', s, 'dogs_r2') for s in LT})
PRIMARY = [f'{d}/{s}' for d in FRESH for s in LT]
VARIANTS = {'v1': dict(merge=False, normalise=False, refine=False, anchor=None),
            'v3': dict(merge=True, normalise=True, refine=False, anchor=None),
            'v4': dict(merge=True, normalise=True, refine=True, anchor=0.5),
            'v5_nomerge': dict(merge=False, normalise=True, refine=True, anchor=ANCHOR_V5),
            'v5': dict(merge=True, normalise=True, refine=True, anchor=ANCHOR_V5)}


def manifest_path(dataset, scenario):
    if dataset == 'dogs':
        return vx.manifest_path('dogs', scenario)
    return ROOT / f'outputs/manifests/pilot_c_v5_{dataset}_{scenario}.json'


# ------------------------------------------------------------------ plan (annotation files only)
def aircraft_lists():
    names = [l.strip() for l in (AIR / 'variants.txt').read_text(encoding='utf8').splitlines() if l.strip()]
    index = {n: i for i, n in enumerate(names)}
    out = {}
    for split in ['trainval', 'test']:
        rows = []
        for line in (AIR / f'images_variant_{split}.txt').read_text(encoding='utf8').splitlines():
            if line.strip():
                image, variant = line.split(' ', 1)
                rows.append((image, index[variant.strip()]))
        out[split] = rows
    return names, out


def food_lists():
    classes = [l.strip() for l in (FOOD / 'meta/classes.txt').read_text(encoding='utf8').splitlines() if l.strip()]
    names = [l.strip() for l in (FOOD / 'meta/labels.txt').read_text(encoding='utf8').splitlines() if l.strip()]
    index = {c: i for i, c in enumerate(classes)}
    out = {}
    for split in ['train', 'test']:
        items = json.loads((FOOD / f'meta/{split}.json').read_text(encoding='utf8'))
        out[split] = sorted((f, index[c]) for c, files in items.items() for f in files)
    return names, out


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_c_v5.json deliberately to re-plan.')
    air_names, air = aircraft_lists()
    food_names, food = food_lists()
    rng = random.Random(f'{SEED}:food:test')
    by_class = {}
    for f, l in food['test']:
        by_class.setdefault(l, []).append(f)
    food_test = sorted(f for l in sorted(by_class) for f in rng.sample(sorted(by_class[l]), FOOD_TEST_PER_CLASS))
    protocol = {'version': 'pilot_c_v5', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'v4_script_sha256': sha256(ROOT / 'scripts/pilot_c_v4.py'), 'v4x_script_sha256': sha256(ROOT / 'scripts/pilot_v4x.py'),
                'v2_script_sha256': sha256(ROOT / 'scripts/pilot_c_v2.py'), 'description': __doc__.strip(),
                'seed': SEED, 'head': HEAD, 'alpha': v4.ALPHA, 'anchor': ANCHOR_V5, 'steps': v4.STEPS,
                'primary_cells': PRIMARY, 'cells': CELLS, 'endpoint': 'every primary cell: mean cACC(v5) - mean cACC(v1) >= 0',
                'merge_prompt': MERGE_PROMPT, 'meta_prompt': META_PROMPT,
                'aircraft': {'class_names': air_names, 'trainval': len(air['trainval']), 'test': len(air['test'])},
                'food': {'class_names': food_names, 'train': len(food['train']), 'test_full': len(food['test']),
                         'test_files': food_test}}
    for dataset in FRESH:
        n = len(protocol[dataset]['class_names'])
        order = list(range(n))
        random.Random(f'{SEED}:{dataset}:order').shuffle(order)
        cut = n - math.ceil(0.2 * n)
        protocol[dataset].update({'class_order': order, 'missing_in_longtail_missing20': sorted(order[cut:])})
    write_json(PROTOCOL, protocol)
    print('Protocol fixed:', PROTOCOL.relative_to(ROOT))


def check_protocol():
    protocol = read_json(PROTOCOL)
    if protocol['script_sha256'] != sha256(Path(__file__)):
        print('WARNING: script changed after the protocol was fixed; record why in the report.')
    for key, path in [('v4_script_sha256', 'scripts/pilot_c_v4.py'), ('v2_script_sha256', 'scripts/pilot_c_v2.py')]:
        if protocol[key] != sha256(ROOT / path):
            raise ValueError(f'{path} changed after the protocol was fixed')
    return protocol


# ------------------------------------------------------------------ prepare (opens images)
def rel(path):
    return str(Path(path).relative_to(ROOT)).replace('\\', '/')


def longtail(dataset, protocol, pool, test, names, extra):
    info = protocol[dataset]
    by_class = {}
    for r in sorted(pool, key=lambda r: r['id']):
        by_class.setdefault(r['label'], []).append(r)
    rng = random.Random(f'{SEED}:{dataset}:images')
    discovery = []
    for rank, label in enumerate(info['class_order'], 1):
        n = min(len(by_class[label]), max(2, round(HEAD / math.sqrt(rank))))
        discovery += rng.sample(by_class[label], n)
    discovery.sort(key=lambda r: (r['label'], r['id']))
    missing = set(info['missing_in_longtail_missing20'])
    for scenario in LT:
        rows = discovery if scenario == 'longtail' else [r for r in discovery if r['label'] not in missing]
        write_json(manifest_path(dataset, scenario), {
            'dataset': dataset, 'discovery': rows, 'test': test, 'class_names': names,
            'provenance': dict(extra, dataset=dataset, scenario=scenario, source='pilot_c_v5_fresh_confirmation',
                               discovery_images=len(rows), classes_with_images=len({r['label'] for r in rows}),
                               test_images=len(test), classes=len(names), comparable_to_table1=False,
                               protocol_sha256=sha256(PROTOCOL), api_calls_made=0)})
        print(dataset, scenario, len(rows), 'discovery images,', len({r['label'] for r in rows}), 'classes')


def prepare(args):
    protocol = check_protocol()
    if 'aircraft' in args.datasets:
        names, lists = aircraft_lists()
        row = lambda f, l, s: {'id': f, 'path': rel(AIR / 'images' / f'{f}.jpg'), 'label': l, 'split': s}
        test = [row(f, l, 'test') for f, l in sorted(lists['test'])]
        train = [dict(row(f, l, 'trainval'), key=f'aircraft_v5/{f}') for f, l in sorted(lists['trainval'])]
        for r in train:
            r['sha256'] = sha256(ROOT / r['path'])
        pool, dropped = vx.drop_test_copies(train, test)
        longtail('aircraft', protocol, pool, test, names, {'train_images_dropped_identical_to_test': dropped})
    if 'food' in args.datasets:
        names, lists = food_lists()
        label = dict(lists['test'])
        row = lambda f, l, s: {'id': f, 'path': rel(FOOD / 'images' / f'{f}.jpg'), 'label': l, 'split': s}
        test = [row(f, label[f], 'test') for f in protocol['food']['test_files']]
        train = [dict(row(f, l, 'train'), key=f'food_v5/{f}') for f, l in sorted(lists['train'])]
        # hash only the classes' sampled candidates would be cheaper, but the whole pool keeps the rule simple
        for r in train:
            r['sha256'] = sha256(ROOT / r['path'])
        pool, dropped = vx.drop_test_copies(train, test)
        longtail('food', protocol, pool, test, names, {'train_images_dropped_identical_to_test': dropped})


# ------------------------------------------------------------------ VLM
def run_dir(run):
    return OUT / 'names' / run


def meta(args):
    check_protocol()
    for run in args.runs:
        dataset, scenario = RUNS[run]
        rows = read_json(manifest_path(dataset, scenario))['discovery']
        triple = [rows[0], rows[len(rows) // 2], rows[-1]]
        print(f'{run}: 1 meta request (upstream rule)')
        if not args.send or (run_dir(run) / 'meta.json').exists():
            continue
        image_part, call = v4.client(args)
        response = call([{'role': 'user', 'content': [image_part(ROOT / r['path']) for r in triple] + [{'type': 'text', 'text': META_PROMPT}]}])
        parsed = parse_json_response(response['raw_text'])
        if not (isinstance(parsed, dict) and set(parsed) == set(META_FIELDS)):
            sys.exit(f'{run}: meta answer did not parse: {response["raw_text"][:200]}')
        write_json(run_dir(run) / 'meta_call.json', {'image_keys': [r['key'] for r in triple], 'response': response})
        write_json(run_dir(run) / 'meta.json', parsed)
        print(' ', parsed)


def main_stage(args):
    check_protocol()
    for run in args.runs:
        dataset, scenario = RUNS[run]
        rows = read_json(manifest_path(dataset, scenario))['discovery']
        path = run_dir(run) / 'responses.json'
        responses = read_json(path) if path.exists() else {}
        todo = [r for r in rows if r['key'] not in responses]
        if args.redo_failed:
            todo += [r for r in rows if r['key'] in responses and not v4.parses(responses[r['key']]['raw_text'])]
        print(f'{run}: {len(rows)} images, {len(responses)} saved, {len(todo)} to send')
        if not args.send:
            continue
        m = read_json(run_dir(run) / 'meta.json')
        expert = f"You are a professional {m['expert_name']} and an expert in {m['category_singular']} classification.\n    "
        prompt = (f"What is the exact {m['category_singular']} {m['unit_singular']} in the provided image?"
                  '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.')
        image_part, call = v4.client(args)
        write_json(run_dir(run) / 'run_provenance.json', {'model': 'qwen/qwen2.5-vl-72b-instruct', 'system': expert,
                                                          'prompt': prompt, 'protocol_sha256': sha256(PROTOCOL)})
        for n, row in enumerate(todo, 1):
            responses[row['key']] = call([{'role': 'developer', 'content': expert},
                                          {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(ROOT / row['path'])]}])
            write_json(path, responses)
            if n % 25 == 0 or n == len(todo):
                print(f'  {run} {n}/{len(todo)}; last {responses[row["key"]]["raw_text"][:70]!r}', flush=True)


def import_stage(args):
    for cell, (dataset, scenario, run) in CELLS.items():
        path = run_dir(run) / 'responses.json'
        if not path.exists():
            print(cell, 'no responses yet')
            continue
        responses = read_json(path)
        keys = [r['key'] for r in read_json(manifest_path(dataset, scenario))['discovery']]
        if any(k not in responses for k in keys):
            print(cell, 'responses incomplete; skipped')
            continue
        records, failures = {}, []
        for k in keys:
            raw = responses[k]['raw_text']
            try:
                name, good = parse_name(raw), True
            except (ValueError, TypeError) as error:
                name, good = None, False
                failures.append({'key': k, 'error': str(error), 'raw': raw[:200]})
            records[k] = {'guessed_classnames': {'1': name} if good else {}, 'model_main_success': good,
                          'model_service_success': good, 'model_main_response': raw}
        write_json(OUT / cell / 'parse_audit.json', {'total': len(records), 'failures': failures})
        if failures:
            sys.exit(f'{len(failures)} parse failures in {cell}: run main --redo-failed --send')
        write_json(OUT / cell / 'records.json', records)
        print(cell, len(records), 'records')


def merge(args):
    check_protocol()
    for run in args.runs:
        cells = [c for c, (_, _, r) in CELLS.items() if r == run]
        if not all((OUT / c / 'records.json').exists() for c in cells):
            print(run, 'records not ready; skipped')
            continue
        names = sorted(set().union(*[vocabulary(read_json(OUT / c / 'records.json')) for c in cells]))
        m = read_json(run_dir(run) / 'meta.json')
        prompt = MERGE_PROMPT.format(category=m['category_singular'], unit=m['unit_singular'], units=m['unit_plural'], names='\n'.join(names))
        target = run_dir(run) / 'merge_call.json'
        print(f'{run}: 1 text-only merge request, {len(names)} names')
        if not args.send or target.exists():
            continue
        _, call = v4.client(args)
        response = call([{'role': 'user', 'content': prompt}])
        try:
            obj = parse_json_response(response['raw_text'])
            groups = [[n for n in g if isinstance(n, str)] for g in obj['groups'] if isinstance(g, list)]
        except (ValueError, KeyError, TypeError):
            groups = []
        write_json(target, {'names': names, 'prompt': prompt, 'response': response, 'groups': groups,
                            'unknown_names_ignored': sorted({n for g in groups for n in g if n not in names})})
        print(f'  {len(groups)} groups')


# ------------------------------------------------------------------ features and scoring
def feature_dir(dataset):
    return vx.OUT / 'features' / 'dogs' if dataset == 'dogs' else OUT / 'features' / dataset


def paths(cell):
    dataset, scenario, _ = CELLS[cell]
    feat = feature_dir(dataset)
    return {'manifest': manifest_path(dataset, scenario), 'records': OUT / cell / 'records.json',
            'votes': feat / scenario / 'discovery_L14.pt', 'test': feat / 'test_B16.pt',
            'views': lambda seed: feat / scenario / f'discovery_B16_views_seed{seed}.pt'}


def features(args):
    deny_network()
    import torch
    from pilot_a.run_local import load_clip, image_features, augmented_features, transforms_for, cache_tensor
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():
        for dataset in args.datasets:
            feat = feature_dir(dataset)
            voter = load_clip('ViT-L/14', device)
            for s in LT:
                cache_tensor(feat / s / 'discovery_L14.pt',
                             lambda: image_features(voter, read_json(manifest_path(dataset, s))['discovery'], transforms_for(dataset), device, 1))
            del voter
            base = load_clip('ViT-B/16', device)
            test = read_json(manifest_path(dataset, 'longtail'))['test']
            cache_tensor(feat / 'test_B16.pt', lambda: image_features(base, test, transforms_for(dataset), device, 32))
            for s in LT:
                rows = read_json(manifest_path(dataset, s))['discovery']
                for seed in range(1, 11):
                    cache_tensor(feat / s / f'discovery_B16_views_seed{seed}.pt', lambda: augmented_features(base, rows, dataset, device, 32, seed))
            del base


def score(cell_paths, groups, kw):
    """v4.score with the refinement anchor set per variant (v4's refine is looked up at call time)."""
    original = v4.refine
    if kw['anchor'] is not None:
        v4.refine = functools.partial(original, anchor=kw['anchor'])
    try:
        return v4.score(cell_paths, groups, kw['merge'], kw['normalise'], kw['refine'])
    finally:
        v4.refine = original


def eval_stage(args):
    check_protocol()
    deny_network()
    for cell, (_, _, run) in CELLS.items():
        if run not in args.runs:
            continue
        if not (OUT / cell / 'records.json').exists() or not (run_dir(run) / 'merge_call.json').exists():
            print(cell, 'records or merge call missing; skipped')
            continue
        groups = read_json(run_dir(run) / 'merge_call.json')['groups']
        for variant, kw in VARIANTS.items():
            r = score(paths(cell), groups, kw)
            write_json(OUT / cell / f'{variant}.json', r)
            print(cell, variant, {k: round(v['mean'], 2) for k, v in r['metrics'].items()}, flush=True)


def seen_cells():
    cells = {}
    for d in v4.DEV_CELLS:
        for s in v4.DEV_CELLS[d]:
            cells[f'dev/{d}/{s}'] = (v4.v1_paths(d, s), v4.V2_OUT / d / 'merge_call.json')
    for d in v4.FRESH:
        for s in v4.SCENARIOS:
            cells[f'v4fresh/{d}/{s}'] = (v4.fresh_paths(d, s), v4.OUT / d / 'merge_call.json')
    for c in vx.CELLS:
        cells[f'v4x/{c}'] = (vx.paths(c), vx.merge_path(c))
    return cells


def seen(args):
    """v5 and v5_nomerge on the 19 development cells (all already seen; exploratory). v1/v3/v4 are on disk."""
    deny_network()
    for name, (cell_paths, merge_file) in seen_cells().items():
        groups = read_json(merge_file)['groups']
        for variant in ['v5', 'v5_nomerge']:
            target = OUT / 'seen' / name / f'{variant}.json'
            if target.exists():
                continue
            r = score(cell_paths, groups, VARIANTS[variant])
            write_json(target, r)
            print('seen', name, variant, round(r['metrics']['cACC']['mean'], 2), flush=True)


def report(args):
    import numpy as np

    def row(folder, label, cell, extra_folder=None):
        c = {}
        for v in VARIANTS:
            for f in [folder, extra_folder]:
                if f is not None and (f / f'{v}.json').exists():
                    c[v] = read_json(f / f'{v}.json')['metrics']
                    break
        if 'v5' not in c or 'v1' not in c:
            return None
        base = c['v1']['cACC']['mean']
        g = {v: c[v]['cACC']['mean'] - base for v in c}
        cells = ' | '.join(f"{c[v]['cACC']['mean']:.2f}" if v in c else '–' for v in VARIANTS)
        md.append(f"| {cell} | {label} | {cells} | {g['v5']:+.2f} | {c['v5']['sACC']['mean'] - c['v1']['sACC']['mean']:+.2f} |")
        return {'gain_v5': g['v5'], 'gain_v4': g.get('v4'), 'cACC': {v: c[v]['cACC']['mean'] for v in c},
                'sACC': {v: c[v]['sACC']['mean'] for v in c}}

    md = ['| Ô | Loại | ' + ' | '.join(VARIANTS) + ' | Chênh v5 | sACC v5 − v1 |', '|---|---|' + '---:|' * (len(VARIANTS) + 2)]
    data = {'protocol_sha256': sha256(PROTOCOL) if PROTOCOL.exists() else None, 'fresh': {}, 'stress': {}, 'seen': {}}
    for cell in CELLS:
        kind = 'fresh' if cell in PRIMARY else 'stress'
        r = row(OUT / cell, 'xác nhận mới (chính)' if kind == 'fresh' else 'Dogs, tên VLM mới (phụ)', cell)
        if r:
            data[kind][cell] = r
    for name, (cell_paths, _) in seen_cells().items():
        kind, rest = name.split('/', 1)
        old = {'dev': v4.OUT / 'dev' / rest, 'v4fresh': v4.OUT / rest, 'v4x': vx.OUT / rest}[kind]
        r = row(OUT / 'seen' / name, 'đã thấy (dev)', name, old)
        if r:
            data['seen'][name] = r
    md.append('')
    for kind in ['fresh', 'stress', 'seen']:
        if data[kind]:
            gains = [x['gain_v5'] for x in data[kind].values()]
            data[f'{kind}_mean_gain_v5'] = float(np.mean(gains))
            data[f'{kind}_min_gain_v5'] = float(np.min(gains))
            md.append(f'{kind}: {len(gains)} ô, chênh v5 trung bình {np.mean(gains):+.2f}, thấp nhất {np.min(gains):+.2f}, số ô âm {sum(g < 0 for g in gains)}')
    if len(data['fresh']) == len(PRIMARY):
        data['pass'] = all(x['gain_v5'] >= 0 for x in data['fresh'].values())
        md.append(f"Mốc chính (mọi ô mới ≥ 0): {'ĐẠT' if data['pass'] else 'KHÔNG ĐẠT'}")
    cost = 0.0
    for run in RUNS:
        p = run_dir(run) / 'responses.json'
        if p.exists():
            cost += sum(v.get('usage', {}).get('cost', 0) for v in read_json(p).values())
        for name in ['meta_call.json', 'merge_call.json']:
            if (run_dir(run) / name).exists():
                cost += read_json(run_dir(run) / name)['response'].get('usage', {}).get('cost', 0)
    data['api_cost_usd'] = cost
    md.append(f'Chi phí API v5: {cost:.4f} USD')
    write_json(OUT / 'report.json', data)
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'prepare', 'meta', 'main', 'import', 'merge', 'features', 'eval', 'seen', 'report'])
    parser.add_argument('--datasets', nargs='+', choices=FRESH, default=FRESH)
    parser.add_argument('--runs', nargs='+', choices=list(RUNS), default=list(RUNS))
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=40)
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    {'plan': plan, 'prepare': prepare, 'meta': meta, 'main': main_stage, 'import': import_stage, 'merge': merge,
     'features': features, 'eval': eval_stage, 'seen': seen, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

"""Pilot v4x: close the three ICCV gaps that need new data (16/12/2026).

Gap 1, Dogs (Stanford Dogs, 120 classes) was never evaluated:
  * `dogs/b3_published`: Table-1 setting with the authors' published Qwen answers on their 360 discovery
    images (3 per class, upstream `images_discovery_all_3`, keys mapped to the original files).
    Reproduction check: FiNDR v1 cACC within 1.5 points of Table 1 (58.1).
  * `dogs/b3_fresh`: the same 360 images, fresh Qwen2.5-VL-72B answers (upstream rule: one meta call on
    the first/middle/last image, then one call per image). Same +/-1.5 check, as Pilot A.
Gap 2, Cars was never a Pilot C v4 confirmation cell, and Dogs is unused data: four NEW cells, fixed here
  before any of their images is opened or any request is sent:
  * Cars: discovery pool = official train (8,144, mirror verified byte-identical on the test split),
    test = official test (8,041, labels from the devkit as in Pilot B).
  * Dogs: discovery pool = official train list (12,000), test = official test list (8,580).
  * Long-tail exactly as Pilot C v4: random class order (seed), round(H/sqrt(rank)) images, min 2, H = 20;
    `longtail_missing20` drops the last ceil(20%) classes and reuses the same VLM answers.
  * Train images byte-identical to any test image are removed from the pool before sampling.
  Method: Pilot C v4 frozen (scripts/pilot_c_v4.py: refine, VARIANTS, score; alpha 0.7, anchor 0.5,
  10 steps), unchanged. Baseline FiNDR v1 with the same names.
  Endpoint: mean cACC gain of v4 over v1 on the 4 new cells; reported against the same +3.0 bar.
  Also reported, exploratory: v4 on the two balanced Dogs cells and on Cars with published names
  (`cars/b3_published`, the Pilot B manifest).
Gap 3 (VLM variance) is scripts/vlm_repeats.py.

Preprocessing (declared): votes and test features use ImageNet mean/std, as upstream data/car196.py and
data/dog120.py `_transform` (same as Pets in Pilot A); TTA views use CLIP mean/std as upstream.

Stages: plan, prepare, meta, main, import, merge, features, eval, report.
`meta`, `main`, `merge` need --send and OPENROUTER_API_KEY (otherwise dry run).
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, vocabulary, deny_network, UPSTREAM  # noqa: E402
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_json_response, parse_name  # noqa: E402
from scripts.pilot_c_v2 import MERGE_PROMPT  # noqa: E402
import scripts.pilot_c_v4 as v4  # noqa: E402

SEED = 20261216
OUT = ROOT / 'outputs/pilot_v4x'
PROTOCOL = ROOT / 'configs/pilot_v4x.json'
HEAD, THRESHOLD, TABLE1_TOLERANCE = 20, 3.0, 1.5
TABLE1 = {'dogs': {'cACC': 58.1, 'sACC': 71.0}, 'cars': {'cACC': 56.1, 'sACC': 64.4}}
DOGS = ROOT / 'datasets/dogs'
CARS = ROOT / 'datasets/cars'
CARS_TRAIN = CARS / '_hf_mirror/cars_train'
LT = ['longtail', 'longtail_missing20']
# name run -> (dataset, manifest whose discovery images are sent to the VLM)
RUNS = {'cars_lt': ('cars', 'longtail'), 'dogs_lt': ('dogs', 'longtail'), 'dogs_b3': ('dogs', 'b3')}
# cell -> (dataset, manifest scenario, name source); name source is a RUNS key or 'published'
CELLS = {'cars/longtail': ('cars', 'longtail', 'cars_lt'), 'cars/longtail_missing20': ('cars', 'longtail_missing20', 'cars_lt'),
         'dogs/longtail': ('dogs', 'longtail', 'dogs_lt'), 'dogs/longtail_missing20': ('dogs', 'longtail_missing20', 'dogs_lt'),
         'dogs/b3_published': ('dogs', 'b3', 'published'), 'dogs/b3_fresh': ('dogs', 'b3', 'dogs_b3'),
         'cars/b3_published': ('cars', 'b3', 'published')}
PRIMARY = ['cars/longtail', 'cars/longtail_missing20', 'dogs/longtail', 'dogs/longtail_missing20']


def manifest_path(dataset, scenario):
    if (dataset, scenario) == ('cars', 'b3'):
        return ROOT / 'outputs/manifests/cars_published.json'
    return ROOT / f'outputs/manifests/v4x_{dataset}_{scenario}.json'


def upstream_names(stats):
    import ast
    tree = ast.parse((UPSTREAM / 'data/data_stats.py').read_text(encoding='utf8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(n, 'id', None) == stats for n in node.targets):
            return ast.literal_eval(node.value)['class_names']
    raise ValueError(stats)


# ------------------------------------------------------------------ plan (labels only, no image opened)
def dogs_lists():
    from scipy.io import loadmat
    lists = DOGS / 'lists'
    if not (lists / 'train_list.mat').exists():
        with tarfile.open(DOGS / '_download/lists.tar') as tar:
            tar.extractall(lists, filter='data')
    out = {}
    for split in ['train', 'test']:
        m = loadmat(lists / f'{split}_list.mat', squeeze_me=True)
        out[split] = [(str(f), int(l) - 1) for f, l in zip(m['file_list'], m['labels'])]
    return out


def cars_train_labels():
    from scipy.io import loadmat
    annos = loadmat(CARS / 'cars_196/devkit/cars_train_annos.mat', squeeze_me=True)['annotations']
    return [(str(a['fname']), int(a['class']) - 1) for a in annos]


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_v4x.json deliberately to re-plan.')
    dogs = dogs_lists()
    cars = cars_train_labels()
    protocol = {'version': 'pilot_v4x', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'v4_script_sha256': sha256(ROOT / 'scripts/pilot_c_v4.py'), 'v2_script_sha256': sha256(ROOT / 'scripts/pilot_c_v2.py'),
                'description': __doc__.strip(), 'seed': SEED, 'head': HEAD, 'threshold_cACC': THRESHOLD,
                'table1_tolerance': TABLE1_TOLERANCE, 'table1': TABLE1, 'primary_cells': PRIMARY, 'cells': CELLS,
                'v4_frozen': {'alpha': v4.ALPHA, 'anchor': v4.ANCHOR, 'steps': v4.STEPS},
                'merge_prompt': MERGE_PROMPT, 'meta_prompt': META_PROMPT,
                'dogs': {'class_names': upstream_names('DOG_STATS'), 'train': len(dogs['train']), 'test': len(dogs['test'])},
                'cars': {'class_names': read_json(manifest_path('cars', 'b3'))['class_names'], 'train': len(cars)}}
    for dataset in ['cars', 'dogs']:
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


def drop_test_copies(pool, test):
    test_hash = {sha256(ROOT / r['path']) for r in test}
    kept = [r for r in pool if r['sha256'] not in test_hash]
    return kept, len(pool) - len(kept)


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
            'provenance': dict(extra, dataset=dataset, scenario=scenario, source='pilot_v4x_fresh_confirmation',
                               discovery_images=len(rows), classes_with_images=len({r['label'] for r in rows}),
                               test_images=len(test), classes=len(names), comparable_to_table1=False,
                               protocol_sha256=sha256(PROTOCOL), api_calls_made=0)})
        print(dataset, scenario, len(rows), 'discovery images,', len({r['label'] for r in rows}), 'classes')


def prepare(args):
    protocol = check_protocol()
    if 'dogs' in args.datasets:
        if not (DOGS / 'Images').exists():
            print('Extracting Stanford Dogs images.tar ...', flush=True)
            with tarfile.open(DOGS / '_download/images.tar') as tar:
                tar.extractall(DOGS, filter='data')
        lists, names = dogs_lists(), protocol['dogs']['class_names']
        row = lambda f, l, s: {'id': f, 'path': rel(DOGS / 'Images' / f), 'label': l, 'split': s}
        test = [row(f, l, 'test') for f, l in sorted(lists['test'])]
        train = [dict(row(f, l, 'train'), key=f'dogs_v4x/{f}') for f, l in sorted(lists['train'])]
        for r in train:
            r['sha256'] = sha256(ROOT / r['path'])
        pool, dropped = drop_test_copies(train, test)
        longtail('dogs', protocol, pool, test, names, {'train_images_dropped_identical_to_test': dropped})
        # Table-1 discovery: the authors' published 3-per-class keys, mapped to original files.
        published = read_json(UPSTREAM / 'data/guessed_classnames/dog120/dogs_qwen.json')
        by_file = {Path(f).name: (f, l, s) for s, items in lists.items() for f, l in items}
        discovery = []
        for key in sorted(published):
            folder, filename = key.split('/')
            original = filename[len(folder) + 1:]
            f, l, s = by_file[original]
            if l != int(folder[:3]):
                raise ValueError(f'label mismatch for {key}')
            discovery.append(dict(row(f, l, s), key=key, sha256=sha256(DOGS / 'Images' / f)))
        overlap = [r['key'] for r in discovery if r['split'] == 'test']
        write_json(manifest_path('dogs', 'b3'), {
            'dataset': 'dogs', 'discovery': discovery, 'test': test, 'class_names': names,
            'provenance': {'source': 'author_published_discovery_keys', 'discovery_images': len(discovery),
                           'train_test_overlap': overlap, 'test_images': len(test), 'comparable_to_table1': not overlap,
                           'train_images_dropped_identical_to_test_in_longtail_pool': dropped, 'api_calls_made': 0}})
        print('dogs b3', len(discovery), 'discovery images, overlap with test:', len(overlap))
    if 'cars' in args.datasets:
        names = protocol['cars']['class_names']
        test = read_json(manifest_path('cars', 'b3'))['test']
        train = [{'id': f, 'path': rel(CARS_TRAIN / f), 'label': l, 'split': 'train', 'key': f'cars_v4x/{f}',
                  'sha256': sha256(CARS_TRAIN / f)} for f, l in sorted(cars_train_labels())]
        pool, dropped = drop_test_copies(train, test)
        longtail('cars', protocol, pool, test, names, {'train_images_dropped_identical_to_test': dropped,
                                                       'train_source': 'huggingface.co/datasets/iharabukhouski/stanford_cars'})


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
        m = read_json(run_dir(run) / 'meta.json') if (run_dir(run) / 'meta.json').exists() else None
        rows = read_json(manifest_path(dataset, scenario))['discovery']
        path = run_dir(run) / 'responses.json'
        responses = read_json(path) if path.exists() else {}
        todo = [r for r in rows if r['key'] not in responses]
        if args.redo_failed:
            todo += [r for r in rows if r['key'] in responses and not v4.parses(responses[r['key']]['raw_text'])]
        print(f'{run}: {len(rows)} images, {len(responses)} saved, {len(todo)} to send')
        if not args.send:
            continue
        if m is None:
            sys.exit(f'{run}: run meta first')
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


def cell_records_path(cell):
    return OUT / cell / 'records.json'


def import_stage(args):
    for cell, (dataset, scenario, source) in CELLS.items():
        if not manifest_path(dataset, scenario).exists():
            print(cell, 'manifest not prepared yet; skipped')
            continue
        keys = [r['key'] for r in read_json(manifest_path(dataset, scenario))['discovery']]
        if source == 'published':
            folder = {'dogs': 'dog120/dogs_qwen.json', 'cars': 'car196/cars_qwen.json'}[dataset]
            published = read_json(UPSTREAM / 'data/guessed_classnames' / folder)
            write_json(cell_records_path(cell), {k: published[k] for k in keys})
            print(cell, len(keys), 'published records')
            continue
        path = run_dir(source) / 'responses.json'
        if not path.exists():
            print(cell, 'no responses yet')
            continue
        responses = read_json(path)
        missing = [k for k in keys if k not in responses]
        if missing:
            print(cell, f'{len(missing)} responses missing; skipped')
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
        write_json(cell_records_path(cell), records)
        print(cell, len(records), 'records')


def merge_sources():
    """One text-only merge call per name source, over the union of names of its cells."""
    sources = {}
    for cell, (dataset, _, source) in CELLS.items():
        key = f'{dataset}_published' if source == 'published' else source
        sources.setdefault(key, (dataset, []))[1].append(cell)
    return sources


def merge_path(cell):
    dataset, _, source = CELLS[cell]
    return OUT / 'merge' / (f'{dataset}_published' if source == 'published' else source) / 'merge_call.json'


def merge(args):
    check_protocol()
    for key, (dataset, cells) in merge_sources().items():
        if not all(cell_records_path(c).exists() for c in cells):
            print(key, 'records not ready; skipped')
            continue
        names = sorted(set().union(*[vocabulary(read_json(cell_records_path(c))) for c in cells]))
        meta_file = run_dir(key) / 'meta.json'
        if meta_file.exists():
            m = read_json(meta_file)
            category, unit, units = m['category_singular'], m['unit_singular'], m['unit_plural']
        else:  # published names: the authors' metadata answers are not released; use the dataset's own nouns
            category, unit, units = {'dogs': ('dog', 'breed', 'breeds'), 'cars': ('car', 'model', 'models')}[dataset]
        prompt = MERGE_PROMPT.format(category=category, unit=unit, units=units, names='\n'.join(names))
        target = OUT / 'merge' / key / 'merge_call.json'
        print(f'{key}: 1 text-only merge request, {len(names)} names')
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
def paths(cell):
    dataset, scenario, _ = CELLS[cell]
    feat = OUT / 'features' / dataset
    return {'manifest': manifest_path(dataset, scenario), 'records': cell_records_path(cell),
            'votes': feat / scenario / 'discovery_L14.pt', 'test': feat / 'test_B16.pt',
            'views': lambda seed: feat / scenario / f'discovery_B16_views_seed{seed}.pt'}


def features(args):
    deny_network()
    import torch
    from pilot_a.run_local import load_clip, image_features, augmented_features, transforms_for, cache_tensor
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    legacy = transforms_for('pets')  # ImageNet mean/std, as upstream car196.py / dog120.py
    with torch.inference_mode():
        for dataset in args.datasets:
            scenarios = sorted({s for d, s, _ in CELLS.values() if d == dataset})
            voter = load_clip('ViT-L/14', device)
            for s in scenarios:
                cache_tensor(OUT / 'features' / dataset / s / 'discovery_L14.pt',
                             lambda: image_features(voter, read_json(manifest_path(dataset, s))['discovery'], legacy, device, 1))
            del voter
            base = load_clip('ViT-B/16', device)
            test = read_json(manifest_path(dataset, 'longtail'))['test']
            cache_tensor(OUT / 'features' / dataset / 'test_B16.pt', lambda: image_features(base, test, legacy, device, 32))
            for s in scenarios:
                rows = read_json(manifest_path(dataset, s))['discovery']
                for seed in range(1, 11):
                    cache_tensor(OUT / 'features' / dataset / s / f'discovery_B16_views_seed{seed}.pt',
                                 lambda: augmented_features(base, rows, dataset, device, 32, seed))
            del base


def clip_gt(dataset):
    """CLIP B/16 zero-shot with the ground-truth names (Table 1's 'CLIP with true names' row)."""
    import numpy as np
    import torch
    from pilot_a.run_local import text_features
    from pilot_a.metrics import clustering_accuracy
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = read_json(manifest_path(dataset, 'longtail'))
    labels = np.array([r['label'] for r in m['test']])
    with torch.inference_mode():
        test = torch.load(OUT / 'features' / dataset / 'test_B16.pt', map_location=device, weights_only=True)
        pred = (test @ text_features(v4.models(device)['B16'], m['class_names'], device).T).argmax(1).cpu().numpy()
    return {'cACC': 100 * clustering_accuracy(pred, labels), 'top1': 100 * float((pred == labels).mean())}


def eval_stage(args):
    check_protocol()
    deny_network()
    for dataset in args.datasets:
        write_json(OUT / 'clip_gt' / f'{dataset}.json', clip_gt(dataset))
    for cell in CELLS:
        if CELLS[cell][0] not in args.datasets:
            continue
        if not cell_records_path(cell).exists() or not merge_path(cell).exists():
            print(cell, 'records or merge call missing; skipped')
            continue
        groups = read_json(merge_path(cell))['groups']
        for variant, kw in v4.VARIANTS.items():
            r = v4.score(paths(cell), groups, kw['merge'], kw['normalise'], kw['refine'])
            write_json(OUT / cell / f'{variant}.json', r)
            print(cell, variant, {k: round(v['mean'], 2) for k, v in r['metrics'].items()}, flush=True)


def report(args):
    import numpy as np
    data = {'protocol_sha256': sha256(PROTOCOL), 'cells': {}}
    md = ['| Ô | Loại | Số tên | FiNDR v1 cACC | v3 | v4 không gộp | **v4** | Chênh v4 | sACC v1 | sACC v4 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cell in CELLS:
        if not (OUT / cell / 'v4.json').exists():
            continue
        r = {v: read_json(OUT / cell / f'{v}.json') for v in v4.VARIANTS}
        c = {v: r[v]['metrics'] for v in r}
        base = c['v1']['cACC']['mean']
        data['cells'][cell] = {v: {'cACC': c[v]['cACC']['mean'], 'cACC_sd': c[v]['cACC']['std_sample'], 'sACC': c[v]['sACC']['mean'],
                                   'gain_cACC': c[v]['cACC']['mean'] - base} for v in c}
        data['cells'][cell]['candidate_names'] = r['v1']['candidate_names']
        kind = 'xác nhận mới (chính)' if cell in PRIMARY else 'cân bằng 3 ảnh/lớp (Table 1)'
        md.append(f"| {cell} | {kind} | {r['v1']['candidate_names']} | {base:.2f} ± {c['v1']['cACC']['std_sample']:.2f} | "
                  f"{c['v3']['cACC']['mean']:.2f} | {c['refine_nomerge']['cACC']['mean']:.2f} | **{c['v4']['cACC']['mean']:.2f}** | "
                  f"{c['v4']['cACC']['mean'] - base:+.2f} | {c['v1']['sACC']['mean']:.2f} | {c['v4']['sACC']['mean']:.2f} |")
    md.append('')
    if all(c in data['cells'] for c in PRIMARY):
        for v in ['v3', 'refine_nomerge', 'v4']:
            data[f'primary_mean_gain_{v}'] = float(np.mean([data['cells'][c][v]['gain_cACC'] for c in PRIMARY]))
            md.append(f"primary_mean_gain_{v} (4 ô Cars/Dogs mới): {data[f'primary_mean_gain_{v}']:+.2f}")
        data['v4_confirmed_on_cars_dogs'] = data['primary_mean_gain_v4'] >= THRESHOLD
        md.append(f"v4 trên 4 ô Cars/Dogs (≥ +{THRESHOLD}): {'ĐẠT' if data['v4_confirmed_on_cars_dogs'] else 'KHÔNG ĐẠT'}")
    for cell in ['dogs/b3_published', 'dogs/b3_fresh', 'cars/b3_published']:
        if cell in data['cells']:
            d = cell.split('/')[0]
            diff = data['cells'][cell]['v1']['cACC'] - TABLE1[d]['cACC']
            data['cells'][cell]['table1_diff_cACC'] = diff
            md.append(f"{cell}: FiNDR v1 {data['cells'][cell]['v1']['cACC']:.2f} so với Table 1 {TABLE1[d]['cACC']} → "
                      f"{diff:+.2f} ({'trong' if abs(diff) <= TABLE1_TOLERANCE else 'ngoài'} ±{TABLE1_TOLERANCE})")
    for d in ['cars', 'dogs']:
        if (OUT / 'clip_gt' / f'{d}.json').exists():
            data[f'clip_gt_{d}'] = read_json(OUT / 'clip_gt' / f'{d}.json')
            md.append(f"CLIP B/16 với tên đúng, {d}: cACC {data[f'clip_gt_{d}']['cACC']:.2f}")
    cost, requests = 0.0, 0
    for run in RUNS:
        if (run_dir(run) / 'responses.json').exists():
            items = read_json(run_dir(run) / 'responses.json').values()
            cost += sum(v.get('usage', {}).get('cost', 0) for v in items)
            requests += len(items)
        if (run_dir(run) / 'meta_call.json').exists():
            cost += read_json(run_dir(run) / 'meta_call.json')['response'].get('usage', {}).get('cost', 0)
            requests += 1
    for f in (OUT / 'merge').glob('*/merge_call.json'):
        cost += read_json(f)['response'].get('usage', {}).get('cost', 0)
        requests += 1
    data.update(api_cost_usd=cost, api_requests=requests)
    md.append(f'Chi phí API: {cost:.4f} USD, {requests} lượt gọi')
    write_json(OUT / 'report.json', data)
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'prepare', 'meta', 'main', 'import', 'merge', 'features', 'eval', 'report'])
    parser.add_argument('--datasets', nargs='+', choices=['cars', 'dogs'], default=['cars', 'dogs'])
    parser.add_argument('--runs', nargs='+', choices=list(RUNS), default=list(RUNS))
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=40)
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    {'plan': plan, 'prepare': prepare, 'meta': meta, 'main': main_stage, 'import': import_stage, 'merge': merge,
     'features': features, 'eval': eval_stage, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

"""Pilot C, method v6: FiNDR names + v2 merge + text-regularised transductive inference (TransCLIP), confirmed on
FRESH data, with LMM re-runs and the Table-1 setting (17/12/2026).

Why (exploration of 17/12/2026 on the 33 cells already scored, all development data; scripts/study_explore.py,
outputs/study/explore_B16.json, outputs/study/tc_variants_B16.json; 3 seeds):
  * Anchored refinement (v5, anchor 0.7) is safe but small: mean +2.87 over FiNDR, worst +0.66 (25 cells with a merge).
  * Unregularised transduction fails: k-means on the test images (-12 to -15 mean, down to -35 on Dogs) and refinement
    without an anchor (-2.6 mean, down to -21). Its gain tracks how well image clusters follow the classes (r = 0.91).
  * TransCLIP (Zanella et al., NeurIPS 2024) in its zero-shot form, with FiNDR's v3 prototypes as the text
    prototypes and its published defaults (lambda 1, 3 neighbours, 10 outer / 5 inner iterations), was positive on
    all 33 cells: mean +3.98 (no merge), +4.47 with the v2 LLM merge, worst +0.97. Its KL term to the initial text
    predictions plays the role of v5's anchor; adding an anchor on its means (0.3/0.5/0.7) only lowered the gain.
  * No hyper-parameter is tuned here: v6 uses TransCLIP's published defaults.

Method v6 (frozen here): FiNDR names and votes; v2 consolidation (lexical rule + one text-only LLM merge call);
v3 prototypes (alpha 0.7, L2-normalised rows) C0; zero-shot TransCLIP on the unit B/16 test features initialised with
C0, K = number of prototypes (scripts/study_methods.py: transclip). Baseline FiNDR v1 with the same names.
Also reported: v3, v4 (anchor 0.5), v5 (anchor 0.7), v6 without the merge, k-means (K = number of prototypes).

Fresh confirmation (never used in this project; fixed before any of their images is opened or any request is sent):
  * Viet Medi Species 2026, set 2: 100 species drawn (seed) from the species eligible under vnmed v1's rules, excluding
    the 100 species of vnmed v1; same cleaning and 60/40 split; long-tail H = 30; `longtail` and `longtail_missing20`.
  * DTD (Describable Textures, split 1, 47 classes): pool = train1 + val1, test = test1 (1,880); long-tail H = 20.
  Long-tail as before: random class order (seed), round(H/sqrt(rank)) images, min 2; missing20 drops the last
  ceil(20%) classes and reuses the same LMM answers.
Primary endpoint (both must hold): on each of the 4 fresh cells the mean (10 seeds) cACC gain of v6 over FiNDR v1 is
  >= 0, and the mean gain over the 4 cells is >= +3.0.
Secondary, LMM variance: two new complete naming runs for Aircraft and Food-101 (v5 cells) and one for Dogs long-tail
  (third draw); gain of v6 per run.
Secondary, Table-1 setting: fresh names for the Cars and Flowers balanced discovery sets (first fresh Cars/Flowers
  reproduction), plus every balanced cell already scored; LLM merge calls for balanced cells that have none.

Stages: plan, prepare, meta, main, import, merge, features, report  (scoring: scripts/study_score.py).
`meta`, `main`, `merge` need --send and OPENROUTER_API_KEY (otherwise dry run).
"""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path, PurePosixPath
import random
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, vocabulary, deny_network, UPSTREAM  # noqa: E402
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_json_response, parse_name  # noqa: E402
from scripts.pilot_c_v2 import MERGE_PROMPT  # noqa: E402
import scripts.pilot_c_v4 as v4  # noqa: E402
import scripts.pilot_v4x as vx  # noqa: E402
import scripts.pilot_c_v5 as v5  # noqa: E402

SEED = 20261218
OUT = ROOT / 'outputs/pilot_c_v6'
PROTOCOL = ROOT / 'configs/pilot_c_v6.json'
LT = ['longtail', 'longtail_missing20']
FRESH = ['vnmed2', 'dtd']
HEAD = {'vnmed2': 30, 'dtd': 20}
VN = ROOT / 'datasets/vn_medicinal'
DTD = ROOT / 'datasets/dtd/dtd'
VN_MIN_IMAGES, VN_N, VN_TRAIN_FRACTION = 40, 100, 0.6
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.webp')

# naming run -> (dataset, manifest scenario)
RUNS = {'vnmed2': ('vnmed2', 'longtail'), 'dtd': ('dtd', 'longtail'),
        'aircraft_r2': ('aircraft', 'longtail'), 'aircraft_r3': ('aircraft', 'longtail'),
        'food_r2': ('food', 'longtail'), 'food_r3': ('food', 'longtail'), 'dogs_r3': ('dogs', 'longtail'),
        'cars_b3': ('cars', 'b3'), 'flowers_b3': ('flowers', 'b3')}
# cell -> (dataset, scenario, run)
CELLS = {f'{r}/{s}': (d, s, r) for r, (d, _) in RUNS.items() if not r.endswith('_b3') for s in LT}
CELLS.update({'cars_b3/balanced': ('cars', 'b3', 'cars_b3'), 'flowers_b3/balanced': ('flowers', 'b3', 'flowers_b3')})
PRIMARY = [f'{d}/{s}' for d in FRESH for s in LT]
# balanced cells scored before without a merge call: one text-only merge call each (names of their records)
MERGE_ONLY = {'birds_b3_run1': ('birds', 'outputs/imported/birds/fresh/records.json'),
              'birds_b3_run2': ('birds', 'outputs/imported/birds/fresh_repeat_r2/records.json'),
              'birds_b3_run3': ('birds', 'outputs/imported/birds/fresh_repeat_r3/records.json'),
              'pets_b3_run1': ('pets', 'outputs/imported/pets/fresh/records.json'),
              'pets_b3_run2': ('pets', 'outputs/imported/pets/fresh_repeat_r2/records.json'),
              'pets_b3_run3': ('pets', 'outputs/imported/pets/fresh_repeat_r3/records.json'),
              'pets_b3_published': ('pets', 'upstream:pet37/pets_qwen.json|outputs/manifests/pets.json'),
              'flowers_b3_published': ('flowers', 'upstream:flower102/flowers_qwen.json|outputs/manifests/flowers_published.json')}
NOUNS = {'birds': ('bird', 'species', 'species'), 'pets': ('pet', 'breed', 'breeds'), 'flowers': ('flower', 'species', 'species'),
         'cars': ('car', 'model', 'models'), 'dogs': ('dog', 'breed', 'breeds')}


def manifest_path(dataset, scenario):
    if dataset in ('aircraft', 'food'):
        return v5.manifest_path(dataset, scenario)
    if dataset == 'dogs':
        return vx.manifest_path('dogs', scenario)
    if (dataset, scenario) == ('cars', 'b3'):
        return ROOT / 'outputs/manifests/cars_published.json'
    if (dataset, scenario) == ('flowers', 'b3'):
        return ROOT / 'outputs/manifests/flowers_published.json'
    return ROOT / f'outputs/manifests/pilot_c_v6_{dataset}_{scenario}.json'


# ------------------------------------------------------------------ plan (annotation files only)
def vnmed2_design():
    counts = read_json(VN / 'zip_index.json')['images_per_species']
    names = {r['speciesKey']: r for r in csv.DictReader((VN / 'names.csv').open(encoding='utf-8-sig'))}
    used = {s['speciesKey'] for s in read_json(ROOT / 'configs/vnmed_v1.json')['species']}
    eligible = sorted(k for k in names if counts.get(k, 0) >= VN_MIN_IMAGES and k not in used)
    chosen = sorted(random.Random(f'{SEED}:vnmed2').sample(eligible, VN_N), key=lambda k: names[k]['latin'])
    return [{'speciesKey': k, 'latin': names[k]['latin'], 'images_in_archive': counts[k]} for k in chosen], len(eligible)


def dtd_lists():
    classes = sorted(p.name for p in (DTD / 'images').iterdir() if p.is_dir())
    index = {c: i for i, c in enumerate(classes)}
    read = lambda f: [l.strip() for l in (DTD / 'labels' / f).read_text().splitlines() if l.strip()]
    pool = read('train1.txt') + read('val1.txt')
    return classes, [(f, index[f.split('/')[0]]) for f in pool], [(f, index[f.split('/')[0]]) for f in read('test1.txt')]


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_c_v6.json deliberately to re-plan.')
    species, eligible = vnmed2_design()
    classes, pool, test = dtd_lists()
    protocol = {'version': 'pilot_c_v6', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'methods_sha256': sha256(ROOT / 'scripts/study_methods.py'), 'study_cells_sha256': sha256(ROOT / 'scripts/study_cells.py'),
                'v2_script_sha256': sha256(ROOT / 'scripts/pilot_c_v2.py'), 'v4_script_sha256': sha256(ROOT / 'scripts/pilot_c_v4.py'),
                'description': __doc__.strip(), 'seed': SEED, 'head': HEAD, 'primary_cells': PRIMARY, 'cells': CELLS,
                'runs': RUNS, 'merge_only': MERGE_ONLY, 'transclip': {'lambda': 1.0, 'n_neighbors': 3, 'max_iter': 10, 'z_iter': 5},
                'endpoint': {'every_primary_cell_gain_min': 0.0, 'mean_primary_gain_min': 3.0},
                'merge_prompt': MERGE_PROMPT, 'meta_prompt': META_PROMPT,
                'vnmed2': {'eligible_species_excluding_v1': eligible, 'species': species, 'class_names': [s['latin'] for s in species]},
                'dtd': {'class_names': [c.replace('_', ' ') for c in classes], 'pool': len(pool), 'test': len(test)}}
    for dataset in FRESH:
        n = len(protocol[dataset]['class_names'])
        order = list(range(n))
        random.Random(f'{SEED}:{dataset}:order').shuffle(order)
        cut = n - math.ceil(0.2 * n)
        protocol[dataset].update({'class_order': order, 'missing_in_longtail_missing20': sorted(order[cut:])})
    write_json(PROTOCOL, protocol)
    print('Protocol fixed:', PROTOCOL.relative_to(ROOT), '| vnmed2 eligible', eligible)


def check_protocol():
    protocol = read_json(PROTOCOL)
    if protocol['script_sha256'] != sha256(Path(__file__)):
        print('WARNING: script changed after the protocol was fixed; record why in the report.')
    for key, path in [('methods_sha256', 'scripts/study_methods.py'), ('v2_script_sha256', 'scripts/pilot_c_v2.py'),
                      ('v4_script_sha256', 'scripts/pilot_c_v4.py')]:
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
        n = min(len(by_class[label]), max(2, round(HEAD[dataset] / math.sqrt(rank))))
        discovery += rng.sample(by_class[label], n)
    discovery.sort(key=lambda r: (r['label'], r['id']))
    missing = set(info['missing_in_longtail_missing20'])
    for scenario in LT:
        rows = discovery if scenario == 'longtail' else [r for r in discovery if r['label'] not in missing]
        write_json(manifest_path(dataset, scenario), {
            'dataset': dataset, 'discovery': rows, 'test': test, 'class_names': names,
            'provenance': dict(extra, dataset=dataset, scenario=scenario, source='pilot_c_v6_fresh_confirmation',
                               discovery_images=len(rows), classes_with_images=len({r['label'] for r in rows}),
                               test_images=len(test), classes=len(names), comparable_to_table1=False,
                               protocol_sha256=sha256(PROTOCOL), api_calls_made=0)})
        print(dataset, scenario, len(rows), 'discovery images,', len({r['label'] for r in rows}), 'classes')


def prepare(args):
    from PIL import Image
    protocol = check_protocol()
    if 'dtd' in args.datasets:
        classes, pool, test = dtd_lists()
        row = lambda f, l, s: {'id': f, 'path': rel(DTD / 'images' / f), 'label': l, 'split': s}
        test_rows = [row(f, l, 'test') for f, l in sorted(test)]
        pool_rows = [dict(row(f, l, 'trainval'), key=f'dtd_v6/{f}', sha256=sha256(DTD / 'images' / f)) for f, l in sorted(pool)]
        kept, dropped = vx.drop_test_copies(pool_rows, test_rows)
        longtail('dtd', protocol, kept, test_rows, protocol['dtd']['class_names'], {'train_images_dropped_identical_to_test': dropped})
    if 'vnmed2' in args.datasets:
        chosen = [s['speciesKey'] for s in protocol['vnmed2']['species']]
        rows, dropped = {}, {'undecodable': 0, 'duplicate_in_species': 0, 'shared_between_species': 0}
        with zipfile.ZipFile(VN / 'kaggle/archive.zip') as z:
            members = {}
            for name in z.namelist():
                p = PurePosixPath(name)
                if p.suffix.lower() in IMAGE_EXT and len(p.parts) >= 2 and p.parts[-2] in chosen:
                    members.setdefault(p.parts[-2], []).append(name)
            for key in chosen:
                seen, rows[key] = set(), []
                for name in sorted(members.get(key, [])):
                    data = z.read(name)
                    digest = hashlib.sha256(data).hexdigest()
                    try:
                        with Image.open(io.BytesIO(data)) as image:
                            image.convert('RGB').load()
                    except Exception:
                        dropped['undecodable'] += 1
                        continue
                    if digest in seen:
                        dropped['duplicate_in_species'] += 1
                        continue
                    seen.add(digest)
                    target = VN / 'images' / key / PurePosixPath(name).name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(data)
                    rows[key].append({'path': rel(target), 'sha256': digest, 'id': f'{key}/{PurePosixPath(name).name}'})
        owners = {}
        for key, items in rows.items():
            for r in items:
                owners.setdefault(r['sha256'], set()).add(key)
        shared = {h for h, k in owners.items() if len(k) > 1}
        rng = random.Random(f'{SEED}:vnmed2:split')
        pool, test = [], []
        for label, key in enumerate(chosen):
            items = sorted((r for r in rows[key] if r['sha256'] not in shared), key=lambda r: r['id'])
            dropped['shared_between_species'] += len(rows[key]) - len(items)
            rng.shuffle(items)
            cut = round(VN_TRAIN_FRACTION * len(items))
            pool += [dict(r, label=label, split='train', key=f'vnmed2/{r["id"]}') for r in items[:cut]]
            test += [dict(r, label=label, split='test') for r in items[cut:]]
        longtail('vnmed2', protocol, pool, test, protocol['vnmed2']['class_names'], {'dropped': dropped})


# ------------------------------------------------------------------ LMM
def run_dir(run):
    return OUT / 'names' / run


def discovery_rows(run):
    dataset, scenario = RUNS[run]
    return read_json(manifest_path(dataset, scenario))['discovery']


def meta(args):
    check_protocol()
    for run in args.runs:
        rows = discovery_rows(run)
        triple = [rows[0], rows[len(rows) // 2], rows[-1]]
        print(f'{run}: 1 meta request (upstream rule)')
        if not args.send or (run_dir(run) / 'meta.json').exists():
            continue
        image_part, call = v4.client(args)
        response = call([{'role': 'user', 'content': [image_part(ROOT / r['path']) for r in triple] + [{'type': 'text', 'text': META_PROMPT}]}])
        parsed = parse_json_response(response['raw_text'])
        if not (isinstance(parsed, dict) and set(parsed) == set(META_FIELDS)):
            sys.exit(f'{run}: meta answer did not parse: {response["raw_text"][:200]}')
        write_json(run_dir(run) / 'meta_call.json', {'image_keys': [r.get('key', r['id']) for r in triple], 'response': response})
        write_json(run_dir(run) / 'meta.json', parsed)
        print(' ', parsed)


def row_key(r):
    return r.get('key') or r['id']


def main_stage(args):
    check_protocol()
    for run in args.runs:
        rows = discovery_rows(run)
        path = run_dir(run) / 'responses.json'
        responses = read_json(path) if path.exists() else {}
        todo = [r for r in rows if row_key(r) not in responses]
        if args.redo_failed:
            todo += [r for r in rows if row_key(r) in responses and not v4.parses(responses[row_key(r)]['raw_text'])]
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
            responses[row_key(row)] = call([{'role': 'developer', 'content': expert},
                                            {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(ROOT / row['path'])]}])
            write_json(path, responses)
            if n % 25 == 0 or n == len(todo):
                print(f'  {run} {n}/{len(todo)}; last {responses[row_key(row)]["raw_text"][:70]!r}', flush=True)


def import_stage(args):
    """Failed answers (after --redo-failed) are kept as failed records without a name, as upstream does."""
    for cell, (dataset, scenario, run) in CELLS.items():
        path = run_dir(run) / 'responses.json'
        if not path.exists():
            print(cell, 'no responses yet'); continue
        responses = read_json(path)
        keys = [row_key(r) for r in read_json(manifest_path(dataset, scenario))['discovery']]
        if any(k not in responses for k in keys):
            print(cell, 'responses incomplete; skipped'); continue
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
        write_json(OUT / cell / 'records.json', records)
        print(cell, len(records), 'records,', len(failures), 'failed')


def merge_jobs():
    jobs = {}
    for run in RUNS:
        cells = [c for c, (_, _, r) in CELLS.items() if r == run]
        jobs[run] = (RUNS[run][0], [OUT / c / 'records.json' for c in cells], run_dir(run) / 'meta.json')
    for key, (dataset, src) in MERGE_ONLY.items():
        jobs[key] = (dataset, [src], None)
    return jobs


def load_named_records(src):
    if isinstance(src, str) and src.startswith('upstream:'):
        rec_path, man_path = src[len('upstream:'):].split('|')
        records = read_json(UPSTREAM / 'data/guessed_classnames' / rec_path)
        keys = {r['key'] for r in read_json(ROOT / man_path)['discovery']}
        return {k: v for k, v in records.items() if k in keys}
    return read_json(ROOT / src if isinstance(src, str) else src)


def merge(args):
    check_protocol()
    for key, (dataset, sources, meta_file) in merge_jobs().items():
        if args.only and key not in args.only:
            continue
        try:
            names = sorted(set().union(*[vocabulary(load_named_records(s)) for s in sources]))
        except FileNotFoundError:
            print(key, 'records not ready; skipped'); continue
        if meta_file is not None and Path(meta_file).exists():
            m = read_json(meta_file)
            category, unit, units = m['category_singular'], m['unit_singular'], m['unit_plural']
        else:
            category, unit, units = NOUNS[dataset]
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


# ------------------------------------------------------------------ features (fresh datasets only; others reuse theirs)
def feature_dir(dataset):
    return OUT / 'features' / dataset


def features(args):
    deny_network()
    import torch
    from pilot_a.run_local import load_clip, image_features, augmented_features, transforms_for, cache_tensor
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda'
    with torch.inference_mode():
        for dataset in args.datasets:
            feat = feature_dir(dataset)
            voter = load_clip('ViT-L/14', device)
            for s in LT:
                rows = read_json(manifest_path(dataset, s))['discovery']
                cache_tensor(feat / s / 'discovery_L14.pt', lambda: image_features(voter, rows, transforms_for(dataset), device, 1))
            test = read_json(manifest_path(dataset, 'longtail'))['test']
            cache_tensor(feat / 'test_L14_study.pt', lambda: image_features(voter, test, transforms_for(dataset), device, 64))
            for s in LT:
                rows = read_json(manifest_path(dataset, s))['discovery']
                for seed in range(1, 4):
                    cache_tensor(feat / f'study_L14_views_{s}_{seed}.pt', lambda: augmented_features(voter, rows, dataset, device, 64, seed))
            del voter
            base = load_clip('ViT-B/16', device)
            cache_tensor(feat / 'test_B16.pt', lambda: image_features(base, test, transforms_for(dataset), device, 32))
            for s in LT:
                rows = read_json(manifest_path(dataset, s))['discovery']
                for seed in range(1, 11):
                    cache_tensor(feat / s / f'discovery_B16_views_seed{seed}.pt', lambda: augmented_features(base, rows, dataset, device, 32, seed))
            del base


def cell_paths(cell):
    """Paths in the format of scripts/study_cells.py."""
    dataset, scenario, run = CELLS[cell]
    if dataset in FRESH:
        fd = feature_dir(dataset)
        votes, views = fd / scenario / 'discovery_L14.pt', (lambda seed, s=scenario, f=fd: f / s / f'discovery_B16_views_seed{seed}.pt')
        test = fd / 'test_B16.pt'
    else:
        if dataset in ('aircraft', 'food'):
            p = v5.paths(f'{dataset}/{scenario}')
        elif dataset == 'dogs':
            p = vx.paths(f'dogs/{scenario}')
        elif dataset == 'cars':
            p = vx.paths('cars/b3_published')
        else:  # flowers balanced: Pilot B features of the same discovery images
            fd = next((ROOT / 'outputs/features/pilot_b/flowers').iterdir())
            p = {'votes': fd / 'discovery_L14.pt', 'test': fd / 'test_B16.pt', 'views': lambda seed, f=fd: f / f'discovery_B16_views_seed{seed}.pt'}
        votes, views, test = p['votes'], p['views'], p['test']
    return {'manifest': manifest_path(dataset, scenario), 'records': OUT / cell / 'records.json', 'votes': votes,
            'views': views, 'test': test, 'feature_dir': Path(test).parent, 'merge': OUT / 'merge' / run / 'merge_call.json'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'prepare', 'meta', 'main', 'import', 'merge', 'features'])
    parser.add_argument('--datasets', nargs='+', choices=FRESH, default=FRESH)
    parser.add_argument('--runs', nargs='+', choices=list(RUNS), default=list(RUNS))
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=40)
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    {'plan': plan, 'prepare': prepare, 'meta': meta, 'main': main_stage, 'import': import_stage, 'merge': merge,
     'features': features}[args.stage](args)


if __name__ == '__main__':
    main()

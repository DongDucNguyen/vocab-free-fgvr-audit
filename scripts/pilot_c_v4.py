"""Pilot C, method v4: v3 + transductive anchored prototype refinement, confirmed on FRESH data.

Why (exploration of 09/12/2026 on the 8 existing Pilot C cells, all treated as development):
  oracle ceilings showed that better names or merges alone cannot reach +3 on average inside
  FiNDR's classifier (perfect merge +2.86, perfect VLM +4.15). FiNDR, however, ignores the structure
  of the unlabeled test images, and cACC is a clustering metric. Refining the v3 prototypes on the
  unlabeled test images with an anchor to the initial prototype gave, on the 6 long-tail
  development cells, +4.19 / +4.50 / +3.81 mean cACC for anchor weights 0.3 / 0.5 / 0.7 (10 steps),
  every cell positive at 0.5. Those settings were chosen after seeing those cells, so they are not
  evidence; this protocol confirms the frozen method on data never used in Pilot C.

Method v4 (frozen here; transductive: the unlabeled test images are available as one batch):
  1. Names: one VLM answer per discovery image, upstream FiNDR prompt; metadata by the upstream rule
     (one call on the first, middle and last discovery image).
  2. FiNDR votes: CLIP L/14 assigns every discovery image to its best candidate name.
  3. Consolidation (v2): lexical rule + one text-only LLM merge call per dataset (v2 MERGE_PROMPT
     on the union of candidate names of both scenarios), groups applied as returned.
  4. Classifier (v3): upstream combine (alpha 0.7) on the mapped votes, rows L2-normalised -> C0.
  5. Refinement (new): X = B/16 test features. 10 times: assign every test image to argmax X.C;
     for every row j with assigned images C_j = normalise(0.5 * C0_j + 0.5 * normalise(mean X_j)),
     rows without images return to C0_j. The final assignment is the prediction.
  Baseline: FiNDR v1 with the same names (upstream code path). Ablations: v3 (steps 1-4), and
  v4 without step 3 (`refine_nomerge`).

Fresh confirmation cells (never scored in Pilot C; protocol fixed before any of their images is
opened or any request is sent):
  * Flowers-102: discovery pool = official train + val (20 per class), test = official test (6,149).
    Long-tail as Pilot C v1: random class order (seed), round(H/sqrt(rank)) images, min 2, H = 20;
    `longtail_missing20` drops the last ceil(20%) classes (21) and reuses the same VLM answers.
  * Pl@ntNet-300K, 100 NEW species: drawn (seed) from the species eligible under plantnet v1's rules,
    excluding the 100 species of plantnet v1; same caps; H = 30; `longtail` and `longtail_missing20`
    (20 classes dropped). Ground truth = the mirror's Latin names.
Primary endpoint: mean cACC gain of v4 over FiNDR v1 on the 4 fresh cells; Pilot C passes if >= 3.0.
Reported as well: every fresh cell, the development cells (exploratory), sACC, ablations.

Stages: plan, prepare, meta, main, import, merge, features, eval, dev, report.
`meta`, `main`, `merge` need --send and OPENROUTER_API_KEY (otherwise dry run).
"""
import argparse
import csv
from collections import Counter
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, top1, vocabulary, deny_network  # noqa: E402
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_json_response, parse_name  # noqa: E402
from scripts.pilot_c_v2 import (MERGE_PROMPT, Groups, lexical, apply_llm, canonical_map, models,  # noqa: E402
                                semantic_model, v1_paths, CELLS as DEV_CELLS, PRIMARY as DEV_PRIMARY,
                                OUT as V2_OUT)

SEED = 20261210
OUT = ROOT / 'outputs/pilot_c_v4'
PROTOCOL = ROOT / 'configs/pilot_c_v4.json'
SCENARIOS = ['longtail', 'longtail_missing20']
FRESH = ['flowers', 'plantnet2']
HEAD = {'flowers': 20, 'plantnet2': 30}
ALPHA, ANCHOR, STEPS, THRESHOLD = 0.7, 0.5, 10, 3.0
PN = ROOT / 'datasets/plantnet300k'
PN_N, PN_MIN_TRAIN, PN_MIN_TEST, PN_TRAIN_CAP, PN_TEST_CAP = 100, 25, 16, 75, 50


def manifest_path(dataset, scenario):
    return ROOT / f'outputs/manifests/pilot_c_v4_{dataset}_{scenario}.json'


# ------------------------------------------------------------------ plan (no image opened)
def flowers_design():
    from scipy.io import loadmat
    labels = loadmat(ROOT / 'datasets/flowers/imagelabels.mat', squeeze_me=True)['labels']
    setid = loadmat(ROOT / 'datasets/flowers/setid.mat', squeeze_me=True)
    names = read_json(ROOT / 'outputs/manifests/flowers_published.json')['class_names']
    pool = sorted(int(i) for i in list(setid['trnid']) + list(setid['valid']))
    test = sorted(int(i) for i in setid['tstid'])
    return names, {i: int(labels[i - 1]) - 1 for i in pool}, {i: int(labels[i - 1]) - 1 for i in test}


def plantnet2_design():
    rows = {s: list(csv.DictReader((PN / 'hf_mirror/data' / s / 'metadata.csv').open(encoding='utf8'))) for s in ['train', 'test']}
    name_of, files = {}, {}
    for s, items in rows.items():
        for r in items:
            name_of[r['class']] = r['species']
            files.setdefault((r['class'], s), []).append(r['file_name'])
    ids_per_name = {}
    for c, n in name_of.items():
        ids_per_name.setdefault(n, []).append(c)
    used = {s['speciesKey'] for s in read_json(ROOT / 'configs/plantnet_v1.json')['species']}
    eligible = sorted(c for c, n in name_of.items() if len(ids_per_name[n]) == 1 and c not in used
                      and len(files.get((c, 'train'), [])) >= PN_MIN_TRAIN and len(files.get((c, 'test'), [])) >= PN_MIN_TEST)
    chosen = sorted(random.Random(SEED).sample(eligible, PN_N), key=lambda c: name_of[c])
    rng = random.Random(f'{SEED}:files')
    species = [{'speciesKey': c, 'latin': name_of[c],
                'train_pool': sorted(rng.sample(sorted(files[(c, 'train')]), min(PN_TRAIN_CAP, len(files[(c, 'train')])))),
                'test_files': sorted(rng.sample(sorted(files[(c, 'test')]), min(PN_TEST_CAP, len(files[(c, 'test')]))))}
               for c in chosen]
    return species, len(eligible)


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_c_v4.json deliberately to re-plan.')
    names, pool, test = flowers_design()
    species, eligible = plantnet2_design()
    protocol = {'version': 'pilot_c_v4', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'v2_script_sha256': sha256(ROOT / 'scripts/pilot_c_v2.py'), 'description': __doc__.strip(),
                'seed': SEED, 'alpha': ALPHA, 'anchor': ANCHOR, 'steps': STEPS, 'threshold_cACC': THRESHOLD,
                'merge_prompt': MERGE_PROMPT, 'meta_prompt': META_PROMPT,
                'development_evidence': {'cells': DEV_PRIMARY, 'mean_gain_anchor': {'0.3': 4.19, '0.5': 4.50, '0.7': 3.81}},
                'flowers': {'class_names': names, 'pool_size': len(pool), 'test_size': len(test)},
                'plantnet2': {'eligible_species_excluding_v1': eligible, 'species': species}}
    for dataset, n_classes in [('flowers', len(names)), ('plantnet2', PN_N)]:
        order = list(range(n_classes))
        random.Random(f'{SEED}:{dataset}:order').shuffle(order)
        cut = n_classes - math.ceil(0.2 * n_classes)
        protocol[dataset].update({'class_order': order, 'missing_in_longtail_missing20': sorted(order[cut:]),
                                  'head': HEAD[dataset]})
    write_json(PROTOCOL, protocol)
    print('Protocol fixed:', PROTOCOL.relative_to(ROOT), '| plantnet2 eligible', eligible)


def check_protocol():
    protocol = read_json(PROTOCOL)
    if protocol['script_sha256'] != sha256(Path(__file__)):
        print('WARNING: script changed after the protocol was fixed; record why in the report.')
    if protocol['v2_script_sha256'] != sha256(ROOT / 'scripts/pilot_c_v2.py'):
        raise ValueError('scripts/pilot_c_v2.py changed after the protocol was fixed')
    return protocol


# ------------------------------------------------------------------ prepare (opens images)
def longtail_manifests(dataset, protocol, pool_rows, test_rows, class_names):
    info = protocol[dataset]
    by_class = {}
    for r in sorted(pool_rows, key=lambda r: r['id']):
        by_class.setdefault(r['label'], []).append(r)
    rng = random.Random(f'{SEED}:{dataset}:images')
    discovery = []
    for rank, label in enumerate(info['class_order'], 1):
        n = min(len(by_class[label]), max(2, round(info['head'] / math.sqrt(rank))))
        discovery += rng.sample(by_class[label], n)
    discovery.sort(key=lambda r: (r['label'], r['id']))
    missing = set(info['missing_in_longtail_missing20'])
    for scenario in SCENARIOS:
        rows = discovery if scenario == 'longtail' else [r for r in discovery if r['label'] not in missing]
        write_json(manifest_path(dataset, scenario), {
            'dataset': dataset, 'discovery': rows, 'test': test_rows, 'class_names': class_names,
            'provenance': {'dataset': dataset, 'scenario': scenario, 'source': 'pilot_c_v4_fresh_confirmation',
                           'discovery_images': len(rows), 'classes_with_images': len({r['label'] for r in rows}),
                           'test_images': len(test_rows), 'classes': len(class_names), 'comparable_to_table1': False,
                           'protocol_sha256': sha256(PROTOCOL), 'api_calls_made': 0}})
        print(dataset, scenario, len(rows), 'discovery images,', len({r['label'] for r in rows}), 'classes')


def prepare(args):
    protocol = check_protocol()
    if 'flowers' in args.datasets:
        names, pool, test = flowers_design()
        path = lambda i: f'datasets/flowers/jpg/image_{i:05d}.jpg'
        pool_rows = [{'id': f'image_{i:05d}', 'path': path(i), 'label': l, 'split': 'trainval',
                      'key': f'flowers_v4/image_{i:05d}', 'sha256': sha256(ROOT / path(i))} for i, l in pool.items()]
        test_rows = [{'id': f'image_{i:05d}', 'path': path(i), 'label': l, 'split': 'test'} for i, l in sorted(test.items())]
        longtail_manifests('flowers', protocol, pool_rows, test_rows, names)
    if 'plantnet2' in args.datasets:
        pool_rows, test_rows = extract_plantnet2(protocol)
        longtail_manifests('plantnet2', protocol, pool_rows, test_rows, [s['latin'] for s in protocol['plantnet2']['species']])


def extract_plantnet2(protocol):
    """As scripts/plantnet_prepare.py extract: drop undecodable, in-class duplicates, cross-class and train=test copies."""
    import glob
    import hashlib
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    species = protocol['plantnet2']['species']
    chosen = [s['speciesKey'] for s in species]
    wanted = {('train', f): s['speciesKey'] for s in species for f in s['train_pool']}
    wanted.update({('test', f): s['speciesKey'] for s in species for f in s['test_files']})
    rows, seen = {k: [] for k in chosen}, {k: set() for k in chosen}
    for split in ['train', 'test']:
        for shard in sorted(glob.glob(str(PN / 'hf_mirror/data' / f'{split}-*.parquet'))):
            pf = pq.ParquetFile(shard)
            for g in range(pf.num_row_groups):
                for r in pf.read_row_group(g, columns=['image']).column('image').to_pylist():
                    key = wanted.get((split, r['path']))
                    if key is None:
                        continue
                    try:
                        with Image.open(io.BytesIO(r['bytes'])) as image:
                            image.convert('RGB').load()
                    except Exception:
                        continue
                    digest = hashlib.sha256(r['bytes']).hexdigest()
                    if digest in seen[key]:
                        continue
                    seen[key].add(digest)
                    target = PN / 'images' / key / split / r['path']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(r['bytes'])
                    rows[key].append({'path': str(target.relative_to(ROOT)).replace('\\', '/'), 'sha256': digest,
                                      'id': f'{key}/{split}/{r["path"]}', 'split': split})
            print(Path(shard).name, sum(len(v) for v in rows.values()), '/', len(wanted), flush=True)
    owners = {}
    for key, items in rows.items():
        for r in items:
            owners.setdefault(r['sha256'], set()).add(key)
    pool, test = [], []
    for label, key in enumerate(chosen):
        test_hash = {r['sha256'] for r in rows[key] if r['split'] == 'test'}
        for r in sorted(rows[key], key=lambda r: r['id']):
            if len(owners[r['sha256']]) > 1 or (r['split'] == 'train' and r['sha256'] in test_hash):
                continue
            if r['split'] == 'train':
                pool.append(dict(r, label=label, key=f'plantnet2/{r["id"]}'))
            else:
                test.append({k: r[k] for k in ['path', 'sha256', 'id']} | {'label': label, 'split': 'test'})
    return pool, test


# ------------------------------------------------------------------ VLM
def client(args):
    from scripts.send_vlm_openrouter import image_part, with_retry
    key = os.environ.get('OPENROUTER_API_KEY')
    if args.send and not key:
        sys.exit('Set OPENROUTER_API_KEY in the environment first; it is never stored in files.')
    return image_part, (lambda messages: with_retry(messages, key, args))


def meta(args):
    check_protocol()
    for dataset in args.datasets:
        rows = read_json(manifest_path(dataset, 'longtail'))['discovery']
        triple = [rows[0], rows[len(rows) // 2], rows[-1]]
        print(f'{dataset}: 1 meta request (upstream rule)')
        if not args.send or (OUT / dataset / 'meta.json').exists():
            continue
        image_part, call = client(args)
        response = call([{'role': 'user', 'content': [image_part(ROOT / r['path']) for r in triple] + [{'type': 'text', 'text': META_PROMPT}]}])
        parsed = parse_json_response(response['raw_text'])
        if not (isinstance(parsed, dict) and set(parsed) == set(META_FIELDS)):
            sys.exit(f'{dataset}: meta answer did not parse: {response["raw_text"][:200]}')
        write_json(OUT / dataset / 'meta_call.json', {'image_keys': [r['key'] for r in triple], 'response': response})
        write_json(OUT / dataset / 'meta.json', parsed)
        print(' ', parsed)


def main_stage(args):
    check_protocol()
    for dataset in args.datasets:
        m = read_json(OUT / dataset / 'meta.json')
        expert = f"You are a professional {m['expert_name']} and an expert in {m['category_singular']} classification.\n    "
        prompt = (f"What is the exact {m['category_singular']} {m['unit_singular']} in the provided image?"
                  '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.')
        rows = read_json(manifest_path(dataset, 'longtail'))['discovery']
        path = OUT / dataset / 'responses.json'
        responses = read_json(path) if path.exists() else {}
        todo = [r for r in rows if r['key'] not in responses]
        if args.redo_failed:
            todo += [r for r in rows if r['key'] in responses and not parses(responses[r['key']]['raw_text'])]
        print(f'{dataset}: {len(rows)} images, {len(responses)} saved, {len(todo)} to send')
        if not args.send:
            continue
        image_part, call = client(args)
        write_json(OUT / dataset / 'run_provenance.json', {'model': 'qwen/qwen2.5-vl-72b-instruct', 'system': expert,
                                                           'prompt': prompt, 'protocol_sha256': sha256(PROTOCOL)})
        for n, row in enumerate(todo, 1):
            responses[row['key']] = call([{'role': 'developer', 'content': expert},
                                          {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(ROOT / row['path'])]}])
            write_json(path, responses)
            if n % 25 == 0 or n == len(todo):
                print(f'  {n}/{len(todo)}; last {responses[row["key"]]["raw_text"][:70]!r}', flush=True)


def parses(text):
    try:
        parse_name(text)
        return True
    except (ValueError, TypeError):
        return False


def import_stage(args):
    for dataset in args.datasets:
        responses = read_json(OUT / dataset / 'responses.json')
        for scenario in SCENARIOS:
            records, failures = {}, []
            for row in read_json(manifest_path(dataset, scenario))['discovery']:
                raw = responses[row['key']]['raw_text']
                try:
                    name, good = parse_name(raw), True
                except (ValueError, TypeError) as error:
                    name, good = None, False
                    failures.append({'key': row['key'], 'error': str(error), 'raw': raw[:200]})
                records[row['key']] = {'guessed_classnames': {'1': name} if good else {}, 'model_main_success': good,
                                       'model_service_success': good, 'model_main_response': raw}
            write_json(OUT / dataset / scenario / 'parse_audit.json', {'total': len(records), 'failures': failures})
            if failures:
                sys.exit(f'{len(failures)} parse failures in {dataset}/{scenario}: run main --redo-failed --send')
            write_json(OUT / dataset / scenario / 'records.json', records)
            print(dataset, scenario, len(records), 'records')


def merge(args):
    check_protocol()
    for dataset in args.datasets:
        names = sorted(set().union(*[vocabulary(read_json(OUT / dataset / s / 'records.json')) for s in SCENARIOS]))
        m = read_json(OUT / dataset / 'meta.json')
        prompt = MERGE_PROMPT.format(category=m['category_singular'], unit=m['unit_singular'], units=m['unit_plural'], names='\n'.join(names))
        print(f'{dataset}: 1 text-only merge request, {len(names)} names')
        if not args.send or (OUT / dataset / 'merge_call.json').exists():
            continue
        _, call = client(args)
        response = call([{'role': 'user', 'content': prompt}])
        try:
            obj = parse_json_response(response['raw_text'])
            groups = [[n for n in g if isinstance(n, str)] for g in obj['groups'] if isinstance(g, list)]
        except (ValueError, KeyError, TypeError):
            groups = []
        write_json(OUT / dataset / 'merge_call.json', {'names': names, 'prompt': prompt, 'response': response, 'groups': groups,
                                                       'unknown_names_ignored': sorted({n for g in groups for n in g if n not in names})})
        print(f'  {len(groups)} groups')


# ------------------------------------------------------------------ features and scoring
def fresh_paths(dataset, scenario):
    feat = OUT / dataset / 'features'
    return {'manifest': manifest_path(dataset, scenario), 'records': OUT / dataset / scenario / 'records.json',
            'votes': feat / scenario / 'discovery_L14.pt', 'test': feat / 'test_B16.pt',
            'views': lambda seed: feat / scenario / f'discovery_B16_views_seed{seed}.pt',
            'merge': OUT / dataset / 'merge_call.json'}


def features(args):
    deny_network()
    import torch
    from pilot_a.run_local import load_clip, image_features, augmented_features, transforms_for, cache_tensor
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():
        for dataset in args.datasets:
            voter = load_clip('ViT-L/14', device)
            for scenario in SCENARIOS:
                p, m = fresh_paths(dataset, scenario), read_json(manifest_path(dataset, scenario))
                cache_tensor(p['votes'], lambda: image_features(voter, m['discovery'], transforms_for(dataset), device, 1))
            del voter
            base = load_clip('ViT-B/16', device)
            m = read_json(manifest_path(dataset, 'longtail'))
            cache_tensor(fresh_paths(dataset, 'longtail')['test'], lambda: image_features(base, m['test'], transforms_for(dataset), device, 32))
            for scenario in SCENARIOS:
                p, m = fresh_paths(dataset, scenario), read_json(manifest_path(dataset, scenario))
                for seed in range(1, 11):
                    cache_tensor(p['views'](seed), lambda: augmented_features(base, m['discovery'], dataset, device, 32, seed))
            del base


def refine(X, C0, steps=STEPS, anchor=ANCHOR):
    import torch
    import torch.nn.functional as F
    C = C0
    for _ in range(steps):
        a = (X @ C.T).argmax(1)
        C = torch.stack([F.normalize(anchor * C0[j] + (1 - anchor) * F.normalize(X[a == j].mean(0), dim=0), dim=0)
                         if (a == j).any() else C0[j] for j in range(len(C0))])
    return (X @ C.T).argmax(1)


VARIANTS = {'v1': dict(merge=False, normalise=False, refine=False), 'v3': dict(merge=True, normalise=True, refine=False),
            'refine_nomerge': dict(merge=False, normalise=True, refine=True), 'v4': dict(merge=True, normalise=True, refine=True)}


def score(paths, merge_groups, merge, normalise, refine_on, runs=10):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import normalized_mutual_info_score
    from pilot_a.run_local import text_features, combine
    from pilot_a.metrics import clustering_accuracy, semantic_score
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    manifest, records = read_json(paths['manifest']), read_json(paths['records'])
    names, gt = vocabulary(records), manifest['class_names']
    labels = np.array([r['label'] for r in manifest['test']])
    m = models(device)
    with torch.inference_mode():
        vote_text = text_features(m['L14'], names, device)
        vote_images = torch.load(paths['votes'], map_location='cpu', weights_only=True)
        assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in vote_images])
        groups = Groups(names)
        if merge:
            lexical(groups)
            apply_llm(groups, merge_groups)
        mapped = torch.tensor(canonical_map(groups, assignments.cpu().tolist(), records), device=device)[assignments]
        text = text_features(m['B16'], names, device)
        test = torch.load(paths['test'], map_location=device, weights_only=True)
        sem = semantic_model(device)
        pred_sem = sem.encode(names, normalize_embeddings=True, convert_to_numpy=True)
        gt_sem = sem.encode(gt, normalize_embeddings=True, convert_to_numpy=True)
        results = []
        for seed in range(1, runs + 1):
            views = torch.load(paths['views'](seed), map_location=device, weights_only=True)
            classifier, selected = combine(text, views, mapped, alpha=ALPHA)
            if not normalise:
                local = (test @ classifier.T).argmax(1)
            else:
                C0 = F.normalize(classifier.float(), dim=1)
                local = refine(test.float(), C0) if refine_on else (test.float() @ C0.T).argmax(1)
            prediction = selected[local].cpu().numpy()
            results.append({'seed': seed, 'cACC': 100 * clustering_accuracy(prediction, labels),
                            'sACC': 100 * semantic_score(prediction, labels, pred_sem, gt_sem),
                            'NMI': 100 * normalized_mutual_info_score(labels, prediction), 'selected_names': int(len(selected))})
    return {'runs': results, 'selected_names': results[0]['selected_names'], 'candidate_names': len(names),
            'metrics': {k: {'mean': float(np.mean([r[k] for r in results])), 'std_sample': float(np.std([r[k] for r in results], ddof=1))}
                        for k in ['cACC', 'sACC', 'NMI']}}


def eval_stage(args):
    check_protocol()
    deny_network()
    for dataset in args.datasets:
        groups = read_json(OUT / dataset / 'merge_call.json')['groups']
        for scenario in SCENARIOS:
            for variant, kw in VARIANTS.items():
                r = score(fresh_paths(dataset, scenario), groups, kw['merge'], kw['normalise'], kw['refine'])
                write_json(OUT / dataset / scenario / f'{variant}.json', r)
                print(dataset, scenario, variant, {k: round(v['mean'], 2) for k, v in r['metrics'].items()}, flush=True)


def dev(args):
    """The same frozen v4 on the 8 development cells (exploratory, already seen)."""
    deny_network()
    for dataset in DEV_CELLS:
        groups = read_json(V2_OUT / dataset / 'merge_call.json')['groups']
        for scenario in DEV_CELLS[dataset]:
            for variant, kw in VARIANTS.items():
                r = score(v1_paths(dataset, scenario), groups, kw['merge'], kw['normalise'], kw['refine'])
                write_json(OUT / 'dev' / dataset / scenario / f'{variant}.json', r)
                print('dev', dataset, scenario, variant, round(r['metrics']['cACC']['mean'], 2), flush=True)


def report(args):
    import numpy as np
    data = {'protocol_sha256': sha256(PROTOCOL), 'fresh': {}, 'dev': {}}
    md = ['| Ô | Loại | FiNDR v1 | v3 | v4 không gộp | **v4** | Chênh v4 | sACC v4 − v1 |', '|---|---|---:|---:|---:|---:|---:|---:|']
    cells = [('fresh', d, s, OUT / d / s) for d in FRESH for s in SCENARIOS] + \
            [('dev', d, s, OUT / 'dev' / d / s) for d in DEV_CELLS for s in DEV_CELLS[d]]
    for kind, d, s, folder in cells:
        if not (folder / 'v4.json').exists():
            continue
        c = {v: read_json(folder / f'{v}.json')['metrics'] for v in VARIANTS}
        base = c['v1']['cACC']['mean']
        data[kind][f'{d}/{s}'] = {v: {'cACC': c[v]['cACC']['mean'], 'sACC': c[v]['sACC']['mean'], 'gain_cACC': c[v]['cACC']['mean'] - base} for v in c}
        label = 'xác nhận (mới)' if kind == 'fresh' else ('dev, ô chính' if [d, s] in [list(p) for p in DEV_PRIMARY] else 'dev, phụ')
        md.append(f"| {d} `{s}` | {label} | {base:.2f} | {c['v3']['cACC']['mean']:.2f} | {c['refine_nomerge']['cACC']['mean']:.2f} | "
                  f"**{c['v4']['cACC']['mean']:.2f}** | {c['v4']['cACC']['mean'] - base:+.2f} | {c['v4']['sACC']['mean'] - c['v1']['sACC']['mean']:+.2f} |")
    if len(data['fresh']) == 4:
        for v in ['v3', 'refine_nomerge', 'v4']:
            data[f'fresh_mean_gain_{v}'] = float(np.mean([x[v]['gain_cACC'] for x in data['fresh'].values()]))
        data['pilot_c_pass'] = data['fresh_mean_gain_v4'] >= THRESHOLD
    prim = [f'{d}/{s}' for d, s in DEV_PRIMARY]
    if all(k in data['dev'] for k in prim):
        data['dev_primary_mean_gain_v4'] = float(np.mean([data['dev'][k]['v4']['gain_cACC'] for k in prim]))
    cost = 0.0
    for d in FRESH:
        for name in ['responses.json']:
            if (OUT / d / name).exists():
                cost += sum(v.get('usage', {}).get('cost', 0) for v in read_json(OUT / d / name).values())
        for name in ['meta_call.json', 'merge_call.json']:
            if (OUT / d / name).exists():
                cost += read_json(OUT / d / name)['response'].get('usage', {}).get('cost', 0)
    data['api_cost_usd'] = cost
    write_json(OUT / 'report.json', data)
    md.append('')
    for k in ['fresh_mean_gain_v3', 'fresh_mean_gain_refine_nomerge', 'fresh_mean_gain_v4', 'dev_primary_mean_gain_v4']:
        if k in data:
            md.append(f'{k}: {data[k]:+.2f}')
    if 'pilot_c_pass' in data:
        md.append(f"Tiêu chí Pilot C trên 4 ô mới (≥ +{THRESHOLD}): {'ĐẠT' if data['pilot_c_pass'] else 'KHÔNG ĐẠT'}")
    md.append(f'Chi phí API v4: {cost:.4f} USD')
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'prepare', 'meta', 'main', 'import', 'merge', 'features', 'eval', 'dev', 'report'])
    parser.add_argument('--datasets', nargs='+', choices=FRESH, default=FRESH)
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=40)
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    {'plan': plan, 'prepare': prepare, 'meta': meta, 'main': main_stage, 'import': import_stage, 'merge': merge,
     'features': features, 'eval': eval_stage, 'dev': dev, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

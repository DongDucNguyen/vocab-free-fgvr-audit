"""Pilot C, method v2: name consolidation (the "buoc hop nhat ten" of the proposal) + multi-image metadata.

Why (diagnosis of v1, 09/12/2026, on Pets/Birds only): on the long-tailed discovery sets FiNDR keeps
far more names than classes (Pets: 60 selected names for 37 classes, 24 of them second names of a class
that already has one, e.g. "Abyssinian" + "Abyssinian cat"). cACC uses a one-to-one Hungarian match,
so every extra name that wins test images costs accuracy: on Pets `longtail` the many-to-one accuracy
of the same predictions is 84.6 against a cACC of 75.6 (Birds: 58.9 against 57.1).

Method v2 (fixed in `plan`, written to configs/pilot_c_v2.json before any v2 request is sent and
before v2 is scored on Pl@ntNet or the medicinal plants):
  1. Multi-image metadata (API): 3 calls, each with 9 discovery images drawn at random (seed
     20261209) from the union of the dataset's scenarios, with MULTI_META_PROMPT. Majority over the
     (category, unit) pairs, lowercased; tie -> first call. If the majority pair equals the v1
     metadata, the v1 per-image names are kept (no new main requests). Otherwise every discovery
     image is named again with the v1 main prompt built from the new metadata.
  2. Lexical consolidation (no API): names that are equal after lowercasing and replacing
     punctuation/hyphens/apostrophes by spaces form one group; a name whose word set is a strict
     subset of the word set of exactly one other (normalised) name joins that name's group.
  3. LLM consolidation (API, text only, 1 call per dataset): the same model is given the union of
     candidate names of the dataset and asked to group names that denote exactly the same unit
     (MERGE_PROMPT). Unknown names are ignored, groups are merged transitively with step 2.
  Scoring is FiNDR's (pilot_a.run_local logic: CLIP L/14 votes over all candidate names, B/16 test
  features, 10 augmentation seeds, alpha 0.7). After the votes, every name is replaced by its
  group's canonical name, which is the member with most voted discovery images (ties: most VLM
  answers, then alphabetical). The classifier of a group is alpha * text(canonical) + (1 - alpha) *
  mean of the views of all images voted to any member, i.e. upstream `combine` on the mapped votes.

Cells: Pets and Birds `longtail` and `longtail_missing20` (Pilot C v1), Pl@ntNet-300K and the
Vietnamese medicinal plants `balanced3` and `longtail` (week 4). Primary endpoint: mean cACC gain of
full v2 over FiNDR v1 (recomputed here) over the 6 long-tail cells; Pilot C passes if it is >= 3.0.
Reported for every cell, with ablations (lexical only, LLM only, metadata only).
Development note: step 2 was tried on Pets/Birds before this protocol was fixed (dev); Pl@ntNet and
the medicinal plants were not scored with any v2 step before the protocol was fixed (confirmation).

Stages: plan, offline (step 2 only, no API), meta, main, import, merge, eval, report.
`meta`, `main` and `merge` need --send and OPENROUTER_API_KEY; without --send they only print what
they would send.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, top1, vocabulary, deny_network  # noqa: E402
from pilot_a.vlm_boundary import META_FIELDS, parse_json_response, parse_name  # noqa: E402

SEED = 20261209
META_CALLS, META_IMAGES = 3, 9
OUT = ROOT / 'outputs/pilot_c_v2'
PROTOCOL = ROOT / 'configs/pilot_c_v2.json'
CELLS = {'pets': ['longtail', 'longtail_missing20'], 'birds': ['longtail', 'longtail_missing20'],
         'plantnet': ['balanced3', 'longtail'], 'vnmed': ['balanced3', 'longtail']}
PRIMARY = [('pets', 'longtail'), ('pets', 'longtail_missing20'), ('birds', 'longtail'),
           ('birds', 'longtail_missing20'), ('plantnet', 'longtail'), ('vnmed', 'longtail')]
THRESHOLD = 3.0

MULTI_META_PROMPT = """You are given a random sample of images from a larger collection. The whole collection has to be sorted into its finest commonly recognised sub-categories. Analyze all the images together and provide:
1. The narrowest category that covers the main object of every image (singular and plural forms).
2. The finest unit of this category that experts routinely use to tell such objects apart (singular and plural forms). Choose the finest level at which these objects are usually named, not a broader level.
3. The word typically used to describe a recognized expert or professional who is able to easily distinguish these units.

Please provide this information in this specific format as a JSON object with the following fields:
{
    "category_singular": "<category_singular>",
    "category_plural": "<category_plural>",
    "unit_singular": "<unit_singular>",
    "unit_plural": "<unit_plural>",
    "expert_name": "<expert_name>"
}"""

MERGE_PROMPT = """Below is a list of names of {category} {units}, produced by an automatic system. Some entries may be different names for the same {unit}: spelling variants, synonyms, a common name and a scientific name, or a name with and without an extra word such as the category.

Group together only names that refer to exactly the same {unit}. Do not group names of different {units}, even very similar or closely related ones.

Return only a JSON object {{"groups": [["name", "name"], ...]}} that lists only groups of two or more names, with every name copied exactly from the list. No other text.

Names:
{names}"""


# ---------------------------------------------------------------- data access per cell
def v1_paths(dataset, scenario):
    """Manifest, v1 records, feature files (discovery L/14, test B/16, B/16 views per seed)."""
    if dataset in ('pets', 'birds'):
        summary = read_json(ROOT / f'outputs/results/{dataset}/pilot_c_{scenario}/summary.json')
        feat = ROOT / f'outputs/features/{dataset}/{summary["features_signature"]}'
        return {'manifest': ROOT / f'outputs/manifests/pilot_c_{dataset}_{scenario}.json',
                'records': ROOT / f'outputs/pilot_c_real/{dataset}/{scenario}/records.json',
                'votes': feat / 'discovery_L14.pt', 'test': feat / 'test_B16.pt',
                'views': lambda seed: feat / f'discovery_B16_views_seed{seed}.pt',
                'meta': ROOT / f'outputs/pilot_c_real/{dataset}/meta.json',
                'responses': ROOT / f'outputs/pilot_c_real/{dataset}/responses.json'}
    base = ROOT / f'outputs/{dataset}'
    return {'manifest': ROOT / f'outputs/manifests/{dataset}_{scenario}.json',
            'records': base / scenario / 'records.json',
            'votes': base / 'features' / scenario / 'discovery_L14.pt', 'test': base / 'features/test_B16.pt',
            'views': lambda seed: base / 'features' / scenario / f'discovery_B16_views_seed{seed}.pt',
            'meta': base / 'meta.json', 'responses': base / 'responses.json'}


def discovery_union(dataset):
    rows = {}
    for scenario in CELLS[dataset]:
        for row in read_json(v1_paths(dataset, scenario)['manifest'])['discovery']:
            rows[row['key']] = row
    return [rows[k] for k in sorted(rows)]


# ---------------------------------------------------------------- consolidation rules
def words(name):
    return re.sub(r'[^0-9a-zà-ỹđ ]', ' ', name.lower().replace("'", '').replace('’', '')).split()


class Groups:
    def __init__(self, names):
        self.names, self.parent = list(names), list(range(len(names)))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def lexical(groups):
    """Step 2: same normalised words; or word set strictly inside exactly one other normalised name."""
    keys = [' '.join(words(n)) for n in groups.names]
    first = {}
    for i, key in enumerate(keys):
        if key in first:
            groups.union(i, first[key])
        else:
            first[key] = i
    sets = {key: set(key.split()) for key in first}
    for i, key in enumerate(keys):
        if not key:
            continue
        larger = [k for k, s in sets.items() if k != key and sets[key] < s]
        if len(larger) == 1:
            groups.union(i, first[larger[0]])
    return groups


def apply_llm(groups, llm_groups):
    index = {n: i for i, n in enumerate(groups.names)}
    for group in llm_groups:
        members = [index[n] for n in group if n in index]
        for j in members[1:]:
            groups.union(members[0], j)
    return groups


def canonical_map(groups, assignments, records):
    """Index of the canonical name for every name index (most votes, most VLM answers, alphabetical)."""
    votes = Counter(assignments)
    answers = Counter(n for r in records.values() if (n := top1(r)) is not None)
    members = {}
    for i in range(len(groups.names)):
        members.setdefault(groups.find(i), []).append(i)
    out = list(range(len(groups.names)))
    for group in members.values():
        best = min(group, key=lambda i: (-votes.get(i, 0), -answers.get(groups.names[i], 0), groups.names[i]))
        for i in group:
            out[i] = best
    return out


# ---------------------------------------------------------------- scoring
_MODELS = {}


def models(device):
    from pilot_a.run_local import load_clip
    if not _MODELS:
        _MODELS['L14'] = load_clip('ViT-L/14', device)
        _MODELS['B16'] = load_clip('ViT-B/16', device)
    return _MODELS


def score(dataset, scenario, records, llm_groups=None, use_lexical=False, runs=10):
    """FiNDR scoring with an optional name-to-canonical mapping applied after the L/14 votes."""
    import numpy as np
    import torch
    from sklearn.metrics import normalized_mutual_info_score
    from pilot_a.run_local import text_features, combine
    from pilot_a.metrics import clustering_accuracy, semantic_score
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    paths = v1_paths(dataset, scenario)
    manifest = read_json(paths['manifest'])
    if {r['key'] for r in manifest['discovery']} != set(records):
        raise ValueError('Records must match the discovery manifest exactly')
    names, gt = vocabulary(records), manifest['class_names']
    labels = np.array([r['label'] for r in manifest['test']])
    m = models(device)
    with torch.inference_mode():
        vote_text = text_features(m['L14'], names, device)
        vote_images = torch.load(paths['votes'], map_location='cpu', weights_only=True)
        assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in vote_images])
        groups = Groups(names)
        if use_lexical:
            lexical(groups)
        if llm_groups:
            apply_llm(groups, llm_groups)
        canon = canonical_map(groups, assignments.cpu().tolist(), records)
        mapped = torch.tensor(canon, device=device)[assignments]
        text = text_features(m['B16'], names, device)
        test = torch.load(paths['test'], map_location=device, weights_only=True)
        sem = semantic_model(device)
        pred_sem = sem.encode(names, normalize_embeddings=True, convert_to_numpy=True)
        gt_sem = sem.encode(gt, normalize_embeddings=True, convert_to_numpy=True)
        results = []
        for seed in range(1, runs + 1):
            views = torch.load(paths['views'](seed), map_location=device, weights_only=True)
            classifier, selected = combine(text, views, mapped)
            prediction = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
            results.append({'seed': seed, 'cACC': 100 * clustering_accuracy(prediction, labels),
                            'sACC': 100 * semantic_score(prediction, labels, pred_sem, gt_sem),
                            'NMI': 100 * normalized_mutual_info_score(labels, prediction),
                            'selected_names': int(len(selected))})
    merged = sorted({(names[i], names[canon[i]]) for i in set(assignments.cpu().tolist()) if canon[i] != i})
    return {'dataset': dataset, 'scenario': scenario, 'candidate_names': len(names),
            'selected_before_merge': len(set(assignments.cpu().tolist())),
            'selected_after_merge': results[0]['selected_names'],
            'merged_selected_names': [list(p) for p in merged], 'runs': results,
            'metrics': {k: {'mean': float(np.mean([r[k] for r in results])),
                            'std_sample': float(np.std([r[k] for r in results], ddof=1))} for k in ['cACC', 'sACC', 'NMI']},
            'records_sha256': sha256_obj(records), 'manifest_sha256': sha256(paths['manifest'])}


def semantic_model(device):
    if 'sem' not in _MODELS:
        from sentence_transformers import SentenceTransformer
        _MODELS['sem'] = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    return _MODELS['sem']


def sha256_obj(obj):
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ---------------------------------------------------------------- stages
def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_c_v2.json deliberately to re-plan.')
    protocol = {'version': 'pilot_c_v2', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'description': __doc__.strip(), 'seed': SEED, 'threshold_cACC': THRESHOLD,
                'primary_cells': PRIMARY, 'cells': CELLS, 'meta_calls': META_CALLS, 'meta_images': META_IMAGES,
                'multi_meta_prompt': MULTI_META_PROMPT, 'merge_prompt': MERGE_PROMPT, 'datasets': {}}
    for dataset in CELLS:
        rows = discovery_union(dataset)
        rng = random.Random(f'{SEED}:{dataset}:meta')
        samples = [[r['key'] for r in rng.sample(rows, META_IMAGES)] for _ in range(META_CALLS)]
        protocol['datasets'][dataset] = {
            'v1_meta': read_json(v1_paths(dataset, CELLS[dataset][0])['meta']), 'meta_samples': samples,
            'v1_inputs': {s: {k: sha256(v1_paths(dataset, s)[k]) for k in ['manifest', 'records']} for s in CELLS[dataset]}}
    write_json(PROTOCOL, protocol)
    print('Protocol fixed:', PROTOCOL.relative_to(ROOT))


def check_protocol():
    protocol = read_json(PROTOCOL)
    if protocol['script_sha256'] != sha256(Path(__file__)):
        print('WARNING: script changed after the protocol was fixed; record why in the report.')
    for dataset, info in protocol['datasets'].items():
        for scenario, hashes in info['v1_inputs'].items():
            for k, h in hashes.items():
                if sha256(v1_paths(dataset, scenario)[k]) != h:
                    raise ValueError(f'{dataset}/{scenario} {k} changed after the protocol was fixed')
    return protocol


def offline(args):
    """Step 2 only (no API): FiNDR v1 recomputed and v1 + lexical consolidation, every cell."""
    check_protocol()
    deny_network()
    for dataset in args.datasets:
        for scenario in CELLS[dataset]:
            records = read_json(v1_paths(dataset, scenario)['records'])
            for variant, kwargs in [('v1', {}), ('lexical', {'use_lexical': True})]:
                result = score(dataset, scenario, records, **kwargs)
                write_json(OUT / dataset / scenario / f'{variant}.json', result)
                print(dataset, scenario, variant, {k: round(v['mean'], 2) for k, v in result['metrics'].items()},
                      'selected', result['selected_before_merge'], '->', result['selected_after_merge'], flush=True)


def client(args):
    from scripts.send_vlm_openrouter import image_part, with_retry
    key = os.environ.get('OPENROUTER_API_KEY')
    if args.send and not key:
        sys.exit('Set OPENROUTER_API_KEY in the environment first; it is never stored in files.')
    return image_part, (lambda messages: with_retry(messages, key, args))


def meta(args):
    protocol = check_protocol()
    for dataset in args.datasets:
        rows = {r['key']: r for r in discovery_union(dataset)}
        samples = protocol['datasets'][dataset]['meta_samples']
        print(f'{dataset}: {len(samples)} meta requests with {META_IMAGES} images each')
        if not args.send:
            continue
        image_part, call = client(args)
        path = OUT / dataset / 'meta_calls.json'
        done = read_json(path) if path.exists() else {}
        for n, keys in enumerate(samples, 1):
            name = f'multi_{n}'
            if name in done:
                continue
            content = [image_part(ROOT / rows[k]['path']) for k in keys] + [{'type': 'text', 'text': MULTI_META_PROMPT}]
            response = call([{'role': 'user', 'content': content}])
            try:
                parsed = parse_json_response(response['raw_text'])
                parsed = parsed if isinstance(parsed, dict) and set(parsed) == set(META_FIELDS) else None
            except ValueError:
                parsed = None
            done[name] = {'image_keys': keys, 'parsed': parsed, 'response': response}
            write_json(path, done)
            print(' ', name, parsed and f"{parsed['category_singular']} / {parsed['unit_singular']} / {parsed['expert_name']}")
        pairs = [(c['parsed']['category_singular'].lower(), c['parsed']['unit_singular'].lower())
                 for c in done.values() if c['parsed']]
        if not pairs:
            sys.exit(f'{dataset}: no meta answer parsed')
        counts = Counter(pairs)
        top = max(counts.values())
        winner = next(p for p in pairs if counts[p] == top)
        chosen = next(c['parsed'] for c in done.values() if c['parsed'] and
                      (c['parsed']['category_singular'].lower(), c['parsed']['unit_singular'].lower()) == winner)
        v1 = protocol['datasets'][dataset]['v1_meta']
        same = winner == (v1['category_singular'].lower(), v1['unit_singular'].lower())
        write_json(OUT / dataset / 'meta.json', {'chosen': chosen, 'votes': {' / '.join(k): v for k, v in counts.items()},
                                                 'same_as_v1': same, 'rerun_main': not same})
        print(f'  {dataset}: chosen {winner}, same as v1: {same}')


def prompts(meta_obj):
    expert = f"You are a professional {meta_obj['expert_name']} and an expert in {meta_obj['category_singular']} classification.\n    "
    original = f"What is the exact {meta_obj['category_singular']} {meta_obj['unit_singular']} in the provided image?"
    return expert, original + '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.'


def main_stage(args):
    check_protocol()
    for dataset in args.datasets:
        info = read_json(OUT / dataset / 'meta.json')
        if not info['rerun_main']:
            print(f'{dataset}: metadata unchanged, v1 names are reused; nothing to send')
            continue
        expert, prompt = prompts(info['chosen'])
        rows = discovery_union(dataset)
        path = OUT / dataset / 'responses.json'
        responses = read_json(path) if path.exists() else {}
        todo = [r for r in rows if r['key'] not in responses]
        if args.redo_failed:
            todo += [r for r in rows if r['key'] in responses and not parses(responses[r['key']]['raw_text'])]
        print(f'{dataset}: {len(rows)} images, {len(responses)} saved, {len(todo)} to send')
        if not args.send:
            continue
        image_part, call = client(args)
        write_json(OUT / dataset / 'run_provenance.json', {
            'model': 'qwen/qwen2.5-vl-72b-instruct', 'system': expert, 'prompt': prompt,
            'protocol_sha256': sha256(PROTOCOL), 'meta_sha256': sha256(OUT / dataset / 'meta.json')})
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
        if not read_json(OUT / dataset / 'meta.json')['rerun_main']:
            continue
        responses = read_json(OUT / dataset / 'responses.json')
        for scenario in CELLS[dataset]:
            records, failures = {}, []
            for row in read_json(v1_paths(dataset, scenario)['manifest'])['discovery']:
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
            write_json(OUT / dataset / scenario / 'records_v2.json', records)
            print(dataset, scenario, len(records), 'records')


def final_records(dataset, scenario):
    path = OUT / dataset / scenario / 'records_v2.json'
    return read_json(path) if path.exists() else read_json(v1_paths(dataset, scenario)['records'])


def merge(args):
    check_protocol()
    for dataset in args.datasets:
        names = set()
        for scenario in CELLS[dataset]:
            names |= set(vocabulary(read_json(v1_paths(dataset, scenario)['records'])))
            names |= set(vocabulary(final_records(dataset, scenario)))
        names = sorted(names)
        info = read_json(OUT / dataset / 'meta.json')['chosen'] if (OUT / dataset / 'meta.json').exists() else \
            read_json(v1_paths(dataset, CELLS[dataset][0])['meta'])
        prompt = MERGE_PROMPT.format(category=info['category_singular'], unit=info['unit_singular'],
                                     units=info['unit_plural'], names='\n'.join(names))
        print(f'{dataset}: 1 text-only merge request, {len(names)} names')
        if not args.send:
            continue
        path = OUT / dataset / 'merge_call.json'
        if path.exists():
            print('  already sent')
            continue
        _, call = client(args)
        response = call([{'role': 'user', 'content': prompt}])
        try:
            obj = parse_json_response(response['raw_text'])
            groups = [[n for n in g if isinstance(n, str)] for g in obj['groups'] if isinstance(g, list)]
        except (ValueError, KeyError, TypeError):
            groups = []
        unknown = sorted({n for g in groups for n in g if n not in names})
        write_json(path, {'names': names, 'prompt': prompt, 'response': response, 'groups': groups,
                          'unknown_names_ignored': unknown})
        print(f'  {len(groups)} groups, {len(unknown)} unknown names ignored')


def eval_stage(args):
    check_protocol()
    deny_network()
    for dataset in args.datasets:
        llm = read_json(OUT / dataset / 'merge_call.json')['groups']
        for scenario in CELLS[dataset]:
            v1 = read_json(v1_paths(dataset, scenario)['records'])
            new = final_records(dataset, scenario)
            variants = [('llm', v1, {'llm_groups': llm}), ('lexical_llm', v1, {'use_lexical': True, 'llm_groups': llm})]
            if new is not v1 and (OUT / dataset / scenario / 'records_v2.json').exists():
                variants += [('meta', new, {}), ('full', new, {'use_lexical': True, 'llm_groups': llm})]
            for variant, records, kwargs in variants:
                result = score(dataset, scenario, records, **kwargs)
                write_json(OUT / dataset / scenario / f'{variant}.json', result)
                print(dataset, scenario, variant, {k: round(v['mean'], 2) for k, v in result['metrics'].items()}, flush=True)


def report(args):
    import numpy as np
    rows, data = [], {'protocol_sha256': sha256(PROTOCOL), 'cells': {}}
    order = ['v1', 'lexical', 'llm', 'lexical_llm', 'meta', 'full']
    for dataset in CELLS:
        for scenario in CELLS[dataset]:
            folder = OUT / dataset / scenario
            cell = {v: read_json(folder / f'{v}.json') for v in order if (folder / f'{v}.json').exists()}
            if 'v1' not in cell:
                continue
            if 'full' not in cell and 'lexical_llm' in cell:
                cell['full'] = cell['lexical_llm']  # metadata unchanged: full v2 = v1 names + both merges
            base = cell['v1']['metrics']['cACC']['mean']
            data['cells'][f'{dataset}/{scenario}'] = {v: {'cACC': r['metrics']['cACC']['mean'], 'sACC': r['metrics']['sACC']['mean'],
                                                         'gain_cACC': r['metrics']['cACC']['mean'] - base,
                                                         'selected_after_merge': r['selected_after_merge']}
                                                     for v, r in cell.items()}
            fmt = lambda v: f"{cell[v]['metrics']['cACC']['mean']:.2f}" if v in cell else '—'
            gain = lambda v: f"{cell[v]['metrics']['cACC']['mean'] - base:+.2f}" if v in cell else '—'
            primary = '✓' if (dataset, scenario) in [tuple(p) for p in PRIMARY] else ''
            rows.append(f"| {dataset} | `{scenario}` {primary} | {fmt('v1')} | {fmt('lexical')} ({gain('lexical')}) | "
                        f"{fmt('lexical_llm')} ({gain('lexical_llm')}) | {fmt('full')} ({gain('full')}) | "
                        f"{cell['v1']['selected_after_merge']} → {cell.get('full', cell.get('lexical', cell['v1']))['selected_after_merge']} |")
    for variant in ['lexical', 'lexical_llm', 'full']:
        gains = [data['cells'][f'{d}/{s}'][variant]['gain_cACC'] for d, s in PRIMARY
                 if f'{d}/{s}' in data['cells'] and variant in data['cells'][f'{d}/{s}']]
        if len(gains) == len(PRIMARY):
            data[f'primary_mean_gain_{variant}'] = float(np.mean(gains))
    if 'primary_mean_gain_full' in data:
        data['pilot_c_pass'] = data['primary_mean_gain_full'] >= THRESHOLD
    cost = 0.0
    for dataset in CELLS:
        for name in ['meta_calls.json', 'responses.json']:
            p = OUT / dataset / name
            if p.exists():
                cost += sum((c.get('response', c)).get('usage', {}).get('cost', 0) for c in read_json(p).values())
        p = OUT / dataset / 'merge_call.json'
        if p.exists():
            cost += read_json(p)['response'].get('usage', {}).get('cost', 0)
    data['api_cost_usd'] = cost
    write_json(OUT / 'report.json', data)
    md = ['| Bộ | Kịch bản (✓ = ô chính) | FiNDR v1 | + gộp từ vựng | + gộp từ vựng + LLM | v2 đầy đủ | Số tên chọn |',
          '|---|---|---:|---:|---:|---:|---|'] + rows + ['']
    for variant in ['lexical', 'lexical_llm', 'full']:
        if f'primary_mean_gain_{variant}' in data:
            md.append(f"Chênh cACC trung bình trên 6 ô chính, `{variant}`: {data[f'primary_mean_gain_{variant}']:+.2f}")
    if 'pilot_c_pass' in data:
        md.append(f"Tiêu chí Pilot C (≥ +{THRESHOLD}): {'ĐẠT' if data['pilot_c_pass'] else 'KHÔNG ĐẠT'}")
    md.append(f'Chi phí API v2: {cost:.4f} USD')
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'offline', 'meta', 'main', 'import', 'merge', 'eval', 'report'])
    parser.add_argument('--datasets', nargs='+', choices=list(CELLS), default=list(CELLS))
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=12)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    {'plan': plan, 'offline': offline, 'meta': meta, 'main': main_stage, 'import': import_stage,
     'merge': merge, 'eval': eval_stage, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

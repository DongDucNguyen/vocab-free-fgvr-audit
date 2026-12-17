"""Pilot C, real run v1: FiNDR with fresh Qwen2.5-VL names on larger, long-tailed discovery sets.

Protocol (fixed in `plan`, written to configs/pilot_c_real_v1.json before any request is sent):
  Datasets: Pets (37 classes), Birds/CUB (200 classes). Discovery images come only from the
    official train split; test sets are the full official test sets of outputs/manifests/<d>.json.
  Scenario `longtail`: classes are put in a random order (seed 20261206); the class at rank r
    gets round(H / sqrt(r)) train images, at least 2, at most what the train split has
    (H = 50 for Pets, 30 for Birds). Images inside a class are drawn with the same seed.
  Scenario `longtail_missing20`: the same images, minus every class ranked in the last 20%
    (those classes have no discovery image at all; the number of classes is not given to the
    method, as in FiNDR). It reuses the per-image VLM answers of `longtail` unchanged: it
    simulates classes that were never photographed, with the same model outputs.
  Metadata: one call on the first, middle and last discovery image (upstream rule,
    META_INFO_AUTO=True); its answer builds the main prompt (as pilot_a.vlm_boundary.build_main).
    Stability check, not used for the run: 9 more calls on 3 images of 3 random distinct classes.
  Main: one request per discovery image, the Pilot A prompt with JSON class_name.
  Scoring: pilot_a.run_local.evaluate, 10 augmentation seeds, network disabled.
  Comparisons (reported, no threshold): balanced 3/class fresh runs of Pilot A (06/12/2026);
    CLIP with all GT names; CLIP_seen = CLIP with only the GT names of classes that have a
    discovery image. This run measures the real FiNDR baseline; it does not test a new method,
    so the Pilot C success criterion (+3 cACC over FiNDR) is not evaluated here.

Stages: plan, meta, main, import, eval, report. `meta` and `main` need --send and
OPENROUTER_API_KEY; without --send they only print what they would send.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, top1  # noqa: E402
from pilot_a.prepare import source_index  # noqa: E402
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_json_response, parse_name  # noqa: E402

SEED = 20261206
HEAD = {'pets': 50, 'birds': 30}
MIN_IMAGES = 2
MISSING_FRACTION = 0.2
STABILITY_CALLS = 9
SCENARIOS = ['longtail', 'longtail_missing20']
OUT = ROOT / 'outputs/pilot_c_real'
PROTOCOL = ROOT / 'configs/pilot_c_real_v1.json'


def manifest_path(dataset, scenario):
    return ROOT / f'outputs/manifests/pilot_c_{dataset}_{scenario}.json'


def build_manifests(dataset):
    base = read_json(ROOT / f'outputs/manifests/{dataset}.json')
    train = [r for r in source_index(dataset) if r['split'] == 'train']
    by_class = {}
    for row in sorted(train, key=lambda r: r['id']):
        by_class.setdefault(row['label'], []).append(row)
    rng = random.Random(f'{SEED}:{dataset}')
    order = list(range(len(base['class_names'])))
    rng.shuffle(order)
    counts, discovery = {}, []
    for rank, label in enumerate(order, 1):
        n = min(len(by_class[label]), max(MIN_IMAGES, round(HEAD[dataset] / math.sqrt(rank))))
        counts[label] = n
        for row in rng.sample(by_class[label], n):
            discovery.append(dict(row, key=f'pilot_c_{dataset}/{row["id"]}', sha256=sha256(ROOT / row['path'])))
    discovery.sort(key=lambda r: (r['label'], r['id']))
    cut = len(order) - math.ceil(MISSING_FRACTION * len(order))
    missing = set(order[cut:])
    out = {}
    for scenario in SCENARIOS:
        rows = discovery if scenario == 'longtail' else [r for r in discovery if r['label'] not in missing]
        manifest = {'dataset': dataset, 'discovery': rows, 'test': base['test'], 'class_names': base['class_names'],
                    'provenance': {'dataset': dataset, 'source': 'pilot_c_real_v1_fresh_vlm', 'scenario': scenario,
                                   'discovery_images': len(rows), 'classes_with_images': len({r['label'] for r in rows}),
                                   'test_images': len(base['test']), 'classes': len(base['class_names']),
                                   'selection': f'longtail H={HEAD[dataset]}/sqrt(rank), min {MIN_IMAGES}, seed {SEED}',
                                   'comparable_to_table1': False, 'api_calls_made': 0, 'base_manifest_sha256':
                                   sha256(ROOT / f'outputs/manifests/{dataset}.json')}}
        write_json(manifest_path(dataset, scenario), manifest)
        out[scenario] = manifest
    return out, order, counts, missing


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed; delete configs/pilot_c_real_v1.json deliberately to re-plan.')
    protocol = {'version': 'pilot_c_real_v1', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'description': __doc__.strip(), 'datasets': {}}
    for dataset in ['pets', 'birds']:
        manifests, order, counts, missing = build_manifests(dataset)
        names = manifests['longtail']['class_names']
        protocol['datasets'][dataset] = {
            'class_order': [names[i] for i in order], 'images_per_class': {names[k]: v for k, v in counts.items()},
            'missing_in_longtail_missing20': sorted(names[i] for i in missing),
            'manifests': {s: {'path': str(manifest_path(dataset, s).relative_to(ROOT)),
                              'sha256': sha256(manifest_path(dataset, s)),
                              'discovery_images': len(m['discovery'])} for s, m in manifests.items()}}
        print(dataset, {s: len(m['discovery']) for s, m in manifests.items()},
              'max/min per class', max(counts.values()), min(counts.values()))
    write_json(PROTOCOL, protocol)
    print('Protocol fixed:', PROTOCOL.relative_to(ROOT))


def check_protocol(dataset):
    protocol = read_json(PROTOCOL)
    for scenario, info in protocol['datasets'][dataset]['manifests'].items():
        if sha256(ROOT / info['path']) != info['sha256']:
            raise ValueError(f'Manifest changed after the protocol was fixed: {info["path"]}')
    return read_json(manifest_path(dataset, 'longtail'))


def client(args):
    from scripts.send_vlm_openrouter import image_part, with_retry
    key = os.environ.get('OPENROUTER_API_KEY')
    if args.send and not key:
        sys.exit('Set OPENROUTER_API_KEY in the environment first; it is never stored in files.')
    return image_part, (lambda messages: with_retry(messages, key, args))


def meta(args):
    manifest = check_protocol(args.dataset)
    rows = manifest['discovery']
    rng = random.Random(f'{SEED}:{args.dataset}:meta')
    labels = sorted({r['label'] for r in rows})
    triples = [('upstream_first_middle_last', [rows[0], rows[len(rows)//2], rows[-1]])]
    for i in range(STABILITY_CALLS):
        picked = rng.sample(labels, 3)
        triples.append((f'stability_{i+1}', [rng.choice([r for r in rows if r['label'] == lab]) for lab in picked]))
    print(f'{args.dataset}: {len(triples)} meta requests with 3 images each')
    if not args.send:
        print('Dry run: nothing sent.')
        return
    image_part, call = client(args)
    path = OUT / args.dataset / 'meta_calls.json'
    done = read_json(path) if path.exists() else {}
    for name, triple in triples:
        if name in done:
            continue
        content = [image_part(ROOT / r['path']) for r in triple] + [{'type': 'text', 'text': META_PROMPT}]
        response = call([{'role': 'user', 'content': content}])
        try:
            parsed = parse_json_response(response['raw_text'])
            parsed = parsed if isinstance(parsed, dict) and set(parsed) == set(META_FIELDS) else None
        except ValueError:
            parsed = None
        done[name] = {'image_keys': [r['key'] for r in triple], 'parsed': parsed, 'response': response}
        write_json(path, done)
        print(' ', name, parsed and f"{parsed['category_singular']} / {parsed['unit_singular']} / {parsed['expert_name']}")
    first = done['upstream_first_middle_last']['parsed']
    if first is None:
        sys.exit('The upstream-rule meta answer did not parse; inspect meta_calls.json before going on.')
    write_json(OUT / args.dataset / 'meta.json', first)


def prompts(dataset):
    meta = read_json(OUT / dataset / 'meta.json')
    expert = f"You are a professional {meta['expert_name']} and an expert in {meta['category_singular']} classification.\n    "
    original = f"What is the exact {meta['category_singular']} {meta['unit_singular']} in the provided image?"
    prompt = original + '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.'
    return expert, prompt


def main_stage(args):
    manifest = check_protocol(args.dataset)
    expert, prompt = prompts(args.dataset)
    path = OUT / args.dataset / 'responses.json'
    responses = read_json(path) if path.exists() else {}
    todo = [r for r in manifest['discovery'] if r['key'] not in responses]
    if args.redo_failed:
        bad = [k for k, v in responses.items() if not parses(v['raw_text'])]
        todo += [r for r in manifest['discovery'] if r['key'] in bad]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f'{args.dataset}: {len(manifest["discovery"])} images, {len(responses)} saved, {len(todo)} to send now')
    if not args.send:
        print('Dry run: nothing sent.')
        return
    image_part, call = client(args)
    write_json(OUT / args.dataset / 'run_provenance.json', {
        'model': 'qwen/qwen2.5-vl-72b-instruct', 'endpoint': 'https://openrouter.ai/api/v1/chat/completions',
        'system': expert, 'prompt': prompt, 'protocol_sha256': sha256(PROTOCOL),
        'meta_sha256': sha256(OUT / args.dataset / 'meta.json')})
    for n, row in enumerate(todo, 1):
        messages = [{'role': 'developer', 'content': expert},
                    {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(ROOT / row['path'])]}]
        responses[row['key']] = call(messages)
        write_json(path, responses)
        if n % 25 == 0 or n == len(todo):
            print(f'  {n}/{len(todo)} sent; last: {responses[row["key"]]["raw_text"][:80]!r}', flush=True)


def parses(text):
    try:
        parse_name(text)
        return True
    except (ValueError, TypeError):
        return False


def import_stage(args):
    responses = read_json(OUT / args.dataset / 'responses.json')
    for scenario in SCENARIOS:
        manifest = read_json(manifest_path(args.dataset, scenario))
        records, failures = {}, []
        for row in manifest['discovery']:
            response = responses[row['key']]
            try:
                name, ok = parse_name(response['raw_text']), True
            except (ValueError, TypeError) as error:
                name, ok = None, False
                failures.append({'key': row['key'], 'error': str(error), 'raw_text': response['raw_text'][:200]})
            records[row['key']] = {'guessed_classnames': {'1': name} if ok else {}, 'model_main_success': ok,
                                   'model_service_success': ok, 'model_main_response': response['raw_text'],
                                   'model_main': response.get('model'), 'model_service': 'local_strict_json_parser_v1',
                                   'image_sha256': row['sha256']}
        target = OUT / args.dataset / scenario
        write_json(target / 'parse_audit.json', {'total': len(records), 'failures': failures})
        if failures:
            sys.exit(f'{len(failures)} responses failed to parse for {scenario}; run main --redo-failed --send')
        write_json(target / 'records.json', records)
        print(f'{args.dataset}/{scenario}: {len(records)} records')


def eval_stage(args):
    from pilot_a.run_local import evaluate
    for scenario in SCENARIOS:
        evaluate(args.dataset, runs=10, records_path=OUT / args.dataset / scenario / 'records.json',
                 tag=f'pilot_c_{scenario}', manifest_path=manifest_path(args.dataset, scenario))
        clip_seen(args.dataset, scenario)


def clip_seen(dataset, scenario):
    """CLIP with only the GT names of classes that have a discovery image (same test features)."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from pilot_a.run_local import load_clip, text_features
    from pilot_a.metrics import clustering_accuracy, semantic_score
    summary = read_json(ROOT / f'outputs/results/{dataset}/pilot_c_{scenario}/summary.json')
    manifest = read_json(manifest_path(dataset, scenario))
    seen = sorted({r['label'] for r in manifest['discovery']})
    names = manifest['class_names']
    labels = np.array([r['label'] for r in manifest['test']])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    test = torch.load(ROOT / f'outputs/features/{dataset}/{summary["features_signature"]}/test_B16.pt',
                      map_location=device, weights_only=True)
    with torch.inference_mode():
        model = load_clip('ViT-B/16', device)
        text = text_features(model, [names[i] for i in seen], device)
        prediction = np.array(seen)[(test @ text.T).argmax(1).cpu().numpy()]
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    emb = semantic.encode(names, normalize_embeddings=True, convert_to_numpy=True)
    result = {'classes_seen': len(seen), 'cACC': 100*clustering_accuracy(prediction, labels),
              'sACC': 100*semantic_score(prediction, labels, emb, emb),
              'exact_top1_accuracy': 100*float((prediction == labels).mean())}
    write_json(ROOT / f'outputs/results/{dataset}/pilot_c_{scenario}/baseline_clip_seen.json', result)
    print(dataset, scenario, 'CLIP_seen', result)


def report(args):
    rows, data = [], {'protocol_sha256': sha256(PROTOCOL), 'runs': {}}
    balanced = {'pets': 'outputs/results/pets/fresh/summary.json', 'birds': 'outputs/results/birds/fresh/summary.json'}
    cost = 0.0
    for dataset in ['pets', 'birds']:
        folder = OUT / dataset
        if not (folder / 'responses.json').exists():
            continue
        calls = list(read_json(folder / 'responses.json').values()) + \
            [c['response'] for c in read_json(folder / 'meta_calls.json').values()]
        spent = sum(c.get('usage', {}).get('cost', 0) for c in calls)
        cost += spent
        metas = read_json(folder / 'meta_calls.json')
        variety = {}
        for c in metas.values():
            p = c['parsed']
            label = f"{p['category_singular']} / {p['unit_singular']}" if p else 'không parse được'
            variety[label] = variety.get(label, 0) + 1
        b = read_json(ROOT / balanced[dataset])
        rows.append(f"| {dataset.capitalize()} | cân bằng 3 ảnh/lớp (Pilot A `fresh`) | {b['data_provenance']['discovery_images']} | "
                    f"{b['data_provenance']['classes']} | {b['metrics']['cACC']['mean']:.2f} ± {b['metrics']['cACC']['std_sample']:.2f} | "
                    f"{b['metrics']['sACC']['mean']:.2f} | {b['baseline']['cACC']:.2f} | — |")
        entry = {'requests': len(calls), 'cost_usd': spent, 'meta_variety': variety,
                 'meta_used': read_json(folder / 'meta.json'), 'scenarios': {}}
        for scenario in SCENARIOS:
            path = ROOT / f'outputs/results/{dataset}/pilot_c_{scenario}/summary.json'
            if not path.exists():
                continue
            s = read_json(path)
            seen = read_json(path.parent / 'baseline_clip_seen.json')
            entry['scenarios'][scenario] = {'metrics': s['metrics'], 'clip_all_gt': s['baseline'], 'clip_seen': seen,
                                            'candidate_names': s['candidate_names'], 'selected_names': s['selected_names'],
                                            'discovery_images': s['data_provenance']['discovery_images'],
                                            'classes_with_images': s['data_provenance']['classes_with_images'],
                                            'summary_sha256': sha256(path)}
            rows.append(f"| {dataset.capitalize()} | `{scenario}` | {s['data_provenance']['discovery_images']} | "
                        f"{s['data_provenance']['classes_with_images']} | {s['metrics']['cACC']['mean']:.2f} ± "
                        f"{s['metrics']['cACC']['std_sample']:.2f} | {s['metrics']['sACC']['mean']:.2f} | "
                        f"{s['baseline']['cACC']:.2f} | {seen['cACC']:.2f} |")
        data['runs'][dataset] = entry
    data['total_cost_usd'] = cost
    write_json(OUT / 'report.json', data)
    md = ['| Bộ | Tập khám phá | Ảnh KP | Lớp có ảnh | FiNDR cACC | FiNDR sACC | CLIP tên đúng (mọi lớp) cACC | CLIP_seen cACC |',
          '|---|---|---:|---:|---:|---:|---:|---:|'] + rows + ['', f'Tổng chi phí API Pilot C: {cost:.4f} USD.', '']
    for dataset, entry in data['runs'].items():
        md.append(f"Metadata {dataset} (10 lần gọi): " + ', '.join(f'{k}: {v}' for k, v in sorted(entry['meta_variety'].items(), key=lambda x: -x[1])))
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'meta', 'main', 'import', 'eval', 'report'])
    parser.add_argument('--dataset', choices=['birds', 'pets'])
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    if args.stage not in ('plan', 'report') and not args.dataset:
        parser.error('--dataset required')
    {'plan': plan, 'meta': meta, 'main': main_stage, 'import': import_stage, 'eval': eval_stage, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

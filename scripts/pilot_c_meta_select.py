"""Pilot C method v1: label-free choice of FiNDR's metadata (category / unit / expert).

Problem seen in Pilot A and Pilot C v1: the single upstream metadata call is unstable
(Pets: "animal / species" in 6/10 calls), and the choice moves Pets cACC by 7.6 points.

Method (fixed in configs/pilot_c_metasel_v1.json before any new request is sent):
  1. Candidates: the distinct parsed (category_singular, unit_singular, expert_name) answers
     among the 10 metadata calls already made in Pilot C v1 (outputs/pilot_c_real/<d>/meta_calls.json:
     the upstream-rule call plus 9 calls on 3 random classes). No labels are used.
  2. Probe: 40 discovery images of the `longtail` set, drawn with seed 20261207, the same for
     every candidate. Each candidate's main prompt (as pilot_a.vlm_boundary.build_main) is sent
     for every probe image.
  3. Score of a candidate = mean over probe images of the CLIP ViT-L/14 cosine between the image
     and the name returned for it (raw name, as FiNDR's voting uses; a parse failure scores 0).
     Highest score wins; ties go to the candidate seen most often in step 1.
  4. If the winner differs from the metadata used in Pilot C v1, run the main prompt of the
     winner on all `longtail` discovery images; `longtail_missing20` reuses those answers as in v1.
     If the winner is the same, the method returns the v1 result unchanged.
  5. Scoring as Pilot C v1 (pilot_a.run_local.evaluate, 10 seeds). Success criterion of Pilot C:
     cACC >= v1 cACC + 3 in the same scenario. Secondary (reported, not used for the choice):
     self-retrieval rate = share of probe images whose own name is CLIP's top-1 among all names
     returned for the probe under that candidate.
Stages: plan, probe, select, main, import, eval, report.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256  # noqa: E402
from pilot_a.vlm_boundary import parse_name  # noqa: E402

PROBE = 40
SEED = 20261207
SRC = ROOT / 'outputs/pilot_c_real'
OUT = ROOT / 'outputs/pilot_c_metasel'
PROTOCOL = ROOT / 'configs/pilot_c_metasel_v1.json'
SCENARIOS = ['longtail', 'longtail_missing20']


def key(meta):
    return f"{meta['category_singular']} / {meta['unit_singular']} / {meta['expert_name']}"


def prompts(meta):
    expert = f"You are a professional {meta['expert_name']} and an expert in {meta['category_singular']} classification.\n    "
    prompt = (f"What is the exact {meta['category_singular']} {meta['unit_singular']} in the provided image?"
              '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.')
    return expert, prompt


def longtail(dataset):
    return read_json(ROOT / f'outputs/manifests/pilot_c_{dataset}_longtail.json')


def plan(args):
    if PROTOCOL.exists():
        sys.exit('Protocol already fixed.')
    protocol = {'version': 'pilot_c_metasel_v1', 'fixed_at_unix': time.time(), 'script_sha256': sha256(Path(__file__)),
                'description': __doc__.strip(), 'datasets': {}}
    for dataset in ['pets', 'birds']:
        calls = read_json(SRC / dataset / 'meta_calls.json')
        counts, metas = {}, {}
        for c in calls.values():
            if c['parsed']:
                k = key(c['parsed'])
                counts[k] = counts.get(k, 0) + 1
                metas[k] = c['parsed']
        rows = longtail(dataset)['discovery']
        probe = sorted(r['key'] for r in random.Random(f'{SEED}:{dataset}').sample(rows, PROBE))
        protocol['datasets'][dataset] = {'candidates': metas, 'counts': counts, 'v1_meta': key(read_json(SRC / dataset / 'meta.json')),
                                         'probe_keys': probe, 'meta_calls_sha256': sha256(SRC / dataset / 'meta_calls.json')}
        print(dataset, counts)
    write_json(PROTOCOL, protocol)


def client(args):
    from scripts.send_vlm_openrouter import image_part, with_retry
    k = os.environ.get('OPENROUTER_API_KEY')
    if not k:
        sys.exit('Set OPENROUTER_API_KEY first.')
    return image_part, (lambda messages: with_retry(messages, k, args))


def send(dataset, meta, keys, path, args):
    rows = {r['key']: r for r in longtail(dataset)['discovery']}
    done = read_json(path) if path.exists() else {}
    todo = [k for k in keys if k not in done]
    print(f'{dataset} [{key(meta)}]: {len(todo)} to send', flush=True)
    if not todo:
        return done
    image_part, call = client(args)
    expert, prompt = prompts(meta)
    for n, k in enumerate(todo, 1):
        done[k] = call([{'role': 'developer', 'content': expert},
                        {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(ROOT / rows[k]['path'])]}])
        write_json(path, done)
        if n % 25 == 0 or n == len(todo):
            print(f'  {n}/{len(todo)}', flush=True)
    return done


def probe(args):
    p = read_json(PROTOCOL)['datasets'][args.dataset]
    for i, (k, meta) in enumerate(sorted(p['candidates'].items())):
        send(args.dataset, meta, p['probe_keys'], OUT / args.dataset / f'probe_{i}.json', args)


def select(args):
    from pilot_a.common import deny_network
    deny_network()
    import torch
    from pilot_a.run_local import load_clip, text_features, image_features, transforms_for
    p = read_json(PROTOCOL)['datasets'][args.dataset]
    rows = {r['key']: r for r in longtail(args.dataset)['discovery']}
    probe_rows = [rows[k] for k in p['probe_keys']]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scores = {}
    with torch.inference_mode():
        model = load_clip('ViT-L/14', device)
        images = image_features(model, probe_rows, transforms_for(args.dataset), device, 1).to(device)
        for i, (k, meta) in enumerate(sorted(p['candidates'].items())):
            responses = read_json(OUT / args.dataset / f'probe_{i}.json')
            names = []
            for r in probe_rows:
                try:
                    names.append(parse_name(responses[r['key']]['raw_text']))
                except (ValueError, TypeError):
                    names.append(None)
            distinct = sorted({n for n in names if n})
            text = text_features(model, distinct, device)
            sims = images @ text.T
            own = [float(sims[j, distinct.index(n)]) if n else 0.0 for j, n in enumerate(names)]
            top = [n is not None and int(sims[j].argmax()) == distinct.index(n) for j, n in enumerate(names)]
            scores[k] = {'mean_clip_cosine': sum(own) / len(own), 'self_retrieval': sum(top) / len(top),
                         'parse_failures': names.count(None), 'distinct_names': len(distinct), 'count_in_meta_calls': p['counts'][k],
                         'example_names': distinct[:12]}
    winner = max(scores, key=lambda k: (round(scores[k]['mean_clip_cosine'], 6), scores[k]['count_in_meta_calls']))
    result = {'scores': scores, 'winner': winner, 'winner_meta': p['candidates'][winner], 'v1_meta': p['v1_meta'],
              'same_as_v1': winner == p['v1_meta']}
    write_json(OUT / args.dataset / 'selection.json', result)
    print(json.dumps(result, indent=1, ensure_ascii=False))


def main_stage(args):
    sel = read_json(OUT / args.dataset / 'selection.json')
    if sel['same_as_v1']:
        return print('Winner equals the v1 metadata: nothing to send; the method returns the v1 result.')
    keys = [r['key'] for r in longtail(args.dataset)['discovery']]
    send(args.dataset, sel['winner_meta'], keys, OUT / args.dataset / 'responses.json', args)


def import_stage(args):
    responses = read_json(OUT / args.dataset / 'responses.json')
    for scenario in SCENARIOS:
        m = read_json(ROOT / f'outputs/manifests/pilot_c_{args.dataset}_{scenario}.json')
        records, failures = {}, []
        for row in m['discovery']:
            raw = responses[row['key']]['raw_text']
            try:
                name, good = parse_name(raw), True
            except (ValueError, TypeError) as e:
                name, good = None, False
                failures.append({'key': row['key'], 'error': str(e)})
            records[row['key']] = {'guessed_classnames': {'1': name} if good else {}, 'model_main_success': good,
                                   'model_service_success': good, 'model_main_response': raw}
        write_json(OUT / args.dataset / scenario / 'parse_audit.json', {'total': len(records), 'failures': failures})
        if failures:
            sys.exit(f'{len(failures)} parse failures in {scenario}')
        write_json(OUT / args.dataset / scenario / 'records.json', records)
        print(scenario, len(records))


def eval_stage(args):
    from pilot_a.run_local import evaluate
    for scenario in SCENARIOS:
        evaluate(args.dataset, runs=10, records_path=OUT / args.dataset / scenario / 'records.json',
                 tag=f'pilot_c_metasel_{scenario}', manifest_path=ROOT / f'outputs/manifests/pilot_c_{args.dataset}_{scenario}.json')


def report(args):
    md = ['| Bộ | Kịch bản | Metadata v1 | Metadata chọn | FiNDR v1 cACC | Phương pháp cACC | Chênh | ≥ +3 | sACC v1 → mới |',
          '|---|---|---|---|---:|---:|---:|---|---|']
    data, cost = {}, 0.0
    for dataset in ['pets', 'birds']:
        sel_path = OUT / dataset / 'selection.json'
        if not sel_path.exists():
            continue
        sel = read_json(sel_path)
        for f in (OUT / dataset).glob('*.json'):
            if f.name.startswith('probe_') or f.name == 'responses.json':
                cost += sum(r.get('usage', {}).get('cost', 0) for r in read_json(f).values())
        data[dataset] = {'selection': sel, 'scenarios': {}}
        for scenario in SCENARIOS:
            v1 = read_json(ROOT / f'outputs/results/{dataset}/pilot_c_{scenario}/summary.json')['metrics']
            new_path = ROOT / f'outputs/results/{dataset}/pilot_c_metasel_{scenario}/summary.json'
            new = read_json(new_path)['metrics'] if not sel['same_as_v1'] else v1
            diff = new['cACC']['mean'] - v1['cACC']['mean']
            data[dataset]['scenarios'][scenario] = {'v1': v1, 'method': new, 'cACC_gain': diff}
            md.append(f"| {dataset.capitalize()} | `{scenario}` | {sel['v1_meta']} | {sel['winner']} | {v1['cACC']['mean']:.2f} | "
                      f"{new['cACC']['mean']:.2f} | {diff:+.2f} | {'đạt' if diff >= 3 else 'không'} | "
                      f"{v1['sACC']['mean']:.2f} → {new['sACC']['mean']:.2f} |")
    md += ['', f'Chi phí API của phương pháp: {cost:.4f} USD.']
    data['cost_usd'] = cost
    write_json(OUT / 'report.json', data)
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'probe', 'select', 'main', 'import', 'eval', 'report'])
    parser.add_argument('--dataset', choices=['pets', 'birds'])
    parser.add_argument('--retries', type=int, default=12)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    {'plan': plan, 'probe': probe, 'select': select, 'main': main_stage, 'import': import_stage,
     'eval': eval_stage, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

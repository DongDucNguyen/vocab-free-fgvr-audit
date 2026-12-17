"""Gap 3 (16/12/2026): run-to-run variance of the VLM naming step in Pilot A (Birds, Pets).

Every repeat redoes the WHOLE upstream naming pipeline on the frozen Pilot A discovery images:
one meta call (same three images, same prompt) and one call per image, Qwen2.5-VL-72B on OpenRouter,
no temperature override (provider default), exactly as the 06/12 run (`fresh`, here called r1).
Nothing of r1 is reused, so a different metadata answer in a repeat is part of the measured variance.
Evaluation is the unchanged pilot_a.run_local (10 augmentation seeds per repeat, cached features).

Reported: per repeat cACC/sACC (mean of 10 seeds), metadata, vocabulary size; across repeats the mean,
sample SD and range of cACC, and whether each repeat is within 1.5 of Table 1.

Stages: meta, main, import, eval, report. `meta` and `main` need --send and OPENROUTER_API_KEY.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, vocabulary  # noqa: E402
from pilot_a.vlm_boundary import META_FIELDS, parse_json_response, build_main, import_responses  # noqa: E402

TABLE1 = {'birds': 58.8, 'pets': 86.5}


def out_dir(dataset, rep):
    return ROOT / f'outputs/vlm_runs/{dataset}/repeat_{rep}'


def variant(rep):
    return f'repeat_{rep}'


def tag(rep):
    return f'fresh_repeat_{rep}'


def meta(args):
    from scripts.send_vlm_openrouter import image_part, with_retry
    key = os.environ.get('OPENROUTER_API_KEY')
    for dataset in args.datasets:
        for rep in args.reps:
            target = out_dir(dataset, rep)
            pending = ROOT / f'outputs/vlm_pending/{dataset}'
            print(f'{dataset} {rep}: 1 meta request')
            if not args.send or (target / 'meta.json').exists():
                continue
            if not key:
                sys.exit('Set OPENROUTER_API_KEY in the environment first; it is never stored in files.')
            images, job = read_json(pending / 'local_image_map.json'), read_json(pending / 'meta_job.json')
            content = [image_part(ROOT / images[i]['path']) for i in job['image_ids']] + [{'type': 'text', 'text': job['prompt']}]
            response = with_retry([{'role': 'user', 'content': content}], key, args)
            write_json(target / 'meta_response.json', response)
            parsed = parse_json_response(response['raw_text'])
            if not isinstance(parsed, dict) or set(parsed) != set(META_FIELDS):
                sys.exit(f'Unexpected meta fields: {response["raw_text"][:300]}')
            write_json(target / 'meta.json', parsed)
            build_main(dataset, target / 'meta.json', variant(rep))
            print('  ', parsed)


def main_stage(args):
    for dataset in args.datasets:
        for rep in args.reps:
            command = [sys.executable, 'scripts/send_vlm_openrouter.py', 'main', '--dataset', dataset,
                       '--variant', variant(rep), '--retries', str(args.retries), '--timeout', str(args.timeout)]
            if args.send:
                command.append('--send')
            subprocess.run(command, cwd=ROOT, check=True)


def import_stage(args):
    for dataset in args.datasets:
        for rep in args.reps:
            import_responses(dataset, out_dir(dataset, rep) / 'responses.json', tag(rep))


def eval_stage(args):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    for dataset in args.datasets:
        for rep in args.reps:
            log = ROOT / f'outputs/logs/{dataset}_{tag(rep)}.log'
            with log.open('w', encoding='utf8') as f:
                subprocess.run([sys.executable, '-u', '-m', 'pilot_a.run_local', '--dataset', dataset, '--runs', '10',
                                '--batch-size', '64', '--records', f'outputs/imported/{dataset}/{tag(rep)}/records.json',
                                '--tag', tag(rep)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, env=env)
            s = read_json(ROOT / f'outputs/results/{dataset}/{tag(rep)}/summary.json')['metrics']
            print(dataset, rep, round(s['cACC']['mean'], 2), round(s['sACC']['mean'], 2))


def report(args):
    import numpy as np
    data, md = {}, ['| Bộ | Lượt | Metadata (category / unit) | Số tên | cACC | sACC | Lệch Table 1 | Chi phí USD |',
                    '|---|---|---|---:|---:|---:|---:|---:|']
    for dataset in ['birds', 'pets']:
        runs = [('r1', ROOT / f'outputs/vlm_runs/{dataset}', 'fresh')] + \
               [(rep, out_dir(dataset, rep), tag(rep)) for rep in ['r2', 'r3', 'r4', 'r5']]
        rows = []
        for rep, folder, t in runs:
            summary = ROOT / f'outputs/results/{dataset}/{t}/summary.json'
            if not summary.exists():
                continue
            s, m = read_json(summary), read_json(folder / 'meta.json')
            responses = read_json(folder / 'responses.json')
            cost = sum(v.get('usage', {}).get('cost', 0) for v in responses.values()) + \
                read_json(folder / 'meta_response.json').get('usage', {}).get('cost', 0)
            names = len(vocabulary(read_json(ROOT / f'outputs/imported/{dataset}/{t}/records.json')))
            row = {'rep': rep, 'meta': f"{m['category_singular']} / {m['unit_singular']}", 'names': names,
                   'cACC': s['metrics']['cACC']['mean'], 'cACC_seed_sd': s['metrics']['cACC']['std_sample'],
                   'sACC': s['metrics']['sACC']['mean'], 'cost_usd': cost}
            rows.append(row)
            md.append(f"| {dataset} | {rep} | {row['meta']} | {names} | {row['cACC']:.2f} | {row['sACC']:.2f} | "
                      f"{row['cACC'] - TABLE1[dataset]:+.2f} | {cost:.3f} |")
        if len(rows) >= 2:
            c = [r['cACC'] for r in rows]
            agg = {'n': len(c), 'cACC_mean': float(np.mean(c)), 'cACC_sd_between_runs': float(np.std(c, ddof=1)),
                   'cACC_min': min(c), 'cACC_max': max(c), 'sACC_mean': float(np.mean([r['sACC'] for r in rows])),
                   'sACC_sd_between_runs': float(np.std([r['sACC'] for r in rows], ddof=1)),
                   'runs_within_1_5_of_table1': sum(abs(x - TABLE1[dataset]) <= 1.5 for x in c),
                   'distinct_meta': sorted({r['meta'] for r in rows})}
            md.append(f"| **{dataset}** | **{len(c)} lượt** | {len(agg['distinct_meta'])} kiểu metadata | | "
                      f"**{agg['cACC_mean']:.2f} ± {agg['cACC_sd_between_runs']:.2f}** | {agg['sACC_mean']:.2f} ± {agg['sACC_sd_between_runs']:.2f} | "
                      f"{agg['runs_within_1_5_of_table1']}/{len(c)} lượt trong ±1,5 | |")
            data[dataset] = {'runs': rows, 'aggregate': agg}
    write_json(ROOT / 'outputs/results/vlm_repeats_report.json', data)
    (ROOT / 'outputs/results/vlm_repeats_tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['meta', 'main', 'import', 'eval', 'report'])
    parser.add_argument('--datasets', nargs='+', choices=['birds', 'pets'], default=['birds', 'pets'])
    parser.add_argument('--reps', nargs='+', choices=['r2', 'r3', 'r4', 'r5'], default=['r2', 'r3'])
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--retries', type=int, default=40)
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    {'meta': meta, 'main': main_stage, 'import': import_stage, 'eval': eval_stage, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

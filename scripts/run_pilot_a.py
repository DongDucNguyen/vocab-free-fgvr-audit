"""Re-runnable local workflow. Downloads and API execution are separate."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(name, arguments):
    path = ROOT / 'outputs/logs' / f'{name}.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Running {name}; log: {path}', flush=True)
    with path.open('w', encoding='utf8') as log:
        subprocess.run([sys.executable, '-u', *arguments], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--remaining', action='store_true', help='Skip Pets replay; run reference parity and Birds stages')
    args = parser.parse_args()
    if not args.remaining:
        run('prepare', ['-m', 'pilot_a.prepare', '--dataset', 'all'])
        run('pets', ['-m', 'pilot_a.run_local', '--dataset', 'pets', '--runs', '10', '--batch-size', '64'])
    run('reference_parity', ['scripts/check_reference_parity.py'])
    run('birds_holdout', ['-m', 'pilot_a.run_local', '--dataset', 'birds', '--runs', '10', '--batch-size', '64',
                          '--manifest', 'outputs/manifests/birds_published_holdout.json', '--tag', 'published_holdout'])
    run('birds_clean_features', ['-m', 'pilot_a.run_local', '--dataset', 'birds', '--runs', '10', '--batch-size', '64', '--prepare-only'])
    for dataset in ['birds', 'pets']:
        run(dataset + '_vlm_plan', ['-m', 'pilot_a.vlm_boundary', 'plan', '--dataset', dataset])
    run('artifact_verification', ['scripts/finalize_report.py'])
    print('All local stages finished. VLM API remains deferred.', flush=True)

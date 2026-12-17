"""Execute registered validation search then frozen test evaluation, local only."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
logs=ROOT/'outputs/improvement/pets_v1/logs'
logs.mkdir(parents=True,exist_ok=True)
for stage in ['prepare','select','test']:
    print(f'Running {stage}; log {logs/stage}',flush=True)
    with (logs/f'{stage}.log').open('w',encoding='utf8') as log:
        subprocess.run([sys.executable,'-u','-m','pilot_a.improve',stage],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

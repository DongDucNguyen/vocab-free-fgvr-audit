import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream' / 'FiNDR'
COMMIT = '93ca20b70fdee7430d3ddada6544ce359b6ed8d3'
DATASETS = {'birds': ('bird200', 'birds_qwen.json', 'BIRD_STATS', 200),
            'pets': ('pet37', 'pets_qwen.json', 'PET_STATS', 37)}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def published_path(dataset):
    folder, name, *_ = DATASETS[dataset]
    return UPSTREAM / 'data' / 'guessed_classnames' / folder / name


def class_names(dataset):
    # Read literal constants without importing upstream's heavyweight package.
    import ast
    tree = ast.parse((UPSTREAM / 'data' / 'data_stats.py').read_text(encoding='utf8'))
    target = DATASETS[dataset][2]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == target for n in node.targets):
            return ast.literal_eval(node.value)['class_names']
    raise ValueError(target)


def top1(record):
    if record.get('model_main_success') is not True or record.get('model_service_success') is not True:
        return None
    guesses = record.get('guessed_classnames', {})
    for key in ['0', '1', 'a']:
        if key in guesses:
            name = guesses[key]
            if not isinstance(name, str) or not name.strip():
                raise ValueError('Invalid class name')
            for char in ['*', '_', "'", '"']:
                name = name.replace(char, '')
            return name
    raise ValueError(f'Unsupported name keys: {list(guesses)}')


def vocabulary(records):
    # Deterministic order replaces upstream list(set(...)); no lowercasing/merging.
    return sorted({n for r in records.values() if (n := top1(r)) is not None})


def deny_network():
    """Fail closed: inference/evaluation cannot open a network connection."""
    import os
    import socket
    os.environ['HF_HOME'] = str(ROOT / 'cache/huggingface')
    os.environ['TRANSFORMERS_CACHE'] = str(ROOT / 'cache/huggingface/transformers')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    def denied(*args, **kwargs):
        raise RuntimeError('Network disabled in local Pilot A. Download assets separately.')
    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.create_connection = denied

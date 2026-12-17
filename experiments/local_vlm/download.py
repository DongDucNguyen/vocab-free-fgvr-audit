"""Download pinned, checksum-verified assets for the two local VLM trials."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import zipfile
import shutil
import threading

import requests

BASE = Path(__file__).resolve().parent
REV = '3885219b6810b007914f3a7950a8d1b469d598a5'
REPO = 'unsloth/Qwen3.5-9B-GGUF'
TAG = 'b10000'
FILES = [
    ('qwen35_9b_q4/models/Qwen3.5-9B-Q4_K_M.gguf', '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'),
    ('qwen35_9b_q8/models/Qwen3.5-9B-Q8_0.gguf', '809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4'),
    ('shared/mmproj-F16.gguf', 'f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f'),
    ('shared/llama-b10000-bin-win-cuda-13.3-x64.zip', '52612eb890cac41d4bdf35e56b82a45467af74986aff9a5b118f0c63b921ce59'),
    ('shared/cudart-llama-bin-win-cuda-13.3-x64.zip', '1462a050eb4c684921ba51dcc4cc488a036674c3e73e9945ee705b854808d03e'),
]
SIZES = [5680522464, 9527502048, 918166080, 145609300, 390970417]
EXTRACT_LOCK = threading.Lock()


def ranged_download(url, path, size, workers=8):
    """Resume a verified-length prefix and fetch disjoint byte ranges."""
    part = path.with_suffix(path.suffix + '.part')
    offset = part.stat().st_size if part.exists() else 0
    if offset == size:
        return part
    chunk_dir = path.parent / (path.name + '.chunks')
    chunk_dir.mkdir(exist_ok=True)
    ranges = [(start, min(start + 32*1024*1024, size)-1) for start in range(offset, size, 32*1024*1024)]
    def fetch(bounds):
        start, end = bounds
        chunk = chunk_dir / f'{start}-{end}'
        if chunk.exists() and chunk.stat().st_size == end-start+1:
            return chunk
        for attempt in range(5):
            try:
                with requests.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True,
                                  timeout=(30,120)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                        raise ValueError(f'Server did not honor byte range: {response.status_code} {response.headers.get("Content-Range")}')
                    with chunk.open('wb') as out:
                        for block in response.iter_content(1024*1024):
                            out.write(block)
                if chunk.stat().st_size != end-start+1:
                    raise ValueError('Incomplete chunk')
                return chunk
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2)
    last = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, pair) for pair in ranges]
        for future in concurrent.futures.as_completed(futures):
            future.result()
            if time.monotonic()-last > 20:
                done = offset + sum(p.stat().st_size for p in chunk_dir.iterdir() if p.is_file())
                print(f'{path.name}: {done/1e9:.2f}/{size/1e9:.2f} GB', flush=True)
                last = time.monotonic()
    with part.open('ab') as out:
        for start, end in ranges:
            chunk = chunk_dir / f'{start}-{end}'
            with chunk.open('rb') as source:
                shutil.copyfileobj(source,out,8*1024*1024)
    # Keep chunks until final checksum passes, then remove only these owned files.
    return part


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download(item):
    relative, expected = item
    path = BASE / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    url = (f'https://huggingface.co/{REPO}/resolve/{REV}/{path.name}?download=true'
           if path.suffix == '.gguf' else
           f'https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{path.name}')
    if not path.exists():
        part = ranged_download(url, path, SIZES[FILES.index(item)])
        if digest(part) != expected:
            raise ValueError(f'Checksum mismatch: {part}')
        part.replace(path)
    if digest(path) != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    print(f'Verified {path.name}', flush=True)
    chunks = path.parent / (path.name + '.chunks')
    if chunks.is_dir():
        for chunk in chunks.iterdir():
            if chunk.is_file() and all(x.isdigit() for x in chunk.name.split('-')):
                chunk.unlink()
        chunks.rmdir()
    if path.suffix == '.zip':
        destination = BASE / 'shared/runtime'
        destination.mkdir(exist_ok=True)
        with EXTRACT_LOCK, zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Archive path escapes runtime directory')
            archive.extractall(destination)
    return {'path': relative, 'url': url, 'sha256': expected, 'bytes': path.stat().st_size}


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        result = list(pool.map(download, FILES))
    (BASE / 'assets.json').write_text(json.dumps({'repository': REPO, 'revision': REV,
        'runtime_tag': TAG, 'files': result}, indent=2), encoding='utf8')

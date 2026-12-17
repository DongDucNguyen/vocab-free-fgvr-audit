"""Download public research assets only; never calls an inference API."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path
import shutil
import tarfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
SOURCES = {
    'birds': ('https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1', 'CUB_200_2011.tgz', '97eceeb196236b17998738112f37df78'),
    'pets_images': ('https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz', 'pets_images.tar.gz', '5c4f3ee8e5d25df40f4fd59a7f44e54c'),
    'pets_annotations': ('https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz', 'pets_annotations.tar.gz', '95a8c909bbe2e81eed6a22bccdf3f68f'),
    'paper': ('https://arxiv.org/pdf/2512.18897v1', 'FiNDR_arxiv_v1.pdf', None),
    # Pilot B. Flowers: official Oxford files, MD5s from upstream FiNDR data/flower102.py.
    'flowers_images': ('https://thor.robots.ox.ac.uk/flowers/102/102flowers.tgz', '102flowers.tgz', '52808999861908f626f3c1f4e79d11fa'),
    'flowers_labels': ('https://thor.robots.ox.ac.uk/flowers/102/imagelabels.mat', 'flowers_imagelabels.mat', 'e0620be6f572b9609742df49c70aed4d'),
    'flowers_setid': ('https://thor.robots.ox.ac.uk/flowers/102/setid.mat', 'flowers_setid.mat', 'a5357ecc9cb78c4bef273ce3793fc85c'),
    # Cars: ai.stanford.edu is gone (404), so use the FiNDR authors' link from upstream README.
    # No official checksum exists; the MD5 is pinned from the first download (22/11/2026).
    'cars': ('https://mbzuaiac-my.sharepoint.com/:u:/g/personal/dmitry_demidov_mbzuai_ac_ae/IQAolhbGZpdZRpr2DG8J5nZQAWfgHWB-S2pASn1K-cvjKHY?download=1',
             'cars_196.zip', 'a92b1ae2a79bf401374539928984e5a0'),
}
TARGETS = {'birds': 'birds', 'pets_images': 'pets', 'pets_annotations': 'pets', 'flowers_images': 'flowers',
           'flowers_labels': 'flowers', 'flowers_setid': 'flowers', 'cars': 'cars'}
GROUPS = {'data': ['birds', 'pets_images', 'pets_annotations'], 'paper': ['paper'],
          'pilot_b': ['flowers_images', 'flowers_labels', 'flowers_setid', 'cars']}
MIRRORS = {
    'birds': 'https://huggingface.co/datasets/XiN0919/FGVC/resolve/main/CUB_200_2011.tgz',
    'pets_images': 'https://huggingface.co/datasets/choisw0823/datasets/resolve/main/oxford_pets/images.tar.gz',
}
USE_MIRROR = False


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(name):
    url, filename, md5 = SOURCES[name]
    official_url = url
    if USE_MIRROR:
        url = MIRRORS.get(name, url)
    dest = ASSETS / filename
    ASSETS.mkdir(parents=True, exist_ok=True)
    already_valid = dest.exists() and (md5 is None or digest(dest, 'md5') == md5)
    old_report_path = ASSETS / f'{name}.provenance.json'
    if already_valid and old_report_path.exists():
        url = json.loads(old_report_path.read_text(encoding='utf8'))['source']
    if not already_valid:
        for attempt in range(3):
            try:
                print(f'Downloading {name} from {url}', flush=True)
                partial = dest.with_suffix(dest.suffix + '.part')
                # Cookie jar: SharePoint share links set an access cookie on the first redirect.
                jar = ASSETS / f'.{name}.cookies'
                subprocess.run(['curl.exe', '-L', '--fail', '--retry', '2', '--connect-timeout', '30',
                                '--max-time', '3600', '--silent', '--show-error', '-c', str(jar), '-b', str(jar),
                                url, '-o', str(partial)], check=True)
                jar.unlink(missing_ok=True)
                if md5 and digest(partial, 'md5') != md5:
                    raise ValueError(f'MD5 mismatch: {name}')
                partial.replace(dest)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
    report = {'source': url, 'official_source': official_url, 'file': str(dest.relative_to(ROOT)), 'bytes': dest.stat().st_size, 'sha256': digest(dest), 'md5': digest(dest, 'md5')}
    (ASSETS / f'{name}.provenance.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if name != 'paper':
        target = ROOT / 'datasets' / TARGETS[name]
        marker = target / f'.{name}.extracted'
        if not marker.exists():
            target.mkdir(parents=True, exist_ok=True)
            if dest.suffix == '.mat':
                shutil.copyfile(dest, target / dest.name.removeprefix('flowers_'))
            elif dest.suffix == '.zip':
                with zipfile.ZipFile(dest) as zf:
                    members = [m for m in zf.infolist() if not Path(m.filename).name.startswith('._')
                               and '__MACOSX' not in m.filename]
                    base = target.resolve()
                    for m in members:  # refuse absolute paths and ../ traversal
                        out = (target / m.filename).resolve()
                        if base not in out.parents and out != base:
                            raise ValueError(f'Unsafe zip member: {m.filename}')
                    zf.extractall(target, members=members)
            else:
                with tarfile.open(dest) as tf:
                    # Ignore OSX metadata; use Python's traversal/link-safe data filter.
                    members = [m for m in tf.getmembers() if not Path(m.name).name.startswith('._')]
                    tf.extractall(target, members=members, filter='data')
            marker.write_text(report['sha256'], encoding='utf8')
    print(f'Ready: {name}', flush=True)
    return report


def models():
    os.environ['HF_HOME'] = str(ROOT / 'cache' / 'huggingface')
    import clip
    from huggingface_hub import snapshot_download
    target = ROOT / 'assets' / 'models'
    target.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in ['ViT-B/16', 'ViT-L/14']:
        url = clip.clip._MODELS[name]
        path = target / url.rsplit('/', 1)[-1]
        expected = url.split('/')[-2]
        if not path.exists() or digest(path) != expected:
            subprocess.run(['curl.exe', '-L', '--fail', '--retry', '2', '--silent', '--show-error',
                            '--max-time', '1800', url, '-o', str(path.with_suffix('.part'))], check=True)
            if digest(path.with_suffix('.part')) != expected:
                raise ValueError(f'CLIP SHA256 mismatch: {name}')
            path.with_suffix('.part').replace(path)
        report[name] = {'file': path.name, 'sha256': digest(path), 'url': clip.clip._MODELS[name]}
        print(f'Ready: {name}', flush=True)
    path = snapshot_download('sentence-transformers/all-mpnet-base-v2', revision='e8c3b32edf5434bc2275fc9bab85f82640a19130', local_dir=target / 'all-mpnet-base-v2',
                             ignore_patterns=['onnx/*', 'openvino/*', '*.h5', '*.ot', '*.msgpack'])
    report['all-mpnet-base-v2'] = {str(p.relative_to(path)): digest(p) for p in Path(path).rglob('*') if p.is_file() and '.cache' not in p.parts}
    (target / 'provenance.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=['data', 'paper', 'models', 'pilot_b'], required=True)
    parser.add_argument('--mirror', action='store_true', help='Use a byte-identical mirror, verified against official MD5')
    args = parser.parse_args()
    USE_MIRROR = args.mirror
    if args.only == 'models':
        models()
    else:
        keys = GROUPS[args.only]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(download, keys):
                print(json.dumps(result), flush=True)

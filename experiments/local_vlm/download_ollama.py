"""Fetch the official signed Windows distribution, without running an installer."""
import json
import zipfile
from download import BASE, ranged_download, digest

URL = 'https://github.com/ollama/ollama/releases/download/v0.40.16/ollama-windows-amd64.zip'
SHA = '50fcf5ad54277f2fa5d173ebfc93bcb017adbc0c9ef2314daabc96ca9e6aa64e'
SIZE = 1618244995

if __name__ == '__main__':
    path = BASE / 'shared/ollama-windows-amd64.zip'
    if not path.exists():
        part = ranged_download(URL, path, SIZE, workers=24)
        if digest(part) != SHA:
            raise ValueError('Ollama archive checksum mismatch')
        part.replace(path)
    if digest(path) != SHA:
        raise ValueError('Ollama archive checksum mismatch')
    destination = BASE / 'shared/ollama'
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive path')
        archive.extractall(destination)
    (BASE / 'ollama_assets.json').write_text(json.dumps({'version':'0.40.16','url':URL,
        'sha256':SHA,'bytes':SIZE},indent=2),encoding='utf8')
    print('Ollama extracted; verify Authenticode signatures before execution.',flush=True)

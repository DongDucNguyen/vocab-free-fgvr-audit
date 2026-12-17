"""Pilot B week 3: does the conclusion depend on the sentence-embedding model used by sACC?

Re-scores the saved predictions of CLIP / FiNDR / E-FineR / FineR (Flowers, Cars; correct Cars
labels) with four text encoders, all local, no network/API:
  mpnet   sentence-transformers/all-mpnet-base-v2 (the paper's sACC model)
  minilm  sentence-transformers/all-MiniLM-L6-v2
  e5      intfloat/multilingual-e5-base ("query: " prefix, as its model card asks for symmetric tasks)
  clipL14 CLIP ViT-L/14 text tower (a non-SBERT, vision-language text space)
For each: single-name sACC and multi-name sACC (synonym list v2), and the paired bootstrap of
the gaps CLIP - FiNDR and FiNDR - E-FineR (1000 reps, same resampled indices for every encoder).

Outputs: outputs/pilot_b/week3/sbert_sensitivity.json and sbert_sensitivity.md
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, deny_network  # noqa: E402
from pilot_b.replay import Scorer  # noqa: E402

B = 1000
SEED = 20261124
OUT = ROOT / 'outputs/pilot_b/week3'
METHODS = ['CLIP', 'FiNDR', 'E-FineR', 'FineR']
GAPS = [('CLIP', 'FiNDR'), ('FiNDR', 'E-FineR')]


def load_week3():
    import importlib.util
    spec = importlib.util.spec_from_file_location('w3', ROOT / 'scripts/pilot_b_week3_analysis.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Prefixed:
    def __init__(self, model, prefix):
        self.model, self.prefix = model, prefix

    def encode(self, texts, **kw):
        return self.model.encode([self.prefix + t for t in texts], **kw)


class ClipText:
    def __init__(self, device):
        from pilot_a.run_local import load_clip
        self.model, self.device = load_clip('ViT-L/14', device), device

    def encode(self, texts, **kw):
        import clip
        import torch
        import torch.nn.functional as F
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), 256):
                tokens = clip.tokenize(list(texts[i:i + 256]), truncate=True).to(self.device)
                out.append(F.normalize(self.model.encode_text(tokens).float(), dim=1).cpu())
        return torch.cat(out).numpy()


def encoders(device):
    from sentence_transformers import SentenceTransformer
    hub = Path.home() / '.cache/huggingface/hub'
    snap = lambda repo: next((hub / f'models--{repo.replace("/", "--")}' / 'snapshots').iterdir())
    yield 'mpnet', SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    yield 'minilm', SentenceTransformer(str(snap('sentence-transformers/all-MiniLM-L6-v2')), device=device, local_files_only=True)
    yield 'e5', Prefixed(SentenceTransformer(str(snap('intfloat/multilingual-e5-base')), device=device, local_files_only=True), 'query: ')
    yield 'clipL14', ClipText(device)


def main():
    deny_network()
    import numpy as np
    w3 = load_week3()
    device = 'cuda'
    result = {'bootstrap_reps': B, 'seed': SEED, 'synonyms': 'v2', 'api_calls': 0, 'datasets': {}}
    md = []
    data = {}
    for name, enc in encoders(device):
        for dataset in ['flowers', 'cars']:
            gt = read_json(ROOT / f'outputs/manifests/{dataset}_published.json')['class_names']
            scorer = Scorer(dataset, gt, enc, versions=('v2',))
            for m, (vocab, files) in w3.sources(dataset).items():
                values, labels = w3.per_image(dataset, scorer, vocab, files)
                data[(name, dataset, m)] = values[:, :2]  # single, multi
            data[(name, dataset, 'n')] = len(labels)
        del enc
    names = ['mpnet', 'minilm', 'e5', 'clipL14']
    for dataset in ['flowers', 'cars']:
        n = data[('mpnet', dataset, 'n')]
        idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
        ci = lambda v: {'mean': 100 * float(v.mean()), 'ci95': [100 * float(np.percentile(v[idx].mean(1), q)) for q in (2.5, 97.5)]}
        info = {}
        for e in names:
            info[e] = {'metrics': {m: {'sACC': 100 * float(data[(e, dataset, m)][:, 0].mean()),
                                       'sACC_multi': 100 * float(data[(e, dataset, m)][:, 1].mean())} for m in METHODS},
                       'gaps': {}}
            for a, b in GAPS:
                da, db = data[(e, dataset, a)], data[(e, dataset, b)]
                info[e]['gaps'][f'{a} - {b}'] = {'single': ci(da[:, 0] - db[:, 0]), 'multi': ci(da[:, 1] - db[:, 1]),
                                                 'single_minus_multi': ci((da[:, 0] - db[:, 0]) - (da[:, 1] - db[:, 1]))}
            order = sorted(METHODS, key=lambda m: -info[e]['metrics'][m]['sACC_multi'])
            info[e]['ranking_multi'] = order
            info[e]['ranking_single'] = sorted(METHODS, key=lambda m: -info[e]['metrics'][m]['sACC'])
        result['datasets'][dataset] = info
        md.append(f'### {dataset.capitalize()} (sACC đơn tên → đa tên v2{"; nhãn Cars đúng" if dataset == "cars" else ""})\n')
        md.append('| Mô hình nhúng | ' + ' | '.join(METHODS) + ' | CLIP − FiNDR (đơn → đa) | FiNDR − E-FineR (đơn → đa) | Thứ hạng đa tên |')
        md.append('|---|' + '---:|' * (len(METHODS) + 2) + '---|')
        for e in names:
            g = info[e]['gaps']
            fmt = lambda x: f'{x["mean"]:.1f} [{x["ci95"][0]:.1f}; {x["ci95"][1]:.1f}]'
            md.append(f'| {e} | ' + ' | '.join(f'{info[e]["metrics"][m]["sACC"]:.1f} → {info[e]["metrics"][m]["sACC_multi"]:.1f}' for m in METHODS)
                      + f' | {fmt(g["CLIP - FiNDR"]["single"])} → {fmt(g["CLIP - FiNDR"]["multi"])}'
                      + f' | {fmt(g["FiNDR - E-FineR"]["single"])} → {fmt(g["FiNDR - E-FineR"]["multi"])}'
                      + f' | {" > ".join(info[e]["ranking_multi"])} |')
        md.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'sbert_sensitivity.json', result)
    (OUT / 'sbert_sensitivity.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

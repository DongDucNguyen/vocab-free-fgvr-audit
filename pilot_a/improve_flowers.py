"""Supervised classifier improvement on Flowers-102 (16/12/2026), completing the 5-dataset appendix table.

Same recipe as pilot_a/improve_v4x.py (Dogs, Cars), reused unchanged by import; only the inputs differ:
  manifest = outputs/manifests/flowers_published.json (Pilot B: the authors' 306 discovery images, official test 6,149),
  names = the authors' published Qwen answers (upstream flower102/flowers_qwen.json), as Pilot B (cACC 80.51).
Validation: 10 images/class from official train + val (20/class), excluding discovery and byte-identical copies.
B/16 TTA views are computed here (seeds 1-10, CLIP mean/std as upstream). Protocol: configs/improve_flowers.json.
Stages: prepare, select, test.
"""
import argparse
import sys

from .common import ROOT, read_json, sha256, UPSTREAM
from . import improve_v4x as base

PROTOCOL = ROOT / 'configs/improve_flowers.json'


class FlowersCtx(base.Ctx):
    def __init__(self):
        self.dataset = 'flowers'
        self.out = ROOT / 'outputs/improvement/flowers_v1'
        self.inputs = {'manifest': ROOT / 'outputs/manifests/flowers_published.json',
                       'records': UPSTREAM / 'data/guessed_classnames/flower102/flowers_qwen.json',
                       'views': ROOT / 'outputs/improvement/flowers_v1/features'}

    def stamp(self):
        s = super().stamp()
        s.update(flowers_implementation_sha256=sha256(__file__), protocol_sha256=sha256(PROTOCOL))
        return s


def flowers_train_rows(dataset):
    from scipy.io import loadmat
    labels = loadmat(ROOT / 'datasets/flowers/imagelabels.mat', squeeze_me=True)['labels']
    setid = loadmat(ROOT / 'datasets/flowers/setid.mat', squeeze_me=True)
    ids = sorted(int(i) for i in list(setid['trnid']) + list(setid['valid']))
    return [{'id': f'image_{i:05d}', 'path': f'datasets/flowers/jpg/image_{i:05d}.jpg', 'label': int(labels[i - 1]) - 1,
             'split': 'trainval'} for i in ids]


def views(ctx):
    import torch
    from .run_local import load_clip, augmented_features, cache_tensor
    base.setup(ctx)
    manifest = read_json(ctx.inputs['manifest'])
    with torch.inference_mode():
        model = load_clip('ViT-B/16', 'cuda')
        for seed in read_json(PROTOCOL)['augmentation_seeds']:
            cache_tensor(ctx.out / 'features' / f'discovery_B16_views_seed{seed}.pt',
                         lambda: augmented_features(model, manifest['discovery'], 'flowers', 'cuda', 32, seed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'select', 'test'])
    args = parser.parse_args()
    base.PROTOCOL = PROTOCOL
    base.TABLE1['flowers'] = 79.8
    base.train_rows = flowers_train_rows
    ctx = FlowersCtx()
    if args.stage == 'prepare':
        views(ctx)
    {'prepare': base.prepare, 'select': base.select, 'test': base.test}[args.stage](ctx)

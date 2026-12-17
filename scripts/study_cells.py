"""Registry of every scored cell of the project, and a cache of what post-hoc classifiers need (17/12/2026).

A cell = one discovery set + one set of LMM names + one test set. For each cell and augmentation seed the cache
holds the FiNDR v1 classifier, the v3 prototypes (with and without the v2 LLM merge) and the test features, so
that every post-hoc method (v3, v4, v5, baselines, new rules) is scored on identical inputs.

Groups
  dev_c      : the 8 Pilot C development cells (Pets, Birds, Pl@ntNet, Viet Medi)
  v4_conf    : v4's first confirmation (Flowers, Pl@ntNet set 2)
  v4x        : v4's second confirmation (Cars, Dogs long-tail) and the balanced Cars/Dogs cells
  v5_conf    : v5's confirmation (FGVC-Aircraft, Food-101) and Dogs with new names
  balanced   : Table-1 setting (3 discovery images per class) with fresh or published names
  v6_conf    : v6's fresh confirmation (Viet Medi set 2, DTD); scripts/pilot_c_v6.py
  lmm_repeat : new complete LMM naming runs of seen cells (Aircraft, Food-101 x2, Dogs x1)

Usage:  python scripts/study_cells.py cache [--backbone B16|L14] [--cells substring ...]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, vocabulary, UPSTREAM  # noqa: E402

CACHE = ROOT / 'outputs/study/cache'


def _feat(dirpath):
    return {'votes': dirpath / 'discovery_L14.pt', 'test': dirpath / 'test_B16.pt',
            'views': lambda seed, d=dirpath: d / f'discovery_B16_views_seed{seed}.pt', 'feature_dir': dirpath}


def _published(dataset, manifest):
    folder = {'pets': 'pet37/pets_qwen.json', 'flowers': 'flower102/flowers_qwen.json',
              'cars': 'car196/cars_qwen.json', 'dogs': 'dog120/dogs_qwen.json'}[dataset]
    return UPSTREAM / 'data/guessed_classnames' / folder


def registry():
    import scripts.pilot_c_v4 as v4
    import scripts.pilot_v4x as vx
    import scripts.pilot_c_v5 as v5
    cells = {}

    def add(name, group, dataset, paths, merge, records_filter=False):
        cells[name] = dict(paths, group=group, dataset=dataset, merge=merge, records_filter=records_filter)
        cells[name].setdefault('feature_dir', Path(paths['test']).parent)

    for d in v4.DEV_CELLS:
        for s in v4.DEV_CELLS[d]:
            add(f'{d}/{s}', 'dev_c', d, v4.v1_paths(d, s), v4.V2_OUT / d / 'merge_call.json')
    for d in v4.FRESH:
        for s in v4.SCENARIOS:
            add(f'{d}/{s}', 'v4_conf', 'plantnet' if d == 'plantnet2' else d, v4.fresh_paths(d, s), v4.OUT / d / 'merge_call.json')
    for c in vx.CELLS:
        d, s, src = vx.CELLS[c]
        group = 'v4x' if s != 'b3' else 'balanced'
        add(c if s != 'b3' else c.replace('b3_', 'balanced_'), group, d, vx.paths(c), vx.merge_path(c))
    for c in v5.CELLS:
        add(c, 'v5_conf', v5.CELLS[c][0], v5.paths(c), v5.run_dir(v5.CELLS[c][2]) / 'merge_call.json')
    # Table-1 setting, balanced 3 per class
    for d, runs in [('birds', ['fresh', 'fresh_repeat_r2', 'fresh_repeat_r3']), ('pets', ['fresh', 'fresh_repeat_r2', 'fresh_repeat_r3'])]:
        for r in runs:
            sig = read_json(ROOT / f'outputs/results/{d}/{r}/summary.json')['features_signature']
            tag = {'fresh': 'run1', 'fresh_repeat_r2': 'run2', 'fresh_repeat_r3': 'run3'}[r]
            add(f'{d}/balanced_fresh_{tag}', 'balanced', d,
                dict(manifest=ROOT / f'outputs/manifests/{d}.json', records=ROOT / f'outputs/imported/{d}/{r}/records.json',
                     **_feat(ROOT / f'outputs/features/{d}/{sig}')), None)
    sig = read_json(ROOT / 'outputs/results/pets/published/summary.json')['features_signature']
    add('pets/balanced_published', 'balanced', 'pets',
        dict(manifest=ROOT / 'outputs/manifests/pets.json', records=_published('pets', None),
             **_feat(ROOT / f'outputs/features/pets/{sig}')), None, records_filter=True)
    flowers_dir = next((ROOT / 'outputs/features/pilot_b/flowers').iterdir())
    add('flowers/balanced_published', 'balanced', 'flowers',
        dict(manifest=ROOT / 'outputs/manifests/flowers_published.json', records=_published('flowers', None),
             **_feat(flowers_dir)), None, records_filter=True)
    # v6 (scripts/pilot_c_v6.py): one text-only merge call for the balanced cells above that had none
    import scripts.pilot_c_v6 as v6
    for key, name in [('birds_b3_run1', 'birds/balanced_fresh_run1'), ('birds_b3_run2', 'birds/balanced_fresh_run2'),
                      ('birds_b3_run3', 'birds/balanced_fresh_run3'), ('pets_b3_run1', 'pets/balanced_fresh_run1'),
                      ('pets_b3_run2', 'pets/balanced_fresh_run2'), ('pets_b3_run3', 'pets/balanced_fresh_run3'),
                      ('pets_b3_published', 'pets/balanced_published'), ('flowers_b3_published', 'flowers/balanced_published')]:
        cells[name]['merge'] = v6.OUT / 'merge' / key / 'merge_call.json'
    # v6 cells: fresh confirmation, LMM re-runs, first fresh Cars/Flowers names in the Table-1 setting
    for c, (d, s, run) in v6.CELLS.items():
        if d in v6.FRESH:
            name, group = f'{d}/{s}', 'v6_conf'
        elif s == 'b3':
            name, group = f'{d}/balanced_fresh_run1', 'balanced'
        else:
            name, group = c, 'lmm_repeat'
        add(name, group, d, v6.cell_paths(c), v6.OUT / 'merge' / run / 'merge_call.json')
    return cells


def load_records(cell):
    records = read_json(cell['records'])
    if cell['records_filter']:
        keys = {r['key'] for r in read_json(cell['manifest'])['discovery']}
        records = {k: v for k, v in records.items() if k in keys}
    return records


def cache(args):
    import torch
    from pilot_a.run_local import text_features, combine
    from scripts.pilot_c_v2 import Groups, lexical, apply_llm, canonical_map, models
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = 'cuda'
    m = models(dev)
    out = CACHE / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    for name, cell in registry().items():
        if args.cells and not any(s in name for s in args.cells):
            continue
        target = out / (name.replace('/', '__') + '.pt')
        if target.exists():
            continue
        if not Path(cell['records']).exists() or (cell['merge'] and not Path(cell['merge']).exists()):
            print(name, 'records or merge call not ready'); continue
        test_path = cell['test'] if args.backbone == 'B16' else cell['feature_dir'] / 'test_L14_study.pt'
        if not Path(test_path).exists():
            print(name, 'missing', test_path); continue
        rec, man = load_records(cell), read_json(cell['manifest'])
        names = vocabulary(rec)
        labels = torch.tensor([r['label'] for r in man['test']])
        groups_llm = read_json(cell['merge'])['groups'] if cell['merge'] and Path(cell['merge']).exists() else None
        with torch.inference_mode():
            vt = text_features(m['L14'], names, dev)
            vi = torch.load(cell['votes'], map_location='cpu', weights_only=True)
            asg = torch.cat([(row.unsqueeze(0).to(dev) @ vt.T).argmax(1) for row in vi])
            text = text_features(m['B16'] if args.backbone == 'B16' else m['L14'], names, dev)
            X = torch.load(test_path, map_location='cpu', weights_only=True)
            maps = {}
            for key in ['none', 'lexical', 'llm']:
                if key == 'llm' and groups_llm is None:
                    continue
                g = Groups(names)
                if key != 'none':
                    lexical(g)
                if key == 'llm':
                    apply_llm(g, groups_llm)
                maps[key] = torch.tensor(canonical_map(g, asg.cpu().tolist(), rec), device=dev)[asg]
            seeds = {}
            for seed in (range(1, 11) if args.backbone == 'B16' else range(1, 4)):
                vp = cell['views'](seed) if args.backbone == 'B16' else cell['feature_dir'] / f'study_L14_views_{Path(cell["votes"]).parent.name}_{seed}.pt'
                if not Path(vp).exists():
                    break
                views = torch.load(vp, map_location=dev, weights_only=True)
                seeds[seed] = {k: tuple(t.cpu() for t in combine(text, views, mp, alpha=0.7)) for k, mp in maps.items()}
        torch.save({'X': X.cpu(), 'labels': labels, 'names': names, 'group': cell['group'], 'dataset': cell['dataset'],
                    'seeds': seeds, 'merge_available': groups_llm is not None}, target)
        print(name, cell['group'], len(names), 'names,', len(labels), 'test,', len(seeds), 'seeds', flush=True)


def l14_features():
    """CLIP ViT-L/14 test features and 3 seeds of 11-view discovery features for every cell (backbone ablation)."""
    import torch
    from pilot_a.run_local import load_clip, image_features, augmented_features, transforms_for, cache_tensor
    torch.backends.cudnn.deterministic = True
    dev = 'cuda'
    model = load_clip('ViT-L/14', dev)
    legacy = {'pets', 'cars', 'dogs'}
    with torch.inference_mode():
        for name, cell in registry().items():
            man = read_json(cell['manifest'])
            tf_name = 'pets' if (cell['dataset'] in legacy or name == 'flowers/balanced_published') else cell['dataset']
            fd = Path(cell['feature_dir'])
            cache_tensor(fd / 'test_L14_study.pt', lambda: image_features(model, man['test'], transforms_for(tf_name), dev, 64))
            for seed in range(1, 4):
                vp = fd / f'study_L14_views_{Path(cell["votes"]).parent.name}_{seed}.pt'
                cache_tensor(vp, lambda: augmented_features(model, man['discovery'], cell['dataset'], dev, 64, seed))
            print('L14', name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['cache', 'list', 'l14'])
    p.add_argument('--backbone', choices=['B16', 'L14'], default='B16')
    p.add_argument('--cells', nargs='*')
    a = p.parse_args()
    if a.stage == 'l14':
        l14_features()
    elif a.stage == 'list':
        for k, v in registry().items():
            print(f'{k:40s} {v["group"]:9s} {Path(v["records"]).relative_to(ROOT) if str(v["records"]).startswith(str(ROOT)) else v["records"]}')
    else:
        cache(a)

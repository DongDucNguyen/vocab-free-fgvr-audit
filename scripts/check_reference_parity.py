"""Compare one local Pets run against the actual upstream classifier function.

Extracts function definitions with AST, avoiding execution of upstream API scripts.
Only IO/path/model-loading adapters change; classifier function body is unmodified.
"""
import ast
from collections import defaultdict
import contextlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import UPSTREAM, read_json, write_json, deny_network
from pilot_a.run_local import load_clip, transforms_for, feature_signature, text_features, combine


def main():
    deny_network()
    import torch
    import torch.nn.functional as F
    import clip
    from PIL import Image
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest_path = ROOT / 'outputs/manifests/pets.json'
    manifest = read_json(manifest_path)
    summary = read_json(ROOT / 'outputs/results/pets/published/summary.json')
    feature_dir = ROOT / 'outputs/features/pets' / summary['features_signature']
    voter, base = load_clip('ViT-L/14', 'cuda'), load_clip('ViT-B/16', 'cuda')
    class StableSet(set):
        def __iter__(self):
            return iter(sorted(super().__iter__()))
    def discovery(*args, **kwargs):
        for row in manifest['discovery']:
            with Image.open(ROOT / row['path']) as image:
                yield image.convert('RGB'), row['label'], str(ROOT / row['path'])
    env = dict(torch=torch, F=F, clip=clip, json=json, defaultdict=defaultdict,
               upper_bound=False, remove_duplicates=False, multi_choice=False,
               use_context_for_filtration=False, use_context_for_classification=False,
               lmm_discovered_classnames=True, llm_name='qwen', top1_only=True,
               do_robustness_test=False, print_stats=False, print_classnames=False,
               DATA_STATS={'pet': {'class_names': manifest['class_names']}},
               DATA_DISCOVERY={'pet': discovery}, DATA_TRANSFORM={'pet': lambda size: transforms_for('pets')},
               build_clip=lambda *args, **kwargs: (voter, None), tqdm=lambda x, **kwargs: x,
               set=StableSet)
    for path, functions in [(UPSTREAM / 'data/utils.py', {'plain_augmentation', 'tta'}),
                            (UPSTREAM / 'eval.py', {'get_tta_exemplars', 'generate_voted_classifier'})]:
        tree = ast.parse(path.read_text(encoding='utf8'))
        module = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions], type_ignores=[])
        exec(compile(module, str(path), 'exec'), env)
    cfg = {'dataset_name': 'pet', 'num_classes': 37, 'image_size': 224, 'device': 'cuda', 'device_ids': [0]}
    old_cwd = Path.cwd()
    try:
        os.chdir(UPSTREAM)
        torch.manual_seed(1)
        log = ROOT / 'outputs/audit/reference_parity_stdout.txt'
        with torch.inference_mode(), log.open('w', encoding='utf8') as f, contextlib.redirect_stdout(f):
            reference, names, _, _ = env['generate_voted_classifier'](cfg, base, None, modality='cross', alpha=.7, N_tta=10, expt_id_suffix='_3')
        saved = torch.load(ROOT / 'outputs/classifiers/pets/published/run_01.pt', map_location='cuda', weights_only=True)
        aligned = torch.stack([reference[names.index(n)] for n in saved['names']])
        error = (aligned - saved['classifier']).abs().max().item()
        test = torch.load(feature_dir / 'test_B16.pt', map_location='cuda', weights_only=True)
        reference_predictions = (test @ aligned.T).argmax(1)
        local_predictions = (test @ saved['classifier'].T).argmax(1)
        agreement = (reference_predictions == local_predictions).float().mean().item()
        report = {'dataset': 'pets', 'seed': 1, 'selected_name_sets_equal': set(names) == set(saved['names']),
                  'classifier_max_abs_difference': error, 'test_prediction_agreement': agreement,
                  'test_images': len(test), 'api_calls_made': 0,
                  'method': 'upstream function AST; local model, manifest, path and stable set-order adapters; same augmentation seed'}
        write_json(ROOT / 'outputs/audit/reference_parity.json', report)
        print(json.dumps(report, indent=2))
        if not report['selected_name_sets_equal'] or error > .003 or agreement < .995:
            raise RuntimeError('Reference parity outside tolerance; investigate before reporting')
    finally:
        os.chdir(old_cwd)


if __name__ == '__main__':
    main()

import ast
import re
from pathlib import Path

import pytest

from pilot_b.replay_baselines import finer_transforms

ROOT = Path(__file__).resolve().parents[1]


def _upstream_finer_transforms():
    """Execute only plain_augmentation / tta from upstream FineR data/utils.py."""
    src = (ROOT / 'upstream/FineR/data/utils.py').read_text(encoding='utf8')
    tree = ast.parse(src)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('plain_augmentation', 'tta')]
    ns = {}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'finer_utils', 'exec'), ns)
    return ns['plain_augmentation'](224), ns['tta'](224)


def _clean(t):
    return re.sub(r'<function .*? at 0x[0-9A-Fa-f]+>', '<lambda>', repr(t))


@pytest.mark.skipif(not (ROOT / 'upstream/FineR').exists(), reason='FineR clone missing')
def test_finer_transforms_match_upstream():
    ours, theirs = finer_transforms(), _upstream_finer_transforms()
    assert [_clean(t) for t in ours] == [_clean(t) for t in theirs]


def test_car_brand_and_levels():
    import importlib.util
    spec = importlib.util.spec_from_file_location('a', ROOT / 'scripts/pilot_b_week3_analysis.py')
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    assert a.brand('Mercedes-Benz Sprinter Van 2012') == 'mercedes'
    assert a.brand('Aston Martin Virage Coupe 2012') == 'aston martin'
    entry = {'class': 'Dodge Caliber Wagon 2012'}
    assert a.car_levels(entry, 'Dodge Charger 2012', 'sai') == [1.0, 0.0, 0.0, 0.0]
    assert a.car_levels(entry, 'Toyota Camry', 'sai') == [0.0, 0.0, 0.0, 0.0]
    assert a.car_levels(entry, 'Dodge Caliber 2004', 'sai_doi') == [1.0, 1.0, 0.0, 0.0]
    assert a.car_levels(entry, 'Dodge Caliber Wagon 2010', 'dong_nghia') == [1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize('repo', ['FiNDR', 'FineR', 'E-FineR'])
def test_upstream_car_loader_subtracts_label_twice(repo):
    path = ROOT / f'upstream/{repo}/data/car196.py'
    if not path.exists():
        pytest.skip('clone missing')
    src = path.read_text(encoding='utf8')
    assert "self.target.append(img_[4][0][0] - 1)" in src
    assert "target = self.target[idx] - 1" in src


def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flower_levels():
    from pilot_b.replay import synonym_entries
    h = _load_script('pilot_b_flowers_hierarchy')
    entries = {e['class']: e for e in synonym_entries('flowers', 'v2')}
    iris, lily = entries['Yellow Iris'], entries['Tiger Lily']
    assert h.flower_levels(iris, 'Iris pseudacorus', 'dong_nghia') == [1.0, 1.0, 1.0]
    assert h.flower_levels(iris, 'Iris germanica', 'sai') == [1.0, 1.0, 0.0]
    assert h.flower_levels(lily, 'lily', 'rong_hon') == [1.0, 0.0, 0.0]
    assert h.flower_levels(lily, 'Rosa canina', 'sai') == [0.0, 0.0, 0.0]


def test_pilot_c_class_counts():
    import numpy as np
    from pilot_c.offline_discovery import class_counts, draw_subset
    rng = np.random.default_rng(0)
    assert class_counts('balanced_2', 10, rng).tolist() == [2] * 10
    m = class_counts('missing_25', 100, rng)
    assert (m == 0).sum() == 25 and set(m.tolist()) == {0, 3}
    lt = class_counts('longtail_3210', 100, rng)
    assert sorted(np.bincount(lt).tolist()) == [25, 25, 25, 25]
    by_class = [[0, 1, 2], [3, 4, 5]]
    kept = draw_subset(by_class, np.array([1, 3]), rng)
    assert len(kept) == 4 and {3, 4, 5} <= set(kept)

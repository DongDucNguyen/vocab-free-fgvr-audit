import importlib.util
from pathlib import Path
import uuid

import pytest

PATH = Path(__file__).resolve().parents[1] / 'experiments/local_vlm/run.py'
spec = importlib.util.spec_from_file_location('local_vlm_trial', PATH)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def test_smoke_sampling_covers_discovery_without_duplicates():
    rows = list(range(111))
    selected = trial.select_rows(rows, 12)
    assert len(selected) == len(set(selected)) == 12
    assert selected[0] == 0 and selected[-1] == 110
    assert trial.select_rows(rows, 0) == rows
    assert trial.select_rows(rows, 200) == rows
    assert trial.select_rows(rows, 1) == [0]
    with pytest.raises(ValueError):
        trial.select_rows(rows, -1)


def test_image_payload_contains_bytes_without_label_or_filename():
    directory = PATH.parents[2] / 'outputs/test_scratch'
    directory.mkdir(exist_ok=True)
    path = directory / f'SECRET_CLASS_NAME_{uuid.uuid4().hex}.jpg'
    try:
        path.write_bytes(b'image bytes')
        row = {'path': str(path), 'label': 'SECRET_GT', 'sha256': trial.sha256(path)}
        payload = trial.image_part(row)
        assert set(payload) == {'type', 'image_url'}
        assert 'SECRET' not in str(payload)
        path.write_bytes(b'changed')
        with pytest.raises(ValueError, match='checksum'):
            trial.image_part(row)
    finally:
        path.unlink(missing_ok=True)

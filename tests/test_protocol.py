import json
import numpy as np
import pytest
import torch
from pilot_a.metrics import clustering_accuracy, semantic_score
from pilot_a.common import vocabulary
from pilot_a.run_local import combine, transforms_for, validate_manifest
from pilot_a.vlm_boundary import parse_name, parse_json_response
from pilot_a.prepare import original_filename


def test_hungarian_is_permutation_invariant_and_penalizes_splits():
    assert clustering_accuracy([8, 8, 3, 3], [0, 0, 1, 1]) == 1
    assert clustering_accuracy([8, 9, 3, 3], [0, 0, 1, 1]) == .75


def test_sacc_is_cosine_not_label_accuracy():
    score = semantic_score([0, 0], [0, 1], [[1., 0.]], [[1., 0.], [.6, .8]])
    assert score == pytest.approx(.8)


def test_fusion_uses_winning_votes_and_no_final_normalization():
    text = torch.eye(3)
    views = torch.tensor([[[0., 1., 0.]] * 11, [[1., 0., 0.]] * 11])
    mixed, selected = combine(text, views, torch.tensor([0, 0]))
    assert selected.tolist() == [0]
    assert torch.allclose(mixed[0], torch.tensor([.85, .15, 0.]))
    assert not torch.isclose(mixed[0].norm(), torch.tensor(1.))


def test_pets_upstream_normalization_is_preserved():
    assert transforms_for('pets').transforms[-1].mean == (.485, .456, .406)
    assert transforms_for('pets', plain=True).transforms[-1].mean == (.48145466, .4578275, .40821073)


def test_path_reconstruction():
    assert original_filename('birds', '105.Horned_Puffin/105.Horned_Puffin_Horned_Puffin_0050_100645.jpg') == 'horned_puffin_0050_100645.jpg'
    assert original_filename('pets', '036.Yorkshire_Terrier/036.Yorkshire_Terrier_186.jpg') == 'yorkshire_terrier_186.jpg'


def test_failed_names_are_excluded_and_order_stable():
    records = {str(i): dict(model_main_success=ok, model_service_success=True, guessed_classnames={'1': n})
               for i, (ok, n) in enumerate([(True, 'B'), (True, 'A'), (True, 'B'), (False, 'C')])}
    assert vocabulary(records) == ['A', 'B']


def test_local_parser_never_executes_and_rejects_ambiguity():
    assert parse_name('```json\n{"class_name":"Common Nighthawk"}\n```') == 'Common Nighthawk'
    for raw in ["__import__('os').system('echo bad')", '{"class_name":"A","class_name":"B"}',
                '{"class_name":["A","B"]}', '{"class_name":"A","alternative":"B"}', '{"class_name":""}']:
        with pytest.raises((ValueError, TypeError)):
            parse_name(raw)


def test_offline_guard_in_subprocess():
    import subprocess, sys
    code = "from pilot_a.common import deny_network; deny_network(); import socket; socket.create_connection(('example.com',443))"
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Network disabled' in result.stderr


def test_leaking_manifest_is_rejected_before_image_access():
    with pytest.raises(ValueError, match='overlap'):
        validate_manifest({'discovery': [{'path': 'same.jpg'}], 'test': [{'path': 'same.jpg'}]})

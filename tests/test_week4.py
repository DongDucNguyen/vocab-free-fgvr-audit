import pytest

from pilot_a.vlm_boundary import jobs_dir, ROOT
from scripts.audit_fresh_names import label, loose


def test_variant_folder_is_separate_from_default_run():
    assert jobs_dir('pets') == ROOT / 'outputs/vlm_pending/pets'
    assert jobs_dir('pets', 'meta_upstream') == ROOT / 'outputs/vlm_pending/pets/variants/meta_upstream'
    for bad in ['../x', 'a/b', '', 'a b']:
        with pytest.raises(ValueError):
            jobs_dir('pets', bad)


def test_fresh_audit_rules():
    assert label('pets', 'Bengal', 'Bengal cat')[0] == 'dung'
    assert label('birds', 'Anna Hummingbird', "Anna's Hummingbird")[0] == 'dung'
    assert loose('Newfoundland dog') == loose('Newfoundland')
    assert label('pets', 'Russian Blue', 'Domestic Cat')[0] == 'rong_hon'
    assert label('birds', 'Nelson-Sharp-tailed Sparrow', 'Nelsons Sparrow')[0] == 'dong_nghia'
    assert label('birds', 'Seaside Sparrow', 'Saltmarsh Sparrow')[0] == 'sai'
    # No catch-all: an unseen pair must be labeled by hand.
    assert label('birds', 'Gadwall', 'Totally New Bird') is None
    assert label('pets', 'Pug', 'Unknown Breed') is None

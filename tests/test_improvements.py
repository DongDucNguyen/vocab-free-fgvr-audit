import pytest
import torch
from pilot_a.improve import select_configuration, make_classifier, grid


def candidate(name, encoder, cacc, sacc):
    return {'id':name, 'config':{'encoder':encoder}, 'cACC_mean':cacc, 'sACC_mean':sacc}


def test_selection_respects_semantic_floor_and_capacity():
    rows=[candidate('bad_semantics','L14',99,70),candidate('small','B16',87,84),candidate('large','L14',90,85)]
    assert select_configuration(rows,84)['id']=='large'
    assert select_configuration(rows,84,'B16')['id']=='small'
    with pytest.raises(ValueError):
        select_configuration(rows,99)


def test_selection_tie_is_deterministic():
    a,b=candidate('a','B16',87,84),candidate('b','B16',87,84)
    assert select_configuration([b,a],84)['id']=='a'


def test_unvoted_names_keep_text_and_cosine_normalizes():
    text=torch.eye(2)
    views=torch.tensor([[[.6,.8]]]*2)
    cfg={'retention':'all','alpha':.7,'normalize_mixed':True}
    classifier,selected=make_classifier(text,views,torch.tensor([0,0]),cfg)
    assert selected.tolist()==[0,1]
    assert torch.isfinite(classifier).all()
    assert torch.allclose(classifier.norm(dim=1),torch.ones(2))
    assert torch.equal(classifier[1],text[1])
    cfg['retention']='voted'
    assert make_classifier(text,views,torch.tensor([0,0]),cfg)[1].tolist()==[0]

from scripts.pilot_c_v2 import Groups, lexical, apply_llm, canonical_map, words


def grouped(names, llm=None):
    g = lexical(Groups(names))
    if llm:
        apply_llm(g, llm)
    return {n: names[g.find(i)] for i, n in enumerate(names)}


def test_words_normalise_case_punctuation_apostrophes():
    assert words("Soft-Coated Wheaten Terrier") == ['soft', 'coated', 'wheaten', 'terrier']
    assert words("Clark's Nutcracker") == words('Clarks Nutcracker')


def test_lexical_merges_variants_and_unique_supersets():
    g = grouped(['Abyssinian', 'Abyssinian cat', 'Cocker Spaniel', 'English Cocker Spaniel',
                 'Soft Coated Wheaten Terrier', 'Soft-coated Wheaten Terrier', 'Samoyed'])
    assert g['Abyssinian'] == g['Abyssinian cat']
    assert g['Cocker Spaniel'] == g['English Cocker Spaniel']
    assert g['Soft Coated Wheaten Terrier'] == g['Soft-coated Wheaten Terrier']
    assert g['Samoyed'] == 'Samoyed'


def test_lexical_keeps_name_inside_two_larger_names_alone():
    g = grouped(['Kittiwake', 'Black-legged Kittiwake', 'Red-legged Kittiwake'])
    assert len(set(g.values())) == 3


def test_llm_groups_are_transitive_and_ignore_unknown_names():
    g = grouped(['Basil', 'Ocimum basilicum', 'Mint'], llm=[['Basil', 'Ocimum basilicum', 'Not in list']])
    assert g['Basil'] == g['Ocimum basilicum'] != g['Mint']


def test_canonical_is_member_with_most_votes():
    names = ['Abyssinian', 'Abyssinian cat']
    g = lexical(Groups(names))
    records = {'a': {'guessed_classnames': {'1': 'Abyssinian'}, 'model_main_success': True, 'model_service_success': True}}
    assert canonical_map(g, [1, 1, 0], records) == [1, 1]

from pilot_b.cars_synonyms import CARS
from pilot_b.flowers_synonyms import FLOWERS
from pilot_b.matching import car_category, cnorm, flower_category

CAR = {e['class']: e for e in CARS}
FLOWER = {e['class']: e for e in FLOWERS}


def flower(gt, pred):
    entry = FLOWER[gt]
    return flower_category(entry, pred, [e for e in FLOWERS if e is not entry])[0]


def test_lists_cover_every_class_once():
    assert len(FLOWERS) == 102 and len({e['class'] for e in FLOWERS}) == 102
    assert len(CARS) == 196 and len({e['class'] for e in CARS}) == 196
    assert all(e['years'][0] <= e['years'][1] for e in CARS)


def test_v2_lists_apply_wiki_corrections():
    from pilot_b.cars_synonyms_v2 import CARS as CARS2
    from pilot_b.flowers_synonyms_v2 import FLOWERS as FLOWERS2
    assert [e['class'] for e in FLOWERS2] == [e['class'] for e in FLOWERS]
    assert [e['class'] for e in CARS2] == [e['class'] for e in CARS]
    f2 = {e['class']: e for e in FLOWERS2}
    assert f2['Bolero Deep Blue']['genus'] == 'Eustoma' and 'gerbera' in f2['Barbeton Daisy']['broader']
    assert 'Christmas flower' not in f2['Poinsettia']['common']
    assert {e['class']: e for e in CARS2}['Chevrolet Monte Carlo Coupe 2007']['years'] == [2000, 2007]


def test_number_words_and_brands():
    assert cnorm('Fiat Five Hundred Abarth') == 'fiat 500 abarth'
    assert cnorm('Toyota Four Runner Suv') == 'toyota 4 runner suv'
    assert cnorm('Mercedes-Benz SL-Class') == 'mercedes sl class'


def test_car_categories():
    assert car_category(CAR['Acura RL Sedan 2012'], 'Acura Rl Sedan 2009') == ('dong_nghia', 'cùng xe, cùng đời')
    assert car_category(CAR['Dodge Sprinter Cargo Van 2009'], 'Mercedes Benz Sprinter Van 2006')[0] == 'dong_nghia'
    assert car_category(CAR['Bentley Continental GT Coupe 2012'], 'Bentley Continental Gt Coupe 2003')[0] == 'sai_doi'
    assert car_category(CAR['BMW M3 Coupe 2012'], 'Bmw M3 Sedan 2007')[0] == 'sai_kieu'
    assert car_category(CAR['Rolls-Royce Phantom Drophead Coupe Convertible 2012'], 'Rolls Royce Phantom Drophead Coupe 2008')[0] == 'dong_nghia'
    assert car_category(CAR['Audi TTS Coupe 2012'], 'Audi Tt Coupe 2007')[0] == 'cung_dong'
    assert car_category(CAR['Jeep Liberty SUV 2012'], 'Jeep Grand Cherokee SUV 2011')[0] == 'sai'


def test_flower_categories():
    assert flower('Sunflower', 'Helianthus Annuus') == 'dong_nghia'
    assert flower('Wallflower', 'Wallflowers') == 'dung'
    assert flower('Rose', 'Hybrid Tea Rose') == 'hep_hon'
    assert flower('Rose', 'Desert Rose') == 'sai'
    assert flower('Spring Crocus', 'Crocus Sativus') == 'cung_chi'
    assert flower('Moon Orchid', 'Moth Orchid') == 'rong_hon'
    assert flower('Watercress', 'Nasturtium') == 'chua_ro'
    assert flower('Carnation', 'Dianthus Barbatus') == 'sai'

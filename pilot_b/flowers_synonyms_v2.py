"""Flowers synonym list v2 = v1 + corrections from the Wikidata/Wikipedia cross-check
(outputs/pilot_b/wiki_check_flowers_v1.json, 22/11/2026). Every change is listed in PATCHES
with its evidence so the v1 -> v2 diff stays auditable. Wikidata aliases were added only
after manual review (many Wikidata aliases are other-language, misspelt or ambiguous).
"""
import copy

from .flowers_synonyms import FLOWERS as V1

# (class, field, action, names, evidence); action: add | remove | move:<field>
PATCHES = [
    # Wrong or ambiguous v1 names: enwiki/Wikidata resolve them to another taxon or page.
    ('Pink Primrose', 'common', 'remove', ['pink ladies'], 'enwiki trỏ tới mục khác'),
    ('Canterbury Bells', 'common', 'remove', ['cup and saucer'], 'enwiki: trang định hướng'),
    ('English Marigold', 'common', 'remove', ['ruddles'], 'enwiki: Ruddles Brewery'),
    ('English Marigold', 'common', 'move:ambiguous', ['common marigold'], 'enwiki: trang riêng/định hướng'),
    ('Giant White Arum Lily', 'common', 'remove', ['calla', 'lily of the Nile'], 'Calla là chi khác; Lily of the Nile thường là Agapanthus'),
    ('Fire Lily', 'common', 'move:broader', ['gloriosa'], 'Wikidata: tên chi Gloriosa'),
    ('Corn Poppy', 'common', 'move:ambiguous', ['corn rose'], 'enwiki: trang riêng'),
    ('Mexican Aster', 'common', 'move:broader', ['cosmos'], 'Wikidata: tên chi Cosmos'),
    ('Poinsettia', 'common', 'remove', ['Christmas flower'], 'enwiki: Cattleya maxima'),
    ('Oxeye Daisy', 'common', 'move:ambiguous', ['marguerite'], 'enwiki: trang định hướng (thường là Argyranthemum)'),
    ('Pelargonium', 'common', 'remove', ['storksbill'], 'enwiki: Erodium'),
    ('Black-eyed Susan', 'common', 'remove', ['brown-eyed susan'], 'enwiki: Rudbeckia triloba'),
    ('Californian Poppy', 'common', 'remove', ['cup of gold'], 'enwiki: tên sách'),
    ('Osteospermum', 'common', 'move:ambiguous', ['Cape daisy'], 'enwiki: Dimorphotheca pluvialis'),
    ('Frangipani', 'common', 'move:narrower', ['temple tree'], 'enwiki: Plumeria rubra (một loài trong chi)'),
    ('Desert Rose', 'common', 'remove', ['impala lily'], 'enwiki: Adenium multiflorum (loài khác)'),
    ('Bee Balm', 'common', 'move:narrower', ['wild bergamot'], 'enwiki: Monarda fistulosa (một loài trong chi)'),
    ('Bougainvillea', 'common', 'remove', ['paper flower', 'paperflower'], 'enwiki: định hướng / Psilostrophe'),
    ('Blanket Flower', 'common', 'move:narrower', ['Indian blanket', 'firewheel'], 'enwiki: Gaillardia pulchella (một loài trong chi)'),
    ('Trumpet Creeper', 'common', 'remove', ['hummingbird vine'], 'enwiki: trang định hướng'),
    ('Gazania', 'common', 'move:narrower', ['treasure flower'], 'Wikidata: mục loài riêng'),
    # v1 "common" names that enwiki/Wikidata resolve to the GENUS, not the class taxon -> broader.
    ('English Marigold', 'common', 'move:broader', ['calendula'], 'enwiki: chi Calendula'),
    ('Bird Of Paradise', 'common', 'move:broader', ['bird of paradise flower'], 'enwiki: chi Strelitzia'),
    ('Snapdragon', 'common', 'move:broader', ['dragon flower', 'antirrhinum'], 'enwiki: chi Antirrhinum'),
    ('Globe-Flower', 'common', 'move:broader', ['globe flower'], 'enwiki: chi Trollius'),
    ('Fire Lily', 'common', 'move:broader', ['gloriosa lily'], 'enwiki: chi Gloriosa'),
    ('Cape Flower', 'common', 'move:broader', ['Cornish lily'], 'enwiki: chi Nerine'),
    ('Barbeton Daisy', 'common', 'move:broader', ['gerbera', 'gerbera daisy'], 'enwiki: chi Gerbera'),
    ('Desert Rose', 'common', 'move:broader', ['adenium'], 'enwiki: chi Adenium'),
    ('Tree Mallow', 'common', 'move:broader', ['tree lavatera', 'lavatera'], 'enwiki: chi Malva (Lavatera đã gộp vào Malva)'),
    # Gaura was sunk into Oenothera; Wikidata parent of O. lindheimeri is Oenothera.
    ('Gaura', 'broader', 'add', ['Gaura', 'Oenothera'], 'Wikidata P171: Oenothera'),
    # Additions reviewed from Wikidata English aliases / common names (P1843).
    ('Pink Primrose', 'common', 'add', ['Mexican primrose'], 'Wikidata alias'),
    ('Sweet Pea', 'common', 'add', ['sweetpea'], 'Wikidata alias'),
    ('Bird Of Paradise', 'common', 'add', ['bird of paradise plant'], 'Wikidata alias'),
    ('Monkshood', 'common', 'add', ["devil's helmet", 'blue rocket'], 'Wikidata alias'),
    ('Globe Thistle', 'common', 'add', ['globethistle'], 'Wikidata alias'),
    ('Snapdragon', 'common', 'add', ['garden snapdragon'], 'Wikidata alias'),
    ('Spear Thistle', 'scientific', 'add', ['Cirsium lanceolatum'], 'Wikidata alias (tên khoa học cũ)'),
    ('Spear Thistle', 'common', 'add', ['Scottish thistle'], 'Wikidata alias'),
    ('Yellow Iris', 'common', 'add', ['water flag'], 'Wikidata alias'),
    ('Purple Coneflower', 'scientific', 'add', ['Rudbeckia purpurea', 'Brauneria purpurea'], 'Wikidata alias (tên khoa học cũ)'),
    ('Purple Coneflower', 'common', 'add', ['hedgehog coneflower'], 'Wikidata alias'),
    ('Giant White Arum Lily', 'common', 'add', ['common arum lily'], 'Wikidata alias'),
    ('Fire Lily', 'common', 'add', ['tiger claw'], 'Wikidata alias'),
    ('Carnation', 'common', 'add', ['clove gillyflower'], 'Wikidata alias'),
    ('Love In The Mist', 'common', 'add', ['devil-in-a-bush'], 'Wikidata alias'),
    ('Mexican Aster', 'common', 'add', ['cosmea'], 'Wikidata alias'),
    ('Great Masterwort', 'common', 'add', ['greater masterwort'], 'Wikidata alias'),
    ('Wild Pansy', 'common', 'add', ['johnny jumpup', 'three-colored violet'], 'Wikidata alias'),
    ('Primula', 'narrower', 'add', ['cowslip'], 'Wikidata alias; cowslip = Primula veris'),
    ('Japanese Anemone', 'common', 'add', ['Hubei anemone'], 'Wikidata alias'),
    ('Black-eyed Susan', 'common', 'add', ['blackeyed Susan'], 'Wikidata alias'),
    ('Californian Poppy', 'common', 'add', ['California sunlight'], 'Wikidata alias'),
    ('Thorn Apple', 'scientific', 'add', ['Datura tatula'], 'Wikidata alias (tên khoa học cũ)'),
    ('Thorn Apple', 'common', 'add', ['Jamestown weed', "devil's weed", "hell's bells"], 'Wikidata alias'),
    ('Lotus', 'common', 'add', ['East Indian lotus', 'bean of India'], 'Wikidata alias'),
    ('Anthurium', 'common', 'add', ['painted tongue', 'boy flower'], 'Wikidata alias'),
    ('Clematis', 'narrower', 'add', ["traveller's joy"], 'Wikidata alias; = Clematis vitalba'),
    ('Hibiscus', 'common', 'add', ['rosemallow'], 'Wikidata alias'),
    ('Bee Balm', 'common', 'add', ['beebalm'], 'Wikidata alias'),
    ('Ball Moss', 'common', 'add', ['small ballmoss'], 'Wikidata alias'),
]

# Bolero Deep Blue: enwiki "Bolero Deep Blue" redirects to Eustoma russellianum (lisianthus).
BOLERO = {'rank': 'cultivar', 'scientific': [], 'common': [],
          'broader': ['Eustoma russellianum', 'Eustoma grandiflorum', 'Eustoma', 'lisianthus', 'prairie gentian', 'Texas bluebell'],
          'genus': 'Eustoma',
          'note': 'enwiki chuyển hướng "Bolero Deep Blue" sang Eustoma russellianum (lisianthus); coi là giống trồng của loài này',
          'confidence': 'medium'}
CHANGES = PATCHES + [('Bolero Deep Blue', '*', 'replace', [], 'enwiki redirect -> Eustoma russellianum')]


def build():
    entries = copy.deepcopy(V1)
    by = {e['class']: e for e in entries}
    for cls, field, action, names, _ in PATCHES:
        e = by[cls]
        if action == 'add':
            e[field] += [n for n in names if n not in e[field]]
            continue
        missing = [n for n in names if n not in e[field]]
        if missing:
            raise ValueError(f'{cls}.{field}: {missing} not in v1')
        e[field] = [n for n in e[field] if n not in names]
        if action.startswith('move:'):
            e[action[5:]] += names
    by['Bolero Deep Blue'].update(copy.deepcopy(BOLERO))
    return entries


FLOWERS = build()

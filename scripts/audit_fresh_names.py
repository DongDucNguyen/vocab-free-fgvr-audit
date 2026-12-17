"""Semantic audit of the fresh Qwen2.5-VL names (Pilot A, OpenRouter run of 06/12/2026).

Same categories and labeler as scripts/audit_published_names.py (Claude, names only, not
images; must be spot-checked by a person before publication):
  dung, dong_nghia, rong_hon, sai, chua_ro.
Order of rules for each discovery image:
  1. exact match after lower-casing and dropping non-alphanumerics -> dung
  2. same after also dropping a possessive "'s" and a trailing generic word
     (cat/dog/duck/bird/kitten) -> dung (formatting only)
  3. explicit label in FRESH_PETS / FRESH_BIRDS below, then in the published-name tables
     (matched on normalized strings; the published Birds catch-all "sai" is NOT reused)
  4. anything left raises an error, so every pair has been looked at.
Reads outputs/imported/<dataset>/<tag>/records.json and the run's manifest; writes
outputs/audit/<dataset>_<tag>_name_audit_v1.csv and fresh_name_audit_v1_summary.json/_tables.md.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, top1, deny_network  # noqa: E402
from scripts.audit_published_names import PETS, BIRDS, D, S, R, W, U, NONEXISTENT, FMT  # noqa: E402

GENERIC = ('kitten', 'cat', 'dog', 'duck', 'bird')

FRESH_PETS = {
    ('Abyssinian', 'African wildcat'): (W, 'loài mèo hoang (Felis lybica), không phải giống mèo nhà'),
    ('American Bulldog', 'Canis lupus familiaris'): (R, 'tên khoa học của chó nhà, không nêu giống'),
    ('Beagle', 'Canis lupus familiaris'): (R, 'tên khoa học của chó nhà, không nêu giống'),
    ('Birman', 'Siamese cat'): (W, 'giống khác'),
    ('German Shorthaired', 'English Pointer'): (W, 'giống khác (Pointer Anh)'),
    ('Great Pyrenees', 'Golden Retriever'): (W, 'giống khác'),
    ('Havanese', 'Cavalier King Charles Spaniel'): (W, 'giống khác'),
    ('Havanese', 'Hungarian Komondor'): (W, 'giống khác'),
    ('Havanese', 'West Highland White Terrier'): (W, 'giống khác'),
    ('Maine Coon', 'Domestic Longhair'): (R, 'chỉ nói là mèo nhà lông dài'),
    ('Miniature Pinscher', 'Dog'): (R, 'chỉ nói là chó'),
    ('Newfoundland', 'Tibetan Mastiff'): (W, 'giống khác'),
    ('Ragdoll', 'Siamese cat'): (W, 'giống khác'),
    ('Russian Blue', 'Domestic Cat'): (R, 'chỉ nói là mèo nhà'),
    ('Wheaten Terrier', 'Domestic Dog'): (R, 'chỉ nói là chó nhà'),
    ('Wheaten Terrier', 'Labradoodle'): (W, 'giống lai khác'),
    # pets/fresh_meta_upstream
    ('Abyssinian', 'Egyptian Mau'): (W, 'giống khác'),
    ('Abyssinian', 'Norwegian Forest Cat'): (W, 'giống khác'),
    ('Beagle', 'Golden Retriever'): (W, 'giống khác'),
    ('Birman', 'Ragdoll'): (W, 'giống khác, ngoại hình gần'),
    ('Bombay', 'Domestic Shorthair'): (R, 'chỉ nói là mèo nhà lông ngắn'),
    ('German Shorthaired', 'English Setter'): (W, 'giống khác'),
    ('Miniature Pinscher', 'Chihuahua'): (W, 'giống khác'),
    ('Ragdoll', 'Balinese'): (W, 'giống khác'),
}

FRESH_BIRDS = {
    ('Brewer Sparrow', 'Brewers Sparrow'): (D, FMT),
    ('Lincoln Sparrow', 'Lincolns Sparrow'): (D, FMT),
    ('Vermilion Flycatcher', 'Vermillion Flycatcher'): (D, 'đúng loài, viết sai chính tả "Vermillion"'),
    ('Nelson-Sharp-tailed Sparrow', 'Nelsons Sparrow'): (S, 'tên hiện hành (từ 2009) của cùng loài Ammospiza nelsoni'),
    ('Winter Wren', 'Pacific Wren'): (U, 'cùng một loài Winter Wren trước khi tách năm 2010; cần xem ảnh'),
    ('Great-Grey Shrike', 'Northern Shrike'): (U, 'Northern Shrike từng là quần thể Bắc Mỹ của Great Grey Shrike, tách năm 2017'),
    ('Great-Grey Shrike', 'Eurasian shrike'): (R, 'tên chung chung, không phải tên loài'),
    ('Red-legged Kittiwake', 'Kittiwake'): (R, 'chỉ nói tên chi (thường hiểu là Black-legged Kittiwake)'),
    ('Sayornis', 'Says Phoebe'): (U, 'GT ở mức chi; dự đoán là một loài trong chi'),
    ('Seaside Sparrow', 'Yellow-rumped Shama'): (W, NONEXISTENT),
}

# Every pair below was looked at one by one (birds/fresh, 06/12/2026): a different species.
FRESH_BIRDS_DIFFERENT = '''
Acadian Flycatcher|Eastern Phoebe
Acadian Flycatcher|Willow Flycatcher
American Crow|House Crow
American Pipit|Northern Pipit
American Pipit|Water Pipit
American Pipit|Yellow Wagtail
American Redstart|Eastern Towhee
Artic Tern|Common Tern
Baird Sparrow|Grasshopper Sparrow
Baird Sparrow|Henslows Sparrow
Baird Sparrow|Savannah Sparrow
Bank Swallow|Barn Swallow
Barn Swallow|Red-rumped Swallow
Bay-breasted Warbler|Bairds Sparrow
Bay-breasted Warbler|Chestnut-sided Warbler
Belted Kingfisher|Pied Kingfisher
Belted Kingfisher|Ringed Kingfisher
Bewick Wren|Cactus Wren
Bewick Wren|House Wren
Bewick Wren|Rock Wren
Black Tern|Little Black Tern
Black Tern|Little Tern
Black-billed Cuckoo|Gray Catbird
Black-capped Vireo|Black-capped Chickadee
Black-footed Albatross|Short-tailed Shearwater
Blue Grosbeak|Indigo Bunting
Boat-tailed Grackle|Great-tailed Grackle
Brandt Cormorant|Neotropic Cormorant
Brewer Blackbird|Boat-tailed Grackle
Brewer Blackbird|Rusty Blackbird
Brewer Sparrow|Field Sparrow
Brewer Sparrow|Reed Bunting
Bronzed Cowbird|American Crow
Bronzed Cowbird|Boat-tailed Grackle
Bronzed Cowbird|Great-tailed Grackle
Brown Pelican|Peruvian Pelican
California Gull|Herring Gull
Canada Warbler|Yellow-throated Warbler
Cape-Glossy Starling|Superb Starling
Cape-Glossy Starling|Violet-backed Starling
Cape-May Warbler|Palm Warbler
Cape-May Warbler|Yellow-throated Warbler
Carolina Wren|Marsh Wren
Caspian Tern|Common Tern
Caspian Tern|Royal Tern
Cerulean Warbler|Black-throated Blue Warbler
Cerulean Warbler|Blue-headed Vireo
Chestnut-sided Warbler|Blue-headed Vireo
Chuck-will Widow|Common Nighthawk
Chuck-will Widow|Common Potoo
Chuck-will Widow|Eurasian Nightjar
Clay-colored Sparrow|Brewers Sparrow
Clay-colored Sparrow|Chipping Sparrow
Cliff Swallow|Barn Swallow
Cliff Swallow|Cave Swallow
Common Raven|American Crow
Crested Auklet|Tufted Puffin
Elegant Tern|Great Crested Tern
Elegant Tern|Royal Tern
Field Sparrow|Chipping Sparrow
Fish Crow|American Crow
Fish Crow|Common Grackle
Forsters Tern|Common Tern
Forsters Tern|Least Tern
Gadwall|Mallard
Glaucous-winged Gull|Herring Gull
Golden-winged Warbler|Yellow-throated Warbler
Grasshopper Sparrow|Savannah Sparrow
Gray-crowned-Rosy Finch|Linnet
Green Kingfisher|Ringed Kingfisher
Green Violetear|Rufous-tailed Hummingbird
Green Violetear|Violet-crowned Woodnymph
Groove-billed Ani|Smooth-billed Ani
Harris Sparrow|Chipping Sparrow
Harris Sparrow|Dark-eyed Junco
Harris Sparrow|White-throated Sparrow
Heermann Gull|California Gull
Henslow Sparrow|Saltmarsh Sparrow
Henslow Sparrow|Savannah Sparrow
Herring Gull|Laughing Gull
Hooded Oriole|Baltimore Oriole
Hooded Warbler|Wilsons Warbler
Hooded Warbler|Yellow Warbler
Horned Grebe|Western Grebe
Horned Puffin|Tufted Puffin
House Wren|Carolina Wren
House Wren|Winter Wren
Kentucky Warbler|Common Yellowthroat
Kentucky Warbler|Vermilion Flycatcher
Kentucky Warbler|Yellowthroat
Laysan Albatross|Wandering Albatross
Lazuli Bunting|Painted Bunting
Le-Conte Sparrow|Bairds Sparrow
Le-Conte Sparrow|Savannah Sparrow
Le-Conte Sparrow|Yellow-breasted Chat
Least Auklet|Little Auk
Least Auklet|Pigeon Guillemot
Least Flycatcher|Eastern Phoebe
Least Flycatcher|Willow Flycatcher
Lincoln Sparrow|Savannah Sparrow
Lincoln Sparrow|Song Sparrow
Loggerhead Shrike|Northern Shrike
Long-tailed Jaeger|Arctic Skua
Long-tailed Jaeger|Great Skua
Louisiana Waterthrush|Northern Waterthrush
Magnolia Warbler|Mangrove Warbler
Mangrove Cuckoo|Black-billed Cuckoo
Mangrove Cuckoo|Gray Kingbird
Mangrove Cuckoo|Yellow-billed Cuckoo
Marsh Wren|Carolina Wren
Mourning Warbler|Common Yellowthroat
Mourning Warbler|Yellow Warbler
Nashville Warbler|Yellow Warbler
Nelson-Sharp-tailed Sparrow|Harriss Sparrow
Nelson-Sharp-tailed Sparrow|Sedge Warbler
Olive-sided Flycatcher|Brown-crested Flycatcher
Olive-sided Flycatcher|Eastern Phoebe
Orange-crowned Warbler|Yellow Warbler
Orange-crowned Warbler|Yellow-throated Vireo
Orchard Oriole|Baltimore Oriole
Orchard Oriole|Lesser Kiskadee Flycatcher
Ovenbird|Clay-colored Thrush
Ovenbird|Yellow-throated Warbler
Pacific Loon|Common Loon
Pacific Loon|Red-throated Loon
Palm Warbler|Yellow Warbler
Parakeet Auklet|Atlantic Puffin
Parakeet Auklet|Tufted Puffin
Pelagic Cormorant|Neotropic Cormorant
Philadelphia Vireo|Blue-headed Vireo
Philadelphia Vireo|Golden-crowned Kinglet
Philadelphia Vireo|Warbling Vireo
Pigeon Guillemot|Black Guillemot
Pine Warbler|Yellow Warbler
Pomarine Jaeger|Great Black-backed Gull
Pomarine Jaeger|Great Shearwater
Pomarine Jaeger|Northern Fulmar
Prairie Warbler|Yellow-throated Warbler
Red-cockaded Woodpecker|Eurasian Three-toed Woodpecker
Red-cockaded Woodpecker|Ladder-backed Woodpecker
Red-faced Cormorant|Double-crested Cormorant
Red-headed Woodpecker|Pileated Woodpecker
Red-legged Kittiwake|Icelandic Gull
Rhinoceros Auklet|Cassins Auklet
Rhinoceros Auklet|Northern Gannet
Rhinoceros Auklet|Tufted Puffin
Ring-billed Gull|Black-headed Gull
Ring-billed Gull|Yellow-legged Gull
Rufous Hummingbird|Annas Hummingbird
Rufous Hummingbird|Broad-tailed Hummingbird
Sage Thrasher|Hermit Thrush
Sage Thrasher|Northern Mockingbird
Savannah Sparrow|Song Sparrow
Sayornis|Ash-throated Flycatcher
Scott Oriole|Hooded Oriole
Scott Oriole|Yellow-headed Blackbird
Seaside Sparrow|Saltmarsh Sparrow
Shiny Cowbird|American Crow
Shiny Cowbird|Brown-headed Cowbird
Slaty-backed Gull|Herring Gull
Song Sparrow|House Sparrow
Sooty Albatross|Black-browed Albatross
Sooty Albatross|Black-footed Albatross
Sooty Albatross|Shearwater
Spotted Catbird|Golden Collared Manakin
Spotted Catbird|Green Barbet
Spotted Catbird|Spotted Bowerbird
Swainson Warbler|Northern Waterthrush
Swainson Warbler|Red-throated Pipit
Swainson Warbler|Yellow-throated Vireo
Tennessee Warbler|Common Chiffchaff
Tennessee Warbler|Firecrest
Tennessee Warbler|Philadelphia Vireo
Tree Sparrow|Chipping Sparrow
Tropical Kingbird|Eastern Kingbird
Tropical Kingbird|Gray-crowned Yellowthroat
Vermilion Flycatcher|Scarlet Tanager
Vesper Sparrow|Bairds Sparrow
Vesper Sparrow|Savannah Sparrow
Warbling Vireo|Blue-headed Vireo
Warbling Vireo|Red-eyed Vireo
Western Gull|Glaucous-winged Gull
Western Meadowlark|Eastern Meadowlark
Western-Wood Pewee|Eastern Phoebe
Western-Wood Pewee|Northern Rough-winged Swallow
Whip-poor Will|Common Poorwill
Whip-poor Will|Common Potoo
White Pelican|Great White Pelican
White-eyed Vireo|Yellow-throated Vireo
White-necked Raven|Australian Raven
White-necked Raven|Fan-tailed Raven
White-necked Raven|Northern Raven
Winter Wren|House Wren
Winter Wren|Song Sparrow
Worm-eating Warbler|Willow Warbler
Worm-eating Warbler|Yellow-throated Vireo
Worm-eating Warbler|Yellow-throated Warbler
Yellow-bellied Flycatcher|Eastern Wood-Pewee
Yellow-bellied Flycatcher|Least Flycatcher
Yellow-bellied Flycatcher|Willow Flycatcher
Yellow-billed Cuckoo|Gray Kingbird
'''
for _line in FRESH_BIRDS_DIFFERENT.strip().splitlines():
    _gt, _pred = _line.split('|')
    FRESH_BIRDS.setdefault((_gt, _pred), (W, 'loài khác'))


def norm(x):
    return re.sub(r'[^a-z0-9]', '', x.lower())


def loose(x):
    x = re.sub(r"['’]s\b", '', x.lower())
    x = norm(x)
    for word in GENERIC:
        if x.endswith(word) and len(x) > len(word):
            x = x[:-len(word)]
            break
    return x


def table_label(dataset, gt, pred):
    tables = [FRESH_PETS, PETS] if dataset == 'pets' else [FRESH_BIRDS, BIRDS]
    for table in tables:
        for (g, p), value in table.items():
            if (g == '*' or norm(g) == norm(gt)) and norm(p) == norm(pred):
                return value
    return None


def label(dataset, gt, pred):
    if pred is None:
        return W, 'không có tên (lỗi đầu ra)'
    if norm(pred) == norm(gt):
        return D, 'khớp GT sau chuẩn hóa'
    if loose(pred) == loose(gt):
        return D, 'khác cách viết/sở hữu cách hoặc thêm từ chung'
    return table_label(dataset, gt, pred)


def audit(dataset, tag, model):
    import numpy as np
    run = read_json(ROOT / f'outputs/results/{dataset}/{tag}/summary.json')
    manifest_path = ROOT / f'outputs/manifests/{dataset}.json'
    if sha256(manifest_path) != run['manifest_sha256']:
        raise ValueError(f'Manifest does not match the scored run {dataset}/{tag}')
    manifest = read_json(manifest_path)
    records_path = ROOT / f'outputs/imported/{dataset}/{tag}/records.json'
    records = read_json(records_path)
    rows, missing = [], set()
    for item in manifest['discovery']:
        gt = manifest['class_names'][item['label']]
        pred = top1(records[item['key']])
        result = label(dataset, gt, pred)
        if result is None:
            missing.add((gt, pred))
            continue
        exact = pred is not None and norm(pred) == norm(gt)
        rows.append({'image_key': item['key'], 'ground_truth': gt, 'prediction': pred,
                     'automatic_status': 'exact_normalized_match' if exact else 'needs_semantic_review',
                     'human_category': result[0], 'evidence': result[1]})
    if missing:
        raise KeyError(f'{len(missing)} unlabeled pairs for {dataset}/{tag}: {sorted(missing)}')
    names = sorted({r['ground_truth'] for r in rows} | {r['prediction'] for r in rows if r['prediction']})
    emb = dict(zip(names, model.encode(names, normalize_embeddings=True)))
    by_cat = defaultdict(list)
    for r in rows:
        cos = float(np.dot(emb[r['ground_truth']], emb[r['prediction']])) if r['prediction'] else 0.0
        r['sbert_cosine'] = f'{cos:.4f}'
        r['reviewer'] = 'claude_ai_names_only_v1'
        by_cat[r['human_category']].append(cos)
    target = ROOT / f'outputs/audit/{dataset}_{tag}_name_audit_v1.csv'
    with target.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(r['human_category'] for r in rows)
    n = len(rows)
    stats = {c: {'images': counts.get(c, 0), 'percent': 100*counts.get(c, 0)/n,
                 'mean_sbert_cosine': float(np.mean(by_cat[c])) if by_cat[c] else None} for c in [D, S, R, W, U]}
    return {'images': n, 'records_sha256': sha256(records_path), 'output': str(target.relative_to(ROOT)),
            'categories': stats, 'strict_correct_percent': 100*counts[D]/n,
            'correct_or_synonym_percent': 100*(counts[D] + counts[S])/n,
            'exact_normalized_match_percent': 100*sum(r['automatic_status'] == 'exact_normalized_match' for r in rows)/n,
            'mean_sbert_cosine_all': float(np.mean([float(r['sbert_cosine']) for r in rows])),
            'nonexistent_name_images': sum(r['evidence'] == NONEXISTENT for r in rows),
            'distinct_names': len({r['prediction'] for r in rows})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='*', default=['pets/fresh', 'pets/fresh_meta_upstream', 'birds/fresh'],
                        help='dataset/tag pairs; runs without imported records are skipped')
    args = parser.parse_args()
    deny_network()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device='cpu', local_files_only=True)
    summary = {'method': __doc__.strip(), 'labeler': 'Claude (AI), names only, needs human spot-check', 'runs': {}}
    md = []
    for spec in args.runs:
        dataset, tag = spec.split('/')
        if not (ROOT / f'outputs/imported/{dataset}/{tag}/records.json').exists():
            print(f'skip {spec}: no imported records')
            continue
        s = summary['runs'][spec] = audit(dataset, tag, model)
        md.append(f'### {dataset.capitalize()}, `{tag}` ({s["images"]} ảnh discovery, {s["distinct_names"]} tên khác nhau)\n\n'
                  '| Loại | Số ảnh | % | Cosine SBERT TB với GT |\n|---|---:|---:|---:|')
        for c, title in [(D, 'Đúng'), (S, 'Đồng nghĩa'), (R, 'Rộng hơn'), (W, 'Sai'), (U, 'Chưa rõ')]:
            st = s['categories'][c]
            cosine = f'{st["mean_sbert_cosine"]:.3f}' if st['mean_sbert_cosine'] is not None else '—'
            md.append(f'| {title} | {st["images"]} | {st["percent"]:.1f} | {cosine} |')
        md.append('')
    write_json(ROOT / 'outputs/audit/fresh_name_audit_v1_summary.json', summary)
    (ROOT / 'outputs/audit/fresh_name_audit_v1_tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

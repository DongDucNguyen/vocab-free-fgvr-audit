"""Semantic audit of the author-published Qwen names (Pets 111, Birds 600 discovery images).

Fills the `pending` rows of outputs/audit/*_published_name_review.csv into new files
(*_published_name_audit_v1.csv); the original review CSVs are not modified.

Categories (judged from names only, not by looking at the image):
  dung        same name up to spelling/possessive/format, or with a generic word added
              ("Cat", "Dog", "Duck", sex/age qualifier) or the full official breed name
  dong_nghia  a different accepted name for the same taxon/breed (regional, older,
              scientific or more complete English name)
  rong_hon    correct but less specific than the ground-truth class (e.g. "Domestic Cat")
  sai         a different breed/species, or a name that does not appear to exist
  chua_ro     cannot be settled from names alone (GT is a genus, or the two names were
              one species under older taxonomy); needs the image or an expert
Labels were assigned by Claude (AI) from general taxonomic knowledge and must be
spot-checked by a person before publication.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import write_json, sha256, deny_network  # noqa: E402

D, S, R, W, U = 'dung', 'dong_nghia', 'rong_hon', 'sai', 'chua_ro'
NONEXISTENT = 'tên có vẻ không phải loài có thật'

PETS = {
    ('Abyssinian', 'Abyssinian Cat'): (D, 'thêm từ chung "Cat"'),
    ('Abyssinian', 'Domestic Cat'): (R, 'chỉ nói là mèo nhà'),
    ('Abyssinian', 'Somali Cat'): (W, 'Somali là giống lông dài gần Abyssinian nhưng là giống khác'),
    ('American Bulldog', 'American Staffordshire Terrier'): (W, 'giống khác'),
    ('American Bulldog', 'English Bulldog'): (W, 'giống khác'),
    ('American Bulldog', 'Labrador Retriever'): (W, 'giống khác'),
    ('American Pit Bull Terrier', 'American Staffordshire Terrier'): (W, 'giống rất gần, cùng dòng gốc, nhưng là giống được công nhận riêng'),
    ('American Pit Bull Terrier', 'Labrador Retriever'): (W, 'giống khác'),
    ('American Pit Bull Terrier', 'Vizsla'): (W, 'giống khác'),
    ('Basset Hound', 'Beagle'): (W, 'giống khác'),
    ('Beagle', 'Dachshund'): (W, 'giống khác'),
    ('Bengal', 'Bengal Cat'): (D, 'thêm từ chung "Cat"'),
    ('Birman', 'Ragdoll Cat'): (W, 'giống khác, ngoại hình gần'),
    ('Birman', 'Siamese'): (W, 'giống khác'),
    ('Birman', 'Siamese Cat'): (W, 'giống khác'),
    ('Bombay', 'Bombay Cat'): (D, 'thêm từ chung "Cat"'),
    ('Bombay', 'Domestic Cat'): (R, 'chỉ nói là mèo nhà'),
    ('Boxer', 'Boxer Dog'): (D, 'thêm từ chung "Dog"'),
    ('British Shorthair', 'British Shorthair Cat'): (D, 'thêm từ chung "Cat"'),
    ('Chihuahua', 'Jack Russell Terrier'): (W, 'giống khác'),
    ('English Cocker Spaniel', 'Cocker Spaniel'): (U, 'ở Anh là cùng giống; ở Mỹ "Cocker Spaniel" chỉ American Cocker'),
    ('German Shorthaired', 'Dalmatian'): (W, 'giống khác'),
    ('German Shorthaired', 'German Shorthaired Pointer'): (D, 'tên đầy đủ; GT bị cắt ngắn'),
    ('Havanese', 'Komondor'): (W, 'giống khác'),
    ('Miniature Pinscher', 'Dachshund'): (W, 'giống khác'),
    ('Newfoundland', 'Flat Coated Retriever'): (W, 'giống khác'),
    ('Newfoundland', 'Newfoundland Dog'): (D, 'thêm từ chung "Dog"'),
    ('Persian', 'Persian Cat'): (D, 'thêm từ chung "Cat"'),
    ('Pomeranian', 'Pomeranian Dog'): (D, 'thêm từ chung "Dog"'),
    ('Ragdoll', 'Ragdoll Cat'): (D, 'thêm từ chung "Cat"'),
    ('Ragdoll', 'Ragdoll Kitten'): (D, 'thêm từ chỉ tuổi "Kitten"'),
    ('Russian Blue', 'British Shorthair'): (W, 'giống khác'),
    ('Saint Bernard', 'St. Bernard'): (D, 'viết tắt "St."'),
    ('Samoyed', 'Samoyed Dog'): (D, 'thêm từ chung "Dog"'),
    ('Scottish Terrier', 'West Highland White Terrier'): (W, 'giống khác'),
    ('Siamese', 'Siamese Cat'): (D, 'thêm từ chung "Cat"'),
    ('Sphynx', 'Sphynx Cat'): (D, 'thêm từ chung "Cat"'),
    ('Staffordshire Bull Terrier', 'American Staffordshire Terrier'): (W, 'giống khác, ngoại hình gần'),
    ('Wheaten Terrier', 'Dog'): (R, 'chỉ nói là chó'),
    ('Wheaten Terrier', 'Goldendoodle'): (W, 'giống lai khác'),
    ('Wheaten Terrier', 'Soft Coated Wheaten Terrier'): (D, 'tên chính thức đầy đủ'),
}

FMT = 'khác cách viết/sở hữu cách'
BIRDS = {
    ('American-Three-toed Woodpecker', 'Three Toed Woodpecker'): (R, 'tên cũ trước khi tách loài (2003), nay gồm cả loài Á-Âu'),
    ('Anna Hummingbird', 'AnnaS Hummingbird'): (D, FMT),
    ('Artic Tern', 'Arctic Tern'): (D, 'GT viết sai chính tả "Artic"'),
    ('Baird Sparrow', 'Bairds Sparrow'): (D, FMT),
    ('Bewick Wren', 'BewickS Wren'): (D, FMT),
    ('Bohemian Waxwing', 'Eurasian Waxwing'): (S, 'cùng loài Bombycilla garrulus, tên ít dùng hơn'),
    ('Cardinal', 'Northern Cardinal'): (S, 'lớp "Cardinal" của CUB là Northern Cardinal'),
    ('Clark Nutcracker', 'ClarkS Nutcracker'): (D, FMT),
    ('Clark Nutcracker', 'Clarks Nutcracker'): (D, FMT),
    ('Eared Grebe', 'Black Necked Grebe'): (S, 'cùng loài Podiceps nigricollis, tên dùng ở Á-Âu'),
    ('Florida Jay', 'Florida Scrub Jay'): (S, 'tên hiện hành của cùng loài'),
    ('Frigatebird', 'Great Frigatebird'): (U, 'GT ở mức chi; dự đoán là một loài trong chi'),
    ('Frigatebird', 'Magnificent Frigatebird'): (U, 'GT ở mức chi; dự đoán là một loài trong chi'),
    ('Gadwall', 'Gadwall Anas Stefan'): (D, 'đúng loài nhưng thêm chuỗi nhiễu "Anas Stefan"'),
    ('Geococcyx', 'Greater Roadrunner'): (S, 'GT là tên chi; lớp này trong CUB là Greater Roadrunner'),
    ('Harris Sparrow', 'HarrisS Sparrow'): (D, FMT),
    ('Harris Sparrow', 'Harriss Sparrow'): (D, FMT),
    ('Heermann Gull', 'HeermannS Gull'): (D, FMT),
    ('Henslow Sparrow', 'Henslows Sparrow'): (D, FMT),
    ('Least Tern', 'Little Tern'): (U, 'từng được xếp cùng loài, nay tách thành hai loài'),
    ('Mallard', 'Female Mallard Duck'): (D, 'thêm giới tính và từ chung'),
    ('Mallard', 'Male Mallard Duck'): (D, 'thêm giới tính và từ chung'),
    ('Mallard', 'Mallard Duck'): (D, 'thêm từ chung "Duck"'),
    ('Mockingbird', 'Northern Mockingbird'): (S, 'lớp "Mockingbird" của CUB là Northern Mockingbird'),
    ('Myrtle Warbler', 'Yellow Rumped Warbler'): (R, 'Myrtle là nhóm phân loài của Yellow-rumped Warbler'),
    ('Nighthawk', 'Common Nighthawk'): (S, 'lớp "Nighthawk" của CUB là Common Nighthawk'),
    ('Pelagic Cormorant', 'Cormorant'): (R, 'chỉ nói là cốc'),
    ('Ringed Kingfisher', 'Ceryle Torquata'): (S, 'tên khoa học cũ (nay Megaceryle torquata)'),
    ('Sayornis', 'Eastern Phoebe'): (U, 'GT ở mức chi; dự đoán là một loài trong chi'),
    ('Tree Sparrow', 'American Tree Sparrow'): (S, 'lớp "Tree Sparrow" của CUB là American Tree Sparrow'),
    ('Whip-poor Will', 'Whip Poor Wil'): (D, 'đúng loài, thiếu một chữ "l"'),
    ('White Pelican', 'American White Pelican'): (S, 'tên đầy đủ của cùng loài'),
    ('White-breasted Kingfisher', 'White Throated Kingfisher'): (S, 'cùng loài Halcyon smyrnensis'),
    ('Wilson Warbler', 'WilsonS Warbler'): (D, FMT),
    ('Winter Wren', 'Eurasian Wren'): (U, 'cùng một loài theo phân loại cũ (trước 2010), nay tách'),
    ('Nelson-Sharp-tailed Sparrow', 'Saltmarsh Sparrow'): (W, 'loài chị em, tách năm 1995'),
    ('Red-legged Kittiwake', 'Black Legged Kittiwake'): (W, 'loài khác cùng chi'),
    ('Red-legged Kittiwake', 'Black-legged Kittiwake'): (W, 'loài khác cùng chi'),
}
for pred in ['Gemin Dust-eater White-eye', 'Masked Shama', 'Yellow Crowned Shama', 'Village Weaver Starling',
             'Light Footed Gull', 'Chestnut Capped Swallow', 'Franklin S Gull']:
    BIRDS[('*', pred)] = (W, NONEXISTENT if pred != 'Franklin S Gull' else 'loài khác (Franklin\'s Gull)')


def label(dataset, gt, pred):
    table = PETS if dataset == 'pets' else BIRDS
    if (gt, pred) in table:
        return table[(gt, pred)]
    if ('*', pred) in table:
        return table[('*', pred)]
    if dataset == 'birds':
        # Every remaining Birds pair was reviewed and is a different species.
        return (W, 'loài khác')
    raise KeyError((gt, pred))


def main():
    deny_network()
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(ROOT/'assets/models/all-mpnet-base-v2'), device='cpu', local_files_only=True)
    summary = {'method': __doc__.strip(), 'labeler': 'Claude (AI), names only, needs human spot-check', 'datasets': {}}
    md = []
    for dataset in ['pets', 'birds']:
        source = ROOT/f'outputs/audit/{dataset}_published_name_review.csv'
        rows = list(csv.DictReader(source.open(encoding='utf-8-sig')))
        names = sorted({r['ground_truth'] for r in rows} | {r['prediction'] for r in rows})
        emb = dict(zip(names, model.encode(names, normalize_embeddings=True)))
        out = []
        by_cat = defaultdict(list)
        for r in rows:
            if r['automatic_status'] == 'exact_normalized_match':
                cat, note = D, 'khớp GT sau chuẩn hóa'
            else:
                cat, note = label(dataset, r['ground_truth'], r['prediction'])
            cos = float(np.dot(emb[r['ground_truth']], emb[r['prediction']]))
            by_cat[cat].append(cos)
            out.append(dict(r, human_category=cat, evidence=note, sbert_cosine=f'{cos:.4f}',
                            reviewer='claude_ai_names_only_v1'))
        target = ROOT/f'outputs/audit/{dataset}_published_name_audit_v1.csv'
        with target.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
        counts = Counter(r['human_category'] for r in out)
        n = len(out)
        stats = {c: {'images': counts.get(c, 0), 'percent': 100*counts.get(c, 0)/n,
                     'mean_sbert_cosine': float(np.mean(by_cat[c])) if by_cat[c] else None}
                 for c in [D, S, R, W, U]}
        lenient = counts[D] + counts[S]
        summary['datasets'][dataset] = {
            'images': n, 'source_sha256': sha256(source), 'output': str(target.relative_to(ROOT)),
            'categories': stats,
            'strict_correct_percent': 100*counts[D]/n,
            'correct_or_synonym_percent': 100*lenient/n,
            'exact_normalized_match_percent': 100*sum(r['automatic_status'] == 'exact_normalized_match' for r in rows)/n,
            'mean_sbert_cosine_all': float(np.mean([float(r['sbert_cosine']) for r in out])),
            'nonexistent_name_images': sum(r['evidence'] == NONEXISTENT for r in out)}
        md.append(f'### {dataset.capitalize()} ({n} ảnh discovery)\n\n| Loại | Số ảnh | % | Cosine SBERT TB với GT |\n|---|---:|---:|---:|')
        for c, title in [(D, 'Đúng'), (S, 'Đồng nghĩa'), (R, 'Rộng hơn'), (W, 'Sai'), (U, 'Chưa rõ')]:
            s = stats[c]
            cosine = f'{s["mean_sbert_cosine"]:.3f}' if s['mean_sbert_cosine'] is not None else '—'
            md.append(f'| {title} | {s["images"]} | {s["percent"]:.1f} | {cosine} |')
        md.append('')
    write_json(ROOT/'outputs/audit/published_name_audit_v1_summary.json', summary)
    (ROOT/'outputs/audit/published_name_audit_v1_tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))
    for ds, s in summary['datasets'].items():
        print(ds, {k: round(v, 2) if isinstance(v, float) else v for k, v in s.items() if k not in ('categories', 'source_sha256')})


if __name__ == '__main__':
    main()

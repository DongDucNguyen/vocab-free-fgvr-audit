"""Flowers synonym list v3 (image-faithful): v2 + all reviewer verdicts, including the ones made
by looking at the photos ('[THEO ẢNH]'). Built by pilot_b/review_v3.py from
outputs/review/reviewed/flowers_synonyms_review_reviewed_v2.csv."""
from .flowers_synonyms_v2 import FLOWERS as V2
from .review_v3 import FLOWERS_CSV, apply_flowers, read_rows

FLOWERS, CHANGES = apply_flowers(V2, read_rows(FLOWERS_CSV), image_based=True)

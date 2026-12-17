"""Flowers synonym list v3_label: v2 + only the reviewer verdicts that are not based on the photos,
i.e. names stay judged against the nominal class taxon. Sensitivity variant of v3."""
from .flowers_synonyms_v2 import FLOWERS as V2
from .review_v3 import FLOWERS_CSV, apply_flowers, read_rows

FLOWERS, CHANGES = apply_flowers(V2, read_rows(FLOWERS_CSV), image_based=False)

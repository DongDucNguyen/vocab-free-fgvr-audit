"""Cars synonym list v3: v2 + reviewer verdicts (6 classes changed). Built by pilot_b/review_v3.py
from outputs/review/reviewed/cars_synonyms_review_DA_DUYET.csv."""
from .cars_synonyms_v2 import CARS as V2
from .review_v3 import CARS_CSV, apply_cars, read_rows

CARS, CHANGES = apply_cars(V2, read_rows(CARS_CSV))

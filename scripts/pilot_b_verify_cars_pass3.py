"""Cars cross-check pass 3: for classes the search-based passes could not settle, read
explicitly named enwiki generation articles (titles chosen by hand; redirects followed,
missing titles ignored) and compare every infobox span with the v1 generation range."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))
from pilot_a.common import read_json, write_json  # noqa: E402
from pilot_b.cars_synonyms import CARS  # noqa: E402
from pilot_b.matching import cnorm  # noqa: E402
import pilot_b_verify_wiki as V  # noqa: E402

TITLES = {
    'Acura RL Sedan 2012': ['Acura RL'], 'Acura ZDX Hatchback 2012': ['Acura ZDX', 'Acura ZDX (2009)'],
    'Aston Martin Virage Convertible 2012': ['Aston Martin Virage (2011)'], 'Aston Martin Virage Coupe 2012': ['Aston Martin Virage (2011)'],
    'Audi TTS Coupe 2012': ['Audi TT (8J)', 'Audi TT'], 'Audi TT Hatchback 2011': ['Audi TT (8J)', 'Audi TT'],
    'Audi TT RS Coupe 2012': ['Audi TT (8J)', 'Audi TT'], 'Audi V8 Sedan 1994': ['Audi V8'],
    'BMW 1 Series Coupe 2012': ['BMW 1 Series (E87)'], 'BMW 3 Series Wagon 2012': ['BMW 3 Series (E90)'],
    'BMW M3 Coupe 2012': ['BMW 3 Series (E90)', 'BMW M3'], 'Bentley Continental Supersports Conv. Convertible 2012': ['Bentley Continental GT'],
    'Bugatti Veyron 16.4 Convertible 2009': ['Bugatti Veyron'], 'Bugatti Veyron 16.4 Coupe 2009': ['Bugatti Veyron'],
    'Chevrolet Silverado 1500 Hybrid Crew Cab 2012': ['Chevrolet Silverado (second generation)'],
    'Chevrolet Silverado 1500 Extended Cab 2012': ['Chevrolet Silverado (second generation)'],
    'Chevrolet Silverado 1500 Regular Cab 2012': ['Chevrolet Silverado (second generation)'],
    'Chevrolet Silverado 1500 Classic Extended Cab 2007': ['Chevrolet Silverado (first generation)'],
    'Chevrolet Express Cargo Van 2007': ['Chevrolet Express'], 'Chevrolet Express Van 2007': ['Chevrolet Express'],
    'GMC Savana Van 2012': ['Chevrolet Express'], 'Chevrolet Monte Carlo Coupe 2007': ['Chevrolet Monte Carlo'],
    'Chrysler Aspen SUV 2009': ['Chrysler Aspen'], 'Chrysler PT Cruiser Convertible 2008': ['Chrysler PT Cruiser'],
    'Dodge Caliber Wagon 2012': ['Dodge Caliber'], 'Dodge Caliber Wagon 2007': ['Dodge Caliber'],
    'Dodge Ram Pickup 3500 Crew Cab 2010': ['Ram pickup (fourth generation)', 'Dodge Ram (fourth generation)'],
    'Dodge Sprinter Cargo Van 2009': ['Mercedes-Benz Sprinter'], 'Mercedes-Benz Sprinter Van 2012': ['Mercedes-Benz Sprinter'],
    'Dodge Charger Sedan 2012': ['Dodge Charger (LD)', 'Dodge Charger (LX)'],
    'FIAT 500 Abarth 2012': ['Fiat 500 (2007)', 'Abarth 500'], 'FIAT 500 Convertible 2012': ['Fiat 500 (2007)'],
    'Ferrari 458 Italia Convertible 2012': ['Ferrari 458'], 'Ford Mustang Convertible 2007': ['Ford Mustang (fifth generation)'],
    'Ford F-150 Regular Cab 2012': ['Ford F-Series (twelfth generation)'],
    'Ford Focus Sedan 2007': ['Ford Focus (first generation)', 'Ford Focus (North America)'],
    'Ford Fiesta Sedan 2012': ['Ford Fiesta (sixth generation)'], 'Hyundai Veracruz SUV 2012': ['Hyundai Veracruz'],
    'Hyundai Elantra Touring Hatchback 2012': ['Hyundai i30 (FD)', 'Hyundai i30'],
    'Infiniti G Coupe IPL 2012': ['Nissan Skyline (V36)', 'Infiniti G'], 'Infiniti QX56 SUV 2011': ['Infiniti QX80', 'Nissan Patrol (Y62)'],
    'Jaguar XK XKR 2012': ['Jaguar XK (X150)'], 'Jeep Wrangler SUV 2012': ['Jeep Wrangler (JK)'],
    'Jeep Liberty SUV 2012': ['Jeep Liberty (KK)', 'Jeep Liberty'], 'Jeep Grand Cherokee SUV 2012': ['Jeep Grand Cherokee (WK2)'],
    'Lamborghini Gallardo LP 570-4 Superleggera 2012': ['Lamborghini Gallardo'], 'Maybach Landaulet Convertible 2012': ['Maybach 57 and 62'],
    'McLaren MP4-12C Coupe 2012': ['McLaren 12C'], 'Mercedes-Benz SL-Class Coupe 2009': ['Mercedes-Benz SL-Class (R230)'],
    'Mercedes-Benz E-Class Sedan 2012': ['Mercedes-Benz E-Class (W212)'],
    'Mitsubishi Lancer Sedan 2012': ['Mitsubishi Galant Fortis', 'Mitsubishi Lancer (ninth generation)'],
    'Plymouth Neon Coupe 1999': ['Dodge Neon', 'Chrysler Neon'], 'Ram CV Cargo Van Minivan 2012': ['Ram C/V', 'Dodge Caravan'],
    'Rolls-Royce Phantom Sedan 2012': ['Rolls-Royce Phantom VII'], 'Spyker C8 Convertible 2009': ['Spyker C8'],
    'Spyker C8 Coupe 2009': ['Spyker C8'], 'Tesla Model S Sedan 2012': ['Tesla Model S'],
    'Toyota Camry Sedan 2012': ['Toyota Camry (XV50)'], 'Toyota Corolla Sedan 2012': ['Toyota Corolla (E140)', 'Toyota Corolla (E150)'],
    'Volkswagen Golf Hatchback 2012': ['Volkswagen Golf Mk6'], 'Volkswagen Golf Hatchback 1991': ['Volkswagen Golf Mk2'],
    'Volvo XC90 SUV 2007': ['Volvo XC90 (first generation)', 'Volvo XC90'],
}


def main():
    report = read_json(V.OUT/'wiki_check_cars_v1.json')
    by = {e['class']: e for e in CARS}
    pages = {}
    titles = sorted({t for ts in TITLES.values() for t in ts})
    for batch in V.chunks(titles, 8):
        data = V.get(V.WP, {'action': 'query', 'prop': 'revisions', 'rvprop': 'content', 'rvslots': 'main',
                            'titles': '|'.join(batch), 'redirects': 1, 'format': 'json'})['query']
        mapping = {t: t for t in batch}
        for kind in ('normalized', 'redirects'):
            for step in data.get(kind, []):
                for t, cur in mapping.items():
                    if cur == step['from']:
                        mapping[t] = step['to']
        found = {p['title']: p for p in data['pages'].values() if 'missing' not in p}
        for t, final in mapping.items():
            if final in found:
                pages[t] = (final, found[final].get('revisions', [{}])[0].get('slots', {}).get('main', {}).get('*', ''))
    for row in report:
        if row['class'] not in TITLES:
            continue
        e = by[row['class']]
        lo, hi = e['years']
        spans, used = [], []
        for t in TITLES[row['class']]:
            if t in pages:
                final, text = pages[t]
                used.append(final)
                for b in V.infoboxes(text):
                    spans += [list(s) for s in V.spans(b.get('production', '')) + V.spans(b.get('model_years', ''))]
                compact = cnorm(text).replace(' ', '')
                row.setdefault('pass3_twins', {}).update({tw: tw in compact for tw in e['twins']})
        match = [s for s in spans if abs(s[0] - lo) <= 1 and abs(s[1] - hi) <= 1]
        row['pass3'] = {'articles': used, 'spans': sorted({tuple(s) for s in spans}),
                        'range_check': 'khop' if match else ('lech' if spans else 'khong_doc_duoc'), 'matched_span': match[0] if match else None}
        print(f"{row['class'][:48]:48s} v1 {e['years']} -> {row['pass3']['range_check']} {used} {row['pass3']['spans'][:8]}", flush=True)
    write_json(V.OUT/'wiki_check_cars_v1.json', report)
    print(V.STATS)


if __name__ == '__main__':
    main()

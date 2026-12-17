"""Pilot C, medicinal plants (vnmed v1): CLIP baselines, FiNDR with fresh Qwen2.5-VL names, name check.

Uses the manifests written by scripts/vnmed_prepare.py (protocol configs/vnmed_v1.json).
Stages:
  clip     zero-shot CLIP B/16 on the test set with GT names written three ways: Latin; English
           where the species has one (else Latin); first Vietnamese name. No API.
  meta     metadata calls (upstream rule: first, middle, last discovery image of `balanced3`)
           plus 9 stability calls on 3 random classes; needs --send and OPENROUTER_API_KEY.
  main     one request per discovery image of the union of both scenarios (resumable).
  import   strict JSON parsing into records per scenario.
  eval     FiNDR scoring (pilot_a.run_local logic: L/14 votes, B/16 + 10 augmentation seeds,
           alpha 0.7), cACC/sACC/NMI/ARI vs Latin GT names, plus multi-name sACC
           (max cosine over Latin, Latin synonyms, English and Vietnamese names).
  names    name check per discovery image: exact match (after normalising) with the Latin name,
           a Latin synonym, the English name or a Vietnamese name; else same genus; else other.
  report   tables for week4.
--dataset plantnet runs the same stages on the Pl@ntNet-300K control (scripts/plantnet_prepare.py,
configs/plantnet_v1.json, outputs/plantnet/); there the GT has no Vietnamese names and the name check
also accepts any English vernacular name from GBIF (category dung_ten_anh_khac).
"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, top1, vocabulary, deny_network  # noqa: E402
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_json_response, parse_name  # noqa: E402

SEED = 20261206
SCENARIOS = ['balanced3', 'longtail']
OUT = ROOT / 'outputs/vnmed'
NAMES = ROOT / 'datasets/vn_medicinal/names.csv'
PROTOCOL = ROOT / 'configs/vnmed_v1.json'
PREFIX = 'vnmed'
DATASETS = {'vnmed': (ROOT / 'outputs/vnmed', ROOT / 'datasets/vn_medicinal/names.csv', ROOT / 'configs/vnmed_v1.json'),
            'plantnet': (ROOT / 'outputs/plantnet', ROOT / 'datasets/plantnet300k/names.csv', ROOT / 'configs/plantnet_v1.json')}


def configure(dataset):
    global OUT, NAMES, PROTOCOL, PREFIX
    OUT, NAMES, PROTOCOL = DATASETS[dataset]
    PREFIX = dataset


def manifest(scenario):
    return read_json(ROOT / f'outputs/manifests/{PREFIX}_{scenario}.json')


def name_table():
    protocol = read_json(PROTOCOL)
    rows = {r['speciesKey']: r for r in csv.DictReader(NAMES.open(encoding='utf-8-sig'))}
    out = []
    for s in protocol['species']:
        r = rows[s['speciesKey']]
        split = lambda x: [v.strip() for v in x.split('|') if v.strip()]
        out.append({'latin': r['latin'], 'genus': r['genus'], 'family': r['family'], 'english': r['english'],
                    'synonyms': split(r['latin_synonyms']), 'vietnamese': split(r['vietnamese']),
                    'english_all': split(r.get('english_all', ''))})
    return out


def norm(x):
    return re.sub(r'[^0-9a-zà-ỹđ]', '', x.lower())


def clip_baselines(args):
    deny_network()
    import numpy as np
    import torch
    from pilot_a.run_local import load_clip, text_features, image_features, transforms_for, cache_tensor
    from pilot_a.metrics import clustering_accuracy
    m = manifest('balanced3')
    table = name_table()
    labels = np.array([r['label'] for r in m['test']])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    variants = {'latin': [t['latin'] for t in table],
                'english_else_latin': [t['english'] or t['latin'] for t in table]}
    if all(t['vietnamese'] for t in table):
        variants['vietnamese_first'] = [t['vietnamese'][0] for t in table]
    result = {}
    with torch.inference_mode():
        model = load_clip('ViT-B/16', device)
        test = cache_tensor(OUT / 'features/test_B16.pt', lambda: image_features(
            model, m['test'], transforms_for('vnmed'), device, 32)).to(device)
        for name, names in variants.items():
            pred = (test @ text_features(model, names, device).T).argmax(1).cpu().numpy()
            result[name] = {'exact_top1_accuracy': 100*float((pred == labels).mean()),
                            'cACC': 100*clustering_accuracy(pred, labels)}
    result['species_with_english_name'] = sum(bool(t['english']) for t in table)
    write_json(OUT / 'clip_baselines.json', result)
    print(json.dumps(result, indent=1))


def client(args):
    from scripts.send_vlm_openrouter import image_part, with_retry
    key = os.environ.get('OPENROUTER_API_KEY')
    if args.send and not key:
        sys.exit('Set OPENROUTER_API_KEY in the environment first; it is never stored in files.')
    return image_part, (lambda messages: with_retry(messages, key, args))


def meta(args):
    rows = manifest('balanced3')['discovery']
    rng = random.Random(f'{SEED}:meta')
    labels = sorted({r['label'] for r in rows})
    triples = [('upstream_first_middle_last', [rows[0], rows[len(rows)//2], rows[-1]])]
    for i in range(9):
        triples.append((f'stability_{i+1}', [rng.choice([r for r in rows if r['label'] == lab]) for lab in rng.sample(labels, 3)]))
    print(f'{len(triples)} meta requests')
    if not args.send:
        return print('Dry run: nothing sent.')
    image_part, call = client(args)
    path = OUT / 'meta_calls.json'
    done = read_json(path) if path.exists() else {}
    for name, triple in triples:
        if name in done:
            continue
        response = call([{'role': 'user', 'content': [image_part(ROOT / r['path']) for r in triple] +
                          [{'type': 'text', 'text': META_PROMPT}]}])
        try:
            parsed = parse_json_response(response['raw_text'])
            parsed = parsed if isinstance(parsed, dict) and set(parsed) == set(META_FIELDS) else None
        except ValueError:
            parsed = None
        done[name] = {'image_keys': [r['key'] for r in triple], 'parsed': parsed, 'response': response}
        write_json(path, done)
        print(' ', name, parsed and f"{parsed['category_singular']} / {parsed['unit_singular']} / {parsed['expert_name']}")
    if done['upstream_first_middle_last']['parsed'] is None:
        sys.exit('Upstream-rule meta answer did not parse.')
    write_json(OUT / 'meta.json', done['upstream_first_middle_last']['parsed'])


def main_stage(args):
    meta = read_json(OUT / 'meta.json')
    expert = f"You are a professional {meta['expert_name']} and an expert in {meta['category_singular']} classification.\n    "
    prompt = (f"What is the exact {meta['category_singular']} {meta['unit_singular']} in the provided image?"
              '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.')
    rows = {r['key']: r for s in SCENARIOS for r in manifest(s)['discovery']}
    path = OUT / 'responses.json'
    responses = read_json(path) if path.exists() else {}
    todo = [r for k, r in sorted(rows.items()) if k not in responses]
    if args.redo_failed:
        todo += [rows[k] for k, v in responses.items() if k in rows and not ok(v['raw_text'])]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f'{len(rows)} discovery images, {len(responses)} saved, {len(todo)} to send')
    if not args.send:
        return print('Dry run: nothing sent.')
    image_part, call = client(args)
    write_json(OUT / 'run_provenance.json', {'model': 'qwen/qwen2.5-vl-72b-instruct', 'system': expert, 'prompt': prompt,
                                             'protocol_sha256': sha256(PROTOCOL), 'meta_sha256': sha256(OUT / 'meta.json')})
    for n, row in enumerate(todo, 1):
        responses[row['key']] = call([{'role': 'developer', 'content': expert},
                                      {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, image_part(ROOT / row['path'])]}])
        write_json(path, responses)
        if n % 25 == 0 or n == len(todo):
            print(f'  {n}/{len(todo)}; last {responses[row["key"]]["raw_text"][:70]!r}', flush=True)


def ok(text):
    try:
        parse_name(text)
        return True
    except (ValueError, TypeError):
        return False


def import_stage(args):
    responses = read_json(OUT / 'responses.json')
    for scenario in SCENARIOS:
        records, failures = {}, []
        for row in manifest(scenario)['discovery']:
            raw = responses[row['key']]['raw_text']
            try:
                name, good = parse_name(raw), True
            except (ValueError, TypeError) as error:
                name, good = None, False
                failures.append({'key': row['key'], 'error': str(error), 'raw': raw[:200]})
            records[row['key']] = {'guessed_classnames': {'1': name} if good else {}, 'model_main_success': good,
                                   'model_service_success': good, 'model_main_response': raw}
        write_json(OUT / scenario / 'parse_audit.json', {'total': len(records), 'failures': failures})
        if failures:
            sys.exit(f'{len(failures)} parse failures in {scenario}: run main --redo-failed --send')
        write_json(OUT / scenario / 'records.json', records)
        print(scenario, len(records), 'records')


def evaluate(args):
    deny_network()
    import numpy as np
    import torch
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    from sentence_transformers import SentenceTransformer
    from pilot_a.run_local import load_clip, text_features, image_features, augmented_features, transforms_for, cache_tensor, combine
    from pilot_a.metrics import clustering_accuracy, semantic_score
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    table = name_table()
    semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
    for scenario in SCENARIOS:
        m = manifest(scenario)
        records = read_json(OUT / scenario / 'records.json')
        names, gt = vocabulary(records), m['class_names']
        labels = np.array([r['label'] for r in m['test']])
        pred_sem = semantic.encode(names, normalize_embeddings=True)
        gt_sem = semantic.encode(gt, normalize_embeddings=True)
        alt = [[t['latin']] + t['synonyms'] + ([t['english']] if t['english'] else []) + t['vietnamese'] for t in table]
        alt_sem = [semantic.encode(a, normalize_embeddings=True) for a in alt]
        feat = OUT / 'features' / scenario
        with torch.inference_mode():
            voter = load_clip('ViT-L/14', device)
            votes = cache_tensor(feat / 'discovery_L14.pt', lambda: image_features(voter, m['discovery'], transforms_for('vnmed'), device, 1))
            vote_text = text_features(voter, names, device)
            assignments = torch.cat([(row.unsqueeze(0).to(device) @ vote_text.T).argmax(1) for row in votes])
            del voter
            torch.cuda.empty_cache()
            base = load_clip('ViT-B/16', device)
            text = text_features(base, names, device)
            test = cache_tensor(OUT / 'features/test_B16.pt', lambda: image_features(base, m['test'], transforms_for('vnmed'), device, 32)).to(device)
            runs = []
            for seed in range(1, 11):
                views = cache_tensor(feat / f'discovery_B16_views_seed{seed}.pt', lambda: augmented_features(
                    base, m['discovery'], 'vnmed', device, 32, seed)).to(device)
                classifier, selected = combine(text, views, assignments)
                prediction = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
                # multi-name sACC: per test image, max cosine between predicted name and any name of its GT class
                multi = float(np.mean([float(np.max(alt_sem[y] @ pred_sem[p])) for p, y in zip(prediction, labels)]))
                runs.append({'seed': seed, 'cACC': 100*clustering_accuracy(prediction, labels),
                             'sACC': 100*semantic_score(prediction, labels, pred_sem, gt_sem), 'sACC_multi': 100*multi,
                             'NMI': 100*normalized_mutual_info_score(labels, prediction),
                             'ARI': 100*adjusted_rand_score(labels, prediction), 'selected_names': int(len(selected))})
            del base
            torch.cuda.empty_cache()
        summary = {'scenario': scenario, 'discovery_images': len(m['discovery']), 'test_images': len(m['test']),
                   'candidate_names': len(names), 'runs': runs,
                   'metrics': {k: {'mean': float(np.mean([r[k] for r in runs])), 'std_sample': float(np.std([r[k] for r in runs], ddof=1))}
                               for k in ['cACC', 'sACC', 'sACC_multi', 'NMI', 'ARI']},
                   'manifest_sha256': sha256(ROOT / f'outputs/manifests/{PREFIX}_{scenario}.json'),
                   'records_sha256': sha256(OUT / scenario / 'records.json'), 'network_disabled': True}
        write_json(OUT / scenario / 'summary.json', summary)
        write_json(OUT / scenario / 'vocabulary.json', {'candidates': names})
        print(scenario, {k: round(v['mean'], 2) for k, v in summary['metrics'].items()})


def check_names(args):
    table = name_table()
    for scenario in SCENARIOS:
        m = manifest(scenario)
        records = read_json(OUT / scenario / 'records.json')
        rows, counts = [], {}
        for r in m['discovery']:
            t, pred = table[r['label']], top1(records[r['key']])
            n = norm(pred)
            if n == norm(t['latin']):
                cat = 'dung_latin'
            elif any(n == norm(s) for s in t['synonyms']):
                cat = 'dung_ten_dong_nghia_latin'
            elif t['english'] and n == norm(t['english']):
                cat = 'dung_ten_anh'
            elif any(n == norm(v) for v in t['vietnamese']):
                cat = 'dung_ten_viet'
            elif any(n == norm(v) for v in t['english_all']):
                cat = 'dung_ten_anh_khac'
            elif pred.split()[0].lower() == t['genus'].lower():
                cat = 'dung_chi'
            else:
                cat = 'khac'
            counts[cat] = counts.get(cat, 0) + 1
            rows.append({'image_key': r['key'], 'latin_gt': t['latin'], 'english_gt': t['english'], 'prediction': pred, 'category': cat})
        with (OUT / scenario / 'name_check.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        write_json(OUT / scenario / 'name_check_summary.json', {'images': len(rows), 'counts': counts,
                   'percent': {k: 100*v/len(rows) for k, v in counts.items()},
                   'note': 'Automatic exact matching only; "khac" includes English common names missing from the table. Needs a human sample check.'})
        print(scenario, {k: f'{100*v/len(rows):.1f}%' for k, v in sorted(counts.items())})


def report(args):
    clip = read_json(OUT / 'clip_baselines.json')
    calls = read_json(OUT / 'meta_calls.json')
    responses = read_json(OUT / 'responses.json')
    cost = sum(r.get('usage', {}).get('cost', 0) for r in responses.values()) + \
        sum(c['response'].get('usage', {}).get('cost', 0) for c in calls.values())
    variety = {}
    for c in calls.values():
        p = c['parsed']
        k = f"{p['category_singular']} / {p['unit_singular']} / {p['expert_name']}" if p else 'không parse được'
        variety[k] = variety.get(k, 0) + 1
    md = ['### Mốc CLIP B/16 zero-shot trên test (dùng tên đúng)', '',
          '| Cách viết tên lớp | Top-1 | cACC |', '|---|---:|---:|']
    for k, title in [('latin', 'Latin'), ('english_else_latin', 'Tiếng Anh (nếu có, không thì Latin)'), ('vietnamese_first', 'Tên Việt đầu tiên')]:
        if k in clip:
            md.append(f"| {title} | {clip[k]['exact_top1_accuracy']:.2f} | {clip[k]['cACC']:.2f} |")
    md += ['', f"Số loài có tên tiếng Anh: {clip['species_with_english_name']}/100. Bộ: {PREFIX}.", '',
           '### FiNDR với tên Qwen sinh mới', '',
           '| Tập khám phá | Ảnh KP | Tên ứng viên | cACC | sACC (Latin) | sACC đa tên | NMI | Tên đúng (mọi loại) | Đúng chi |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    data = {'clip': clip, 'meta_variety': variety, 'cost_usd': cost, 'requests': len(responses) + len(calls), 'scenarios': {}}
    for s in SCENARIOS:
        sm = read_json(OUT / s / 'summary.json')
        nc = read_json(OUT / s / 'name_check_summary.json')['percent']
        right = sum(v for k, v in nc.items() if k.startswith('dung_') and k != 'dung_chi')
        data['scenarios'][s] = {'summary': sm['metrics'], 'name_check': nc}
        x = sm['metrics']
        md.append(f"| `{s}` | {sm['discovery_images']} | {sm['candidate_names']} | {x['cACC']['mean']:.2f} ± {x['cACC']['std_sample']:.2f} | "
                  f"{x['sACC']['mean']:.2f} | {x['sACC_multi']['mean']:.2f} | {x['NMI']['mean']:.2f} | {right:.1f}% | {nc.get('dung_chi', 0):.1f}% |")
    md += ['', 'Metadata (10 lần gọi): ' + ', '.join(f'{k}: {v}' for k, v in sorted(variety.items(), key=lambda x: -x[1])),
           '', f'Chi phí API: {cost:.4f} USD cho {len(responses) + len(calls)} request.']
    write_json(OUT / 'report.json', data)
    (OUT / 'tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['clip', 'meta', 'main', 'import', 'eval', 'names', 'report'])
    parser.add_argument('--dataset', choices=sorted(DATASETS), default='vnmed')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--redo-failed', action='store_true')
    parser.add_argument('--retries', type=int, default=12)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    configure(args.dataset)
    {'clip': clip_baselines, 'meta': meta, 'main': main_stage, 'import': import_stage, 'eval': evaluate,
     'names': check_names, 'report': report}[args.stage](args)


if __name__ == '__main__':
    main()

"""Prepare/import VLM jobs; this module never sends requests.

The structured output addition replaces upstream's text-only service-model call.
It is an explicitly documented protocol variation, not an exact prompt replay.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from .common import ROOT, read_json, write_json, sha256, deny_network

META_PROMPT = """You are given a set of images representing a specific object category. Analyze these images and provide information about the main object in the images:
1. The category describing these specific objects (sungular and plural forms).
2. The word typically used to describe a unit (or a sub-category) of this category, to distinct such specific similar objects (singular and plural forms).
3. The word typically used to describe an recognized expert or professional who studied this category and is able to easily distinct its units.

Please provide this information in this specific format as a JSON object with the following fields:
{
    "category_singular": "<category_singular>",
    "category_plural": "<category_plural>",
    "unit_singular": "<unit_singular>",
    "unit_plural": "<unit_plural>",
    "expert_name": "<expert_name>"
}

Do not provide any additional word or information.
"""
META_FIELDS = ['category_singular', 'category_plural', 'unit_singular', 'unit_plural', 'expert_name']


def parse_json_response(text):
    if not isinstance(text, str):
        raise ValueError('Raw response must be a string')
    text = text.strip()
    match = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S)
    if match:
        text = match.group(1)
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError('Duplicate JSON key')
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=unique)


def parse_name(raw):
    obj = parse_json_response(raw)
    if not isinstance(obj, dict) or set(obj) != {'class_name'}:
        raise ValueError('Expected exactly one class_name field')
    name = obj['class_name']
    if not isinstance(name, str):
        raise ValueError('class_name must be a string')
    name = ' '.join(name.split())
    if not name or len(name) > 180 or any(x in name for x in ['\x00', '<', '>', '{', '}', '\\']):
        raise ValueError('Invalid class_name')
    return name


def plan(dataset):
    manifest_path = ROOT / f'outputs/manifests/{dataset}.json'
    manifest = read_json(manifest_path)
    rows = manifest['discovery']
    directory = ROOT / f'outputs/vlm_pending/{dataset}'
    private = {hashlib.sha256((dataset + ':' + r['key']).encode()).hexdigest()[:24]: r for r in rows}
    write_json(directory / 'local_image_map.json', private)
    ids = list(private)
    write_json(directory / 'meta_job.json', {
        'status': 'pending_not_sent', 'model': 'qwen/qwen2.5-vl-72b-instruct',
        'custom_id': f'{dataset}_meta', 'image_ids': [ids[0], ids[len(ids)//2], ids[-1]],
        'prompt': META_PROMPT,
        'transport_note': 'Resolve IDs locally to image bytes. Send no filenames, paths, labels or dataset names.',
    })
    write_json(directory / 'plan.json', {
        'status': 'awaiting_vlm_api_later', 'api_calls_made': 0, 'meta_calls': 1, 'main_calls': len(rows),
        'service_api_calls': 0, 'manifest_sha256': sha256(manifest_path),
        'protocol': 'upstream_basic_expert_plus_structured_output_v1',
        'difference': 'Adds JSON output constraint to main VLM prompt; replaces separate service-model inference with strict local parsing.',
        'instruction': 'Run build-main after importing the VLM meta response. API execution is deliberately absent from this local package.'})
    print(f'Prepared {dataset}: 1 metadata + {len(rows)} image jobs, none sent', flush=True)


def jobs_dir(dataset, variant=None):
    """Main-job folder: the default run, or variants/<name> for a declared variant (never overwrites the default)."""
    directory = ROOT / f'outputs/vlm_pending/{dataset}'
    if variant is None:
        return directory
    if not re.fullmatch(r'[A-Za-z0-9_-]+', variant):
        raise ValueError('Invalid variant name')
    return directory / 'variants' / variant


def build_main(dataset, meta_path, variant=None):
    meta = read_json(meta_path)
    if set(meta) != set(META_FIELDS) or any(not isinstance(meta[k], str) or not meta[k].strip() or len(meta[k]) > 120 for k in META_FIELDS):
        raise ValueError('Invalid VLM metadata')
    directory = ROOT / f'outputs/vlm_pending/{dataset}'
    private = read_json(directory / 'local_image_map.json')
    expert = f"You are a professional {meta['expert_name']} and an expert in {meta['category_singular']} classification.\n    "
    original = f"What is the exact {meta['category_singular']} {meta['unit_singular']} in the provided image?"
    prompt = original + '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.'
    jobs = [{'custom_id': key, 'model': 'qwen/qwen2.5-vl-72b-instruct', 'system': expert,
             'prompt': prompt, 'image_id': key, 'status': 'pending_not_sent'} for key in private]
    target = jobs_dir(dataset, variant)
    write_json(target / 'main_jobs.json', jobs)
    write_json(target / 'meta_response.json', meta)
    write_json(target / 'prompt_provenance.json', {'original_main_prompt': original, 'effective_main_prompt': prompt,
                                                'meta_sha256': sha256(meta_path), 'variant': variant})
    print(f'Prepared {len(jobs)} main jobs; no API calls')


def import_responses(dataset, path, tag):
    directory = ROOT / f'outputs/vlm_pending/{dataset}'
    private = read_json(directory / 'local_image_map.json')
    responses = read_json(path)
    if not isinstance(responses, dict) or set(responses) != set(private):
        raise ValueError('Response IDs must exactly match all discovery images; no partial benchmark')
    records = {}
    failures = []
    for key, response in responses.items():
        if not isinstance(response, dict) or not isinstance(response.get('raw_text'), str):
            raise ValueError('Each response needs raw_text plus provider/model/usage provenance')
        try:
            name = parse_name(response['raw_text'])
            success = True
        except (ValueError, TypeError) as error:
            name, success = None, False
            failures.append({'id': key, 'error': str(error)})
        records[private[key]['key']] = {
            'guessed_classnames': {'1': name} if success else {},
            'model_main_success': success, 'model_service_success': success,
            'model_main_response': response['raw_text'], 'model_main': response.get('model'),
            'model_service': 'local_strict_json_parser_v1', 'response_provenance': response,
            'image_sha256': private[key]['sha256']}
    output = ROOT / f'outputs/imported/{dataset}/{tag}'
    write_json(output / 'responses.json', responses)
    write_json(output / 'parse_audit.json', {'total': len(records), 'failures': failures, 'source_sha256': sha256(path),
                                           'api_calls_made_by_importer': 0})
    if failures:
        raise ValueError(f'{len(failures)} responses need correction/retry; records not released for evaluation')
    write_json(output / 'records.json', records)
    print(f'Imported {len(records)} responses locally')


if __name__ == '__main__':
    deny_network()
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['plan', 'build-main', 'import'])
    parser.add_argument('--dataset', choices=['birds', 'pets'], required=True)
    parser.add_argument('--input')
    parser.add_argument('--tag', default='fresh')
    parser.add_argument('--variant', help='build-main only: write jobs to variants/<name> instead of the default run')
    args = parser.parse_args()
    if not args.tag.replace('_', '').replace('-', '').isalnum():
        parser.error('Invalid tag')
    if args.action != 'plan' and not args.input:
        parser.error('--input required')
    if args.action == 'plan':
        plan(args.dataset)
    elif args.action == 'build-main':
        build_main(args.dataset, args.input, args.variant)
    else:
        import_responses(args.dataset, args.input, args.tag)

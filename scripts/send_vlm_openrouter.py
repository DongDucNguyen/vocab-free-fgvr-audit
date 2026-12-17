"""Send the prepared FiNDR VLM jobs to OpenRouter (Qwen2.5-VL-72B). NOT RUN YET (week 2).

Dry-run by default: prints what would be sent and the request count. Real sending needs
both `--send` and the OPENROUTER_API_KEY environment variable; the key is never written
to disk. Responses are saved after every request so an interrupted run resumes without
re-sending finished images.

Flow (from the Nexus root, .venv Python):
  1. scripts/send_vlm_openrouter.py meta --dataset birds --send
     -> outputs/vlm_runs/birds/meta_response.json (raw) and meta.json (parsed)
  2. python -m pilot_a.vlm_boundary build-main --dataset birds --input outputs/vlm_runs/birds/meta.json
  3. scripts/send_vlm_openrouter.py main --dataset birds --send
     -> outputs/vlm_runs/birds/responses.json (format expected by vlm_boundary import)
  4. python -m pilot_a.vlm_boundary import --dataset birds --input outputs/vlm_runs/birds/responses.json --tag fresh
  5. python -m pilot_a.run_local --dataset birds --records outputs/imported/birds/fresh/records.json --tag fresh

Matches upstream data/generate_classnames.py: model qwen/qwen2.5-vl-72b-instruct, no
temperature override, expert text as a "developer" message, text before image, JPEG
data URL with detail "high". Declared differences: image_url uses the standard object
form, and the main prompt asks for JSON (see vlm_boundary.build_main).
"""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256  # noqa: E402
from pilot_a.vlm_boundary import parse_json_response, META_FIELDS, jobs_dir  # noqa: E402

URL = 'https://openrouter.ai/api/v1/chat/completions'
MODEL = 'qwen/qwen2.5-vl-72b-instruct'


def image_part(path):
    data = Path(path).read_bytes()
    mime = 'image/png' if data[:8] == b'\x89PNG\r\n\x1a\n' else 'image/jpeg'
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{base64.b64encode(data).decode()}', 'detail': 'high'}}


def post(messages, key, timeout):
    body = json.dumps({'model': MODEL, 'messages': messages}).encode()
    request = urllib.request.Request(URL, data=body, method='POST', headers={
        'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode())
    if 'choices' not in payload:
        raise RuntimeError(f'No choices in response: {str(payload)[:300]}')
    return {'raw_text': str(payload['choices'][0]['message']['content']), 'model': payload.get('model'),
            'provider': payload.get('provider'), 'usage': payload.get('usage', {}), 'request_id': payload.get('id'),
            'seconds': time.time() - started, 'sent_at_unix': started}


def with_retry(messages, key, args):
    for attempt in range(1, args.retries + 1):
        try:
            return post(messages, key, args.timeout)
        except (urllib.error.URLError, TimeoutError, RuntimeError) as error:
            if attempt == args.retries:
                raise
            wait = 5 * attempt
            print(f'  retry {attempt}/{args.retries - 1} after {wait}s: {error}', flush=True)
            time.sleep(wait)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['meta', 'main'])
    parser.add_argument('--dataset', choices=['birds', 'pets'], required=True)
    parser.add_argument('--send', action='store_true', help='actually call the API (default: dry run)')
    parser.add_argument('--limit', type=int, help='send at most N new main requests in this invocation')
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--variant', help='main only: send jobs from vlm_pending/<dataset>/variants/<name>, save to vlm_runs/<dataset>/<name>')
    args = parser.parse_args()
    if args.variant and args.stage == 'meta':
        parser.error('--variant applies to the main stage only')
    pending = ROOT / f'outputs/vlm_pending/{args.dataset}'
    job_pending = jobs_dir(args.dataset, args.variant)
    out = ROOT / f'outputs/vlm_runs/{args.dataset}' / (args.variant or '')
    images = read_json(pending / 'local_image_map.json')
    key = os.environ.get('OPENROUTER_API_KEY')
    if args.send and not key:
        sys.exit('Set OPENROUTER_API_KEY in the environment first; it is never stored in files.')

    if args.stage == 'meta':
        job = read_json(pending / 'meta_job.json')
        content = [image_part(ROOT / images[i]['path']) for i in job['image_ids']] + [{'type': 'text', 'text': job['prompt']}]
        print(f'{args.dataset}: 1 meta request with {len(job["image_ids"])} images')
        if not args.send:
            print('Dry run: nothing sent.')
            return
        if (out / 'meta.json').exists():
            sys.exit('meta.json already exists; refusing to re-send. Delete it deliberately to redo.')
        response = with_retry([{'role': 'user', 'content': content}], key, args)
        write_json(out / 'meta_response.json', response)
        parsed = parse_json_response(response['raw_text'])
        if not isinstance(parsed, dict) or set(parsed) != set(META_FIELDS):
            sys.exit(f'Unexpected meta fields; raw response saved for inspection: {response["raw_text"][:300]}')
        write_json(out / 'meta.json', parsed)
        print('Meta:', parsed)
        return

    if not (job_pending / 'main_jobs.json').exists():
        sys.exit(f'No main_jobs.json yet: run the meta stage, then vlm_boundary build-main for {args.dataset} first.')
    jobs = read_json(job_pending / 'main_jobs.json')
    responses_path = out / 'responses.json'
    responses = read_json(responses_path) if responses_path.exists() else {}
    todo = [j for j in jobs if j['custom_id'] not in responses]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f'{args.dataset}: {len(jobs)} main jobs, {len(responses)} already saved, {len(todo)} to send now')
    if not args.send:
        print('Dry run: nothing sent.')
        return
    write_json(out / 'run_provenance.json', {'model': MODEL, 'endpoint': URL, 'variant': args.variant,
                                            'main_jobs_sha256': sha256(job_pending / 'main_jobs.json'),
                                            'meta_sha256': sha256(job_pending / 'meta_response.json')})
    for n, job in enumerate(todo, 1):
        messages = [{'role': 'developer', 'content': job['system']},
                    {'role': 'user', 'content': [{'type': 'text', 'text': job['prompt']},
                                                 image_part(ROOT / images[job['image_id']]['path'])]}]
        responses[job['custom_id']] = with_retry(messages, key, args)
        write_json(responses_path, responses)
        if n % 25 == 0 or n == len(todo):
            print(f'  {n}/{len(todo)} sent; last: {responses[job["custom_id"]]["raw_text"][:80]!r}', flush=True)
    print(f'Saved {len(responses)}/{len(jobs)} responses to {responses_path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()

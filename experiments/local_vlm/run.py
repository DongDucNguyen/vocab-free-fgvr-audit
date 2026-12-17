"""Isolated Qwen3.5-9B quantization trials: local vision inference, then FiNDR.

No remote inference client. Server binds loopback, weights are downloaded separately.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256
from pilot_a.vlm_boundary import META_PROMPT, META_FIELDS, parse_name, parse_json_response

MODELS = {'q4': 'Qwen3.5-9B-Q4_K_M.gguf', 'q8': 'Qwen3.5-9B-Q8_0.gguf'}
PORT = 18765
URL = f'http://127.0.0.1:{PORT}'
CREATE_FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def folder(quant):
    return BASE / f'qwen35_9b_{quant}'


def object_schema(fields):
    return {'type': 'object', 'properties': {x: {'type': 'string'} for x in fields},
            'required': list(fields), 'additionalProperties': False}


def select_rows(rows, limit):
    if limit < 0:
        raise ValueError('limit must be nonnegative')
    count = min(limit, len(rows))
    if not limit or count == len(rows):
        return rows
    if count <= 1:
        return rows[:count]
    return [rows[round(i*(len(rows)-1)/(count-1))] for i in range(count)]


def image_part(row):
    path = ROOT / row['path']
    if sha256(path) != row['sha256']:
        raise ValueError('Image checksum changed')
    return {'type': 'image_url', 'image_url': {
        'url': 'data:image/jpeg;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')}}


def gpu_memory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=10, creationflags=CREATE_FLAGS)
    return int(result.stdout.strip().splitlines()[0])


def infer(quant, datasets, limit):
    import requests
    session = requests.Session()
    session.trust_env = False  # Only connect to the explicitly fixed loopback address.
    output = folder(quant)
    output.mkdir(parents=True, exist_ok=True)
    exe = next((BASE / 'shared/runtime').rglob('llama-server.exe'))
    model = output / 'models' / MODELS[quant]
    projector = BASE / 'shared/mmproj-F16.gguf'
    assets = read_json(BASE / 'assets.json')
    for path in [model, projector]:
        record = next(x for x in assets['files'] if BASE / x['path'] == path)
        if sha256(path) != record['sha256']:
            raise ValueError('Model checksum changed')
    settings = {'temperature': 0, 'seed': 20261113, 'top_k': 1, 'top_p': 1.0,
                'chat_template_kwargs': {'enable_thinking': False}, 'cache_prompt': False}
    protocol = {'model': 'Qwen/Qwen3.5-9B', 'quantization': quant, 'assets': assets,
                'settings': settings, 'image_max_tokens': 1024, 'context': 8192,
                'meta_prompt': META_PROMPT, 'main_output': 'strict JSON class_name',
                'schema_constrained': True, 'remote_inference_calls': 0,
                'code_sha256': sha256(__file__),
                'manifests': {d: sha256(ROOT / f'outputs/manifests/{d}.json') for d in ['pets', 'birds']}}
    registration = output / 'protocol.json'
    if registration.exists() and read_json(registration) != protocol:
        raise ValueError('Protocol changed: create a new experiment directory')
    write_json(registration, protocol)
    command = [str(exe), '-m', str(model), '--mmproj', str(projector), '-ngl', '99',
               '-c', '8192', '-np', '1', '-b', '512', '-ub', '256', '-fa', 'on',
               '--host', '127.0.0.1', '--port', str(PORT), '--jinja',
               '--chat-template-kwargs', json.dumps({'enable_thinking': False}),
               '--image-max-tokens', '1024', '--no-cache-prompt', '-t', '8']
    samples = [gpu_memory()]
    stop = threading.Event()
    def monitor():
        while not stop.wait(1):
            try:
                samples.append(gpu_memory())
            except Exception:
                pass
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    log = (output / 'server.log').open('a', encoding='utf8')
    # Refuse to accidentally talk to a server belonging to another process.
    import socket
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', PORT)) == 0:
            stop.set()
            log.close()
            raise RuntimeError('Local experiment port already occupied')
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               cwd=exe.parent, creationflags=CREATE_FLAGS)
    write_json(output / 'server_command.json', command)
    try:
        ready = False
        for _ in range(300):
            if process.poll() is not None:
                raise RuntimeError(f'Server exited {process.returncode}; inspect {output / "server.log"}')
            try:
                if session.get(URL + '/health', timeout=2).status_code == 200:
                    ready = True
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        if not ready:
            raise TimeoutError('Server startup timeout')
        write_json(output / 'server_props.json', session.get(URL + '/props', timeout=10).json())
        for dataset in datasets:
            target = output / dataset
            target.mkdir(exist_ok=True)
            manifest = read_json(ROOT / f'outputs/manifests/{dataset}.json')
            rows = manifest['discovery']
            meta_rows = [rows[0], rows[len(rows)//2], rows[-1]]
            def request(images, prompt, fields, system=None):
                messages = [] if system is None else [{'role': 'system', 'content': system}]
                messages.append({'role': 'user', 'content': [image_part(r) for r in images] +
                                 [{'type': 'text', 'text': prompt}]})
                payload = dict(settings, messages=messages, max_tokens=512 if len(fields) > 1 else 128,
                               response_format={'type': 'json_object', 'schema': object_schema(fields)})
                start = time.perf_counter()
                response = session.post(URL + '/v1/chat/completions', json=payload, timeout=300)
                response.raise_for_status()
                result = response.json()
                return {'raw_text': result['choices'][0]['message']['content'],
                        'response': result, 'seconds': time.perf_counter()-start,
                        'image_sha256': [r['sha256'] for r in images],
                        'prompt': prompt, 'system': system, 'model': protocol['model'],
                        'provider': 'local_llama.cpp', 'quantization': quant}
            meta_path = target / 'meta_response.json'
            if not meta_path.exists():
                write_json(meta_path, request(meta_rows, META_PROMPT, META_FIELDS))
            meta = parse_json_response(read_json(meta_path)['raw_text'])
            if set(meta) != set(META_FIELDS) or any(not isinstance(v, str) or not v.strip() or len(v)>120 for v in meta.values()):
                raise ValueError('Invalid VLM metadata; no GT fallback')
            system = f"You are a professional {meta['expert_name']} and an expert in {meta['category_singular']} classification.\n    "
            prompt = f"What is the exact {meta['category_singular']} {meta['unit_singular']} in the provided image?"
            prompt += '\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.'
            chosen = select_rows(rows, limit)
            responses_path = target / 'responses.json'
            responses = read_json(responses_path) if responses_path.exists() else {}
            for i, row in enumerate(chosen):
                key = hashlib.sha256((dataset + ':' + row['key']).encode()).hexdigest()[:24]
                if key not in responses:
                    result = request([row], prompt, ['class_name'], system)
                    responses[key] = result
                    write_json(responses_path, responses)
                name = parse_name(responses[key]['raw_text'])
                print(f'{quant} {dataset} {i+1}/{len(chosen)}: {name} ({responses[key]["seconds"]:.2f}s)', flush=True)
            records = {}
            for row in rows:
                key = hashlib.sha256((dataset + ':' + row['key']).encode()).hexdigest()[:24]
                if key in responses:
                    name = parse_name(responses[key]['raw_text'])
                    records[row['key']] = {'guessed_classnames': {'1': name},
                        'model_main_success': True, 'model_service_success': True,
                        'model_main': protocol['model'], 'model_service': 'local_json_parser',
                        'model_main_response': responses[key]['raw_text'], 'image_sha256': row['sha256']}
            if len(records) == len(rows):
                write_json(target / 'records.json', records)
            times = [v['seconds'] for v in responses.values()]
            write_json(target / 'inference_summary.json', {'images_completed': len(records), 'images_required': len(rows),
                'complete': len(records) == len(rows), 'remote_inference_calls': 0,
                'main_seconds_total': sum(times), 'main_seconds_mean': statistics.mean(times),
                'main_seconds_median': statistics.median(times), 'meta': meta,
                'unique_names': len({parse_name(v['raw_text']) for v in responses.values()})})
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        stop.set()
        watcher.join(timeout=12)
        log.close()
        write_json(output / f'gpu_memory_{time.time_ns()}.json', {'baseline_device_MiB': samples[0],
            'peak_device_MiB': max(samples), 'samples': samples,
            'note': 'Whole GPU sampled each second, includes desktop and other processes; not process-exclusive VRAM.'})


def evaluate(quant, datasets):
    """Keep reference classifier fixed to isolate VLM changes, write only new folders."""
    from pilot_a.common import deny_network, vocabulary
    deny_network()
    import gc
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from pilot_a.run_local import load_clip, text_features, combine, feature_signature, validate_manifest
    from pilot_a.metrics import clustering_accuracy, semantic_score
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda'
    with torch.inference_mode():
        for dataset in datasets:
            target = folder(quant) / dataset
            records_path = target / 'records.json'
            records = read_json(records_path)
            manifest_path = ROOT / f'outputs/manifests/{dataset}.json'
            manifest = read_json(manifest_path)
            validate_manifest(manifest)
            if set(records) != {r['key'] for r in manifest['discovery']}:
                raise ValueError('Cannot evaluate partial VLM output')
            names = vocabulary(records)
            signature, _, _ = feature_signature(manifest_path, device)
            cache = ROOT / f'outputs/features/{dataset}/{signature}'
            def cached(name):
                return torch.load(cache / name, map_location=device, weights_only=True)
            semantic = SentenceTransformer(str(ROOT / 'assets/models/all-mpnet-base-v2'), device=device, local_files_only=True)
            pred_sem = semantic.encode(names, normalize_embeddings=True)
            gt_sem = semantic.encode(manifest['class_names'], normalize_embeddings=True)
            del semantic
            gc.collect()
            torch.cuda.empty_cache()
            voter = load_clip('ViT-L/14', device)
            vote_text = text_features(voter, names, device)
            vote_images = cached('discovery_L14.pt')
            assignments = torch.cat([(row.unsqueeze(0) @ vote_text.T).argmax(1) for row in vote_images])
            del voter, vote_text, vote_images
            gc.collect()
            torch.cuda.empty_cache()
            base = load_clip('ViT-B/16', device)
            text = text_features(base, names, device)
            test = cached('test_B16.pt')
            labels = np.array([r['label'] for r in manifest['test']])
            results = []
            for seed in range(1,11):
                views = cached(f'discovery_B16_views_seed{seed}.pt')
                classifier, selected = combine(text, views, assignments)
                pred = selected[(test @ classifier.T).argmax(1)].cpu().numpy()
                metrics = {'seed': seed, 'cACC': 100*clustering_accuracy(pred, labels),
                           'sACC': 100*semantic_score(pred, labels, pred_sem, gt_sem)}
                results.append(metrics)
                np.savez_compressed(target / f'predictions_{seed:02d}.npz', predictions=pred, labels=labels)
                (target / 'classifiers').mkdir(exist_ok=True)
                torch.save({'classifier': classifier.cpu(), 'names': [names[i] for i in selected.tolist()],
                            'seed': seed, 'alpha': 0.7, 'normalize_classifier': False},
                           target / f'classifiers/run_{seed:02d}.pt')
                print(quant, dataset, metrics, flush=True)
                del views, classifier
            result = {'dataset': dataset, 'quantization': quant, 'runs': results,
                'metrics': {k: {'mean': float(np.mean([r[k] for r in results])),
                                'std_sample': float(np.std([r[k] for r in results], ddof=1))} for k in ['cACC','sACC']},
                'candidate_names': len(names), 'selected_names': len(selected), 'test_images': len(labels),
                'feature_signature': signature, 'records_sha256': sha256(records_path),
                'manifest_sha256': sha256(manifest_path), 'code_sha256': sha256(__file__),
                'remote_inference_calls': 0, 'classifier': 'reference B16 alpha=0.7 no final normalization',
                'limitations': ['Different VLM and quantized runtime, not original Qwen2.5-VL-72B reproduction.',
                    '10 augmentation seeds reuse one VLM output; no independent VLM repetitions.',
                    'Birds uses clean train discovery; not comparable to published_holdout test subset.',
                    'Greedy, non-thinking, schema-constrained JSON; preprocessing is recorded in the backend protocol.']}
            protocol_path = folder(quant) / 'protocol_ollama.json'
            if not protocol_path.exists():
                protocol_path = folder(quant) / 'protocol.json'
            result['inference_protocol_sha256'] = sha256(protocol_path)
            write_json(target / 'evaluation.json', result)
            write_json(target / 'vocabulary.json', {'candidates': names, 'selected': [names[i] for i in selected.tolist()]})
            del base, text, test, assignments
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['infer','evaluate','all'])
    parser.add_argument('--quant', choices=list(MODELS), required=True)
    parser.add_argument('--datasets', nargs='+', choices=['pets','birds'], default=['pets','birds'])
    parser.add_argument('--limit', type=int, default=0, help='0=all; smoke subset cannot be evaluated')
    args = parser.parse_args()
    if args.limit < 0 or (args.limit and args.stage != 'infer'):
        parser.error('Use limit >=0 only with infer')
    if args.stage in ['infer','all']:
        infer(args.quant, args.datasets, args.limit)
    if args.stage in ['evaluate','all']:
        evaluate(args.quant, args.datasets)

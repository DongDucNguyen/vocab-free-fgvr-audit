"""Run the same GGUF trials through the officially signed Ollama distribution.

The initial llama.cpp executable was blocked by Windows Code Integrity; this
backend uses a separately verified vendor distribution without changing policy.
"""
import argparse
import hashlib
import os
import socket
import statistics
import subprocess
import threading
import time

import requests
from run import (BASE, ROOT, MODELS, CREATE_FLAGS, folder, gpu_memory, image_part,
                 object_schema, select_rows, evaluate, META_PROMPT, META_FIELDS,
                 parse_json_response, parse_name, read_json, write_json, sha256)

PORT = 18766
URL = f'http://127.0.0.1:{PORT}'


def infer(quant, datasets, limit):
    output = folder(quant)
    output.mkdir(parents=True, exist_ok=True)
    exe = BASE / 'shared/ollama/ollama.exe'
    assets = read_json(BASE / 'assets.json')
    runtime = read_json(BASE / 'ollama_assets.json')
    paths = [output / 'models' / MODELS[quant], BASE / 'shared/mmproj-F16.gguf']
    files = {}
    for path in paths:
        expected = next(x['sha256'] for x in assets['files'] if BASE / x['path'] == path)
        if sha256(path) != expected:
            raise ValueError('Model checksum mismatch')
        files[path.name] = 'sha256:' + expected
    options = {'temperature':0, 'seed':20261113, 'top_k':1, 'top_p':1.0,
               'num_ctx':8192, 'num_batch':256, 'num_gpu':99, 'num_thread':8}
    protocol = {'model':'Qwen/Qwen3.5-9B', 'quantization':quant, 'assets':assets,
        'runtime':runtime, 'backend':'Ollama', 'think':False, 'options':options,
        'image_preprocessing':'Original JPEG bytes; runtime native vision preprocessing.',
        'schema_constrained':True, 'remote_inference_calls':0, 'meta_prompt':META_PROMPT,
        'code_sha256':sha256(__file__), 'helper_sha256':sha256(BASE/'run.py'),
        'manifests':{d:sha256(ROOT/f'outputs/manifests/{d}.json') for d in ['pets','birds']}}
    registration = output/'protocol_ollama.json'
    if registration.exists() and read_json(registration) != protocol:
        raise ValueError('Protocol changed: use a new experiment version')
    write_json(registration,protocol)
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',PORT)) == 0:
            raise RuntimeError('Experiment port is already occupied')
    session=requests.Session()
    session.trust_env=False
    env=os.environ.copy()
    env.update({'OLLAMA_HOST':f'127.0.0.1:{PORT}',
                'OLLAMA_MODELS':str(BASE/'shared/ollama_models'),
                'OLLAMA_NO_CLOUD':'1', 'OLLAMA_NUM_PARALLEL':'1',
                'OLLAMA_MAX_LOADED_MODELS':'1', 'OLLAMA_FLASH_ATTENTION':'1',
                'OLLAMA_CONTEXT_LENGTH':'8192', 'OLLAMA_NOHISTORY':'1'})
    # Only model cache configuration is changed for this process. No PATH,
    # startup service, driver or machine-wide environment modifications.
    model_name=f'nexus-qwen35-9b-{quant}'
    samples=[gpu_memory()]
    stop=threading.Event()
    def monitor():
        while not stop.wait(1):
            try:
                samples.append(gpu_memory())
            except Exception:
                pass
    watcher=threading.Thread(target=monitor,daemon=True)
    watcher.start()
    log=(output/'ollama_server.log').open('a',encoding='utf8')
    process=subprocess.Popen([str(exe),'serve'],env=env,cwd=exe.parent,
        stdout=log,stderr=subprocess.STDOUT,creationflags=CREATE_FLAGS)
    def post(endpoint,payload,timeout=300):
        response=session.post(URL+endpoint,json=payload,timeout=timeout)
        if not response.ok:
            raise RuntimeError(f'{endpoint}: {response.status_code} {response.text[:1200]}')
        result=response.json()
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result
    try:
        ready=False
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError(f'Ollama exited {process.returncode}; inspect log')
            try:
                response=session.get(URL+'/api/version',timeout=2)
                if response.ok:
                    write_json(output/'ollama_version.json',response.json())
                    ready=True
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        if not ready:
            raise TimeoutError('Ollama startup timeout')
        for path in paths:
            digest=files[path.name]
            if session.head(URL+'/api/blobs/'+digest,timeout=10).status_code != 200:
                print(f'Importing verified {path.name} into local model store',flush=True)
                with path.open('rb') as source:
                    response=session.post(URL+'/api/blobs/'+digest,data=source,timeout=600)
                    response.raise_for_status()
        created=post('/api/create',{'model':model_name,'files':files,'stream':False},600)
        write_json(output/'ollama_import.json',created)
        show=post('/api/show',{'model':model_name})
        write_json(output/'ollama_model.json',show)
        if 'vision' not in show.get('capabilities',[]):
            raise RuntimeError('Imported model does not advertise vision capability')
        for dataset in datasets:
            target=output/dataset
            target.mkdir(exist_ok=True)
            rows=read_json(ROOT/f'outputs/manifests/{dataset}.json')['discovery']
            def request(images,prompt,fields,system=None):
                messages=[] if system is None else [{'role':'system','content':system}]
                messages.append({'role':'user','content':prompt,
                    'images':[image_part(r)['image_url']['url'].split(',',1)[1] for r in images]})
                start=time.perf_counter()
                response=post('/api/chat',{'model':model_name,'messages':messages,
                    'think':False,'stream':False,'format':object_schema(fields),
                    'options':dict(options,num_predict=512 if len(fields)>1 else 128),
                    'keep_alive':'15m'})
                result={'raw_text':response['message']['content'],'response':response,
                    'seconds':time.perf_counter()-start,'image_sha256':[r['sha256'] for r in images],
                    'prompt':prompt,'system':system,'model':protocol['model'],
                    'provider':'local_ollama','quantization':quant}
                if response.get('done_reason') == 'length':
                    write_json(target/f'truncated_{time.time_ns()}.json',result)
                    raise ValueError('Truncated output; stop rather than silently omit an image')
                return result
            meta_path=target/'meta_response.json'
            if not meta_path.exists():
                write_json(meta_path,request([rows[0],rows[len(rows)//2],rows[-1]],META_PROMPT,META_FIELDS))
            meta=parse_json_response(read_json(meta_path)['raw_text'])
            if set(meta)!=set(META_FIELDS) or any(not isinstance(v,str) or not v.strip() or len(v)>120 for v in meta.values()):
                raise ValueError('Invalid metadata; no GT fallback')
            system=f"You are a professional {meta['expert_name']} and an expert in {meta['category_singular']} classification.\n    "
            prompt=f"What is the exact {meta['category_singular']} {meta['unit_singular']} in the provided image?"
            prompt+='\nReturn only a JSON object with one field "class_name" containing the single most likely specific name in English. No other fields or text.'
            chosen=select_rows(rows,limit)
            responses_path=target/'responses.json'
            responses=read_json(responses_path) if responses_path.exists() else {}
            for i,row in enumerate(chosen):
                key=hashlib.sha256((dataset+':'+row['key']).encode()).hexdigest()[:24]
                if key not in responses:
                    responses[key]=request([row],prompt,['class_name'],system)
                    write_json(responses_path,responses)
                name=parse_name(responses[key]['raw_text'])
                print(f'{quant} {dataset} {i+1}/{len(chosen)}: {name} ({responses[key]["seconds"]:.2f}s)',flush=True)
                if i==0:
                    write_json(output/'ollama_running_model.json',session.get(URL+'/api/ps',timeout=10).json())
            records={}
            for row in rows:
                key=hashlib.sha256((dataset+':'+row['key']).encode()).hexdigest()[:24]
                if key in responses:
                    name=parse_name(responses[key]['raw_text'])
                    records[row['key']]={'guessed_classnames':{'1':name},
                        'model_main_success':True,'model_service_success':True,
                        'model_main':protocol['model'],'model_service':'local_json_parser',
                        'model_main_response':responses[key]['raw_text'],'image_sha256':row['sha256']}
            if len(records)==len(rows):
                write_json(target/'records.json',records)
            times=[v['seconds'] for v in responses.values()]
            write_json(target/'inference_summary.json',{'images_completed':len(records),
                'images_required':len(rows),'complete':len(records)==len(rows),
                'remote_inference_calls':0,'main_seconds_total':sum(times),
                'main_seconds_mean':statistics.mean(times),'main_seconds_median':statistics.median(times),
                'meta':meta,'unique_names':len({parse_name(v['raw_text']) for v in responses.values()})})
    finally:
        try:
            post('/api/generate',{'model':model_name,'keep_alive':0,'stream':False},30)
        except Exception:
            pass
        # Only terminate the process tree started above, never another user's server.
        if process.poll() is None:
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                capture_output=True,creationflags=CREATE_FLAGS,timeout=30)
            process.wait(timeout=20)
        stop.set()
        watcher.join(timeout=12)
        log.close()
        write_json(output/f'gpu_memory_{time.time_ns()}.json',{'backend':'ollama',
            'baseline_device_MiB':samples[0],'peak_device_MiB':max(samples),'samples':samples,
            'note':'Whole GPU sampled each second; includes desktop and other processes.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['infer','evaluate','all'])
    parser.add_argument('--quant',choices=list(MODELS),required=True)
    parser.add_argument('--datasets',nargs='+',choices=['pets','birds'],default=['pets','birds'])
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.limit<0 or (args.limit and args.stage!='infer'):
        parser.error('Use nonnegative limit only for infer')
    if args.stage in ['infer','all']:
        infer(args.quant,args.datasets,args.limit)
    if args.stage in ['evaluate','all']:
        evaluate(args.quant,args.datasets)

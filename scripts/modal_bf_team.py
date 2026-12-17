"""Modal launcher for the fixed 200-question Qwen3-14B BF baseline.

Use --plan-only before requesting a GPU. The local dataset and sibling SC
scorer checkout are bundled into the remote image/payload; no GitHub login is
needed from the GPU container.
"""

import hashlib
import json
import os
from pathlib import Path
import re

import modal


ROOT = Path(__file__).resolve().parents[1]
SC_REPO = Path(os.environ.get('BF_SC_REPO', str(ROOT.parent / 'self_consistency'))).expanduser()
DATASET = ROOT / 'data/shared_baseline_train200_v1'
GPU = os.environ.get('MODAL_BF_GPU', 'L40S')
if GPU not in ('L40S', 'A100-40GB', 'A100-80GB', 'H100!'):
    raise ValueError('Choose a fixed supported GPU type; use L40S to match team SC')

app = modal.App('cactest-bf-team-baseline')
cache = modal.Volume.from_name('cactest-baseline-model-cache', create_if_missing=True)
results = modal.Volume.from_name('cactest-bf-team-baseline-results', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('vllm==0.11.0', 'transformers==4.55.2', 'datasets==4.3.0',
                 'huggingface-hub==0.36.0', 'math-verify[antlr4_13_2]==0.9.0')
    .env({'HF_HOME': '/cache/huggingface', 'PYTHONPATH': '/workspace',
          'PYTHONUNBUFFERED': '1'})
    .add_local_dir(ROOT / 'sllm_exp', '/workspace/sllm_exp', copy=True,
                   ignore=['**/__pycache__/**', '**/*.pyc'])
    .add_local_dir(SC_REPO / 'src', '/workspace/src', copy=True,
                   ignore=['**/__pycache__/**', '**/*.pyc'])
    .add_local_file(ROOT / 'scripts/bf_vllm_baseline.py',
                    '/workspace/bf_vllm_baseline.py', copy=True))


@app.function(image=image, volumes={'/cache': cache}, cpu=1, memory=4096,
              timeout=3600, retries=0)
def warm_cache():
    from huggingface_hub import snapshot_download
    try:
        snapshot_download('Qwen/Qwen3-14B',
                          revision='40c069824f4251a91eefaf281ebe4c544efd3e18')
    finally:
        cache.commit()


@app.function(image=image, gpu=GPU, volumes={'/cache': cache, '/results': results},
              cpu=4, memory=32768, timeout=14400, max_containers=1,
              scaledown_window=2, retries=0)
def generate(config, run_id, payload):
    import fcntl
    from bf_vllm_baseline import collect
    results.reload()
    dataset_dir = Path('/workspace/team_dataset')
    dataset_dir.mkdir(exist_ok=True)
    for name, content in payload.items():
        if (name not in config['payload_sha256'] or
                hashlib.sha256(content).hexdigest() != config['payload_sha256'][name]):
            raise ValueError('Dataset payload checksum mismatch')
        (dataset_dir / name).write_bytes(content)
    directory = Path('/results') / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return collect(directory, config, dataset_dir, Path('/workspace'), results.commit)


@app.function(image=image, volumes={'/results': results}, timeout=120, retries=0)
def list_files(run_id):
    results.reload()
    return [p.name for p in (Path('/results') / run_id).iterdir()
            if p.is_file() and not p.name.endswith('.lock')]


def download(run_id, output_dir):
    if not re.fullmatch(r'bf_team_[0-9a-f]{16}', run_id):
        raise ValueError('Invalid BF run ID')
    directory = Path(output_dir) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    for name in list_files.remote(run_id):
        temporary = directory / ('.' + name + '.download')
        with temporary.open('wb') as handle:
            for chunk in results.read_file('/' + run_id + '/' + name):
                handle.write(chunk)
        temporary.replace(directory / name)
    print(f'Downloaded BF baseline: {directory}; require summary.json complete=true', flush=True)


@app.local_entrypoint()
def main(total_budget: int = 4096, think_limit: int = 0, max_waits: int = 3,
         wait_text: str = 'Wait', batch_size: int = 2, seed: int = 42,
         num_problems: int = 200, plan_only: bool = False,
         download_run: str = '', output_dir: str = 'results/modal_bf_team'):
    if download_run:
        download(download_run, output_dir)
        return
    from sllm_exp.data import load_shared_baseline
    dataset = load_shared_baseline(DATASET)
    protocol = dataset.protocol
    if total_budget not in protocol['budgets'] or seed != protocol['seed']:
        raise ValueError('Budget or seed differs from fixed team protocol')
    if not 1 <= batch_size <= 8 or not 1 <= num_problems <= 200 or max_waits < 0:
        raise ValueError('Invalid batch size, problem count or max-waits')
    if think_limit == 0:
        think_limit = 3 * total_budget // 4
    if not 1 < think_limit < total_budget or not wait_text.strip():
        raise ValueError('Invalid BF thinking policy')
    if not (SC_REPO / 'src/evaluation/math500.py').is_file():
        raise FileNotFoundError('Provide the sibling self_consistency repo or BF_SC_REPO')

    names = (*dataset.file_hashes, 'SHA256SUMS.json')
    payload = {name: (DATASET / name).read_bytes() for name in names}
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [*sorted((ROOT / 'sllm_exp').rglob('*.py')),
                         ROOT / 'scripts/bf_vllm_baseline.py',
                         ROOT / 'scripts/modal_bf_team.py']}
    sources.update({f'sc/{p.relative_to(SC_REPO)}': hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted((SC_REPO / 'src/evaluation').rglob('*.py'))})
    config = {'model': protocol['model'], 'revision': protocol['model_revision'],
              'dtype': 'bfloat16', 'quantization': 'none', 'gpu': GPU,
              'total_budget': total_budget, 'think_limit': think_limit,
              'max_waits': max_waits, 'wait_text': wait_text,
              'batch_size': batch_size, 'num_problems': num_problems, 'seed': seed,
              'evaluation_version': 'math500-v5-wrapped-labels',
              'dataset_file_hashes': dataset.file_hashes,
              'payload_sha256': {name: hashlib.sha256(content).hexdigest()
                                 for name, content in payload.items()},
              'code_sha256': sources,
              'sampling': {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20},
              'engine': {'name': 'vllm', 'version': '0.11.0',
                         'max_model_len': 16384, 'gpu_memory_utilization': 0.90,
                         'enable_prefix_caching': True, 'enforce_eager': True}}
    run_id = 'bf_team_' + hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    print(f'Run ID: {run_id} | {num_problems} original train questions | '
          f'BF B={total_budget} think_limit={think_limit} max_waits={max_waits} | '
          f'{GPU} batch_size={batch_size}', flush=True)
    if plan_only:
        print('Plan only; no remote calls.', flush=True)
        return
    warm_cache.remote()
    call = generate.spawn(config, run_id, payload)
    print(f'CLOUD SUBMITTED | {call.object_id}; use modal run --detach to survive client disconnects', flush=True)
    print(f'Download later: modal run scripts/modal_bf_team.py --download-run {run_id}', flush=True)
    print(json.dumps(call.get(), indent=2), flush=True)
    download(run_id, output_dir)

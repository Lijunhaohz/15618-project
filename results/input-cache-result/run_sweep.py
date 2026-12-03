#!/usr/bin/env python3
"""Compare input caching with the original two-pass path in rotated order."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from compare_cuda_sync import parse_output

BENCHMARK = Path('/tmp/fusion-sync-20261203-build/cuda_benchmark')
IMAGES = sorted((ROOT / 'data/memorial').glob('*.png'))
VARIANTS = [('incremental', None, 'off'), ('incremental', None, 'on'),
            ('batched', 2, 'off'), ('batched', 2, 'on'),
            ('batched', 7, 'off'), ('batched', 7, 'on'),
            ('batched', 14, 'off'), ('batched', 14, 'on'),
            ('resident', None, 'off')]
ROUNDS, WARMUPS, TRIALS = 9, 3, 5


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(command):
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True).stdout


def main():
    if len(IMAGES) != 14:
        raise RuntimeError(f'Expected 14 Memorial images, found {len(IMAGES)}')
    destination = Path(__file__).with_name('sweep.jsonl')
    manifest_path = Path(__file__).with_name('manifest.json')
    if destination.exists() or manifest_path.exists():
        raise FileExistsError('Sweep output already exists; use a new result directory')
    sources = [ROOT / 'src/cuda_backend.cu', ROOT / 'src/cuda_sync.hpp', Path(__file__)]
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'rounds': ROUNDS, 'warmups': WARMUPS, 'trials': TRIALS,
        'levels': 5, 'sync': 'stage', 'neighborhood': 'fused',
        'variants': VARIANTS, 'benchmark': str(BENCHMARK),
        'benchmark_sha256': sha256(BENCHMARK),
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        'images': [{'path': str(p.relative_to(ROOT)), 'sha256': sha256(p)} for p in IMAGES],
        'revision': output(['git', 'rev-parse', 'HEAD']).strip(),
        'status': output(['git', 'status', '--short']),
        'diff': output(['git', 'diff']),
        'gpu_before': output(['nvidia-smi', '-q']),
        'nvcc': output(['/usr/local/cuda/bin/nvcc', '--version']),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    with destination.open('x') as out:
        for round_index in range(ROUNDS):
            offset = round_index % len(VARIANTS)
            for position, (mode, batch, cache) in enumerate(VARIANTS[offset:] + VARIANTS[:offset]):
                env = os.environ.copy()
                for key in ('FUSION_CUDA_MEMORY_BUDGET_MIB', 'FUSION_CUDA_BATCH_SIZE'):
                    env.pop(key, None)
                env.update(FUSION_CUDA_EXECUTION=mode, FUSION_CUDA_SYNC='stage',
                           FUSION_CUDA_NEIGHBORHOOD='fused', FUSION_CUDA_CACHE_INPUTS=cache)
                if batch is not None:
                    env['FUSION_CUDA_BATCH_SIZE'] = str(batch)
                command = [str(BENCHMARK), '--levels', '5', '--warmups', str(WARMUPS),
                           '--trials', str(TRIALS), '--', *map(str, IMAGES)]
                started = datetime.now(timezone.utc).isoformat()
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                if result.returncode:
                    raise RuntimeError(f'{mode}/{batch}/{cache} failed:\n{result.stdout}\n{result.stderr}')
                samples, memory, errors = parse_output(result.stdout, TRIALS)
                out.write(json.dumps({'round': round_index, 'position': position,
                                      'mode': mode, 'batch': batch, 'cache': cache,
                                      'started_utc': started, 'command': command,
                                      'samples': samples, 'memory': memory, 'errors': errors}) + '\n')
                out.flush()
                print(f'round {round_index + 1}: {mode} {batch} cache={cache}', flush=True)
    manifest['gpu_after'] = output(['nvidia-smi', '-q'])
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

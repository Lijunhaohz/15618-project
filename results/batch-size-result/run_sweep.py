#!/usr/bin/env python3
"""Measure memory/time tradeoffs across batch sizes on the Memorial bracket."""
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
VARIANTS = [('incremental', None), ('batched', 2), ('batched', 4),
            ('batched', 7), ('batched', 14), ('resident', None)]
ROUNDS, WARMUPS, TRIALS = 12, 3, 5


def command_output(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    return result.stdout


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if len(IMAGES) != 14:
        raise RuntimeError(f'Expected 14 Memorial images, found {len(IMAGES)}')
    destination = Path(__file__).with_name('sweep.jsonl')
    manifest_path = Path(__file__).with_name('manifest.json')
    if destination.exists() or manifest_path.exists():
        raise FileExistsError('Sweep output already exists; use a new result directory')
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'rounds': ROUNDS, 'warmups': WARMUPS, 'trials': TRIALS,
        'levels': 5, 'sync': 'stage', 'neighborhood': 'fused',
        'variants': VARIANTS, 'benchmark': str(BENCHMARK),
        'benchmark_sha256': sha256(BENCHMARK),
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in
                          [ROOT / 'src/cuda_backend.cu', ROOT / 'src/cuda_sync.hpp',
                           Path(__file__)]},
        'images': [{'path': str(p.relative_to(ROOT)), 'sha256': sha256(p)} for p in IMAGES],
        'revision': command_output(['git', 'rev-parse', 'HEAD']).strip(),
        'status': command_output(['git', 'status', '--short']),
        'gpu_before': command_output(['nvidia-smi', '-q']),
        'nvcc': command_output(['/usr/local/cuda/bin/nvcc', '--version']),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    with destination.open('x') as output:
        for round_index in range(ROUNDS):
            offset = round_index % len(VARIANTS)
            for position, (mode, batch) in enumerate(VARIANTS[offset:] + VARIANTS[:offset]):
                env = os.environ.copy()
                for key in ('FUSION_CUDA_MEMORY_BUDGET_MIB', 'FUSION_CUDA_BATCH_SIZE'):
                    env.pop(key, None)
                env.update(FUSION_CUDA_EXECUTION=mode, FUSION_CUDA_SYNC='stage',
                           FUSION_CUDA_NEIGHBORHOOD='fused')
                if batch is not None:
                    env['FUSION_CUDA_BATCH_SIZE'] = str(batch)
                command = [str(BENCHMARK), '--levels', '5', '--warmups', str(WARMUPS),
                           '--trials', str(TRIALS), '--', *map(str, IMAGES)]
                started = datetime.now(timezone.utc).isoformat()
                result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(f'{mode}/{batch} failed:\n{result.stdout}\n{result.stderr}')
                samples, memory, errors = parse_output(result.stdout, TRIALS)
                record = {'round': round_index, 'position': position, 'mode': mode,
                          'batch': batch, 'started_utc': started, 'command': command,
                          'samples': samples, 'memory': memory, 'errors': errors}
                output.write(json.dumps(record) + '\n')
                output.flush()
                print(f'round {round_index + 1}: {mode} {batch}', flush=True)
    manifest['gpu_after'] = command_output(['nvidia-smi', '-q'])
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

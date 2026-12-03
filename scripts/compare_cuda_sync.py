#!/usr/bin/env python3
"""Compare synchronization and neighborhood variants with rotated run order."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from run_experiments import DEVICE_MEMORY, ERROR, ROOT, select_exposures

SAMPLE = re.compile(r'^Sample: (.*?) trial=(\d+) ms=([\d.eE+-]+)$')
VARIANTS = tuple(itertools.product(('kernel', 'stage'), ('resident', 'incremental'),
                                   ('baseline', 'fused')))
EXPECTED_METRICS = {
    'Quality (events)', 'Normalization (events)', 'Gaussian pyramids (events)',
    'Laplacian pyramids (events)', 'Blend (events)', 'Reconstruction (events)',
    'Pipeline (events)', 'Fuse incl. transfers (wall)',
}


def parse_output(text, trials):
    samples, memory, errors = [], [], []
    for line in text.splitlines():
        if match := SAMPLE.match(line):
            samples.append(match.groups())
        if match := DEVICE_MEMORY.match(line):
            memory.append(match.groups())
        if match := ERROR.match(line):
            errors.append(match.groups())
    for metric in EXPECTED_METRICS:
        indices = sorted(int(row[1]) for row in samples if row[0] == metric)
        if indices != list(range(trials)):
            raise RuntimeError(f'Missing or duplicate samples for {metric}')
    if sorted(int(row[0]) for row in memory) != list(range(trials)):
        raise RuntimeError('Missing or duplicate allocation records')
    if not any(row[0] == 'Uninstrumented CUDA vs CPU' for row in errors):
        raise RuntimeError('Missing CUDA correctness comparison')
    if any(int(row[4]) != 0 for row in memory):
        raise RuntimeError('Device allocations remain live after a trial')
    for comparison, max_abs, rmse in errors:
        maximum, rms = float(max_abs), float(rmse)
        if (not math.isfinite(maximum) or not math.isfinite(rms) or
                maximum < 0 or rms < 0 or maximum > 2e-5 or rms > 2e-6):
            raise RuntimeError(f'CUDA correctness threshold exceeded: {comparison}: '
                               f'max_abs={max_abs} rmse={rmse}')
    return samples, memory, errors


def command_output(command):
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    return {'command': list(map(str, command)), 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--counts', type=int, nargs='+', default=[3, 9])
    parser.add_argument('--levels', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=8)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--trials', type=int, default=5)
    args = parser.parse_args()
    if (args.rounds < 1 or args.trials < 1 or args.warmups < 0 or
            args.levels < 1 or args.levels > 5 or any(count < 1 for count in args.counts)):
        parser.error('rounds, trials and counts must be positive, warmups nonnegative, levels 1–5')
    executable = args.benchmark.resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        parser.error(f'benchmark is not executable: {executable}')
    directory = args.dataset.resolve()
    if not directory.is_dir():
        parser.error(f'not a directory: {directory}')
    files = sorted(path for path in directory.iterdir() if path.suffix.lower() in ('.png', '.ppm'))
    if not files or max(args.counts) > len(files):
        parser.error(f'not enough inputs in {directory}')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'arguments': vars(args),
        'benchmark_sha256': hashlib.sha256(executable.read_bytes()).hexdigest(),
        'source_sha256': {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (ROOT / 'src/cuda_backend.cu', ROOT / 'src/cuda_sync.hpp',
                         Path(__file__).resolve())
        },
        'inputs': [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in files],
        'environment': {},
    }
    for name, command in (
        ('revision', ['git', 'rev-parse', 'HEAD']), ('status', ['git', 'status', '--short']),
        ('diff', ['git', 'diff']), ('gpu_before', ['nvidia-smi', '-q']),
        ('cpu', ['lscpu']), ('nvcc', ['/usr/local/cuda/bin/nvcc', '--version']),
    ):
        metadata['environment'][name] = command_output(command)
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
    with (out / 'samples.csv').open('w', newline='') as sample_file, \
         (out / 'memory.csv').open('w', newline='') as memory_file, \
         (out / 'errors.csv').open('w', newline='') as error_file, \
         (out / 'runs.csv').open('w', newline='') as run_file:
        samples, memory, errors, runs = map(csv.writer, (sample_file, memory_file, error_file, run_file))
        prefix = ['exposures', 'round', 'order', 'sync', 'execution', 'neighborhood']
        samples.writerow([*prefix, 'metric', 'trial', 'ms'])
        memory.writerow([*prefix, 'trial', 'peak_bytes', 'allocated_bytes', 'allocations', 'live_bytes'])
        errors.writerow([*prefix, 'comparison', 'max_abs', 'rmse'])
        runs.writerow([*prefix, 'started_utc', 'command'])
        for case_index, count in enumerate(sorted(set(args.counts))):
            selected = select_exposures(files, count)
            for round_index in range(args.rounds):
                offset = (round_index + case_index) % len(VARIANTS)
                order = VARIANTS[offset:] + VARIANTS[:offset]
                for position, (sync, execution, neighborhood) in enumerate(order):
                    command = [str(executable), '--levels', str(args.levels), '--warmups',
                               str(args.warmups), '--trials', str(args.trials), '--', *map(str, selected)]
                    env = os.environ.copy()
                    for key in ('FUSION_CUDA_MEMORY_BUDGET_MIB', 'FUSION_CUDA_BATCH_SIZE',
                                'FUSION_CUDA_CACHE_INPUTS'):
                        env.pop(key, None)
                    env.update(FUSION_CUDA_SYNC=sync, FUSION_CUDA_EXECUTION=execution,
                               FUSION_CUDA_NEIGHBORHOOD=neighborhood)
                    started = datetime.now(timezone.utc).isoformat()
                    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                    if result.returncode:
                        raise RuntimeError(f'Benchmark failed for {count}/{sync}/{execution}/{neighborhood}:\n'
                                           f'{result.stdout}\n{result.stderr}')
                    sample_rows, memory_rows, error_rows = parse_output(result.stdout, args.trials)
                    values = [count, round_index, position, sync, execution, neighborhood]
                    samples.writerows([*values, *row] for row in sample_rows)
                    memory.writerows([*values, *row] for row in memory_rows)
                    errors.writerows([*values, *row] for row in error_rows)
                    runs.writerow([*values, started, json.dumps(command)])
                    for stream in (sample_file, memory_file, error_file, run_file):
                        stream.flush()
                    print(f'{count} exposures, round {round_index + 1}: '
                          f'{sync}/{execution}/{neighborhood}', flush=True)
    metadata['environment']['gpu_after'] = command_output(['nvidia-smi', '-q'])
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
    print(f'Results: {out}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))

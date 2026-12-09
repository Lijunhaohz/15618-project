#!/usr/bin/env python3
"""Measure resident CUDA wall-time components on the report workloads."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess

from compare_cuda_sync import parse_output
from run_experiments import ROOT

STAGES = ('validation', 'setup', 'initial_alloc', 'upload', 'quality', 'normalization', 'gaussian', 'laplacian',
          'blend', 'reconstruction', 'output', 'cleanup')
CASES = ('memorial-3', 'memorial-16', 'corridor-3', 'corridor-7')
ERROR = re.compile(r'^Wall breakdown CUDA vs CPU: max_abs=([\d.eE+-]+) rmse=([\d.eE+-]+)$')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--trials', type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1 or args.trials < 1 or args.warmups < 0:
        parser.error('rounds and trials must be positive; warmups must be nonnegative')
    benchmark = args.benchmark.resolve()
    inputs = {case: [] for case in CASES}
    with (ROOT / 'results/bottleneck-analysis/inputs.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['case'] in inputs:
                path = ROOT / row['path']
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                    raise RuntimeError(f'Missing or changed input: {path}')
                inputs[row['case']].append(path)
    for case, images in inputs.items():
        if len(images) != int(case.rsplit('-', 1)[1]) or not all(path.is_file() for path in images):
            raise RuntimeError(f'Missing or inconsistent inputs for {case}')
    env = os.environ.copy()
    for key in ('FUSION_CUDA_MEMORY_BUDGET_MIB', 'FUSION_CUDA_BATCH_SIZE'):
        env.pop(key, None)
    env.update(FUSION_CUDA_WALL_BREAKDOWN='1', FUSION_CUDA_EXECUTION='resident',
               FUSION_CUDA_CACHE_INPUTS='off', FUSION_CUDA_SYNC='stage',
               FUSION_CUDA_NEIGHBORHOOD='fused', FUSION_CUDA_FUSE_ACCUMULATION='on')
    with args.output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'round', 'position', 'trial', *STAGES, 'other', 'total',
                         'uninstrumented_wall', 'max_abs', 'rmse'])
        for round_index in range(args.rounds):
            offset = round_index % len(CASES)
            for position, case in enumerate(CASES[offset:] + CASES[:offset]):
                command = [str(benchmark), '--levels', '5', '--warmups', str(args.warmups),
                           '--trials', str(args.trials), '--', *map(str, inputs[case])]
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                if result.returncode:
                    raise RuntimeError(f'Benchmark failed for {case}:\n{result.stdout}\n{result.stderr}')
                samples, _, _ = parse_output(result.stdout, args.trials)
                baseline = {int(trial): float(value) for metric, trial, value in samples
                            if metric == 'Fuse incl. transfers (wall)'}
                breakdowns, errors = {}, []
                for line in result.stdout.splitlines():
                    if line.startswith('Wall breakdown: '):
                        fields = dict(part.split('=', 1) for part in line.removeprefix('Wall breakdown: ').split())
                        trial = int(fields.pop('trial'))
                        if trial in breakdowns or set(fields) != {*STAGES, 'total'}:
                            raise RuntimeError(f'Invalid breakdown fields for {case}: {line}')
                        breakdowns[trial] = {key: float(value) for key, value in fields.items()}
                    if match := ERROR.match(line):
                        errors.append(tuple(float(value) for value in match.groups()))
                if sorted(breakdowns) != list(range(args.trials)) or len(errors) != args.trials:
                    raise RuntimeError(f'Missing breakdown or correctness result for {case}')
                for trial, values in sorted(breakdowns.items()):
                    if any(not math.isfinite(value) or value < 0 for value in values.values()):
                        raise RuntimeError(f'Invalid timing for {case} trial {trial}')
                    other = values['total'] - sum(values[stage] for stage in STAGES)
                    if values['total'] <= 0 or other < -1e-6 or other > values['total'] * 0.1:
                        raise RuntimeError(f'Breakdown does not cover the call for {case} trial {trial}')
                    writer.writerow([case, round_index, position, trial,
                                     *(values[stage] for stage in STAGES), other, values['total'],
                                     baseline[trial], *errors[trial]])
                stream.flush()
                print(f'round {round_index + 1}: {case}', flush=True)


if __name__ == '__main__':
    main()
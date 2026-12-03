#!/usr/bin/env python3
"""Capture comparable Nsight Systems timelines for the batch-size sweep."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_sweep import IMAGES, ROOT, VARIANTS

NSYS = '/usr/local/cuda/bin/nsys'
EXECUTABLE = '/tmp/fusion-sync-20261203-build/exposure_fusion'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warm', action='store_true',
                        help='profile a benchmark with warmups and one measured trial')
    args = parser.parse_args()
    if len(IMAGES) != 14:
        raise RuntimeError(f'Expected 14 Memorial images, found {len(IMAGES)}')
    with tempfile.TemporaryDirectory(prefix='fusion-batch-profile-') as tmp:
        for mode, batch in VARIANTS:
            label = f'batch-{batch}' if batch else mode
            if args.warm:
                label = f'warm-{label}'
            prefix = Path(__file__).with_name(label)
            if prefix.with_suffix('.nsys-rep').exists():
                raise FileExistsError(prefix.with_suffix('.nsys-rep'))
            env = os.environ.copy()
            for key in ('FUSION_CUDA_MEMORY_BUDGET_MIB', 'FUSION_CUDA_BATCH_SIZE'):
                env.pop(key, None)
            env.update(FUSION_CUDA_EXECUTION=mode, FUSION_CUDA_SYNC='stage',
                       FUSION_CUDA_NEIGHBORHOOD='fused')
            if batch:
                env['FUSION_CUDA_BATCH_SIZE'] = str(batch)
            command = [NSYS, 'profile', '--trace=cuda,osrt', '--sample=none',
                       '--cpuctxsw=none', '--stats=true', f'--output={prefix}']
            if args.warm:
                command += [str(Path(EXECUTABLE).with_name('cuda_benchmark')),
                            '--levels', '5', '--warmups', '3', '--trials', '1',
                            '--', *map(str, IMAGES)]
            else:
                command += [EXECUTABLE, '--backend', 'cuda', '--levels', '5',
                            '--output', str(Path(tmp) / 'fused.png'), *map(str, IMAGES)]
            result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
            prefix.with_suffix('.txt').write_text(result.stdout + '\n' + result.stderr)
            if result.returncode:
                raise RuntimeError(f'Nsight failed for {label}: {result.stderr}')
            print(f'profiled {label}', flush=True)


if __name__ == '__main__':
    main()

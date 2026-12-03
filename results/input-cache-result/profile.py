#!/usr/bin/env python3
"""Profile input caching with incremental and batched execution."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from run_sweep import IMAGES, ROOT


def main():
    if len(IMAGES) != 14:
        raise RuntimeError(f'Expected 14 Memorial images, found {len(IMAGES)}')
    with tempfile.TemporaryDirectory(prefix='fusion-input-cache-') as tmp:
        for mode, batch in [('incremental', None), ('batched', 7)]:
            for cache in ('off', 'on'):
                label = f'{mode}-{batch or 1}-cache-{cache}'
                prefix = Path(__file__).with_name(label)
                if prefix.with_suffix('.nsys-rep').exists():
                    raise FileExistsError(prefix.with_suffix('.nsys-rep'))
                env = os.environ.copy()
                for key in ('FUSION_CUDA_MEMORY_BUDGET_MIB', 'FUSION_CUDA_BATCH_SIZE'):
                    env.pop(key, None)
                env.update(FUSION_CUDA_EXECUTION=mode, FUSION_CUDA_SYNC='stage',
                           FUSION_CUDA_NEIGHBORHOOD='fused', FUSION_CUDA_CACHE_INPUTS=cache)
                if batch is not None:
                    env['FUSION_CUDA_BATCH_SIZE'] = str(batch)
                command = ['/usr/local/cuda/bin/nsys', 'profile', '--trace=cuda,osrt',
                           '--sample=none', '--cpuctxsw=none', '--stats=true',
                           f'--output={prefix}', '/tmp/fusion-sync-20261203-build/exposure_fusion',
                           '--backend', 'cuda', '--levels', '5', '--output',
                           str(Path(tmp) / 'fused.png'), *map(str, IMAGES)]
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                prefix.with_suffix('.txt').write_text(result.stdout + '\n' + result.stderr)
                if result.returncode:
                    raise RuntimeError(f'Nsight failed for {label}: {result.stderr}')
                print(json.dumps({'mode': mode, 'batch': batch, 'cache': cache,
                                  'command': command}), flush=True)


if __name__ == '__main__':
    main()

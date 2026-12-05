# Fused Laplacian accumulation: Memorial

Measured 2026-12-05 on an NVIDIA GeForce RTX 2080 (8 GiB), driver 550.67,
CUDA 11.7, Release build. Images are 484x714; five pyramid levels, incremental
execution, input cache off, stage synchronization, and
`FUSION_CUDA_NEIGHBORHOOD=fused`. The only changed setting was
`FUSION_CUDA_FUSE_ACCUMULATION=off` versus `on`.

Each case used three separate runs per mode, alternating order off/on,
on/off, off/on. Each run used two warmups and ten trials. Wall times are for
uninstrumented `fuse()` calls including transfers, excluding file I/O and CPU
reference computation. The table reports the median of all 30 wall samples
per mode, with the range of individual samples in parentheses.

| Exposures | Off median (range), ms | On median (range), ms | Median reduction |
|---:|---:|---:|---:|
| 3 | 9.487 (9.329–10.329) | 9.120 (9.054–9.548) | 3.86% |
| 9 | 23.705 (23.592–24.560) | 23.114 (23.031–23.376) | 2.49% |
| 14 | 35.861 (35.768–36.999) | 34.937 (34.841–35.165) | 2.58% |

Per-run wall medians in chronological order:

| Exposures | Off, ms | On, ms |
|---:|---|---|
| 3 | 9.710, 9.448, 9.437 | 9.077, 9.099, 9.236 |
| 9 | 24.180, 23.694, 23.647 | 23.120, 23.125, 23.081 |
| 14 | 35.835, 35.861, 35.876 | 34.957, 34.922, 34.908 |

In all three cases, tracked peak device buffers fell from 21,879,372 bytes
(20.866 MiB) to 17,732,460 bytes (16.911 MiB): 4,146,912 bytes
(3.955 MiB, 18.95%). This equals one 484x714 RGB float buffer. Allocation
count fell from 32 to 31. These figures exclude CUDA context and other
processes, and a different reconstruction peak or batch size can change the
overall savings.

The maximum absolute errors against CPU were 2.98e-7, 3.58e-7 and 2.98e-7
for 3, 9 and 14 exposures respectively, in both modes. The corresponding
RMSEs were 1.07e-8, 2.13e-8 and 2.37e-8. Separately generated PNG output
files were byte-identical between modes for each input set. This checks these
inputs, not bitwise equivalence for all possible images.

The new mode charges the fused vertical expansion, subtraction and blend to
the Laplacian profiling stage; the old mode charges blending separately.
Individual stage timings therefore cannot be compared directly. Runtime
benefits are workload-dependent; processing exposures individually can
increase launches in batched mode.

## Reproduction

Build `cuda_benchmark` and `exposure_fusion` in a CUDA Release build.
For example, the 14-exposure run is:

```sh
unset FUSION_CUDA_MEMORY_BUDGET_MIB FUSION_CUDA_BATCH_SIZE
export FUSION_CUDA_EXECUTION=incremental FUSION_CUDA_CACHE_INPUTS=off
export FUSION_CUDA_NEIGHBORHOOD=fused FUSION_CUDA_SYNC=stage
FUSION_CUDA_FUSE_ACCUMULATION=off /tmp/fusion-build/cuda_benchmark \
  --levels 5 --warmups 2 --trials 10 -- data/memorial/*.png
FUSION_CUDA_FUSE_ACCUMULATION=on /tmp/fusion-build/cuda_benchmark \
  --levels 5 --warmups 2 --trials 10 -- data/memorial/*.png
```

The 3-exposure selection was `00`, `08`, `15`; the 9-exposure selection was
`00`, `02`, `04`, `07`, `08`, `10`, `12`, `13`, `15`. Each name denotes a
PNG in `data/memorial/`. The 14-exposure case used all PNG files.

# Fused Laplacian accumulation: resident Memorial

Measured 2026-12-05 on an NVIDIA GeForce RTX 2080 (8 GiB), driver 550.67,
CUDA 11.7, Release build. Images are 484x714; five pyramid levels, resident
execution, stage synchronization, input cache off, and
`FUSION_CUDA_NEIGHBORHOOD=fused`. The only changed setting was
`FUSION_CUDA_FUSE_ACCUMULATION=off` versus `on`.

For each exposure count, three separate runs per mode used the order off/on,
on/off, off/on. Each run used two warmups and ten trials. Wall times measure
uninstrumented `fuse()` calls including transfers, excluding file I/O and CPU
reference computation. The table reports the median of all 30 wall samples
per mode and the range of individual samples.

| Exposures | Off median (range), ms | On median (range), ms | Median reduction |
|---:|---:|---:|---:|
| 3 | 8.682 (8.630–9.004) | 7.858 (7.771–8.810) | 9.49% |
| 9 | 20.800 (20.232–24.229) | 18.540 (18.481–18.799) | 10.86% |
| 14 | 30.098 (29.964–30.537) | 27.537 (27.424–27.921) | 8.51% |

Per-run wall medians in chronological order:

| Exposures | Off, ms | On, ms |
|---:|---|---|
| 3 | 8.726, 8.676, 8.656 | 7.918, 7.858, 7.786 |
| 9 | 21.144, 20.337, 22.564 | 18.663, 18.584, 18.503 |
| 14 | 30.107, 30.121, 30.068 | 27.571, 27.516, 27.531 |

The 9-exposure baseline showed greater variation between runs. Runtime
improvements are specific to this workload and device. The new path also
reuses one horizontal scratch allocation per level instead of allocating it
for every exposure, so the timings do not isolate kernel fusion alone.

| Exposures | Off peak, bytes (MiB) | On peak, bytes (MiB) | Peak reduction | Allocations off/on |
|---:|---:|---:|---:|---:|
| 3 | 59,760,268 (56.992) | 43,181,764 (41.181) | 27.74% | 47 / 34 |
| 9 | 145,420,444 (138.684) | 95,684,932 (91.252) | 34.20% | 71 / 34 |
| 14 | 216,803,924 (206.760) | 139,437,572 (132.978) | 35.68% | 91 / 34 |

These are tracked fusion buffers, excluding the CUDA context and other
processes. In these cases the measured reduction equals the full
per-exposure Laplacian pyramid, including the coarsest-level copy. Other
dimensions and level counts can shift the peak to another stage.

Maximum absolute errors against CPU were 2.98e-7, 3.58e-7 and 2.98e-7 for
3, 9 and 14 exposures, respectively, in both modes. Corresponding RMSEs
were 1.07e-8, 2.13e-8 and 2.37e-8. Separately generated PNG files were
byte-identical between modes for each input set; this does not establish
bitwise equivalence for all inputs.

The new mode charges the fused vertical expansion, subtraction and blend to
the Laplacian profiling stage; the old mode charges blending separately.
Individual stage timings therefore cannot be compared directly.

## Reproduction

Build `cuda_benchmark` and `exposure_fusion` in a CUDA Release build.
For example, the 14-exposure run is:

```sh
unset FUSION_CUDA_MEMORY_BUDGET_MIB FUSION_CUDA_BATCH_SIZE
export FUSION_CUDA_EXECUTION=resident FUSION_CUDA_CACHE_INPUTS=off
export FUSION_CUDA_NEIGHBORHOOD=fused FUSION_CUDA_SYNC=stage
FUSION_CUDA_FUSE_ACCUMULATION=off /tmp/fusion-build/cuda_benchmark \
  --levels 5 --warmups 2 --trials 10 -- data/memorial/*.png
FUSION_CUDA_FUSE_ACCUMULATION=on /tmp/fusion-build/cuda_benchmark \
  --levels 5 --warmups 2 --trials 10 -- data/memorial/*.png
```

The 3-exposure selection was `00`, `08`, `15`; the 9-exposure selection was
`00`, `02`, `04`, `07`, `08`, `10`, `12`, `13`, `15`. Each name denotes a
PNG in `data/memorial/`. The 14-exposure case used all PNG files.

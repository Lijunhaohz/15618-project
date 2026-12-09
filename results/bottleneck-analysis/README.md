# Final CUDA bottleneck analysis

## Setup and reproducibility

Measurements were taken on December 8, 2026 on the RTX 2080 / i7-9700 GHC
machine using source revision `508a7a4b7d0259da6458963280808bdb32d2769f`,
CUDA 11.7, and a fresh Release build. The initial GPU query showed 0% GPU
utilization and 16 MiB in use. `inputs.csv` contains the exact input paths and
SHA-256 hashes for each workload.
The 16-image Memorial bracket includes images 03 and 06 from
`data/basic-test-3`; the three-image subsets and seven-image Corridor bracket
match the comprehensive experiment.

Build and run from the repository root, using a fresh output directory:

```sh
cmake -S . -B /tmp/fusion-bottleneck-build -DCMAKE_BUILD_TYPE=Release \
  -DFUSION_ENABLE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11
cmake --build /tmp/fusion-bottleneck-build --parallel 4
python3 scripts/run_bottleneck_analysis.py --build /tmp/fusion-bottleneck-build \
  --output results/bottleneck-analysis-new
```

The driver measures resident/cache-off, incremental/cache-off, and
incremental/cache-on in rotated order, with three rounds, two warmups and five
trials. Each benchmark process checks profiled and uninstrumented CUDA output
against the CPU reference. `wall_samples.csv` contains individual wall times,
memory accounting, and errors; wall time excludes image loading and saving but
includes the entire fusion call.

After the timing sweep, one Nsight Systems CLI trace per case and variant was
recorded independently. Each CLI invocation performs one fusion call, with
loading and saving outside the GPU activity window. `timeline.csv` contains
the measured GPU activity, kernel totals, and transfers, and
`kernel_launches.csv` contains individual launch sizes and durations. Trace
durations are instrumented and should not be substituted for benchmark wall
time. Binary traces, SQLite exports, and logs are not retained, so the
original timelines cannot be reopened without repeating the experiment.

## Cache results

Wall medians below use all 15 samples. The paired improvement is the median of
the three per-round changes computed from that round's five-sample medians.
Peak memory counts requested GPU buffers, not driver or context memory.

| Workload | Uncached ms (min-max) | Cached ms (min-max) | Paired improvement | Peak MiB off/on |
|---|---:|---:|---:|---:|
| Memorial 3 | 9.93 (9.44-10.11) | 8.06 (7.47-8.37) | 19.8% | 16.91 / 24.82 |
| Memorial 16 | 40.23 (36.92-42.19) | 32.24 (31.27-33.76) | 19.5% | 16.91 / 76.23 |
| Corridor 3 | 157.07 (151.39-165.61) | 138.27 (133.64-141.14) | 11.9% | 307.78 / 451.78 |
| Corridor 7 | 317.20 (301.74-331.85) | 258.36 (255.57-278.29) | 17.1% | 307.78 / 739.78 |

All three paired changes were positive in each case, but three rounds do not
establish a confidence interval. Caching avoids the second upload while still
recomputing weights; its wall-time change is an intervention effect, not a
direct measurement of PCIe time or the total resident/incremental difference.
For Corridor 7, separate uncached/cached timelines recorded 1,056.96/528.48 MB
H2D and 122.12/53.71 ms summed GPU H2D durations. These are decimal MB and
single traces, not repeated benchmark timings.

For the resident Memorial 16 and Corridor 7 traces, all kernel durations sum to
5.02 and 30.39 ms; reduction, expansion, and fused expansion-accumulation sum
to 86.3% and 81.3% of those respective totals. GPU activity gaps in
`timeline.csv` are the complement of the union of kernel, copy, and memset
intervals between the first and last GPU event. They are not a wall-time
breakdown and cannot be attributed wholly to synchronization.

## Final synchronization ablation

The separate synchronization run used final fused accumulation and rotated
eight variants over eight rounds, with two warmups and three trials. The 14
images are the 14 available directly under `data/memorial`, not the 16-image
bracket above. Reproduce in a new directory with:

```sh
FUSION_CUDA_FUSE_ACCUMULATION=on python3 scripts/compare_cuda_sync.py \
  --benchmark /tmp/fusion-bottleneck-build/cuda_benchmark \
  --dataset data/memorial --output results/sync-final-new \
  --counts 3 14 --levels 5 --rounds 8 --warmups 2 --trials 3
```

For fused neighborhoods, the median paired change from per-kernel to stage
synchronization was 4.25% and 6.16% for resident execution at 3 and 14
exposures, and 3.83% and 4.67% for incremental execution. Individual rounds
include negative changes; individual wall samples are in `sync_samples.csv`.
The sync script clears the cache setting, whose
default is off. The fused-accumulation environment setting is supplied in the
command above; the original sync manifest did not record that variable.

## Kernel counters

Nsight Compute separately profiled resident/cache-off, using the final build and
the 16-image Memorial and 7-image Corridor inputs in `inputs.csv`. The metrics
were `gpu__time_duration.sum`,
`dram__throughput.avg.pct_of_peak_sustained_elapsed`,
`lts__throughput.avg.pct_of_peak_sustained_elapsed`,
`sm__throughput.avg.pct_of_peak_sustained_elapsed`,
`sm__warps_active.avg.pct_of_peak_sustained_active`, and
`smsp__thread_inst_executed_per_inst_executed.ratio`. Per-kernel filtering used
`--kernel-name regex:reduce_kernel` or `regex:expand_accumulate_kernel`.
Fine-level files contain the first 8 reduction or 4 accumulation launches;
coarse files use `--launch-count 1` with matching-kernel `--launch-skip`:

| Scene | Kernel | Fine skip | Coarse skip | Fine/coarse grid X |
|---|---|---:|---:|---:|
| Memorial 16 | reduction | 0 | 192 | 2025 / 33 |
| Memorial 16 | accumulation | 0 | 48 | 4050 / 65 |
| Corridor 7 | reduction | 0 | 84 | 36864 / 576 |
| Corridor 7 | accumulation | 0 | 21 | 65535 / 1152 |

Grid sizes were matched against ordered launches exported from the corresponding
resident Nsight Systems trace. For example, with the appropriate ordered inputs
from `inputs.csv`, a coarse reduction pass used:

```sh
FUSION_CUDA_EXECUTION=resident FUSION_CUDA_CACHE_INPUTS=off \
FUSION_CUDA_SYNC=stage FUSION_CUDA_NEIGHBORHOOD=fused \
FUSION_CUDA_FUSE_ACCUMULATION=on ncu --csv --log-file /tmp/ncu.csv \
  --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio \
  --kernel-name regex:reduce_kernel --launch-skip 192 --launch-count 1 \
  /tmp/fusion-bottleneck-build/exposure_fusion --backend cuda --levels 5 \
  --output /tmp/fused.png -- INPUTS_FROM_INPUTS_CSV
```

Counters are for individual replayed launches and can differ from the original
timeline. DRAM throughput and active-warps occupancy alone do not prove a
memory or occupancy bottleneck. Executed threads per warp instruction are not
branch-efficiency counters and do not rule out divergence.

The eight `ncu-*.csv` files retain the selected per-launch hardware counters.
To regenerate these data, rerun the experiments with the commands above;
the retained CSVs are sufficient to recompute the report's aggregate results.
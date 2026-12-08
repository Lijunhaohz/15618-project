# Memorial and Corridor benchmark environment

The two CSV files summarize experiments run on December 8, 2026:

- [memorial.csv](memorial.csv): 484 x 714 pixels, 3, 9, and 16 exposures.
- [corridor.csv](corridor.csv): 3072 x 2048 pixels, 3, 5, and 7 exposures.

Both use five pyramid levels and lexicographically ordered 8-bit RGB PNG
inputs. Exposures are selected evenly across each full bracket:

| Scene | Count | Selected exposure filenames |
|---|---:|---|
| Memorial | 3 | 00, 08, 15 |
| Memorial | 9 | 00, 02, 04, 06, 08, 09, 11, 13, 15 |
| Memorial | 16 | 00 through 15 |
| Corridor | 3 | 01, 04, 07 |
| Corridor | 5 | 01, 03, 04, 05, 07 |
| Corridor | 7 | 01 through 07 |

Names denote PNG files in `data/memorial/` or `data/corridor/`, except
Memorial exposures 03 and 06, which are `data/basic-test-3/memorial03.png`
and `data/basic-test-3/memorial06.png`. The duplicate Memorial 00 in
`data/basic-test-3/` was not included.

## Hardware and software

- CPU: Intel Core i7-9700, 8 cores, 3.00 GHz; the CPU reference is serial.
- GPU: NVIDIA GeForce RTX 2080, 8 GiB; driver 550.67.
- CUDA Toolkit: 11.7, nvcc V11.7.99.
- Release builds; CUDA host compiler `/usr/bin/g++-11`.
- CUDA baseline: milestone revision `defec75b555ac91871c829d5d4dabc97ef0850dc`,
  resident execution before scratch reuse, neighborhood fusion, and stage
  synchronization.
- CPU reference and CUDA final: revision
  `629ab313a52a27406911a3560c24ac7a3cfdb805`.

## Procedure and settings

Each configuration was run in three rounds, rotating the order of CPU,
CUDA baseline, and the three CUDA final budgets. Each run used two warmups
and ten measured trials. The CSV median, minimum, and maximum are computed
from the 30 uninstrumented wall-time samples across the three rounds.
Wall time includes fusion, GPU transfers, allocation, and cleanup, but
excludes image loading and saving.

CUDA final used automatic execution planning, stage synchronization, the
fused expansion/subtraction neighborhood variant, and fused Laplacian
accumulation. Input caching was off. The budgets and selected plans were:

| Scene | Budget (MiB) | Selected execution |
|---|---:|---|
| Memorial | 20 | Incremental, batch 1 |
| Memorial | 30 | Batched, batch 2 |
| Memorial | 160 | Resident, all exposures |
| Corridor | 320 | Incremental, batch 1 |
| Corridor | 480 | Batched, batch 2 |
| Corridor | 1400 | Resident, all exposures |

`peak_gpu_buffer_bytes` is the peak requested by tracked device buffers in
the profiled fusion call; it excludes CUDA context, driver, and other process
memory. `estimated_peak_bytes` is the planner estimate for the final CUDA
configuration; it is not available for the milestone baseline. CPU rows have
no GPU-memory measurement. `max_abs_vs_cpu` and `rmse_vs_cpu` are the maximum
reported floating-point output errors against the CPU reference across the
three runs. Individual samples and process logs are not retained.

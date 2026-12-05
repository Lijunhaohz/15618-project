# CUDA Optimization Techniques

Unless otherwise noted, the measurements below predate fused Laplacian
accumulation and correspond to `FUSION_CUDA_FUSE_ACCUMULATION=off`. The current
default is `on`.

## Reusing a temporary GPU buffer

Building each Gaussian pyramid level takes two passes. The first pass writes to a temporary GPU buffer, and the second pass reads it. Before, each reduction created and freed its own buffer. Now we create one buffer and reuse it for all reductions. The filter math stays the same.

For the Memorial scene at five pyramid levels, the results were:

| Exposures | CUDA wall time before / after (ms) | Gaussian stage before / after (ms) | Allocations before / after | Peak GPU buffers before / after (MiB) |
|---:|---:|---:|---:|---:|
| 3 | 10.882 / 9.779 | 1.444 / 0.681 | 74 / 51 | 56.992 / 56.992 |
| 9 | 26.298 / 23.968 | 1.875 / 1.635 | 146 / 75 | 138.684 / 138.684 |

Allocations decreased, while peak GPU buffer memory and the measured error stayed the same. The wall-time comparison uses a previously recorded baseline.

## Optimizing pyramid constrction

We tested two independent optimizations to the pyramid stages. The Gaussian filter reads nearby pixels. With **tiling**, a group of GPU threads loads a small row segment into shared memory so the threads can reuse the same pixels.

The Laplacian stage enlarges a smaller image and subtracts it from the larger image. Before, the GPU stored the enlarged image in a temporary buffer. With **fusion**, one kernel finishes the enlargement and subtracts each value right away.

The following five-level results compare tiling, fusion, and both together in the same run. Their baseline already includes the temporary-buffer reuse described above.

| Exposures | Variant | Gaussian stage (ms) | Laplacian stage (ms) | CUDA wall time (ms) | Wall speedup vs. same-run baseline | Allocations | Peak GPU buffers (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | Baseline | 0.680 | 0.918 | 9.246 | 1.0000x | 51 | 56.992 |
| 3 | Tiled | 0.768 | 0.916 | 9.312 | 0.9929x | 51 | 56.992 |
| 3 | Fused | 0.682 | 0.698 | 9.041 | 1.0227x | 47 | 56.992 |
| 3 | Tiled + fused | 0.767 | 0.679 | 9.091 | 1.0170x | 47 | 56.992 |
| 9 | Baseline | 1.627 | 2.164 | 21.958 | 1.0000x | 75 | 138.684 |
| 9 | Tiled | 1.726 | 2.081 | 21.813 | 1.0066x | 75 | 138.684 |
| 9 | Fused | 1.508 | 1.563 | 21.023 | 1.0445x | 71 | 138.684 |
| 9 | Tiled + fused | 1.728 | 1.566 | 21.277 | 1.0320x | 71 | 138.684 |

Tiling alone made the Gaussian stage slower for both exposure counts. Fusion alone gave the lowest wall time: 2.2% lower for 3 exposures and 4.3% lower for 9 exposures than the same-run baseline. It also removed four allocations per call, without changing peak GPU buffer memory.

The measured CUDA-versus-CPU errors were unchanged across the baseline and all variants:

| Exposures | Maximum absolute error | RMSE |
|---:|---:|---:|
| 3 | 2.980232e-07 | 1.068120e-08 |
| 9 | 3.576279e-07 | 2.133411e-08 |

Wall times are medians for the fusion call, including transfers but excluding image I/O. Stage times are CUDA event intervals and may include GPU idle time. These results cover one scene and resolution; the one-level cases in the source data do not perform pyramid reductions.

## Incremental and batched CUDA execution

The original design uses the **resident approach**, which uploads all exposures to the GPU and keeps thei intermediae pyramids in memory until blending is finished. This avoids repeating work, but needs more GPU memory as the number of photos grows.
```c++
upload_all_exposures(images);
weights = compute_weights_for_all(images);
normalize(weights);

build_all_pyramids(images, weights);
blended = blend_all_pyramids();
return reconstruct(blended);
```
The new approach processes exposures in smaller groups.
- **Incremental**: process one exposure at a time.
- **Batched**: process several exposures at a time, then reuse the same buffers for the next group.

It needs two passes because each photo’s normalized weight depends on all photos:
- Pass #1: Go through every group and accumulate the total weight for each pixel.
- Pass #2: Go through them again, recompute each photo’s weights, normalize using that total, and add its contribution to the blended pyramid.

```c++
// Pass 1: find the total weight at each pixel.
for (auto batch : batches(images, batch_size)) {
    upload(batch);
    weights = compute_weights(batch);
    weight_sum += weights;
}
// The weights are unormalized at this stage

// Pass 2: compute each batch's contribution.
for (auto batch : batches(images, batch_size)) {
    upload(batch);
    weights = compute_weights(batch);  // Recomputed
    weights /= weight_sum;

    pyramids = build_pyramids(batch, weights);
    blended += blend(pyramids);
}

return reconstruct(blended);
```

For fixed image dimensions and pyramid depth, exposure-dependent GPU buffer
storage grows with the batch size $B$ rather than the total number of exposures
$N$. The weight sum and blended pyramid still require fixed GPU storage, and
images are uploaded and weights calculated twice.

### Optional input cache

The two-pass approach normally uploads each exposure once per pass. The
optional input cache keeps the uploaded images on the GPU after the first pass,
so the second pass can reuse them. Weights are still recomputed and normalized
using the complete weight sum.

This trades GPU memory for fewer transfers: cached image storage grows with
the total number of exposures rather than the batch size. Set
`FUSION_CUDA_CACHE_INPUTS=on` to enable it; the default is `off`. The
memory-aware planner includes cached images in its estimate and reports an
error if the requested configuration does not fit the budget.

In a 14-exposure Memorial experiment, caching reduced incremental wall time
from 34.713 ms to 28.772 ms, while peak GPU buffers increased from 20.866 MiB
to 72.278 MiB. The paired median improvement was 17.19%; results may differ
for other scenes and devices. 

### Experimental results

The following results use the Memorial scene at 5 pyramid levels with the fused neighborhood variant. 

| Exposures | Resident wall time (ms) | Incremental wall time (ms) | Resident peak (MiB) | Incremental peak (MiB) | Peak reduction |
|---:|---:|---:|---:|---:|---:|
| 3 | 9.009 | 9.211 | 56.992 | 20.866 | 63.4% |
| 9 | 21.069 | 23.188 | 138.684 | 20.866 | 85.0% |
| 14 | 31.275 | 35.031 | 206.760 | 20.866 | 89.9% |

The results demonstrate that the incremental approach significantly reduces peak GPU-buffer memory usage, especially as the number of exposures increases. Its peak remains at 20.866 MiB across these cases, while the resident peak rises to 206.760 MiB for 14 exposures, a reduction of 89.9%. This memory saving comes at a cost: incremental wall time is 2.2% higher for 3 exposures and 12.0% higher for 14 exposures. The reported maximum absolute errors and RMSEs against the CPU are unchanged between the two modes for all three cases. 

Separate budget experiments used 14 exposures and five levels. The planner
selected batch size 1, 7, and 14 to represents the incremental, batched, and resident mode.

| GPU buffer budget (MiB) | Selected mode | Batch size | Wall time (ms) | Peak buffers (MiB) |
|---:|---|---:|---:|---:|
| 25 | Incremental | 1 | 37.634 | 20.866 |
| 100 | Batched | 7 | 38.300 | 94.666 |
| 256 | Resident | 14 | 34.050 | 206.760 |

The batched example fits between incremental and resident in peak buffer memory, but was not faster than incremental in these separate measurements.

Source data: [resident versus incremental](../results/incremental-mode-fusion-result/incremental-20261130-164838.csv),
[25 MiB](../results/incremental-mode-fusion-result/budget-25.csv),
[100 MiB](../results/incremental-mode-fusion-result/budget-100.csv), and
[256 MiB](../results/incremental-mode-fusion-result/budget-256.csv).

## Memory-aware planning

Different exposure counts and image sizes require different amounts of GPU memory. The **memory-aware planner** estimates the peak GPU-buffer memory needed by resident and batched execution, then chooses a mode that fits within a specified budget and the GPU's currently available memory.

The planner first checks whether the resident approach fits. If it does, it uses resident execution. Otherwise, it finds the largest batch size that fits and uses the two-pass approach described above. A batch size of one gives incremental execution; a larger batch processes several exposures at a time. If even one exposure does not fit, the planner reports an error.

```c++
limit = min(memory_budget, available_gpu_memory);

if (estimated_resident_memory <= limit)
    run_resident_execution();
else if (one_exposure_fits(limit))
    run_batched_execution(largest_batch_that_fits(limit));
else
    report_insufficient_memory();
```

For example, in the 14-exposure experiment above, a 25 MiB budget selected incremental execution, while a 100 MiB budget selected batches of seven. A 256 MiB budget allowed resident execution.

## Reducing synchronization between CUDA kernels

Before this change, each kernel launch was followed by an immediate launch-error
check and a device-wide synchronization. This made errors easier to locate, but
also made the CPU wait after every kernel. Incremental execution launches extra
kernels for its two passes, so it can incur more of these waits.

The new **stage synchronization** option keeps the immediate launch-error
check, but relies on the default stream to run dependent kernels in order.
Instead of synchronizing after every kernel, it checks for asynchronous
execution errors **at stage or batch boundaries**. 

To keep the original behavior for debugging purpose, we set two options:
- `FUSION_CUDA_SYNC=stage`: synchronize at stage or batch boundaries. This is the default for fusion calls when the variable is unset or empty.
- `FUSION_CUDA_SYNC=kernel`: retain the original kernel-level synchronization.

For example, the quality-weight stage previously waited after each kernel
(simplified):

```c++
grayscale_kernel<<<...>>>(...);
check_cuda(cudaGetLastError(), "grayscale launch");
check_cuda(cudaDeviceSynchronize(), "grayscale execution");

weight_kernel<<<...>>>(...);
check_cuda(cudaGetLastError(), "weight launch");
check_cuda(cudaDeviceSynchronize(), "weight execution");
```

With stage synchronization, the weight kernel follows the grayscale kernel
in the same stream, and execution is checked once at the stage boundary:

```c++
grayscale_kernel<<<...>>>(...);
check_cuda(cudaGetLastError(), "grayscale launch");

weight_kernel<<<...>>>(...);
check_cuda(cudaGetLastError(), "weight launch");
check_cuda(cudaStreamSynchronize(nullptr), "quality-weight stage");
```

### Analysis and experimental results

We first used Nsight Systems to record the original resident and incremental
execution timelines, then recorded the same cases with stage synchronization.
These single profiled runs used three Memorial exposures, five pyramid levels,
and the baseline neighborhood variant:

| Execution mode | Before: device synchronizations / API time | After: stream synchronizations / API time | Kernel launches |
|---|---:|---:|---:|
| Resident | 104 / 1.638 ms | 6 / 0.374 ms | 104 |
| Incremental | 129 / 2.400 ms | 7 / 1.534 ms | 129 |

These API times include waiting for GPU work and profiler effects; their
difference is not a direct measurement of CPU overhead saved. Removing the
device synchronizations does not remove all waiting: synchronous copies,
allocations, frees, and numerical checks remain. In the original traces,
resident made three host-to-device transfers, while incremental made six
because it uploads images in both passes.

We then measured wall time using 3 and 9 Memorial exposures at five levels. We rotated the order of the
eight combinations of synchronization, execution mode, and neighborhood
variant over eight rounds. Each run used three warmups and five measured
trials. The table shows the median of the per-round wall-time medians,
including transfers but excluding image I/O. 

| Exposures | Execution | Neighborhood | Per-kernel (ms) | Stage (ms) | Paired improvement |
|---:|---|---|---:|---:|---:|
| 3 | Resident | Baseline | 9.308 | 8.921 | 4.10% |
| 3 | Resident | Fused | 9.090 | 8.724 | 4.09% |
| 3 | Incremental | Baseline | 9.673 | 9.154 | 5.71% |
| 3 | Incremental | Fused | 9.520 | 9.083 | 4.58% |
| 9 | Resident | Baseline | 21.740 | 20.758 | 4.57% |
| 9 | Resident | Fused | 21.301 | 20.373 | 4.53% |
| 9 | Incremental | Baseline | 23.694 | 22.472 | 5.22% |
| 9 | Incremental | Fused | 23.374 | 22.172 | 5.10% |

Stage synchronization improved the median in all eight combinations and
worked with the fused variant. Results varied across rounds: for the
three-exposure resident baseline, stage synchronization was faster in seven
of eight rounds, with paired changes ranging from -0.54% to 16.48%.
Incremental remained slower than resident on these inputs despite the
improvement.

## Kernel Fusion: Laplacian construction and blending

The Laplacian pyramid was previously stored in GPU buffers and read again during blending. Now, after horizontal expansion, one kernel finishes the vertical expansion, subtracts it from the finer level, multiplies by the weight, and accumulates the result into the blended pyramid. The coarsest level is blended directly from the Gaussian pyramid. This avoids storing the Laplacian pyramid; a temporary buffer is still used for horizontal expansion.

The following results compare this change on the Memorial scene at five pyramid levels, using an RTX 2080, stage synchronization, and the fused neighborhood variant from stage 1. Input caching was off.

| Exposures | Execution | CUDA wall time before / after (ms) | Peak GPU buffers before / after (MiB) | Peak reduction |
|---:|---|---:|---:|---:|
| 3 | Resident | 8.682 / 7.858 | 56.992 / 41.181 | 27.74% |
| 9 | Resident | 20.800 / 18.540 | 138.684 / 91.252 | 34.20% |
| 14 | Resident | 30.098 / 27.537 | 206.760 / 132.978 | 35.68% |
| 3 | Incremental | 9.487 / 9.120 | 20.866 / 16.911 | 18.95% |
| 9 | Incremental | 23.705 / 23.114 | 20.866 / 16.911 | 18.95% |
| 14 | Incremental | 35.861 / 34.937 | 20.866 / 16.911 | 18.95% |

Resident wall time decreased by 8.51–10.86% and incremental wall time by 2.49–3.86%. The resident implementation also reuses the horizontal temporary buffer within each level, so its improvement does not isolate kernel fusion alone. The maximum absolute CUDA-versus-CPU error was at most 3.58e-7 in both modes, and the before and after PNG files were identical for these inputs.


# CUDA Optimization Techniques

## Reusing a temporary GPU buffer

Building each Gaussian pyramid level takes two passes. The first pass writes to a temporary GPU buffer, and the second pass reads it. Before, each reduction created and freed its own buffer. Now we create one buffer and reuse it for all reductions. The filter math stays the same.

For the Memorial scene at five pyramid levels, the results were:

| Exposures | CUDA wall time before / after (ms) | Gaussian stage before / after (ms) | Allocations before / after | Peak GPU buffers before / after (MiB) |
|---:|---:|---:|---:|---:|
| 3 | 10.882 / 9.779 | 1.444 / 0.681 | 74 / 51 | 56.992 / 56.992 |
| 9 | 26.298 / 23.968 | 1.875 / 1.635 | 146 / 75 | 138.684 / 138.684 |

Allocations decreased, while peak GPU buffer memory and the measured error stayed the same. The wall-time comparison uses a previously recorded baseline.

## Sharing nearby pixels

The Gaussian filter reads nearby pixels. With tiling, a group of GPU threads loads a small row segment into shared memory so the threads can reuse the same pixels.

## Combining two GPU steps

The Laplacian stage enlarges a smaller image and subtracts it from the larger image. Before, the GPU stored the enlarged image in a temporary buffer. Now one kernel finishes the enlargement and subtracts each value right away.

The following five-level results compare variants from the same run. Their baseline already includes the temporary-buffer reuse described above.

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

Source data: [Gaussian buffer reuse](../results/gaussian-buffer-reuse-result/gaussian-reuse-20261129-132526.csv) and [neighborhood variants](../results/neighborhood-tiling-result/neighborhood-20261129-135718.csv).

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
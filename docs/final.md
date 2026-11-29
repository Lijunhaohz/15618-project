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

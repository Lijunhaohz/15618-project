# Reusing a temporary GPU buffer

Building each Gaussian pyramid level takes two passes. The first pass writes to a temporary GPU buffer, and the second pass reads it. Before, each reduction created and freed its own buffer. Now we create one buffer and reuse it for all reductions. The filter math stays the same.

At five pyramid levels, GPU allocations dropped from 74 to 51 for 3 exposures and from 146 to 75 for 9 exposures. Peak GPU memory and the measured error stayed the same.

# Sharing nearby pixels

The Gaussian filter reads nearby pixels. With tiling, a group of GPU threads loads a small row segment into shared memory so the threads can reuse the same pixels. In our five-level tests, tiling made the Gaussian stage slower for both exposure counts.

# Combining two GPU steps

The Laplacian stage enlarges a smaller image and subtracts it from the larger image. Before, the GPU stored the enlarged image in a temporary buffer. Now one kernel finishes the enlargement and subtracts each value right away.

At five pyramid levels, fusion alone gave the lowest total GPU time. It was 2.2% lower for 3 exposures and 4.3% lower for 9 exposures than the baseline from the same run. Fusion removed four GPU allocations per call. Peak GPU memory and the measured error stayed the same.

# Reusing a temporary GPU buffer

Building each Gaussian pyramid level takes two passes. The first pass writes to a temporary GPU buffer, and the second pass reads it. Before, each reduction created and freed its own buffer. Now we create one buffer and reuse it for all reductions. The filter math stays the same.

At five pyramid levels, GPU allocations dropped from 74 to 51 for 3 exposures and from 146 to 75 for 9 exposures. Peak GPU memory and the measured error stayed the same.

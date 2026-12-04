# Memorial exposure bracket

This directory contains 14 RGB PNG images supplied for exposure-fusion
experiments. They are 484 x 714 pixels, with 8 bits per channel. The filenames
are `00.png` through `15.png`, except `03.png` and `06.png`; the corresponding
images are in `data/basic-test-3/` under their original names.

The original filenames correspond to the [OpenCV HDR exposure test set](https://github.com/opencv/opencv_extra/tree/4.x/testdata/cv/hdr/exposures).
That set's [readme](https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/hdr/exposures/readme.txt)
credits the images to Paul Debevec. Confirm the provenance and usage terms of
these supplied files before redistributing them or publishing results.

The files were moved without image preprocessing. Their matching dimensions
were checked; adjacent exposures showed no whole-pixel translation in a
gradient-based registration check.

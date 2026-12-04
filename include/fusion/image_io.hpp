/**
 * Declares functions for loading and saving RGB images.
 */
 
#pragma once

#include "fusion/image.hpp"

#include <string>

namespace fusion {

// Loads 8-bit RGB PNG, binary P6 PPM, and 8-bit RGB/YCbCr/grayscale JPEG.
RgbImage load_image(const std::string& path);
// Saves 8-bit RGB PNG or binary P6 PPM.
void save_image(const std::string& path, const RgbImage& image);

}  // namespace fusion

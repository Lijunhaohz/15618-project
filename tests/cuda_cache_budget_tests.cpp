#include "cuda_timing.hpp"
#include "fusion/backend.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc != 2) return 2;
    const std::string test = argv[1];
    std::vector<fusion::RgbImage> images;
    for (std::size_t exposure = 0; exposure < 10; ++exposure) {
        fusion::RgbImage image{80, 80, std::vector<float>(80 * 80 * 3)};
        for (std::size_t i = 0; i < image.pixels.size(); ++i) {
            image.pixels[i] = static_cast<float>((i * 37 + exposure * 53 + 7) % 256) / 255.0f;
        }
        images.push_back(std::move(image));
    }

    fusion::FusionOptions options;
    options.levels = 5;
    fusion::detail::CudaStageTimings timings;
    if (test == "invalid") {
        try {
            fusion::detail::profile_cuda_fuse(images, options, timings);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("FUSION_CUDA_CACHE_INPUTS") != std::string::npos) return 0;
            std::cerr << "Unexpected error: " << error.what() << '\n';
            return 1;
        }
        std::cerr << "Invalid input cache setting was accepted\n";
        return 1;
    }
    if (test == "reject") {
        try {
            fusion::detail::profile_cuda_fuse(images, options, timings);
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("memory budget") != std::string::npos) return 0;
            std::cerr << "Unexpected error: " << error.what() << '\n';
            return 1;
        }
        std::cerr << "Cached inputs exceeded the budget without being rejected\n";
        return 1;
    }
    if (test != "cached" && test != "uncached") return 2;
    const auto actual = fusion::detail::profile_cuda_fuse(images, options, timings);
    const auto expected = fusion::make_cpu_backend()->fuse(images, options);
    if (actual.pixels.size() != expected.pixels.size() || timings.resident_execution ||
        timings.peak_device_bytes > timings.estimated_peak_bytes || timings.live_device_bytes != 0) {
        std::cerr << "Invalid output or allocation accounting\n";
        return 1;
    }
    const std::size_t budget = (test == "cached" ? 2 : 1) * 1024 * 1024;
    if (timings.estimated_peak_bytes > budget) {
        std::cerr << "Execution plan exceeds the requested budget\n";
        return 1;
    }
    if (test == "cached" && timings.peak_device_bytes < images.size() * 80 * 80 * 3 * sizeof(float)) {
        std::cerr << "Cached image storage was not accounted for\n";
        return 1;
    }
    for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
        if (!std::isfinite(actual.pixels[i]) || std::abs(actual.pixels[i] - expected.pixels[i]) > 2e-5) {
            std::cerr << "Cached fusion differs from CPU at element " << i << '\n';
            return 1;
        }
    }
    return 0;
}

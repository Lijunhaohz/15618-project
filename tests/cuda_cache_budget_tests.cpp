#include "cuda_timing.hpp"
#include "fusion/backend.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
bool set_fused_accumulation(const char* value) {
#ifdef _WIN32
    return _putenv_s("FUSION_CUDA_FUSE_ACCUMULATION", value) == 0;
#else
    return setenv("FUSION_CUDA_FUSE_ACCUMULATION", value, 1) == 0;
#endif
}
}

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
    if (test == "default-fused" || test == "default-fused-auto") {
        const auto actual = fusion::detail::profile_cuda_fuse(images, options, timings);
        if (!set_fused_accumulation("on")) {
            std::cerr << "Cannot enable fused accumulation\n";
            return 1;
        }
        fusion::detail::CudaStageTimings enabled;
        const auto explicit_on = fusion::detail::profile_cuda_fuse(images, options, enabled);
        if (!set_fused_accumulation("off")) {
            std::cerr << "Cannot disable fused accumulation\n";
            return 1;
        }
        fusion::detail::CudaStageTimings disabled;
        const auto explicit_off = fusion::detail::profile_cuda_fuse(images, options, disabled);
        if (actual.pixels != explicit_on.pixels || actual.pixels.size() != explicit_off.pixels.size() ||
            timings.peak_device_bytes != enabled.peak_device_bytes ||
            timings.estimated_peak_bytes != enabled.estimated_peak_bytes ||
            timings.resident_execution != enabled.resident_execution ||
            timings.execution_batch_size != enabled.execution_batch_size ||
            timings.peak_device_bytes > timings.estimated_peak_bytes || timings.live_device_bytes != 0 ||
            disabled.peak_device_bytes > disabled.estimated_peak_bytes || disabled.live_device_bytes != 0 ||
            (test == "default-fused-auto" &&
             (!timings.resident_execution || disabled.resident_execution)) ||
            (test == "default-fused" && timings.peak_device_bytes >= disabled.peak_device_bytes)) {
            std::cerr << "Default fused accumulation differs from explicit on or off behavior\n";
            return 1;
        }
        for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
            if (!std::isfinite(actual.pixels[i]) ||
                std::abs(actual.pixels[i] - explicit_off.pixels[i]) > 2e-5) {
                std::cerr << "Default fused result differs at element " << i << '\n';
                return 1;
            }
        }
        return 0;
    }
    if (test == "resident-fused-budget") {
        try {
            fusion::detail::profile_cuda_fuse(images, options, timings);
            std::cerr << "Resident baseline exceeded the budget without being rejected\n";
            return 1;
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("memory budget") == std::string::npos) {
                std::cerr << "Unexpected error: " << error.what() << '\n';
                return 1;
            }
        }
        if (!set_fused_accumulation("on")) {
            std::cerr << "Cannot enable fused accumulation\n";
            return 1;
        }
        const auto actual = fusion::detail::profile_cuda_fuse(images, options, timings);
        const auto expected = fusion::make_cpu_backend()->fuse(images, options);
        if (!timings.resident_execution || timings.estimated_peak_bytes > 2 * 1024 * 1024 ||
            timings.peak_device_bytes > timings.estimated_peak_bytes || timings.live_device_bytes != 0 ||
            actual.pixels.size() != expected.pixels.size()) {
            std::cerr << "Resident fused execution failed under the budget\n";
            return 1;
        }
        for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
            if (!std::isfinite(actual.pixels[i]) ||
                std::abs(actual.pixels[i] - expected.pixels[i]) > 2e-5) {
                std::cerr << "Resident fused result differs at element " << i << '\n';
                return 1;
            }
        }
        return 0;
    }
    if (test == "fused" || test == "fused-planner" ||
        test == "resident-fused" || test == "resident-fused-planner") {
        const auto baseline = fusion::detail::profile_cuda_fuse(images, options, timings);
        const auto baseline_peak = timings.peak_device_bytes;
        if (!set_fused_accumulation("on")) {
            std::cerr << "Cannot set fused accumulation mode\n";
            return 1;
        }
        fusion::detail::CudaStageTimings fused;
        const auto actual = fusion::detail::profile_cuda_fuse(images, options, fused);
        const auto expected = fusion::make_cpu_backend()->fuse(images, options);
        if (actual.pixels.size() != expected.pixels.size() ||
            actual.pixels.size() != baseline.pixels.size() ||
            fused.live_device_bytes != 0 ||
            fused.peak_device_bytes > fused.estimated_peak_bytes ||
            (test == "fused" &&
             (fused.resident_execution || fused.execution_batch_size != 1 ||
              baseline_peak <= fused.peak_device_bytes ||
              baseline_peak - fused.peak_device_bytes != 80 * 80 * 3 * sizeof(float))) ||
            (test == "fused-planner" &&
             (fused.resident_execution || fused.execution_batch_size <= timings.execution_batch_size ||
              fused.estimated_peak_bytes > 1024 * 1024)) ||
            (test == "resident-fused" &&
             (!timings.resident_execution || !fused.resident_execution ||
              baseline_peak <= fused.peak_device_bytes)) ||
            (test == "resident-fused-planner" &&
             (timings.resident_execution || !fused.resident_execution ||
              fused.estimated_peak_bytes > 2 * 1024 * 1024))) {
            std::cerr << "Fused accumulation memory planning failed\n";
            return 1;
        }
        for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
            if (!std::isfinite(actual.pixels[i]) ||
                std::abs(actual.pixels[i] - expected.pixels[i]) > 2e-5 ||
                std::abs(actual.pixels[i] - baseline.pixels[i]) > 2e-5) {
                std::cerr << "Fused accumulation differs at element " << i << '\n';
                return 1;
            }
        }
        if (test == "fused" || test == "resident-fused") {
            options.levels = 1;
            if (!set_fused_accumulation("off")) {
                std::cerr << "Cannot disable fused accumulation\n";
                return 1;
            }
            const auto one_level_baseline = fusion::detail::profile_cuda_fuse(images, options, timings);
            if (!set_fused_accumulation("on")) {
                std::cerr << "Cannot enable fused accumulation\n";
                return 1;
            }
            const auto one_level_fused = fusion::detail::profile_cuda_fuse(images, options, fused);
            const auto one_level_cpu = fusion::make_cpu_backend()->fuse(images, options);
            if ((test == "fused" && timings.peak_device_bytes != fused.peak_device_bytes) ||
                (test == "resident-fused" &&
                 (timings.peak_device_bytes <= fused.peak_device_bytes || !fused.resident_execution)) ||
                fused.peak_device_bytes > fused.estimated_peak_bytes || fused.live_device_bytes != 0 ||
                one_level_fused.pixels.size() != one_level_baseline.pixels.size() ||
                one_level_fused.pixels.size() != one_level_cpu.pixels.size()) {
                std::cerr << "One-level fused execution failed\n";
                return 1;
            }
            for (std::size_t i = 0; i < one_level_fused.pixels.size(); ++i) {
                if (!std::isfinite(one_level_fused.pixels[i]) ||
                    std::abs(one_level_fused.pixels[i] - one_level_baseline.pixels[i]) > 2e-5 ||
                    std::abs(one_level_fused.pixels[i] - one_level_cpu.pixels[i]) > 2e-5) {
                    std::cerr << "One-level fused result differs at element " << i << '\n';
                    return 1;
                }
            }
        }
        return 0;
    }
    if (test == "invalid-fused") {
        try {
            fusion::detail::profile_cuda_fuse(images, options, timings);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("FUSION_CUDA_FUSE_ACCUMULATION") != std::string::npos) return 0;
            std::cerr << "Unexpected error: " << error.what() << '\n';
            return 1;
        }
        std::cerr << "Invalid fused accumulation setting was accepted\n";
        return 1;
    }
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

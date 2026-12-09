/**
 * Implements the CUDA backend for image fusion.
 */
#include "fusion/backend.hpp"
#include "cuda_sync.hpp"
#include "cuda_timing.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace fusion {
namespace {

using detail::check_cuda;
using detail::check_kernel;
using detail::check_stage;

void check_cuda_device() {
    int count = 0;
    check_cuda(cudaGetDeviceCount(&count), "CUDA backend unavailable (cudaGetDeviceCount)");
    if (count == 0) throw std::runtime_error("CUDA backend unavailable: no CUDA device detected");
}

class CudaEvent {
public:
    CudaEvent() {
        check_cuda(cudaEventCreate(&event_), "cudaEventCreate");
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    ~CudaEvent() {
        if (event_) {
            const auto status = cudaEventDestroy(event_);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "cudaEventDestroy during cleanup: %s\n",
                             cudaGetErrorString(status));
            }
        }
    }

    cudaEvent_t get() const { return event_; }

    void release() {
        const auto event = event_;
        event_ = nullptr;
        check_cuda(cudaEventDestroy(event), "cudaEventDestroy");
    }

private:
    cudaEvent_t event_ = nullptr;
};

class StageEvents {
public:
    explicit StageEvents(std::size_t count = 7) {
        events_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) events_.push_back(std::make_unique<CudaEvent>());
    }

    void record(std::size_t index) {
        check_cuda(cudaEventRecord(events_[index]->get()), "cudaEventRecord");
    }

    void finish(detail::CudaStageTimings& timings) {
        wait(6);
        timings.quality_ms = elapsed(0, 1);
        timings.normalization_ms = elapsed(1, 2);
        timings.gaussian_ms = elapsed(2, 3);
        timings.laplacian_ms = elapsed(3, 4);
        timings.blend_ms = elapsed(4, 5);
        timings.reconstruction_ms = elapsed(5, 6);
        timings.pipeline_ms = elapsed(0, 6);
        release();
    }

    void wait(std::size_t index) {
        check_cuda(cudaEventSynchronize(events_[index]->get()), "cudaEventSynchronize");
    }

    void release() {
        for (auto& event : events_) event->release();
    }

    float elapsed(std::size_t start, std::size_t end) const {
        float milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(&milliseconds, events_[start]->get(), events_[end]->get()),
                   "cudaEventElapsedTime");
        return milliseconds;
    }

private:
    std::vector<std::unique_ptr<CudaEvent>> events_;
};

class WallStages {
public:
    explicit WallStages(detail::CudaWallTimings* timings) : timings_(timings) {
        if (timings_) previous_ = std::chrono::steady_clock::now();
    }

    void mark(double detail::CudaWallTimings::* field) {
        if (!timings_) return;
        const auto now = std::chrono::steady_clock::now();
        timings_->*field = std::chrono::duration<double, std::milli>(now - previous_).count();
        previous_ = now;
    }

private:
    detail::CudaWallTimings* timings_;
    std::chrono::steady_clock::time_point previous_;
};

// Thread-local scope keeps allocation accounting out of ordinary timed calls.
thread_local detail::CudaStageTimings* allocation_stats = nullptr;

class AllocationScope {
public:
    explicit AllocationScope(detail::CudaStageTimings* stats) : previous_(allocation_stats) {
        allocation_stats = stats;
        if (stats) {
            stats->live_device_bytes = stats->peak_device_bytes = 0;
            stats->total_allocated_bytes = stats->allocation_count = 0;
        }
    }
    ~AllocationScope() { allocation_stats = previous_; }
private:
    detail::CudaStageTimings* previous_;
};

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : data_(nullptr), bytes_(0), stats_(allocation_stats) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("CUDA allocation size overflow");
        }
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
                   "cudaMalloc");
        bytes_ = count * sizeof(T);
        if (stats_) {
            stats_->live_device_bytes += bytes_;
            stats_->peak_device_bytes = std::max(stats_->peak_device_bytes, stats_->live_device_bytes);
            stats_->total_allocated_bytes += bytes_;
            ++stats_->allocation_count;
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Explicit release reports errors on success paths; this covers exception unwinding.
    ~DeviceBuffer() {
        if (data_) {
            const auto status = cudaFree(data_);
            if (status == cudaSuccess && stats_) stats_->live_device_bytes -= bytes_;
            if (status != cudaSuccess) {
                std::fprintf(stderr, "cudaFree during cleanup: %s\n", cudaGetErrorString(status));
            }
        }
    }

    T* get() const { return data_; }

    void release() {
        if (!data_) return;
        check_cuda(cudaFree(data_), "cudaFree");
        if (stats_) stats_->live_device_bytes -= bytes_;
        data_ = nullptr;
    }

private:
    T* data_;
    std::size_t bytes_;
    detail::CudaStageTimings* stats_;
};

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("CUDA buffer size overflow");
    }
    return a * b;
}

void validate_image(const RgbImage& image) {
    const auto width = image.width;
    const auto height = image.height;
    if (width == 0 || height == 0 ||
        width > std::numeric_limits<std::size_t>::max() / height ||
        width * height > std::numeric_limits<std::size_t>::max() / 3) {
        throw std::invalid_argument("Invalid image dimensions");
    }
    if (image.pixels.size() != width * height * 3) {
        throw std::invalid_argument("Input image must contain exactly three values per pixel");
    }
    for (const float value : image.pixels) {
        if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
            throw std::invalid_argument("Input image values must be finite and in [0, 1]");
        }
    }
}

void validate_images(const std::vector<RgbImage>& images) {
    if (images.empty()) {
        throw std::invalid_argument("At least one input image is required");
    }
    const auto width = images.front().width;
    const auto height = images.front().height;
    for (const auto& image : images) {
        if (image.width != width || image.height != height) {
            throw std::invalid_argument("Input image dimensions must match");
        }
        validate_image(image);
    }
}

void validate_weights(const std::vector<WeightMap>& weights) {
    if (weights.empty()) {
        throw std::invalid_argument("At least one weight map is required");
    }
    const auto width = weights.front().width;
    const auto height = weights.front().height;
    if (width == 0 || height == 0 ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        throw std::invalid_argument("Invalid weight map dimensions");
    }
    const auto pixel_count = width * height;
    for (const auto& map : weights) {
        if (map.width != width || map.height != height) {
            throw std::invalid_argument("Weight map dimensions must match");
        }
        if (map.pixels.size() != pixel_count) {
            throw std::invalid_argument("Weight map must contain one value per pixel");
        }
        for (const float value : map.pixels) {
            if (!std::isfinite(value) || value < 0.0f) {
                throw std::invalid_argument("Weights must be finite and nonnegative");
            }
        }
    }
}

constexpr unsigned int threads_per_block = 256;
constexpr unsigned int reduction_tile_outputs = 64;

enum class NeighborhoodVariant { baseline, tiled, fused, tiled_fused };

NeighborhoodVariant neighborhood_variant() {
    const char* setting = std::getenv("FUSION_CUDA_NEIGHBORHOOD");
    const std::string_view value = setting ? setting : "";
    if (value.empty() || value == "baseline") return NeighborhoodVariant::baseline;
    if (value == "tiled") return NeighborhoodVariant::tiled;
    if (value == "fused") return NeighborhoodVariant::fused;
    if (value == "tiled-fused") return NeighborhoodVariant::tiled_fused;
    throw std::invalid_argument("FUSION_CUDA_NEIGHBORHOOD must be baseline, tiled, fused, or tiled-fused");
}

bool cache_input_images() {
    const char* setting = std::getenv("FUSION_CUDA_CACHE_INPUTS");
    const std::string_view value = setting ? setting : "";
    if (value.empty() || value == "off") return false;
    if (value == "on") return true;
    throw std::invalid_argument("FUSION_CUDA_CACHE_INPUTS must be on or off");
}

bool fuse_laplacian_accumulation() {
    const char* setting = std::getenv("FUSION_CUDA_FUSE_ACCUMULATION");
    const std::string_view value = setting ? setting : "";
    if (value.empty() || value == "on") return true;
    if (value == "off") return false;
    throw std::invalid_argument("FUSION_CUDA_FUSE_ACCUMULATION must be on or off");
}

std::optional<std::size_t> positive_environment_value(const char* name) {
    const char* setting = std::getenv(name);
    if (!setting) return std::nullopt;
    const std::string_view value(setting);
    std::size_t number = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || number == 0) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return number;
}

unsigned int block_count(std::size_t work) {
    const auto blocks = work / threads_per_block + (work % threads_per_block != 0);
    return static_cast<unsigned int>(std::min<std::size_t>(blocks, 65535));
}

std::size_t half_rounded_up(std::size_t value) {
    return value / 2 + value % 2;
}

std::size_t max_pyramid_levels(std::size_t width, std::size_t height) {
    std::size_t levels = 1;
    while (levels < 5 && (width > 1 || height > 1)) {
        width = half_rounded_up(width);
        height = half_rounded_up(height);
        ++levels;
    }
    return levels;
}

struct ExecutionPlan {
    bool resident;
    std::size_t batch_size;
    std::size_t estimated_peak_bytes;
};

class FusionMemoryEstimate {
public:
    FusionMemoryEstimate(std::size_t width, std::size_t height, std::size_t levels, bool fused)
        : levels_(levels), fused_(fused) {
        for (std::size_t level = 0; level < levels; ++level) {
            pixels_[level] = checked_product(width, height);
            pyramid_pixels_ = add(pyramid_pixels_, pixels_[level]);
            if (level + 1 < levels) {
                expansion_[level] = multiply(3, checked_product(width, half_rounded_up(height)));
            }
            if (level == 0 && levels > 1) {
                reduction_ = multiply(3, checked_product(half_rounded_up(width), height));
            }
            width = half_rounded_up(width);
            height = half_rounded_up(height);
        }
        for (std::size_t level = 0; level + 1 < levels; ++level) {
            // Reconstruction holds expansion, output, horizontal scratch, and sometimes a prior result.
            const auto previous = level + 2 < levels ? multiply(3, pixels_[level + 1]) : 0;
            reconstruction_ = std::max(reconstruction_,
                                       add(add(multiply(6, pixels_[level]), expansion_[level]), previous));
        }
    }

    std::size_t resident(std::size_t exposures, bool fuse_accumulation) const {
        const auto gaussian = multiply(exposures, add(multiply(4, pyramid_pixels_), pixels_[0]));
        auto peak = add(gaussian, reduction_);
        auto live = gaussian;
        if (fuse_accumulation) {
            for (std::size_t level = 0; level < levels_; ++level) {
                live = add(live, multiply(3, pixels_[level]));
                peak = std::max(peak, add(live, expansion_[level]));
            }
            return bytes(std::max(peak, add(live, reconstruction_)));
        }
        for (std::size_t level = 0; level < levels_; ++level) {
            live = add(live, multiply(exposures, multiply(3, pixels_[level])));
            const auto expanded = !fused_ && level + 1 < levels_ ? multiply(3, pixels_[level]) : 0;
            peak = std::max(peak, add(add(live, expansion_[level]), expanded));
        }
        return bytes(std::max(peak, add(add(live, multiply(3, pyramid_pixels_)), reconstruction_)));
    }

    std::size_t batched(std::size_t batch, std::size_t image_exposures, bool fuse_accumulation) const {
        const auto blended = multiply(3, pyramid_pixels_);
        const auto laplacian = levels_ > 1 && !fuse_accumulation ? multiply(3, pixels_[0]) : 0;
        const auto per_exposure = add(add(multiply(4, pyramid_pixels_), pixels_[0]), laplacian);
        const auto fixed = add(add(blended, pixels_[0]), std::max(reduction_, expansion_[0]));
        const auto cached_images = multiply(multiply(3, pixels_[0]), image_exposures - batch);
        const auto processing = add(add(fixed, multiply(batch, per_exposure)), cached_images);
        return bytes(std::max(processing, add(blended, reconstruction_)));
    }

private:
    // Saturate so an unrepresentably large estimate cannot wrap around and appear to fit.
    static constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    static std::size_t add(std::size_t a, std::size_t b) {
        return b > maximum - a ? maximum : a + b;
    }
    static std::size_t multiply(std::size_t a, std::size_t b) {
        return a && b > maximum / a ? maximum : a * b;
    }
    static std::size_t bytes(std::size_t floats) {
        return add(multiply(floats, sizeof(float)), sizeof(int));
    }

    std::size_t levels_;
    bool fused_;
    std::array<std::size_t, 5> pixels_{}, expansion_{};
    std::size_t pyramid_pixels_ = 0, reduction_ = 0, reconstruction_ = 0;
};

ExecutionPlan plan_execution(std::size_t width, std::size_t height, std::size_t levels,
                             std::size_t exposures, bool fused, bool cache_inputs,
                             bool fuse_accumulation) {
    const FusionMemoryEstimate estimate(width, height, levels, fused);
    const auto batched_estimate = [&](std::size_t batch) {
        return estimate.batched(batch, cache_inputs ? exposures : batch, fuse_accumulation);
    };
    const auto budget_mib = positive_environment_value("FUSION_CUDA_MEMORY_BUDGET_MIB");
    const auto batch_size = positive_environment_value("FUSION_CUDA_BATCH_SIZE");
    const char* setting = std::getenv("FUSION_CUDA_EXECUTION");
    const std::string_view mode = setting && *setting ? setting : (budget_mib ? "auto" : "resident");
    if (mode != "resident" && mode != "incremental" && mode != "batched" && mode != "auto") {
        throw std::invalid_argument("FUSION_CUDA_EXECUTION must be resident, incremental, batched, or auto");
    }
    if (batch_size && mode != "batched") {
        throw std::invalid_argument("FUSION_CUDA_BATCH_SIZE requires batched execution");
    }
    if (mode == "batched" && !batch_size) {
        throw std::invalid_argument("Batched execution requires FUSION_CUDA_BATCH_SIZE");
    }
    if (mode != "auto" && !budget_mib) {
        if (mode == "resident") {
            return {true, exposures, estimate.resident(exposures, fuse_accumulation)};
        }
        const auto batch = std::min(batch_size.value_or(1), exposures);
        return {false, batch, batched_estimate(batch)};
    }

    const auto budget_bytes = budget_mib ? checked_product(*budget_mib, 1024 * 1024)
                                         : std::numeric_limits<std::size_t>::max();
    std::size_t available = 0, total = 0;
    check_cuda(cudaMemGetInfo(&available, &total), "query available CUDA memory");
    const auto limit = std::min(available, budget_bytes);
    const auto resident_bytes = estimate.resident(exposures, fuse_accumulation);
    if ((mode == "auto" || mode == "resident") && resident_bytes <= limit) {
        return {true, exposures, resident_bytes};
    }
    if (mode == "resident") {
        throw std::runtime_error("Resident CUDA execution exceeds the memory budget");
    }
    if (mode != "auto") {
        const auto batch = std::min(batch_size.value_or(1), exposures);
        const auto required = batched_estimate(batch);
        if (required > limit) throw std::runtime_error("Selected CUDA batch exceeds the memory budget");
        return {false, batch, required};
    }
    const auto minimum = batched_estimate(1);
    if (minimum > limit) {
        throw std::runtime_error("Even one exposure needs " + std::to_string(minimum) +
                                 " bytes of GPU buffers, but only " + std::to_string(limit) +
                                 " bytes are available under the memory budget");
    }
    // The two-pass path can fit all exposures even when the resident path cannot.
    std::size_t lower = 1, upper = exposures;
    while (lower < upper) {
        const auto middle = lower + (upper - lower) / 2 + 1;
        if (batched_estimate(middle) <= limit) lower = middle;
        else upper = middle - 1;
    }
    return {false, lower, batched_estimate(lower)};
}

__device__ std::size_t reflected_index(std::size_t index, int offset, std::size_t length) {
    // Reflect without repeating the edge, including repeated reflections for short axes.
    if (length == 1) return 0;
    int direction = offset < 0 ? -1 : 1;
    const int steps = offset < 0 ? -offset : offset;
    for (int step = 0; step < steps; ++step) {
        if ((direction < 0 && index == 0) || (direction > 0 && index == length - 1)) {
            direction = -direction;
        }
        index = direction < 0 ? index - 1 : index + 1;
    }
    return index;
}

__device__ float gaussian_coefficient(int offset) {
    constexpr float kernel[] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f,
                                4.0f / 16.0f, 1.0f / 16.0f};
    return kernel[offset + 2];
}

__global__ void reduce_kernel(const float* input, float* output,
                              std::size_t input_width, std::size_t input_height,
                              std::size_t output_width, std::size_t output_height,
                              std::size_t channels, bool horizontal) {
    const std::size_t count = output_width * output_height * channels;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const std::size_t channel = p % channels;
        const std::size_t x = (p / channels) % output_width;
        const std::size_t y = p / channels / output_width;
        float value = 0.0f;
        for (int offset = -2; offset <= 2; ++offset) {
            const auto sx = horizontal ? reflected_index(2 * x, offset, input_width) : x;
            const auto sy = horizontal ? y : reflected_index(2 * y, offset, input_height);
            value += gaussian_coefficient(offset) * input[(sy * input_width + sx) * channels + channel];
        }
        output[p] = value;
    }
}

__global__ void reduce_horizontal_tiled_kernel(const float* input, float* output,
                                               std::size_t width, std::size_t output_width,
                                               std::size_t channels, std::size_t tiles_per_row,
                                               std::size_t tile_count) {
    extern __shared__ float tile[];
    for (std::size_t block = blockIdx.x; block < tile_count; block += gridDim.x) {
        const auto y = block / tiles_per_row;
        const auto first_output = (block % tiles_per_row) * reduction_tile_outputs;
        const auto remaining = output_width - first_output;
        const auto outputs = remaining < reduction_tile_outputs ? remaining : reduction_tile_outputs;
        const auto first_input = 2 * first_output;
        const auto input_span = width - first_input;
        // Two halo samples on each side of the stride-two output centers.
        const auto tile_samples = 2 * outputs + 3;
        for (std::size_t i = threadIdx.x; i < tile_samples * channels; i += blockDim.x) {
            const auto local = i / channels;
            std::size_t x;
            if (local < 2) {
                x = reflected_index(first_input, static_cast<int>(local) - 2, width);
            } else if (local - 2 < input_span) {
                x = first_input + local - 2;
            } else {
                x = reflected_index(width - 1, static_cast<int>(local - 2 - input_span) + 1, width);
            }
            tile[i] = input[(y * width + x) * channels + i % channels];
        }
        __syncthreads();
        for (std::size_t i = threadIdx.x; i < outputs * channels; i += blockDim.x) {
            const auto local_output = i / channels;
            const auto channel = i % channels;
            float value = 0.0f;
            for (int offset = -2; offset <= 2; ++offset) {
                const auto sample = 2 * local_output + static_cast<unsigned int>(offset + 2);
                value += gaussian_coefficient(offset) * tile[sample * channels + channel];
            }
            output[(y * output_width + first_output) * channels + i] = value;
        }
        __syncthreads();
    }
}

template <bool subtract_expansion>
__global__ void expand_kernel(const float* input, float* output,
                              std::size_t input_width, std::size_t input_height,
                              std::size_t output_width, std::size_t output_height,
                              std::size_t channels, bool horizontal, const float* fine) {
    const std::size_t count = output_width * output_height * channels;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const std::size_t channel = p % channels;
        const std::size_t x = (p / channels) % output_width;
        const std::size_t y = p / channels / output_width;
        const auto coordinate = horizontal ? x : y;
        float value = 0.0f;
        for (int offset = -2; offset <= 2; ++offset) {
            // Only coarse samples where coordinate - offset is even contribute.
            const int delta = static_cast<int>(coordinate % 2) - offset;
            if (delta % 2 != 0) continue;
            const auto sx = horizontal ? reflected_index(x / 2, delta / 2, input_width) : x;
            const auto sy = horizontal ? y : reflected_index(y / 2, delta / 2, input_height);
            value += 2.0f * gaussian_coefficient(offset) *
                     input[(sy * input_width + sx) * channels + channel];
        }
        if constexpr (subtract_expansion) {
            output[p] = fine[p] - value;
        } else {
            output[p] = value;
        }
    }
}

__global__ void subtract_kernel(const float* fine, const float* expanded,
                                float* output, std::size_t count) {
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        output[p] = fine[p] - expanded[p];
    }
}

__global__ void blend_kernel(const float* weights, const float* images, float* output,
                             std::size_t pixels, std::size_t exposures, int* invalid) {
    // Each exposure occupies a contiguous plane; RGB channels are interleaved within it.
    const std::size_t count = pixels * 3;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        float value = 0.0f;
        for (std::size_t i = 0; i < exposures; ++i) {
            value += weights[i * pixels + p / 3] * images[i * count + p];
            if (!isfinite(value)) {
                atomicExch(invalid, 1);
                break;
            }
        }
        output[p] = value;
    }
}

__global__ void add_kernel(const float* fine, const float* expanded, float* output,
                           std::size_t count, int* invalid) {
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const float value = fine[p] + expanded[p];
        if (!isfinite(value)) atomicExch(invalid, 1);
        output[p] = value;
    }
}

void check_nonfinite(const DeviceBuffer<int>& flag, const char* message) {
    int invalid = 0;
    check_cuda(cudaMemcpy(&invalid, flag.get(), sizeof(int), cudaMemcpyDeviceToHost),
               "copy CUDA non-finite flag");
    if (invalid) throw std::overflow_error(message);
}

void expand_device(const float* input, std::size_t input_width, std::size_t input_height,
                   float* output, std::size_t output_width, std::size_t output_height,
                   const float* fine, float* horizontal) {
    const auto horizontal_count = checked_product(checked_product(output_width, input_height), 3);
    const auto count = checked_product(checked_product(output_width, output_height), 3);
    expand_kernel<false><<<block_count(horizontal_count), threads_per_block>>>(
        input, horizontal, input_width, input_height, output_width, input_height, 3, true, nullptr);
    check_kernel("CUDA horizontal expansion kernel");
    if (fine) {
        expand_kernel<true><<<block_count(count), threads_per_block>>>(
            horizontal, output, output_width, input_height, output_width, output_height, 3, false, fine);
        check_kernel("CUDA fused vertical expansion and subtraction kernel");
    } else {
        expand_kernel<false><<<block_count(count), threads_per_block>>>(
            horizontal, output, output_width, input_height, output_width, output_height, 3, false, nullptr);
        check_kernel("CUDA vertical expansion kernel");
    }
}

void expand_device(const float* input, std::size_t input_width, std::size_t input_height,
                   float* output, std::size_t output_width, std::size_t output_height,
                   const float* fine = nullptr) {
    DeviceBuffer<float> horizontal(checked_product(checked_product(output_width, input_height), 3));
    expand_device(input, input_width, input_height, output, output_width, output_height,
                  fine, horizontal.get());
    horizontal.release();
}

void reduce_device(const float* input, std::size_t width, std::size_t height,
                   float* output, std::size_t channels, float* horizontal, bool tiled = false) {
    const auto next_width = half_rounded_up(width);
    const auto next_height = half_rounded_up(height);
    const auto horizontal_count = checked_product(checked_product(next_width, height), channels);
    const auto count = checked_product(checked_product(next_width, next_height), channels);
    if (tiled) {
        const auto tiles_per_row = (next_width - 1) / reduction_tile_outputs + 1;
        const auto tile_count = checked_product(tiles_per_row, height);
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(tile_count, 65535));
        const auto shared_bytes = (2 * reduction_tile_outputs + 3) * channels * sizeof(float);
        reduce_horizontal_tiled_kernel<<<blocks, 128, shared_bytes>>>(
            input, horizontal, width, next_width, channels, tiles_per_row, tile_count);
    } else {
        reduce_kernel<<<block_count(horizontal_count), threads_per_block>>>(
            input, horizontal, width, height, next_width, height, channels, true);
    }
    check_kernel("CUDA horizontal reduction kernel");
    reduce_kernel<<<block_count(count), threads_per_block>>>(
        horizontal, output, next_width, height, next_width, next_height, channels, false);
    check_kernel("CUDA vertical reduction kernel");
}

void reduce_device(const float* input, std::size_t width, std::size_t height,
                   float* output, std::size_t channels) {
    const auto horizontal_count = checked_product(
        checked_product(half_rounded_up(width), height), channels);
    DeviceBuffer<float> horizontal(horizontal_count);
    reduce_device(input, width, height, output, channels, horizontal.get());
    horizontal.release();
}

struct DeviceLevel {
    std::size_t width;
    std::size_t height;
    std::unique_ptr<DeviceBuffer<float>> pixels;
};

std::vector<DeviceLevel> gaussian_levels(const float* input, std::size_t width,
                                         std::size_t height, std::size_t channels,
                                         std::size_t levels) {
    std::vector<DeviceLevel> result;
    result.reserve(levels);
    auto count = checked_product(checked_product(width, height), channels);
    result.push_back({width, height, std::make_unique<DeviceBuffer<float>>(count)});
    check_cuda(cudaMemcpy(result.back().pixels->get(), input, count * sizeof(float),
                          cudaMemcpyHostToDevice), "copy pyramid input to CUDA");

    while (result.size() < levels) {
        const auto& previous = result.back();
        const auto next_width = half_rounded_up(previous.width);
        const auto next_height = half_rounded_up(previous.height);
        count = checked_product(checked_product(next_width, next_height), channels);
        auto next = std::make_unique<DeviceBuffer<float>>(count);
        reduce_device(previous.pixels->get(), previous.width, previous.height, next->get(), channels);
        result.push_back({next_width, next_height, std::move(next)});
    }
    return result;
}

void release_levels(std::vector<DeviceLevel>& levels) {
    for (auto& level : levels) level.pixels->release();
}

struct DeviceReconstruction {
    // For one level, pixels points into the input pyramid and storage is empty.
    const float* pixels;
    std::unique_ptr<DeviceBuffer<float>> storage;
};

DeviceReconstruction reconstruct_device(const std::vector<DeviceLevel>& blended,
                                        const DeviceBuffer<int>& invalid) {
    const float* current = blended.back().pixels->get();
    std::unique_ptr<DeviceBuffer<float>> reconstructed;
    for (std::size_t level = blended.size() - 1; level > 0; --level) {
        const auto& finer = blended[level - 1];
        const auto& coarse = blended[level];
        const auto count = finer.width * finer.height * 3;
        DeviceBuffer<float> expanded(count);
        auto next = std::make_unique<DeviceBuffer<float>>(count);
        expand_device(current, coarse.width, coarse.height, expanded.get(),
                      finer.width, finer.height);
        add_kernel<<<block_count(count), threads_per_block>>>(
            finer.pixels->get(), expanded.get(), next->get(), count, invalid.get());
        check_kernel("CUDA reconstruction addition kernel");
        check_nonfinite(invalid, "Non-finite value produced during reconstruction");
        expanded.release();
        if (reconstructed) reconstructed->release();
        reconstructed = std::move(next);
        current = reconstructed->get();
    }
    return {current, std::move(reconstructed)};
}

__global__ void grayscale_kernel(const float* images, float* gray, std::size_t count) {
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        gray[p] = 0.299f * images[3 * p] + 0.587f * images[3 * p + 1] +
                  0.114f * images[3 * p + 2];
    }
}

__global__ void weight_kernel(const float* images, const float* gray, float* weights,
                              std::size_t width, std::size_t height, std::size_t count) {
    const std::size_t pixels = width * height;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const std::size_t pixel = p % pixels;
        const std::size_t base = p - pixel;
        const std::size_t x = pixel % width;
        const std::size_t y = pixel / width;
        const std::size_t left = x == 0 ? (width == 1 ? 0 : 1) : x - 1;
        const std::size_t right = x == width - 1 ? (width == 1 ? 0 : x - 1) : x + 1;
        const std::size_t up = y == 0 ? (height == 1 ? 0 : 1) : y - 1;
        const std::size_t down = y == height - 1 ? (height == 1 ? 0 : y - 1) : y + 1;
        const float contrast = fabsf(gray[base + y * width + left] +
                                     gray[base + y * width + right] +
                                     gray[base + up * width + x] +
                                     gray[base + down * width + x] - 4.0f * gray[p]);
        const float r = images[3 * p];
        const float g = images[3 * p + 1];
        const float b = images[3 * p + 2];
        const float mean = (r + g + b) / 3.0f;
        const float saturation = sqrtf(((r - mean) * (r - mean) +
                                        (g - mean) * (g - mean) +
                                        (b - mean) * (b - mean)) / 3.0f);
        const float exposedness =
            expf(-(r - 0.5f) * (r - 0.5f) / (2.0f * 0.2f * 0.2f)) *
            expf(-(g - 0.5f) * (g - 0.5f) / (2.0f * 0.2f * 0.2f)) *
            expf(-(b - 0.5f) * (b - 0.5f) / (2.0f * 0.2f * 0.2f));
        weights[p] = contrast * saturation * exposedness + 1e-12f;
    }
}

__global__ void normalize_kernel(float* weights, std::size_t pixels,
                                 std::size_t exposures, int* invalid_sum) {
    // One thread owns a pixel across all exposure planes, so normalization is in place.
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < pixels; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < exposures; ++i) {
            sum += weights[i * pixels + p];
        }
        if (!isfinite(sum) || sum <= 0.0f) {
            atomicExch(invalid_sum, 1);
            continue;
        }
        for (std::size_t i = 0; i < exposures; ++i) {
            weights[i * pixels + p] /= sum;
        }
    }
}

__global__ void accumulate_weights_kernel(const float* weights, float* sums,
                                          std::size_t pixels, std::size_t exposures,
                                          int* invalid_sum) {
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < pixels; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        float sum = sums[p];
        for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
            sum += weights[exposure * pixels + p];
        }
        sums[p] = sum;
        if (invalid_sum && (!isfinite(sum) || sum <= 0.0f)) atomicExch(invalid_sum, 1);
    }
}

__global__ void normalize_batch_kernel(float* weights, const float* sums, std::size_t pixels,
                                       std::size_t count) {
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        weights[p] /= sums[p % pixels];
    }
}

__global__ void accumulate_blend_kernel(const float* weights, const float* image,
                                       float* blended, std::size_t pixels,
                                       std::size_t exposures, int* invalid) {
    const auto count = pixels * 3;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        float value = blended[p];
        for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
            value += weights[exposure * pixels + p / 3] * image[exposure * count + p];
            if (!isfinite(value)) {
                atomicExch(invalid, 1);
                break;
            }
        }
        blended[p] = value;
    }
}

__global__ void expand_accumulate_kernel(const float* horizontal, const float* fine,
                                         const float* weights, float* blended,
                                         std::size_t width, std::size_t height,
                                         std::size_t coarse_height, int* invalid) {
    const auto pixels = width * height;
    const auto count = pixels * 3;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const auto channel = p % 3;
        const auto x = (p / 3) % width;
        const auto y = p / (width * 3);
        float expanded = 0.0f;
        for (int offset = -2; offset <= 2; ++offset) {
            const int delta = static_cast<int>(y % 2) - offset;
            if (delta % 2 != 0) continue;
            const auto sy = reflected_index(y / 2, delta / 2, coarse_height);
            expanded += 2.0f * gaussian_coefficient(offset) * horizontal[(sy * width + x) * 3 + channel];
        }
        const float value = blended[p] + weights[p / 3] * (fine[p] - expanded);
        if (!isfinite(value)) atomicExch(invalid, 1);
        blended[p] = value;
    }
}

void expand_accumulate_device(const float* coarse, std::size_t coarse_width, std::size_t coarse_height,
                              const float* fine, const float* weights, float* blended,
                              std::size_t width, std::size_t height, std::size_t exposures,
                              float* scratch, int* invalid) {
    const auto pixels = checked_product(width, height);
    const auto rgb_count = checked_product(pixels, 3);
    const auto coarse_rgb = checked_product(checked_product(coarse_width, coarse_height), 3);
    const auto horizontal_count = checked_product(checked_product(width, coarse_height), 3);
    for (std::size_t i = 0; i < exposures; ++i) {
        expand_kernel<false><<<block_count(horizontal_count), threads_per_block>>>(
            coarse + i * coarse_rgb, scratch, coarse_width, coarse_height,
            width, coarse_height, 3, true, nullptr);
        check_kernel("CUDA fused accumulation horizontal expansion kernel");
        expand_accumulate_kernel<<<block_count(rgb_count), threads_per_block>>>(
            scratch, fine + i * rgb_count, weights + i * pixels, blended,
            width, height, coarse_height, invalid);
        check_kernel("CUDA fused Laplacian accumulation kernel");
    }
}

RgbImage fuse_batched(const std::vector<RgbImage>& images, std::size_t levels,
                      std::size_t batch_size, bool tiled, bool fused, bool cache_inputs,
                      bool fuse_accumulation, detail::CudaStageTimings* timings) {
    const auto width = images.front().width;
    const auto height = images.front().height;
    const auto pixels = checked_product(width, height);
    const auto rgb_count = checked_product(pixels, 3);
    const auto blocks = block_count(pixels);
    const auto batch_pixels = checked_product(pixels, batch_size);
    DeviceBuffer<float> sums(pixels), gray(batch_pixels);
    DeviceBuffer<int> invalid(1);
    check_cuda(cudaMemset(sums.get(), 0, pixels * sizeof(float)), "clear CUDA weight sums");
    check_cuda(cudaMemset(invalid.get(), 0, sizeof(int)), "initialize CUDA batched flag");

    std::vector<DeviceLevel> gaussian_images, gaussian_weights, blended;
    gaussian_images.reserve(levels);
    gaussian_weights.reserve(levels);
    blended.reserve(levels);
    gaussian_images.push_back({width, height, std::make_unique<DeviceBuffer<float>>(
        checked_product(checked_product(pixels, cache_inputs ? images.size() : batch_size), 3))});
    gaussian_weights.push_back({width, height, std::make_unique<DeviceBuffer<float>>(batch_pixels)});
    auto* image = gaussian_images.front().pixels->get();
    auto* weights = gaussian_weights.front().pixels->get();
    const auto upload = [&](std::size_t first, std::size_t count, float* destination) {
        for (std::size_t i = 0; i < count; ++i) {
            check_cuda(cudaMemcpy(destination + i * rgb_count, images[first + i].pixels.data(),
                                  rgb_count * sizeof(float), cudaMemcpyHostToDevice),
                       "copy exposure to CUDA");
        }
    };
    const auto compute_weights = [&](std::size_t count, const float* current_image) {
        const auto active_pixels = count * pixels;
        grayscale_kernel<<<block_count(active_pixels), threads_per_block>>>(current_image, gray.get(), active_pixels);
        check_kernel("CUDA batched grayscale kernel");
        weight_kernel<<<block_count(active_pixels), threads_per_block>>>(
            current_image, gray.get(), weights, width, height, active_pixels);
        check_kernel("CUDA batched weight kernel");
    };
    std::unique_ptr<StageEvents> events;
    if (timings) {
        events = std::make_unique<StageEvents>(4);
        events->record(2);
    }
    // Reuse the phase events for each batch and sum the intervals by stage.
    detail::CudaStageTimings measured;
    const auto measure = [&](float detail::CudaStageTimings::* field, const auto& operation) {
        if (events) events->record(0);
        operation();
        if (events) {
            events->record(1);
            events->wait(1);
            measured.*field += events->elapsed(0, 1);
        }
    };

    // Pass one keeps only the sum across exposures, in input order.
    for (std::size_t first = 0; first < images.size();) {
        const auto count = std::min(batch_size, images.size() - first);
        auto* current_image = image + (cache_inputs ? first * rgb_count : 0);
        upload(first, count, current_image);
        measure(&detail::CudaStageTimings::quality_ms, [&] { compute_weights(count, current_image); });
        first += count;
        measure(&detail::CudaStageTimings::normalization_ms, [&] {
            accumulate_weights_kernel<<<blocks, threads_per_block>>>(
                weights, sums.get(), pixels, count, first == images.size() ? invalid.get() : nullptr);
            check_kernel("CUDA weight sum accumulation kernel");
        });
        check_stage("CUDA batched weight-sum stage");
    }
    int invalid_sum = 0;
    check_cuda(cudaMemcpy(&invalid_sum, invalid.get(), sizeof(int), cudaMemcpyDeviceToHost),
               "copy CUDA sum flag");
    if (invalid_sum) {
        throw std::invalid_argument("Weight sum must be finite and positive at every pixel");
    }

    // Reuse the same pyramid storage for every batch, including the final partial batch.
    std::size_t level_width = width, level_height = height;
    for (std::size_t level = 0; level < levels; ++level) {
        const auto count = checked_product(level_width, level_height);
        const auto channels = checked_product(count, 3);
        if (level > 0) {
            gaussian_images.push_back({level_width, level_height,
                                       std::make_unique<DeviceBuffer<float>>(
                                           checked_product(channels, batch_size))});
            gaussian_weights.push_back({level_width, level_height,
                                        std::make_unique<DeviceBuffer<float>>(
                                            checked_product(count, batch_size))});
        }
        blended.push_back({level_width, level_height, std::make_unique<DeviceBuffer<float>>(channels)});
        check_cuda(cudaMemset(blended.back().pixels->get(), 0, channels * sizeof(float)),
                   "clear CUDA blended level");
        level_width = half_rounded_up(level_width);
        level_height = half_rounded_up(level_height);
    }
    std::optional<DeviceBuffer<float>> filter_scratch, laplacian;
    if (levels > 1) {
        const auto reduction_count = checked_product(half_rounded_up(width), height);
        const auto expansion_count = checked_product(width, half_rounded_up(height));
        filter_scratch.emplace(checked_product(std::max(reduction_count, expansion_count), 3));
        if (!fuse_accumulation) laplacian.emplace(checked_product(rgb_count, batch_size));
    }

    // Pass two adds each batch's normalized exposures to the running blended pyramid.
    for (std::size_t first = 0; first < images.size();) {
        const auto count = std::min(batch_size, images.size() - first);
        auto* current_image = image + (cache_inputs ? first * rgb_count : 0);
        if (!cache_inputs) upload(first, count, current_image);
        first += count;
        measure(&detail::CudaStageTimings::quality_ms, [&] { compute_weights(count, current_image); });
        measure(&detail::CudaStageTimings::normalization_ms, [&] {
            const auto active_pixels = count * pixels;
            normalize_batch_kernel<<<block_count(active_pixels), threads_per_block>>>(
                weights, sums.get(), pixels, active_pixels);
            check_kernel("CUDA batched normalization kernel");
        });
        measure(&detail::CudaStageTimings::gaussian_ms, [&] {
            for (std::size_t level = 1; level < levels; ++level) {
                const auto& previous = gaussian_images[level - 1];
                const auto& next = gaussian_images[level];
                const auto previous_pixels = previous.width * previous.height;
                const auto next_pixels = next.width * next.height;
                for (std::size_t i = 0; i < count; ++i) {
                    const auto* previous_image = level == 1 ? current_image : previous.pixels->get();
                    reduce_device(previous_image + i * previous_pixels * 3,
                                  previous.width, previous.height,
                                  next.pixels->get() + i * next_pixels * 3, 3, filter_scratch->get(), tiled);
                    reduce_device(gaussian_weights[level - 1].pixels->get() + i * previous_pixels,
                                  previous.width, previous.height,
                                  gaussian_weights[level].pixels->get() + i * next_pixels,
                                  1, filter_scratch->get(), tiled);
                }
            }
        });
        for (std::size_t level = 0; level < levels; ++level) {
            const auto& fine = gaussian_images[level];
            const auto level_pixels = fine.width * fine.height;
            const auto level_rgb = level_pixels * 3;
            const auto* fine_image = level == 0 ? current_image : fine.pixels->get();
            const float* contribution = fine_image;
            if (level + 1 < levels && fuse_accumulation) {
                const auto& coarse = gaussian_images[level + 1];
                measure(&detail::CudaStageTimings::laplacian_ms, [&] {
                    expand_accumulate_device(coarse.pixels->get(), coarse.width, coarse.height,
                                             fine_image, gaussian_weights[level].pixels->get(),
                                             blended[level].pixels->get(), fine.width, fine.height,
                                             count, filter_scratch->get(), invalid.get());
                });
                continue;
            }
            if (level + 1 < levels) {
                const auto& coarse = gaussian_images[level + 1];
                measure(&detail::CudaStageTimings::laplacian_ms, [&] {
                    const auto coarse_rgb = coarse.width * coarse.height * 3;
                    for (std::size_t i = 0; i < count; ++i) {
                        const auto* fine_input = fine_image + i * level_rgb;
                        auto* output = laplacian->get() + i * level_rgb;
                        expand_device(coarse.pixels->get() + i * coarse_rgb, coarse.width, coarse.height,
                                      output, fine.width, fine.height,
                                      fused ? fine_input : nullptr, filter_scratch->get());
                        if (!fused) {
                            // Each thread reads and overwrites only its own expanded element.
                            subtract_kernel<<<block_count(level_rgb), threads_per_block>>>(
                                fine_input, output, output, level_rgb);
                            check_kernel("CUDA batched Laplacian subtraction kernel");
                        }
                    }
                });
                contribution = laplacian->get();
            }
            measure(&detail::CudaStageTimings::blend_ms, [&] {
                accumulate_blend_kernel<<<block_count(level_rgb), threads_per_block>>>(
                    gaussian_weights[level].pixels->get(), contribution, blended[level].pixels->get(),
                    level_pixels, count, invalid.get());
                check_kernel("CUDA batched blending kernel");
            });
        }
        check_stage("CUDA batched pyramid and blending stage");
    }
    check_nonfinite(invalid, "Non-finite value produced while blending");
    if (laplacian) laplacian->release();
    if (filter_scratch) filter_scratch->release();
    release_levels(gaussian_weights);
    release_levels(gaussian_images);
    sums.release();
    gray.release();
    DeviceReconstruction reconstructed{};
    measure(&detail::CudaStageTimings::reconstruction_ms, [&] {
        reconstructed = reconstruct_device(blended, invalid);
    });
    check_stage("CUDA batched reconstruction stage");
    if (events) {
        events->record(3);
        events->wait(3);
        timings->quality_ms = measured.quality_ms;
        timings->normalization_ms = measured.normalization_ms;
        timings->gaussian_ms = measured.gaussian_ms;
        timings->laplacian_ms = measured.laplacian_ms;
        timings->blend_ms = measured.blend_ms;
        timings->reconstruction_ms = measured.reconstruction_ms;
        timings->pipeline_ms = events->elapsed(2, 3);
        events->release();
    }
    RgbImage result{width, height, std::vector<float>(rgb_count)};
    check_cuda(cudaMemcpy(result.pixels.data(), reconstructed.pixels,
                          rgb_count * sizeof(float), cudaMemcpyDeviceToHost), "copy CUDA fused image");
    if (reconstructed.storage) reconstructed.storage->release();
    release_levels(blended);
    invalid.release();
    return result;
}

class CudaBackend final : public Backend {
public:
    std::vector<WeightMap> compute_weights(const std::vector<RgbImage>& images) override {
        validate_images(images);
        const auto width = images.front().width;
        const auto height = images.front().height;
        const auto pixels = width * height;
        const auto count = checked_product(pixels, images.size());
        const auto image_count = checked_product(count, 3);
        DeviceBuffer<float> device_images(image_count);
        DeviceBuffer<float> device_gray(count);
        DeviceBuffer<float> device_weights(count);

        for (std::size_t i = 0; i < images.size(); ++i) {
            check_cuda(cudaMemcpy(device_images.get() + i * pixels * 3, images[i].pixels.data(),
                                  pixels * 3 * sizeof(float), cudaMemcpyHostToDevice),
                       "copy images to CUDA");
        }

        grayscale_kernel<<<block_count(count), threads_per_block>>>(
            device_images.get(), device_gray.get(), count);
        check_kernel("CUDA grayscale kernel");
        weight_kernel<<<block_count(count), threads_per_block>>>(
            device_images.get(), device_gray.get(), device_weights.get(), width, height, count);
        check_kernel("CUDA weight kernel");

        std::vector<WeightMap> result;
        result.reserve(images.size());
        for (std::size_t i = 0; i < images.size(); ++i) {
            result.push_back({width, height, std::vector<float>(pixels)});
            check_cuda(cudaMemcpy(result.back().pixels.data(), device_weights.get() + i * pixels,
                                  pixels * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy weights from CUDA");
        }
        device_weights.release();
        device_gray.release();
        device_images.release();
        return result;
    }

    std::vector<WeightMap> normalize_weights(const std::vector<WeightMap>& weights) override {
        validate_weights(weights);
        const auto width = weights.front().width;
        const auto height = weights.front().height;
        const auto pixels = width * height;
        const auto count = checked_product(pixels, weights.size());
        DeviceBuffer<float> device_weights(count);
        DeviceBuffer<int> device_invalid_sum(1);

        for (std::size_t i = 0; i < weights.size(); ++i) {
            check_cuda(cudaMemcpy(device_weights.get() + i * pixels, weights[i].pixels.data(),
                                  pixels * sizeof(float), cudaMemcpyHostToDevice),
                       "copy weights to CUDA");
        }

        check_cuda(cudaMemset(device_invalid_sum.get(), 0, sizeof(int)), "initialize CUDA sum flag");
        normalize_kernel<<<block_count(pixels), threads_per_block>>>(
            device_weights.get(), pixels, weights.size(), device_invalid_sum.get());
        check_kernel("CUDA normalization kernel");
        int invalid_sum = 0;
        check_cuda(cudaMemcpy(&invalid_sum, device_invalid_sum.get(), sizeof(int),
                              cudaMemcpyDeviceToHost), "copy CUDA sum flag");
        if (invalid_sum) {
            throw std::invalid_argument("Weight sum must be finite and positive at every pixel");
        }

        std::vector<WeightMap> result;
        result.reserve(weights.size());
        for (std::size_t i = 0; i < weights.size(); ++i) {
            result.push_back({width, height, std::vector<float>(pixels)});
            check_cuda(cudaMemcpy(result.back().pixels.data(), device_weights.get() + i * pixels,
                                  pixels * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy normalized weights from CUDA");
        }
        device_invalid_sum.release();
        device_weights.release();
        return result;
    }

    WeightPyramid build_weight_pyramid(const WeightMap& weights, std::size_t levels) override {
        if (weights.width == 0 || weights.height == 0 ||
            weights.width > std::numeric_limits<std::size_t>::max() / weights.height) {
            throw std::invalid_argument("Invalid weight map dimensions");
        }
        if (weights.pixels.size() != weights.width * weights.height) {
            throw std::invalid_argument("Weight map must contain one value per pixel");
        }
        for (const float value : weights.pixels) {
            if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
                throw std::invalid_argument("Normalized weights must be finite and in [0, 1]");
            }
        }
        if (levels == 0 || levels > max_pyramid_levels(weights.width, weights.height)) {
            throw std::invalid_argument("Invalid weight pyramid level count");
        }

        auto device_levels = gaussian_levels(weights.pixels.data(), weights.width,
                                             weights.height, 1, levels);
        WeightPyramid result;
        result.reserve(levels);
        for (const auto& level : device_levels) {
            const auto count = level.width * level.height;
            result.push_back({level.width, level.height, std::vector<float>(count)});
            check_cuda(cudaMemcpy(result.back().pixels.data(), level.pixels->get(),
                                  count * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy CUDA weight pyramid level");
        }

        release_levels(device_levels);
        return result;
    }

    ImagePyramid build_laplacian_pyramid(const RgbImage& image, std::size_t levels) override {
        validate_image(image);
        if (levels == 0 || levels > max_pyramid_levels(image.width, image.height)) {
            throw std::invalid_argument("Invalid image pyramid level count");
        }
        auto gaussian = gaussian_levels(image.pixels.data(), image.width, image.height, 3, levels);
        ImagePyramid result;
        result.reserve(levels);

        for (std::size_t level = 0; level + 1 < levels; ++level) {
            const auto& fine = gaussian[level];
            const auto& coarse = gaussian[level + 1];
            const auto count = checked_product(checked_product(fine.width, fine.height), 3);
            DeviceBuffer<float> expanded(count);
            DeviceBuffer<float> laplacian(count);
            expand_device(coarse.pixels->get(), coarse.width, coarse.height,
                          expanded.get(), fine.width, fine.height);
            subtract_kernel<<<block_count(count), threads_per_block>>>(
                fine.pixels->get(), expanded.get(), laplacian.get(), count);
            check_kernel("CUDA Laplacian subtraction kernel");
            result.push_back({fine.width, fine.height, std::vector<float>(count)});
            check_cuda(cudaMemcpy(result.back().pixels.data(), laplacian.get(),
                                  count * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy CUDA Laplacian pyramid level");
            laplacian.release();
            expanded.release();
        }

        const auto& coarsest = gaussian.back();
        const auto count = coarsest.width * coarsest.height * 3;
        result.push_back({coarsest.width, coarsest.height, std::vector<float>(count)});
        check_cuda(cudaMemcpy(result.back().pixels.data(), coarsest.pixels->get(),
                              count * sizeof(float), cudaMemcpyDeviceToHost),
                   "copy CUDA coarsest Gaussian level");
        release_levels(gaussian);
        return result;
    }

    ImagePyramid blend(
        const std::vector<WeightPyramid>& weights,
        const std::vector<ImagePyramid>& images) override {
        if (images.empty() || images.size() != weights.size()) {
            throw std::invalid_argument("Each exposure must have an image and weight pyramid");
        }
        const auto levels = images.front().size();
        if (levels == 0) {
            throw std::invalid_argument("Pyramids must contain at least one level");
        }
        const auto width = images.front().front().width;
        const auto height = images.front().front().height;
        if (width == 0 || height == 0 ||
            width > std::numeric_limits<std::size_t>::max() / height ||
            width * height > std::numeric_limits<std::size_t>::max() / 3) {
            throw std::invalid_argument("Invalid pyramid dimensions");
        }
        if (levels > max_pyramid_levels(width, height)) {
            throw std::invalid_argument("Invalid pyramid level count");
        }
        for (std::size_t i = 0; i < images.size(); ++i) {
            if (images[i].size() != levels || weights[i].size() != levels) {
                throw std::invalid_argument("All pyramids must have the same number of levels");
            }
            auto level_width = width;
            auto level_height = height;
            for (std::size_t level = 0; level < levels; ++level) {
                const auto& image = images[i][level];
                const auto& weight = weights[i][level];
                const auto pixels = level_width * level_height;
                if (image.width != level_width || image.height != level_height ||
                    weight.width != level_width || weight.height != level_height) {
                    throw std::invalid_argument("Pyramid level dimensions do not match");
                }
                if (image.pixels.size() != pixels * 3 || weight.pixels.size() != pixels) {
                    throw std::invalid_argument("Invalid pyramid level pixel count");
                }
                for (const float value : image.pixels) {
                    if (!std::isfinite(value)) {
                        throw std::invalid_argument("Laplacian values must be finite");
                    }
                }
                for (const float value : weight.pixels) {
                    if (!std::isfinite(value) || value < 0.0f) {
                        throw std::invalid_argument("Pyramid weights must be finite and nonnegative");
                    }
                }
                level_width = half_rounded_up(level_width);
                level_height = half_rounded_up(level_height);
            }
        }

        std::vector<DeviceLevel> device_weights;
        std::vector<DeviceLevel> device_images;
        std::vector<DeviceLevel> device_blended;
        device_weights.reserve(levels);
        device_images.reserve(levels);
        device_blended.reserve(levels);

        for (std::size_t level = 0; level < levels; ++level) {
            const auto level_width = images.front()[level].width;
            const auto level_height = images.front()[level].height;
            const auto pixels = level_width * level_height;
            const auto count = pixels * 3;
            device_weights.push_back({level_width, level_height,
                std::make_unique<DeviceBuffer<float>>(checked_product(pixels, images.size()))});
            device_images.push_back({level_width, level_height,
                std::make_unique<DeviceBuffer<float>>(checked_product(count, images.size()))});
            device_blended.push_back({level_width, level_height,
                std::make_unique<DeviceBuffer<float>>(count)});
            for (std::size_t i = 0; i < images.size(); ++i) {
                check_cuda(cudaMemcpy(device_weights.back().pixels->get() + i * pixels,
                                      weights[i][level].pixels.data(), pixels * sizeof(float),
                                      cudaMemcpyHostToDevice), "copy CUDA blend weights");
                check_cuda(cudaMemcpy(device_images.back().pixels->get() + i * count,
                                      images[i][level].pixels.data(), count * sizeof(float),
                                      cudaMemcpyHostToDevice), "copy CUDA blend images");
            }
        }

        DeviceBuffer<int> invalid(1);
        check_cuda(cudaMemset(invalid.get(), 0, sizeof(int)), "initialize CUDA non-finite flag");
        for (std::size_t level = 0; level < levels; ++level) {
            const auto pixels = device_images[level].width * device_images[level].height;
            const auto count = pixels * 3;
            blend_kernel<<<block_count(count), threads_per_block>>>(
                device_weights[level].pixels->get(), device_images[level].pixels->get(),
                device_blended[level].pixels->get(), pixels, images.size(), invalid.get());
            check_kernel("CUDA blending kernel");
            check_nonfinite(invalid, "Non-finite value produced while blending");
        }

        ImagePyramid result;
        result.reserve(levels);
        for (const auto& level : device_blended) {
            const auto count = level.width * level.height * 3;
            result.push_back({level.width, level.height, std::vector<float>(count)});
            check_cuda(cudaMemcpy(result.back().pixels.data(), level.pixels->get(),
                                  count * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy CUDA blended level");
        }
        invalid.release();
        release_levels(device_blended);
        release_levels(device_images);
        release_levels(device_weights);
        return result;
    }

    RgbImage reconstruct(const ImagePyramid& blended) override {
        if (blended.empty()) {
            throw std::invalid_argument("Image pyramid must contain at least one level");
        }
        auto width = blended.front().width;
        auto height = blended.front().height;
        if (width == 0 || height == 0 ||
            width > std::numeric_limits<std::size_t>::max() / height ||
            width * height > std::numeric_limits<std::size_t>::max() / 3) {
            throw std::invalid_argument("Invalid pyramid dimensions");
        }
        if (blended.size() > max_pyramid_levels(width, height)) {
            throw std::invalid_argument("Invalid pyramid level count");
        }
        for (const auto& level : blended) {
            if (level.width != width || level.height != height) {
                throw std::invalid_argument("Pyramid level dimensions do not match");
            }
            if (level.pixels.size() != width * height * 3) {
                throw std::invalid_argument("Invalid pyramid level pixel count");
            }
            for (const float value : level.pixels) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Pyramid values must be finite");
                }
            }
            width = half_rounded_up(width);
            height = half_rounded_up(height);
        }

        std::vector<DeviceLevel> device_levels;
        device_levels.reserve(blended.size());
        for (const auto& level : blended) {
            const auto count = level.width * level.height * 3;
            device_levels.push_back({level.width, level.height,
                                     std::make_unique<DeviceBuffer<float>>(count)});
            check_cuda(cudaMemcpy(device_levels.back().pixels->get(), level.pixels.data(),
                                  count * sizeof(float), cudaMemcpyHostToDevice),
                       "copy CUDA reconstruction level");
        }

        DeviceBuffer<int> invalid(1);
        check_cuda(cudaMemset(invalid.get(), 0, sizeof(int)), "initialize CUDA non-finite flag");
        auto reconstructed = reconstruct_device(device_levels, invalid);
        const auto& finest = blended.front();
        const auto count = finest.width * finest.height * 3;
        RgbImage result{finest.width, finest.height, std::vector<float>(count)};
        check_cuda(cudaMemcpy(result.pixels.data(), reconstructed.pixels, count * sizeof(float),
                              cudaMemcpyDeviceToHost), "copy CUDA reconstruction");
        if (reconstructed.storage) reconstructed.storage->release();
        invalid.release();
        release_levels(device_levels);
        return result;
    }

    RgbImage fuse(const std::vector<RgbImage>& images, const FusionOptions& options) override {
        return fuse_impl(images, options, nullptr, nullptr);
    }

    RgbImage fuse_profiled(const std::vector<RgbImage>& images, const FusionOptions& options,
                           detail::CudaStageTimings& timings) {
        return fuse_impl(images, options, &timings, nullptr);
    }

    RgbImage fuse_wall_profiled(const std::vector<RgbImage>& images, const FusionOptions& options,
                                detail::CudaWallTimings& timings) {
        return fuse_impl(images, options, nullptr, &timings);
    }

private:
    RgbImage fuse_impl(const std::vector<RgbImage>& images, const FusionOptions& options,
                       detail::CudaStageTimings* timings, detail::CudaWallTimings* wall_timings) {
        WallStages wall_stages(wall_timings);
        AllocationScope allocation_scope(timings);
        detail::CudaSyncScope sync_scope;
        validate_images(images);
        wall_stages.mark(&detail::CudaWallTimings::validation_ms);
        const auto width = images.front().width;
        const auto height = images.front().height;
        const auto levels = options.levels.value_or(max_pyramid_levels(width, height));
        if (levels == 0 || levels > max_pyramid_levels(width, height)) {
            throw std::invalid_argument("Invalid fusion pyramid level count");
        }
        const auto exposures = images.size();
        const auto variant = neighborhood_variant();
        const bool tiled = variant == NeighborhoodVariant::tiled || variant == NeighborhoodVariant::tiled_fused;
        const bool fused = variant == NeighborhoodVariant::fused || variant == NeighborhoodVariant::tiled_fused;
        const bool cache_inputs = cache_input_images();
        const bool fuse_accumulation = fuse_laplacian_accumulation();
        const auto plan = plan_execution(width, height, levels, exposures, fused, cache_inputs, fuse_accumulation);
        if (timings) {
            timings->resident_execution = plan.resident;
            timings->execution_batch_size = plan.batch_size;
            timings->estimated_peak_bytes = plan.estimated_peak_bytes;
        }
        if (!plan.resident) {
            if (wall_timings) throw std::invalid_argument("Wall breakdown requires resident execution");
            return fuse_batched(images, levels, plan.batch_size, tiled, fused, cache_inputs, fuse_accumulation, timings);
        }
        const auto pixels = width * height;
        const auto weight_count = checked_product(pixels, exposures);
        const auto image_count = checked_product(weight_count, 3);
        std::unique_ptr<StageEvents> events;
        if (timings) events = std::make_unique<StageEvents>();

        // Per-level buffers store exposure planes consecutively, with interleaved RGB.
        std::vector<DeviceLevel> gaussian_images, gaussian_weights, laplacian, blended;
        gaussian_images.reserve(levels);
        gaussian_weights.reserve(levels);
        laplacian.reserve(levels);
        blended.reserve(levels);
        wall_stages.mark(&detail::CudaWallTimings::setup_ms);
        gaussian_images.push_back({width, height, std::make_unique<DeviceBuffer<float>>(image_count)});
        gaussian_weights.push_back({width, height, std::make_unique<DeviceBuffer<float>>(weight_count)});
        DeviceBuffer<float> gray(weight_count);
        DeviceBuffer<int> invalid(1);
        wall_stages.mark(&detail::CudaWallTimings::initial_alloc_ms);

        for (std::size_t i = 0; i < exposures; ++i) {
            check_cuda(cudaMemcpy(gaussian_images[0].pixels->get() + i * pixels * 3,
                                  images[i].pixels.data(), pixels * 3 * sizeof(float),
                                  cudaMemcpyHostToDevice), "copy images to CUDA");
        }
        wall_stages.mark(&detail::CudaWallTimings::upload_ms);

        if (events) events->record(0);
        grayscale_kernel<<<block_count(weight_count), threads_per_block>>>(
            gaussian_images[0].pixels->get(), gray.get(), weight_count);
        check_kernel("CUDA grayscale kernel");

        weight_kernel<<<block_count(weight_count), threads_per_block>>>(
            gaussian_images[0].pixels->get(), gray.get(), gaussian_weights[0].pixels->get(),
            width, height, weight_count);
        check_kernel("CUDA weight kernel");
        check_stage("CUDA quality-weight stage");
        wall_stages.mark(&detail::CudaWallTimings::quality_ms);

        if (events) events->record(1);
        check_cuda(cudaMemset(invalid.get(), 0, sizeof(int)), "initialize CUDA sum flag");

        normalize_kernel<<<block_count(pixels), threads_per_block>>>(
            gaussian_weights[0].pixels->get(), pixels, exposures, invalid.get());
        check_kernel("CUDA normalization kernel");
        check_stage("CUDA normalization stage");
        
        int invalid_sum = 0;
        check_cuda(cudaMemcpy(&invalid_sum, invalid.get(), sizeof(int), cudaMemcpyDeviceToHost),
                   "copy CUDA sum flag");
        if (invalid_sum) {
            throw std::invalid_argument("Weight sum must be finite and positive at every pixel");
        }
        wall_stages.mark(&detail::CudaWallTimings::normalization_ms);

        if (events) events->record(2);
        // The first RGB reduction needs the largest horizontal intermediate.
        std::unique_ptr<DeviceBuffer<float>> reduction_scratch;
        if (levels > 1) {
            const auto count = checked_product(checked_product(half_rounded_up(width), height), 3);
            reduction_scratch = std::make_unique<DeviceBuffer<float>>(count);
        }
        // Reduce each exposure independently using the same dimensions at every level.
        for (std::size_t level = 1; level < levels; ++level) {
            const auto& previous_image = gaussian_images.back();
            const auto& previous_weight = gaussian_weights.back();
            const auto next_width = half_rounded_up(previous_image.width);
            const auto next_height = half_rounded_up(previous_image.height);
            const auto previous_pixels = previous_image.width * previous_image.height;
            const auto next_pixels = next_width * next_height;
            auto next_image = std::make_unique<DeviceBuffer<float>>(
                checked_product(checked_product(next_pixels, exposures), 3));
            auto next_weight = std::make_unique<DeviceBuffer<float>>(
                checked_product(next_pixels, exposures));
            for (std::size_t i = 0; i < exposures; ++i) {
                reduce_device(previous_image.pixels->get() + i * previous_pixels * 3,
                              previous_image.width, previous_image.height,
                              next_image->get() + i * next_pixels * 3, 3, reduction_scratch->get(), tiled);
                reduce_device(previous_weight.pixels->get() + i * previous_pixels,
                              previous_weight.width, previous_weight.height,
                              next_weight->get() + i * next_pixels, 1, reduction_scratch->get(), tiled);
            }
            gaussian_images.push_back({next_width, next_height, std::move(next_image)});
            gaussian_weights.push_back({next_width, next_height, std::move(next_weight)});
        }

        check_stage("CUDA Gaussian pyramid stage");
        if (reduction_scratch) reduction_scratch->release();
        wall_stages.mark(&detail::CudaWallTimings::gaussian_ms);

        if (events) events->record(3);
        if (fuse_accumulation) {
            check_cuda(cudaMemset(invalid.get(), 0, sizeof(int)), "initialize CUDA non-finite flag");
            for (std::size_t level = 0; level + 1 < levels; ++level) {
                const auto& fine = gaussian_images[level];
                const auto& coarse = gaussian_images[level + 1];
                const auto level_count = checked_product(checked_product(fine.width, fine.height), 3);
                auto output = std::make_unique<DeviceBuffer<float>>(level_count);
                check_cuda(cudaMemset(output->get(), 0, level_count * sizeof(float)),
                           "clear CUDA blended level");
                DeviceBuffer<float> scratch(checked_product(checked_product(fine.width, coarse.height), 3));
                expand_accumulate_device(coarse.pixels->get(), coarse.width, coarse.height,
                                         fine.pixels->get(), gaussian_weights[level].pixels->get(),
                                         output->get(), fine.width, fine.height, exposures,
                                         scratch.get(), invalid.get());
                scratch.release();
                blended.push_back({fine.width, fine.height, std::move(output)});
            }
        } else {
            // The coarsest Laplacian level is the Gaussian level; finer levels subtract expansion.
            for (std::size_t level = 0; level < levels; ++level) {
                const auto& fine = gaussian_images[level];
                const auto level_pixels = fine.width * fine.height;
                const auto level_count = level_pixels * 3;
                const auto total_count = checked_product(level_count, exposures);
                auto current = std::make_unique<DeviceBuffer<float>>(total_count);
                if (level + 1 == levels) {
                    check_cuda(cudaMemcpy(current->get(), fine.pixels->get(), total_count * sizeof(float),
                                          cudaMemcpyDeviceToDevice), "copy CUDA coarsest image level");
                } else {
                    const auto& coarse = gaussian_images[level + 1];
                    const auto coarse_count = coarse.width * coarse.height * 3;
                    std::optional<DeviceBuffer<float>> expanded;
                    if (!fused) expanded.emplace(level_count);
                    for (std::size_t i = 0; i < exposures; ++i) {
                        const auto* coarse_input = coarse.pixels->get() + i * coarse_count;
                        const auto* fine_input = fine.pixels->get() + i * level_count;
                        auto* output = current->get() + i * level_count;
                        if (fused) {
                            expand_device(coarse_input, coarse.width, coarse.height,
                                          output, fine.width, fine.height, fine_input);
                        } else {
                            expand_device(coarse_input, coarse.width, coarse.height,
                                          expanded->get(), fine.width, fine.height);
                            subtract_kernel<<<block_count(level_count), threads_per_block>>>(
                                fine_input, expanded->get(), output, level_count);
                            check_kernel("CUDA Laplacian subtraction kernel");
                        }
                    }
                    if (expanded) expanded->release();
                }
                laplacian.push_back({fine.width, fine.height, std::move(current)});
            }
        }

        check_stage("CUDA Laplacian pyramid stage");
        wall_stages.mark(&detail::CudaWallTimings::laplacian_ms);
        if (events) events->record(4);
        if (!fuse_accumulation) {
            check_cuda(cudaMemset(invalid.get(), 0, sizeof(int)), "initialize CUDA non-finite flag");
        }
        for (std::size_t level = fuse_accumulation ? levels - 1 : 0; level < levels; ++level) {
            const auto& image = fuse_accumulation ? gaussian_images[level] : laplacian[level];
            const auto level_pixels = image.width * image.height;
            const auto count = level_pixels * 3;
            auto output = std::make_unique<DeviceBuffer<float>>(count);
            blend_kernel<<<block_count(count), threads_per_block>>>(
                gaussian_weights[level].pixels->get(), image.pixels->get(), output->get(),
                level_pixels, exposures, invalid.get());
            check_kernel("CUDA blending kernel");
            check_nonfinite(invalid, "Non-finite value produced while blending");
            blended.push_back({image.width, image.height, std::move(output)});
        }

        check_stage("CUDA blending stage");
        wall_stages.mark(&detail::CudaWallTimings::blend_ms);
        if (events) events->record(5);
        auto reconstructed = reconstruct_device(blended, invalid);
        check_stage("CUDA reconstruction stage");
        wall_stages.mark(&detail::CudaWallTimings::reconstruction_ms);
        if (events) {
            events->record(6);
            events->finish(*timings);
        }
        RgbImage result{width, height, std::vector<float>(pixels * 3)};
        check_cuda(cudaMemcpy(result.pixels.data(), reconstructed.pixels,
                              pixels * 3 * sizeof(float), cudaMemcpyDeviceToHost),
                   "copy CUDA fused image");
        wall_stages.mark(&detail::CudaWallTimings::output_ms);
        if (reconstructed.storage) reconstructed.storage->release();
        release_levels(blended);
        release_levels(laplacian);
        release_levels(gaussian_weights);
        release_levels(gaussian_images);
        invalid.release();
        gray.release();
        wall_stages.mark(&detail::CudaWallTimings::cleanup_ms);
        return result;
    }
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
    check_cuda_device();
    return std::make_unique<CudaBackend>();
}

RgbImage detail::profile_cuda_fuse(const std::vector<RgbImage>& images,
                                   const FusionOptions& options, CudaStageTimings& timings) {
    check_cuda_device();
    CudaBackend backend;
    return backend.fuse_profiled(images, options, timings);
}

RgbImage detail::profile_cuda_fuse_wall(const std::vector<RgbImage>& images,
                                        const FusionOptions& options, CudaWallTimings& timings) {
    const auto start = std::chrono::steady_clock::now();
    timings = {};
    check_cuda_device();
    CudaBackend backend;
    auto result = backend.fuse_wall_profiled(images, options, timings);
    timings.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    return result;
}

}  // namespace fusion

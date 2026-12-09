#pragma once

#include "fusion/backend.hpp"

namespace fusion::detail {

struct CudaStageTimings {
    // Explicit DeviceBuffer allocations only; excludes CUDA context/driver overhead.
    std::size_t live_device_bytes = 0;
    std::size_t peak_device_bytes = 0;
    std::size_t total_allocated_bytes = 0;
    std::size_t allocation_count = 0;
    bool resident_execution = true;
    std::size_t execution_batch_size = 0;
    std::size_t estimated_peak_bytes = 0;
    float quality_ms = 0.0f;
    float normalization_ms = 0.0f;
    float gaussian_ms = 0.0f;
    float laplacian_ms = 0.0f;
    float blend_ms = 0.0f;
    float reconstruction_ms = 0.0f;
    float pipeline_ms = 0.0f;
};

struct CudaWallTimings {
    double validation_ms = 0.0;
    double setup_ms = 0.0;
    double initial_alloc_ms = 0.0;
    double upload_ms = 0.0;
    double quality_ms = 0.0;
    double normalization_ms = 0.0;
    double gaussian_ms = 0.0;
    double laplacian_ms = 0.0;
    double blend_ms = 0.0;
    double reconstruction_ms = 0.0;
    double output_ms = 0.0;
    double cleanup_ms = 0.0;
    double total_ms = 0.0;
};

RgbImage profile_cuda_fuse(const std::vector<RgbImage>& images,
                           const FusionOptions& options, CudaStageTimings& timings);

RgbImage profile_cuda_fuse_wall(const std::vector<RgbImage>& images,
                                const FusionOptions& options, CudaWallTimings& timings);

}  // namespace fusion::detail

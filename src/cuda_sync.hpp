#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace fusion::detail {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline thread_local bool synchronize_each_kernel = true;

class CudaSyncScope {
public:
    CudaSyncScope() : previous_(synchronize_each_kernel) {
        const char* setting = std::getenv("FUSION_CUDA_SYNC");
        const std::string_view mode = setting ? setting : "";
        if (mode.empty() || mode == "stage") synchronize_each_kernel = false;
        else if (mode == "kernel") synchronize_each_kernel = true;
        else throw std::invalid_argument("FUSION_CUDA_SYNC must be kernel or stage");
    }
    CudaSyncScope(const CudaSyncScope&) = delete;
    CudaSyncScope& operator=(const CudaSyncScope&) = delete;
    ~CudaSyncScope() { synchronize_each_kernel = previous_; }
private:
    bool previous_;
};

inline void check_kernel(const char* operation) {
    check_cuda(cudaGetLastError(), operation);
    if (synchronize_each_kernel) check_cuda(cudaDeviceSynchronize(), operation);
}

inline void check_stage(const char* operation) {
    if (!synchronize_each_kernel) check_cuda(cudaStreamSynchronize(nullptr), operation);
}

}  // namespace fusion::detail

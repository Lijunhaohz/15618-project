#include "cuda_sync.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

__global__ void noop_kernel() {}

__global__ void invalid_access_kernel() {
    volatile int* invalid = nullptr;
    *invalid = 1;
}

int main(int argc, char* argv[]) {
    if (argc != 2) return 2;
    const std::string test = argv[1];
    if (test == "invalid-mode") {
        try {
            fusion::detail::CudaSyncScope scope;
        } catch (const std::invalid_argument&) {
            return 0;
        }
        std::cerr << "Invalid synchronization mode was accepted\n";
        return 1;
    }
    if (test == "restore") {
        fusion::detail::synchronize_each_kernel = true;
        {
            fusion::detail::CudaSyncScope scope;
            if (fusion::detail::synchronize_each_kernel) {
                std::cerr << "Stage mode was not enabled\n";
                return 1;
            }
        }
        if (!fusion::detail::synchronize_each_kernel) {
            std::cerr << "Synchronization policy leaked beyond its scope\n";
            return 1;
        }
        return 0;
    }

    try {
        fusion::detail::CudaSyncScope scope;
        if (test == "launch") {
            noop_kernel<<<1, 0>>>();
            fusion::detail::check_kernel("test launch");
        } else if (test == "execution") {
            invalid_access_kernel<<<1, 1>>>();
            fusion::detail::check_kernel("test execution");
            fusion::detail::check_stage("test execution");
        } else {
            return 2;
        }
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find("test " + test) != std::string::npos) return 0;
        std::cerr << "Unexpected error: " << error.what() << '\n';
        return 1;
    }
    std::cerr << "CUDA " << test << " failure was not reported\n";
    return 1;
}

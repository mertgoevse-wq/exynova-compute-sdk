#pragma once

#include "exynova/gpu_probe.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace exynova {
namespace gpu {

class VulkanComputeBackend {
public:
    VulkanComputeBackend();
    ~VulkanComputeBackend();

    VulkanComputeBackend(const VulkanComputeBackend&) = delete;
    VulkanComputeBackend& operator=(const VulkanComputeBackend&) = delete;

    bool initialize(std::string* err = nullptr);
    void shutdown();

    bool is_initialized() const;
    const PhysicalDeviceCaps& device_caps() const;

    bool add(const float* a, const float* b, float* out, size_t count,
             double* gpu_us = nullptr, std::string* err = nullptr);
    bool mul(const float* a, const float* b, float* out, size_t count,
             double* gpu_us = nullptr, std::string* err = nullptr);
    bool relu(const float* in, float* out, size_t count,
              double* gpu_us = nullptr, std::string* err = nullptr);
    bool silu(const float* in, float* out, size_t count,
              double* gpu_us = nullptr, std::string* err = nullptr);
    bool softmax(const float* in, float* out, uint32_t rows, uint32_t cols,
                 double* gpu_us = nullptr, std::string* err = nullptr);
    bool matmul(const float* a, const float* b, float* c,
                uint32_t M, uint32_t N, uint32_t K,
                double* gpu_us = nullptr, std::string* err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PhysicalDeviceCaps caps_;
};

}  // namespace gpu
}  // namespace exynova

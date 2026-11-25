#pragma once

#include "exynova/enn_backend.h"
#include "exynova/vulkan_backend.h"
#include "exynova/exynova.h"

#include <memory>

namespace exynova {
namespace runtime {

struct RuntimeEnvironment {
    std::shared_ptr<gpu::VulkanComputeBackend> vulkan;
    std::shared_ptr<npu::EnnNpuBackend> enn;
    gpu::PhysicalDeviceCaps gpu_caps;
    npu::EnnProbeReport enn_probe;
    npu::NnapiProbeReport nnapi_probe;
    bool gpu_execution_verified = false;
    bool npu_execution_verified = false;
};

// Probes CPU, Vulkan Xclipse GPU, ENN NPU, and NNAPI on the current device
// and registers active BackendExecutors on the returned SDK Context.
std::unique_ptr<sdk::Context> create_runtime_context(RuntimeEnvironment& out_env,
                                                     bool verify_gpu_smoke = true);

} // namespace runtime
} // namespace exynova

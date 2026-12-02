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
    void clear_weight_cache();
    void set_max_cache_bytes(uint64_t max_bytes);
    uint64_t max_cache_bytes() const;
    uint64_t cached_weight_bytes() const;

    bool is_initialized() const;
    const PhysicalDeviceCaps& device_caps() const;
    bool supports_subgroup_arithmetic() const;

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

    bool rmsnorm(const float* x, const float* weight, float* out,
                 uint32_t rows, uint32_t cols, float eps = 1e-5f,
                 double* gpu_us = nullptr, std::string* err = nullptr,
                 bool cache_weights = false);
    bool rope(const float* in, float* out,
              uint32_t num_heads, uint32_t head_dim, uint32_t pos,
              float theta_base = 10000.0f,
              double* gpu_us = nullptr, std::string* err = nullptr,
              uint32_t rope_mode = 0);
    bool matvec_q8_0(const int32_t* packed_i8, const float* scales,
                     const float* x, float* y,
                     uint32_t M, uint32_t K,
                     double* gpu_us = nullptr, std::string* err = nullptr,
                     bool cache_weights = false);
    bool matvec_q4_0(const uint32_t* packed_q4, const float* scales,
                     const float* x, float* y,
                     uint32_t M, uint32_t K,
                     double* gpu_us = nullptr, std::string* err = nullptr,
                     bool cache_weights = false);
    bool matvec_q4_0_scalar_ref(const uint32_t* weights_q4, const float* scales,
                                const float* x, float* y,
                                uint32_t M, uint32_t K,
                                double* out_gpu_us = nullptr, std::string* err = nullptr,
                                bool cache_weights = false);
    bool matvec_q4_0_tiled4(const uint32_t* weights_q4, const float* scales,
                            const float* x, float* y,
                            uint32_t M, uint32_t K,
                            double* out_gpu_us = nullptr, std::string* err = nullptr,
                            bool cache_weights = false);
    bool matvec_q4_0_tiled4_w128(const uint32_t* weights_q4, const float* scales,
                                 const float* x, float* y,
                                 uint32_t M, uint32_t K,
                                 double* out_gpu_us = nullptr, std::string* err = nullptr,
                                 bool cache_weights = false);
    void set_q4_workgroup_size(uint32_t wg);  // 0 = auto, 64, 128
    uint32_t active_q4_workgroup_size() const;
    bool autotune_q4_workgroup(uint32_t M, uint32_t K,
                               double* wave64_us = nullptr,
                               double* wave128_us = nullptr,
                               std::string* err = nullptr);
    bool matvec_f16(const uint32_t* packed_f16x2,
                    const float* x, float* y,
                    uint32_t M, uint32_t K,
                    double* gpu_us = nullptr, std::string* err = nullptr,
                    bool cache_weights = false);

    struct Q4_0BatchItem {
        const uint32_t* packed_q4 = nullptr;
        const float* scales = nullptr;
        float* y = nullptr;
        uint32_t M = 0;
    };
    struct Q8_0BatchItem {
        const int32_t* packed_i8 = nullptr;
        const float* scales = nullptr;
        float* y = nullptr;
        uint32_t M = 0;
    };

    bool matvec_q4_0_batch(const Q4_0BatchItem* items, uint32_t count,
                           const float* x, uint32_t K,
                           double* gpu_us = nullptr, std::string* err = nullptr,
                           bool cache_weights = true);
    bool matmul_q4_0_batched(const uint32_t* packed_q4, const float* scales,
                             const float* x_batch, float* y_batch,
                             uint32_t batch_tokens, uint32_t rows,
                             uint32_t cols, uint32_t pad_cols,
                             std::string* err = nullptr,
                             double* gpu_us = nullptr,
                             bool cache_weights = true);
    bool matvec_q8_0_batch(const Q8_0BatchItem* items, uint32_t count,
                           const float* x, uint32_t K,
                           double* gpu_us = nullptr, std::string* err = nullptr,
                           bool cache_weights = true);
    bool conv2d_nchw(const float* input, const float* weight, const float* bias, float* out,
                     uint32_t N, uint32_t C_in, uint32_t H_in, uint32_t W_in,
                     uint32_t C_out, uint32_t KH, uint32_t KW,
                     uint32_t stride_h, uint32_t stride_w,
                     uint32_t pad_h, uint32_t pad_w,
                     double* gpu_us = nullptr, std::string* err = nullptr);

    // Device-resident graph: record many kernels into one command buffer, submit
    // once and copy the written tensors back. Per-dispatch submit latency and
    // host round-trips are what make a single-op-at-a-time GPU slower than the
    // CPU on a phone, so this is the path that actually uses the GPU.
    bool graph_supported();
    bool graph_begin(std::string* err = nullptr);
    bool graph_conv(const float* input, const float* weight, const float* bias, float* out,
                    uint32_t N, uint32_t C_in, uint32_t H_in, uint32_t W_in,
                    uint32_t C_out, uint32_t KH, uint32_t KW,
                    uint32_t stride_h, uint32_t stride_w,
                    uint32_t pad_h, uint32_t pad_w, std::string* err = nullptr);
    bool graph_relu(const float* in, float* out, size_t count, std::string* err = nullptr);
    bool graph_add(const float* a, const float* b, float* out, size_t count,
                   std::string* err = nullptr);
    bool graph_softmax(const float* in, float* out, uint32_t rows, uint32_t cols,
                       std::string* err = nullptr);
    bool graph_matmul(const float* a, const float* b, float* c, uint32_t M, uint32_t N,
                      uint32_t K, bool b_is_constant = true, std::string* err = nullptr);
    // Only tensors marked here are copied back to host memory at graph_end;
    // activations that the CPU never reads stay on the device.
    void graph_mark_output(const float* host);
    bool graph_end(std::string* err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PhysicalDeviceCaps caps_;
};

}  // namespace gpu
}  // namespace exynova

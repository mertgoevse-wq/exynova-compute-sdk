#pragma once

#include "exynova/gpu_probe.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace exynova {
namespace gpu {

// Dispatch geometry for the conv shaders, shared by the backend and the tests so
// a shader edit cannot silently leave part of the output grid unlaunched.
namespace conv_dispatch {
inline constexpr uint32_t kPixelsPerTile = 4u;
inline constexpr uint32_t kWorkgroup = 256u;

inline uint32_t tiles_w(uint32_t w_out) { return (w_out + 3u) / 4u; }

inline uint32_t tiled_invocations(uint32_t n, uint32_t c_out, uint32_t h_out, uint32_t w_out) {
    return n * c_out * h_out * tiles_w(w_out);
}

inline uint32_t depthwise_invocations(uint32_t n, uint32_t c, uint32_t h_out, uint32_t w_out) {
    return n * c * h_out * w_out;
}

inline uint32_t workgroups(uint32_t invocations) {
    return (invocations + kWorkgroup - 1u) / kWorkgroup;
}
}  // namespace conv_dispatch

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
    // Identifies the plan whose weights are cached on the device. When the id
    // changes (another model in the same process), all device buffers are
    // dropped so stale weights cannot be reused.
    void graph_note_plan(const std::string& plan_id);
    bool graph_begin(std::string* err = nullptr);
    // Tiled general conv: one invocation owns four consecutive pixels of one
    // output row, so each weight load feeds four accumulators.
    bool graph_conv(const float* input, const float* weight, const float* bias, float* out,
                    uint32_t N, uint32_t C_in, uint32_t H_in, uint32_t W_in,
                    uint32_t C_out, uint32_t KH, uint32_t KW,
                    uint32_t stride_h, uint32_t stride_w,
                    uint32_t pad_h, uint32_t pad_w, std::string* err = nullptr);
    // Depthwise conv (group == C_in == C_out). Weights are [C][1][KH][KW]; the
    // channel is both the input and the output channel, so the general kernel's
    // [C_out][C_in] weight stride cannot express it.
    bool graph_conv_depthwise(const float* input, const float* weight, const float* bias, float* out,
                              uint32_t N, uint32_t C, uint32_t H_in, uint32_t W_in,
                              uint32_t KH, uint32_t KW, uint32_t stride_h, uint32_t stride_w,
                              uint32_t pad_h, uint32_t pad_w, std::string* err = nullptr);
    bool graph_relu(const float* in, float* out, size_t count, std::string* err = nullptr);
    bool graph_add(const float* a, const float* b, float* out, size_t count,
                   std::string* err = nullptr);
    bool graph_softmax(const float* in, float* out, uint32_t rows, uint32_t cols,
                       std::string* err = nullptr);
    bool graph_matmul(const float* a, const float* b, float* c, uint32_t M, uint32_t N,
                      uint32_t K, bool b_is_constant = true, std::string* err = nullptr);
    // Submits the recorded graph, waits, and copies every written tensor back
    // to the host pointer it was recorded with.
    // host_needed limits the device->host copy to tensors a CPU node (or the
    // caller) will actually read. Copying all ~100 activations cost 34 ms of a
    // 137 ms GPU inference on the A56.
    bool graph_end(std::string* err = nullptr,
                   const std::vector<const void*>* host_needed = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PhysicalDeviceCaps caps_;
};

}  // namespace gpu
}  // namespace exynova

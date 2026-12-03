// Licensed under the Apache License, Version 2.0
//
// The binding contract of every kernel that can be recorded into a Vulkan
// graph. The contract is explicit per kernel instead of "the last binding is
// the output": bit i of write_only_mask means binding i is written but never
// read by the shader, so its previous host bytes do not have to be uploaded.
//
// A kernel that reads and writes the same binding (in/out) must not mark it
// write-only; graph_write_only_contract_error rejects a mask that does not
// match this table, so a reordered or missing mask fails visibly instead of
// silently feeding a stale activation to the GPU.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace exynova {
namespace gpu {

struct GraphKernelContract {
    const char* name;
    uint32_t num_buffers;
    uint32_t write_only_mask;
};

// Kernel names are shared with get_kernel_spec() in vulkan_backend.cpp, which
// also takes num_buffers from this table (there is no second binding count). The
// backend calls graph_write_only_contract_error() on every graph_record, so a
// divergence turns into a visible runtime error instead of a silent upload
// decision.
inline constexpr GraphKernelContract kGraphKernelContracts[] = {
    {"vec_add", 3, 0b100u},
    {"vec_mul", 3, 0b100u},
    {"relu", 2, 0b10u},
    {"silu", 2, 0b10u},
    {"softmax", 2, 0b10u},
    {"matmul_f32", 3, 0b100u},
    {"rmsnorm", 3, 0b100u},
    {"rope_f32", 2, 0b10u},
    {"matvec_q8_0", 4, 0b1000u},
    {"matvec_q4_0", 4, 0b1000u},
    {"matvec_q4_0_tiled4", 4, 0b1000u},
    {"matvec_q4_0_tiled4_w128", 4, 0b1000u},
    {"matmul_q4_0_batched", 4, 0b1000u},
    {"matvec_f16", 3, 0b100u},
    {"conv2d_f32", 4, 0b1000u},
    {"conv2d_f32_tiled", 4, 0b1000u},
    {"conv2d_depthwise_f32", 4, 0b1000u},
};

inline const GraphKernelContract* graph_kernel_contract(const char* name) {
    if (name == nullptr) return nullptr;
    for (const GraphKernelContract& c : kGraphKernelContracts) {
        if (std::strcmp(c.name, name) == 0) return &c;
    }
    return nullptr;
}

// Empty string means the mask is valid for this kernel; otherwise the returned
// text names the mismatch and is surfaced as the graph_record error.
inline std::string graph_write_only_contract_error(const char* name, uint32_t num_buffers,
                                                   uint32_t write_only_mask) {
    if (write_only_mask == 0) return "no write-only binding declared";
    if (num_buffers == 0 || num_buffers > 32) return "kernel has no valid binding count";
    if ((write_only_mask >> num_buffers) != 0) {
        return "write-only mask names a binding outside the kernel";
    }
    const GraphKernelContract* contract = graph_kernel_contract(name);
    if (contract == nullptr) return std::string("unknown kernel ") + (name ? name : "(null)");
    if (contract->num_buffers != num_buffers) {
        return "binding count does not match the kernel contract";
    }
    if (contract->write_only_mask != write_only_mask) {
        return "write-only mask does not match the kernel contract";
    }
    return {};
}

inline bool graph_binding_written_only(uint32_t write_only_mask, uint32_t binding) {
    return ((write_only_mask >> binding) & 1u) != 0;
}

// Only bindings the shader reads need their host bytes copied to the device.
inline bool graph_binding_needs_upload(uint32_t write_only_mask, uint32_t binding) {
    return !graph_binding_written_only(write_only_mask, binding);
}

// A binding cannot be both write-only and a cached constant: the upload that
// would fill it is skipped, and a call site that swaps its binding table would
// otherwise read uninitialised or stale device bytes. Empty means consistent.
inline std::string graph_binding_role_error(uint32_t write_only_mask, uint32_t binding,
                                            bool is_constant) {
    if (binding >= 32) return "binding index out of range";
    if (is_constant && graph_binding_written_only(write_only_mask, binding)) {
        return "write-only binding " + std::to_string(binding) + " is marked constant";
    }
    return {};
}

// graph_end copies a written tensor back to the host only when it is in the
// caller's list. has_list == false means "no list" and keeps the old full
// readback (used by callers that need every activation).
inline bool graph_readback_included(const void* tensor, const void* const* needed, size_t count,
                                    bool has_list) {
    if (!has_list) return true;
    if (tensor == nullptr || needed == nullptr) return false;
    for (size_t i = 0; i < count; ++i) {
        if (needed[i] == tensor) return true;
    }
    return false;
}

}  // namespace gpu
}  // namespace exynova

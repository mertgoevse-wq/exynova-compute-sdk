// Licensed under the Apache License, Version 2.0
//
// Regression tests for the graph binding contract:
//  - every kernel declares its write-only bindings explicitly and the table is
//    well formed,
//  - a reordered, missing or out-of-range write-only mask is rejected with a
//    visible error (no silent stale read),
//  - the readback filter drops an activation that only a later GPU node uses
//    and keeps one that a CPU node or the caller reads.

#include "exynova/vulkan_graph_contract.h"

#include <cstdio>
#include <string>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
    if (!cond) ++g_failures;
}

}  // namespace

int main() {
    using namespace exynova::gpu;

    check(sizeof(kGraphKernelContracts) / sizeof(kGraphKernelContracts[0]) == 17,
          "all 17 graph-capable kernels have a contract entry");
    for (const GraphKernelContract& c : kGraphKernelContracts) {
        check(c.name != nullptr && c.name[0] != '\0', std::string("contract has a name: ") +
                                                         (c.name ? c.name : "(null)"));
        check(c.num_buffers > 0 && c.num_buffers <= 32,
              std::string(c.name) + " has a valid binding count");
        check(c.write_only_mask != 0, std::string(c.name) + " declares a write-only binding");
        check((c.write_only_mask >> c.num_buffers) == 0,
              std::string(c.name) + " mask stays inside its bindings");
        check(graph_write_only_contract_error(c.name, c.num_buffers, c.write_only_mask).empty(),
              std::string(c.name) + " accepts its own contract");
    }

    // The acceptance path is not allowed to be positional anymore: a kernel
    // whose real output is the last binding but whose caller marks the first
    // binding write-only must be rejected.
    check(graph_write_only_contract_error("conv2d_f32_tiled", 4, 0b1000u).empty(),
          "tiled conv accepts output binding 3 as write-only");
    check(!graph_write_only_contract_error("conv2d_f32_tiled", 4, 0b0001u).empty(),
          "reordered write-only mask (binding 0) is rejected");
    check(!graph_write_only_contract_error("conv2d_f32_tiled", 4, 0u).empty(),
          "missing write-only mask is rejected");
    check(!graph_write_only_contract_error("conv2d_f32_tiled", 4, 0b10000u).empty(),
          "mask naming a binding outside the kernel is rejected");
    check(!graph_write_only_contract_error("conv2d_f32_tiled", 3, 0b1000u).empty(),
          "binding count mismatch is rejected");
    check(!graph_write_only_contract_error("not_a_kernel", 4, 0b1000u).empty(),
          "unknown kernel is rejected");
    check(!graph_write_only_contract_error(nullptr, 4, 0b1000u).empty(),
          "null kernel name is rejected");

    // Upload decision: only read bindings are uploaded.
    const uint32_t conv_mask = 0b1000u;
    check(graph_binding_written_only(conv_mask, 3), "conv output is write-only");
    check(!graph_binding_needs_upload(conv_mask, 3), "conv output is not uploaded");
    check(graph_binding_needs_upload(conv_mask, 0), "conv input is uploaded");
    check(graph_binding_needs_upload(conv_mask, 1), "conv weight is uploaded");
    check(graph_binding_needs_upload(conv_mask, 2), "conv bias is uploaded");
    // A write-only binding must not also be a cached constant: that combination
    // hides a swapped binding table (the upload that would fill it is skipped).
    check(!graph_binding_role_error(conv_mask, 3, true).empty(),
          "write-only output marked constant is rejected");
    check(graph_binding_role_error(conv_mask, 2, true).empty(),
          "constant input binding is accepted");
    check(graph_binding_role_error(conv_mask, 3, false).empty(),
          "write-only non-constant output is accepted");
    check(!graph_binding_role_error(conv_mask, 32, false).empty(),
          "out-of-range binding index is rejected");

    // An in/out binding must stay readable in the contract, i.e. it is uploaded.
    const uint32_t inout_mask = 0b100u;
    check(graph_binding_needs_upload(inout_mask, 0), "in/out binding 0 is read and uploaded");

    // Readback filter. `a` is produced by a GPU node and consumed by another GPU
    // node; `b` is consumed by a CPU node; `out` is the plan output.
    float a = 1.0f;
    float b = 2.0f;
    float out = 3.0f;
    const void* cpu_consumer_inputs[] = {&b};
    check(!graph_readback_included(&a, cpu_consumer_inputs, 1, true),
          "GPU-only activation is NOT read back before a CPU node");
    check(graph_readback_included(&b, cpu_consumer_inputs, 1, true),
          "CPU-consumed activation IS read back before a CPU node");

    const void* plan_outputs[] = {&out};
    check(graph_readback_included(&out, plan_outputs, 1, true),
          "plan output IS read back at the end");
    check(!graph_readback_included(&a, plan_outputs, 1, true),
          "unrelated GPU activation is not read back at the end");
    check(!graph_readback_included(&b, nullptr, 0, true),
          "empty explicit list reads nothing back");
    check(graph_readback_included(&a, nullptr, 0, false),
          "no list keeps the legacy full readback");

    if (g_failures != 0) {
        std::printf("FAIL %d graph-contract checks failed\n", g_failures);
        return 1;
    }
    std::printf("PASS graph write-only and readback contracts\n");
    return 0;
}

#include "exynova/enn_backend.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    printf("=== ExyNova NPU Probe (NNAPI + Samsung ENN) ===\n\n");

    // 1. Path A: NNAPI Probe
    auto nnapi = exynova::npu::probe_nnapi();
    printf("[Path A: NNAPI]\n");
    printf("  Library loaded : %s (%s)\n",
           nnapi.library_loaded ? "YES" : "NO",
           nnapi.library_path.empty() ? nnapi.error_msg.c_str() : nnapi.library_path.c_str());
    printf("  Device count   : %zu\n", nnapi.devices.size());
    for (const auto& d : nnapi.devices) {
        printf("    - %s [type=%s(%d), ver=%s]\n",
               d.name.c_str(), d.type_name.c_str(), d.type, d.version.c_str());
    }

    // 2. Path B: Samsung ENN C++ API Probe
    printf("\n[Path B: Samsung ENN (libenn_public_api_cpp.so)]\n");
    exynova::npu::EnnNpuBackend enn;
    auto ep = enn.probe_and_initialize(false);
    printf("  /dev/vertex10  : exists=%s, rw=%s\n",
           ep.vertex10_exists ? "YES" : "NO",
           ep.vertex10_rw ? "YES" : "NO");
    printf("  Library loaded : %s (%s)\n",
           ep.library_loaded ? "YES" : "NO",
           ep.library_path.empty() ? "-" : ep.library_path.c_str());
    printf("  Symbols OK     : %s\n", ep.symbols_resolved ? "YES" : "NO");
    printf("  ENN version    : %s\n", ep.enn_version.empty() ? "-" : ep.enn_version.c_str());
    printf("  Meta[0x70]     : %s\n", ep.meta_version_302.empty() ? "-" : ep.meta_version_302.c_str());
    printf("  EnnInitialize  : %s (%d)\n",
           exynova::npu::enn_status_to_string(ep.init_ret_code), ep.init_ret_code);
    printf("  Status         : %s\n", exynova::to_string(ep.status));
    if (!ep.error_msg.empty()) {
        printf("  Details        : %s\n", ep.error_msg.c_str());
    }

    if (!ep.initialized) {
        printf("\nENN initialization did not succeed; skipping model open/execute.\n");
        return 0;
    }

    // 3. Test opening & executing real on-device .nnc models (no silent fallback)
    std::vector<std::string> models;
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) models.emplace_back(argv[i]);
    } else {
        models = {
            "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc",
            "/vendor/etc/saiv/mpi_model/009/B2BSFNet.nnc"
        };
    }

    for (const auto& m : models) {
        printf("\n[ENN Model Execution Test] %s\n", m.c_str());
        auto run = enn.inspect_and_run_model(m, true, 0);
        printf("  Opened         : %s (id=%llu, open=%.3f ms)\n",
               run.opened ? "YES" : "NO",
               static_cast<unsigned long long>(run.model_id),
               run.open_ms);
        printf("  Inputs (%zu)    :\n", run.inputs.size());
        for (const auto& t : run.inputs) {
            printf("    in[%u]  %-16s [%u,%u,%u,%u] bytes=%u type=%u\n",
                   t.index, t.label.c_str(), t.n, t.channel, t.height, t.width,
                   t.size_bytes, t.buffer_type);
        }
        printf("  Outputs (%zu)   :\n", run.outputs.size());
        for (const auto& t : run.outputs) {
            printf("    out[%u] %-16s [%u,%u,%u,%u] bytes=%u type=%u\n",
                   t.index, t.label.c_str(), t.n, t.channel, t.height, t.width,
                   t.size_bytes, t.buffer_type);
        }
        printf("  Buffers Alloc  : %s\n", run.buffers_allocated ? "YES" : "NO");
        printf("  Executed       : %s (exec=%.3f ms, ret=%s/%d)\n",
               run.executed ? "YES" : "NO",
               run.exec_ms,
               run.last_ret_name.c_str(),
               run.last_ret_code);
        if (run.executed) {
            printf("  Out[0] nonzero : %s (FNV1a=0x%016llx)\n",
                   run.first_output_nonzero ? "YES" : "NO",
                   static_cast<unsigned long long>(run.first_output_fnv1a));
        }
        if (!run.error_msg.empty()) {
            printf("  Error          : %s\n", run.error_msg.c_str());
        }
    }

    printf("\nFinal ENN Capability Status: %s\n", exynova::to_string(enn.last_probe().status));
    return 0;
}

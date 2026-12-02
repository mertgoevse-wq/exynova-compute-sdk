#pragma once

// Shared ONNX device bench used by tools/exynova_onnx_bench.cpp and the JNI
// bridge. One owner for the mode loop, the pattern input and the JSON schema so
// the CLI and the app can never report different numbers for the same plan.

#include "exynova/onnx_runtime.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace exynova {
namespace onnx {

struct BenchModeResult {
    std::string mode;
    bool ok = false;
    std::string error;
    double best_ms = 0.0;
    double mean_ms = 0.0;
    double ips = 0.0;
    uint32_t nodes_gpu = 0;
    uint32_t nodes_cpu = 0;
    uint64_t output_hash = 0;
    int argmax = -1;
    float checksum = 0.0f;
    double speedup_vs_scalar = 0.0;
};

struct BenchReport {
    bool ok = false;
    std::string error;
    std::string plan_path;
    std::string plan_sha256;
    uint32_t batch = 0;
    int iters = 0;
    uint32_t threads = 0;
    size_t nodes = 0;
    size_t weight_bytes = 0;
    bool gpu_available = false;
    std::string gpu_reason;
    std::vector<BenchModeResult> modes;
};

// One mode, one input. The CLI uses this to honour --mode/--input; the shared
// bench_plan_file wraps it with the standard pattern input and all modes.
BenchModeResult bench_single_mode(const Plan& plan, const std::vector<float>& input, Mode mode,
                                  int iters, uint32_t threads);

// Runs scalar, cpu, gpu and (for batch >= 2) hybrid on a compiled .exyndev plan.
BenchReport bench_plan_file(const std::string& plan_path, int iters, uint32_t threads);

// JSON matching the exynova.onnx.device_bench.v1 schema.
std::string bench_report_json(const BenchReport& report);

}  // namespace onnx
}  // namespace exynova

#pragma once

#include "exynova/enn_backend.h"
#include "exynova/exyllm_package.h"
#include "exynova/llm_engine.h"

#include <cstdint>
#include <functional>
#include <string>

namespace exynova {
namespace runtime {

struct HybridExecReport {
    bool ok = false;
    bool npu_executed = false;
    bool used_vulkan_gpu = false;
    bool cpu_gpu_coop_used = false;
    std::string npu_source = "none";  // "exyllm_v4_npu0", "standalone_nnc", "none"
    double npu_open_ms = 0.0;
    double npu_exec_ms = 0.0;
    uint64_t npu_output_fnv1a = 0;
    bool npu_output_nonzero = false;
    double gpu_prefill_ms = 0.0;
    double gpu_decode_ms = 0.0;
    double cpu_coop_ms = 0.0;
    double gpu_coop_ms = 0.0;
    uint32_t coop_splits = 0;
    double sequential_total_ms = 0.0;
    double overlapped_wall_ms = 0.0;
    double measured_overlap_speedup = 0.0;
    uint32_t cached_prefix_tokens = 0;
    std::string generated_text;
    std::string error_msg;
};

/// Atomically extract an NPU segment (`ENNC` or `TFL3` at offset 4) from an open
/// .exyllm v4 package into `<cache_dir>/exynova_npu_seg_<index>_<crc32_hex>.nnc`.
/// Rejects path traversal (`..`), out-of-range indices, empty payloads, and bad magic.
bool extract_v4_npu_segment(const llm::ExyllmPackage& pkg,
                            size_t index,
                            const std::string& cache_dir,
                            std::string& out_path,
                            std::string* err = nullptr);

/// Measure optional sequential baseline (`npu_fn` then `gpu_fn`) followed by
/// concurrent `std::thread` execution, computing `speedup_out = seq_ms_out / overlap_ms_out`.
bool measure_concurrent_overlap_fn(const std::function<bool()>& npu_fn,
                                   const std::function<bool()>& gpu_fn,
                                   double& seq_ms_out,
                                   double& overlap_ms_out,
                                   double& speedup_out,
                                   std::string* err = nullptr,
                                   bool measure_sequential = true);

/// Execute real ENN NPU inference + Vulkan GPU (and optional CPU+GPU coop) LLM generation concurrently.
/// Never falls back to CPU silently if ENN fails to open or execute `nnc_path`.
HybridExecReport run_heterogeneous_overlap(npu::EnnNpuBackend* enn,
                                           llm::LlmEngine* llm,
                                           const std::string& nnc_path,
                                           const std::string& prompt,
                                           uint32_t max_tokens,
                                           const std::string& npu_source = "standalone_nnc",
                                           bool measure_sequential_baseline = true,
                                           bool enable_cpu_gpu_coop = false);

}  // namespace runtime
}  // namespace exynova

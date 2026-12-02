#include "exynova/heterogeneous_executor.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <vector>

namespace exynova {
namespace runtime {
namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) {
        *err = msg;
    }
}

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

bool has_path_traversal(const std::string& raw_dir) {
    if (raw_dir.empty() || raw_dir.find('\0') != std::string::npos) {
        return true;
    }
    const std::filesystem::path p(raw_dir);
    for (const auto& part : p) {
        if (part == "..") {
            return true;
        }
    }
    return false;
}

bool has_valid_npu_magic(const std::vector<uint8_t>& blob) {
    if (blob.size() < 8u) {
        return false;
    }
    return std::memcmp(blob.data() + 4, "ENNC", 4) == 0 ||
           std::memcmp(blob.data() + 4, "TFL3", 4) == 0;
}

}  // namespace

bool extract_v4_npu_segment(const llm::ExyllmPackage& pkg,
                            size_t index,
                            const std::string& cache_dir,
                            std::string& out_path,
                            std::string* err) {
    out_path.clear();
    if (index >= pkg.npu_segments.size()) {
        set_err(err, "NPU segment index out of range");
        return false;
    }
    const std::vector<uint8_t>& seg = pkg.npu_segments[index];
    if (seg.empty()) {
        set_err(err, "NPU segment payload is empty");
        return false;
    }
    if (!has_valid_npu_magic(seg)) {
        set_err(err, "NPU segment has invalid magic at offset 4 (expected ENNC or TFL3)");
        return false;
    }
    if (has_path_traversal(cache_dir)) {
        set_err(err, "Rejected unsafe cache_dir containing path traversal or empty path");
        return false;
    }

    std::error_code ec;
    const std::filesystem::path dir_path(cache_dir);
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        set_err(err, "Failed to create cache_dir '" + cache_dir + "': " + ec.message());
        return false;
    }

    const uint32_t crc = llm::exyllm_crc32(seg.data(), seg.size());
    std::ostringstream fname;
    fname << "exynova_npu_seg_" << index << "_"
          << std::hex << std::setfill('0') << std::setw(8) << crc << ".nnc";

    const std::filesystem::path dst_path = dir_path / fname.str();
    const std::filesystem::path tmp_path = dir_path / (fname.str() + ".tmp");

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            set_err(err, "Failed to open temporary file for NPU segment: " + tmp_path.string());
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(seg.data()),
                  static_cast<std::streamsize>(seg.size()));
        ofs.flush();
        if (!ofs) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            set_err(err, "Failed to write NPU segment payload to " + tmp_path.string());
            return false;
        }
    }

    const uintmax_t tmp_size = std::filesystem::file_size(tmp_path, ec);
    if (ec || tmp_size != static_cast<uintmax_t>(seg.size())) {
        std::filesystem::remove(tmp_path, ec);
        set_err(err, "Written NPU segment size mismatch");
        return false;
    }

    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        set_err(err, "Atomic rename failed for NPU segment: " + ec.message());
        return false;
    }

    const uintmax_t final_size = std::filesystem::file_size(dst_path, ec);
    if (ec || final_size != static_cast<uintmax_t>(seg.size())) {
        set_err(err, "Final NPU segment size verification failed");
        return false;
    }

    out_path = dst_path.string();
    return true;
}

bool measure_concurrent_overlap_fn(const std::function<bool()>& npu_fn,
                                   const std::function<bool()>& gpu_fn,
                                   double& seq_ms_out,
                                   double& overlap_ms_out,
                                   double& speedup_out,
                                   std::string* err,
                                   bool measure_sequential) {
    seq_ms_out = 0.0;
    overlap_ms_out = 0.0;
    speedup_out = 0.0;

    if (!npu_fn || !gpu_fn) {
        set_err(err, "measure_concurrent_overlap_fn requires non-null callbacks");
        return false;
    }

    if (measure_sequential) {
        const auto s0 = std::chrono::steady_clock::now();
        const bool seq_npu_ok = npu_fn();
        const bool seq_gpu_ok = seq_npu_ok ? gpu_fn() : false;
        const auto s1 = std::chrono::steady_clock::now();
        seq_ms_out = std::chrono::duration<double, std::milli>(s1 - s0).count();
        if (!seq_npu_ok) {
            set_err(err, "Sequential NPU baseline execution failed");
            return false;
        }
        if (!seq_gpu_ok) {
            set_err(err, "Sequential GPU baseline execution failed");
            return false;
        }
    }

    bool ov_npu_ok = false;
    bool ov_gpu_ok = false;
    const auto o0 = std::chrono::steady_clock::now();
    std::thread npu_thread([&]() {
        ov_npu_ok = npu_fn();
    });
    ov_gpu_ok = gpu_fn();
    npu_thread.join();
    const auto o1 = std::chrono::steady_clock::now();
    overlap_ms_out = std::chrono::duration<double, std::milli>(o1 - o0).count();

    if (!ov_npu_ok) {
        set_err(err, "Concurrent NPU execution failed");
        return false;
    }
    if (!ov_gpu_ok) {
        set_err(err, "Concurrent GPU execution failed");
        return false;
    }

    if (measure_sequential && overlap_ms_out > 0.0) {
        speedup_out = seq_ms_out / overlap_ms_out;
    }
    return true;
}

HybridExecReport run_heterogeneous_overlap(npu::EnnNpuBackend* enn,
                                           llm::LlmEngine* llm,
                                           const std::string& nnc_path,
                                           const std::string& prompt,
                                           uint32_t max_tokens,
                                           const std::string& npu_source,
                                           bool measure_sequential_baseline,
                                           bool enable_cpu_gpu_coop) {
    HybridExecReport rep;
    rep.npu_source = npu_source.empty() ? "none" : npu_source;

    if (!enn) {
        rep.error_msg = "EnnNpuBackend pointer is null (no silent CPU fallback)";
        return rep;
    }
    if (!llm || !llm->is_initialized()) {
        rep.error_msg = "LlmEngine is null or not initialized";
        return rep;
    }
    if (nnc_path.empty()) {
        rep.error_msg = "NNC model path is empty (no silent CPU fallback)";
        return rep;
    }

    if (!enn->is_initialized()) {
        const auto probe = enn->probe_and_initialize(false);
        if (!probe.initialized) {
            rep.error_msg = probe.error_msg.empty()
                ? "ENN NPU initialization failed"
                : probe.error_msg;
            return rep;
        }
    }

    std::string open_err;
    const auto t_open0 = std::chrono::steady_clock::now();
    const bool opened = enn->open_session(nnc_path, &open_err, 0);
    const auto t_open1 = std::chrono::steady_clock::now();
    rep.npu_open_ms = std::chrono::duration<double, std::milli>(t_open1 - t_open0).count();
    if (!opened) {
        rep.error_msg = open_err.empty()
            ? ("Failed to open NNC model on ENN NPU: " + nnc_path)
            : open_err;
        return rep;
    }

    const size_t in_size = std::max<size_t>(64u, enn->session_input_size());
    std::vector<uint8_t> npu_in(in_size);
    for (size_t i = 0; i < in_size; ++i) {
        npu_in[i] = static_cast<uint8_t>((i % 13u) + 1u);
    }

    std::vector<uint8_t> npu_out;
    double npu_exec_ms = 0.0;
    std::string npu_err;

    llm::GenerationResult gpu_res;
    std::string gpu_err;

    auto npu_fn = [&]() -> bool {
        npu_out.clear();
        npu_exec_ms = 0.0;
        npu_err.clear();
        return enn->execute_session(npu_in.data(), npu_in.size(), &npu_out, &npu_exec_ms, &npu_err);
    };

    auto gpu_fn = [&]() -> bool {
        if (measure_sequential_baseline) {
            llm->reset_kv_cache();
        }
        gpu_res = llm->generate(prompt, max_tokens, 0.0f);
        if (max_tokens > 0u && gpu_res.tokens_generated == 0u && gpu_res.prefill_ms == 0.0) {
            gpu_err = "LlmEngine::generate failed during heterogeneous execution";
            return false;
        }
        return true;
    };

    const bool prev_coop = llm->cpu_gpu_coop();
    struct CoopGuard {
        llm::LlmEngine* eng;
        bool prev;
        ~CoopGuard() { eng->set_cpu_gpu_coop(prev); }
    } coop_guard{llm, prev_coop};
    llm->set_cpu_gpu_coop(enable_cpu_gpu_coop);

    double seq_ms = 0.0;
    double overlap_ms = 0.0;
    double speedup = 0.0;
    std::string overlap_err;
    if (!measure_concurrent_overlap_fn(npu_fn, gpu_fn, seq_ms, overlap_ms, speedup,
                                       &overlap_err, measure_sequential_baseline)) {
        rep.ok = false;
        rep.npu_executed = false;
        if (!npu_err.empty()) {
            rep.error_msg = npu_err;
        } else if (!gpu_err.empty()) {
            rep.error_msg = gpu_err;
        } else {
            rep.error_msg = overlap_err;
        }
        return rep;
    }

    rep.ok = true;
    rep.npu_executed = true;
    rep.used_vulkan_gpu = gpu_res.used_vulkan_gpu;
    rep.cpu_gpu_coop_used = enable_cpu_gpu_coop && (llm->last_coop_split_count() > 0u);
    rep.cpu_coop_ms = llm->last_coop_cpu_ms();
    rep.gpu_coop_ms = llm->last_coop_gpu_ms();
    rep.coop_splits = llm->last_coop_split_count();
    rep.npu_exec_ms = npu_exec_ms;
    rep.npu_output_fnv1a = npu_out.empty() ? 0ULL : fnv1a_64(npu_out.data(), npu_out.size());
    for (uint8_t b : npu_out) {
        if (b != 0u) {
            rep.npu_output_nonzero = true;
            break;
        }
    }
    rep.gpu_prefill_ms = gpu_res.prefill_ms;
    rep.gpu_decode_ms = gpu_res.decode_ms;
    rep.sequential_total_ms = seq_ms;
    rep.overlapped_wall_ms = overlap_ms;
    rep.measured_overlap_speedup = speedup;
    rep.cached_prefix_tokens = gpu_res.cached_prefix_tokens;
    rep.generated_text = gpu_res.text;
    return rep;
}

}  // namespace runtime
}  // namespace exynova

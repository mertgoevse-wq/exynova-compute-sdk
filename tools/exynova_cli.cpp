#include "exynova/artifact.h"
#include "exynova/cpu_ref.h"
#include "exynova/exynova.h"
#include "exynova/ir.h"
#include "exynova/llm_engine.h"
#include "exynova/partitioner.h"
#include "exynova/runtime_executors.h"
#include "exynova/vulkan_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "psapi.lib")
#endif
#endif

namespace {

exynova::compiler::Graph build_demo_mlp(uint32_t batch = 1, uint32_t dim = 64) {
    using namespace exynova::compiler;
    Graph g;
    g.name = "exynova_demo_mlp";

    uint32_t x = g.add_tensor("x", {batch, dim}, DType::FP32, Layout::NC);
    std::vector<float> w1_data(dim * dim, 0.01f);
    std::vector<float> b1_data(dim, 0.1f);
    std::vector<float> w2_data(dim * dim, 0.02f);
    uint32_t w1 = g.add_constant_f32("w1", {dim, dim}, w1_data);
    uint32_t b1 = g.add_constant_f32("b1", {1, dim}, b1_data);
    uint32_t w2 = g.add_constant_f32("w2", {dim, dim}, w2_data);

    uint32_t mm1 = g.add_tensor("mm1", {batch, dim}, DType::FP32, Layout::NC);
    uint32_t add1 = g.add_tensor("add1", {batch, dim}, DType::FP32, Layout::NC);
    uint32_t act1 = g.add_tensor("act1", {batch, dim}, DType::FP32, Layout::NC);
    uint32_t out = g.add_tensor("out", {batch, dim}, DType::FP32, Layout::NC);

    g.add_node("matmul_1", OpType::MatMul, {x, w1}, {mm1});
    g.add_node("bias_1", OpType::Add, {mm1, b1}, {add1});
    g.add_node("relu_1", OpType::Relu, {add1}, {act1});
    g.add_node("matmul_2", OpType::MatMul, {act1, w2}, {out});

    g.inputs = {x};
    g.outputs = {out};
    return g;
}

void print_usage() {
    printf("ExyNova Compute SDK CLI (%s)\n\n", exynova::sdk::version_string());
    printf("Usage:\n");
    printf("  exynova_cli probe [--json]\n");
    printf("  exynova_cli compile <output.exyn> [auto|cpu|gpu|npu|hybrid]\n");
    printf("  exynova_cli run <input.exyn> [auto|cpu|gpu]\n");
    printf("  exynova_cli bench [--size N] [--iters K] [--json]\n");
    printf("  exynova_cli llm <model.exyllm> <prompt|--prompt-file path|--token-ids 1,2,3> [max_tokens] "
           "[--prompt2 <text>] [--backend auto|cpu|gpu] [--workgroup-size auto|64|128] [--max-seq-len N] [--gpu-cache-mb N] [--kv-q8] "
           "[--mmap-advice random|normal|sequential] [--no-mmap] [--verify-package] [--strict-plan] [--warmup] [--json]\n");
    printf("  exynova_cli package <model.exyllm> [--json]\n");
    printf("  exynova_cli info <model.exyn>\n");
}

double current_peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream st("/proc/self/status");
    std::string line;
    double hwm_kb = 0.0;
    double rss_kb = 0.0;
    while (std::getline(st, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            hwm_kb = std::strtod(line.c_str() + 6, nullptr);
            break;
        }
        if (line.rfind("VmRSS:", 0) == 0) {
            rss_kb = std::strtod(line.c_str() + 6, nullptr);
        }
    }
    const double kb = (hwm_kb > 0.0) ? hwm_kb : rss_kb;
    return kb / 1024.0;
#endif
}

void print_json_escaped(const std::string& s) {
    for (unsigned char c : s) {
        if (c == '"') printf("\\\"");
        else if (c == '\\') printf("\\\\");
        else if (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else if (c >= 0x20 && c != 0x7F) putchar(c);
    }
}

exynova::ExecutionMode parse_mode(const std::string& s) {
    if (s == "cpu") return exynova::ExecutionMode::CPU_ONLY;
    if (s == "gpu") return exynova::ExecutionMode::GPU_ONLY;
    if (s == "npu") return exynova::ExecutionMode::NPU_ONLY;
    if (s == "hybrid") return exynova::ExecutionMode::HYBRID;
    return exynova::ExecutionMode::AUTO;
}

int cmd_probe(bool json) {
    exynova::runtime::RuntimeEnvironment env;
    auto ctx = exynova::runtime::create_runtime_context(env, true);
    auto backends = ctx->list_backends();

    if (json) {
        printf("{\n  \"sdk_version\": \"%s\",\n  \"backends\": [\n",
               exynova::sdk::version_string());
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto& b = backends[i];
            printf("    {\"kind\": \"%s\", \"name\": \"%s\", \"status\": \"%s\", \"device\": \"%s\", \"details\": \"%s\"}%s\n",
                   exynova::to_string(b.kind), b.name.c_str(),
                   exynova::to_string(b.status), b.device_name.c_str(),
                   b.details.c_str(), (i + 1 < backends.size() ? "," : ""));
        }
        printf("  ]\n}\n");
        return 0;
    }

    printf("+------------------------------------------------------------------------------+\n");
    printf("| ExyNova Compute SDK - Hardware & Backend Probe                               |\n");
    printf("+------------------+--------------------+--------------------------------------+\n");
    printf("| Backend          | Status             | Device / Details                     |\n");
    printf("+------------------+--------------------+--------------------------------------+\n");
    for (const auto& b : backends) {
        std::string info = b.device_name.empty() ? b.details : b.device_name;
        if (info.size() > 36) info = info.substr(0, 33) + "...";
        printf("| %-16s | %-18s | %-36s |\n",
               exynova::to_string(b.kind),
               exynova::to_string(b.status),
               info.c_str());
    }
    printf("+------------------+--------------------+--------------------------------------+\n");

    if (env.vulkan && env.vulkan->is_initialized()) {
        const auto& c = env.gpu_caps;
        printf("\n[Xclipse / Vulkan Compute Limits]\n");
        printf("  Device         : %s (%s)\n", c.device_name.c_str(), c.driver_info.c_str());
        printf("  Subgroup Size  : %u | Shared Mem: %u B | Max Invocations: %u\n",
               c.subgroup_size, c.max_shared_memory_size, c.max_workgroup_invocations);
        printf("  Device Memory  : %.1f MiB | Host-Visible: %.1f MiB\n",
               c.device_local_memory_bytes / (1024.0 * 1024.0),
               c.host_visible_memory_bytes / (1024.0 * 1024.0));
    }
    if (env.enn_probe.library_loaded) {
        printf("\n[Samsung ENN]\n");
        printf("  Version        : %s | /dev/vertex10=%s\n",
               env.enn_probe.enn_version.c_str(),
               env.enn_probe.vertex10_exists ? "present" : "missing");
    }
    auto ocl = exynova::gpu::probe_opencl();
    if (ocl.library_loaded) {
        printf("\n[OpenCL Probe]\n");
        printf("  Library        : %s (platforms=%u, gpus=%u)\n",
               ocl.library_path.c_str(), ocl.platform_count, ocl.gpu_device_count);
        if (!ocl.device_name.empty()) {
            printf("  Device         : %s (%s)\n",
                   ocl.device_name.c_str(), ocl.driver_version.c_str());
        } else if (!ocl.error_msg.empty()) {
            printf("  Status         : %s\n", ocl.error_msg.c_str());
        }
    }
    return 0;
}

int cmd_compile(const std::string& out_path, exynova::ExecutionMode mode) {
    exynova::runtime::RuntimeEnvironment env;
    auto ctx = exynova::runtime::create_runtime_context(env, true);

    auto g = build_demo_mlp(1, 64);
    std::string err;
    if (!g.validate(&err) || !g.infer_shapes(&err)) {
        fprintf(stderr, "Graph validation error: %s\n", err.c_str());
        return 1;
    }
    g.run_dead_code_elimination();
    g.run_operator_fusion();

    exynova::compiler::Artifact art;
    art.graph = g;
    art.plan = exynova::compiler::Partitioner::partition(
        g, ctx->hardware_profile(), mode,
        mode == exynova::ExecutionMode::CPU_ONLY ||
        mode == exynova::ExecutionMode::GPU_ONLY ||
        mode == exynova::ExecutionMode::NPU_ONLY);

    if (!art.plan.error_msg.empty()) {
        fprintf(stderr, "Partitioning error: %s\n", art.plan.error_msg.c_str());
        return 1;
    }
    if (!exynova::compiler::save_file(out_path, art, &err)) {
        fprintf(stderr, "Save failed: %s\n", err.c_str());
        return 1;
    }
    printf("Compiled %s (%s)\n%s\n%s\n",
           out_path.c_str(), exynova::to_string(mode),
           g.dump_summary().c_str(), art.plan.dump_ascii().c_str());
    return 0;
}

int cmd_info(const std::string& path) {
    exynova::compiler::Artifact art;
    std::string err;
    if (!exynova::compiler::load_file(path, art, &err)) {
        fprintf(stderr, "Artifact load failed: %s\n", err.c_str());
        return 1;
    }
    printf("%s\n%s\n", art.graph.dump_summary().c_str(), art.plan.dump_ascii().c_str());
    return 0;
}

int cmd_run(const std::string& path, exynova::ExecutionMode mode) {
    exynova::runtime::RuntimeEnvironment env;
    auto ctx = exynova::runtime::create_runtime_context(env, true);

    exynova::compiler::Artifact art;
    std::string err;
    if (!exynova::compiler::load_file(path, art, &err)) {
        fprintf(stderr, "Load error: %s\n", err.c_str());
        return 1;
    }
    std::unique_ptr<exynova::sdk::CompiledModel> model;
    if (!ctx->compile_artifact(art, mode, mode != exynova::ExecutionMode::AUTO, model, &err)) {
        fprintf(stderr, "Compile error: %s\n", err.c_str());
        return 1;
    }
    auto session = model->create_session();
    const auto* in_desc = model->graph().get_tensor(model->graph().inputs[0]);
    if (!in_desc) {
        fprintf(stderr, "Missing input tensor desc\n");
        return 1;
    }
    std::vector<float> x(static_cast<size_t>(in_desc->element_count()), 1.0f);
    if (!session->set_input(in_desc->name, x, &err) || !session->run(&err)) {
        fprintf(stderr, "Run error: %s\n", err.c_str());
        return 1;
    }
    const auto& rep = session->last_report();
    printf("Executed %zu nodes in %.2f us (fallback=%s)\n",
           rep.traces.size(), rep.total_us, rep.any_fallback ? "YES" : "NO");
    for (const auto& t : rep.traces) {
        printf("  %-14s req=%-13s actual=%-13s %.2f us\n",
               t.node_name.c_str(), exynova::to_string(t.requested),
               exynova::to_string(t.actual), t.duration_us);
    }
    return 0;
}

int cmd_bench(uint32_t dim, int iters, bool json) {
    exynova::runtime::RuntimeEnvironment env;
    auto ctx = exynova::runtime::create_runtime_context(env, true);
    (void)ctx;

    const size_t n_mat = static_cast<size_t>(dim) * dim;
    std::vector<float> a(n_mat), b(n_mat), c_cpu(n_mat), c_gpu(n_mat);
    for (size_t i = 0; i < n_mat; ++i) {
        a[i] = static_cast<float>((i % 17) - 8) * 0.05f;
        b[i] = static_cast<float>((i % 13) - 6) * 0.05f;
    }

    auto bench_cpu = [&]() {
        std::vector<double> us;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < dim; ++i) {
                for (uint32_t j = 0; j < dim; ++j) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < dim; ++k) {
                        acc += a[i * dim + k] * b[k * dim + j];
                    }
                    c_cpu[i * dim + j] = acc;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };

    const double cpu_p50_us = bench_cpu();
    const double flops = 2.0 * dim * dim * dim;
    const double cpu_gflops = flops / (cpu_p50_us * 1e3);

    double gpu_p50_us = 0.0;
    double gpu_gflops = 0.0;
    double max_err = 0.0;
    bool gpu_ok = false;

    if (env.vulkan && env.vulkan->is_initialized()) {
        // Warmup
        std::string err;
        if (env.vulkan->matmul(a.data(), b.data(), c_gpu.data(), dim, dim, dim, nullptr, &err)) {
            std::vector<double> us;
            for (int it = 0; it < iters; ++it) {
                double t_us = 0.0;
                if (env.vulkan->matmul(a.data(), b.data(), c_gpu.data(), dim, dim, dim, &t_us, &err)) {
                    us.push_back(t_us);
                }
            }
            if (!us.empty()) {
                std::sort(us.begin(), us.end());
                gpu_p50_us = us[us.size() / 2];
                gpu_gflops = flops / (gpu_p50_us * 1e3);
                for (size_t i = 0; i < n_mat; ++i) {
                    max_err = std::max(max_err, static_cast<double>(std::fabs(c_cpu[i] - c_gpu[i])));
                }
                gpu_ok = true;
            }
        }
    }

    if (json) {
        printf("{\n  \"matmul_dim\": %u,\n  \"iters\": %d,\n"
               "  \"cpu_p50_us\": %.2f,\n  \"cpu_gflops\": %.3f,\n"
               "  \"gpu_available\": %s,\n  \"gpu_p50_us\": %.2f,\n"
               "  \"gpu_gflops\": %.3f,\n  \"max_abs_err\": %.6g\n}\n",
               dim, iters, cpu_p50_us, cpu_gflops,
               gpu_ok ? "true" : "false", gpu_p50_us, gpu_gflops, max_err);
        return 0;
    }

    printf("=== ExyNova MatMul Benchmark (%ux%u, %d iters) ===\n", dim, dim, iters);
    printf("  CPU Reference : P50 = %9.2f us  (%6.3f GFLOPS)\n", cpu_p50_us, cpu_gflops);
    if (gpu_ok) {
        printf("  Vulkan GPU    : P50 = %9.2f us  (%6.3f GFLOPS)  max_err=%.2e\n",
               gpu_p50_us, gpu_gflops, max_err);
    } else {
        printf("  Vulkan GPU    : unavailable on this target\n");
    }
    return 0;
}

int cmd_package(const std::string& model_path, bool json) {
    exynova::llm::ExyllmPackage pkg;
    std::string err;
    if (!exynova::llm::ExyllmPackage::open(model_path, pkg, &err)) {
        if (json) {
            printf("{\"ok\":false,\"error\":\"");
            print_json_escaped(err);
            printf("\"}\n");
        } else {
            fprintf(stderr, "ERROR: %s\n", err.c_str());
        }
        return 1;
    }
    if (json) {
        printf("{\"ok\":true,\"path\":\"");
        print_json_escaped(model_path);
        printf("\",\"sha256\":\"%s\",\"bytes\":%llu,\"sections\":[",
               pkg.digest_hex.c_str(), static_cast<unsigned long long>(pkg.file_size));
        for (size_t i = 0; i < pkg.sections.size(); ++i) {
            printf("%s{\"name\":\"%s\",\"bytes\":%llu}",
                   i == 0 ? "" : ",", pkg.sections[i].name.c_str(),
                   static_cast<unsigned long long>(pkg.sections[i].length));
        }
        printf("],\"plan\":{\"summary\":\"");
        print_json_escaped(pkg.plan.dump_summary());
        printf("\",\"npu_status\":\"%s\",\"npu_payloads\":%zu,\"segments\":%u},\"manifest\":%s}\n",
               pkg.plan.npu_status_name(), pkg.npu_segments.size(),
               pkg.plan.segment_count, pkg.manifest_json.c_str());
    } else {
        printf("PACKAGE %s\n", model_path.c_str());
        printf("  format   : .exyllm v4 single-file (%llu bytes)\n",
               static_cast<unsigned long long>(pkg.file_size));
        printf("  sha256   : %s\n", pkg.digest_hex.c_str());
        printf("  plan     : %s\n", pkg.plan.dump_summary().c_str());
        printf("  NPU      : %s, %zu embedded payload(s)\n",
               pkg.plan.npu_status_name(), pkg.npu_segments.size());
        printf("  sections :");
        for (const auto& s : pkg.sections) {
            printf(" %s(%llu)", s.name.c_str(), static_cast<unsigned long long>(s.length));
        }
        printf("\n");
    }
    return 0;
}

double current_mem_available_mb() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<double>(ms.ullAvailPhys) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream mi("/proc/meminfo");
    std::string line;
    while (std::getline(mi, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            return std::strtod(line.c_str() + 13, nullptr) / 1024.0;
        }
    }
    return 0.0;
#endif
}

struct DeviceThermalTelemetry {
    bool available = false;
    bool has_battery_temp = false;
    double battery_temp_c = 0.0;
    bool has_ap_temp = false;
    double ap_temp_c = 0.0;
    bool has_gpu_temp = false;
    double gpu_temp_c = 0.0;
    bool has_cpu_temp = false;
    double cpu_temp_c = 0.0;
    bool has_cpu0_khz = false;
    uint64_t cpu0_freq_khz = 0;
    bool has_cpu4_khz = false;
    uint64_t cpu4_freq_khz = 0;
    bool has_cpu7_khz = false;
    uint64_t cpu7_freq_khz = 0;
    bool has_gpu_clock = false;
    uint64_t gpu_clock = 0;
    bool has_gpu_max_clock = false;
    uint64_t gpu_max_clock = 0;
    bool has_gpu_busy = false;
    double gpu_busy = 0.0;
};

#ifndef _WIN32
bool read_sysfs_string(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    if (!std::getline(ifs, line)) return false;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    if (line.empty()) return false;
    out = line;
    return true;
}

bool read_sysfs_double(const std::string& path, double& out) {
    std::string s;
    if (!read_sysfs_string(path, s)) return false;
    char* endp = nullptr;
    const double val = std::strtod(s.c_str(), &endp);
    if (endp == s.c_str() || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool read_sysfs_u64(const std::string& path, uint64_t& out) {
    std::string s;
    if (!read_sysfs_string(path, s)) return false;
    char* endp = nullptr;
    const unsigned long long val = std::strtoull(s.c_str(), &endp, 10);
    if (endp == s.c_str()) return false;
    out = static_cast<uint64_t>(val);
    return true;
}

std::string ascii_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}
#endif

DeviceThermalTelemetry read_device_thermal_telemetry() {
    DeviceThermalTelemetry t;
#ifndef _WIN32
    double raw = 0.0;
    if (read_sysfs_double("/sys/class/power_supply/battery/temp", raw)) {
        t.battery_temp_c = (std::fabs(raw) >= 1000.0)
            ? (raw / 1000.0)
            : ((std::fabs(raw) >= 100.0) ? (raw / 10.0) : raw);
        t.has_battery_temp = true;
        t.available = true;
    }

    for (int z = 0; z < 64; ++z) {
        const std::string base = "/sys/class/thermal/thermal_zone" + std::to_string(z);
        std::string ztype;
        double ztemp = 0.0;
        if (!read_sysfs_string(base + "/type", ztype) || !read_sysfs_double(base + "/temp", ztemp)) {
            continue;
        }
        const double temp_c = (std::fabs(ztemp) >= 1000.0) ? (ztemp / 1000.0) : ztemp;
        const std::string tl = ascii_lower(ztype);
        t.available = true;
        if (tl.find("gpu") != std::string::npos || tl.find("g3d") != std::string::npos) {
            t.gpu_temp_c = t.has_gpu_temp ? std::max(t.gpu_temp_c, temp_c) : temp_c;
            t.has_gpu_temp = true;
        }
        if (tl.find("cpu") != std::string::npos || tl.find("big") != std::string::npos ||
            tl.find("mid") != std::string::npos || tl.find("little") != std::string::npos ||
            tl.find("cl0") != std::string::npos || tl.find("cl1") != std::string::npos ||
            tl.find("cl2") != std::string::npos) {
            t.cpu_temp_c = t.has_cpu_temp ? std::max(t.cpu_temp_c, temp_c) : temp_c;
            t.has_cpu_temp = true;
        }
        if (tl == "ap" || tl.find("ap") != std::string::npos || tl.find("soc") != std::string::npos ||
            tl.find("acp") != std::string::npos || tl.find("skin") != std::string::npos) {
            if (!t.has_ap_temp || tl == "ap") {
                t.ap_temp_c = temp_c;
                t.has_ap_temp = true;
            }
        }
    }

    if (read_sysfs_u64("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", t.cpu0_freq_khz)) {
        t.has_cpu0_khz = true;
        t.available = true;
    }
    if (read_sysfs_u64("/sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq", t.cpu4_freq_khz)) {
        t.has_cpu4_khz = true;
        t.available = true;
    }
    if (read_sysfs_u64("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq", t.cpu7_freq_khz)) {
        t.has_cpu7_khz = true;
        t.available = true;
    }
    if (read_sysfs_u64("/sys/kernel/gpu/gpu_clock", t.gpu_clock)) {
        t.has_gpu_clock = true;
        t.available = true;
    }
    if (read_sysfs_u64("/sys/kernel/gpu/gpu_max_clock", t.gpu_max_clock)) {
        t.has_gpu_max_clock = true;
        t.available = true;
    }
    if (read_sysfs_double("/sys/kernel/gpu/gpu_busy", t.gpu_busy)) {
        t.has_gpu_busy = true;
        t.available = true;
    }
#endif
    return t;
}

void print_json_opt_double(bool present, double val, int precision = 2) {
    if (present) {
        printf("%.*f", precision, val);
    } else {
        printf("null");
    }
}

void print_json_opt_u64(bool present, uint64_t val) {
    if (present) {
        printf("%llu", static_cast<unsigned long long>(val));
    } else {
        printf("null");
    }
}

int cmd_llm(const std::string& model_path,
            const std::string& prompt,
            const std::string& prompt2,
            const std::vector<uint32_t>& token_ids,
            uint32_t max_tokens,
            const std::string& requested_backend,
            const std::string& workgroup_size_arg,
            bool warmup,
            bool json,
            uint32_t max_seq_len_override,
            int64_t gpu_cache_mb_arg,
            bool use_mmap,
            bool verify_package,
            bool strict_plan,
            bool kv_q8,
            const std::string& mmap_advice_name) {
    if (requested_backend != "auto" && requested_backend != "cpu" && requested_backend != "gpu") {
        std::string berr = "Invalid --backend value (expected auto|cpu|gpu): " + requested_backend;
        if (json) {
            printf("{\"ok\":false,\"error\":\"");
            print_json_escaped(berr);
            printf("\"}\n");
        } else {
            fprintf(stderr, "ERROR: %s\n", berr.c_str());
        }
        return 1;
    }
    if (workgroup_size_arg != "auto" && workgroup_size_arg != "64" && workgroup_size_arg != "128") {
        std::string werr = "Invalid --workgroup-size value (expected auto|64|128): " + workgroup_size_arg;
        if (json) {
            printf("{\"ok\":false,\"error\":\"");
            print_json_escaped(werr);
            printf("\"}\n");
        } else {
            fprintf(stderr, "ERROR: %s\n", werr.c_str());
        }
        return 1;
    }

    exynova::runtime::RuntimeEnvironment env;
    exynova::gpu::VulkanComputeBackend* vk = nullptr;
    if (requested_backend != "cpu") {
        auto ctx = exynova::runtime::create_runtime_context(env, false);
        (void)ctx;
        if (env.vulkan && env.vulkan->is_initialized()) {
            vk = env.vulkan.get();
        }
    }

    if (requested_backend == "gpu" && vk == nullptr) {
        const char* gerr = "Vulkan GPU backend explicitly requested (--backend gpu) but unavailable";
        if (json) {
            printf("{\"ok\":false,\"requested_backend\":\"gpu\",\"error\":\"%s\"}\n", gerr);
        } else {
            fprintf(stderr, "ERROR: %s\n", gerr);
        }
        return 1;
    }

    uint32_t q4_workgroup_size = 0u;
    double wave64_us = 0.0;
    double wave128_us = 0.0;
    if (vk != nullptr) {
        if (workgroup_size_arg == "64") {
            vk->set_q4_workgroup_size(64u);
        } else if (workgroup_size_arg == "128") {
            vk->set_q4_workgroup_size(128u);
        } else {
            vk->set_q4_workgroup_size(0u);
            if (vk->supports_subgroup_arithmetic()) {
                std::string tune_err;
                (void)vk->autotune_q4_workgroup(4096u, 1536u, &wave64_us, &wave128_us, &tune_err);
            }
        }
        q4_workgroup_size = vk->active_q4_workgroup_size();
    }

    exynova::llm::MmapAdvice mmap_advice = exynova::llm::MmapAdvice::Random;
    if (mmap_advice_name == "normal") mmap_advice = exynova::llm::MmapAdvice::Normal;
    if (mmap_advice_name == "sequential") mmap_advice = exynova::llm::MmapAdvice::Sequential;

    exynova::llm::LlmEngine llm;
    llm.set_use_mmap(use_mmap);
    llm.set_verify_package(verify_package);
    llm.set_strict_plan(strict_plan);
    llm.set_kv_cache_q8(kv_q8);
    llm.set_mmap_advice(mmap_advice);
    if (max_seq_len_override > 0u) {
        llm.set_max_seq_len_override(max_seq_len_override);
    }

    const double avail_before_mb = current_mem_available_mb();
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!llm.load_exyllm_file(model_path, vk, &err)) {
        if (json) {
            printf("{\"ok\":false,\"requested_backend\":\"%s\",\"strict_plan\":%s,\"error\":\"",
                   requested_backend.c_str(), strict_plan ? "true" : "false");
            print_json_escaped(err);
            printf("\"}\n");
        } else {
            fprintf(stderr, "ERROR loading %s: %s\n", model_path.c_str(), err.c_str());
        }
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    if (vk != nullptr) {
        const uint64_t mbytes = static_cast<uint64_t>(llm.model_bytes());
        if (gpu_cache_mb_arg >= 0) {
            vk->set_max_cache_bytes(static_cast<uint64_t>(gpu_cache_mb_arg) * 1024ULL * 1024ULL);
        } else if (mbytes > 3000ULL * 1024ULL * 1024ULL) {
            // For >3 GiB models (e.g. 7B = 5.39 GiB), cap Vulkan weight cache strictly
            // so Android lmkd keeps clean mmap pages evictable instead of OOM-killing.
            const double safe_mb = (avail_before_mb > 2200.0) ? std::min(512.0, avail_before_mb - 1800.0) : 0.0;
            vk->set_max_cache_bytes(static_cast<uint64_t>(std::max(0.0, safe_mb)) * 1024ULL * 1024ULL);
        } else if (mbytes > 1800ULL * 1024ULL * 1024ULL && avail_before_mb > 0.0) {
            const double safe_mb = std::max(256.0, std::min(1408.0, avail_before_mb - 1200.0));
            vk->set_max_cache_bytes(static_cast<uint64_t>(safe_mb) * 1024ULL * 1024ULL);
        }
    }

    const std::vector<uint32_t> prompt_ids =
        token_ids.empty() ? llm.encode_prompt(prompt) : token_ids;
    const uint32_t prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

    if (warmup) {
        (void)llm.generate_tokens(prompt_ids, 4, 0.0f);
        llm.reset_kv_cache();
    }

    bool got_first_tok = false;
    double ttft_ms = 0.0;
    auto t_gen0 = std::chrono::steady_clock::now();
    auto cb = [&](const std::string& piece, uint32_t /*step*/) -> bool {
        if (!got_first_tok && !piece.empty()) {
            got_first_tok = true;
            auto t_first = std::chrono::steady_clock::now();
            ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_gen0).count();
        }
        return true;
    };

    auto res = llm.generate_tokens(prompt_ids, max_tokens, 0.0f, cb);
    if (!res.error_msg.empty()) {
        if (json) {
            printf("{\"ok\":false,\"requested_backend\":\"%s\",\"strict_plan\":%s,\"error\":\"",
                   requested_backend.c_str(), strict_plan ? "true" : "false");
            print_json_escaped(res.error_msg);
            printf("\"}\n");
        } else {
            fprintf(stderr, "ERROR generating tokens: %s\n", res.error_msg.c_str());
        }
        return 1;
    }
    if (!got_first_tok) {
        ttft_ms = res.prefill_ms;
    }

    const bool has_turn2 = !prompt2.empty();
    exynova::llm::GenerationResult res2;
    if (has_turn2) {
        const std::vector<uint32_t> prompt2_ids = llm.encode_prompt(prompt2);
        res2 = llm.generate_tokens(prompt2_ids, max_tokens, 0.0f);
        if (!res2.error_msg.empty()) {
            if (json) {
                printf("{\"ok\":false,\"requested_backend\":\"%s\",\"strict_plan\":%s,\"error\":\"",
                       requested_backend.c_str(), strict_plan ? "true" : "false");
                print_json_escaped(res2.error_msg);
                printf("\"}\n");
            } else {
                fprintf(stderr, "ERROR generating turn2 tokens: %s\n", res2.error_msg.c_str());
            }
            return 1;
        }
    }

    const double prefill_tok_s =
        (prompt_tokens > 0 && res.prefill_ms > 0.0)
            ? (static_cast<double>(prompt_tokens) * 1000.0 / res.prefill_ms)
            : 0.0;
    const double decode_tok_s = res.tokens_per_sec;
    const double prefill_speedup_x =
        (has_turn2 && res2.prefill_ms > 0.0) ? (res.prefill_ms / res2.prefill_ms) : 0.0;
    const double peak_rss_mb = current_peak_rss_mb();
    const double avail_after_mb = current_mem_available_mb();
    const DeviceThermalTelemetry telem = read_device_thermal_telemetry();
    const double gpu_cache_cap_mb = vk ? (static_cast<double>(vk->max_cache_bytes()) / (1024.0 * 1024.0)) : 0.0;
    const double gpu_cache_used_mb = vk ? (static_cast<double>(vk->cached_weight_bytes()) / (1024.0 * 1024.0)) : 0.0;
    const char* operator_placement =
        res.used_vulkan_gpu ? "hybrid_vulkan_matvec_cpu_1d_attn" : "cpu_all_ops";

    if (json) {
        printf("{\"ok\":true,\"requested_backend\":\"%s\",\"strict_plan\":%s,\"used_vulkan_gpu\":%s,"
               "\"operator_placement\":\"%s\",\"warm_start\":%s,"
               "\"q4_workgroup_size\":%u,\"wave64_us\":%.2f,\"wave128_us\":%.2f,"
               "\"mmap_weights\":%s,\"mmap_advice\":\"%s\",\"max_seq_len\":%u,"
               "\"kv_cache_quant\":\"%s\",\"kv_cache_bytes\":%zu,\"kv_shifts\":%u,"
               "\"gpu_cache_cap_mb\":%.1f,\"gpu_cache_used_mb\":%.1f,"
               "\"mem_avail_before_mb\":%.1f,\"mem_avail_after_mb\":%.1f,"
               "\"quant\":\"%s\",\"model_mb\":%.2f,\"load_ms\":%.2f,"
               "\"prompt_tokens\":%u,\"cached_prefix_tokens\":%u,\"tokens_generated\":%u,"
               "\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
               "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
               "\"tokens_per_sec\":%.2f,\"peak_rss_mb\":%.2f,"
               "\"vocab\":%u,\"layers\":%u,\"qkv_bias\":%s,"
               "\"package_v4\":%s,\"plan\":\"%s\",\"text\":\"",
               requested_backend.c_str(),
               strict_plan ? "true" : "false",
               res.used_vulkan_gpu ? "true" : "false",
               operator_placement,
               warmup ? "true" : "false",
               q4_workgroup_size,
               wave64_us,
               wave128_us,
               llm.is_mmap_weights() ? "true" : "false",
               mmap_advice_name.c_str(),
               llm.config().max_seq_len,
               llm.kv_cache_q8() ? "Q8_0" : "FP32",
               llm.kv_cache_bytes(),
               res.kv_shifts,
               gpu_cache_cap_mb,
               gpu_cache_used_mb,
               avail_before_mb,
               avail_after_mb,
               res.quant_name.c_str(),
               static_cast<double>(res.model_bytes) / (1024.0 * 1024.0),
               load_ms,
               prompt_tokens,
               res.cached_prefix_tokens,
               res.tokens_generated,
               ttft_ms,
               res.prefill_ms,
               res.decode_ms,
               prefill_tok_s,
               decode_tok_s,
               res.tokens_generated > 0 ? res.tokens_per_sec : 0.0,
               peak_rss_mb,
               llm.config().vocab_size,
               llm.config().n_layers,
               llm.config().has_qkv_bias ? "true" : "false",
               llm.has_package() ? "true" : "false",
               llm.has_package() ? llm.package().plan.dump_summary().c_str() : "none");
        print_json_escaped(res.text);
        printf("\",\"token_ids\":[");
        for (size_t i = 0; i < res.token_ids.size(); ++i) {
            printf("%s%u", i == 0 ? "" : ",", res.token_ids[i]);
        }
        printf("],\"npu_status\":\"%s\",\"telemetry\":{\"available\":%s,\"battery_temp_c\":",
               llm.has_package() ? llm.package().plan.npu_status_name() : "none",
               telem.available ? "true" : "false");
        print_json_opt_double(telem.has_battery_temp, telem.battery_temp_c, 1);
        printf(",\"ap_temp_c\":");
        print_json_opt_double(telem.has_ap_temp, telem.ap_temp_c, 1);
        printf(",\"gpu_temp_c\":");
        print_json_opt_double(telem.has_gpu_temp, telem.gpu_temp_c, 1);
        printf(",\"cpu_temp_c\":");
        print_json_opt_double(telem.has_cpu_temp, telem.cpu_temp_c, 1);
        printf(",\"cpu0_freq_khz\":");
        print_json_opt_u64(telem.has_cpu0_khz, telem.cpu0_freq_khz);
        printf(",\"cpu4_freq_khz\":");
        print_json_opt_u64(telem.has_cpu4_khz, telem.cpu4_freq_khz);
        printf(",\"cpu7_freq_khz\":");
        print_json_opt_u64(telem.has_cpu7_khz, telem.cpu7_freq_khz);
        printf(",\"gpu_clock\":");
        print_json_opt_u64(telem.has_gpu_clock, telem.gpu_clock);
        printf(",\"gpu_max_clock\":");
        print_json_opt_u64(telem.has_gpu_max_clock, telem.gpu_max_clock);
        printf(",\"gpu_busy\":");
        print_json_opt_double(telem.has_gpu_busy, telem.gpu_busy, 1);
        printf("}");
        if (has_turn2) {
            printf(",\"turn1_prefill_ms\":%.2f,\"turn2_prefill_ms\":%.2f,"
                   "\"turn2_cached_prefix_tokens\":%u,\"turn2_kv_shifts\":%u,\"prefill_speedup_x\":%.2f,"
                   "\"turn2_decode_tok_s\":%.2f,\"turn2_text\":\"",
                   res.prefill_ms, res2.prefill_ms, res2.cached_prefix_tokens,
                   res2.kv_shifts, prefill_speedup_x, res2.tokens_per_sec);
            print_json_escaped(res2.text);
            printf("\"");
        }
        printf("}\n");
    } else {
        printf("LLM [%s] req=%s placement=%s wg=%u mmap=%s/%s warm=%s kv=%s (%.1f MiB, shifts=%u) | load=%.1f ms ttft=%.1f ms | "
               "prefill=%.1f ms (%.2f tok/s, %u ptok, cached=%u) decode=%.1f ms (%.2f tok/s, %u gtok) | rss=%.1f MiB\n%s\n",
               res.quant_name.c_str(), requested_backend.c_str(), operator_placement,
               q4_workgroup_size,
               llm.is_mmap_weights() ? "yes" : "no",
               mmap_advice_name.c_str(),
               warmup ? "yes" : "no",
               llm.kv_cache_q8() ? "Q8_0" : "FP32",
               static_cast<double>(llm.kv_cache_bytes()) / (1024.0 * 1024.0),
               res.kv_shifts,
               load_ms, ttft_ms,
               res.prefill_ms, prefill_tok_s, prompt_tokens, res.cached_prefix_tokens,
               res.decode_ms, decode_tok_s, res.tokens_generated,
               peak_rss_mb, res.text.c_str());
        if (telem.available) {
            printf("THERMAL | bat=%.1fC ap=%.1fC gpu=%.1fC cpu=%.1fC | cpu_khz=%llu/%llu/%llu | gpu_clk=%llu/%llu busy=%.1f%%\n",
                   telem.has_battery_temp ? telem.battery_temp_c : -1.0,
                   telem.has_ap_temp ? telem.ap_temp_c : -1.0,
                   telem.has_gpu_temp ? telem.gpu_temp_c : -1.0,
                   telem.has_cpu_temp ? telem.cpu_temp_c : -1.0,
                   static_cast<unsigned long long>(telem.cpu0_freq_khz),
                   static_cast<unsigned long long>(telem.cpu4_freq_khz),
                   static_cast<unsigned long long>(telem.cpu7_freq_khz),
                   static_cast<unsigned long long>(telem.gpu_clock),
                   static_cast<unsigned long long>(telem.gpu_max_clock),
                   telem.gpu_busy);
        }
        if (has_turn2) {
            printf("TURN2 | cached_prefix=%u kv_shifts=%u prefill=%.1f ms (%.2fx vs turn1) decode=%.1f ms (%.2f tok/s, %u gtok)\n%s\n",
                   res2.cached_prefix_tokens, res2.kv_shifts, res2.prefill_ms, prefill_speedup_x,
                   res2.decode_ms, res2.tokens_per_sec, res2.tokens_generated, res2.text.c_str());
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    bool json = false;
    bool warmup = false;
    std::string backend = "auto";
    std::vector<uint32_t> token_ids;
    uint32_t dim = 256;
    int iters = 10;

    if (cmd == "llm") {
        std::vector<std::string> pos;
        std::string prompt_file;
        std::string prompt2;
        uint32_t max_seq_len_override = 0u;
        int64_t gpu_cache_mb_arg = -1;
        bool use_mmap = true;
        bool verify_package = false;
        bool strict_plan = false;
        bool kv_q8 = false;
        std::string mmap_advice_name = "random";
        std::string workgroup_size_arg = "auto";
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--json") {
                json = true;
            } else if (a == "--warmup") {
                warmup = true;
            } else if (a == "--no-mmap") {
                use_mmap = false;
            } else if (a == "--verify-package") {
                verify_package = true;
            } else if (a == "--strict-plan") {
                strict_plan = true;
            } else if (a == "--kv-q8") {
                kv_q8 = true;
            } else if (a == "--workgroup-size" && i + 1 < argc) {
                workgroup_size_arg = argv[++i];
            } else if (a == "--mmap-advice" && i + 1 < argc) {
                mmap_advice_name = argv[++i];
                if (mmap_advice_name != "random" && mmap_advice_name != "normal" &&
                    mmap_advice_name != "sequential") {
                    fprintf(stderr, "ERROR: invalid --mmap-advice '%s' (expected random|normal|sequential)\n",
                            mmap_advice_name.c_str());
                    return 1;
                }
            } else if (a == "--backend" && i + 1 < argc) {
                backend = argv[++i];
            } else if (a == "--prompt2" && i + 1 < argc) {
                prompt2 = argv[++i];
            } else if (a == "--max-seq-len" && i + 1 < argc) {
                max_seq_len_override = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (a == "--gpu-cache-mb" && i + 1 < argc) {
                gpu_cache_mb_arg = std::stoll(argv[++i]);
            } else if (a == "--prompt-file" && i + 1 < argc) {
                prompt_file = argv[++i];
            } else if (a == "--token-ids" && i + 1 < argc) {
                std::string spec = argv[++i];
                size_t start = 0;
                while (start <= spec.size()) {
                    const size_t comma = spec.find(',', start);
                    const std::string part = spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                    if (!part.empty()) {
                        try {
                            token_ids.push_back(static_cast<uint32_t>(std::stoul(part)));
                        } catch (...) {
                            fprintf(stderr, "ERROR: invalid --token-ids entry '%s'\n", part.c_str());
                            return 1;
                        }
                    }
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            } else {
                pos.push_back(a);
            }
        }
        if (pos.empty()) {
            print_usage();
            return 1;
        }
        const std::string model_path = pos[0];
        std::string prompt;
        size_t max_tok_idx = 1;
        if (!token_ids.empty() && prompt_file.empty()) {
            if (pos.size() >= 2) {
                try {
                    max_tok_idx = 1;
                    const uint32_t parsed = static_cast<uint32_t>(std::stoul(pos[1]));
                    (void)parsed;
                } catch (...) {
                    max_tok_idx = 1;
                }
            }
        } else if (!prompt_file.empty()) {
            std::ifstream pfs(prompt_file, std::ios::binary);
            if (!pfs) {
                fprintf(stderr, "ERROR opening prompt file: %s\n", prompt_file.c_str());
                return 1;
            }
            prompt.assign((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
        } else if (pos.size() >= 2) {
            prompt = pos[1];
            max_tok_idx = 2;
        } else {
            print_usage();
            return 1;
        }
        uint32_t max_toks = 32;
        if (pos.size() > max_tok_idx) {
            try {
                max_toks = static_cast<uint32_t>(std::stoul(pos[max_tok_idx]));
            } catch (...) {
                max_toks = 32;
            }
        }
        return cmd_llm(model_path, prompt, prompt2, token_ids, max_toks, backend, workgroup_size_arg,
                       warmup, json, max_seq_len_override, gpu_cache_mb_arg, use_mmap,
                       verify_package, strict_plan, kv_q8, mmap_advice_name);
    }

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "--size" && i + 1 < argc) dim = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    }

    if (cmd == "probe") return cmd_probe(json);
    if (cmd == "package" && argc >= 3) return cmd_package(argv[2], json);
    if (cmd == "compile" && argc >= 3) {
        return cmd_compile(argv[2], argc >= 4 ? parse_mode(argv[3]) : exynova::ExecutionMode::AUTO);
    }
    if (cmd == "info" && argc >= 3) return cmd_info(argv[2]);
    if (cmd == "run" && argc >= 3) {
        return cmd_run(argv[2], argc >= 4 ? parse_mode(argv[3]) : exynova::ExecutionMode::AUTO);
    }
    if (cmd == "bench") return cmd_bench(dim, iters, json);

    print_usage();
    return 1;
}

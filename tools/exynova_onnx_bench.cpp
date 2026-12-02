// Licensed under the Apache License, Version 2.0
//
// On-device benchmark for `.exyndev` plans. Runs the same plan through the
// scalar baseline, the NEON/thread CPU path, the Vulkan GPU path and the
// CPU+GPU batch split, and prints one JSON object.
//
// Usage:
//   exynova_onnx_bench plan.exyndev [--iters N] [--threads T] [--mode all|cpu|scalar|gpu|hybrid]
//                                    [--input zeros|pattern|FILE] [--json]

#include "exynova/onnx_runtime.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            default: out += c; break;
        }
    }
    return out;
}

std::vector<float> make_input(size_t count, const std::string& kind) {
    std::vector<float> v(count, 0.0f);
    if (kind == "pattern") {
        for (size_t i = 0; i < count; ++i) v[i] = (static_cast<float>(i % 17) - 8.0f) / 8.0f;
    } else if (kind != "zeros" && !kind.empty()) {
        std::ifstream in(kind, std::ios::binary | std::ios::ate);
        if (in) {
            const std::streamsize bytes = in.tellg();
            in.seekg(0);
            v.resize(static_cast<size_t>(bytes) / sizeof(float));
            in.read(reinterpret_cast<char*>(v.data()), bytes);
        }
    }
    return v;
}

struct ModeResult {
    std::string mode;
    bool ok = false;
    std::string error;
    double best_ms = 0.0;
    double mean_ms = 0.0;
    double ips = 0.0;
    uint32_t nodes_gpu = 0;
    uint32_t nodes_cpu = 0;
    std::string output_hash;
    int argmax = -1;
    float checksum = 0.0f;
};

ModeResult bench(const exynova::onnx::Plan& plan, exynova::onnx::Mode mode, const std::vector<float>& input,
                 int iters, uint32_t threads) {
    ModeResult r;
    r.mode = exynova::onnx::mode_name(mode);
    exynova::onnx::RunOptions opt;
    opt.mode = mode;
    opt.threads = threads;
    double total = 0.0;
    double best = 1e30;
    for (int i = 0; i < iters; ++i) {
        auto res = exynova::onnx::run_plan(plan, input, opt);
        if (!res.ok) {
            r.error = res.error;
            return r;
        }
        total += res.total_ms;
        best = std::min(best, res.total_ms);
        if (i == 0) {
            r.nodes_gpu = res.nodes_gpu;
            r.nodes_cpu = res.nodes_cpu;
            char hash[32];
            std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(res.output_fnv1a));
            r.output_hash = hash;
            size_t arg = 0;
            for (size_t k = 1; k < res.output.size(); ++k) {
                if (res.output[k] > res.output[arg]) arg = k;
            }
            r.argmax = static_cast<int>(arg);
            double sum = 0.0;
            for (float v : res.output) sum += v;
            r.checksum = static_cast<float>(sum);
        }
    }
    r.ok = true;
    r.mean_ms = total / std::max(1, iters);
    r.best_ms = best;
    const double batch = static_cast<double>(plan.batch());
    r.ips = best > 0.0 ? (batch * 1000.0 / best) : 0.0;
    return r;
}

void emit(const ModeResult& r, bool first, const ModeResult* baseline, std::ostringstream& oss) {
    if (!first) oss << ",";
    oss << "{\"mode\":\"" << r.mode << "\",\"ok\":" << (r.ok ? "true" : "false")
        << ",\"error\":\"" << json_escape(r.error) << "\""
        << ",\"best_ms\":" << r.best_ms << ",\"mean_ms\":" << r.mean_ms << ",\"ips\":" << r.ips
        << ",\"nodes_gpu\":" << r.nodes_gpu << ",\"nodes_cpu\":" << r.nodes_cpu
        << ",\"output_hash\":\"" << r.output_hash << "\",\"argmax\":" << r.argmax
        << ",\"checksum\":" << r.checksum;
    if (baseline && baseline->ok && r.ok && r.best_ms > 0.0) {
        oss << ",\"speedup_vs_scalar\":" << (baseline->best_ms / r.best_ms);
    }
    oss << "}";
}

}  // namespace

int main(int argc, char** argv) {
    std::string plan_path;
    int iters = 20;
    uint32_t threads = 0;
    std::string mode = "all";
    std::string input_kind = "pattern";
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--input" && i + 1 < argc) input_kind = argv[++i];
        else if (a == "--json") json = true;
        else if (plan_path.empty() && !a.empty() && a[0] != '-') plan_path = a;
    }
    if (plan_path.empty()) {
        std::fprintf(stderr, "usage: exynova_onnx_bench plan.exyndev [--iters N] [--threads T] "
                             "[--mode all|cpu|scalar|gpu|hybrid] [--input pattern|zeros|FILE] [--json]\n");
        return 2;
    }
    exynova::onnx::Plan plan;
    std::string error;
    if (!plan.load(plan_path, &error)) {
        std::fprintf(stderr, "error: cannot load %s: %s\n", plan_path.c_str(), error.c_str());
        return 1;
    }
    const auto& in_tensor = plan.tensors()[0];
    size_t input_count = 1;
    for (uint32_t d : plan.tensors()[0].dims) input_count *= d;
    for (const auto& t : plan.tensors()) {
        if (!t.name.empty() && t.name == plan.inputs()[0]) {
            input_count = 1;
            for (uint32_t d : t.dims) input_count *= d;
        }
    }
    (void)in_tensor;
    std::vector<float> input = make_input(input_count, input_kind);

    std::string gpu_reason;
    const bool gpu = exynova::onnx::gpu_available(&gpu_reason);

    std::vector<ModeResult> results;
    auto run_mode = [&](exynova::onnx::Mode m) {
        if (m == exynova::onnx::Mode::Gpu && !gpu) {
            ModeResult r;
            r.mode = exynova::onnx::mode_name(m);
            r.error = gpu_reason;
            results.push_back(r);
            return;
        }
        if (m == exynova::onnx::Mode::Hybrid && (!gpu || plan.batch() < 2)) {
            ModeResult r;
            r.mode = exynova::onnx::mode_name(m);
            r.error = !gpu ? gpu_reason : "hybrid needs a batch >= 2 plan";
            results.push_back(r);
            return;
        }
        results.push_back(bench(plan, m, input, iters, threads));
    };
    if (mode == "all" || mode == "scalar") run_mode(exynova::onnx::Mode::Scalar);
    if (mode == "all" || mode == "cpu") run_mode(exynova::onnx::Mode::Cpu);
    if (mode == "all" || mode == "gpu") run_mode(exynova::onnx::Mode::Gpu);
    if (mode == "all" || mode == "hybrid") run_mode(exynova::onnx::Mode::Hybrid);

    const ModeResult* baseline = nullptr;
    for (const auto& r : results) {
        if (r.mode == "scalar" && r.ok) baseline = &r;
    }
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(4);
    oss << "{\"schema\":\"exynova.onnx.device_bench.v1\",\"plan\":\"" << json_escape(plan_path)
        << "\",\"plan_sha256\":\"" << plan.source_sha256() << "\""
        << ",\"batch\":" << plan.batch() << ",\"iters\":" << iters
        << ",\"threads\":" << (threads ? threads : 0)
        << ",\"weight_bytes\":" << plan.weight_bytes()
        << ",\"activation_bytes\":" << plan.activation_bytes()
        << ",\"gpu_available\":" << (gpu ? "true" : "false")
        << ",\"gpu_reason\":\"" << json_escape(gpu_reason) << "\""
        << ",\"modes\":[";
    bool first = true;
    for (const auto& r : results) {
        emit(r, first, baseline, oss);
        first = false;
    }
    oss << "]}";

    if (json) {
        std::printf("%s\n", oss.str().c_str());
        return 0;
    }
    std::printf("plan %s  batch=%u  weights=%llu B  gpu=%s\n", plan_path.c_str(), plan.batch(),
                static_cast<unsigned long long>(plan.weight_bytes()), gpu ? "yes" : "no");
    for (const auto& r : results) {
        if (!r.ok) {
            std::printf("  %-7s FAILED: %s\n", r.mode.c_str(), r.error.c_str());
            continue;
        }
        std::printf("  %-7s %8.3f ms  %8.2f ips  nodes gpu/cpu=%u/%u  hash=%s argmax=%d%s\n",
                    r.mode.c_str(), r.best_ms, r.ips, r.nodes_gpu, r.nodes_cpu, r.output_hash.c_str(),
                    r.argmax, baseline && baseline->ok ? "" : " (no scalar baseline)");
        if (baseline && baseline->ok && r.mode != "scalar") {
            std::printf("          %.2fx vs scalar\n", baseline->best_ms / r.best_ms);
        }
    }
    return 0;
}

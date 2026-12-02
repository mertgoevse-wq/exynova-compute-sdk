// Licensed under the Apache License, Version 2.0
//
// On-device benchmark for `.exyndev` plans. Runs the same plan through the
// scalar baseline, the NEON/thread CPU path, the Vulkan GPU path and the
// CPU+GPU batch split. All measurement and JSON rendering lives in
// runtime/src/onnx_bench.cpp, shared with the app's JNI bridge.
//
// Usage:
//   exynova_onnx_bench plan.exyndev [--iters N] [--threads T] [--mode all|cpu|scalar|gpu|hybrid]
//                                    [--input zeros|pattern|FILE] [--json]

#include "exynova/onnx_bench.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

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

size_t plan_input_count(const exynova::onnx::Plan& plan) {
    for (const auto& t : plan.tensors()) {
        if (t.name == plan.inputs()[0]) return t.count();
    }
    return 0;
}

bool mode_wanted(const std::string& requested, const std::string& candidate) {
    return requested == "all" || requested == candidate;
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

    exynova::onnx::BenchReport report;
    report.plan_path = plan_path;
    report.iters = iters < 1 ? 1 : iters;
    report.threads = threads;

    exynova::onnx::Plan plan;
    std::string error;
    if (!plan.load(plan_path, &error)) {
        std::fprintf(stderr, "error: cannot load %s: %s\n", plan_path.c_str(), error.c_str());
        return 1;
    }
    report.batch = plan.batch();
    report.nodes = plan.nodes().size();
    report.weight_bytes = plan.weight_bytes();
    report.plan_sha256 = plan.source_sha256();
    report.gpu_available = exynova::onnx::gpu_available(&report.gpu_reason);

    const std::vector<float> input = make_input(plan_input_count(plan), input_kind);
    const bool hybrid = report.batch >= 2 && report.gpu_available;

    struct Request {
        const char* name;
        exynova::onnx::Mode mode;
    };
    const Request requests[] = {
        {"scalar", exynova::onnx::Mode::Scalar},
        {"cpu", exynova::onnx::Mode::Cpu},
        {"gpu", exynova::onnx::Mode::Gpu},
        {"hybrid", exynova::onnx::Mode::Hybrid},
    };
    for (const auto& req : requests) {
        if (!mode_wanted(mode, req.name)) continue;
        exynova::onnx::BenchModeResult r;
        r.mode = req.name;
        if (req.mode == exynova::onnx::Mode::Gpu && !report.gpu_available) {
            r.error = report.gpu_reason;
        } else if (req.mode == exynova::onnx::Mode::Hybrid && !hybrid) {
            r.error = report.gpu_available ? "hybrid needs a batch >= 2 plan" : report.gpu_reason;
        } else {
            r = exynova::onnx::bench_single_mode(plan, input, req.mode, report.iters, threads);
        }
        report.modes.push_back(r);
    }

    for (const auto& r : report.modes) {
        if (r.mode == "scalar" && r.ok) report.ok = true;
    }
    const exynova::onnx::BenchModeResult* baseline = nullptr;
    for (const auto& r : report.modes) {
        if (r.mode == "scalar" && r.ok) {
            baseline = &r;
            break;
        }
    }
    for (auto& r : report.modes) {
        if (baseline && r.ok && r.best_ms > 0.0) {
            r.speedup_vs_scalar = baseline->best_ms / r.best_ms;
        }
    }

    if (json) {
        std::printf("%s\n", exynova::onnx::bench_report_json(report).c_str());
        return 0;
    }

    std::printf("plan %s  batch=%u  weights=%llu B  gpu=%s\n", plan_path.c_str(), plan.batch(),
                static_cast<unsigned long long>(plan.weight_bytes()),
                report.gpu_available ? "yes" : "no");
    for (const auto& r : report.modes) {
        if (!r.ok) {
            std::printf("  %-7s FAILED: %s\n", r.mode.c_str(), r.error.c_str());
            continue;
        }
        std::printf("  %-7s %8.3f ms  %8.2f ips  nodes gpu/cpu=%u/%u  hash=%016llx argmax=%d\n",
                    r.mode.c_str(), r.best_ms, r.ips, r.nodes_gpu, r.nodes_cpu,
                    static_cast<unsigned long long>(r.output_hash), r.argmax);
        if (r.speedup_vs_scalar > 0.0) {
            std::printf("          %.2fx vs scalar\n", r.speedup_vs_scalar);
        }
    }
    return 0;
}

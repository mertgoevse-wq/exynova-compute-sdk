// Licensed under the Apache License, Version 2.0
//
// Shared ONNX device bench. Both the CLI (tools/exynova_onnx_bench.cpp) and the
// app (via sdk/src/exynova_jni_onnx.inc) call this, so a speedup reported in the
// UI is the same computation as one reported from adb.

#include "exynova/onnx_bench.h"

#include "exynova/onnx_runtime.h"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace exynova {
namespace onnx {
namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c;
        }
    }
    return out;
}

const char* mode_label(Mode mode) {
    switch (mode) {
        case Mode::Scalar: return "scalar";
        case Mode::Cpu: return "cpu";
        case Mode::Gpu: return "gpu";
        case Mode::Hybrid: return "hybrid";
    }
    return "unknown";
}

std::vector<float> pattern_input(size_t count) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = (static_cast<float>(i % 17) - 8.0f) / 8.0f;
    }
    return v;
}

size_t input_count_for(const Plan& plan) {
    for (const auto& t : plan.tensors()) {
        if (t.name == plan.inputs()[0]) return t.count();
    }
    return 0;
}

std::string hex64(uint64_t v) {
    std::ostringstream os;
    os << std::hex << std::setfill('0') << std::setw(16) << v;
    return os.str();
}

}  // namespace

std::vector<float> plan_pattern_input(size_t count) { return pattern_input(count); }

size_t plan_input_count(const Plan& plan) { return input_count_for(plan); }

BenchModeResult bench_single_mode(const Plan& plan, const std::vector<float>& input, Mode mode,
                                  int iters, uint32_t threads) {
    iters = std::max(1, std::min(500, iters));
    BenchModeResult r;
    r.mode = mode_label(mode);
    RunOptions opt;
    opt.mode = mode;
    opt.threads = threads;
    double total = 0.0;
    double best = 1e30;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto res = run_plan(plan, input, opt);
        if (!res.ok) {
            r.error = res.error;
            return r;
        }
        total += res.total_ms;
        samples.push_back(res.total_ms);
        best = std::min(best, res.total_ms);
        if (i == 0) {
            r.nodes_gpu = res.nodes_gpu;
            r.nodes_cpu = res.nodes_cpu;
            r.fallbacks = res.fallbacks;
            r.output_hash = res.output_fnv1a;
            size_t arg = 0;
            for (size_t k = 1; k < res.output.size(); ++k) {
                if (res.output[k] > res.output[arg]) arg = k;
            }
            r.argmax = static_cast<int>(arg);
            float sum = 0.0f;
            for (float v : res.output) sum += v;
            r.checksum = sum;
        }
    }
    r.ok = true;
    r.samples = samples;
    r.best_ms = best;
    r.mean_ms = total / std::max(1, iters);
    if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        const size_t mid = samples.size() / 2;
        r.median_ms = samples.size() % 2 ? samples[mid]
                                         : 0.5 * (samples[mid - 1] + samples[mid]);
    }
    r.ips = best > 0.0 ? (static_cast<double>(plan.batch()) * 1000.0 / best) : 0.0;
    return r;
}

BenchReport bench_plan_file(const std::string& plan_path, int iters, uint32_t threads) {
    BenchReport report;
    report.plan_path = plan_path;
    report.iters = std::max(1, std::min(500, iters));
    report.threads = threads;

    Plan plan;
    std::string load_error;
    if (plan_path.empty() || !plan.load(plan_path, &load_error)) {
        report.error = plan_path.empty() ? "empty plan path" : load_error;
        return report;
    }
    const std::vector<float> input = pattern_input(plan_input_count(plan));
    report.batch = plan.batch();
    report.nodes = plan.nodes().size();
    report.weight_bytes = plan.weight_bytes();
    report.plan_sha256 = plan.source_sha256();
    report.gpu_available = gpu_available(&report.gpu_reason);

    const bool hybrid = report.batch >= 2 && report.gpu_available;
    const Mode modes[] = {Mode::Scalar, Mode::Cpu, Mode::Gpu, Mode::Hybrid};
    for (Mode mode : modes) {
        if (mode == Mode::Gpu && !report.gpu_available) {
            BenchModeResult r;
            r.mode = mode_label(mode);
            r.error = report.gpu_reason;
            report.modes.push_back(r);
            continue;
        }
        if (mode == Mode::Hybrid && !hybrid) {
            BenchModeResult r;
            r.mode = mode_label(mode);
            r.error = report.gpu_available ? "hybrid needs a batch >= 2 plan" : report.gpu_reason;
            report.modes.push_back(r);
            continue;
        }
        report.modes.push_back(bench_single_mode(plan, input, mode, report.iters, threads));
    }
    const BenchModeResult& scalar = report.modes[0];
    for (auto& r : report.modes) {
        if (scalar.ok && r.ok && r.best_ms > 0.0) {
            r.speedup_vs_scalar = scalar.best_ms / r.best_ms;
        }
    }
    report.ok = true;
    return report;
}

std::string bench_report_json(const BenchReport& report) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(3);
    if (!report.ok) {
        oss << "{\"ok\":false,\"error\":\"" << json_escape(report.error) << "\"}";
        return oss.str();
    }
    oss << "{\"schema\":\"exynova.onnx.device_bench.v1\""
        << ",\"ok\":true"
        << ",\"plan\":\"" << json_escape(report.plan_path) << "\""
        << ",\"plan_sha256\":\"" << report.plan_sha256 << "\""
        << ",\"batch\":" << report.batch << ",\"iters\":" << report.iters
        << ",\"threads\":" << report.threads << ",\"nodes\":" << report.nodes
        << ",\"weight_bytes\":" << report.weight_bytes
        << ",\"gpu_available\":" << (report.gpu_available ? "true" : "false")
        << ",\"gpu_reason\":\"" << json_escape(report.gpu_reason) << "\""
        << ",\"npu_executable\":false"
        << ",\"npu_note\":\"BLK-05: no NCP v26 compiler for this SoC; no ONNX node is reported as NPU-executed\""
        << ",\"modes\":[";
    for (size_t i = 0; i < report.modes.size(); ++i) {
        const auto& r = report.modes[i];
        if (i) oss << ",";
        oss << "{\"mode\":\"" << r.mode << "\""
            << ",\"ok\":" << (r.ok ? "true" : "false")
            << ",\"error\":\"" << json_escape(r.error) << "\""
            << ",\"best_ms\":" << r.best_ms << ",\"median_ms\":" << r.median_ms
            << ",\"mean_ms\":" << r.mean_ms
            << ",\"samples\":[";
        for (size_t k = 0; k < r.samples.size(); ++k) {
            if (k) oss << ",";
            oss << r.samples[k];
        }
        oss << "]"
            << ",\"ips\":" << r.ips << ",\"nodes_gpu\":" << r.nodes_gpu
            << ",\"nodes_cpu\":" << r.nodes_cpu << ",\"argmax\":" << r.argmax
            << ",\"output_hash\":\"" << hex64(r.output_hash) << "\""
            << ",\"checksum\":" << r.checksum
            << ",\"fallbacks\":[";
        for (size_t f = 0; f < r.fallbacks.size(); ++f) {
            if (f) oss << ",";
            oss << "\"" << json_escape(r.fallbacks[f]) << "\"";
        }
        oss << "]";
        if (r.speedup_vs_scalar > 0.0) {
            oss << ",\"speedup_vs_scalar\":" << r.speedup_vs_scalar;
        }
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

}  // namespace onnx
}  // namespace exynova

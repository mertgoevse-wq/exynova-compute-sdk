// Licensed under the Apache License, Version 2.0
//
// Executes committed .exyndev fixtures with the real C++ runtime and compares
// the result against a numpy reference output produced by the compiler. This is
// the test the audit asked for: the ONNX path is not allowed to be a plan that
// nobody executes.

#include "exynova/onnx_bench.h"
#include "exynova/onnx_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
    if (!cond) ++g_failures;
}

std::string fixture_dir() {
    if (const char* env = std::getenv("EXYNOVA_FIXTURE_DIR")) return env;
    return "tests/fixtures";
}

std::vector<float> read_f32(const std::string& path, bool* ok) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        *ok = false;
        return {};
    }
    const std::streamsize bytes = in.tellg();
    in.seekg(0);
    std::vector<float> out(static_cast<size_t>(bytes) / sizeof(float));
    in.read(reinterpret_cast<char*>(out.data()), bytes);
    *ok = static_cast<bool>(in);
    return out;
}

std::vector<float> pattern_input(size_t count) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = (static_cast<float>(i % 17) - 8.0f) / 8.0f;
    }
    return v;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(a[i] - b[i])));
    return worst;
}

size_t argmax(const std::vector<float>& v, size_t offset, size_t stride) {
    size_t best = 0;
    float best_v = v[offset];
    for (size_t i = 1; i < stride; ++i) {
        if (v[offset + i] > best_v) {
            best_v = v[offset + i];
            best = i;
        }
    }
    return best;
}

}  // namespace

void check_bench_samples(const std::string& plan_path) {
    using exynova::onnx::bench_plan_file;
    using exynova::onnx::bench_report_json;
    auto report = bench_plan_file(plan_path, 5, 1);
    check(report.ok && !report.modes.empty(), "bench_plan_file produced a report (" + report.error + ")");
    if (!report.ok || report.modes.empty()) return;

    const auto& scalar = report.modes.front();
    check(scalar.mode == "scalar", "first bench mode is scalar");
    check(scalar.samples.size() == 5, "bench keeps all five raw iteration samples");

    std::vector<double> sorted = scalar.samples;
    std::sort(sorted.begin(), sorted.end());
    const double recomputed = sorted[sorted.size() / 2];
    check(std::fabs(recomputed - scalar.median_ms) < 1e-9,
          "median_ms equals the median of the raw samples");

    const std::string json = bench_report_json(report);
    const size_t mode_pos = json.find("\"mode\":\"scalar\"");
    check(mode_pos != std::string::npos, "JSON contains the scalar mode");
    const size_t samples_pos = json.find("\"samples\":[", mode_pos);
    check(samples_pos != std::string::npos, "JSON serializes the raw samples");
    if (samples_pos == std::string::npos) return;

    std::vector<double> serialized;
    const char* p = json.c_str() + samples_pos + std::strlen("\"samples\":[");
    char* end = nullptr;
    while (p && *p && *p != ']') {
        const double v = std::strtod(p, &end);
        if (end == p) break;
        serialized.push_back(v);
        p = end;
        if (*p == ',') ++p;
    }
    check(serialized.size() == scalar.samples.size(),
          "serialized samples count matches the in-memory samples");
    check(!serialized.empty() && std::fabs(serialized.front() - scalar.samples.front()) < 1e-3,
          "serialized samples keep their values");

    std::vector<double> from_json = serialized;
    std::sort(from_json.begin(), from_json.end());
    const double json_median = from_json[from_json.size() / 2];
    check(std::fabs(json_median - scalar.median_ms) < 1e-3,
          "median recomputed from serialized samples matches median_ms");

    const size_t median_pos = json.find("\"median_ms\":", mode_pos);
    check(median_pos != std::string::npos, "JSON contains median_ms");
    if (median_pos != std::string::npos) {
        const double printed = std::strtod(json.c_str() + median_pos + std::strlen("\"median_ms\":"),
                                           nullptr);
        check(std::fabs(printed - scalar.median_ms) < 1e-3, "JSON median_ms matches the report");
    }
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string dir = fixture_dir();
    const std::string plan_path = dir + "/mnist-12-b1.exyndev";
    const std::string expected_path = dir + "/mnist-12-b1.expected.f32";

    exynova::onnx::Plan plan;
    std::string error;
    const bool loaded = plan.load(plan_path, &error);
    check(loaded, "load mnist-12-b1.exyndev (" + error + ")");
    if (!loaded) return 1;

    check(plan.batch() == 1, "plan batch is 1");
    check(plan.nodes().size() == 11, "plan has 11 nodes after constant folding");
    check(plan.inputs().size() == 1 && plan.outputs().size() == 1, "one input, one output");
    check(plan.weight_bytes() > 20000, "weights are embedded in the plan");
    check(plan.source_sha256().size() == 64, "plan sha256 recorded");

    std::vector<float> input = pattern_input(1 * 1 * 28 * 28);
    bool ok = false;
    std::vector<float> expected = read_f32(expected_path, &ok);
    check(ok && expected.size() == 10, "reference output readable (10 logits)");

    exynova::onnx::RunOptions scalar;
    scalar.mode = exynova::onnx::Mode::Scalar;
    scalar.threads = 1;
    auto r_scalar = exynova::onnx::run_plan(plan, input, scalar);
    check(r_scalar.ok, "scalar execution (" + r_scalar.error + ")");
    check(r_scalar.output.size() == 10, "scalar output has 10 logits");
    const double err_scalar = max_abs_diff(r_scalar.output, expected);
    std::printf("INFO scalar vs numpy max_abs_err=%.9f\n", err_scalar);
    check(err_scalar < 2e-5, "scalar output matches the numpy reference (<2e-5)");

    exynova::onnx::RunOptions cpu;
    cpu.mode = exynova::onnx::Mode::Cpu;
    cpu.threads = 4;
    auto r_cpu = exynova::onnx::run_plan(plan, input, cpu);
    check(r_cpu.ok, "cpu execution (" + r_cpu.error + ")");
    const double err_cpu = max_abs_diff(r_cpu.output, expected);
    std::printf("INFO cpu vs numpy max_abs_err=%.9f\n", err_cpu);
    check(err_cpu < 2e-5, "cpu output matches the numpy reference (<2e-5)");
    check(argmax(r_cpu.output, 0, 10) == argmax(expected, 0, 10), "cpu argmax matches the reference");
    check(r_cpu.nodes_cpu == 11, "all 11 nodes executed on the CPU path");

    std::string gpu_reason;
    const bool gpu = exynova::onnx::gpu_available(&gpu_reason);
    exynova::onnx::RunOptions gpu_opts;
    gpu_opts.mode = exynova::onnx::Mode::Gpu;
    auto r_gpu = exynova::onnx::run_plan(plan, input, gpu_opts);
    if (gpu) {
        check(r_gpu.ok, "gpu execution on this host (" + r_gpu.error + ")");
        if (r_gpu.ok) {
            const double err = max_abs_diff(r_gpu.output, expected);
            std::printf("INFO gpu vs numpy max_abs_err=%.9f\n", err);
            check(err < 2e-4, "gpu output matches the numpy reference (<2e-4)");
        }
    } else {
        check(!r_gpu.ok && !r_gpu.error.empty(), "gpu mode fails honestly without Vulkan: " + gpu_reason);
    }

    exynova::onnx::RunOptions hybrid;
    hybrid.mode = exynova::onnx::Mode::Hybrid;
    auto r_hybrid = exynova::onnx::run_plan(plan, input, hybrid);
    check(!r_hybrid.ok && !r_hybrid.error.empty(), "hybrid mode rejects a batch-1 plan with a reason");

    // Batch plan: the same image repeated must yield identical rows.
    exynova::onnx::Plan batch_plan;
    std::string batch_error;
    if (batch_plan.load(dir + "/mnist-12-b8.exyndev", &batch_error)) {
        check(batch_plan.batch() == 8, "batch plan reports batch 8");
        std::vector<float> batch_input(8 * 28 * 28);
        for (int i = 0; i < 8; ++i) std::memcpy(batch_input.data() + i * 784, input.data(), 784 * sizeof(float));
        auto r_batch = exynova::onnx::run_plan(batch_plan, batch_input, cpu);
        check(r_batch.ok, "batch-8 execution (" + r_batch.error + ")");
        check(r_batch.output.size() == 80, "batch-8 output is 8x10");
        if (r_batch.ok) {
            double worst = 0.0;
            for (int i = 0; i < 8; ++i) {
                worst = std::max(worst, max_abs_diff(
                    std::vector<float>(r_batch.output.begin() + i * 10, r_batch.output.begin() + (i + 1) * 10),
                    expected));
            }
            std::printf("INFO batch rows vs numpy max_abs_err=%.9f\n", worst);
            check(worst < 2e-5, "every batch row matches the numpy reference");
        }
    } else {
        check(false, "load mnist-12-b8.exyndev (" + batch_error + ")");
    }

    check_bench_samples(plan_path);

    // Rejecting garbage must be loud.
    exynova::onnx::Plan garbage;
    std::vector<uint8_t> junk = {'N', 'O', 'P', 'E', 0, 0, 0, 0};
    check(!garbage.load_bytes(std::move(junk), &error), "garbage is rejected as a plan");
    check(!error.empty(), "rejection carries a reason");

    std::printf(g_failures == 0 ? "\nALL ONNX RUNTIME CHECKS PASSED\n" : "\n%d CHECK(S) FAILED\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}

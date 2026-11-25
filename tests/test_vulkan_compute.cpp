// test_vulkan_compute.cpp
// Integration & benchmark test for ExyNova VulkanComputeBackend on Android (Xclipse 540).

#include "exynova/cpu_ref.h"
#include "exynova/vulkan_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

void print_caps_table(const exynova::gpu::PhysicalDeviceCaps& c) {
    const uint32_t api_maj = (c.api_version >> 22) & 0x7Fu;
    const uint32_t api_min = (c.api_version >> 12) & 0x3FFu;
    const uint32_t api_pat = c.api_version & 0xFFFu;

    printf("+----------------------------------+------------------------------------------+\n");
    printf("| PhysicalDeviceCaps Field         | Value                                    |\n");
    printf("+----------------------------------+------------------------------------------+\n");
    printf("| Device Name                      | %-40s |\n", c.device_name.c_str());
    printf("| API Version                      | %u.%u.%-35u |\n", api_maj, api_min, api_pat);
    printf("| Driver Version                   | %-40s |\n", c.driver_version.c_str());
    printf("| Driver Info                      | %-40s |\n", c.driver_info.c_str());
    printf("| Vendor / Device ID               | 0x%04X / 0x%04X                          |\n",
           c.vendor_id, c.device_id);
    printf("| Subgroup Size                    | %-40u |\n", c.subgroup_size);
    printf("| Max Workgroup Size               | [%u, %u, %u]%-22s |\n",
           c.max_workgroup_size[0], c.max_workgroup_size[1], c.max_workgroup_size[2], "");
    printf("| Max Workgroup Count              | [%u, %u, %u] |\n",
           c.max_workgroup_count[0], c.max_workgroup_count[1], c.max_workgroup_count[2]);
    printf("| Max Workgroup Invocations        | %-40u |\n", c.max_workgroup_invocations);
    printf("| Max Shared Memory Size           | %-34u bytes |\n", c.max_shared_memory_size);
    printf("| Max Storage Buffer Range         | %-34u bytes |\n", c.max_storage_buffer_range);
    printf("| Timestamp Period                 | %-37.3f ns |\n", c.timestamp_period_ns);
    printf("| Device Local Memory              | %-37.1f MB |\n",
           static_cast<double>(c.device_local_memory_bytes) / (1024.0 * 1024.0));
    printf("| Host Visible Memory              | %-37.1f MB |\n",
           static_cast<double>(c.host_visible_memory_bytes) / (1024.0 * 1024.0));
    printf("| Float16/Int8 Support             | %-40s |\n",
           c.supports_float16_int8 ? "true" : "false");
    printf("| Extensions Count                 | %-40zu |\n", c.extensions.size());
    printf("+----------------------------------+------------------------------------------+\n\n");
}

float max_abs_diff(const std::vector<float>& got, const std::vector<float>& expected) {
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float d = std::fabs(got[i] - expected[i]);
        if (d > max_err || std::isnan(d)) {
            max_err = d;
        }
    }
    return max_err;
}

std::vector<float> make_det_data(size_t n, float scale, float offset, uint32_t seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = static_cast<uint32_t>(i) * 1664525u + seed * 1013904223u;
        float unit = static_cast<float>(x & 0xFFFFu) / 65535.0f;
        v[i] = unit * scale + offset;
    }
    return v;
}

void ref_relu(const std::vector<float>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        out[i] = in[i] > 0.0f ? in[i] : 0.0f;
    }
}

void ref_silu(const std::vector<float>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        double x = static_cast<double>(in[i]);
        out[i] = static_cast<float>(x / (1.0 + std::exp(-x)));
    }
}

void ref_softmax(const std::vector<float>& in, std::vector<float>& out,
                 uint32_t rows, uint32_t cols) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * cols;
        double row_max = static_cast<double>(in[base]);
        for (uint32_t c = 1; c < cols; ++c) {
            row_max = std::max(row_max, static_cast<double>(in[base + c]));
        }
        double sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            sum += std::exp(static_cast<double>(in[base + c]) - row_max);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            out[base + c] = static_cast<float>(
                std::exp(static_cast<double>(in[base + c]) - row_max) / sum);
        }
    }
}

void ref_matmul(const std::vector<float>& a, const std::vector<float>& b,
                std::vector<float>& c, uint32_t M, uint32_t N, uint32_t K) {
    c.assign(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            float av = a[static_cast<size_t>(m) * K + k];
            for (uint32_t n = 0; n < N; ++n) {
                c[static_cast<size_t>(m) * N + n] += av * b[static_cast<size_t>(k) * N + n];
            }
        }
    }
}

bool report_check(const char* name, bool ok, float max_err, float tol,
                  double gpu_us, const std::string& err) {
    if (!ok) {
        printf("[FAIL] %-20s dispatch error: %s\n", name, err.c_str());
        return false;
    }
    const bool pass = !std::isnan(max_err) && max_err <= tol;
    printf("[%s] %-20s max_abs_err=%.3e (tol=%.1e)  gpu_time=%.2f us\n",
           pass ? "PASS" : "FAIL", name, max_err, tol, gpu_us);
    return pass;
}

}  // namespace

int main() {
    printf("=== ExyNova Vulkan Compute Backend Test ===\n\n");

    exynova::gpu::VulkanComputeBackend backend;
    std::string err;
    if (!backend.initialize(&err)) {
        fprintf(stderr, "Backend initialization failed: %s\n", err.c_str());
        return 1;
    }

    print_caps_table(backend.device_caps());

    int failures = 0;
    double gpu_us = 0.0;

    // 1. Add (65536)
    {
        const size_t N = 65536;
        auto a = make_det_data(N, 20.0f, -10.0f, 1u);
        auto b = make_det_data(N, 20.0f, -10.0f, 2u);
        std::vector<float> out(N), ref(N);
        exynova::runtime::cpu_ref::compute<exynova::runtime::cpu_ref::OpAdd>(
            a.data(), b.data(), ref.data(), N);
        bool ok = backend.add(a.data(), b.data(), out.data(), N, &gpu_us, &err);
        if (!report_check("Add (65536)", ok, max_abs_diff(out, ref), 1e-4f, gpu_us, err))
            ++failures;
    }

    // 2. Mul (65536)
    {
        const size_t N = 65536;
        auto a = make_det_data(N, 10.0f, -5.0f, 3u);
        auto b = make_det_data(N, 10.0f, -5.0f, 4u);
        std::vector<float> out(N), ref(N);
        exynova::runtime::cpu_ref::compute<exynova::runtime::cpu_ref::OpMul>(
            a.data(), b.data(), ref.data(), N);
        bool ok = backend.mul(a.data(), b.data(), out.data(), N, &gpu_us, &err);
        if (!report_check("Mul (65536)", ok, max_abs_diff(out, ref), 1e-4f, gpu_us, err))
            ++failures;
    }

    // 3. Relu (65536)
    {
        const size_t N = 65536;
        auto in = make_det_data(N, 20.0f, -10.0f, 5u);
        std::vector<float> out(N), ref;
        ref_relu(in, ref);
        bool ok = backend.relu(in.data(), out.data(), N, &gpu_us, &err);
        if (!report_check("Relu (65536)", ok, max_abs_diff(out, ref), 1e-4f, gpu_us, err))
            ++failures;
    }

    // 4. SiLU (16384)
    {
        const size_t N = 16384;
        auto in = make_det_data(N, 12.0f, -6.0f, 6u);
        std::vector<float> out(N), ref;
        ref_silu(in, ref);
        bool ok = backend.silu(in.data(), out.data(), N, &gpu_us, &err);
        if (!report_check("SiLU (16384)", ok, max_abs_diff(out, ref), 1e-4f, gpu_us, err))
            ++failures;
    }

    // 5. Softmax (64 x 256)
    {
        const uint32_t rows = 64, cols = 256;
        auto in = make_det_data(static_cast<size_t>(rows) * cols, 10.0f, -5.0f, 7u);
        std::vector<float> out(static_cast<size_t>(rows) * cols), ref;
        ref_softmax(in, ref, rows, cols);
        bool ok = backend.softmax(in.data(), out.data(), rows, cols, &gpu_us, &err);
        if (!report_check("Softmax (64x256)", ok, max_abs_diff(out, ref), 1e-4f, gpu_us, err))
            ++failures;
    }

    // 6. MatMul (128x128)
    {
        const uint32_t M = 128, N = 128, K = 128;
        auto a = make_det_data(static_cast<size_t>(M) * K, 1.0f, -0.5f, 8u);
        auto b = make_det_data(static_cast<size_t>(K) * N, 1.0f, -0.5f, 9u);
        std::vector<float> c(static_cast<size_t>(M) * N), ref;
        ref_matmul(a, b, ref, M, N, K);
        bool ok = backend.matmul(a.data(), b.data(), c.data(), M, N, K, &gpu_us, &err);
        if (!report_check("MatMul (128x128)", ok, max_abs_diff(c, ref), 1e-4f, gpu_us, err))
            ++failures;
    }

    // 7. MatMul (256x256) correctness + 10-iteration benchmark
    {
        const uint32_t M = 256, N = 256, K = 256;
        auto a = make_det_data(static_cast<size_t>(M) * K, 1.0f, -0.5f, 10u);
        auto b = make_det_data(static_cast<size_t>(K) * N, 1.0f, -0.5f, 11u);
        std::vector<float> c(static_cast<size_t>(M) * N), ref;
        ref_matmul(a, b, ref, M, N, K);

        bool ok = backend.matmul(a.data(), b.data(), c.data(), M, N, K, &gpu_us, &err);
        if (!report_check("MatMul (256x256)", ok, max_abs_diff(c, ref), 1e-3f, gpu_us, err))
            ++failures;

        constexpr int kIters = 10;
        std::vector<double> lat_us;
        lat_us.reserve(kIters);
        bool bench_ok = true;
        for (int it = 0; it < kIters; ++it) {
            double it_us = 0.0;
            if (!backend.matmul(a.data(), b.data(), c.data(), M, N, K, &it_us, &err)) {
                printf("[FAIL] MatMul benchmark iter %d: %s\n", it, err.c_str());
                bench_ok = false;
                ++failures;
                break;
            }
            lat_us.push_back(it_us);
        }

        if (bench_ok && !lat_us.empty()) {
            std::sort(lat_us.begin(), lat_us.end());
            const double p50_us = 0.5 * (lat_us[4] + lat_us[5]);
            const double p95_us = lat_us[9];
            const double flops = 2.0 * static_cast<double>(M) * N * K;
            const double p50_ms = p50_us / 1000.0;
            const double p95_ms = p95_us / 1000.0;
            const double p50_gflops = p50_us > 0.0 ? flops / (p50_us * 1e3) : 0.0;
            const double p95_gflops = p95_us > 0.0 ? flops / (p95_us * 1e3) : 0.0;

            printf("\nMatMul 256x256 Benchmark (10 iterations):\n");
            printf("  P50 latency: %.3f ms  (%.2f GFLOPS)\n", p50_ms, p50_gflops);
            printf("  P95 latency: %.3f ms  (%.2f GFLOPS)\n", p95_ms, p95_gflops);
        }
    }

    backend.shutdown();

    printf("\nSummary: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

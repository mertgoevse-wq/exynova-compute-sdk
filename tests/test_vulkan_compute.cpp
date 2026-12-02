// test_vulkan_compute.cpp
// Integration & benchmark test for ExyNova VulkanComputeBackend on Android (Xclipse 540).

#include "exynova/cpu_ref.h"
#include "exynova/exyllm_package.h"
#include "exynova/llm_engine.h"
#include "exynova/sha256.h"
#include "exynova/vulkan_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

void ref_rmsnorm(const std::vector<float>& x, const std::vector<float>& weight,
                 std::vector<float>& out, uint32_t rows, uint32_t cols, float eps) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * cols;
        double sum_sq = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            double v = static_cast<double>(x[base + c]);
            sum_sq += v * v;
        }
        double scale = 1.0 / std::sqrt(sum_sq / static_cast<double>(cols) + static_cast<double>(eps));
        for (uint32_t c = 0; c < cols; ++c) {
            out[base + c] = static_cast<float>(static_cast<double>(x[base + c]) * scale *
                                               static_cast<double>(weight[c]));
        }
    }
}

void ref_rope(const std::vector<float>& in, std::vector<float>& out,
              uint32_t num_heads, uint32_t head_dim, uint32_t pos, float theta_base) {
    out.resize(static_cast<size_t>(num_heads) * head_dim);
    const uint32_t half_dim = head_dim / 2u;
    for (uint32_t h = 0; h < num_heads; ++h) {
        const size_t h_base = static_cast<size_t>(h) * head_dim;
        for (uint32_t j = 0; j < half_dim; ++j) {
            const size_t idx0 = h_base + 2u * j;
            const size_t idx1 = idx0 + 1u;
            double exponent = -2.0 * static_cast<double>(j) / static_cast<double>(head_dim);
            double angle = static_cast<double>(pos) * std::pow(static_cast<double>(theta_base), exponent);
            double c = std::cos(angle);
            double s = std::sin(angle);
            double x0 = static_cast<double>(in[idx0]);
            double x1 = static_cast<double>(in[idx1]);
            out[idx0] = static_cast<float>(x0 * c - x1 * s);
            out[idx1] = static_cast<float>(x0 * s + x1 * c);
        }
        if ((head_dim & 1u) != 0u) {
            out[h_base + head_dim - 1u] = in[h_base + head_dim - 1u];
        }
    }
}

void quantize_q8_0_ref(const std::vector<float>& src, uint32_t M, uint32_t K,
                       std::vector<int32_t>& packed_i8, std::vector<float>& scales) {
    const uint32_t words_per_row = K / 4u;
    const uint32_t blocks_per_row = K / 32u;
    packed_i8.assign(static_cast<size_t>(M) * words_per_row, 0);
    scales.assign(static_cast<size_t>(M) * blocks_per_row, 0.0f);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const size_t src_base = static_cast<size_t>(m) * K + static_cast<size_t>(b) * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(src[src_base + i]));
            }
            const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            scales[static_cast<size_t>(m) * blocks_per_row + b] = scale;
            const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;

            for (uint32_t g = 0; g < 8u; ++g) {
                uint32_t word = 0u;
                for (uint32_t byte_i = 0; byte_i < 4u; ++byte_i) {
                    float v = src[src_base + g * 4u + byte_i] * inv_scale;
                    long q = std::lround(v);
                    q = std::max(-127L, std::min(127L, q));
                    uint8_t u8 = static_cast<uint8_t>(static_cast<int8_t>(q));
                    word |= (static_cast<uint32_t>(u8) << (byte_i * 8u));
                }
                packed_i8[static_cast<size_t>(m) * words_per_row + b * 8u + g] =
                    static_cast<int32_t>(word);
            }
        }
    }
}

void ref_matvec_q8_0(const std::vector<int32_t>& packed_i8, const std::vector<float>& scales,
                     const std::vector<float>& x, std::vector<float>& y,
                     uint32_t M, uint32_t K) {
    const uint32_t words_per_row = K / 4u;
    const uint32_t blocks_per_row = K / 32u;
    y.assign(M, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        double acc = 0.0;
        for (uint32_t w = 0; w < words_per_row; ++w) {
            uint32_t word = static_cast<uint32_t>(packed_i8[static_cast<size_t>(m) * words_per_row + w]);
            uint32_t k_base = w * 4u;
            float scale = scales[static_cast<size_t>(m) * blocks_per_row + (k_base / 32u)];
            double dot4 = 0.0;
            for (uint32_t b = 0; b < 4u; ++b) {
                int8_t q = static_cast<int8_t>((word >> (b * 8u)) & 0xFFu);
                dot4 += static_cast<double>(q) * static_cast<double>(x[k_base + b]);
            }
            acc += static_cast<double>(scale) * dot4;
        }
        y[m] = static_cast<float>(acc);
    }
}

void ref_conv2d_nchw(const std::vector<float>& input, const std::vector<float>& weight,
                     const std::vector<float>& bias, std::vector<float>& out,
                     uint32_t N, uint32_t C_in, uint32_t H_in, uint32_t W_in,
                     uint32_t C_out, uint32_t KH, uint32_t KW,
                     uint32_t stride_h, uint32_t stride_w,
                     uint32_t pad_h, uint32_t pad_w) {
    const uint32_t H_out = (H_in + 2u * pad_h - KH) / stride_h + 1u;
    const uint32_t W_out = (W_in + 2u * pad_w - KW) / stride_w + 1u;
    out.assign(static_cast<size_t>(N) * C_out * H_out * W_out, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t oc = 0; oc < C_out; ++oc) {
            for (uint32_t oh = 0; oh < H_out; ++oh) {
                for (uint32_t ow = 0; ow < W_out; ++ow) {
                    double acc = bias.empty() ? 0.0 : static_cast<double>(bias[oc]);
                    for (uint32_t ic = 0; ic < C_in; ++ic) {
                        for (uint32_t kh = 0; kh < KH; ++kh) {
                            int32_t ih = static_cast<int32_t>(oh * stride_h + kh) - static_cast<int32_t>(pad_h);
                            if (ih < 0 || ih >= static_cast<int32_t>(H_in)) continue;
                            for (uint32_t kw = 0; kw < KW; ++kw) {
                                int32_t iw = static_cast<int32_t>(ow * stride_w + kw) - static_cast<int32_t>(pad_w);
                                if (iw < 0 || iw >= static_cast<int32_t>(W_in)) continue;
                                size_t in_idx = ((static_cast<size_t>(n) * C_in + ic) * H_in + static_cast<size_t>(ih)) * W_in + static_cast<size_t>(iw);
                                size_t w_idx = ((static_cast<size_t>(oc) * C_in + ic) * KH + kh) * KW + kw;
                                acc += static_cast<double>(input[in_idx]) * static_cast<double>(weight[w_idx]);
                            }
                        }
                    }
                    size_t out_idx = ((static_cast<size_t>(n) * C_out + oc) * H_out + oh) * W_out + ow;
                    out[out_idx] = static_cast<float>(acc);
                }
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

template <typename T>
void put_pod_bytes(std::vector<uint8_t>& out, const T& val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    out.insert(out.end(), p, p + sizeof(T));
}

std::vector<uint8_t> build_gpu_v4_test_package(uint32_t backend_id) {
    const uint32_t vocab = 64, dim = 32, hidden = 64, layers = 1, heads = 2, kv_heads = 2, seq = 32;
    std::vector<uint8_t> core;
    core.insert(core.end(), {'E', 'L', 'L', 'M'});
    const uint32_t version = 3, quant = 2 /*Q4_0*/, rope_mode = 0, bos = 0, eos = 62, flags = 0, alt_eos = 0;
    const float eps = 1e-5f, theta = 10000.0f;
    put_pod_bytes(core, version);
    put_pod_bytes(core, vocab);
    put_pod_bytes(core, dim);
    put_pod_bytes(core, hidden);
    put_pod_bytes(core, layers);
    put_pod_bytes(core, heads);
    put_pod_bytes(core, kv_heads);
    put_pod_bytes(core, seq);
    put_pod_bytes(core, eps);
    put_pod_bytes(core, theta);
    put_pod_bytes(core, quant);
    put_pod_bytes(core, rope_mode);
    put_pod_bytes(core, bos);
    put_pod_bytes(core, eos);
    put_pod_bytes(core, flags);
    put_pod_bytes(core, alt_eos);

    uint32_t seed = 700;
    auto emb = make_det_data(static_cast<size_t>(vocab) * dim, 0.4f, -0.2f, seed++);
    core.insert(core.end(), reinterpret_cast<const uint8_t*>(emb.data()),
                reinterpret_cast<const uint8_t*>(emb.data() + emb.size()));
    auto put_q4 = [&](uint32_t r, uint32_t c) {
        auto wf = make_det_data(static_cast<size_t>(r) * c, 0.2f, -0.1f, seed++);
        auto q4 = exynova::llm::quantize_q4_0(wf.data(), r, c);
        core.insert(core.end(), reinterpret_cast<const uint8_t*>(q4.packed_q4.data()),
                    reinterpret_cast<const uint8_t*>(q4.packed_q4.data() + q4.packed_q4.size()));
        core.insert(core.end(), reinterpret_cast<const uint8_t*>(q4.scales.data()),
                    reinterpret_cast<const uint8_t*>(q4.scales.data() + q4.scales.size()));
    };
    std::vector<float> ones(dim, 1.0f);
    core.insert(core.end(), reinterpret_cast<const uint8_t*>(ones.data()),
                reinterpret_cast<const uint8_t*>(ones.data() + ones.size()));
    put_q4(dim, dim);
    put_q4(dim, dim);
    put_q4(dim, dim);
    put_q4(dim, dim);
    core.insert(core.end(), reinterpret_cast<const uint8_t*>(ones.data()),
                reinterpret_cast<const uint8_t*>(ones.data() + ones.size()));
    put_q4(hidden, dim);
    put_q4(dim, hidden);
    put_q4(hidden, dim);
    core.insert(core.end(), reinterpret_cast<const uint8_t*>(ones.data()),
                reinterpret_cast<const uint8_t*>(ones.data() + ones.size()));
    put_q4(vocab, dim);

    std::vector<uint8_t> tok;
    tok.insert(tok.end(), {'E', 'T', 'O', 'K'});
    put_pod_bytes(tok, static_cast<uint32_t>(1));
    put_pod_bytes(tok, vocab);
    put_pod_bytes(tok, bos);
    put_pod_bytes(tok, eos);
    put_pod_bytes(tok, static_cast<uint32_t>(2));
    for (uint32_t i = 0; i < vocab; ++i) {
        std::string piece = (i == eos) ? "<|im_end|>" : std::string(1, static_cast<char>('a' + (i % 26)));
        put_pod_bytes(tok, 0.0f);
        put_pod_bytes(tok, static_cast<uint32_t>(piece.size()));
        tok.insert(tok.end(), piece.begin(), piece.end());
    }

    std::vector<uint8_t> plan;
    plan.insert(plan.end(), {'E', 'X', 'E', 'P'});
    put_pod_bytes(plan, static_cast<uint32_t>(1));
    put_pod_bytes(plan, static_cast<uint32_t>(3));
    put_pod_bytes(plan, static_cast<uint32_t>(1));
    put_pod_bytes(plan, static_cast<uint32_t>(4));
    put_pod_bytes(plan, static_cast<uint32_t>(0));
    put_pod_bytes(plan, static_cast<uint64_t>(1000));
    put_pod_bytes(plan, static_cast<uint16_t>(0));
    char target[22] = {};
    std::strncpy(target, "sm-a566b", sizeof(target) - 1);
    plan.insert(plan.end(), target, target + 22);
    put_pod_bytes(plan, static_cast<uint32_t>(0));
    put_pod_bytes(plan, backend_id);
    put_pod_bytes(plan, static_cast<uint32_t>(0));
    put_pod_bytes(plan, static_cast<uint32_t>(4));
    put_pod_bytes(plan, static_cast<int32_t>(0));
    put_pod_bytes(plan, static_cast<uint32_t>(0));
    put_pod_bytes(plan, static_cast<uint64_t>(1000));

    struct Sec {
        std::string name;
        std::vector<uint8_t> data;
    };
    std::vector<Sec> secs = {{"TOK", tok}, {"PLAN", plan}, {"CORE", core}};
    std::string manifest = "{\"format\":\"exyllm-v4\"}";
    const size_t payload_off = ((40 + manifest.size() + 40 * secs.size() + 4095) / 4096) * 4096;
    std::vector<uint8_t> file(payload_off, 0);
    std::memcpy(file.data(), "ELLM", 4);
    const uint32_t v4 = 4, v4_flags = 3, mlen = static_cast<uint32_t>(manifest.size()), scnt = 3;
    const uint64_t poff64 = payload_off;
    std::memcpy(file.data() + 4, &v4, 4);
    std::memcpy(file.data() + 8, &v4_flags, 4);
    std::memcpy(file.data() + 12, &mlen, 4);
    std::memcpy(file.data() + 16, &scnt, 4);
    std::memcpy(file.data() + 20, &poff64, 8);
    std::memcpy(file.data() + 40, manifest.data(), manifest.size());
    size_t cursor = payload_off;
    for (size_t i = 0; i < secs.size(); ++i) {
        uint8_t* e = file.data() + 40 + manifest.size() + i * 40;
        std::memset(e, 0, 40);
        std::memcpy(e, secs[i].name.data(), std::min<size_t>(secs[i].name.size(), 16));
        std::memcpy(e + 16, &cursor, 8);
        const uint64_t len = secs[i].data.size();
        std::memcpy(e + 24, &len, 8);
        const uint32_t crc = exynova::llm::exyllm_crc32(secs[i].data.data(), secs[i].data.size());
        std::memcpy(e + 32, &crc, 4);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        cursor += secs[i].data.size();
    }
    uint8_t digest[32];
    exynova::crypto::sha256(file.data(), file.size(), digest);
    file.insert(file.end(), digest, digest + 32);
    return file;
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

    // 8. RMSNorm (16 x 256)
    {
        const uint32_t rows = 16, cols = 256;
        const float eps = 1e-5f;
        auto x = make_det_data(static_cast<size_t>(rows) * cols, 6.0f, -3.0f, 12u);
        auto w = make_det_data(cols, 2.0f, 0.5f, 13u);
        std::vector<float> out(static_cast<size_t>(rows) * cols), ref;
        ref_rmsnorm(x, w, ref, rows, cols, eps);
        bool ok = backend.rmsnorm(x.data(), w.data(), out.data(), rows, cols, eps, &gpu_us, &err);
        if (!report_check("RMSNorm (16x256)", ok, max_abs_diff(out, ref), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 9. RoPE (8 heads x 64 dim, pos=17)
    {
        const uint32_t num_heads = 8, head_dim = 64, pos = 17;
        const float theta_base = 10000.0f;
        auto in = make_det_data(static_cast<size_t>(num_heads) * head_dim, 4.0f, -2.0f, 14u);
        std::vector<float> out(static_cast<size_t>(num_heads) * head_dim), ref;
        ref_rope(in, ref, num_heads, head_dim, pos, theta_base);
        bool ok = backend.rope(in.data(), out.data(), num_heads, head_dim, pos, theta_base, &gpu_us, &err);
        if (!report_check("RoPE (8x64, p=17)", ok, max_abs_diff(out, ref), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 10. MatVec Q8_0 (256 x 512)
    {
        const uint32_t M = 256, K = 512;
        auto w_f32 = make_det_data(static_cast<size_t>(M) * K, 2.0f, -1.0f, 15u);
        auto x = make_det_data(K, 2.0f, -1.0f, 16u);
        std::vector<int32_t> packed_i8;
        std::vector<float> scales;
        quantize_q8_0_ref(w_f32, M, K, packed_i8, scales);
        std::vector<float> y(M), ref;
        ref_matvec_q8_0(packed_i8, scales, x, ref, M, K);
        bool ok = backend.matvec_q8_0(packed_i8.data(), scales.data(), x.data(), y.data(), M, K, &gpu_us, &err);
        if (!report_check("MatVec Q8_0 (256x512)", ok, max_abs_diff(y, ref), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 11. Conv2D NCHW (N=1, C_in=3, H=16, W=16, C_out=8, K=3x3, stride=1, pad=1)
    {
        const uint32_t N = 1, C_in = 3, H_in = 16, W_in = 16;
        const uint32_t C_out = 8, KH = 3, KW = 3, stride_h = 1, stride_w = 1, pad_h = 1, pad_w = 1;
        const uint32_t H_out = (H_in + 2u * pad_h - KH) / stride_h + 1u;
        const uint32_t W_out = (W_in + 2u * pad_w - KW) / stride_w + 1u;
        auto input = make_det_data(static_cast<size_t>(N) * C_in * H_in * W_in, 2.0f, -1.0f, 17u);
        auto weight = make_det_data(static_cast<size_t>(C_out) * C_in * KH * KW, 1.0f, -0.5f, 18u);
        auto bias = make_det_data(C_out, 1.0f, -0.5f, 19u);
        std::vector<float> out(static_cast<size_t>(N) * C_out * H_out * W_out), ref;
        ref_conv2d_nchw(input, weight, bias, ref, N, C_in, H_in, W_in, C_out, KH, KW,
                        stride_h, stride_w, pad_h, pad_w);
        bool ok = backend.conv2d_nchw(input.data(), weight.data(), bias.data(), out.data(),
                                      N, C_in, H_in, W_in, C_out, KH, KW,
                                      stride_h, stride_w, pad_h, pad_w, &gpu_us, &err);
        if (!report_check("Conv2D (1x8x16x16)", ok, max_abs_diff(out, ref), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 12. MatVec Q4_0 (256 x 512)
    {
        const uint32_t M = 256, K = 512;
        auto w_f32 = make_det_data(static_cast<size_t>(M) * K, 2.0f, -1.0f, 20u);
        auto x = make_det_data(K, 2.0f, -1.0f, 21u);
        auto q4 = exynova::llm::quantize_q4_0(w_f32.data(), M, K);
        auto w_deq = exynova::llm::dequantize_q4_0(q4);
        std::vector<float> ref(M, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(w_deq[static_cast<size_t>(m) * K + k]) * static_cast<double>(x[k]);
            }
            ref[m] = static_cast<float>(acc);
        }
        std::vector<float> y(M);
        bool ok = backend.matvec_q4_0(q4.packed_q4.data(), q4.scales.data(), x.data(), y.data(), M, K, &gpu_us, &err);
        if (!report_check("MatVec Q4_0 (256x512)", ok, max_abs_diff(y, ref), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 13. MatVec FP16 (256 x 512)
    {
        const uint32_t M = 256, K = 512;
        auto w_f32 = make_det_data(static_cast<size_t>(M) * K, 2.0f, -1.0f, 22u);
        auto x = make_det_data(K, 2.0f, -1.0f, 23u);
        auto f16 = exynova::llm::quantize_f16(w_f32.data(), M, K);
        auto w_deq = exynova::llm::dequantize_f16(f16);
        std::vector<float> ref(M, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(w_deq[static_cast<size_t>(m) * K + k]) * static_cast<double>(x[k]);
            }
            ref[m] = static_cast<float>(acc);
        }
        std::vector<float> y(M);
        bool ok = backend.matvec_f16(f16.packed_f16.data(), x.data(), y.data(), M, K, &gpu_us, &err);
        if (!report_check("MatVec FP16 (256x512)", ok, max_abs_diff(y, ref), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 14. MatVec Q4_0 Large Vocab (M=70000 > 65535 workgroup limit -> 2D dispatch test)
    {
        const uint32_t M = 70000, K = 64;
        auto w_f32 = make_det_data(static_cast<size_t>(M) * K, 1.5f, -0.75f, 29u);
        auto x = make_det_data(K, 1.5f, -0.75f, 31u);
        auto q4 = exynova::llm::quantize_q4_0(w_f32.data(), M, K);
        auto w_deq = exynova::llm::dequantize_q4_0(q4);
        std::vector<float> ref(M, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(w_deq[static_cast<size_t>(m) * K + k]) * static_cast<double>(x[k]);
            }
            ref[m] = static_cast<float>(acc);
        }
        std::vector<float> y(M, 0.0f);
        bool ok = backend.matvec_q4_0(q4.packed_q4.data(), q4.scales.data(), x.data(), y.data(), M, K, &gpu_us, &err, false);
        float max_e = max_abs_diff(y, ref);
        float tail_e = 0.0f;
        for (uint32_t m = 65535; m < M; ++m) {
            tail_e = std::max(tail_e, std::fabs(y[m] - ref[m]));
        }
        if (!report_check("MatVec Q4_0 Vocab (70000x64)", ok && tail_e <= 1e-3f, std::max(max_e, tail_e), 1e-3f, gpu_us, err))
            ++failures;
    }

    // 15. MatVec Q4_0 & Q8_0 Batched QKV Dispatch (3x 256 x 512 in one vkQueueSubmit)
    {
        const uint32_t M = 256, K = 512;
        auto x = make_det_data(K, 1.5f, -0.75f, 40u);
        auto w0 = make_det_data(static_cast<size_t>(M) * K, 1.5f, -0.75f, 41u);
        auto w1 = make_det_data(static_cast<size_t>(M) * K, 1.5f, -0.75f, 42u);
        auto w2 = make_det_data(static_cast<size_t>(M) * K, 1.5f, -0.75f, 43u);

        auto q4_0 = exynova::llm::quantize_q4_0(w0.data(), M, K);
        auto q4_1 = exynova::llm::quantize_q4_0(w1.data(), M, K);
        auto q4_2 = exynova::llm::quantize_q4_0(w2.data(), M, K);
        std::vector<float> y0(M), y1(M), y2(M), r0(M), r1(M), r2(M);
        bool ref_ok = backend.matvec_q4_0(q4_0.packed_q4.data(), q4_0.scales.data(), x.data(), r0.data(), M, K, nullptr, &err, false) &&
                      backend.matvec_q4_0(q4_1.packed_q4.data(), q4_1.scales.data(), x.data(), r1.data(), M, K, nullptr, &err, false) &&
                      backend.matvec_q4_0(q4_2.packed_q4.data(), q4_2.scales.data(), x.data(), r2.data(), M, K, nullptr, &err, false);
        exynova::gpu::VulkanComputeBackend::Q4_0BatchItem bq4[3] = {
            {q4_0.packed_q4.data(), q4_0.scales.data(), y0.data(), M},
            {q4_1.packed_q4.data(), q4_1.scales.data(), y1.data(), M},
            {q4_2.packed_q4.data(), q4_2.scales.data(), y2.data(), M},
        };
        bool b_ok = backend.matvec_q4_0_batch(bq4, 3, x.data(), K, &gpu_us, &err, false);
        float max_e = std::max({max_abs_diff(y0, r0), max_abs_diff(y1, r1), max_abs_diff(y2, r2)});

        auto q8_0 = exynova::llm::quantize_q8_0(w0.data(), M, K);
        auto q8_1 = exynova::llm::quantize_q8_0(w1.data(), M, K);
        auto q8_2 = exynova::llm::quantize_q8_0(w2.data(), M, K);
        bool ref8_ok = backend.matvec_q8_0(q8_0.packed_i8.data(), q8_0.scales.data(), x.data(), r0.data(), M, K, nullptr, &err, false) &&
                       backend.matvec_q8_0(q8_1.packed_i8.data(), q8_1.scales.data(), x.data(), r1.data(), M, K, nullptr, &err, false) &&
                       backend.matvec_q8_0(q8_2.packed_i8.data(), q8_2.scales.data(), x.data(), r2.data(), M, K, nullptr, &err, false);
        exynova::gpu::VulkanComputeBackend::Q8_0BatchItem bq8[3] = {
            {q8_0.packed_i8.data(), q8_0.scales.data(), y0.data(), M},
            {q8_1.packed_i8.data(), q8_1.scales.data(), y1.data(), M},
            {q8_2.packed_i8.data(), q8_2.scales.data(), y2.data(), M},
        };
        bool b8_ok = backend.matvec_q8_0_batch(bq8, 3, x.data(), K, &gpu_us, &err, false);
        max_e = std::max(max_e, std::max({max_abs_diff(y0, r0), max_abs_diff(y1, r1), max_abs_diff(y2, r2)}));

        if (!report_check("MatVec Q4_0 & Q8_0 Batch (3x 256x512)", ref_ok && b_ok && ref8_ok && b8_ok, max_e, 1e-4f, gpu_us, err))
            ++failures;
    }

    // 16. MatVec Q4_0 Tiled4 (Wave64/Subgroup) vs CPU Ref & Baseline Scalar Ref
    {
        printf("\nSubgroup arithmetic supported: %s\n",
               backend.supports_subgroup_arithmetic() ? "true" : "false");
        if (!backend.supports_subgroup_arithmetic()) {
            printf("[SKIP] MatVec Q4_0 Tiled4 benchmark (subgroup arithmetic unsupported on device)\n");
        } else {
            struct Shape {
                uint32_t M;
                uint32_t K;
            };
            const Shape shapes[2] = {{256u, 512u}, {4096u, 1536u}};
            for (uint32_t s = 0; s < 2u; ++s) {
                const uint32_t M = shapes[s].M;
                const uint32_t K = shapes[s].K;
                auto w_f32 = make_det_data(static_cast<size_t>(M) * K, 2.0f, -1.0f, 50u + s * 2u);
                auto x = make_det_data(K, 2.0f, -1.0f, 51u + s * 2u);
                auto q4 = exynova::llm::quantize_q4_0(w_f32.data(), M, K);
                auto w_deq = exynova::llm::dequantize_q4_0(q4);

                std::vector<float> ref(M, 0.0f);
                for (uint32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(w_deq[static_cast<size_t>(m) * K + k]) *
                               static_cast<double>(x[k]);
                    }
                    ref[m] = static_cast<float>(acc);
                }

                std::vector<float> y_scalar(M, 0.0f), y_tiled4(M, 0.0f), y_tiled4_w128(M, 0.0f);
                double scalar_us = 0.0, tiled4_us = 0.0, tiled4_w128_us = 0.0;
                bool ok_scalar = backend.matvec_q4_0_scalar_ref(
                    q4.packed_q4.data(), q4.scales.data(), x.data(), y_scalar.data(),
                    M, K, &scalar_us, &err, false);
                bool ok_tiled4 = backend.matvec_q4_0_tiled4(
                    q4.packed_q4.data(), q4.scales.data(), x.data(), y_tiled4.data(),
                    M, K, &tiled4_us, &err, false);
                const bool w128_supported = backend.device_caps().max_workgroup_invocations >= 128u;
                bool ok_w128 = !w128_supported || backend.matvec_q4_0_tiled4_w128(
                    q4.packed_q4.data(), q4.scales.data(), x.data(), y_tiled4_w128.data(),
                    M, K, &tiled4_w128_us, &err, false);

                float err_vs_ref = max_abs_diff(y_tiled4, ref);
                float err_vs_scalar = max_abs_diff(y_tiled4, y_scalar);
                char label[64];
                std::snprintf(label, sizeof(label), "MatVec Q4_0 Tiled4 (%ux%u)", M, K);
                if (!report_check(label, ok_scalar && ok_tiled4 && err_vs_scalar <= 1e-3f,
                                  err_vs_ref, 1e-3f, tiled4_us, err)) {
                    ++failures;
                }
                if (w128_supported) {
                    float err_w128_ref = max_abs_diff(y_tiled4_w128, ref);
                    float err_w128_scalar = max_abs_diff(y_tiled4_w128, y_scalar);
                    std::snprintf(label, sizeof(label), "MatVec Q4_0 Tiled4 W128 (%ux%u)", M, K);
                    if (!report_check(label, ok_w128 && err_w128_scalar <= 1e-3f,
                                      err_w128_ref, 1e-3f, tiled4_w128_us, err)) {
                        ++failures;
                    }
                }

                // Warm-cache head-to-head timing (1 warmup + 5 timed iterations)
                constexpr int kBenchIters = 5;
                std::vector<double> lat_scalar, lat_tiled4, lat_w128;
                lat_scalar.reserve(kBenchIters);
                lat_tiled4.reserve(kBenchIters);
                lat_w128.reserve(kBenchIters);
                bool bench_ok = backend.matvec_q4_0_scalar_ref(
                    q4.packed_q4.data(), q4.scales.data(), x.data(), y_scalar.data(),
                    M, K, nullptr, &err, true);
                bench_ok = bench_ok && backend.matvec_q4_0_tiled4(
                    q4.packed_q4.data(), q4.scales.data(), x.data(), y_tiled4.data(),
                    M, K, nullptr, &err, true);
                if (w128_supported) {
                    bench_ok = bench_ok && backend.matvec_q4_0_tiled4_w128(
                        q4.packed_q4.data(), q4.scales.data(), x.data(), y_tiled4_w128.data(),
                        M, K, nullptr, &err, true);
                }
                for (int it = 0; bench_ok && it < kBenchIters; ++it) {
                    double t_s = 0.0, t_t = 0.0, t_w128 = 0.0;
                    if (!backend.matvec_q4_0_scalar_ref(
                            q4.packed_q4.data(), q4.scales.data(), x.data(), y_scalar.data(),
                            M, K, &t_s, &err, true) ||
                        !backend.matvec_q4_0_tiled4(
                            q4.packed_q4.data(), q4.scales.data(), x.data(), y_tiled4.data(),
                            M, K, &t_t, &err, true) ||
                        (w128_supported && !backend.matvec_q4_0_tiled4_w128(
                            q4.packed_q4.data(), q4.scales.data(), x.data(), y_tiled4_w128.data(),
                            M, K, &t_w128, &err, true))) {
                        bench_ok = false;
                        break;
                    }
                    lat_scalar.push_back(t_s);
                    lat_tiled4.push_back(t_t);
                    if (w128_supported) {
                        lat_w128.push_back(t_w128);
                    }
                }
                backend.clear_weight_cache();

                if (bench_ok && lat_scalar.size() == kBenchIters) {
                    std::sort(lat_scalar.begin(), lat_scalar.end());
                    std::sort(lat_tiled4.begin(), lat_tiled4.end());
                    const double s_p50 = lat_scalar[kBenchIters / 2];
                    const double t_p50 = lat_tiled4[kBenchIters / 2];
                    const double speedup = t_p50 > 0.0 ? (s_p50 / t_p50) : 0.0;
                    if (w128_supported && lat_w128.size() == kBenchIters) {
                        std::sort(lat_w128.begin(), lat_w128.end());
                        const double w128_p50 = lat_w128[kBenchIters / 2];
                        const double speedup_w128 = w128_p50 > 0.0 ? (s_p50 / w128_p50) : 0.0;
                        printf("  Bench (%ux%u) cached P50: scalar=%.2f us  wave64=%.2f us (%.2fx)  "
                               "wave128=%.2f us (%.2fx)  err_vs_ref=%.3e  err_vs_scalar=%.3e\n",
                               M, K, s_p50, t_p50, speedup, w128_p50, speedup_w128,
                               err_vs_ref, err_vs_scalar);
                    } else {
                        printf("  Bench (%ux%u) cached P50: scalar=%.2f us  tiled4=%.2f us  "
                               "speedup=%.2fx  err_vs_ref=%.3e  err_vs_scalar=%.3e\n",
                               M, K, s_p50, t_p50, speedup, err_vs_ref, err_vs_scalar);
                    }
                } else if (!bench_ok) {
                    printf("[FAIL] %s bench error: %s\n", label, err.c_str());
                    ++failures;
                }
            }

            // 17. Autotune Wave64 vs Wave128 on 4096x1536 and verify matvec_q4_0 dispatch
            {
                double tune_w64_us = 0.0, tune_w128_us = 0.0;
                std::string tune_err;
                bool tune_ok = backend.autotune_q4_workgroup(4096u, 1536u, &tune_w64_us, &tune_w128_us, &tune_err);
                const uint32_t winner_wg = backend.active_q4_workgroup_size();
                printf("  Autotune Q4_0 (4096x1536): ok=%s  wave64=%.2f us  wave128=%.2f us  winner=Wave%u\n",
                       tune_ok ? "true" : "false", tune_w64_us, tune_w128_us, winner_wg);

                const uint32_t M = 4096u, K = 1536u;
                auto w_f32 = make_det_data(static_cast<size_t>(M) * K, 2.0f, -1.0f, 60u);
                auto x = make_det_data(K, 2.0f, -1.0f, 61u);
                auto q4 = exynova::llm::quantize_q4_0(w_f32.data(), M, K);
                auto w_deq = exynova::llm::dequantize_q4_0(q4);
                std::vector<float> ref(M, 0.0f);
                for (uint32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(w_deq[static_cast<size_t>(m) * K + k]) *
                               static_cast<double>(x[k]);
                    }
                    ref[m] = static_cast<float>(acc);
                }
                std::vector<float> y_auto(M, 0.0f);
                double auto_us = 0.0;
                bool dispatch_ok = backend.matvec_q4_0(
                    q4.packed_q4.data(), q4.scales.data(), x.data(), y_auto.data(),
                    M, K, &auto_us, &tune_err, false);
                const bool wg_valid = (winner_wg == 64u || winner_wg == 128u);
                if (!report_check("MatVec Q4_0 Autotune (4096x1536)",
                                  tune_ok && wg_valid && dispatch_ok,
                                  max_abs_diff(y_auto, ref), 1e-3f, auto_us, tune_err)) {
                    ++failures;
                }
            }
        }
    }

    // 18. MatMul Q4_0 Batched vs CPU Reference (B = 1, 4, 16 + unpadded cols)
    {
        struct BatchCase {
            uint32_t B;
            uint32_t M;
            uint32_t cols;
        };
        const BatchCase cases[4] = {
            {1u, 256u, 512u},
            {4u, 256u, 512u},
            {16u, 256u, 512u},
            {4u, 64u, 45u},
        };
        for (uint32_t ci = 0; ci < 4u; ++ci) {
            const uint32_t B = cases[ci].B;
            const uint32_t M = cases[ci].M;
            const uint32_t cols = cases[ci].cols;
            auto w_f32 = make_det_data(static_cast<size_t>(M) * cols, 2.0f, -1.0f, 70u + ci * 2u);
            auto x_batch = make_det_data(static_cast<size_t>(B) * cols, 2.0f, -1.0f, 71u + ci * 2u);
            auto q4 = exynova::llm::quantize_q4_0(w_f32.data(), M, cols);
            auto w_deq = exynova::llm::dequantize_q4_0(q4);
            const uint32_t pad_cols = q4.padded_cols();

            std::vector<float> ref(static_cast<size_t>(B) * M, 0.0f);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < cols; ++k) {
                        acc += static_cast<double>(w_deq[static_cast<size_t>(m) * cols + k]) *
                               static_cast<double>(x_batch[static_cast<size_t>(b) * cols + k]);
                    }
                    ref[static_cast<size_t>(b) * M + m] = static_cast<float>(acc);
                }
            }

            std::vector<float> y_batch(static_cast<size_t>(B) * M, 0.0f);
            double b_us = 0.0;
            bool ok = backend.matmul_q4_0_batched(
                q4.packed_q4.data(), q4.scales.data(),
                x_batch.data(), y_batch.data(),
                B, M, cols, pad_cols, &err, &b_us, false);
            char label[64];
            std::snprintf(label, sizeof(label), "MatMul Q4_0 Batched (B=%u,%ux%u)", B, M, cols);
            if (!report_check(label, ok, max_abs_diff(y_batch, ref), 1e-3f, b_us, err)) {
                ++failures;
            }
        }
    }

    // 19. LlmEngine Batched Q4_0 Prefill Parity & --strict-plan with Vulkan Enabled
    {
        exynova::llm::LlmConfig cfg;
        cfg.vocab_size = 128;
        cfg.dim = 64;
        cfg.hidden_dim = 128;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.max_seq_len = 64;

        exynova::llm::LlmEngine eng_seq;
        exynova::llm::LlmEngine eng_batch;
        exynova::llm::LlmEngine eng_cpu;
        bool ok = eng_seq.init_demo_tiny_lm(cfg, &backend, &err, exynova::llm::QuantType::Q4_0) &&
                  eng_batch.init_demo_tiny_lm(cfg, &backend, &err, exynova::llm::QuantType::Q4_0) &&
                  eng_cpu.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q4_0);
        const std::vector<uint32_t> prompt = {10u, 21u, 32u, 43u, 54u, 65u, 76u, 87u};
        std::vector<float> logits_seq, logits_batch;
        for (uint32_t i = 0; ok && i < static_cast<uint32_t>(prompt.size()); ++i) {
            ok = eng_seq.forward_token(prompt[i], i, logits_seq, &err);
        }
        ok = ok && eng_batch.prefill_tokens_batched(
            prompt.data(), static_cast<uint32_t>(prompt.size()), 0u, logits_batch, true, &err);
        float max_e = (ok && logits_seq.size() == logits_batch.size())
            ? max_abs_diff(logits_batch, logits_seq) : 999.0f;
        size_t arg_seq = logits_seq.empty() ? 0 : static_cast<size_t>(std::max_element(logits_seq.begin(), logits_seq.end()) - logits_seq.begin());
        size_t arg_bat = logits_batch.empty() ? 1 : static_cast<size_t>(std::max_element(logits_batch.begin(), logits_batch.end()) - logits_batch.begin());
        eng_batch.reset_kv_cache();
        auto gpu_gen = eng_batch.generate_tokens(prompt, 4u, 0.0f);
        auto cpu_gen = eng_cpu.generate_tokens(prompt, 4u, 0.0f);
        bool gen_parity = gpu_gen.used_vulkan_gpu && gpu_gen.token_ids == cpu_gen.token_ids;
        if (!report_check("LlmEngine Batched Prefill Parity",
                          ok && arg_seq == arg_bat && gen_parity,
                          max_e, 1e-3f, 0.0, err)) {
            ++failures;
        }
        backend.clear_weight_cache();

        const auto v4_path = std::filesystem::temp_directory_path() / "exynova_vk_strict_plan.exyllm";
        const auto v4_bytes = build_gpu_v4_test_package(2u /*GPU_VULKAN*/);
        {
            std::ofstream ofs(v4_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(v4_bytes.data()),
                      static_cast<std::streamsize>(v4_bytes.size()));
        }
        exynova::llm::LlmEngine strict_vk;
        strict_vk.set_strict_plan(true);
        const bool strict_loaded = strict_vk.load_exyllm_file(v4_path.string(), &backend, &err);
        const bool strict_valid = strict_loaded && strict_vk.validate_execution_plan(&err);
        const auto strict_res = strict_valid ? strict_vk.generate("abc", 4u, 0.0f) : exynova::llm::GenerationResult{};
        if (!report_check("Strict-Plan GPU_VULKAN Enabled",
                          strict_loaded && strict_valid && strict_res.tokens_generated == 4u && strict_res.error_msg.empty(),
                          0.0f, 1e-3f, 0.0, err)) {
            ++failures;
        }
        std::error_code ec;
        std::filesystem::remove(v4_path, ec);
    }

    backend.shutdown();

    printf("\nSummary: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

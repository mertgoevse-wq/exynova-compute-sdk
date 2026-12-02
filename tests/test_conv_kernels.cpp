// Licensed under the Apache License, Version 2.0
//
// Host-side proof for the two Vulkan conv shaders, in two parts:
//
//  1. Arithmetic equality. The scalar reference below is the same loop nest as
//     conv_cpu (bias, then ic, kh, kw). The "shader" functions reproduce the
//     index math and accumulation order of conv2d_f32_tiled.comp and
//     conv2d_depthwise_f32.comp line for line. Because every output element
//     receives its terms in the same order, the results must be bit-identical,
//     which is stronger than a tolerance comparison.
//
//  2. Dispatch coverage. conv_dispatch is the same header the backend uses; the
//     test proves every output pixel is owned by exactly one invocation and
//     that the workgroup count covers all invocations. Without this, a shader
//     edit could silently leave part of the grid unlaunched, which no GPU-side
//     hash check would catch on a machine without the device.

#include "exynova/vulkan_backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace cd = ::exynova::gpu::conv_dispatch;

int g_failures = 0;

void check(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
    if (!cond) ++g_failures;
}

struct Shape {
    uint32_t n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw;
    uint32_t h_out() const { return (h + 2 * ph - kh) / sh + 1; }
    uint32_t w_out() const { return (w + 2 * pw - kw) / sw + 1; }
};

std::vector<float> make_tensor(size_t count, uint32_t seed) {
    std::vector<float> v(count);
    uint32_t s = seed * 1664525u + 1013904223u;
    for (size_t i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = static_cast<float>(static_cast<int>(s >> 24) - 128) / 64.0f;
    }
    return v;
}

// Scalar reference: same order as runtime/src/onnx_runtime.cpp conv_cpu.
std::vector<float> conv_ref(const Shape& s, const std::vector<float>& x,
                            const std::vector<float>& w, const std::vector<float>& b,
                            uint32_t group) {
    const uint32_t per_group = s.c_out / group;
    std::vector<float> y(static_cast<size_t>(s.n) * s.c_out * s.h_out() * s.w_out());
    for (uint32_t n = 0; n < s.n; ++n) {
        for (uint32_t oc = 0; oc < s.c_out; ++oc) {
            const uint32_t g = oc / per_group;
            const uint32_t c0 = g * (s.c_in / group);
            float* plane = y.data() + (static_cast<size_t>(n) * s.c_out + oc) * s.h_out() * s.w_out();
            for (uint32_t oh = 0; oh < s.h_out(); ++oh) {
                for (uint32_t ow = 0; ow < s.w_out(); ++ow) {
                    float acc = b[oc];
                    for (uint32_t ic = 0; ic < s.c_in / group; ++ic) {
                        const float* xplane =
                            x.data() + (static_cast<size_t>(n) * s.c_in + c0 + ic) * s.h * s.w;
                        const float* wc = w.data() + (static_cast<size_t>(oc) * (s.c_in / group) + ic) *
                                                       s.kh * s.kw;
                        for (uint32_t kh = 0; kh < s.kh; ++kh) {
                            const int ih = static_cast<int>(oh * s.sh + kh) - static_cast<int>(s.ph);
                            if (ih < 0 || ih >= static_cast<int>(s.h)) continue;
                            for (uint32_t kw = 0; kw < s.kw; ++kw) {
                                const int iw = static_cast<int>(ow * s.sw + kw) - static_cast<int>(s.pw);
                                if (iw < 0 || iw >= static_cast<int>(s.w)) continue;
                                acc += xplane[static_cast<size_t>(ih) * s.w + iw] * wc[kh * s.kw + kw];
                            }
                        }
                    }
                    plane[static_cast<size_t>(oh) * s.w_out() + ow] = acc;
                }
            }
        }
    }
    return y;
}

// conv2d_f32_tiled.comp: one invocation owns four consecutive ow in one row.
std::vector<float> conv_tiled_emit(const Shape& s, const std::vector<float>& x,
                                   const std::vector<float>& w, const std::vector<float>& b) {
    std::vector<float> y(static_cast<size_t>(s.n) * s.c_out * s.h_out() * s.w_out());
    const uint32_t tasks = cd::tiled_invocations(s.n, s.c_out, s.h_out(), s.w_out());
    for (uint32_t idx = 0; idx < tasks; ++idx) {
        const uint32_t tiles_w = cd::tiles_w(s.w_out());
        const uint32_t tile = idx % tiles_w;
        const uint32_t rest = idx / tiles_w;
        const uint32_t oh = rest % s.h_out();
        const uint32_t rest2 = rest / s.h_out();
        const uint32_t oc = rest2 % s.c_out;
        const uint32_t n = rest2 / s.c_out;
        const uint32_t ow0 = tile * cd::kPixelsPerTile;

        float acc[4];
        const float bias = b[oc];
        for (int lane = 0; lane < 4; ++lane) acc[lane] = bias;

        const uint32_t hw_in = s.h * s.w;
        const uint32_t in_n = n * s.c_in * hw_in;
        const uint32_t w_oc = oc * s.c_in * s.kh * s.kw;
        for (uint32_t ic = 0; ic < s.c_in; ++ic) {
            const uint32_t in_c = in_n + ic * hw_in;
            const uint32_t w_c = w_oc + ic * s.kh * s.kw;
            for (uint32_t kh = 0; kh < s.kh; ++kh) {
                const int ih = static_cast<int>(oh * s.sh + kh) - static_cast<int>(s.ph);
                if (ih < 0 || ih >= static_cast<int>(s.h)) continue;
                const uint32_t in_row = in_c + static_cast<uint32_t>(ih) * s.w;
                const uint32_t w_row = w_c + kh * s.kw;
                for (uint32_t kw = 0; kw < s.kw; ++kw) {
                    const float wv = w[w_row + kw];
                    for (uint32_t lane = 0; lane < 4; ++lane) {
                        const uint32_t ow = ow0 + lane;
                        if (ow >= s.w_out()) continue;
                        const int iw = static_cast<int>(ow * s.sw + kw) - static_cast<int>(s.pw);
                        if (iw >= 0 && iw < static_cast<int>(s.w)) {
                            acc[lane] += x[in_row + static_cast<uint32_t>(iw)] * wv;
                        }
                    }
                }
            }
        }
        const uint32_t out_base = (n * s.c_out + oc) * s.h_out() * s.w_out() + oh * s.w_out() + ow0;
        for (uint32_t lane = 0; lane < 4; ++lane) {
            if (ow0 + lane < s.w_out()) y[out_base + lane] = acc[lane];
        }
    }
    return y;
}

// conv2d_depthwise_f32.comp: group == C_in == C_out, weights [C][1][KH][KW].
std::vector<float> conv_depthwise_emit(const Shape& s, const std::vector<float>& x,
                                       const std::vector<float>& w, const std::vector<float>& b) {
    std::vector<float> y(static_cast<size_t>(s.n) * s.c_out * s.h_out() * s.w_out());
    const uint32_t tasks = cd::depthwise_invocations(s.n, s.c_out, s.h_out(), s.w_out());
    const uint32_t hw_out = s.h_out() * s.w_out();
    const uint32_t chw_out = s.c_out * hw_out;
    for (uint32_t idx = 0; idx < tasks; ++idx) {
        const uint32_t n = idx / chw_out;
        const uint32_t rem = idx % chw_out;
        const uint32_t c = rem / hw_out;
        const uint32_t rem2 = rem % hw_out;
        const uint32_t oh = rem2 / s.w_out();
        const uint32_t ow = rem2 % s.w_out();

        float acc = b[c];
        const uint32_t in_base = (n * s.c_in + c) * s.h * s.w;
        const uint32_t w_base = c * s.kh * s.kw;
        for (uint32_t kh = 0; kh < s.kh; ++kh) {
            const int ih = static_cast<int>(oh * s.sh + kh) - static_cast<int>(s.ph);
            if (ih < 0 || ih >= static_cast<int>(s.h)) continue;
            const uint32_t in_row = in_base + static_cast<uint32_t>(ih) * s.w;
            const uint32_t w_row = w_base + kh * s.kw;
            for (uint32_t kw = 0; kw < s.kw; ++kw) {
                const int iw = static_cast<int>(ow * s.sw + kw) - static_cast<int>(s.pw);
                if (iw >= 0 && iw < static_cast<int>(s.w)) {
                    acc += x[in_row + static_cast<uint32_t>(iw)] * w[w_row + kw];
                }
            }
        }
        y[idx] = acc;
    }
    return y;
}

void expect_equal(const std::string& name, const std::vector<float>& a, const std::vector<float>& b) {
    bool equal = a.size() == b.size() &&
                 std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    if (!equal && a.size() == b.size()) {
        size_t bad = 0;
        while (bad < a.size() && a[bad] == b[bad]) ++bad;
        std::printf("  first mismatch at %zu: ref=%.9g emit=%.9g\n", bad,
                    static_cast<double>(a[bad]), static_cast<double>(b[bad]));
    }
    check(equal, name + " bit-identical");
}

void check_dispatch(const std::string& name, const Shape& s) {
    const uint32_t tasks = cd::tiled_invocations(s.n, s.c_out, s.h_out(), s.w_out());
    const uint32_t groups = cd::workgroups(tasks);
    check(groups * cd::kWorkgroup >= tasks,
          name + " workgroups cover every invocation");

    std::vector<int> seen(static_cast<size_t>(s.n) * s.c_out * s.h_out() * s.w_out(), 0);
    const uint32_t tiles_w = cd::tiles_w(s.w_out());
    for (uint32_t idx = 0; idx < tasks; ++idx) {
        const uint32_t tile = idx % tiles_w;
        const uint32_t rest = idx / tiles_w;
        const uint32_t oh = rest % s.h_out();
        const uint32_t rest2 = rest / s.h_out();
        const uint32_t oc = rest2 % s.c_out;
        const uint32_t n = rest2 / s.c_out;
        for (uint32_t lane = 0; lane < cd::kPixelsPerTile; ++lane) {
            const uint32_t ow = tile * cd::kPixelsPerTile + lane;
            if (ow >= s.w_out()) continue;
            const size_t at = ((static_cast<size_t>(n) * s.c_out + oc) * s.h_out() + oh) * s.w_out() + ow;
            ++seen[at];
        }
    }
    bool exactly_once = true;
    for (int v : seen) {
        if (v != 1) exactly_once = false;
    }
    check(exactly_once, name + " every output pixel owned by exactly one tile");
}

}  // namespace

int main() {
    // Depthwise, MobileNetV2-like: 3x3 stride 1 pad 1.
    {
        Shape s{2, 8, 7, 5, 8, 3, 3, 1, 1, 1, 1};
        auto x = make_tensor(static_cast<size_t>(s.n) * s.c_in * s.h * s.w, 1);
        auto w = make_tensor(static_cast<size_t>(s.c_out) * s.kh * s.kw, 2);
        auto b = make_tensor(s.c_out, 3);
        expect_equal("depthwise 3x3 s1 p1", conv_ref(s, x, w, b, s.c_in),
                     conv_depthwise_emit(s, x, w, b));
    }
    // Depthwise with stride 2 and odd width.
    {
        Shape s{1, 4, 9, 9, 4, 3, 3, 2, 2, 1, 1};
        auto x = make_tensor(static_cast<size_t>(s.n) * s.c_in * s.h * s.w, 4);
        auto w = make_tensor(static_cast<size_t>(s.c_out) * s.kh * s.kw, 5);
        auto b = make_tensor(s.c_out, 6);
        expect_equal("depthwise 3x3 s2 p1", conv_ref(s, x, w, b, s.c_in),
                     conv_depthwise_emit(s, x, w, b));
    }
    // General conv with W_out not divisible by the 4-pixel tile.
    {
        Shape s{1, 3, 8, 10, 5, 3, 3, 2, 2, 1, 1};
        auto x = make_tensor(static_cast<size_t>(s.n) * s.c_in * s.h * s.w, 7);
        auto w = make_tensor(static_cast<size_t>(s.c_out) * s.c_in * s.kh * s.kw, 8);
        auto b = make_tensor(s.c_out, 9);
        expect_equal("general 3x3 s2 p1 (W_out=5)", conv_ref(s, x, w, b, 1),
                     conv_tiled_emit(s, x, w, b));
        check_dispatch("general 3x3 s2 p1", s);
    }
    // 1x1 pointwise, the other half of MobileNet.
    {
        Shape s{1, 4, 3, 3, 6, 1, 1, 1, 1, 0, 0};
        auto x = make_tensor(static_cast<size_t>(s.n) * s.c_in * s.h * s.w, 10);
        auto w = make_tensor(static_cast<size_t>(s.c_out) * s.c_in, 11);
        auto b = make_tensor(s.c_out, 12);
        expect_equal("general 1x1", conv_ref(s, x, w, b, 1), conv_tiled_emit(s, x, w, b));
        check_dispatch("general 1x1", s);
    }
    // 112x112 depthwise like MobileNet's first block, dispatch coverage only.
    {
        Shape s{1, 32, 112, 112, 32, 3, 3, 1, 1, 1, 1};
        check_dispatch("depthwise 112x112", s);
        check(cd::workgroups(cd::depthwise_invocations(s.n, s.c_out, s.h_out(),
                                                                            s.w_out())) ==
                  (32u * 112u * 112u + 255u) / 256u,
              "depthwise 112x112 invocation count");
    }

    std::printf("%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}

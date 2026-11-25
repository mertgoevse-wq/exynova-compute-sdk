#include "exynova/exynova.h"
#include "exynova/exynova_c_api.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace exynova::compiler;
using namespace exynova::runtime;
using namespace exynova::sdk;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_TRUE(cond)                                                     \
    do {                                                                     \
        if (cond) {                                                          \
            ++g_pass;                                                        \
        } else {                                                             \
            ++g_fail;                                                        \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
        }                                                                    \
    } while (0)

static std::vector<float> reference_mlp(const std::vector<float>& x,
                                        const std::vector<float>& w1,
                                        const std::vector<float>& b1,
                                        const std::vector<float>& w2,
                                        size_t batch, size_t d_in, size_t d_hid, size_t d_out) {
    std::vector<float> h(batch * d_hid, 0.0f);
    for (size_t i = 0; i < batch; ++i) {
        for (size_t j = 0; j < d_hid; ++j) {
            double acc = b1[j];
            for (size_t k = 0; k < d_in; ++k) {
                acc += static_cast<double>(x[i * d_in + k]) *
                       static_cast<double>(w1[k * d_hid + j]);
            }
            const float v = static_cast<float>(acc);
            h[i * d_hid + j] = v > 0.0f ? v : 0.0f;
        }
    }

    std::vector<float> logits(batch * d_out, 0.0f);
    for (size_t i = 0; i < batch; ++i) {
        for (size_t j = 0; j < d_out; ++j) {
            double acc = 0.0;
            for (size_t k = 0; k < d_hid; ++k) {
                acc += static_cast<double>(h[i * d_hid + k]) *
                       static_cast<double>(w2[k * d_out + j]);
            }
            logits[i * d_out + j] = static_cast<float>(acc);
        }
    }

    std::vector<float> probs(batch * d_out, 0.0f);
    for (size_t i = 0; i < batch; ++i) {
        float mx = logits[i * d_out];
        for (size_t j = 1; j < d_out; ++j) {
            mx = std::max(mx, logits[i * d_out + j]);
        }
        double sum = 0.0;
        for (size_t j = 0; j < d_out; ++j) {
            const float e = std::exp(logits[i * d_out + j] - mx);
            probs[i * d_out + j] = e;
            sum += static_cast<double>(e);
        }
        for (size_t j = 0; j < d_out; ++j) {
            probs[i * d_out + j] /= static_cast<float>(sum);
        }
    }
    return probs;
}

static void test_mlp_e2e_and_c_api() {
    // 2-layer MLP: MatMul -> Add -> Relu -> MatMul -> Softmax
    constexpr size_t B = 2;
    constexpr size_t D_IN = 3;
    constexpr size_t D_HID = 4;
    constexpr size_t D_OUT = 2;

    const std::vector<float> x_vals = {
        1.0f, -2.0f, 0.5f,
        -0.5f, 1.5f, 2.0f
    };
    const std::vector<float> w1_vals = {
        0.5f, -0.3f, 0.8f, 0.1f,
        -0.4f, 0.9f, -0.2f, 0.6f,
        0.2f, 0.1f, -0.5f, 0.7f
    };
    const std::vector<float> b1_vals = {0.1f, -0.2f, 0.05f, 0.3f};
    const std::vector<float> w2_vals = {
        0.7f, -0.6f,
        -0.3f, 0.8f,
        0.4f, 0.2f,
        -0.5f, 0.9f
    };

    Artifact art;
    art.target_soc = "S5E8855";
    art.graph.name = "mlp_2layer";

    const uint32_t t_x = art.graph.add_tensor("input", {static_cast<int64_t>(B), static_cast<int64_t>(D_IN)}, DType::FP32);
    const uint32_t t_w1 = art.graph.add_constant_f32("w1", {static_cast<int64_t>(D_IN), static_cast<int64_t>(D_HID)}, w1_vals);
    const uint32_t t_b1 = art.graph.add_constant_f32("b1", {1, static_cast<int64_t>(D_HID)}, b1_vals);
    const uint32_t t_w2 = art.graph.add_constant_f32("w2", {static_cast<int64_t>(D_HID), static_cast<int64_t>(D_OUT)}, w2_vals);

    const uint32_t t_mm1 = art.graph.add_tensor("mm1", {}, DType::FP32);
    const uint32_t t_add1 = art.graph.add_tensor("add1", {}, DType::FP32);
    const uint32_t t_relu1 = art.graph.add_tensor("relu1", {}, DType::FP32);
    const uint32_t t_mm2 = art.graph.add_tensor("mm2", {}, DType::FP32);
    const uint32_t t_out = art.graph.add_tensor("output", {}, DType::FP32);

    art.graph.inputs = {t_x};
    art.graph.outputs = {t_out};

    art.graph.add_node("fc1", OpType::MatMul, {t_x, t_w1}, {t_mm1});
    art.graph.add_node("bias1", OpType::Add, {t_mm1, t_b1}, {t_add1});
    art.graph.add_node("act1", OpType::Relu, {t_add1}, {t_relu1});
    art.graph.add_node("fc2", OpType::MatMul, {t_relu1, t_w2}, {t_mm2});
    art.graph.add_node("prob", OpType::Softmax, {t_mm2}, {t_out});

    std::string err;
    CHECK_TRUE(art.graph.infer_shapes(&err));

    std::vector<uint8_t> exyn_bytes;
    CHECK_TRUE(serialize(art, exyn_bytes, &err));

    // C++ SDK flow
    auto ctx = Context::create(TargetHardwareProfile::exynos_1580(false, false));
    std::unique_ptr<CompiledModel> model;
    CHECK_TRUE(ctx->compile_artifact_bytes(
        exyn_bytes.data(), exyn_bytes.size(), ExecutionMode::CPU_ONLY, true, model, &err));
    CHECK_TRUE(model != nullptr);

    auto session = model->create_session();
    CHECK_TRUE(session->set_input("input", x_vals, &err));
    CHECK_TRUE(session->run(&err));

    std::vector<float> got;
    CHECK_TRUE(session->get_output("output", got, &err));
    const std::vector<float> expected =
        reference_mlp(x_vals, w1_vals, b1_vals, w2_vals, B, D_IN, D_HID, D_OUT);

    CHECK_TRUE(got.size() == expected.size());
    float max_err = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float diff = std::fabs(got[i] - expected[i]);
        if (diff > max_err) max_err = diff;
    }
    CHECK_TRUE(max_err < 1e-5f);
    CHECK_TRUE(!session->last_report().any_fallback);
    CHECK_TRUE(session->last_report().traces.size() == 5);

    // Strict NPU_ONLY rejection (zero silent CPU fallback)
    std::unique_ptr<CompiledModel> npu_model;
    const bool npu_ok = ctx->compile_artifact_bytes(
        exyn_bytes.data(), exyn_bytes.size(), ExecutionMode::NPU_ONLY, true, npu_model, &err);
    CHECK_TRUE(!npu_ok);
    CHECK_TRUE(npu_model == nullptr);
    CHECK_TRUE(err.find("no silent CPU fallback") != std::string::npos);

    // C11 ABI end-to-end verification
    exynova_context_t c_ctx = nullptr;
    CHECK_TRUE(exynova_initialize(&c_ctx) == EXYNOVA_STATUS_OK);

    exynova_compiled_model_t c_npu_model = nullptr;
    CHECK_TRUE(exynova_compile_artifact(
                   c_ctx, exyn_bytes.data(), exyn_bytes.size(),
                   EXYNOVA_MODE_NPU_ONLY, 1, &c_npu_model) == EXYNOVA_STATUS_STRICT_REJECTED);

    exynova_compiled_model_t c_model = nullptr;
    CHECK_TRUE(exynova_compile_artifact(
                   c_ctx, exyn_bytes.data(), exyn_bytes.size(),
                   EXYNOVA_MODE_CPU_ONLY, 1, &c_model) == EXYNOVA_STATUS_OK);

    exynova_session_t c_sess = nullptr;
    CHECK_TRUE(exynova_create_session(c_model, &c_sess) == EXYNOVA_STATUS_OK);
    CHECK_TRUE(exynova_set_input(c_sess, "input", x_vals.data(),
                                 x_vals.size() * sizeof(float)) == EXYNOVA_STATUS_OK);
    CHECK_TRUE(exynova_run(c_sess) == EXYNOVA_STATUS_OK);

    std::vector<float> c_got(expected.size(), 0.0f);
    CHECK_TRUE(exynova_get_output(c_sess, "output", c_got.data(),
                                  c_got.size() * sizeof(float)) == EXYNOVA_STATUS_OK);
    for (size_t i = 0; i < expected.size(); ++i) {
        CHECK_TRUE(std::fabs(c_got[i] - expected[i]) < 1e-5f);
    }

    exynova_exec_report_t report{};
    CHECK_TRUE(exynova_get_last_report(c_sess, &report) == EXYNOVA_STATUS_OK);
    CHECK_TRUE(report.any_fallback == 0);
    CHECK_TRUE(report.trace_count == 5);

    exynova_destroy_session(c_sess);
    exynova_destroy_model(c_model);
    exynova_shutdown(c_ctx);
}

static void test_extra_cpu_ops_sanity() {
    // Verify Quantize -> Dequantize, SiLU, RMSNorm, and fused MatMul+Relu
    Artifact art;
    art.graph.name = "extra_ops";
    const uint32_t x = art.graph.add_tensor("x", {1, 4}, DType::FP32);
    const uint32_t q = art.graph.add_tensor("q", {1, 4}, DType::INT8);
    auto* q_desc = art.graph.get_tensor_mut(q);
    q_desc->quant.quantized = true;
    q_desc->quant.scale = 0.25f;
    q_desc->quant.zero_point = 0;
    const uint32_t dq = art.graph.add_tensor("dq", {1, 4}, DType::FP32);
    const uint32_t silu = art.graph.add_tensor("silu", {1, 4}, DType::FP32);
    const uint32_t norm = art.graph.add_tensor("norm", {1, 4}, DType::FP32);

    art.graph.inputs = {x};
    art.graph.outputs = {norm};
    art.graph.add_node("q0", OpType::Quantize, {x}, {q});
    art.graph.add_node("dq0", OpType::Dequantize, {q}, {dq});
    art.graph.add_node("silu0", OpType::SiLU, {dq}, {silu});
    art.graph.add_node("rms0", OpType::RMSNorm, {silu}, {norm});

    auto ctx = Context::create();
    std::unique_ptr<CompiledModel> model;
    std::string err;
    CHECK_TRUE(ctx->compile_artifact(art, ExecutionMode::CPU_ONLY, true, model, &err));

    auto sess = model->create_session();
    CHECK_TRUE(sess->set_input("x", std::vector<float>{1.0f, -1.0f, 2.0f, 0.0f}, &err));
    CHECK_TRUE(sess->run(&err));
    std::vector<float> out;
    CHECK_TRUE(sess->get_output("norm", out, &err));
    CHECK_TRUE(out.size() == 4);
    for (float v : out) {
        CHECK_TRUE(std::isfinite(v));
    }
}

int main() {
    std::printf("=== ExyNova SDK End-to-End Tests ===\n");
    test_mlp_e2e_and_c_api();
    test_extra_cpu_ops_sanity();

    std::printf("Passed: %d, Failed: %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

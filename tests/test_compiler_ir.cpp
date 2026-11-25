#include "exynova/artifact.h"
#include "exynova/backend_registry.h"
#include "exynova/ir.h"
#include "exynova/partitioner.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace exynova::compiler;
using namespace exynova::runtime;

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

static void test_graph_cycle_rejection() {
    Graph g;
    g.name = "cyclic";
    const uint32_t t0 = g.add_tensor("t0", {2, 2}, DType::FP32);
    const uint32_t t1 = g.add_tensor("t1", {2, 2}, DType::FP32);
    g.inputs = {t0};
    g.outputs = {t1};
    g.add_node("n0", OpType::Relu, {t1}, {t0});
    g.add_node("n1", OpType::Relu, {t0}, {t1});

    bool has_cycle = false;
    const auto order = g.topological_order(&has_cycle);
    CHECK_TRUE(has_cycle);
    CHECK_TRUE(order.empty());

    std::string err;
    CHECK_TRUE(!g.validate(&err));
    CHECK_TRUE(err.find("cycle") != std::string::npos);
}

static void test_shape_inference_and_dce() {
    Graph g;
    g.name = "shape_and_dce";
    const uint32_t x = g.add_tensor("x", {2, 4}, DType::FP32);
    const uint32_t w = g.add_constant_f32("w", {4, 3}, std::vector<float>(12, 1.0f));
    const uint32_t y = g.add_tensor("y", {}, DType::FP32);
    const uint32_t dead_in = g.add_tensor("dead_in", {2, 4}, DType::FP32);
    const uint32_t dead_out = g.add_tensor("dead_out", {}, DType::FP32);

    g.inputs = {x};
    g.outputs = {y};
    g.add_node("mm", OpType::MatMul, {x, w}, {y});
    g.add_node("dead_relu", OpType::Relu, {dead_in}, {dead_out});

    std::string err;
    CHECK_TRUE(g.infer_shapes(&err));
    const TensorDesc* y_desc = g.get_tensor(y);
    CHECK_TRUE(y_desc != nullptr);
    CHECK_TRUE(y_desc->shape == (std::vector<int64_t>{2, 3}));
    CHECK_TRUE(g.nodes[0].estimated_flops() == 2ULL * 2ULL * 3ULL * 4ULL);

    const size_t removed = g.run_dead_code_elimination();
    CHECK_TRUE(removed == 1);
    CHECK_TRUE(g.nodes.size() == 1);
    CHECK_TRUE(g.get_tensor(dead_out) == nullptr);
}

static void test_operator_fusion_matmul_relu() {
    Graph g;
    g.name = "fusion_test";
    const uint32_t x = g.add_tensor("x", {1, 4}, DType::FP32);
    const uint32_t w = g.add_constant_f32("w", {4, 4}, std::vector<float>(16, 0.5f));
    const uint32_t mm_out = g.add_tensor("mm_out", {}, DType::FP32);
    const uint32_t y = g.add_tensor("y", {}, DType::FP32);

    g.inputs = {x};
    g.outputs = {y};
    g.add_node("mm", OpType::MatMul, {x, w}, {mm_out});
    g.add_node("relu", OpType::Relu, {mm_out}, {y});

    std::string err;
    CHECK_TRUE(g.infer_shapes(&err));
    const size_t fused = g.run_operator_fusion();
    CHECK_TRUE(fused == 1);
    CHECK_TRUE(g.nodes.size() == 1);
    CHECK_TRUE(g.nodes[0].op == OpType::MatMul);
    CHECK_TRUE(g.nodes[0].attrs.fused_activation == "Relu");
    CHECK_TRUE(g.nodes[0].outputs[0] == y);
    CHECK_TRUE(g.validate(&err));
}

static void test_memory_plan_reuse() {
    Graph g;
    g.name = "mem_plan";
    const uint32_t t0 = g.add_tensor("t0", {1, 256}, DType::FP32);
    const uint32_t t1 = g.add_tensor("t1", {1, 256}, DType::FP32);
    const uint32_t t2 = g.add_tensor("t2", {1, 256}, DType::FP32);
    const uint32_t t3 = g.add_tensor("t3", {1, 256}, DType::FP32);
    const uint32_t t4 = g.add_tensor("t4", {1, 256}, DType::FP32);

    g.inputs = {t0};
    g.outputs = {t4};
    g.add_node("r1", OpType::Relu, {t0}, {t1});
    g.add_node("r2", OpType::SiLU, {t1}, {t2});
    g.add_node("r3", OpType::Relu, {t2}, {t3});
    g.add_node("r4", OpType::Softmax, {t3}, {t4});

    const MemoryPlan plan = g.compute_memory_plan();
    CHECK_TRUE(plan.total_unshared_bytes == 5 * 256 * sizeof(float));
    CHECK_TRUE(plan.buffer_reuse_count >= 2);
    CHECK_TRUE(plan.peak_bytes < plan.total_unshared_bytes);
}

static void test_partitioner_strict_and_heterogeneous() {
    Graph g;
    g.name = "hetero";
    const uint32_t x = g.add_tensor("x", {1, 16}, DType::FP32);
    const uint32_t w = g.add_constant_f32("w", {16, 16}, std::vector<float>(256, 0.1f));
    const uint32_t h1 = g.add_tensor("h1", {1, 16}, DType::FP32);
    const uint32_t h2 = g.add_tensor("h2", {1, 16}, DType::FP32);
    const uint32_t q_h2 = g.add_tensor("q_h2", {1, 16}, DType::INT8);
    const uint32_t q_w = g.add_tensor("q_w", {16, 16}, DType::INT8, Layout::NC, true,
                                      std::vector<uint8_t>(256, 1));
    const uint32_t q_out = g.add_tensor("q_out", {1, 16}, DType::INT8);

    g.inputs = {x};
    g.outputs = {q_out};
    g.add_node("small_relu", OpType::Relu, {x}, {h1});
    g.add_node("heavy_mm", OpType::MatMul, {h1, w}, {h2});
    g.add_node("q_act", OpType::Quantize, {h2}, {q_h2});
    g.add_node("npu_qmm", OpType::MatMul, {q_h2, q_w}, {q_out});

    // Strict rejection when GPU/NPU are not execution-ready
    const TargetHardwareProfile host_only = TargetHardwareProfile::exynos_1580(false, false);
    const ExecutionPlan strict_gpu =
        Partitioner::partition(g, host_only, ExecutionMode::GPU_ONLY, true);
    CHECK_TRUE(!strict_gpu.ok());
    CHECK_TRUE(strict_gpu.segments.empty());

    const ExecutionPlan strict_npu =
        Partitioner::partition(g, host_only, ExecutionMode::NPU_ONLY, true);
    CHECK_TRUE(!strict_npu.ok());
    CHECK_TRUE(strict_npu.segments.empty());

    // AUTO/HYBRID with NPU & GPU ready routes across CPU, GPU, NPU
    const TargetHardwareProfile full_a56 = TargetHardwareProfile::exynos_1580(true, true);
    const ExecutionPlan hybrid =
        Partitioner::partition(g, full_a56, ExecutionMode::HYBRID, false);
    CHECK_TRUE(hybrid.ok());
    CHECK_TRUE(hybrid.segments.size() == 3);
    CHECK_TRUE(hybrid.segments[0].backend == BackendKind::CPU_REFERENCE);
    CHECK_TRUE(!hybrid.segments[0].is_fallback);
    CHECK_TRUE(hybrid.segments[1].backend == BackendKind::GPU_VULKAN);
    CHECK_TRUE(!hybrid.segments[1].is_fallback);
    CHECK_TRUE(hybrid.segments[2].backend == BackendKind::NPU_ENN);
    CHECK_TRUE(!hybrid.segments[2].is_fallback);
}

static void test_artifact_roundtrip_and_crc32() {
    Artifact art;
    art.target_soc = "S5E8855";
    art.flags = 0x1234u;
    art.graph.name = "roundtrip";
    const uint32_t x = art.graph.add_tensor("x", {1, 4}, DType::FP32);
    const uint32_t y = art.graph.add_tensor("y", {1, 4}, DType::FP32);
    art.graph.inputs = {x};
    art.graph.outputs = {y};
    art.graph.add_node("silu0", OpType::SiLU, {x}, {y});
    art.plan = Partitioner::partition(
        art.graph, TargetHardwareProfile::exynos_1580(false, false),
        ExecutionMode::CPU_ONLY, true);
    art.blobs.push_back(EmbeddedBlob{"spv_meta", {0x03, 0x02, 0x23, 0x07}});

    std::vector<uint8_t> bytes;
    std::string err;
    CHECK_TRUE(serialize(art, bytes, &err));
    CHECK_TRUE(bytes.size() > sizeof(ExynHeader));

    Artifact decoded;
    CHECK_TRUE(deserialize(bytes.data(), bytes.size(), decoded, &err));
    CHECK_TRUE(decoded.target_soc == "S5E8855");
    CHECK_TRUE(decoded.flags == 0x1234u);
    CHECK_TRUE(decoded.graph.name == "roundtrip");
    CHECK_TRUE(decoded.graph.nodes.size() == 1);
    CHECK_TRUE(decoded.blobs.size() == 1);
    CHECK_TRUE(decoded.blobs[0].tag == "spv_meta");

    // Corrupt a payload byte -> must fail CRC32
    std::vector<uint8_t> corrupt = bytes;
    corrupt.back() ^= 0xFFu;
    Artifact bad_art;
    CHECK_TRUE(!deserialize(corrupt.data(), corrupt.size(), bad_art, &err));
    CHECK_TRUE(err.find("CRC32") != std::string::npos);

    // Truncated -> must fail
    CHECK_TRUE(!deserialize(bytes.data(), bytes.size() - 3, bad_art, &err));

    // Bad magic -> must fail
    std::vector<uint8_t> bad_magic = bytes;
    bad_magic[0] = 'X';
    CHECK_TRUE(!deserialize(bad_magic.data(), bad_magic.size(), bad_art, &err));
}

int main() {
    std::printf("=== ExyNova Compiler IR & Partitioner Tests ===\n");
    test_graph_cycle_rejection();
    test_shape_inference_and_dce();
    test_operator_fusion_matmul_relu();
    test_memory_plan_reuse();
    test_partitioner_strict_and_heterogeneous();
    test_artifact_roundtrip_and_crc32();

    std::printf("Passed: %d, Failed: %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

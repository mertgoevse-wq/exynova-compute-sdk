// Licensed under the Apache License, Version 2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace exynova {
namespace onnx {

// Execution units wired into the graph executor.
enum class Mode : int32_t {
    Scalar = 0,  // one thread, scalar kernels (honest baseline)
    Cpu = 1,     // NEON + all big cores
    Gpu = 2,     // Vulkan compute kernels (Xclipse 540)
    Hybrid = 3,  // batch split across CPU and GPU, both busy
};

struct RunOptions {
    Mode mode = Mode::Cpu;
    uint32_t threads = 0;  // 0 = hardware_concurrency(), capped at 8
};

struct OpStat {
    std::string op;
    std::string output;
    double ms = 0.0;
    bool on_gpu = false;
};

struct RunResult {
    bool ok = false;
    std::string error;
    std::vector<float> output;
    std::vector<uint32_t> output_shape;
    uint64_t output_fnv1a = 0;
    double total_ms = 0.0;
    double gpu_ms = 0.0;
    double cpu_ms = 0.0;
    uint32_t nodes_gpu = 0;
    uint32_t nodes_cpu = 0;
    uint32_t batch = 1;
    std::vector<OpStat> ops;
    std::vector<std::string> fallbacks;
};

// Op ids mirrored by compiler/exynova_compile/device_plan.py.
enum OpCode : int32_t {
    kOpConv = 1,
    kOpAdd = 2,
    kOpRelu = 3,
    kOpMaxPool = 4,
    kOpReshape = 5,
    kOpMatMul = 6,
    kOpGemm = 7,
    kOpSoftmax = 8,
    kOpBatchNorm = 9,
    kOpGlobalAveragePool = 10,
    kOpAveragePool = 11,
    kOpClip = 12,
    kOpFlatten = 13,
    kOpIdentity = 14,
    kOpMul = 15,
    kOpSub = 16,
    kOpDiv = 17,
    kOpSigmoid = 18,
    kOpTanh = 19,
    kOpTranspose = 20,
    kOpConcat = 21,
};

enum AttrKey : int32_t {
    kAttrPads = 1,
    kAttrStrides = 2,
    kAttrDilations = 3,
    kAttrGroup = 4,
    kAttrKernelShape = 5,
    kAttrAxis = 6,
    kAttrAlpha = 7,
    kAttrBeta = 8,
    kAttrTransA = 9,
    kAttrTransB = 10,
    kAttrShape = 11,
    kAttrMin = 12,
    kAttrMax = 13,
    kAttrCeilMode = 14,
    kAttrCountIncludePad = 15,
    kAttrEpsilon = 16,
    kAttrPerm = 17,
};

struct TensorInfo {
    std::string name;
    std::vector<uint32_t> dims;
    uint32_t dtype = 0;  // 0 = float32
    uint64_t data_len = 0;
    uint64_t data_offset = 0;
    const float* data = nullptr;

    size_t count() const;
};

struct NodeInfo {
    int32_t op = 0;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<std::pair<int32_t, std::vector<float>>> attrs;

    const std::vector<float>* attr(int32_t key) const;
    float attr_or(int32_t key, size_t index, float fallback) const;
};

class Plan {
public:
    Plan();
    ~Plan();
    Plan(Plan&&) noexcept;
    Plan& operator=(Plan&&) noexcept;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;

    // Returns false and fills `error` when the file is not a valid .exyndev v1.
    bool load(const std::string& path, std::string* error);
    bool load_bytes(std::vector<uint8_t> bytes, std::string* error);

    bool loaded() const;
    const std::string& source_path() const;
    const std::string& source_sha256() const;
    const std::vector<TensorInfo>& tensors() const;   // stable order as stored
    const std::vector<NodeInfo>& nodes() const;
    const std::vector<std::string>& inputs() const;
    const std::vector<std::string>& outputs() const;
    uint32_t batch() const;
    uint64_t weight_bytes() const;
    size_t activation_bytes() const;
    const std::string& error() const;
    std::string ops_summary() const;

private:
    struct Impl;
    Impl* impl_;
};

// Runs the plan on one input tensor (NCHW, float32, plan's input shape).
RunResult run_plan(const Plan& plan, const std::vector<float>& input, const RunOptions& options);

// True when this build can dispatch Vulkan compute on the current device.
bool gpu_available(std::string* reason);

std::string mode_name(Mode mode);

}  // namespace onnx
}  // namespace exynova

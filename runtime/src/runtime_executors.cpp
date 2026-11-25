#include "exynova/runtime_executors.h"

#include <cstring>
#include <vector>

namespace exynova {
namespace runtime {
namespace {

class VulkanSdkExecutor final : public sdk::BackendExecutor {
public:
    VulkanSdkExecutor(std::shared_ptr<gpu::VulkanComputeBackend> vk,
                      CapabilityStatus status)
        : vk_(std::move(vk)), status_(status) {}

    BackendKind kind() const override { return BackendKind::GPU_VULKAN; }

    BackendInfo info() const override {
        BackendInfo bi;
        bi.kind = BackendKind::GPU_VULKAN;
        bi.name = "gpu_vulkan";
        bi.status = status_;
        if (vk_ && vk_->is_initialized()) {
            bi.device_name = vk_->device_caps().device_name;
            bi.details = vk_->device_caps().driver_info;
        } else {
            bi.details = "Vulkan compute not initialized";
        }
        return bi;
    }

    bool supports_op(const compiler::Node& node,
                     const compiler::Graph& graph) const override {
        if (!vk_ || !vk_->is_initialized()) return false;
        if (!node.attrs.fused_activation.empty()) return false;
        for (uint32_t id : node.inputs) {
            const auto* td = graph.get_tensor(id);
            if (!td || td->dtype != compiler::DType::FP32) return false;
        }
        for (uint32_t id : node.outputs) {
            const auto* td = graph.get_tensor(id);
            if (!td || td->dtype != compiler::DType::FP32) return false;
        }
        switch (node.op) {
        case compiler::OpType::Add:
        case compiler::OpType::Mul: {
            if (node.inputs.size() != 2) return false;
            const auto* t0 = graph.get_tensor(node.inputs[0]);
            const auto* t1 = graph.get_tensor(node.inputs[1]);
            return t0 && t1 && t0->shape == t1->shape;
        }
        case compiler::OpType::Relu:
        case compiler::OpType::SiLU:
            return node.inputs.size() == 1;
        case compiler::OpType::Softmax: {
            if (node.inputs.size() != 1) return false;
            const auto* t0 = graph.get_tensor(node.inputs[0]);
            return t0 && t0->shape.size() == 2;
        }
        case compiler::OpType::MatMul: {
            if (node.inputs.size() != 2) return false;
            const auto* t0 = graph.get_tensor(node.inputs[0]);
            const auto* t1 = graph.get_tensor(node.inputs[1]);
            return t0 && t1 && t0->shape.size() == 2 && t1->shape.size() == 2;
        }
        default:
            return false;
        }
    }

    bool execute_node(const compiler::Node& node,
                      const compiler::Graph& graph,
                      const std::vector<const void*>& inputs,
                      const std::vector<void*>& outputs,
                      std::string* err) override {
        if (!vk_ || !vk_->is_initialized()) {
            if (err) *err = "Vulkan backend not initialized";
            return false;
        }
        const auto* out_desc = graph.get_tensor(node.outputs[0]);
        if (!out_desc) {
            if (err) *err = "Missing output tensor desc";
            return false;
        }
        const size_t n = static_cast<size_t>(out_desc->element_count());
        switch (node.op) {
        case compiler::OpType::Add:
            return vk_->add(static_cast<const float*>(inputs[0]),
                            static_cast<const float*>(inputs[1]),
                            static_cast<float*>(outputs[0]), n, nullptr, err);
        case compiler::OpType::Mul:
            return vk_->mul(static_cast<const float*>(inputs[0]),
                            static_cast<const float*>(inputs[1]),
                            static_cast<float*>(outputs[0]), n, nullptr, err);
        case compiler::OpType::Relu:
            return vk_->relu(static_cast<const float*>(inputs[0]),
                             static_cast<float*>(outputs[0]), n, nullptr, err);
        case compiler::OpType::SiLU:
            return vk_->silu(static_cast<const float*>(inputs[0]),
                             static_cast<float*>(outputs[0]), n, nullptr, err);
        case compiler::OpType::Softmax: {
            const auto* in_desc = graph.get_tensor(node.inputs[0]);
            return in_desc && vk_->softmax(static_cast<const float*>(inputs[0]),
                                static_cast<float*>(outputs[0]),
                                static_cast<uint32_t>(in_desc->shape[0]),
                                static_cast<uint32_t>(in_desc->shape[1]),
                                nullptr, err);
        }
        case compiler::OpType::MatMul: {
            const auto* a_desc = graph.get_tensor(node.inputs[0]);
            const auto* b_desc = graph.get_tensor(node.inputs[1]);
            return a_desc && b_desc && vk_->matmul(static_cast<const float*>(inputs[0]),
                               static_cast<const float*>(inputs[1]),
                               static_cast<float*>(outputs[0]),
                               static_cast<uint32_t>(a_desc->shape[0]),
                               static_cast<uint32_t>(b_desc->shape[1]),
                               static_cast<uint32_t>(a_desc->shape[1]),
                               nullptr, err);
        }
        default:
            if (err) *err = "Unsupported Vulkan op";
            return false;
        }
    }

private:
    std::shared_ptr<gpu::VulkanComputeBackend> vk_;
    CapabilityStatus status_;
};

class EnnSdkExecutor final : public sdk::BackendExecutor {
public:
    EnnSdkExecutor(std::shared_ptr<npu::EnnNpuBackend> enn,
                   const npu::EnnProbeReport& probe)
        : enn_(std::move(enn)), probe_(probe) {}

    BackendKind kind() const override { return BackendKind::NPU_ENN; }

    BackendInfo info() const override {
        BackendInfo bi;
        bi.kind = BackendKind::NPU_ENN;
        bi.name = "npu_enn";
        bi.status = probe_.status;
        bi.device_name = probe_.vertex10_exists ? "/dev/vertex10 (S5E8855 ENN)" : "ENN";
        bi.details = probe_.enn_version.empty()
            ? probe_.error_msg
            : (probe_.enn_version + (probe_.error_msg.empty() ? "" : (" | " + probe_.error_msg)));
        return bi;
    }

    bool supports_op(const compiler::Node& node,
                     const compiler::Graph&) const override {
        return is_capability_ready(probe_.status) &&
               node.op == compiler::OpType::EnnPrecompiled &&
               !node.attrs.enn_model_path.empty();
    }

    bool execute_node(const compiler::Node& node,
                      const compiler::Graph&,
                      const std::vector<const void*>&,
                      const std::vector<void*>&,
                      std::string* err) override {
        if (!enn_ || !enn_->is_initialized()) {
            if (err) *err = "ENN backend not initialized: " + probe_.error_msg;
            return false;
        }
        auto rep = enn_->inspect_and_run_model(node.attrs.enn_model_path, true,
                                               node.attrs.enn_preset_id);
        if (!rep.executed) {
            if (err) *err = rep.error_msg;
            return false;
        }
        return true;
    }

private:
    std::shared_ptr<npu::EnnNpuBackend> enn_;
    npu::EnnProbeReport probe_;
};

} // namespace

std::unique_ptr<sdk::Context> create_runtime_context(RuntimeEnvironment& out_env,
                                                     bool verify_gpu_smoke) {
    out_env.vulkan = std::make_shared<gpu::VulkanComputeBackend>();
    out_env.enn = std::make_shared<npu::EnnNpuBackend>();

    CapabilityStatus gpu_status = CapabilityStatus::UNSUPPORTED;
    std::string vk_err;
    if (out_env.vulkan->initialize(&vk_err)) {
        out_env.gpu_caps = out_env.vulkan->device_caps();
        gpu_status = CapabilityStatus::INITIALIZED;
        if (verify_gpu_smoke) {
            const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            const float b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
            float out[4] = {};
            if (out_env.vulkan->add(a, b, out, 4, nullptr, &vk_err) &&
                out[0] == 11.0f && out[3] == 44.0f) {
                gpu_status = CapabilityStatus::EXECUTION_VERIFIED;
                out_env.gpu_execution_verified = true;
            }
        }
    }

    out_env.enn_probe = out_env.enn->probe_and_initialize(false);
    out_env.nnapi_probe = npu::probe_nnapi();
    out_env.npu_execution_verified =
        (out_env.enn_probe.status == CapabilityStatus::EXECUTION_VERIFIED);

    auto profile = compiler::TargetHardwareProfile::exynos_1580(
        out_env.npu_execution_verified,
        out_env.gpu_execution_verified);
    auto ctx = sdk::Context::create(profile);
    ctx->register_executor(std::make_shared<VulkanSdkExecutor>(out_env.vulkan, gpu_status));
    ctx->register_executor(std::make_shared<EnnSdkExecutor>(out_env.enn, out_env.enn_probe));
    return ctx;
}

} // namespace runtime
} // namespace exynova

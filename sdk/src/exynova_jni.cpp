#ifdef EXYNOVA_BUILD_JNI

#include "exynova/artifact.h"
#include "exynova/backend_registry.h"
#include "exynova/enn_backend.h"
#include "exynova/exynova.h"
#include "exynova/exynova_c_api.h"
#include "exynova/gpu_probe.h"
#include "exynova/ir.h"
#include "exynova/partitioner.h"
#include "exynova/runtime_executors.h"

#include <jni.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::mutex g_jni_mutex;
exynova_context_t g_jni_ctx = nullptr;

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:   out.push_back(c); break;
        }
    }
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeInitialize(JNIEnv* /*env*/, jclass /*clazz*/) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    if (g_jni_ctx != nullptr) {
        return static_cast<jint>(EXYNOVA_STATUS_OK);
    }
    return static_cast<jint>(exynova_initialize(&g_jni_ctx));
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeListBackendsJson(JNIEnv* env, jclass /*clazz*/) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    if (g_jni_ctx == nullptr && exynova_initialize(&g_jni_ctx) != EXYNOVA_STATUS_OK) {
        return env->NewStringUTF("[]");
    }
    uint32_t count = 0;
    if (exynova_list_backends(g_jni_ctx, nullptr, 0, &count) != EXYNOVA_STATUS_OK || count == 0) {
        return env->NewStringUTF("[]");
    }
    std::vector<exynova_backend_info_t> infos(count);
    uint32_t actual = 0;
    if (exynova_list_backends(g_jni_ctx, infos.data(), count, &actual) != EXYNOVA_STATUS_OK) {
        return env->NewStringUTF("[]");
    }
    std::ostringstream oss;
    oss << "[";
    for (uint32_t i = 0; i < actual; ++i) {
        if (i > 0) oss << ",";
        const auto kind = static_cast<exynova::runtime::BackendKind>(infos[i].kind);
        const auto status = static_cast<exynova::runtime::CapabilityStatus>(infos[i].status);
        oss << "{\"kind\":\"" << exynova::runtime::to_string(kind) << "\","
            << "\"status\":\"" << exynova::runtime::to_string(status) << "\","
            << "\"name\":\"" << json_escape(infos[i].name) << "\","
            << "\"device_name\":\"" << json_escape(infos[i].device_name) << "\","
            << "\"details\":\"" << json_escape(infos[i].details) << "\"}";
    }
    oss << "]";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeVersion(JNIEnv* env, jclass /*clazz*/) {
    return env->NewStringUTF(exynova_version_string());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeProbeAllJson(JNIEnv* env, jclass /*clazz*/) {
    exynova::runtime::RuntimeEnvironment r_env;
    auto ctx = exynova::runtime::create_runtime_context(r_env, true);
    auto backends = ctx->list_backends();
    auto ocl = exynova::gpu::probe_opencl();

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{"
        << "\"sdk_version\":\"" << json_escape(exynova_version_string()) << "\","
        << "\"gpu_verified\":" << (r_env.gpu_execution_verified ? "true" : "false") << ","
        << "\"npu_verified\":" << (r_env.npu_execution_verified ? "true" : "false") << ","
        << "\"vulkan\":{"
        << "\"device\":\"" << json_escape(r_env.gpu_caps.device_name) << "\","
        << "\"driver_info\":\"" << json_escape(r_env.gpu_caps.driver_info) << "\","
        << "\"subgroup_size\":" << r_env.gpu_caps.subgroup_size << ","
        << "\"shared_mem_bytes\":" << r_env.gpu_caps.max_shared_memory_size << ","
        << "\"max_invocations\":" << r_env.gpu_caps.max_workgroup_invocations << ","
        << "\"device_mem_mb\":" << (r_env.gpu_caps.device_local_memory_bytes / (1024.0 * 1024.0)) << ","
        << "\"extensions\":" << r_env.gpu_caps.extensions.size()
        << "},"
        << "\"opencl\":{"
        << "\"loaded\":" << (ocl.library_loaded ? "true" : "false") << ","
        << "\"path\":\"" << json_escape(ocl.library_path) << "\","
        << "\"platforms\":" << ocl.platform_count << ","
        << "\"gpus\":" << ocl.gpu_device_count << ","
        << "\"platform_name\":\"" << json_escape(ocl.platform_name) << "\","
        << "\"device_name\":\"" << json_escape(ocl.device_name) << "\","
        << "\"driver_version\":\"" << json_escape(ocl.driver_version) << "\","
        << "\"error\":\"" << json_escape(ocl.error_msg) << "\""
        << "},"
        << "\"nnapi\":{"
        << "\"loaded\":" << (r_env.nnapi_probe.library_loaded ? "true" : "false") << ","
        << "\"device_count\":" << r_env.nnapi_probe.devices.size() << ","
        << "\"first_device\":\"" << json_escape(r_env.nnapi_probe.devices.empty() ? "" : r_env.nnapi_probe.devices[0].name) << "\""
        << "},"
        << "\"enn\":{"
        << "\"vertex10_exists\":" << (r_env.enn_probe.vertex10_exists ? "true" : "false") << ","
        << "\"vertex10_rw\":" << (r_env.enn_probe.vertex10_rw ? "true" : "false") << ","
        << "\"loaded\":" << (r_env.enn_probe.library_loaded ? "true" : "false") << ","
        << "\"symbols_resolved\":" << (r_env.enn_probe.symbols_resolved ? "true" : "false") << ","
        << "\"initialized\":" << (r_env.enn_probe.initialized ? "true" : "false") << ","
        << "\"version\":\"" << json_escape(r_env.enn_probe.enn_version) << "\","
        << "\"init_code\":" << r_env.enn_probe.init_ret_code << ","
        << "\"status\":\"" << exynova::to_string(r_env.enn_probe.status) << "\","
        << "\"error\":\"" << json_escape(r_env.enn_probe.error_msg) << "\""
        << "},"
        << "\"backends\":[";
    for (size_t i = 0; i < backends.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"kind\":\"" << exynova::to_string(backends[i].kind) << "\","
            << "\"status\":\"" << exynova::to_string(backends[i].status) << "\","
            << "\"device\":\"" << json_escape(backends[i].device_name) << "\","
            << "\"details\":\"" << json_escape(backends[i].details) << "\"}";
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunGpuBenchJson(JNIEnv* env, jclass /*clazz*/,
                                                        jint dim_in, jint iters_in) {
    const uint32_t dim = (dim_in > 0 && dim_in <= 512) ? static_cast<uint32_t>(dim_in) : 256u;
    const int iters = (iters_in > 0 && iters_in <= 50) ? static_cast<int>(iters_in) : 10;

    exynova::gpu::VulkanComputeBackend vk;
    std::string err;
    if (!vk.initialize(&err)) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }

    const size_t n = static_cast<size_t>(dim) * dim;
    std::vector<float> a(n), b(n), c_cpu(n), c_gpu(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>((i % 17) - 8) * 0.05f;
        b[i] = static_cast<float>((i % 13) - 6) * 0.05f;
    }

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < dim; ++k) {
                acc += a[i * dim + k] * b[k * dim + j];
            }
            c_cpu[i * dim + j] = acc;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    // Warmup + timed GPU runs
    if (!vk.matmul(a.data(), b.data(), c_gpu.data(), dim, dim, dim, nullptr, &err)) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }

    std::vector<double> gpu_times;
    for (int it = 0; it < iters; ++it) {
        double us = 0.0;
        if (!vk.matmul(a.data(), b.data(), c_gpu.data(), dim, dim, dim, &us, &err)) {
            std::ostringstream o;
            o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
            return env->NewStringUTF(o.str().c_str());
        }
        gpu_times.push_back(us);
    }
    std::sort(gpu_times.begin(), gpu_times.end());
    const double gpu_p50_us = gpu_times[gpu_times.size() / 2];
    const double gpu_p95_us = gpu_times[(gpu_times.size() * 95) / 100];
    const double flops = 2.0 * dim * dim * dim;

    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_err = std::max(max_err, static_cast<double>(std::fabs(c_cpu[i] - c_gpu[i])));
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":true,\"dim\":" << dim << ",\"iters\":" << iters
        << ",\"device\":\"" << json_escape(vk.device_caps().device_name) << "\""
        << ",\"cpu_us\":" << cpu_us
        << ",\"cpu_gflops\":" << (flops / (cpu_us * 1e3))
        << ",\"gpu_p50_us\":" << gpu_p50_us
        << ",\"gpu_p95_us\":" << gpu_p95_us
        << ",\"gpu_gflops\":" << (flops / (gpu_p50_us * 1e3))
        << ",\"speedup\":" << (cpu_us / gpu_p50_us)
        << ",\"max_abs_err\":" << std::scientific << max_err << "}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunNpuTestJson(JNIEnv* env, jclass /*clazz*/,
                                                        jstring nnc_path_j) {
    const char* raw_path = nnc_path_j ? env->GetStringUTFChars(nnc_path_j, nullptr) : nullptr;
    std::string nnc_path = raw_path ? raw_path : "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    if (raw_path) env->ReleaseStringUTFChars(nnc_path_j, raw_path);

    exynova::npu::EnnNpuBackend enn;
    auto probe = enn.probe_and_initialize(false);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"initialized\":" << (probe.initialized ? "true" : "false")
        << ",\"version\":\"" << json_escape(probe.enn_version) << "\""
        << ",\"meta_302\":\"" << json_escape(probe.meta_version_302) << "\""
        << ",\"init_code\":" << probe.init_ret_code
        << ",\"probe_status\":\"" << exynova::to_string(probe.status) << "\""
        << ",\"probe_error\":\"" << json_escape(probe.error_msg) << "\"";

    if (probe.initialized) {
        auto run = enn.inspect_and_run_model(nnc_path, true, 0);
        oss << ",\"model\":\"" << json_escape(nnc_path) << "\""
            << ",\"opened\":" << (run.opened ? "true" : "false")
            << ",\"buffers_allocated\":" << (run.buffers_allocated ? "true" : "false")
            << ",\"executed\":" << (run.executed ? "true" : "false")
            << ",\"open_ms\":" << run.open_ms
            << ",\"exec_ms\":" << run.exec_ms
            << ",\"in_count\":" << run.inputs.size()
            << ",\"out_count\":" << run.outputs.size()
            << ",\"ret_code\":" << run.last_ret_code
            << ",\"ret_name\":\"" << json_escape(run.last_ret_name) << "\""
            << ",\"out_nonzero\":" << (run.first_output_nonzero ? "true" : "false")
            << ",\"out_fnv1a\":\"" << std::hex << run.first_output_fnv1a << std::dec << "\""
            << ",\"run_error\":\"" << json_escape(run.error_msg) << "\"";
    }
    oss << "}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunCompilerDemoJson(JNIEnv* env, jclass /*clazz*/) {
    using namespace exynova::compiler;
    exynova::runtime::RuntimeEnvironment r_env;
    auto ctx = exynova::runtime::create_runtime_context(r_env, true);

    Graph g;
    g.name = "a56_hybrid_mlp";
    constexpr uint32_t D = 64;
    uint32_t x = g.add_tensor("x", {1, D}, DType::FP32, Layout::NC);
    uint32_t w1 = g.add_constant_f32("w1", {D, D}, std::vector<float>(D * D, 0.01f));
    uint32_t b1 = g.add_constant_f32("b1", {1, D}, std::vector<float>(D, 0.1f));
    uint32_t w2 = g.add_constant_f32("w2", {D, D}, std::vector<float>(D * D, 0.02f));
    uint32_t mm1 = g.add_tensor("mm1", {1, D}, DType::FP32, Layout::NC);
    uint32_t add1 = g.add_tensor("add1", {1, D}, DType::FP32, Layout::NC);
    uint32_t act1 = g.add_tensor("act1", {1, D}, DType::FP32, Layout::NC);
    uint32_t out = g.add_tensor("out", {1, D}, DType::FP32, Layout::NC);

    g.add_node("matmul_1", OpType::MatMul, {x, w1}, {mm1});
    g.add_node("bias_1", OpType::Add, {mm1, b1}, {add1});
    g.add_node("relu_1", OpType::Relu, {add1}, {act1});
    g.add_node("matmul_2", OpType::MatMul, {act1, w2}, {out});
    g.inputs = {x};
    g.outputs = {out};

    std::string err;
    g.validate(&err);
    g.infer_shapes(&err);
    g.run_dead_code_elimination();
    g.run_operator_fusion();

    Artifact art;
    art.graph = g;
    std::unique_ptr<exynova::sdk::CompiledModel> model;
    if (!ctx->compile_artifact(art, exynova::ExecutionMode::AUTO, false, model, &err)) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }
    auto session = model->create_session();
    std::vector<float> input(D, 1.0f);
    if (!session->set_input("x", input, &err) || !session->run(&err)) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }
    const auto& rep = session->last_report();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{\"ok\":true,\"total_us\":" << rep.total_us
        << ",\"any_fallback\":" << (rep.any_fallback ? "true" : "false")
        << ",\"traces\":[";
    for (size_t i = 0; i < rep.traces.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"node\":\"" << json_escape(rep.traces[i].node_name) << "\","
            << "\"actual\":\"" << exynova::to_string(rep.traces[i].actual) << "\","
            << "\"us\":" << rep.traces[i].duration_us << "}";
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

} // extern "C"

#endif // EXYNOVA_BUILD_JNI

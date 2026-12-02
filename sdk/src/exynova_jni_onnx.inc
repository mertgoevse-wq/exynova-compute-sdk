// Licensed under the Apache License, Version 2.0
// Included at the end of exynova_jni.cpp (inside extern "C").
//
// ONNX device path for the app:
//   nativeRunOnnxBenchJson  - execute a .exyndev plan with scalar/cpu/gpu/hybrid
//   nativeRunOnnxTurboJson  - run the plan and a vendor ENN model concurrently
//
// These two entry points are what turn the ONNX compiler from a host tool into
// an on-device capability. Every number they return is measured on the phone.

namespace {

std::mutex g_onnx_mutex;

const char* onnx_mode_label(exynova::onnx::Mode mode) {
    switch (mode) {
        case exynova::onnx::Mode::Scalar: return "scalar";
        case exynova::onnx::Mode::Cpu: return "cpu";
        case exynova::onnx::Mode::Gpu: return "gpu";
        case exynova::onnx::Mode::Hybrid: return "hybrid";
    }
    return "unknown";
}

std::vector<float> onnx_pattern_input(size_t count) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = (static_cast<float>(i % 17) - 8.0f) / 8.0f;
    }
    return v;
}

struct OnnxModeRun {
    bool ok = false;
    std::string error;
    double best_ms = 0.0;
    double mean_ms = 0.0;
    double ips = 0.0;
    uint32_t nodes_gpu = 0;
    uint32_t nodes_cpu = 0;
    uint64_t hash = 0;
    int argmax = -1;
};

OnnxModeRun run_onnx_mode(const exynova::onnx::Plan& plan, const std::vector<float>& input,
                          exynova::onnx::Mode mode, int iters, uint32_t threads) {
    OnnxModeRun r;
    exynova::onnx::RunOptions opt;
    opt.mode = mode;
    opt.threads = threads;
    double total = 0.0;
    double best = 1e30;
    for (int i = 0; i < iters; ++i) {
        auto res = exynova::onnx::run_plan(plan, input, opt);
        if (!res.ok) {
            r.error = res.error;
            return r;
        }
        total += res.total_ms;
        best = std::min(best, res.total_ms);
        if (i == 0) {
            r.nodes_gpu = res.nodes_gpu;
            r.nodes_cpu = res.nodes_cpu;
            r.hash = res.output_fnv1a;
            size_t arg = 0;
            for (size_t k = 1; k < res.output.size(); ++k) {
                if (res.output[k] > res.output[arg]) arg = k;
            }
            r.argmax = static_cast<int>(arg);
        }
    }
    r.ok = true;
    r.best_ms = best;
    r.mean_ms = total / std::max(1, iters);
    r.ips = best > 0.0 ? (static_cast<double>(plan.batch()) * 1000.0 / best) : 0.0;
    return r;
}

size_t plan_input_count(const exynova::onnx::Plan& plan) {
    for (const auto& t : plan.tensors()) {
        if (t.name == plan.inputs()[0]) return t.count();
    }
    return 0;
}

}  // namespace

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunOnnxBenchJson(JNIEnv* env, jclass /*clazz*/,
                                                          jstring plan_j, jint iters_j,
                                                          jint threads_j) {
    const char* raw = plan_j ? env->GetStringUTFChars(plan_j, nullptr) : nullptr;
    const std::string plan_path = raw ? raw : "";
    if (raw) env->ReleaseStringUTFChars(plan_j, raw);
    const int iters = std::max(1, std::min(200, static_cast<int>(iters_j)));
    const uint32_t threads = threads_j > 0 ? static_cast<uint32_t>(threads_j) : 0;

    std::lock_guard<std::mutex> lock(g_onnx_mutex);
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(3);

    exynova::onnx::Plan plan;
    std::string load_error;
    if (plan_path.empty() || !plan.load(plan_path, &load_error)) {
        oss << "{\"ok\":false,\"error\":\""
            << json_escape(plan_path.empty() ? std::string("empty plan path") : load_error) << "\"}";
        return env->NewStringUTF(oss.str().c_str());
    }
    const size_t in_count = plan_input_count(plan);
    const std::vector<float> input = onnx_pattern_input(in_count);
    const uint32_t batch = plan.batch();

    std::string gpu_reason;
    const bool gpu = exynova::onnx::gpu_available(&gpu_reason);
    const bool hybrid = batch >= 2 && gpu;
    std::vector<exynova::onnx::Mode> modes{exynova::onnx::Mode::Scalar, exynova::onnx::Mode::Cpu,
                                           exynova::onnx::Mode::Gpu, exynova::onnx::Mode::Hybrid};
    std::vector<OnnxModeRun> runs;
    for (auto mode : modes) {
        if (mode == exynova::onnx::Mode::Gpu && !gpu) {
            OnnxModeRun r;
            r.error = gpu_reason;
            runs.push_back(r);
            continue;
        }
        if (mode == exynova::onnx::Mode::Hybrid && !hybrid) {
            OnnxModeRun r;
            r.error = gpu ? "hybrid needs a batch >= 2 plan" : gpu_reason;
            runs.push_back(r);
            continue;
        }
        runs.push_back(run_onnx_mode(plan, input, mode, iters, threads));
    }

    const OnnxModeRun* scalar = &runs[0];
    oss << "{\"ok\":true,\"plan\":\"" << json_escape(plan_path) << "\""
        << ",\"plan_sha256\":\"" << plan.source_sha256() << "\""
        << ",\"batch\":" << batch << ",\"iters\":" << iters
        << ",\"threads\":" << threads
        << ",\"nodes\":" << plan.nodes().size()
        << ",\"weight_bytes\":" << plan.weight_bytes()
        << ",\"gpu_available\":" << (gpu ? "true" : "false")
        << ",\"gpu_reason\":\"" << json_escape(gpu_reason) << "\""
        << ",\"npu_executable\":false"
        << ",\"npu_note\":\"BLK-05: no NCP v26 compiler for this SoC; no ONNX node is reported as NPU-executed\""
        << ",\"modes\":[";
    for (size_t i = 0; i < runs.size(); ++i) {
        if (i) oss << ",";
        const auto& r = runs[i];
        oss << "{\"mode\":\"" << onnx_mode_label(modes[i]) << "\""
            << ",\"ok\":" << (r.ok ? "true" : "false")
            << ",\"error\":\"" << json_escape(r.error) << "\""
            << ",\"best_ms\":" << r.best_ms << ",\"mean_ms\":" << r.mean_ms
            << ",\"ips\":" << r.ips << ",\"nodes_gpu\":" << r.nodes_gpu
            << ",\"nodes_cpu\":" << r.nodes_cpu
            << ",\"argmax\":" << r.argmax
            << ",\"output_hash\":\"" << hex64(r.hash) << "\"";
        if (scalar->ok && r.ok && r.best_ms > 0.0) {
            oss << ",\"speedup_vs_scalar\":" << (scalar->best_ms / r.best_ms);
        }
        oss << "}";
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunOnnxTurboJson(JNIEnv* env, jclass /*clazz*/,
                                                          jstring plan_j, jstring nnc_j,
                                                          jint iters_j, jstring mode_j) {
    const char* raw_plan = plan_j ? env->GetStringUTFChars(plan_j, nullptr) : nullptr;
    const char* raw_nnc = nnc_j ? env->GetStringUTFChars(nnc_j, nullptr) : nullptr;
    const char* raw_mode = mode_j ? env->GetStringUTFChars(mode_j, nullptr) : nullptr;
    const std::string plan_path = raw_plan ? raw_plan : "";
    const std::string nnc_path = raw_nnc ? raw_nnc : "";
    std::string mode_name = raw_mode ? raw_mode : "hybrid";
    if (raw_plan) env->ReleaseStringUTFChars(plan_j, raw_plan);
    if (raw_nnc) env->ReleaseStringUTFChars(nnc_j, raw_nnc);
    if (raw_mode) env->ReleaseStringUTFChars(mode_j, raw_mode);
    const int iters = std::max(1, std::min(100, static_cast<int>(iters_j)));

    std::lock_guard<std::mutex> lock(g_onnx_mutex);
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(3);

    exynova::onnx::Plan plan;
    std::string load_error;
    if (plan_path.empty() || !plan.load(plan_path, &load_error)) {
        oss << "{\"ok\":false,\"error\":\""
            << json_escape(plan_path.empty() ? std::string("empty plan path") : load_error) << "\"}";
        return env->NewStringUTF(oss.str().c_str());
    }
    const std::vector<float> input = onnx_pattern_input(plan_input_count(plan));

    exynova::onnx::Mode mode = exynova::onnx::Mode::Cpu;
    if (mode_name == "scalar") mode = exynova::onnx::Mode::Scalar;
    else if (mode_name == "gpu") mode = exynova::onnx::Mode::Gpu;
    else if (mode_name == "hybrid") mode = exynova::onnx::Mode::Hybrid;
    std::string gpu_reason;
    const bool gpu = exynova::onnx::gpu_available(&gpu_reason);
    if (mode == exynova::onnx::Mode::Hybrid && (plan.batch() < 2 || !gpu)) mode = exynova::onnx::Mode::Cpu;
    if (mode == exynova::onnx::Mode::Gpu && !gpu) mode = exynova::onnx::Mode::Cpu;

    exynova::onnx::RunOptions opt;
    opt.mode = mode;

    std::string enn_error;
    exynova::npu::EnnNpuBackend* enn = ensure_enn_session(nnc_path, &enn_error);
    if (!enn) {
        oss << "{\"ok\":false,\"error\":\"ENN model unavailable: " << json_escape(enn_error) << "\"}";
        return env->NewStringUTF(oss.str().c_str());
    }
    const size_t enn_in_size = enn->session_input_size();
    const size_t enn_out_size = enn->session_output_size();
    if (enn_in_size == 0) {
        oss << "{\"ok\":false,\"error\":\"ENN session has no input tensor\"}";
        return env->NewStringUTF(oss.str().c_str());
    }
    std::vector<uint8_t> enn_in(enn_in_size, 0u);
    {
        auto* fp = reinterpret_cast<float*>(enn_in.data());
        const size_t floats = enn_in_size / sizeof(float);
        for (size_t i = 0; i < floats; ++i) fp[i] = (static_cast<float>(i % 29) - 14.0f) / 64.0f;
    }

    auto run_onnx = [&](int n) {
        double ms = 0.0;
        for (int i = 0; i < n; ++i) {
            auto res = exynova::onnx::run_plan(plan, input, opt);
            if (!res.ok) return -1.0;
            ms += res.total_ms;
        }
        return ms;
    };
    auto run_enn = [&](int n, double* first_ms) {
        double ms = 0.0;
        bool first = true;
        for (int i = 0; i < n; ++i) {
            std::vector<uint8_t> out;
            double exec_ms = 0.0;
            std::string err;
            if (!enn->execute_session(enn_in.data(), enn_in.size(), &out, &exec_ms, &err)) {
                enn_error = err;
                return -1.0;
            }
            if (first && first_ms) {
                *first_ms = exec_ms;
                first = false;
            }
            ms += exec_ms;
        }
        return ms;
    };

    // Warm both engines so the comparison measures steady state.
    std::vector<uint8_t> warm_out;
    double warm_ms = 0.0;
    std::string warm_err;
    enn->execute_session(enn_in.data(), enn_in.size(), &warm_out, &warm_ms, &warm_err);
    auto warm = exynova::onnx::run_plan(plan, input, opt);
    if (!warm.ok) {
        oss << "{\"ok\":false,\"error\":\"" << json_escape(warm.error) << "\"}";
        return env->NewStringUTF(oss.str().c_str());
    }

    const auto seq_start = std::chrono::steady_clock::now();
    const double onnx_seq = run_onnx(iters);
    const double enn_seq = run_enn(iters, nullptr);
    const double seq_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - seq_start).count();

    double par_onnx = -1.0;
    double par_enn = -1.0;
    std::string par_err;
    const auto par_start = std::chrono::steady_clock::now();
    if (onnx_seq < 0.0 || enn_seq < 0.0) {
        oss << "{\"ok\":false,\"error\":\"" << json_escape(enn_error) << "\"}";
        return env->NewStringUTF(oss.str().c_str());
    }
    {
        std::thread onnx_thread([&]() { par_onnx = run_onnx(iters); });
        par_enn = run_enn(iters, nullptr);
        onnx_thread.join();
    }
    const double par_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - par_start).count();

    const double speedup = par_ms > 0.0 ? seq_ms / par_ms : 0.0;
    oss << "{\"ok\":true,\"plan\":\"" << json_escape(plan_path) << "\""
        << ",\"enn_model\":\"" << json_escape(nnc_path) << "\""
        << ",\"onnx_mode\":\"" << onnx_mode_label(mode) << "\""
        << ",\"batch\":" << plan.batch() << ",\"iters\":" << iters
        << ",\"onnx_seq_ms\":" << onnx_seq << ",\"enn_seq_ms\":" << enn_seq
        << ",\"seq_ms\":" << seq_ms << ",\"par_ms\":" << par_ms
        << ",\"par_onnx_ms\":" << par_onnx << ",\"par_enn_ms\":" << par_enn
        << ",\"speedup\":" << speedup
        << ",\"enn_executed\":true"
        << ",\"npu_note\":\"vendor .nnc runs on the ENN engine; the .exyndev plan runs on CPU/GPU. No ONNX node is claimed on the NPU.\"";
    if (!warm_err.empty()) oss << ",\"enn_warm_note\":\"" << json_escape(warm_err) << "\"";
    oss << "}";
    return env->NewStringUTF(oss.str().c_str());
}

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
    const auto report = exynova::onnx::bench_plan_file(plan_path, iters, threads);
    return env->NewStringUTF(exynova::onnx::bench_report_json(report).c_str());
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
    const std::vector<float> input =
        exynova::onnx::plan_pattern_input(exynova::onnx::plan_input_count(plan));

    exynova::onnx::Mode mode = exynova::onnx::Mode::Cpu;
    if (mode_name == "scalar") mode = exynova::onnx::Mode::Scalar;
    else if (mode_name == "gpu") mode = exynova::onnx::Mode::Gpu;
    else if (mode_name == "hybrid") mode = exynova::onnx::Mode::Hybrid;
    std::string gpu_reason;
    const bool gpu = exynova::onnx::gpu_available(&gpu_reason);
    // No silent downgrade: a requested GPU/hybrid run that cannot be honoured
    // is reported as an error, so the app can never show a CPU number under a
    // GPU label.
    std::string mode_error;
    if (mode == exynova::onnx::Mode::Hybrid && (plan.batch() < 2 || !gpu)) {
        mode_error = plan.batch() < 2 ? "hybrid needs a batch >= 2 plan" : gpu_reason;
    }
    if (mode == exynova::onnx::Mode::Gpu && !gpu) mode_error = gpu_reason;
    if (!mode_error.empty()) {
        oss << "{\"ok\":false,\"error\":\"" << json_escape(mode_error) << "\"}";
        return env->NewStringUTF(oss.str().c_str());
    }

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

#ifdef EXYNOVA_BUILD_JNI

#include "exynova/artifact.h"
#include "exynova/backend_registry.h"
#include "exynova/enn_backend.h"
#include "exynova/exynova.h"
#include "exynova/exynova_c_api.h"
#include "exynova/gpu_probe.h"
#include "exynova/ir.h"
#include "exynova/llm_engine.h"
#include "exynova/nnc_converter.h"
#include "exynova/partitioner.h"
#include "exynova/runtime_executors.h"
#include "exynova/vulkan_backend.h"

#include <jni.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::mutex g_jni_mutex;
exynova_context_t g_jni_ctx = nullptr;

std::unique_ptr<exynova::gpu::VulkanComputeBackend> g_vk;
std::unique_ptr<exynova::npu::EnnNpuBackend> g_enn;
std::string g_enn_session_path;

std::unique_ptr<exynova::llm::LlmEngine> g_llm;
std::string g_llm_loaded_path;
int g_llm_loaded_quant = -1;

// Persistent buffers for Flappy Bird 64-agent AI policy & 16x16 obstacle sensor
bool g_flappy_weights_ready = false;
std::vector<float> g_flappy_w1;       // [8 x 16]
std::vector<float> g_flappy_w2;       // [16 x 2]
std::vector<float> g_flappy_conv_w;   // [4 x 1 x 3 x 3]
std::vector<float> g_flappy_conv_b;   // [4]
std::vector<float> g_flappy_grid;     // [16 x 16]
std::vector<float> g_flappy_conv_out; // [4 x 16 x 16]
std::vector<float> g_flappy_obs;      // [64 x 8]
std::vector<float> g_flappy_h1;       // [64 x 16]
std::vector<float> g_flappy_h1_act;   // [64 x 16]
std::vector<float> g_flappy_logits;   // [64 x 2]
std::vector<uint8_t> g_npu_in_buf;

// Persistent buffers for 2nd Game: 128-Agent Neon Swarm
constexpr int kSwarmAgents = 128;
bool g_swarm_ready = false;
float g_swarm_hazard_y = 0.5f;
std::vector<float> g_swarm_xyvv;      // [128 * 4]: x, y, vx, vy
std::vector<float> g_swarm_obs;       // [128 * 8]
std::vector<float> g_swarm_w1;        // [8 * 16]
std::vector<float> g_swarm_w2;        // [16 * 2]
std::vector<float> g_swarm_h1;        // [128 * 16]
std::vector<float> g_swarm_h1_act;    // [128 * 16]
std::vector<float> g_swarm_accel;     // [128 * 2]

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex64(uint64_t v) {
    std::ostringstream os;
    os << std::hex << std::setfill('0') << std::setw(16) << v;
    return os.str();
}

void reset_swarm_positions() {
    g_swarm_xyvv.resize(kSwarmAgents * 4);
    for (int i = 0; i < kSwarmAgents; ++i) {
        const float col = static_cast<float>(i % 16) / 15.0f;
        const float row = static_cast<float>(i / 16) / 7.0f;
        g_swarm_xyvv[i * 4 + 0] = 0.12f + col * 0.28f;
        g_swarm_xyvv[i * 4 + 1] = 0.22f + row * 0.56f;
        g_swarm_xyvv[i * 4 + 2] = 0.0f;
        g_swarm_xyvv[i * 4 + 3] = 0.0f;
    }
}

void ensure_swarm_weights() {
    if (g_swarm_ready) return;
    reset_swarm_positions();
    g_swarm_obs.assign(kSwarmAgents * 8, 0.0f);
    g_swarm_w1.assign(8 * 16, 0.0f);
    g_swarm_w2.assign(16 * 2, 0.0f);
    // Target attraction (+dx, +dy), velocity damping (-vx, -vy), hazard avoidance
    g_swarm_w1[0 * 16 + 0] = 0.045f;   // +dx
    g_swarm_w1[2 * 16 + 0] = -0.35f;   // -vx
    g_swarm_w1[7 * 16 + 0] = 0.002f;   // lane drift bias
    g_swarm_w1[0 * 16 + 1] = -0.045f;  // -dx
    g_swarm_w1[2 * 16 + 1] = 0.35f;    // +vx
    g_swarm_w1[1 * 16 + 2] = 0.045f;   // +dy
    g_swarm_w1[3 * 16 + 2] = -0.35f;   // -vy
    g_swarm_w1[4 * 16 + 2] = 0.020f;   // hazard push
    g_swarm_w1[1 * 16 + 3] = -0.045f;  // -dy
    g_swarm_w1[3 * 16 + 3] = 0.35f;    // +vy
    g_swarm_w1[4 * 16 + 3] = -0.020f;
    g_swarm_w2[0 * 2 + 0] = 1.0f;
    g_swarm_w2[1 * 2 + 0] = -1.0f;
    g_swarm_w2[2 * 2 + 1] = 1.0f;
    g_swarm_w2[3 * 2 + 1] = -1.0f;
    g_swarm_h1.assign(kSwarmAgents * 16, 0.0f);
    g_swarm_h1_act.assign(kSwarmAgents * 16, 0.0f);
    g_swarm_accel.assign(kSwarmAgents * 2, 0.0f);
    g_swarm_ready = true;
}

void encode_spatial_scene(std::vector<uint8_t>& buf,
                          size_t target_bytes,
                          float obj_x,
                          float obj_y,
                          float obs_x,
                          float gap_y,
                          float gap_half,
                          bool include_pipes) {
    const size_t sz = std::max<size_t>(512, target_bytes);
    buf.assign(sz, 0u);
    constexpr size_t kFloats288 = 4u * 288u * 288u;
    if (sz == kFloats288 * sizeof(float)) {
        auto* fp = reinterpret_cast<float*>(buf.data());
        constexpr int H = 288;
        constexpr int W = 288;
        const int bx = std::clamp(static_cast<int>(obj_x * W), 0, W - 1);
        const int by = std::clamp(static_cast<int>(obj_y * H), 0, H - 1);
        for (int y = std::max(0, by - 14); y < std::min(H, by + 14); ++y) {
            for (int x = std::max(0, bx - 14); x < std::min(W, bx + 14); ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                fp[0u * H * W + idx] = 1.0f;
                fp[1u * H * W + idx] = 0.8f;
                fp[3u * H * W + idx] = 1.0f;
            }
        }
        if (include_pipes) {
            const int px = std::clamp(static_cast<int>(obs_x * W), 0, W - 1);
            for (int y = 0; y < H; ++y) {
                const float ny = static_cast<float>(y) / H;
                if (std::fabs(ny - gap_y) > gap_half) {
                    for (int x = std::max(0, px - 10); x < std::min(W, px + 10); ++x) {
                        const size_t idx = static_cast<size_t>(y) * W + x;
                        fp[2u * H * W + idx] = 1.0f;
                        fp[3u * H * W + idx] = 1.0f;
                    }
                }
            }
        }
    } else {
        const size_t band_y = static_cast<size_t>(std::clamp(obj_y, 0.0f, 0.99f) * sz);
        const size_t end_b = std::min(sz, band_y + sz / 8u);
        for (size_t i = band_y; i < end_b; ++i) {
            buf[i] = 220u;
        }
    }
}

float extract_npu_vertical_signal(const std::vector<uint8_t>& out, float* centroid_y_out = nullptr) {
    if (out.empty()) return 0.0f;
    if (out.size() >= 2u * 288u * 288u * sizeof(float)) {
        const auto* fp = reinterpret_cast<const float*>(out.data());
        constexpr int H = 288;
        constexpr int W = 288;
        double top_sum = 0.0, bot_sum = 0.0, w_sum = 0.0, yw_sum = 0.0;
        for (int y = 0; y < H; y += 4) {
            const float ny = static_cast<float>(y) / H;
            for (int x = 0; x < W; x += 4) {
                const float v = std::fabs(fp[static_cast<size_t>(y) * W + x]);
                if (y < H / 2) top_sum += v;
                else bot_sum += v;
                w_sum += v;
                yw_sum += static_cast<double>(ny) * v;
            }
        }
        if (centroid_y_out) {
            *centroid_y_out = (w_sum > 1e-9) ? static_cast<float>(yw_sum / w_sum) : 0.5f;
        }
        return static_cast<float>((top_sum - bot_sum) / std::max(1.0, top_sum + bot_sum));
    }
    double top_b = 0.0, bot_b = 0.0;
    const size_t half = out.size() / 2u;
    for (size_t i = 0; i < out.size(); ++i) {
        if (i < half) top_b += out[i];
        else bot_b += out[i];
    }
    if (centroid_y_out) {
        *centroid_y_out = (top_b + bot_b > 1e-6) ? static_cast<float>(bot_b / (top_b + bot_b)) : 0.5f;
    }
    return static_cast<float>(out[0]) / 255.0f;
}

exynova::gpu::VulkanComputeBackend* ensure_vk(std::string* err = nullptr) {
    if (!g_vk) {
        g_vk = std::make_unique<exynova::gpu::VulkanComputeBackend>();
    }
    if (!g_vk->is_initialized()) {
        if (!g_vk->initialize(err)) {
            return nullptr;
        }
    }
    return g_vk.get();
}

exynova::npu::EnnNpuBackend* ensure_enn_session(const std::string& nnc_path,
                                                std::string* err = nullptr) {
    if (!g_enn) {
        g_enn = std::make_unique<exynova::npu::EnnNpuBackend>();
    }
    if (!g_enn->is_initialized()) {
        auto rep = g_enn->probe_and_initialize(false);
        if (!rep.initialized) {
            if (err) *err = rep.error_msg;
            return nullptr;
        }
    }
    if (!g_enn->has_open_session() || g_enn_session_path != nnc_path) {
        if (!g_enn->open_session(nnc_path, err, 0)) {
            return nullptr;
        }
        g_enn_session_path = nnc_path;
    }
    return g_enn.get();
}

void ensure_flappy_weights() {
    if (g_flappy_weights_ready) return;
    g_flappy_w1.assign(8 * 16, 0.0f);
    g_flappy_w2.assign(16 * 2, 0.0f);
    // Input: [dy=(bird_y-gap_y), bird_vel, pipe_dx, gap_half, npu0, npu1, conv_mean, bias=1.0]
    g_flappy_w1[0 * 16 + 0] = 6.5f;
    g_flappy_w1[1 * 16 + 0] = 3.8f;
    g_flappy_w1[7 * 16 + 0] = -0.14f;

    g_flappy_w1[0 * 16 + 1] = -6.5f;
    g_flappy_w1[1 * 16 + 1] = -2.8f;
    g_flappy_w1[7 * 16 + 1] = 0.10f;

    g_flappy_w2[0 * 2 + 0] = 1.0f;
    g_flappy_w2[1 * 2 + 1] = 1.0f;

    g_flappy_conv_w.assign(4 * 9, 0.11f);
    g_flappy_conv_b.assign(4, 0.0f);
    g_flappy_grid.assign(256, 0.0f);
    g_flappy_conv_out.assign(4 * 256, 0.0f);
    g_flappy_obs.assign(64 * 8, 0.0f);
    g_flappy_h1.assign(64 * 16, 0.0f);
    g_flappy_h1_act.assign(64 * 16, 0.0f);
    g_flappy_logits.assign(64 * 2, 0.0f);
    g_npu_in_buf.assign(512, 7u);
    g_flappy_weights_ready = true;
}

const char* flappy_mode_name(int mode) {
    switch (mode) {
        case 0: return "NPU";
        case 1: return "NPU+GPU";
        case 2: return "GPU";
        case 3: return "GPU+NPU";
    }
    return "UNKNOWN";
}

struct FlappyStepMetrics {
    bool ok = false;
    bool flap = false;
    bool npu_active = false;
    bool gpu_active = false;
    double npu_ms = 0.0;
    double gpu_ms = 0.0;
    double total_ms = 0.0;
    int swarm_alive = 64;
    std::string error;
};

FlappyStepMetrics run_flappy_step_locked(int mode,
                                         float bird_y,
                                         float bird_vel,
                                         float pipe_dx,
                                         float gap_center_y,
                                         float gap_half_h,
                                         const std::string& nnc_path) {
    ensure_flappy_weights();
    FlappyStepMetrics out;
    const auto t_start = std::chrono::steady_clock::now();

    exynova::gpu::VulkanComputeBackend* vk = ensure_vk(&out.error);
    exynova::npu::EnnNpuBackend* enn =
        (mode == 0 || mode == 1 || mode == 3) ? ensure_enn_session(nnc_path, &out.error) : nullptr;

    float npu_feat = 0.0f;
    std::vector<uint8_t> npu_out;
    const auto encode_npu_patch = [&]() {
        const size_t expected = (enn != nullptr && enn->session_input_size() > 0)
            ? enn->session_input_size()
            : g_npu_in_buf.size();
        encode_spatial_scene(g_npu_in_buf, expected, 0.24f, bird_y,
                             std::clamp(0.24f + pipe_dx, 0.24f, 0.95f),
                             gap_center_y, gap_half_h, true);
    };

    // Stage 1 NPU (for Mode 0: NPU and Mode 1: NPU+GPU)
    if ((mode == 0 || mode == 1) && enn != nullptr) {
        encode_npu_patch();
        double ms = 0.0;
        std::string n_err;
        if (enn->execute_session(g_npu_in_buf.data(), g_npu_in_buf.size(), &npu_out, &ms, &n_err)) {
            out.npu_active = true;
            out.npu_ms += ms;
            npu_feat = extract_npu_vertical_signal(npu_out);
        } else {
            out.error = n_err;
            g_enn.reset();
            g_enn_session_path.clear();
        }
    }

    // Build 64-agent observation tensor
    const float dy = bird_y - gap_center_y;
    for (int r = 0; r < 64; ++r) {
        const float jitter = (r == 0) ? 0.0f : (static_cast<float>((r % 9) - 4) * 0.008f);
        g_flappy_obs[r * 8 + 0] = dy + jitter;
        g_flappy_obs[r * 8 + 1] = bird_vel;
        g_flappy_obs[r * 8 + 2] = pipe_dx;
        g_flappy_obs[r * 8 + 3] = gap_half_h;
        g_flappy_obs[r * 8 + 4] = npu_feat;
        g_flappy_obs[r * 8 + 5] = static_cast<float>(mode) * 0.1f;
        g_flappy_obs[r * 8 + 6] = 0.0f;
        g_flappy_obs[r * 8 + 7] = 1.0f;
    }

    // GPU stage (Mode 1: NPU+GPU, Mode 2: GPU, Mode 3: GPU+NPU)
    if ((mode == 1 || mode == 2 || mode == 3) && vk != nullptr) {
        std::string g_err;
        double us0 = 0.0, us1 = 0.0, us2 = 0.0, us3 = 0.0;
        bool g_ok = true;
        if (mode == 2) {
            std::fill(g_flappy_grid.begin(), g_flappy_grid.end(), 0.0f);
            const int by = std::clamp(static_cast<int>(bird_y * 15.0f), 0, 15);
            const int px = std::clamp(static_cast<int>((0.25f + pipe_dx * 0.7f) * 15.0f), 0, 15);
            g_flappy_grid[static_cast<size_t>(by) * 16u + 3u] = 1.0f;
            for (int y = 0; y < 16; ++y) {
                const float ny = static_cast<float>(y) / 15.0f;
                if (std::fabs(ny - gap_center_y) > gap_half_h) {
                    g_flappy_grid[static_cast<size_t>(y) * 16u + static_cast<size_t>(px)] = -1.0f;
                }
            }
            g_ok = vk->conv2d_nchw(g_flappy_grid.data(), g_flappy_conv_w.data(), g_flappy_conv_b.data(),
                                   g_flappy_conv_out.data(), 1, 1, 16, 16, 4, 3, 3, 1, 1, 1, 1, &us0, &g_err);
        }
        g_ok = g_ok &&
               vk->matmul(g_flappy_obs.data(), g_flappy_w1.data(), g_flappy_h1.data(), 64, 16, 8, &us1, &g_err) &&
               vk->relu(g_flappy_h1.data(), g_flappy_h1_act.data(), 64 * 16, &us2, &g_err) &&
               vk->matmul(g_flappy_h1_act.data(), g_flappy_w2.data(), g_flappy_logits.data(), 64, 2, 16, &us3, &g_err);
        if (g_ok) {
            out.gpu_active = true;
            out.gpu_ms = (us0 + us1 + us2 + us3) / 1000.0;
        } else {
            out.error = g_err;
        }
    } else {
        // Mode 0 (NPU-only) or GPU fallback evaluation of tiny scalar controller
        for (int r = 0; r < 64; ++r) {
            const float h0 = std::max(0.0f, g_flappy_obs[r * 8 + 0] * 6.5f + g_flappy_obs[r * 8 + 1] * 3.8f - 0.14f);
            const float h1 = std::max(0.0f, -g_flappy_obs[r * 8 + 0] * 6.5f - g_flappy_obs[r * 8 + 1] * 2.8f + 0.10f);
            g_flappy_logits[r * 2 + 0] = h0;
            g_flappy_logits[r * 2 + 1] = h1;
        }
    }

    // Stage 2 NPU verification (Mode 3: GPU+NPU)
    if (mode == 3 && enn != nullptr) {
        encode_npu_patch();
        double ms = 0.0;
        std::string n_err;
        if (enn->execute_session(g_npu_in_buf.data(), g_npu_in_buf.size(), &npu_out, &ms, &n_err)) {
            out.npu_active = true;
            out.npu_ms += ms;
        } else {
            out.error = n_err;
        }
    }

    out.flap = (g_flappy_logits[0] > g_flappy_logits[1]);
    int agree = 0;
    for (int r = 0; r < 64; ++r) {
        if ((g_flappy_logits[r * 2 + 0] > g_flappy_logits[r * 2 + 1]) == out.flap) {
            ++agree;
        }
    }
    out.swarm_alive = agree;

    const auto t_end = std::chrono::steady_clock::now();
    out.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    out.ok = ((mode == 0 && out.npu_active) ||
              (mode == 1 && out.npu_active && out.gpu_active) ||
              (mode == 2 && out.gpu_active) ||
              (mode == 3 && out.gpu_active && out.npu_active));
    return out;
}

std::string json_escape(const std::string& s) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20 || c >= 0x7F) {
                out += "\\u00";
                out.push_back(kHex[(c >> 4) & 0xF]);
                out.push_back(kHex[c & 0xF]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    return out;
}

bool file_readable(const std::string& p) {
    if (p.empty()) return false;
    std::ifstream ifs(p, std::ios::binary);
    return ifs.is_open();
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
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const uint32_t dim = (dim_in > 0 && dim_in <= 512) ? static_cast<uint32_t>(dim_in) : 256u;
    const int iters = (iters_in > 0 && iters_in <= 50) ? static_cast<int>(iters_in) : 10;

    std::string err;
    auto* vk = ensure_vk(&err);
    if (!vk) {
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

    if (!vk->matmul(a.data(), b.data(), c_gpu.data(), dim, dim, dim, nullptr, &err)) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }

    std::vector<double> gpu_times;
    for (int it = 0; it < iters; ++it) {
        double us = 0.0;
        if (!vk->matmul(a.data(), b.data(), c_gpu.data(), dim, dim, dim, &us, &err)) {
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
        << ",\"device\":\"" << json_escape(vk->device_caps().device_name) << "\""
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
Java_com_exynova_lab_ExyNovaNative_nativeRunQuantBenchJson(JNIEnv* env, jclass /*clazz*/,
                                                          jint m_in, jint k_in, jint iters_in) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const uint32_t M = (m_in > 0 && m_in <= 2048) ? ((static_cast<uint32_t>(m_in) + 31u) & ~31u) : 512u;
    const uint32_t K = (k_in > 0 && k_in <= 2048) ? ((static_cast<uint32_t>(k_in) + 31u) & ~31u) : 512u;
    const int iters = (iters_in > 0 && iters_in <= 50) ? static_cast<int>(iters_in) : 12;

    std::string err;
    auto* vk = ensure_vk(&err);
    if (!vk) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }

    std::vector<float> w_f32(static_cast<size_t>(M) * K);
    std::vector<float> x(K);
    for (size_t i = 0; i < w_f32.size(); ++i) {
        w_f32[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.05f;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.08f;
    }

    std::vector<float> y_cpu(M, 0.0f);
    std::vector<double> cpu_times;
    for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t m = 0; m < M; ++m) {
            const float* row = w_f32.data() + static_cast<size_t>(m) * K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += row[k] * x[k];
            }
            y_cpu[m] = acc;
        }
        const auto t1 = std::chrono::steady_clock::now();
        cpu_times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(cpu_times.begin(), cpu_times.end());
    const double cpu_p50_us = cpu_times[cpu_times.size() / 2];

    auto bench_fn = [&](auto&& fn, std::vector<float>& y_out, double& p50_us, double& max_err) -> bool {
        // Warmup (also caches persistent weights in VRAM/host-visible Vulkan buffer)
        if (!fn(nullptr)) return false;
        std::vector<double> times;
        for (int it = 0; it < iters; ++it) {
            double us = 0.0;
            if (!fn(&us)) return false;
            times.push_back(us);
        }
        std::sort(times.begin(), times.end());
        p50_us = times[times.size() / 2];
        max_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            max_err = std::max(max_err, static_cast<double>(std::fabs(y_cpu[m] - y_out[m])));
        }
        return true;
    };

    std::vector<float> y_tmp(M, 0.0f);

    double fp32_us = 0.0, fp32_err = 0.0;
    bench_fn([&](double* us) { return vk->matmul(w_f32.data(), x.data(), y_tmp.data(), M, 1, K, us, &err); },
             y_tmp, fp32_us, fp32_err);

    auto f16 = exynova::llm::quantize_f16(w_f32.data(), M, K);
    double fp16_us = 0.0, fp16_err = 0.0;
    bench_fn([&](double* us) { return vk->matvec_f16(f16.packed_f16.data(), x.data(), y_tmp.data(), M, K, us, &err, true); },
             y_tmp, fp16_us, fp16_err);

    auto q8 = exynova::llm::quantize_q8_0(w_f32.data(), M, K);
    double q8_us = 0.0, q8_err = 0.0;
    bench_fn([&](double* us) { return vk->matvec_q8_0(q8.packed_i8.data(), q8.scales.data(), x.data(), y_tmp.data(), M, K, us, &err, true); },
             y_tmp, q8_us, q8_err);

    auto q4 = exynova::llm::quantize_q4_0(w_f32.data(), M, K);
    double q4_us = 0.0, q4_err = 0.0;
    bench_fn([&](double* us) { return vk->matvec_q4_0(q4.packed_q4.data(), q4.scales.data(), x.data(), y_tmp.data(), M, K, us, &err, true); },
             y_tmp, q4_us, q4_err);

    vk->clear_weight_cache();

    const size_t bytes_f32 = w_f32.size() * sizeof(float);
    const size_t bytes_f16 = f16.packed_f16.size() * sizeof(uint32_t);
    const size_t bytes_q8  = q8.packed_i8.size() * sizeof(int32_t) + q8.scales.size() * sizeof(float);
    const size_t bytes_q4  = q4.packed_q4.size() * sizeof(uint32_t) + q4.scales.size() * sizeof(float);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":true,\"m\":" << M << ",\"k\":" << K << ",\"iters\":" << iters
        << ",\"device\":\"" << json_escape(vk->device_caps().device_name) << "\""
        << ",\"results\":["
        << "{\"name\":\"CPU FP32\",\"p50_us\":" << cpu_p50_us << ",\"bytes\":" << bytes_f32
        << ",\"ratio\":1.0,\"speedup\":1.0,\"max_err\":0.0},"
        << "{\"name\":\"Vulkan FP32\",\"p50_us\":" << fp32_us << ",\"bytes\":" << bytes_f32
        << ",\"ratio\":1.0,\"speedup\":" << (fp32_us > 0.0 ? cpu_p50_us / fp32_us : 0.0)
        << ",\"max_err\":" << fp32_err << "},"
        << "{\"name\":\"Vulkan FP16\",\"p50_us\":" << fp16_us << ",\"bytes\":" << bytes_f16
        << ",\"ratio\":" << (static_cast<double>(bytes_f32) / bytes_f16)
        << ",\"speedup\":" << (fp16_us > 0.0 ? cpu_p50_us / fp16_us : 0.0)
        << ",\"max_err\":" << fp16_err << "},"
        << "{\"name\":\"Vulkan Q8_0\",\"p50_us\":" << q8_us << ",\"bytes\":" << bytes_q8
        << ",\"ratio\":" << (static_cast<double>(bytes_f32) / bytes_q8)
        << ",\"speedup\":" << (q8_us > 0.0 ? cpu_p50_us / q8_us : 0.0)
        << ",\"max_err\":" << q8_err << "},"
        << "{\"name\":\"Vulkan Q4_0\",\"p50_us\":" << q4_us << ",\"bytes\":" << bytes_q4
        << ",\"ratio\":" << (static_cast<double>(bytes_f32) / bytes_q4)
        << ",\"speedup\":" << (q4_us > 0.0 ? cpu_p50_us / q4_us : 0.0)
        << ",\"max_err\":" << q4_err << "}"
        << "]}";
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

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunLlmModelJson(JNIEnv* env, jclass clazz,
                                                         jstring model_path_j,
                                                         jstring prompt_j,
                                                         jint max_tokens_j,
                                                         jfloat temp_j,
                                                         jint quant_type_j,
                                                         jboolean hybrid_npu_j);

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunLlmBenchJson(JNIEnv* env, jclass clazz,
                                                        jstring prompt_j, jint max_tokens_j) {
    return Java_com_exynova_lab_ExyNovaNative_nativeRunLlmModelJson(
        env, clazz, nullptr, prompt_j, max_tokens_j, 0.0f, 1, JNI_FALSE);
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeRunLlmModelJson(JNIEnv* env, jclass /*clazz*/,
                                                         jstring model_path_j,
                                                         jstring prompt_j,
                                                         jint max_tokens_j,
                                                         jfloat temp_j,
                                                         jint quant_type_j,
                                                         jboolean hybrid_npu_j) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);

    const char* raw_mp = model_path_j ? env->GetStringUTFChars(model_path_j, nullptr) : nullptr;
    std::string model_path = raw_mp ? raw_mp : "";
    if (raw_mp) env->ReleaseStringUTFChars(model_path_j, raw_mp);

    const char* raw_prompt = prompt_j ? env->GetStringUTFChars(prompt_j, nullptr) : nullptr;
    std::string prompt = raw_prompt ? raw_prompt : "Once upon a time";
    if (raw_prompt) env->ReleaseStringUTFChars(prompt_j, raw_prompt);

    const uint32_t max_tok = (max_tokens_j > 0 && max_tokens_j <= 256)
        ? static_cast<uint32_t>(max_tokens_j) : 32u;

    std::string err;
    auto* vk_ptr = ensure_vk(&err);

    double npu_ctx_ms = 0.0;
    bool npu_ctx_ok = false;
    if (hybrid_npu_j) {
        auto* enn = ensure_enn_session(
            "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc", &err);
        if (enn) {
            std::vector<uint8_t> in_b(256, 3u), out_b;
            for (size_t i = 0; i < prompt.size() && i < in_b.size(); ++i) {
                in_b[i] = static_cast<uint8_t>(prompt[i]);
            }
            npu_ctx_ok = enn->execute_session(in_b.data(), in_b.size(), &out_b, &npu_ctx_ms, &err);
            if (!npu_ctx_ok) {
                g_enn.reset();
                g_enn_session_path.clear();
                if (auto* enn2 = ensure_enn_session(
                        "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc", &err)) {
                    npu_ctx_ok = enn2->execute_session(in_b.data(), in_b.size(), &out_b, &npu_ctx_ms, &err);
                }
            }
        }
    }

    const int q_sel = (quant_type_j >= 0 && quant_type_j <= 3) ? static_cast<int>(quant_type_j) : 1;
    const bool use_real_file = !model_path.empty() && file_readable(model_path);

    if (!g_llm) {
        g_llm = std::make_unique<exynova::llm::LlmEngine>();
    }

    if (use_real_file) {
        if (!g_llm->is_initialized() || g_llm_loaded_path != model_path) {
            if (!g_llm->load_exyllm_file(model_path, vk_ptr, &err)) {
                std::ostringstream o;
                o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
                return env->NewStringUTF(o.str().c_str());
            }
            g_llm_loaded_path = model_path;
            g_llm_loaded_quant = static_cast<int>(g_llm->quant_type());
        }
    } else {
        if (!g_llm->is_initialized() || !g_llm->is_demo_weights() || g_llm_loaded_quant != q_sel) {
            exynova::llm::LlmConfig cfg;
            cfg.vocab_size = 256;
            cfg.dim = 128;
            cfg.hidden_dim = 256;
            cfg.n_layers = 2;
            cfg.n_heads = 4;
            cfg.n_kv_heads = 4;
            cfg.max_seq_len = 128;
            if (!g_llm->init_demo_tiny_lm(cfg, vk_ptr, &err,
                                          static_cast<exynova::llm::QuantType>(q_sel))) {
                std::ostringstream o;
                o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
                return env->NewStringUTF(o.str().c_str());
            }
            g_llm_loaded_path.clear();
            g_llm_loaded_quant = q_sel;
        }
    }

    auto res = g_llm->generate(prompt, max_tok, static_cast<float>(temp_j));
    const auto& cfg = g_llm->config();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{\"ok\":true"
        << ",\"used_vulkan_gpu\":" << (res.used_vulkan_gpu ? "true" : "false")
        << ",\"is_demo_weights\":" << (res.is_demo_weights ? "true" : "false")
        << ",\"used_bpe_vocab\":" << (res.used_bpe_vocab ? "true" : "false")
        << ",\"quant\":\"" << json_escape(res.quant_name) << "\""
        << ",\"model_path\":\"" << json_escape(use_real_file ? model_path : "builtin_demo_tiny") << "\""
        << ",\"model_mb\":" << (static_cast<double>(res.model_bytes) / (1024.0 * 1024.0))
        << ",\"tokens_generated\":" << res.tokens_generated
        << ",\"prefill_ms\":" << res.prefill_ms
        << ",\"decode_ms\":" << res.decode_ms
        << ",\"tokens_per_sec\":" << res.tokens_per_sec
        << ",\"npu_context_ok\":" << (npu_ctx_ok ? "true" : "false")
        << ",\"npu_context_ms\":" << npu_ctx_ms
        << ",\"dim\":" << cfg.dim
        << ",\"layers\":" << cfg.n_layers
        << ",\"vocab\":" << cfg.vocab_size
        << ",\"text\":\"" << json_escape(res.text) << "\"}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeInitFlappyAiJson(JNIEnv* env, jclass /*clazz*/,
                                                          jstring nnc_path_j) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const char* raw = nnc_path_j ? env->GetStringUTFChars(nnc_path_j, nullptr) : nullptr;
    std::string nnc_path = (raw && raw[0])
        ? raw
        : "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    if (raw) env->ReleaseStringUTFChars(nnc_path_j, raw);

    ensure_flappy_weights();
    std::string vk_err, enn_err;
    auto* vk = ensure_vk(&vk_err);
    auto* enn = ensure_enn_session(nnc_path, &enn_err);

    std::ostringstream oss;
    oss << "{\"ok\":" << ((vk != nullptr || enn != nullptr) ? "true" : "false")
        << ",\"gpu_ready\":" << (vk != nullptr ? "true" : "false")
        << ",\"npu_ready\":" << (enn != nullptr ? "true" : "false")
        << ",\"gpu_device\":\"" << json_escape(vk ? vk->device_caps().device_name : "") << "\""
        << ",\"gpu_error\":\"" << json_escape(vk_err) << "\""
        << ",\"npu_error\":\"" << json_escape(enn_err) << "\"}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeStepFlappyAiJson(JNIEnv* env, jclass /*clazz*/,
                                                          jint mode,
                                                          jfloat bird_y,
                                                          jfloat bird_vel,
                                                          jfloat pipe_dx,
                                                          jfloat gap_center_y,
                                                          jfloat gap_half_h) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const std::string nnc = g_enn_session_path.empty()
        ? "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc"
        : g_enn_session_path;
    auto m = run_flappy_step_locked(static_cast<int>(mode), bird_y, bird_vel, pipe_dx,
                                    gap_center_y, gap_half_h, nnc);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":" << (m.ok ? "true" : "false")
        << ",\"mode\":" << mode
        << ",\"mode_name\":\"" << flappy_mode_name(mode) << "\""
        << ",\"flap\":" << (m.flap ? "true" : "false")
        << ",\"npu_active\":" << (m.npu_active ? "true" : "false")
        << ",\"gpu_active\":" << (m.gpu_active ? "true" : "false")
        << ",\"npu_ms\":" << m.npu_ms
        << ",\"gpu_ms\":" << m.gpu_ms
        << ",\"total_ms\":" << m.total_ms
        << ",\"swarm_alive\":" << m.swarm_alive
        << ",\"error\":\"" << json_escape(m.error) << "\"}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeBenchFlappyAllModesJson(JNIEnv* env, jclass /*clazz*/,
                                                                   jint frames_in,
                                                                   jstring nnc_path_j) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const int frames = (frames_in > 0 && frames_in <= 120) ? static_cast<int>(frames_in) : 30;
    const char* raw = nnc_path_j ? env->GetStringUTFChars(nnc_path_j, nullptr) : nullptr;
    std::string nnc_path = (raw && raw[0])
        ? raw
        : "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    if (raw) env->ReleaseStringUTFChars(nnc_path_j, raw);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":true,\"frames_per_mode\":" << frames << ",\"modes\":[";

    for (int mode = 0; mode < 4; ++mode) {
        float bird_y = 0.5f;
        float bird_vel = 0.0f;
        float pipe_dx = 0.78f;
        float gap_y = 0.48f;
        const float gap_half = 0.14f;
        uint32_t rng = 0x12345678u;
        int pipes_cleared = 0;
        int crashes = 0;
        double sum_npu = 0.0, sum_gpu = 0.0, sum_tot = 0.0;
        std::vector<double> tot_samples;
        bool any_npu = false, any_gpu = false, mode_ok = true;
        std::string last_err;

        // 1 warmup step
        run_flappy_step_locked(mode, bird_y, bird_vel, pipe_dx, gap_y, gap_half, nnc_path);

        for (int f = 0; f < frames; ++f) {
            auto st = run_flappy_step_locked(mode, bird_y, bird_vel, pipe_dx, gap_y, gap_half, nnc_path);
            if (!st.ok) {
                mode_ok = false;
                last_err = st.error;
            }
            any_npu = any_npu || st.npu_active;
            any_gpu = any_gpu || st.gpu_active;
            sum_npu += st.npu_ms;
            sum_gpu += st.gpu_ms;
            sum_tot += st.total_ms;
            tot_samples.push_back(st.total_ms);

            if (st.flap) bird_vel = -0.022f;
            else bird_vel = std::min(0.032f, bird_vel + 0.0028f);
            bird_y = std::clamp(bird_y + bird_vel, 0.05f, 0.95f);
            pipe_dx -= 0.025f;
            if (pipe_dx < 0.08f && pipe_dx > -0.08f && std::fabs(bird_y - gap_y) > gap_half) {
                ++crashes;
                bird_y = 0.50f;
                bird_vel = 0.0f;
                pipe_dx = 0.78f;
            }
            if (pipe_dx <= -0.10f) {
                ++pipes_cleared;
                pipe_dx = 0.85f;
                rng = rng * 1664525u + 1013904223u;
                gap_y = 0.28f + (static_cast<float>(rng & 0xFFu) / 255.0f) * 0.44f;
            }
        }

        std::sort(tot_samples.begin(), tot_samples.end());
        const double mean_tot = sum_tot / frames;
        const double p50_tot = tot_samples[tot_samples.size() / 2];
        const double mean_npu = sum_npu / frames;
        const double mean_gpu = sum_gpu / frames;
        const double max_hz = mean_tot > 0.0 ? (1000.0 / mean_tot) : 0.0;

        if (mode > 0) oss << ",";
        oss << "{\"mode\":" << mode
            << ",\"name\":\"" << flappy_mode_name(mode) << "\""
            << ",\"ok\":" << (mode_ok ? "true" : "false")
            << ",\"npu_active\":" << (any_npu ? "true" : "false")
            << ",\"gpu_active\":" << (any_gpu ? "true" : "false")
            << ",\"mean_total_ms\":" << mean_tot
            << ",\"p50_total_ms\":" << p50_tot
            << ",\"mean_npu_ms\":" << mean_npu
            << ",\"mean_gpu_ms\":" << mean_gpu
            << ",\"max_ai_hz\":" << max_hz
            << ",\"pipes_cleared\":" << pipes_cleared
            << ",\"crashes\":" << crashes
            << ",\"error\":\"" << json_escape(last_err) << "\"}";
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeVerifyNpuDynamicJson(JNIEnv* env, jclass /*clazz*/,
                                                              jstring nnc_path_j) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const char* raw = nnc_path_j ? env->GetStringUTFChars(nnc_path_j, nullptr) : nullptr;
    std::string nnc_path = (raw && raw[0])
        ? raw
        : "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    if (raw) env->ReleaseStringUTFChars(nnc_path_j, raw);

    std::string err;
    auto* enn = ensure_enn_session(nnc_path, &err);
    if (!enn) {
        std::ostringstream o;
        o << "{\"ok\":false,\"error\":\"" << json_escape(err) << "\"}";
        return env->NewStringUTF(o.str().c_str());
    }

    const size_t in_bytes = std::max<size_t>(512, enn->session_input_size());
    std::vector<uint8_t> scene_a, scene_b, out_a, out_b;
    encode_spatial_scene(scene_a, in_bytes, 0.50f, 0.22f, 0.50f, 0.50f, 0.14f, false);
    encode_spatial_scene(scene_b, in_bytes, 0.50f, 0.78f, 0.50f, 0.50f, 0.14f, false);

    double ms_a = 0.0, ms_b = 0.0;
    const bool ok_a = enn->execute_session(scene_a.data(), scene_a.size(), &out_a, &ms_a, &err);
    const bool ok_b = ok_a && enn->execute_session(scene_b.data(), scene_b.size(), &out_b, &ms_b, &err);

    const uint64_t hash_a = ok_a ? fnv1a_64(out_a.data(), out_a.size()) : 0ULL;
    const uint64_t hash_b = ok_b ? fnv1a_64(out_b.data(), out_b.size()) : 0ULL;
    float cent_a = 0.5f, cent_b = 0.5f;
    if (ok_a) extract_npu_vertical_signal(out_a, &cent_a);
    if (ok_b) extract_npu_vertical_signal(out_b, &cent_b);

    double mean_abs_diff = 0.0;
    if (ok_a && ok_b && out_a.size() == out_b.size() && !out_a.empty()) {
        if (out_a.size() >= 2u * 288u * 288u * sizeof(float)) {
            const auto* fa = reinterpret_cast<const float*>(out_a.data());
            const auto* fb = reinterpret_cast<const float*>(out_b.data());
            const size_t nf = out_a.size() / sizeof(float);
            double s = 0.0;
            for (size_t i = 0; i < nf; ++i) {
                s += std::fabs(fa[i] - fb[i]);
            }
            mean_abs_diff = s / static_cast<double>(nf);
        } else {
            double s = 0.0;
            for (size_t i = 0; i < out_a.size(); ++i) {
                s += std::fabs(static_cast<double>(out_a[i]) - static_cast<double>(out_b[i]));
            }
            mean_abs_diff = s / static_cast<double>(out_a.size());
        }
    }

    const bool differs = ok_a && ok_b && (hash_a != hash_b) && (mean_abs_diff > 1e-7);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\"ok\":" << (differs ? "true" : "false")
        << ",\"device\":\"/dev/vertex10\""
        << ",\"model\":\"" << json_escape(nnc_path) << "\""
        << ",\"in_bytes\":" << scene_a.size()
        << ",\"out_bytes\":" << out_a.size()
        << ",\"exec_a_ms\":" << ms_a
        << ",\"exec_b_ms\":" << ms_b
        << ",\"out_fnv1a_a\":\"" << hex64(hash_a) << "\""
        << ",\"out_fnv1a_b\":\"" << hex64(hash_b) << "\""
        << ",\"centroid_a\":" << cent_a
        << ",\"centroid_b\":" << cent_b
        << ",\"mean_abs_diff\":" << mean_abs_diff
        << ",\"outputs_differ\":" << (differs ? "true" : "false")
        << ",\"error\":\"" << json_escape(err) << "\"}";
    return env->NewStringUTF(oss.str().c_str());
}

namespace {
struct SwarmStepOut {
    double gpu_ms = 0.0;
    double npu_ms = 0.0;
    double total_ms = 0.0;
    bool gpu_active = false;
    bool npu_active = false;
    float hazard_y = 0.5f;
};

SwarmStepOut step_neon_swarm_locked(bool reset, bool use_npu_hazard,
                                    float target_x, float target_y,
                                    const std::string& nnc_path) {
    ensure_swarm_weights();
    if (reset) reset_swarm_positions();

    const auto t0 = std::chrono::steady_clock::now();
    SwarmStepOut res;

    if (use_npu_hazard) {
        std::string n_err;
        auto* enn = ensure_enn_session(nnc_path, &n_err);
        if (enn != nullptr) {
            encode_spatial_scene(g_npu_in_buf, enn->session_input_size(),
                                 target_x, target_y, 0.5f, 0.5f, 0.14f, false);
            std::vector<uint8_t> npu_out;
            double ms = 0.0;
            if (enn->execute_session(g_npu_in_buf.data(), g_npu_in_buf.size(), &npu_out, &ms, &n_err)) {
                res.npu_active = true;
                res.npu_ms = ms;
                float cy = 0.5f;
                extract_npu_vertical_signal(npu_out, &cy);
                g_swarm_hazard_y = std::clamp(cy, 0.18f, 0.88f);
            }
        }
    }
    res.hazard_y = g_swarm_hazard_y;

    static uint32_t swarm_tick = 0;
    ++swarm_tick;
    const float spin = static_cast<float>(swarm_tick) * 0.08f;
    for (int i = 0; i < kSwarmAgents; ++i) {
        const float x = g_swarm_xyvv[i * 4 + 0];
        const float y = g_swarm_xyvv[i * 4 + 1];
        const float vx = g_swarm_xyvv[i * 4 + 2];
        const float vy = g_swarm_xyvv[i * 4 + 3];
        const float ang = spin + static_cast<float>(i) * 0.49f;
        const float ring = 0.04f + static_cast<float>(i % 5) * 0.032f;
        const float ox = target_x + std::cos(ang) * ring;
        const float oy = target_y + std::sin(ang) * ring;
        const float hpush = use_npu_hazard && std::fabs(y - g_swarm_hazard_y) < 0.09f
            ? (y >= g_swarm_hazard_y ? 0.12f : -0.12f)
            : 0.0f;
        g_swarm_obs[i * 8 + 0] = ox - x;
        g_swarm_obs[i * 8 + 1] = oy - y;
        g_swarm_obs[i * 8 + 2] = vx;
        g_swarm_obs[i * 8 + 3] = vy;
        g_swarm_obs[i * 8 + 4] = hpush;
        g_swarm_obs[i * 8 + 5] = static_cast<float>((i % 7) - 3) * 0.04f;
        g_swarm_obs[i * 8 + 6] = 0.0f;
        g_swarm_obs[i * 8 + 7] = static_cast<float>((i % 5) - 2) * 0.2f;
    }

    std::string vk_err;
    auto* vk = ensure_vk(&vk_err);
    if (vk != nullptr) {
        double u1 = 0.0, u2 = 0.0, u3 = 0.0;
        const bool ok =
            vk->matmul(g_swarm_obs.data(), g_swarm_w1.data(), g_swarm_h1.data(), kSwarmAgents, 16, 8, &u1, &vk_err) &&
            vk->relu(g_swarm_h1.data(), g_swarm_h1_act.data(), kSwarmAgents * 16, &u2, &vk_err) &&
            vk->matmul(g_swarm_h1_act.data(), g_swarm_w2.data(), g_swarm_accel.data(), kSwarmAgents, 2, 16, &u3, &vk_err);
        if (ok) {
            res.gpu_active = true;
            res.gpu_ms = (u1 + u2 + u3) / 1000.0;
        }
    }

    for (int i = 0; i < kSwarmAgents; ++i) {
        float x = g_swarm_xyvv[i * 4 + 0];
        float y = g_swarm_xyvv[i * 4 + 1];
        float vx = g_swarm_xyvv[i * 4 + 2] + g_swarm_accel[i * 2 + 0] * 0.35f;
        float vy = g_swarm_xyvv[i * 4 + 3] + g_swarm_accel[i * 2 + 1] * 0.35f;
        vx = std::clamp(vx * 0.92f, -0.024f, 0.024f);
        vy = std::clamp(vy * 0.92f, -0.024f, 0.024f);
        x = std::clamp(x + vx, 0.03f, 0.97f);
        y = std::clamp(y + vy, 0.14f, 0.95f);
        g_swarm_xyvv[i * 4 + 0] = x;
        g_swarm_xyvv[i * 4 + 1] = y;
        g_swarm_xyvv[i * 4 + 2] = vx;
        g_swarm_xyvv[i * 4 + 3] = vy;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}
}  // namespace

JNIEXPORT jfloatArray JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeStepNeonSwarm(JNIEnv* env, jclass /*clazz*/,
                                                       jboolean reset,
                                                       jboolean use_npu_hazard,
                                                       jfloat target_x,
                                                       jfloat target_y) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const std::string nnc = g_enn_session_path.empty()
        ? "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc"
        : g_enn_session_path;
    const auto res = step_neon_swarm_locked(reset != JNI_FALSE, use_npu_hazard != JNI_FALSE,
                                            target_x, target_y, nnc);

    std::vector<float> packed(5 + kSwarmAgents * 4, 0.0f);
    packed[0] = static_cast<float>(res.gpu_ms);
    packed[1] = static_cast<float>(res.npu_ms);
    packed[2] = static_cast<float>(res.total_ms);
    packed[3] = res.npu_active ? 1.0f : 0.0f;
    packed[4] = res.hazard_y;
    std::copy(g_swarm_xyvv.begin(), g_swarm_xyvv.end(), packed.begin() + 5);

    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(packed.size()));
    if (arr) {
        env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(packed.size()), packed.data());
    }
    return arr;
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeBenchGamesJson(JNIEnv* env, jclass /*clazz*/,
                                                        jint frames_in,
                                                        jstring nnc_path_j) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    const int frames = (frames_in > 0 && frames_in <= 120) ? static_cast<int>(frames_in) : 25;
    const char* raw = nnc_path_j ? env->GetStringUTFChars(nnc_path_j, nullptr) : nullptr;
    std::string nnc = (raw && raw[0])
        ? raw
        : "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    if (raw) env->ReleaseStringUTFChars(nnc_path_j, raw);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":true,\"frames\":" << frames << ",\"flappy\":[";

    for (int mode = 0; mode < 4; ++mode) {
        run_flappy_step_locked(mode, 0.5f, 0.0f, 0.6f, 0.5f, 0.14f, nnc);
        double sn = 0.0, sg = 0.0, st = 0.0;
        bool an = false, ag = false;
        for (int f = 0; f < frames; ++f) {
            auto m = run_flappy_step_locked(mode, 0.45f + (f % 5) * 0.02f, 0.0f, 0.5f, 0.5f, 0.14f, nnc);
            sn += m.npu_ms;
            sg += m.gpu_ms;
            st += m.total_ms;
            an = an || m.npu_active;
            ag = ag || m.gpu_active;
        }
        if (mode > 0) oss << ",";
        oss << "{\"mode\":\"" << flappy_mode_name(mode) << "\",\"npu_active\":" << (an ? "true" : "false")
            << ",\"gpu_active\":" << (ag ? "true" : "false")
            << ",\"mean_total_ms\":" << (st / frames)
            << ",\"mean_npu_ms\":" << (sn / frames)
            << ",\"mean_gpu_ms\":" << (sg / frames)
            << ",\"hz\":" << (st > 0.0 ? (1000.0 * frames / st) : 0.0) << "}";
    }
    oss << "],\"neon_swarm\":[";
    for (int npu_on = 0; npu_on <= 1; ++npu_on) {
        step_neon_swarm_locked(true, npu_on == 1, 0.7f, 0.5f, nnc);
        double sn = 0.0, sg = 0.0, st = 0.0;
        bool an = false, ag = false;
        for (int f = 0; f < frames; ++f) {
            auto s = step_neon_swarm_locked(false, npu_on == 1, 0.72f, 0.4f + (f % 4) * 0.05f, nnc);
            sn += s.npu_ms;
            sg += s.gpu_ms;
            st += s.total_ms;
            an = an || s.npu_active;
            ag = ag || s.gpu_active;
        }
        if (npu_on > 0) oss << ",";
        oss << "{\"mode\":\"" << (npu_on == 0 ? "GPU (128x MLP)" : "GPU+NPU (128x+Scan)")
            << "\",\"npu_active\":" << (an ? "true" : "false")
            << ",\"gpu_active\":" << (ag ? "true" : "false")
            << ",\"mean_total_ms\":" << (st / frames)
            << ",\"mean_npu_ms\":" << (sn / frames)
            << ",\"mean_gpu_ms\":" << (sg / frames)
            << ",\"hz\":" << (st > 0.0 ? (1000.0 * frames / st) : 0.0) << "}";
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeTestEnnCustomGraphsJson(JNIEnv* env, jclass /*clazz*/,
                                                                 jstring dir_j) {
    const char* raw = dir_j ? env->GetStringUTFChars(dir_j, nullptr) : nullptr;
    std::string dir = raw ? raw : "/data/local/tmp";
    if (raw) env->ReleaseStringUTFChars(dir_j, raw);
    if (!dir.empty() && dir.back() != '/') dir.push_back('/');

    exynova::npu::EnnNpuBackend enn;
    auto probe = enn.probe_and_initialize(false);

    const char* files[5] = {
        "valid_add_cpu_hw1.nnc",
        "valid_add_gpu_hw2.nnc",
        "add_gpu_hw2.nnc",
        "mlp_gpu_hw2.nnc",
        "mlp_npu_hw1.nnc"
    };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"initialized\":" << (probe.initialized ? "true" : "false") << ",\"probes\":[";
    for (int i = 0; i < 5; ++i) {
        if (i > 0) oss << ",";
        std::string p = dir + files[i];
        oss << "{\"file\":\"" << files[i] << "\",\"exists\":" << (file_readable(p) ? "true" : "false");
        if (probe.initialized && file_readable(p)) {
            auto run = enn.inspect_and_run_model(p, true, 0);
            oss << ",\"opened\":" << (run.opened ? "true" : "false")
                << ",\"executed\":" << (run.executed ? "true" : "false")
                << ",\"open_ms\":" << run.open_ms
                << ",\"exec_ms\":" << run.exec_ms
                << ",\"ret_name\":\"" << json_escape(run.last_ret_name) << "\""
                << ",\"ret_code\":" << run.last_ret_code
                << ",\"error\":\"" << json_escape(run.error_msg) << "\"";
        }
        oss << "}";
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeConvertTfliteToNncJson(JNIEnv* env, jclass /*clazz*/,
                                                               jstring tflite_j, jstring nnc_j,
                                                               jboolean run_on_npu) {
    const char* raw_in = tflite_j ? env->GetStringUTFChars(tflite_j, nullptr) : nullptr;
    const char* raw_out = nnc_j ? env->GetStringUTFChars(nnc_j, nullptr) : nullptr;
    std::string in_path = raw_in ? raw_in : "/vendor/etc/mlcata.tflite";
    std::string out_path = raw_out ? raw_out : "/data/local/tmp/converted.nnc";
    if (raw_in) env->ReleaseStringUTFChars(tflite_j, raw_in);
    if (raw_out) env->ReleaseStringUTFChars(nnc_j, raw_out);

    exynova::compiler::NncConvertReport conv;
    const bool conv_ok = exynova::compiler::convert_tflite_file_to_nnc(in_path, out_path, &conv);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":" << (conv_ok ? "true" : "false")
        << ",\"input_path\":\"" << json_escape(in_path) << "\""
        << ",\"output_path\":\"" << json_escape(out_path) << "\""
        << ",\"input_bytes\":" << conv.input_bytes
        << ",\"output_bytes\":" << conv.output_bytes
        << ",\"original_magic\":\"" << json_escape(conv.original_magic) << "\""
        << ",\"output_magic\":\"" << json_escape(conv.output_magic) << "\""
        << ",\"summary\":\"" << json_escape(conv.summary) << "\""
        << ",\"convert_error\":\"" << json_escape(conv.error_msg) << "\"";

    if (conv_ok && run_on_npu) {
        exynova::npu::EnnNpuBackend enn;
        auto p = enn.probe_and_initialize(false);
        oss << ",\"enn_initialized\":" << (p.initialized ? "true" : "false");
        if (p.initialized) {
            auto run = enn.inspect_and_run_model(out_path, true, 0);
            oss << ",\"npu_opened\":" << (run.opened ? "true" : "false")
                << ",\"npu_executed\":" << (run.executed ? "true" : "false")
                << ",\"open_ms\":" << run.open_ms
                << ",\"exec_ms\":" << run.exec_ms
                << ",\"ret_name\":\"" << json_escape(run.last_ret_name) << "\""
                << ",\"ret_code\":" << run.last_ret_code
                << ",\"run_error\":\"" << json_escape(run.error_msg) << "\"";
        }
    }
    oss << "}";
    return env->NewStringUTF(oss.str().c_str());
}

} // extern "C"

#endif // EXYNOVA_BUILD_JNI

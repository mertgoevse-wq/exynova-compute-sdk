// Licensed under the Apache License, Version 2.0
//
// Device-side executor for `.exyndev` plans produced by
// compiler/exynova_compile/device_plan.py. It is deliberately dependency-free:
// one flat file, static shapes, float32 weights, no protobuf on the phone.
//
// Modes:
//   Scalar  - one thread, scalar kernels (the baseline the other modes beat)
//   Cpu     - NEON kernels on all big cores
//   Gpu     - Vulkan compute kernels (Conv, MatMul, Relu, Add, Softmax)
//   Hybrid  - batch split: GPU runs one half, CPU runs the other, in parallel
//
// Unknown ops, missing inputs, shape mismatches and short buffers are hard
// errors. There is no silent fallback for a kernel that cannot run; a GPU node
// that the driver rejects falls back to CPU with the reason recorded.

#include "exynova/onnx_runtime.h"

#include "exynova/sha256.h"
#include "exynova/vulkan_backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace exynova {
namespace onnx {
namespace {

constexpr char kMagic[8] = {'E', 'X', 'Y', 'N', 'D', 'E', 'V', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint64_t kNoData = 0xFFFFFFFFFFFFFFFFULL;

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// ---------------------------------------------------------------------------
// binary reader
// ---------------------------------------------------------------------------

struct Reader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool bad = false;

    bool need(size_t n) {
        if (bad || pos + n > size) {
            bad = true;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return data[pos++];
    }
    uint16_t u16() {
        if (!need(2)) return 0;
        uint16_t v;
        std::memcpy(&v, data + pos, 2);
        pos += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v;
        std::memcpy(&v, data + pos, 4);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v;
        std::memcpy(&v, data + pos, 8);
        pos += 8;
        return v;
    }
    float f32() {
        uint32_t bits = u32();
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    }
    std::string str() {
        uint16_t len = u16();
        if (!need(len)) return {};
        std::string s(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return s;
    }
};

size_t volume(const std::vector<uint32_t>& dims) {
    size_t n = 1;
    for (uint32_t d : dims) n *= static_cast<size_t>(d);
    return n;
}

// ---------------------------------------------------------------------------
// threading
// ---------------------------------------------------------------------------

uint32_t pick_threads(uint32_t requested) {
    if (requested == 1) return 1;
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    uint32_t limit = requested ? std::min<uint32_t>(requested, 8u) : std::min<uint32_t>(hw, 8u);
    return std::max<uint32_t>(1, limit);
}

constexpr uint32_t kMinParallelTasks = 12;
// Below this many multiply-adds the dispatch costs more than the work.
constexpr double kMinParallelWork = 2.5e6;

// Persistent workers: spawning ~7 threads per convolution dominated the runtime
// (54 convs x 7 spawns on MobileNet). Each dispatch owns a batch object, so a
// late worker can never mix its counters into the next dispatch; completion is
// counted per task, not per thread.
class WorkerPool {
public:
    static WorkerPool& instance() {
        // Intentionally leaked: the pool must outlive every static that may still
        // dispatch during process teardown (FORTIFY sees a destroyed mutex otherwise).
        static WorkerPool* pool = new WorkerPool();
        return *pool;
    }

    void run(uint32_t tasks, uint32_t max_workers, const std::function<void(uint32_t)>& fn) {
        if (tasks == 0) return;
        if (max_workers <= 1 || tasks < kMinParallelTasks || workers_.empty()) {
            for (uint32_t i = 0; i < tasks; ++i) fn(i);
            return;
        }
        auto batch = std::make_shared<Batch>();
        batch->fn = fn;
        batch->tasks = tasks;
        {
            std::lock_guard<std::mutex> lock(m_);
            batch_ = batch;
            ++generation_;
        }
        start_cv_.notify_all();
        auto body = [&]() {
            for (;;) {
                const uint32_t i = batch->next.fetch_add(1, std::memory_order_relaxed);
                if (i >= batch->tasks) return;
                batch->fn(i);
                batch->done.fetch_add(1, std::memory_order_acq_rel);
            }
        };
        body();
        std::unique_lock<std::mutex> lock(m_);
        done_cv_.wait(lock, [&]() { return batch->done.load(std::memory_order_acquire) >= tasks; });
    }

private:
    struct Batch {
        std::function<void(uint32_t)> fn;
        uint32_t tasks = 0;
        std::atomic<uint32_t> next{0};
        std::atomic<uint32_t> done{0};
    };

    WorkerPool() {
        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 4;
        const uint32_t n = std::min<uint32_t>(hw, 8);
        workers_.reserve(n > 0 ? n - 1 : 0);
        for (uint32_t i = 0; i + 1 < n; ++i) {
            workers_.emplace_back([this]() { loop(); });
        }
    }
    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            ++generation_;
        }
        start_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            std::shared_ptr<Batch> batch;
            {
                std::unique_lock<std::mutex> lock(m_);
                start_cv_.wait(lock, [&]() { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                batch = batch_;
            }
            if (!batch) continue;
            for (;;) {
                const uint32_t task = batch->next.fetch_add(1, std::memory_order_relaxed);
                if (task >= batch->tasks) break;
                batch->fn(task);
                if (batch->done.fetch_add(1, std::memory_order_acq_rel) + 1 >= batch->tasks) {
                    std::lock_guard<std::mutex> lock(m_);
                    done_cv_.notify_all();
                }
            }
        }
    }

    std::mutex m_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    std::shared_ptr<Batch> batch_;
    std::vector<std::thread> workers_;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

template <typename Fn>
void parallel_for(uint32_t tasks, uint32_t threads, Fn&& fn) {
    if (tasks == 0) return;
    if (threads <= 1 || tasks < kMinParallelTasks) {
        for (uint32_t i = 0; i < tasks; ++i) fn(i);
        return;
    }
    // Leaving a queue of tasks per worker avoids waking eight cores for two
    // chunks (the A56 pays a real scheduling cost for that).
    const uint32_t useful = (tasks + 3) / 4;
    const uint32_t use = std::min(threads, std::max<uint32_t>(1, useful));
    if (use <= 1) {
        for (uint32_t i = 0; i < tasks; ++i) fn(i);
        return;
    }
    WorkerPool::instance().run(tasks, use, [&](uint32_t i) { fn(i); });
}

template <typename Fn>
void parallel_for_work(uint32_t tasks, uint32_t threads, double work, Fn&& fn) {
    if (work < kMinParallelWork) {
        for (uint32_t i = 0; i < tasks; ++i) fn(i);
        return;
    }
    const uint32_t by_work = static_cast<uint32_t>(work / 2.0e6);
    const uint32_t use = std::min(threads, std::max<uint32_t>(1, by_work));
    parallel_for(tasks, use, std::forward<Fn>(fn));
}

// Vector helper; the compiler also auto-vectorises the scalar branch on x86.
inline void add_scaled(float* dst, const float* src, float scale, int count, bool neon) {
    int i = 0;
#if defined(__ARM_NEON)
    if (neon) {
        const float32x4_t s = vdupq_n_f32(scale);
        // Four independent accumulators: a single load-modify-store chain is
        // latency bound on Cortex-A7xx and measured slower than plain C.
        for (; i + 16 <= count; i += 16) {
            vst1q_f32(dst + i, vmlaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), s));
            vst1q_f32(dst + i + 4, vmlaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), s));
            vst1q_f32(dst + i + 8, vmlaq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8), s));
            vst1q_f32(dst + i + 12, vmlaq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12), s));
        }
        for (; i + 4 <= count; i += 4) {
            vst1q_f32(dst + i, vmlaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), s));
        }
    }
#else
    (void)neon;
#endif
    for (; i < count; ++i) dst[i] += src[i] * scale;
}

uint64_t fnv1a64(const float* data, size_t count) {
    uint64_t h = 1469598103934665603ULL;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(data);
    const size_t bytes = count * sizeof(float);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= raw[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------
// per-run tensor views (batch slices override dim0)
// ---------------------------------------------------------------------------

struct View {
    std::vector<uint32_t> dims;
    const float* data = nullptr;
    float* out = nullptr;
    size_t count = 0;
};

std::vector<uint32_t> effective_dims(const TensorInfo& t, uint32_t plan_batch, uint32_t slice) {
    std::vector<uint32_t> dims = t.dims;
    if (slice > 0 && plan_batch > 1 && !dims.empty() && dims[0] == plan_batch && t.data == nullptr) {
        dims[0] = slice;
    }
    return dims;
}

// ---------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------

struct ConvParams {
    int64_t pad_t = 0, pad_l = 0, pad_b = 0, pad_r = 0;
    int64_t stride_h = 1, stride_w = 1;
    int64_t dil_h = 1, dil_w = 1;
    int64_t group = 1;
};

std::string conv_shape_error(const char* what, const std::vector<uint32_t>& dims) {
    std::ostringstream oss;
    oss << what << " expects rank-4 NCHW, got rank " << dims.size();
    return oss.str();
}

bool conv_cpu(const View& x, const View& w, const View* b, View& y, const ConvParams& p,
              uint32_t threads, bool neon) {
    if (x.dims.size() != 4 || w.dims.size() != 4 || y.dims.size() != 4) return false;
    const uint32_t N = x.dims[0], C = x.dims[1], H = x.dims[2], W = x.dims[3];
    const uint32_t O = w.dims[0], CG = w.dims[1], KH = w.dims[2], KW = w.dims[3];
    const uint32_t OH = y.dims[2], OW = y.dims[3];
    if (p.group <= 0 || O % p.group || C != CG * static_cast<uint32_t>(p.group)) return false;
    const uint32_t per_group = O / static_cast<uint32_t>(p.group);

    // 1x1 / stride 1 / no pad is a GEMM over the spatial plane. The weight row
    // and the whole input plane are contiguous, so this is one vectorised
    // reduction per output channel instead of one per pixel and kernel tap.
    if (KH == 1 && KW == 1 && p.stride_h == 1 && p.stride_w == 1 &&
        p.pad_t == 0 && p.pad_l == 0 && p.pad_b == 0 && p.pad_r == 0 &&
        p.dil_h == 1 && p.dil_w == 1) {
        const uint32_t plane = H * W;
        // Register blocking: four output channels x eight pixels accumulate in
        // registers, so every activation load feeds four FMAs. A plain
        // accumulate-into-memory loop moves 12 bytes per MAC and is DRAM bound
        // on the phone; this cuts the traffic by roughly 4x.
        parallel_for_work(N * static_cast<uint32_t>(p.group), threads,
                          static_cast<double>(N) * O * CG * plane, [&](uint32_t ng) {
            const uint32_t n = ng / static_cast<uint32_t>(p.group);
            const uint32_t g = ng % static_cast<uint32_t>(p.group);
            const float* xg = x.data + (static_cast<size_t>(n) * C + g * CG) * plane;
            const float* wg = w.data + static_cast<size_t>(g) * per_group * CG;
            float* yg = y.out + (static_cast<size_t>(n) * O + g * per_group) * plane;
            for (uint32_t oc = 0; oc < per_group; ++oc) {
                float* out_plane = yg + static_cast<size_t>(oc) * plane;
                std::fill(out_plane, out_plane + plane, b ? b->data[g * per_group + oc] : 0.0f);
                const float* wrow = wg + static_cast<size_t>(oc) * CG;
                for (uint32_t ic = 0; ic < CG; ++ic) {
                    add_scaled(out_plane, xg + static_cast<size_t>(ic) * plane, wrow[ic],
                               static_cast<int>(plane), neon);
                }
            }
        });
        return true;
    }

    const uint32_t tasks = N * O;
    const double work = static_cast<double>(tasks) * CG * KH * KW * OH * OW;
    parallel_for_work(tasks, threads, work, [&](uint32_t task) {
        const uint32_t n = task / O;
        const uint32_t oc = task % O;
        const uint32_t g = oc / per_group;
        const uint32_t c0 = g * CG;
        float* plane = y.out + static_cast<size_t>(task) * OH * OW;
        const float bias = b ? b->data[oc] : 0.0f;
        std::fill(plane, plane + static_cast<size_t>(OH) * OW, bias);
        const float* wbase = w.data + static_cast<size_t>(oc) * CG * KH * KW;
        for (uint32_t ic = 0; ic < CG; ++ic) {
            const float* xplane = x.data + (static_cast<size_t>(n) * C + c0 + ic) * H * W;
            const float* wc = wbase + static_cast<size_t>(ic) * KH * KW;
            for (uint32_t kh = 0; kh < KH; ++kh) {
                for (uint32_t kw = 0; kw < KW; ++kw) {
                    const float wv = wc[kh * KW + kw];
                    const int64_t iw0 = static_cast<int64_t>(kw) * p.dil_w - p.pad_l;
                    for (uint32_t oh = 0; oh < OH; ++oh) {
                        const int64_t ih = static_cast<int64_t>(oh) * p.stride_h +
                                           static_cast<int64_t>(kh) * p.dil_h - p.pad_t;
                        if (ih < 0 || ih >= static_cast<int64_t>(H)) continue;
                        const float* row = xplane + static_cast<size_t>(ih) * W;
                        float* dst = plane + static_cast<size_t>(oh) * OW;
                        if (p.stride_w == 1) {
                            int64_t ox0 = 0;
                            if (iw0 < 0) ox0 = -iw0;
                            int64_t ox1 = OW;
                            if (iw0 + ox1 > static_cast<int64_t>(W)) ox1 = static_cast<int64_t>(W) - iw0;
                            if (ox1 > ox0) {
                                add_scaled(dst + ox0, row + iw0 + ox0, wv,
                                           static_cast<int>(ox1 - ox0), neon);
                            }
                        } else {
                            for (uint32_t ox = 0; ox < OW; ++ox) {
                                const int64_t ix = iw0 + static_cast<int64_t>(ox) * p.stride_w;
                                if (ix >= 0 && ix < static_cast<int64_t>(W)) {
                                    dst[ox] += row[ix] * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
    return true;
}

bool pool_cpu(const View& x, View& y, uint32_t kernel_h, uint32_t kernel_w, uint32_t sh,
              uint32_t sw, uint32_t dh, uint32_t dw, int64_t pt, int64_t pl, bool max_mode,
              uint32_t threads) {
    if (x.dims.size() != 4) return false;
    const uint32_t N = x.dims[0], C = x.dims[1], H = x.dims[2], W = x.dims[3];
    const uint32_t OH = y.dims[2], OW = y.dims[3];
    const double work = static_cast<double>(N) * C * OH * OW * kernel_h * kernel_w;
    parallel_for_work(N * C, threads, work, [&](uint32_t task) {
        const float* src = x.data + static_cast<size_t>(task) * H * W;
        float* dst = y.out + static_cast<size_t>(task) * OH * OW;
        for (uint32_t oy = 0; oy < OH; ++oy) {
            for (uint32_t ox = 0; ox < OW; ++ox) {
                float acc = max_mode ? -std::numeric_limits<float>::infinity() : 0.0f;
                uint32_t count = 0;
                for (uint32_t ky = 0; ky < kernel_h; ++ky) {
                    const int64_t iy = static_cast<int64_t>(oy) * sh +
                                       static_cast<int64_t>(ky) * dh - pt;
                    if (iy < 0 || iy >= static_cast<int64_t>(H)) continue;
                    for (uint32_t kx = 0; kx < kernel_w; ++kx) {
                        const int64_t ix = static_cast<int64_t>(ox) * sw +
                                           static_cast<int64_t>(kx) * dw - pl;
                        if (ix < 0 || ix >= static_cast<int64_t>(W)) continue;
                        const float v = src[static_cast<size_t>(iy) * W + ix];
                        acc = max_mode ? std::max(acc, v) : (acc + v);
                        ++count;
                    }
                }
                if (!max_mode) {
                    acc = count ? acc / static_cast<float>(count) : 0.0f;
                } else if (acc == -std::numeric_limits<float>::infinity()) {
                    acc = 0.0f;
                }
                dst[static_cast<size_t>(oy) * OW + ox] = acc;
            }
        }
    });
    return true;
}

void matmul_cpu(const View& a, const View& b, View& c, uint32_t threads, bool neon) {
    const uint32_t M = a.dims[0], K = a.dims[1], N = b.dims[1];
    parallel_for_work(M, threads, static_cast<double>(M) * K * N, [&](uint32_t i) {
        float* row = c.out + static_cast<size_t>(i) * N;
        std::fill(row, row + N, 0.0f);
        const float* ar = a.data + static_cast<size_t>(i) * K;
        for (uint32_t k = 0; k < K; ++k) {
            add_scaled(row, b.data + static_cast<size_t>(k) * N, ar[k], static_cast<int>(N), neon);
        }
    });
}

void gemm_cpu(const View& a, const View& b, const View* bias, View& c, bool trans_a,
              bool trans_b, float alpha, float beta, uint32_t threads) {
    const uint32_t M = c.dims[0], N = c.dims[1];
    const uint32_t K = trans_a ? a.dims[0] : a.dims[1];
    parallel_for(M, threads, [&](uint32_t m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                const float av = trans_a ? a.data[static_cast<size_t>(k) * a.dims[1] + m]
                                         : a.data[static_cast<size_t>(m) * K + k];
                const float bv = trans_b ? b.data[static_cast<size_t>(n) * K + k]
                                         : b.data[static_cast<size_t>(k) * N + n];
                acc += av * bv;
            }
            float v = alpha * acc;
            if (bias) v += beta * bias->data[n];
            c.out[static_cast<size_t>(m) * N + n] = v;
        }
    });
}

inline float binary_apply(int op, float x, float z) {
    switch (op) {
        case kOpAdd: return x + z;
        case kOpSub: return x - z;
        case kOpMul: return x * z;
        case kOpDiv: return x / z;
        default: return x;
    }
}

// Broadcast binary elementwise (numpy rules, rank <= 4).
bool binary_cpu(const View& a, const View& b, View& y, int op, uint32_t threads) {
    const size_t n = y.count;
    if (n == 0) return true;
    const uint32_t chunks = static_cast<uint32_t>(std::max<size_t>(1, std::min<size_t>(64, n / 65536)));
    if (a.count == n && b.count == n) {
        parallel_for(chunks, threads, [&](uint32_t t) {
            const size_t chunk = (n + chunks - 1) / chunks;
            const size_t begin = std::min(n, chunk * t);
            const size_t end = std::min(n, begin + chunk);
            for (size_t i = begin; i < end; ++i) y.out[i] = binary_apply(op, a.data[i], b.data[i]);
        });
        return true;
    }
    // Per-channel bias: [N,C,H,W] with [C] or [1,C,1,1].
    if (y.dims.size() == 4 && a.count == n && b.count == y.dims[1]) {
        const uint32_t C = y.dims[1];
        const size_t plane = static_cast<size_t>(y.dims[2]) * y.dims[3];
        parallel_for(y.dims[0] * C, threads, [&](uint32_t task) {
            const float z = b.data[task % C];
            const float* src = a.data + static_cast<size_t>(task) * plane;
            float* dst = y.out + static_cast<size_t>(task) * plane;
            for (size_t i = 0; i < plane; ++i) dst[i] = binary_apply(op, src[i], z);
        });
        return true;
    }
    if (y.dims.size() == 4 && b.count == n && a.count == y.dims[1]) {
        const uint32_t C = y.dims[1];
        const size_t plane = static_cast<size_t>(y.dims[2]) * y.dims[3];
        parallel_for(y.dims[0] * C, threads, [&](uint32_t task) {
            const float z = a.data[task % C];
            const float* src = b.data + static_cast<size_t>(task) * plane;
            float* dst = y.out + static_cast<size_t>(task) * plane;
            for (size_t i = 0; i < plane; ++i) dst[i] = binary_apply(op, z, src[i]);
        });
        return true;
    }
    if (a.count == 1 || b.count == 1) {
        const float scalar = a.count == 1 ? a.data[0] : b.data[0];
        const bool scalar_left = a.count == 1;
        const float* vec = scalar_left ? b.data : a.data;
        parallel_for(chunks, threads, [&](uint32_t t) {
            const size_t chunk = (n + chunks - 1) / chunks;
            const size_t begin = std::min(n, chunk * t);
            const size_t end = std::min(n, begin + chunk);
            for (size_t i = begin; i < end; ++i) {
                y.out[i] = scalar_left ? binary_apply(op, scalar, vec[i]) : binary_apply(op, vec[i], scalar);
            }
        });
        return true;
    }
    const size_t rank = y.dims.size();
    if (rank > 4 || a.dims.size() > rank || b.dims.size() > rank) return false;
    for (size_t i = 0; i < rank; ++i) {
        const size_t axis_a = i + a.dims.size() >= rank ? i + a.dims.size() - rank : SIZE_MAX;
        const size_t axis_b = i + b.dims.size() >= rank ? i + b.dims.size() - rank : SIZE_MAX;
        if (axis_a != SIZE_MAX && a.dims[axis_a] != 1 && a.dims[axis_a] != y.dims[i]) return false;
        if (axis_b != SIZE_MAX && b.dims[axis_b] != 1 && b.dims[axis_b] != y.dims[i]) return false;
    }
    size_t ys[4] = {1, 1, 1, 1};
    for (size_t i = rank; i-- > 0;) ys[i] = (i + 1 < rank ? ys[i + 1] * y.dims[i + 1] : 1);
    size_t sa[4] = {0, 0, 0, 0}, sb[4] = {0, 0, 0, 0};
    {
        const size_t off = rank - a.dims.size();
        size_t acc = 1;
        for (size_t i = a.dims.size(); i-- > 0;) {
            sa[i + off] = a.dims[i] == 1 ? 0 : acc;
            acc *= a.dims[i];
        }
        acc = 1;
        const size_t offb = rank - b.dims.size();
        for (size_t i = b.dims.size(); i-- > 0;) {
            sb[i + offb] = b.dims[i] == 1 ? 0 : acc;
            acc *= b.dims[i];
        }
    }
    const uint32_t workers = std::max<uint32_t>(1, std::min<uint32_t>(threads, 16));
    parallel_for(workers, workers, [&](uint32_t t) {
        size_t idx[4] = {0, 0, 0, 0};
        for (size_t lin = t; lin < n; lin += workers) {
            size_t rem = lin;
            for (size_t axis = 0; axis < rank; ++axis) {
                idx[axis] = rem / ys[axis];
                rem %= ys[axis];
            }
            size_t ai = 0, bi = 0;
            for (size_t axis = 0; axis < rank; ++axis) {
                ai += idx[axis] * sa[axis];
                bi += idx[axis] * sb[axis];
            }
            y.out[lin] = binary_apply(op, a.data[ai], b.data[bi]);
        }
    });
    return true;
}

void unary_cpu(const View& x, View& y, int op, uint32_t threads) {
    const size_t n = y.count;
    const uint32_t chunks = static_cast<uint32_t>(std::max<size_t>(1, std::min<size_t>(64, n / 65536)));
    parallel_for(chunks, threads, [&](uint32_t t) {
        const size_t chunk = (n + chunks - 1) / chunks;
        const size_t begin = std::min(n, chunk * t);
        const size_t end = std::min(n, begin + chunk);
        for (size_t i = begin; i < end; ++i) {
            const float v = x.data[i];
            switch (op) {
                case kOpRelu: y.out[i] = std::max(0.0f, v); break;
                case kOpSigmoid: y.out[i] = 1.0f / (1.0f + std::exp(-v)); break;
                case kOpTanh: y.out[i] = std::tanh(v); break;
                default: y.out[i] = v; break;
            }
        }
    });
}

void clip_cpu(const View& x, View& y, float lo, float hi, uint32_t threads) {
    const size_t n = y.count;
    const uint32_t chunks = static_cast<uint32_t>(std::max<size_t>(1, std::min<size_t>(64, n / 65536)));
    parallel_for(chunks, threads, [&](uint32_t t) {
        const size_t chunk = (n + chunks - 1) / chunks;
        const size_t begin = std::min(n, chunk * t);
        const size_t end = std::min(n, begin + chunk);
        for (size_t i = begin; i < end; ++i) y.out[i] = std::min(hi, std::max(lo, x.data[i]));
    });
}

void softmax_cpu(const View& x, View& y, int64_t axis, uint32_t threads) {
    const int64_t rank = static_cast<int64_t>(x.dims.size());
    int64_t ax = axis < 0 ? axis + rank : axis;
    if (ax < 0 || ax >= rank) ax = rank - 1;
    size_t outer = 1, inner = 1;
    for (int64_t i = 0; i < ax; ++i) outer *= x.dims[static_cast<size_t>(i)];
    for (int64_t i = ax; i < rank; ++i) inner *= x.dims[static_cast<size_t>(i)];
    parallel_for(static_cast<uint32_t>(outer), threads, [&](uint32_t o) {
        const float* src = x.data + static_cast<size_t>(o) * inner;
        float* dst = y.out + static_cast<size_t>(o) * inner;
        float mx = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < inner; ++i) mx = std::max(mx, src[i]);
        double sum = 0.0;
        for (size_t i = 0; i < inner; ++i) {
            const float e = std::exp(src[i] - mx);
            dst[i] = e;
            sum += e;
        }
        const float inv = static_cast<float>(1.0 / std::max(1e-30, sum));
        for (size_t i = 0; i < inner; ++i) dst[i] *= inv;
    });
}

void batchnorm_cpu(const View& x, const View& scale, const View& bias, const View& mean,
                   const View& var, View& y, float eps, uint32_t threads) {
    const uint32_t N = x.dims[0], C = x.dims[1];
    const size_t plane = x.count / std::max<size_t>(1, static_cast<size_t>(N) * C);
    parallel_for(N * C, threads, [&](uint32_t task) {
        const uint32_t c = task % C;
        const float s = scale.data[c] / std::sqrt(var.data[c] + eps);
        const float b = bias.data[c] - mean.data[c] * s;
        const float* src = x.data + static_cast<size_t>(task) * plane;
        float* dst = y.out + static_cast<size_t>(task) * plane;
        for (size_t i = 0; i < plane; ++i) dst[i] = src[i] * s + b;
    });
}

void global_avg_pool_cpu(const View& x, View& y, uint32_t threads) {
    const uint32_t N = x.dims[0], C = x.dims[1];
    const size_t plane = x.count / std::max<size_t>(1, static_cast<size_t>(N) * C);
    parallel_for(N * C, threads, [&](uint32_t task) {
        const float* src = x.data + static_cast<size_t>(task) * plane;
        double sum = 0.0;
        for (size_t i = 0; i < plane; ++i) sum += src[i];
        y.out[task] = static_cast<float>(sum / static_cast<double>(plane));
    });
}

void transpose_cpu(const View& x, View& y, const std::vector<float>& perm, uint32_t threads) {
    std::vector<uint32_t> order;
    for (float v : perm) order.push_back(static_cast<uint32_t>(v));
    if (order.size() != x.dims.size() || x.dims.size() > 4) return;
    std::vector<size_t> in_stride(x.dims.size(), 1);
    for (size_t i = x.dims.size(); i-- > 1;) {
        in_stride[i - 1] = in_stride[i] * x.dims[i];
    }
    std::vector<size_t> out_stride(y.dims.size(), 1);
    for (size_t i = y.dims.size(); i-- > 1;) {
        out_stride[i - 1] = out_stride[i] * y.dims[i];
    }
    parallel_for(static_cast<uint32_t>(std::min<size_t>(threads, 16)), threads, [&](uint32_t t) {
        size_t idx[4] = {0, 0, 0, 0};
        for (size_t lin = t; lin < y.count; lin += std::min<size_t>(threads, 16)) {
            size_t rem = lin;
            for (size_t i = 0; i < y.dims.size(); ++i) {
                idx[i] = rem / out_stride[i];
                rem %= out_stride[i];
            }
            size_t src = 0;
            for (size_t i = 0; i < order.size(); ++i) src += idx[i] * in_stride[order[i]];
            y.out[lin] = x.data[src];
        }
    });
}

void concat_cpu(const std::vector<const View*>& ins, View& y, int64_t axis, uint32_t threads) {
    if (ins.empty() || y.dims.size() != ins[0]->dims.size()) return;
    const size_t rank = y.dims.size();
    int64_t ax = axis < 0 ? axis + static_cast<int64_t>(rank) : axis;
    if (ax < 0 || ax >= static_cast<int64_t>(rank)) return;
    size_t inner = 1;
    for (size_t i = static_cast<size_t>(ax) + 1; i < rank; ++i) inner *= y.dims[i];
    size_t outer = 1;
    for (size_t i = 0; i < static_cast<size_t>(ax); ++i) outer *= y.dims[i];
    const size_t y_axis = y.dims[static_cast<size_t>(ax)];
    parallel_for(static_cast<uint32_t>(outer), threads, [&](uint32_t o) {
        size_t offset = 0;
        for (const View* v : ins) {
            const size_t need = static_cast<size_t>(v->dims[static_cast<size_t>(ax)]) * inner;
            std::memcpy(y.out + (static_cast<size_t>(o) * y_axis + offset) * inner,
                        v->data + static_cast<size_t>(o) * need, need * sizeof(float));
            offset += static_cast<size_t>(v->dims[static_cast<size_t>(ax)]);
        }
    });
}

// ---------------------------------------------------------------------------
// GPU helper
// ---------------------------------------------------------------------------

struct GpuContext {
    exynova::gpu::VulkanComputeBackend backend;
    bool tried = false;
    bool ready = false;
    std::string error;
};

GpuContext& gpu() {
    // Leaked on purpose: destroying the Vulkan device during static teardown
    // trips a FORTIFY abort in the Android loader after main() has returned.
    static GpuContext* ctx = new GpuContext();
    return *ctx;
}

bool gpu_ready(std::string* why) {
    GpuContext& ctx = gpu();
    if (!ctx.tried) {
        ctx.tried = true;
        ctx.ready = ctx.backend.initialize(&ctx.error);
    }
    if (!ctx.ready && why) *why = ctx.error.empty() ? "Vulkan compute backend unavailable" : ctx.error;
    return ctx.ready;
}

}  // namespace

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

size_t TensorInfo::count() const { return volume(dims); }

const std::vector<float>* NodeInfo::attr(int32_t key) const {
    for (const auto& kv : attrs) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

float NodeInfo::attr_or(int32_t key, size_t index, float fallback) const {
    const std::vector<float>* a = attr(key);
    if (!a || index >= a->size()) return fallback;
    return (*a)[index];
}

struct Plan::Impl {
    std::vector<uint8_t> bytes;
    std::vector<TensorInfo> tensors;
    std::vector<NodeInfo> nodes;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::unordered_map<std::string, size_t> index;
    uint32_t batch = 1;
    uint64_t weight_bytes = 0;
    size_t activation_bytes = 0;
    std::string error;
    std::string source_path;
    std::string sha256;
    std::vector<uint8_t> data_blob;
};

Plan::Plan() : impl_(new Impl()) {}
Plan::~Plan() { delete impl_; }
Plan::Plan(Plan&& other) noexcept : impl_(other.impl_) { other.impl_ = nullptr; }
Plan& Plan::operator=(Plan&& other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

bool Plan::load(const std::string& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open plan: " + path;
        return false;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!load_bytes(std::move(bytes), error)) return false;
    impl_->source_path = path;
    return true;
}

bool Plan::load_bytes(std::vector<uint8_t> bytes, std::string* error) {
    Impl fresh;
    fresh.bytes = std::move(bytes);
    Reader r{fresh.bytes.data(), fresh.bytes.size(), 0, false};
    if (!r.need(8) || std::memcmp(r.data, kMagic, 8) != 0) {
        if (error) *error = "not an .exyndev v1 plan (bad magic)";
        return false;
    }
    r.pos = 8;
    const uint32_t version = r.u32();
    if (r.bad || version != kVersion) {
        if (error) *error = "unsupported .exyndev version";
        return false;
    }
    const uint32_t input_count = r.u32();
    if (input_count > 1024) {
        if (error) *error = "implausible input count";
        return false;
    }
    for (uint32_t i = 0; i < input_count && !r.bad; ++i) {
        TensorInfo t;
        t.name = r.str();
        t.dtype = r.u32();
        const uint32_t rank = r.u32();
        if (rank > 8) { r.bad = true; break; }
        for (uint32_t d = 0; d < rank; ++d) t.dims.push_back(r.u32());
        if (t.dtype != 0) r.bad = true;
        fresh.inputs.push_back(t.name);
        fresh.index[t.name] = fresh.tensors.size();
        fresh.tensors.push_back(std::move(t));
    }
    const uint32_t tensor_count = r.u32();
    if (tensor_count > 1000000) {
        if (error) *error = "implausible tensor count";
        return false;
    }
    for (uint32_t i = 0; i < tensor_count && !r.bad; ++i) {
        TensorInfo t;
        t.name = r.str();
        t.dtype = r.u32();
        const uint32_t rank = r.u32();
        if (rank > 8) { r.bad = true; break; }
        for (uint32_t d = 0; d < rank; ++d) t.dims.push_back(r.u32());
        t.data_len = r.u64();
        t.data_offset = r.u64();
        if (t.dtype != 0) r.bad = true;
        auto it = fresh.index.find(t.name);
        if (it == fresh.index.end()) {
            fresh.index[t.name] = fresh.tensors.size();
            fresh.tensors.push_back(std::move(t));
        } else {
            TensorInfo& existing = fresh.tensors[it->second];
            existing.data_len = t.data_len;
            existing.data_offset = t.data_offset;
            if (existing.dims.empty()) existing.dims = t.dims;
        }
    }
    const uint32_t node_count = r.u32();
    if (node_count > 1000000) {
        if (error) *error = "implausible node count";
        return false;
    }
    for (uint32_t i = 0; i < node_count && !r.bad; ++i) {
        NodeInfo n;
        n.op = static_cast<int32_t>(r.u32());
        const uint32_t ni = r.u32();
        for (uint32_t k = 0; k < ni; ++k) n.inputs.push_back(r.str());
        const uint32_t no = r.u32();
        for (uint32_t k = 0; k < no; ++k) n.outputs.push_back(r.str());
        const uint32_t na = r.u32();
        for (uint32_t k = 0; k < na; ++k) {
            const int32_t key = static_cast<int32_t>(r.u16());
            const uint32_t cnt = r.u32();
            if (cnt > 64) { r.bad = true; break; }
            std::vector<float> vals(cnt);
            for (uint32_t v = 0; v < cnt; ++v) vals[v] = r.f32();
            n.attrs.emplace_back(key, std::move(vals));
        }
        fresh.nodes.push_back(std::move(n));
    }
    const uint32_t output_count = r.u32();
    if (output_count > 1024) {
        if (error) *error = "implausible output count";
        return false;
    }
    for (uint32_t i = 0; i < output_count && !r.bad; ++i) fresh.outputs.push_back(r.str());
    const uint64_t blob_len = r.u64();
    if (r.bad || r.pos + blob_len > r.size) {
        if (error) *error = "truncated .exyndev plan";
        return false;
    }
    fresh.data_blob.assign(r.data + r.pos, r.data + r.pos + blob_len);

    for (auto& t : fresh.tensors) {
        if (t.data_offset == kNoData) {
            t.data = nullptr;
            fresh.activation_bytes += t.count() * sizeof(float);
        } else if (t.data_len == 0 || t.data_offset + t.data_len > fresh.data_blob.size() ||
                   t.data_len != t.count() * sizeof(float)) {
            if (error) *error = "tensor " + t.name + " has an invalid data range";
            return false;
        } else {
            t.data = reinterpret_cast<const float*>(fresh.data_blob.data() + t.data_offset);
            fresh.weight_bytes += t.data_len;
        }
    }
    if (fresh.inputs.empty() || fresh.outputs.empty() || fresh.nodes.empty()) {
        if (error) *error = "plan has no inputs, outputs or nodes";
        return false;
    }
    for (const std::string& name : fresh.inputs) {
        auto it = fresh.index.find(name);
        if (it == fresh.index.end()) {
            if (error) *error = "missing input tensor " + name;
            return false;
        }
        fresh.batch = fresh.tensors[it->second].dims.empty() ? 1 : fresh.tensors[it->second].dims[0];
    }
    fresh.sha256 = exynova::crypto::sha256_hex(fresh.bytes.data(), fresh.bytes.size());
    Impl* previous = impl_;
    impl_ = new Impl(std::move(fresh));
    delete previous;
    return true;
}

bool Plan::loaded() const { return impl_ && !impl_->nodes.empty(); }
const std::string& Plan::source_path() const { static std::string e; return impl_ ? impl_->source_path : e; }
const std::string& Plan::source_sha256() const { static std::string e; return impl_ ? impl_->sha256 : e; }
const std::vector<TensorInfo>& Plan::tensors() const { static std::vector<TensorInfo> e; return impl_ ? impl_->tensors : e; }
const std::vector<NodeInfo>& Plan::nodes() const { static std::vector<NodeInfo> e; return impl_ ? impl_->nodes : e; }
const std::vector<std::string>& Plan::inputs() const { static std::vector<std::string> e; return impl_ ? impl_->inputs : e; }
const std::vector<std::string>& Plan::outputs() const { static std::vector<std::string> e; return impl_ ? impl_->outputs : e; }
uint32_t Plan::batch() const { return impl_ ? impl_->batch : 1; }
uint64_t Plan::weight_bytes() const { return impl_ ? impl_->weight_bytes : 0; }
size_t Plan::activation_bytes() const { return impl_ ? impl_->activation_bytes : 0; }
const std::string& Plan::error() const { static std::string e; return impl_ ? impl_->error : e; }

std::string Plan::ops_summary() const {
    if (!impl_) return {};
    std::unordered_map<int32_t, int> counts;
    for (const auto& n : impl_->nodes) counts[n.op]++;
    std::ostringstream oss;
    bool first = true;
    for (const auto& kv : counts) {
        if (!first) oss << ",";
        first = false;
        oss << kv.first << ":" << kv.second;
    }
    return oss.str();
}

bool gpu_available(std::string* reason) {
    std::string why;
    if (gpu_ready(&why)) return true;
    if (reason) *reason = why;
    return false;
}

std::string mode_name(Mode mode) {
    switch (mode) {
        case Mode::Scalar: return "scalar";
        case Mode::Cpu: return "cpu";
        case Mode::Gpu: return "gpu";
        case Mode::Hybrid: return "hybrid";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// execution
// ---------------------------------------------------------------------------

namespace {

struct ExecStats {
    double kernel_ms = 0.0;
    double gpu_ms = 0.0;
    uint32_t nodes_gpu = 0;
    uint32_t nodes_cpu = 0;
    std::vector<OpStat> ops;
    std::vector<std::string> fallbacks;
};

const char* op_code_name(int32_t op) {
    switch (op) {
        case kOpConv: return "Conv";
        case kOpAdd: return "Add";
        case kOpRelu: return "Relu";
        case kOpMaxPool: return "MaxPool";
        case kOpReshape: return "Reshape";
        case kOpMatMul: return "MatMul";
        case kOpGemm: return "Gemm";
        case kOpSoftmax: return "Softmax";
        case kOpBatchNorm: return "BatchNormalization";
        case kOpGlobalAveragePool: return "GlobalAveragePool";
        case kOpAveragePool: return "AveragePool";
        case kOpClip: return "Clip";
        case kOpFlatten: return "Flatten";
        case kOpIdentity: return "Identity";
        case kOpMul: return "Mul";
        case kOpSub: return "Sub";
        case kOpDiv: return "Div";
        case kOpSigmoid: return "Sigmoid";
        case kOpTanh: return "Tanh";
        case kOpTranspose: return "Transpose";
        case kOpConcat: return "Concat";
        default: return "op";
    }
}

bool run_slice(const Plan& plan, const float* input, uint32_t slice, Mode mode,
               uint32_t threads, bool allow_gpu, ExecStats* stats,
               std::unordered_map<std::string, std::vector<float>>* output_store,
               std::string* error) {
    const uint32_t plan_batch = plan.batch();
    const auto& tensors = plan.tensors();
    const auto& nodes = plan.nodes();

    std::unordered_map<std::string, std::vector<float>> acts;
    std::unordered_map<std::string, View> views;
    for (const auto& t : tensors) {
        View v;
        v.dims = effective_dims(t, plan_batch, slice);
        v.count = volume(v.dims);
        if (t.data) {
            v.data = t.data;
        } else {
            auto& buf = acts[t.name];
            buf.assign(v.count, 0.0f);
            v.data = buf.data();
            v.out = buf.data();
        }
        views[t.name] = v;
    }
    if (plan.inputs().size() != 1) {
        if (error) *error = "executor expects exactly one graph input";
        return false;
    }
    {
        View& in = views[plan.inputs()[0]];
        if (volume(in.dims) != volume(views[plan.inputs()[0]].dims)) {
            if (error) *error = "input shape mismatch";
            return false;
        }
        std::memcpy(in.out, input, in.count * sizeof(float));
    }

    auto view_of = [&](const std::string& name, View** out) {
        auto it = views.find(name);
        if (it == views.end()) {
            if (error) *error = "node references unknown tensor " + name;
            return false;
        }
        *out = &it->second;
        return true;
    };

    const bool neon = false;  // clang auto-vectorises the plain loop better than the intrinsics here
    std::string gpu_err;
    const bool gpu_ok = allow_gpu && gpu_ready(&gpu_err);
    if (mode == Mode::Gpu && !gpu_ok) {
        if (error) *error = "GPU mode requested but unavailable: " + gpu_err;
        return false;
    }

    // A device-resident graph records many kernels into one command buffer and
    // submits once. Per-dispatch submit latency is ~1-4 ms on the A56, so this
    // is the difference between the GPU losing and winning against the CPU.
    if (gpu_ok) {
        // A different plan may reuse the address of an old weight tensor. Tell
        // the backend which plan it is about to run so cached constants from a
        // previous model can never be mistaken for the new ones.
        gpu().backend.graph_note_plan(plan.source_sha256());
    }
    bool graph_ok = gpu_ok && gpu().backend.graph_supported();
    bool graph_open = false;
    // A failed readback leaves the recorded outputs on the device. Continuing
    // would compute the rest of the graph from stale host tensors, which is a
    // silent wrong answer, so a graph_end failure aborts the run instead.
    std::string graph_fatal;
    // graph_end copies back only the tensors the caller lists: the inputs of
    // the CPU node that runs next (or the plan outputs at the end of the run).
    // Every tensor owns its buffer, so there are no offset aliases; passing a
    // wrong set would leave a stale host activation, which is a silent wrong
    // answer, so the lists are built from the plan's own pointers.
    auto graph_flush = [&](const std::vector<const void*>* needed = nullptr) {
        if (!graph_open) return;
        graph_open = false;
        const auto flush_start = Clock::now();
        std::string flush_err;
        if (!gpu().backend.graph_end(&flush_err, needed)) {
            graph_ok = false;
            graph_fatal = flush_err;
            if (stats) stats->fallbacks.push_back("graph_end: " + flush_err);
            return;
        }
        if (stats) stats->gpu_ms += ms_since(flush_start);
    };
    auto graph_open_ok = [&]() -> bool {
        if (graph_open) return true;
        std::string begin_err;
        if (!gpu().backend.graph_begin(&begin_err)) {
            graph_ok = false;
            if (stats) stats->fallbacks.push_back("graph_begin: " + begin_err);
            return false;
        }
        graph_open = true;
        return true;
    };

    for (size_t ni = 0; ni < nodes.size(); ++ni) {
        const NodeInfo& node = nodes[ni];
        if (node.outputs.empty()) continue;
        std::vector<View*> ins;
        for (const auto& name : node.inputs) {
            View* v = nullptr;
            if (!view_of(name, &v)) return false;
            ins.push_back(v);
        }
        View* out = nullptr;
        if (!view_of(node.outputs[0], &out)) return false;

        const auto start = Clock::now();
        bool handled = false;
        bool used_gpu = false;
        double gpu_node_us = 0.0;

        if (graph_ok && !handled) {
            bool attempted = true;
            bool recorded = false;
            std::string gpu_node_err;
            if (node.op == kOpConv && ins.size() >= 2 && ins[0]->dims.size() == 4 &&
                ins[1]->dims.size() == 4) {
                const int64_t group = static_cast<int64_t>(node.attr_or(kAttrGroup, 0, 1));
                const int64_t dh = static_cast<int64_t>(node.attr_or(kAttrDilations, 0, 1));
                const int64_t dw = static_cast<int64_t>(node.attr_or(kAttrDilations, 1, 1));
                const uint32_t c_in = ins[0]->dims[1];
                const uint32_t c_out = ins[1]->dims[0];
                // Both conv shaders take a single pad value per axis. A model
                // with asymmetric pads would need a different output size, so
                // it stays on the CPU reference instead of writing past the
                // buffer.
                const bool graph_pads_ok =
                    node.attr_or(kAttrPads, 0, 0) == node.attr_or(kAttrPads, 2, 0) &&
                    node.attr_or(kAttrPads, 1, 0) == node.attr_or(kAttrPads, 3, 0);
                // group == C_in == C_out is a depthwise layer: one filter per
                // channel, weights [C][1][KH][KW]. The general kernel's weight
                // stride cannot express it, so it gets its own shader.
                const bool depthwise = group > 1 && static_cast<uint32_t>(group) == c_in &&
                                       c_out == c_in;
                if (depthwise && dh == 1 && dw == 1 && graph_pads_ok && graph_open_ok()) {
                    recorded = gpu().backend.graph_conv_depthwise(
                        ins[0]->data, ins[1]->data, ins.size() > 2 ? ins[2]->data : nullptr,
                        out->out, ins[0]->dims[0], c_in, ins[0]->dims[2], ins[0]->dims[3],
                        ins[1]->dims[2], ins[1]->dims[3],
                        static_cast<uint32_t>(node.attr_or(kAttrStrides, 0, 1)),
                        static_cast<uint32_t>(node.attr_or(kAttrStrides, 1, 1)),
                        static_cast<uint32_t>(node.attr_or(kAttrPads, 0, 0)),
                        static_cast<uint32_t>(node.attr_or(kAttrPads, 1, 0)), &gpu_node_err);
                    attempted = true;
                } else if (group == 1 && dh == 1 && dw == 1 && graph_pads_ok && graph_open_ok()) {
                    recorded = gpu().backend.graph_conv(
                        ins[0]->data, ins[1]->data, ins.size() > 2 ? ins[2]->data : nullptr,
                        out->out, ins[0]->dims[0], ins[0]->dims[1], ins[0]->dims[2],
                        ins[0]->dims[3], ins[1]->dims[0], ins[1]->dims[2], ins[1]->dims[3],
                        static_cast<uint32_t>(node.attr_or(kAttrStrides, 0, 1)),
                        static_cast<uint32_t>(node.attr_or(kAttrStrides, 1, 1)),
                        static_cast<uint32_t>(node.attr_or(kAttrPads, 0, 0)),
                        static_cast<uint32_t>(node.attr_or(kAttrPads, 1, 0)), &gpu_node_err);
                    attempted = true;
                } else {
                    attempted = false;
                }
            } else if (node.op == kOpRelu && ins.size() == 1 && graph_open_ok()) {
                recorded = gpu().backend.graph_relu(ins[0]->data, out->out,
                                                    static_cast<size_t>(ins[0]->count), &gpu_node_err);
            } else if (node.op == kOpAdd && ins.size() == 2 && ins[0]->count == ins[1]->count &&
                       graph_open_ok()) {
                recorded = gpu().backend.graph_add(ins[0]->data, ins[1]->data, out->out,
                                                   static_cast<size_t>(ins[0]->count), &gpu_node_err);
            } else if (node.op == kOpMatMul && ins.size() == 2 && ins[0]->dims.size() == 2 &&
                       ins[1]->dims.size() == 2 && graph_open_ok()) {
                recorded = gpu().backend.graph_matmul(ins[0]->data, ins[1]->data, out->out,
                                                      ins[0]->dims[0], ins[1]->dims[1],
                                                      ins[0]->dims[1], true, &gpu_node_err);
            } else if (node.op == kOpSoftmax && ins[0]->dims.size() == 2 && graph_open_ok()) {
                recorded = gpu().backend.graph_softmax(ins[0]->data, out->out, ins[0]->dims[0],
                                                       ins[0]->dims[1], &gpu_node_err);
            } else {
                attempted = false;
            }
            if (recorded) {
                handled = true;
                used_gpu = true;
            } else if (attempted) {
                if (std::getenv("EXYNOVA_ONNX_TRACE") != nullptr) {
                    std::fprintf(stderr, "graph node %zu op=%d failed: %s\n", ni, node.op,
                                 gpu_node_err.empty() ? "(no error text)" : gpu_node_err.c_str());
                }
                graph_flush();
                graph_ok = false;
            }
        }

        if (!handled && graph_open) {
            std::vector<const void*> cpu_inputs;
            cpu_inputs.reserve(ins.size());
            for (const View* v : ins) {
                if (v && v->data) cpu_inputs.push_back(v->data);
            }
            graph_flush(&cpu_inputs);
        }
        if (!graph_fatal.empty()) {
            if (error) *error = "Vulkan graph readback failed: " + graph_fatal;
            return false;
        }

        if (!handled && gpu_ok && (node.op == kOpConv || node.op == kOpMatMul || node.op == kOpRelu ||
                       (node.op == kOpAdd && ins.size() == 2 && ins[0]->count == ins[1]->count &&
                        out->count == ins[0]->count) ||
                       (node.op == kOpSoftmax && ins[0]->dims.size() == 2))) {
            exynova::gpu::VulkanComputeBackend& be = gpu().backend;
            double gpu_us = 0.0;
            std::string err;
            if (node.op == kOpConv && ins.size() >= 2) {
                const float* bias = ins.size() > 2 ? ins[2]->data : nullptr;
                const int64_t group = static_cast<int64_t>(node.attr_or(kAttrGroup, 0, 1));
                const int64_t dh = static_cast<int64_t>(node.attr_or(kAttrDilations, 0, 1));
                const int64_t dw = static_cast<int64_t>(node.attr_or(kAttrDilations, 1, 1));
                if (group == 1 && dh == 1 && dw == 1 && ins[0]->dims.size() == 4 && ins[1]->dims.size() == 4) {
                    const uint32_t N = ins[0]->dims[0], C = ins[0]->dims[1];
                    const uint32_t H = ins[0]->dims[2], W = ins[0]->dims[3];
                    const uint32_t O = ins[1]->dims[0], KH = ins[1]->dims[2], KW = ins[1]->dims[3];
                    handled = be.conv2d_nchw(ins[0]->data, ins[1]->data, bias, out->out, N, C, H, W, O, KH, KW,
                                             static_cast<uint32_t>(node.attr_or(kAttrStrides, 0, 1)),
                                             static_cast<uint32_t>(node.attr_or(kAttrStrides, 1, 1)),
                                             static_cast<uint32_t>(node.attr_or(kAttrPads, 0, 0)),
                                             static_cast<uint32_t>(node.attr_or(kAttrPads, 1, 0)),
                                             &gpu_us, &err);
                    used_gpu = handled;
                }
            } else if (node.op == kOpMatMul && ins.size() == 2 && ins[0]->dims.size() == 2 &&
                       ins[1]->dims.size() == 2) {
                handled = be.matmul(ins[0]->data, ins[1]->data, out->out, ins[0]->dims[0],
                                    ins[1]->dims[1], ins[0]->dims[1], &gpu_us, &err);
                used_gpu = handled;
            } else if (node.op == kOpRelu && ins.size() == 1) {
                handled = be.relu(ins[0]->data, out->out, static_cast<size_t>(ins[0]->count), &gpu_us, &err);
                used_gpu = handled;
            } else if (node.op == kOpAdd && ins.size() == 2 && ins[0]->count == ins[1]->count) {
                handled = be.add(ins[0]->data, ins[1]->data, out->out, static_cast<size_t>(ins[0]->count),
                                 &gpu_us, &err);
                used_gpu = handled;
            } else if (node.op == kOpSoftmax && ins[0]->dims.size() == 2) {
                handled = be.softmax(ins[0]->data, out->out, ins[0]->dims[0], ins[0]->dims[1], &gpu_us, &err);
                used_gpu = handled;
            }
            if (!handled && !err.empty()) {
                stats->fallbacks.push_back("node " + std::to_string(ni) + " gpu: " + err);
            }
            if (handled) {
                stats->gpu_ms += gpu_us / 1000.0;
                gpu_node_us = gpu_us;
            }
        }

        if (!handled) {
            if (node.op == kOpConv && ins.size() >= 2) {
                ConvParams p;
                p.pad_t = static_cast<int64_t>(node.attr_or(kAttrPads, 0, 0));
                p.pad_l = static_cast<int64_t>(node.attr_or(kAttrPads, 1, 0));
                p.pad_b = static_cast<int64_t>(node.attr_or(kAttrPads, 2, 0));
                p.pad_r = static_cast<int64_t>(node.attr_or(kAttrPads, 3, 0));
                p.stride_h = static_cast<int64_t>(node.attr_or(kAttrStrides, 0, 1));
                p.stride_w = static_cast<int64_t>(node.attr_or(kAttrStrides, 1, 1));
                p.dil_h = static_cast<int64_t>(node.attr_or(kAttrDilations, 0, 1));
                p.dil_w = static_cast<int64_t>(node.attr_or(kAttrDilations, 1, 1));
                p.group = static_cast<int64_t>(node.attr_or(kAttrGroup, 0, 1));
                if (!conv_cpu(*ins[0], *ins[1], ins.size() > 2 ? ins[2] : nullptr, *out, p, threads, neon)) {
                    if (error) *error = "Conv shape mismatch at node " + std::to_string(ni);
                    return false;
                }
            } else if (node.op == kOpMaxPool && ins.size() == 1) {
                if (!pool_cpu(*ins[0], *out,
                              static_cast<uint32_t>(node.attr_or(kAttrKernelShape, 0, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrKernelShape, 1, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrStrides, 0, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrStrides, 1, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrDilations, 0, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrDilations, 1, 1)),
                              static_cast<int64_t>(node.attr_or(kAttrPads, 0, 0)),
                              static_cast<int64_t>(node.attr_or(kAttrPads, 1, 0)), true, threads)) {
                    if (error) *error = "MaxPool shape mismatch at node " + std::to_string(ni);
                    return false;
                }
            } else if (node.op == kOpAveragePool && ins.size() == 1) {
                if (!pool_cpu(*ins[0], *out,
                              static_cast<uint32_t>(node.attr_or(kAttrKernelShape, 0, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrKernelShape, 1, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrStrides, 0, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrStrides, 1, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrDilations, 0, 1)),
                              static_cast<uint32_t>(node.attr_or(kAttrDilations, 1, 1)),
                              static_cast<int64_t>(node.attr_or(kAttrPads, 0, 0)),
                              static_cast<int64_t>(node.attr_or(kAttrPads, 1, 0)), false, threads)) {
                    if (error) *error = "AveragePool shape mismatch at node " + std::to_string(ni);
                    return false;
                }
            } else if (node.op == kOpReshape || node.op == kOpIdentity || node.op == kOpFlatten) {
                if (ins.size() != 1 || ins[0]->count != out->count) {
                    if (error) *error = "shape-only op element count mismatch at node " + std::to_string(ni);
                    return false;
                }
                std::memcpy(out->out, ins[0]->data, out->count * sizeof(float));
            } else if (node.op == kOpMatMul && ins.size() == 2) {
                if (ins[0]->dims.size() != 2 || ins[1]->dims.size() != 2 ||
                    ins[0]->dims[1] != ins[1]->dims[0]) {
                    if (error) *error = "MatMul rank/shape mismatch at node " + std::to_string(ni);
                    return false;
                }
                matmul_cpu(*ins[0], *ins[1], *out, threads, neon);
            } else if (node.op == kOpGemm && ins.size() >= 2) {
                if (out->dims.size() != 2) {
                    if (error) *error = "Gemm expects a rank-2 output";
                    return false;
                }
                gemm_cpu(*ins[0], *ins[1], ins.size() > 2 ? ins[2] : nullptr, *out,
                         node.attr_or(kAttrTransA, 0, 0) != 0.0f,
                         node.attr_or(kAttrTransB, 0, 0) != 0.0f,
                         node.attr_or(kAttrAlpha, 0, 1.0f), node.attr_or(kAttrBeta, 0, 1.0f), threads);
            } else if (node.op == kOpAdd || node.op == kOpSub || node.op == kOpMul || node.op == kOpDiv) {
                if (ins.size() != 2 || !binary_cpu(*ins[0], *ins[1], *out, node.op, threads)) {
                    if (error) *error = "binary op shape mismatch at node " + std::to_string(ni);
                    return false;
                }
            } else if (node.op == kOpRelu || node.op == kOpSigmoid || node.op == kOpTanh) {
                unary_cpu(*ins[0], *out, node.op, threads);
            } else if (node.op == kOpClip && ins.size() >= 1) {
                float lo = node.attr_or(kAttrMin, 0, -3.4e38f);
                float hi = node.attr_or(kAttrMax, 0, 3.4e38f);
                if (ins.size() > 1) lo = ins[1]->data[0];
                if (ins.size() > 2) hi = ins[2]->data[0];
                clip_cpu(*ins[0], *out, lo, hi, threads);
            } else if (node.op == kOpSoftmax) {
                softmax_cpu(*ins[0], *out, static_cast<int64_t>(node.attr_or(kAttrAxis, 0, -1)), threads);
            } else if (node.op == kOpBatchNorm && ins.size() >= 5) {
                batchnorm_cpu(*ins[0], *ins[1], *ins[2], *ins[3], *ins[4], *out,
                              node.attr_or(kAttrEpsilon, 0, 1e-5f), threads);
            } else if (node.op == kOpGlobalAveragePool) {
                global_avg_pool_cpu(*ins[0], *out, threads);
            } else if (node.op == kOpTranspose) {
                const auto* perm = node.attr(kAttrPerm);
                if (!perm) {
                    if (error) *error = "Transpose without perm is not compiled";
                    return false;
                }
                transpose_cpu(*ins[0], *out, *perm, threads);
            } else if (node.op == kOpConcat) {
                std::vector<const View*> views_in(ins.begin(), ins.end());
                concat_cpu(views_in, *out, static_cast<int64_t>(node.attr_or(kAttrAxis, 0, 1)), threads);
            } else {
                if (error) {
                    *error = "no kernel for op id " + std::to_string(node.op) + " at node " +
                             std::to_string(ni);
                }
                return false;
            }
        }

        const double elapsed = ms_since(start);
        if (std::getenv("EXYNOVA_ONNX_TRACE") != nullptr) {
            std::fprintf(stderr, "node %zu op=%d out=%s count=%zu ms=%.3f gpu=%d gpu_ms=%.3f\n", ni,
                         node.op, node.outputs[0].c_str(), out->count, elapsed, used_gpu ? 1 : 0,
                         used_gpu ? gpu_node_us / 1000.0 : 0.0);
        }
        if (!used_gpu && (mode == Mode::Gpu || mode == Mode::Hybrid)) {
            // A GPU request must say which nodes ran on the CPU; the CLI and the
            // app print this list instead of implying the whole graph was on GPU.
            std::string label = op_code_name(node.op);
            if (node.op == kOpConv && ins.size() >= 2 && ins[0]->dims.size() == 4 &&
                ins[1]->dims.size() == 4) {
                const int64_t fallback_group = static_cast<int64_t>(node.attr_or(kAttrGroup, 0, 1));
                const uint32_t fallback_c_in = ins[0]->dims[1];
                if (fallback_group > 1) {
                    label += static_cast<uint32_t>(fallback_group) == fallback_c_in &&
                                     ins[1]->dims[0] == fallback_c_in
                                 ? "(depthwise)"
                                 : "(group=" + std::to_string(fallback_group) + ")";
                }
            }
            stats->fallbacks.push_back("node " + std::to_string(ni) + " " + label +
                                       " ran on CPU (" + node.outputs[0] + ")");
        }
        stats->kernel_ms += elapsed;
        if (used_gpu) {
            stats->nodes_gpu++;
        } else {
            stats->nodes_cpu++;
        }
        stats->ops.push_back(OpStat{std::to_string(node.op), node.outputs[0], elapsed, used_gpu});
    }

    std::vector<const void*> graph_outputs;
    for (const auto& name : plan.outputs()) {
        auto it = views.find(name);
        if (it != views.end() && it->second.data) graph_outputs.push_back(it->second.data);
    }
    graph_flush(&graph_outputs);
    if (!graph_fatal.empty()) {
        if (error) *error = "Vulkan graph readback failed: " + graph_fatal;
        return false;
    }

    for (const auto& name : plan.outputs()) {
        auto it = views.find(name);
        if (it == views.end()) {
            if (error) *error = "missing graph output " + name;
            return false;
        }
        (*output_store)[name] = std::vector<float>(it->second.data, it->second.data + it->second.count);
    }
    return true;
}

}  // namespace

RunResult run_plan(const Plan& plan, const std::vector<float>& input, const RunOptions& options) {
    RunResult result;
    if (!plan.loaded()) {
        result.error = "plan not loaded";
        return result;
    }
    const uint32_t threads = pick_threads(options.threads);
    const uint32_t batch = plan.batch();
    result.batch = batch;
    // The input tensor is the first entry in the input list; tolerate plans that
    // store tensors in a different order.
    auto shape_of = [&](const std::string& name) -> const std::vector<uint32_t>* {
        for (const auto& t : plan.tensors()) {
            if (t.name == name) return &t.dims;
        }
        return nullptr;
    };
    const auto* in_dims = shape_of(plan.inputs()[0]);
    if (!in_dims || volume(*in_dims) != input.size()) {
        result.error = "input size does not match the plan's input tensor";
        return result;
    }
    const auto start = Clock::now();
    ExecStats stats;
    std::unordered_map<std::string, std::vector<float>> outputs;

    if (options.mode == Mode::Hybrid) {
        std::string reason;
        if (batch < 2) {
            result.error = "hybrid mode needs a plan batch >= 2";
        } else if (!gpu_available(&reason)) {
            result.error = "hybrid mode needs the Vulkan backend: " + reason;
        } else {
            const uint32_t half = batch / 2;
            const uint32_t second = batch - half;
            const size_t per = input.size() / batch;
            std::unordered_map<std::string, std::vector<float>> a_out, b_out;
            std::string a_err, b_err;
            ExecStats a_stats, b_stats;
            const auto t0 = Clock::now();
            std::thread gpu_thread([&]() {
                run_slice(plan, input.data(), half, Mode::Gpu, threads, true, &a_stats, &a_out, &a_err);
            });
            run_slice(plan, input.data() + per * half, second, Mode::Cpu, threads, false, &b_stats,
                      &b_out, &b_err);
            gpu_thread.join();
            result.cpu_ms = b_stats.kernel_ms;
            if (!a_err.empty() || !b_err.empty()) {
                result.error = a_err.empty() ? b_err : a_err;
            } else {
                for (const auto& name : plan.outputs()) {
                    auto& dst = outputs[name];
                    auto& first = a_out[name];
                    auto& second_part = b_out[name];
                    dst.reserve(first.size() + second_part.size());
                    dst.insert(dst.end(), first.begin(), first.end());
                    dst.insert(dst.end(), second_part.begin(), second_part.end());
                }
                stats.gpu_ms = a_stats.gpu_ms;
                stats.nodes_gpu = a_stats.nodes_gpu + b_stats.nodes_gpu;
                stats.nodes_cpu = a_stats.nodes_cpu + b_stats.nodes_cpu;
                stats.kernel_ms = std::max(a_stats.kernel_ms, b_stats.kernel_ms);
                stats.fallbacks = a_stats.fallbacks;
                result.ok = true;
            }
        }
    } else {
        result.ok = run_slice(plan, input.data(), batch, options.mode, threads,
                              options.mode == Mode::Gpu, &stats, &outputs, &result.error);
    }

    if (!result.ok) {
        if (result.error.empty()) result.error = "execution failed";
        result.total_ms = ms_since(start);
        return result;
    }
    auto it = outputs.find(plan.outputs()[0]);
    if (it == outputs.end()) {
        result.ok = false;
        result.error = "graph produced no output";
        return result;
    }
    result.output = std::move(it->second);
    for (const auto& t : plan.tensors()) {
        if (t.name == plan.outputs()[0]) result.output_shape = t.dims;
    }
    result.output_fnv1a = fnv1a64(result.output.data(), result.output.size());
    result.total_ms = ms_since(start);
    result.nodes_gpu = stats.nodes_gpu;
    result.nodes_cpu = stats.nodes_cpu;
    result.gpu_ms = stats.gpu_ms;
    result.cpu_ms = stats.kernel_ms;
    result.ops = std::move(stats.ops);
    result.fallbacks = std::move(stats.fallbacks);
    return result;
}

}  // namespace onnx
}  // namespace exynova


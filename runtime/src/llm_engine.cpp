#include "exynova/llm_engine.h"
#include "exynova/backend_registry.h"
#include "exynova/vulkan_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace exynova {
namespace llm {

namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) {
        *err = msg;
    }
}

uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

std::vector<float> make_seeded_weights(size_t count, uint32_t& rng, float scale) {
    std::vector<float> w(count);
    for (size_t i = 0; i < count; ++i) {
        uint32_t r = xorshift32(rng);
        float u = (static_cast<float>(r & 0xFFFFu) / 32767.5f) - 1.0f;
        w[i] = u * scale;
    }
    return w;
}

WeightMatrix make_weight_matrix(const float* src, uint32_t rows, uint32_t cols, QuantType qt) {
    WeightMatrix wm;
    wm.quant = qt;
    wm.rows = rows;
    wm.cols = cols;
    switch (qt) {
        case QuantType::Q8_0:
            wm.q8 = quantize_q8_0(src, rows, cols);
            break;
        case QuantType::Q4_0:
            wm.q4 = quantize_q4_0(src, rows, cols);
            break;
        case QuantType::FP16:
            wm.f16 = quantize_f16(src, rows, cols);
            break;
        case QuantType::F32:
            if (src && rows > 0 && cols > 0) {
                wm.f32.assign(src, src + static_cast<size_t>(rows) * cols);
            }
            break;
    }
    return wm;
}

template <typename T>
bool read_pod(std::istream& ifs, T& val) {
    ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
    return static_cast<bool>(ifs);
}

bool read_f32_vec(std::istream& ifs, std::vector<float>& dst, size_t count) {
    dst.resize(count);
    if (count == 0) {
        return true;
    }
    ifs.read(reinterpret_cast<char*>(dst.data()),
             static_cast<std::streamsize>(count * sizeof(float)));
    return static_cast<bool>(ifs);
}

bool read_matrix(std::istream& ifs, uint32_t quant_type,
                 uint32_t rows, uint32_t cols, WeightMatrix& out,
                 std::string* err) {
    out = WeightMatrix{};
    out.rows = rows;
    out.cols = cols;

    if (quant_type == 0) {
        out.quant = QuantType::F32;
        if (!read_f32_vec(ifs, out.f32, static_cast<size_t>(rows) * cols)) {
            set_err(err, "Unexpected EOF reading F32 matrix from .exyllm file");
            return false;
        }
        return true;
    }
    if (quant_type == 1) {
        out.quant = QuantType::Q8_0;
        out.q8.rows = rows;
        out.q8.cols = cols;
        const uint32_t pad_cols = out.q8.padded_cols();
        const size_t words = static_cast<size_t>(rows) * (pad_cols / 4u);
        const size_t blocks = static_cast<size_t>(rows) * (pad_cols / 32u);
        out.q8.packed_i8.resize(words);
        out.q8.scales.resize(blocks);
        if (words > 0) {
            ifs.read(reinterpret_cast<char*>(out.q8.packed_i8.data()),
                     static_cast<std::streamsize>(words * sizeof(int32_t)));
        }
        if (blocks > 0) {
            ifs.read(reinterpret_cast<char*>(out.q8.scales.data()),
                     static_cast<std::streamsize>(blocks * sizeof(float)));
        }
        if (!ifs) {
            set_err(err, "Unexpected EOF reading Q8_0 matrix from .exyllm file");
            return false;
        }
        return true;
    }
    if (quant_type == 2) {
        out.quant = QuantType::Q4_0;
        out.q4.rows = rows;
        out.q4.cols = cols;
        const uint32_t pad_cols = out.q4.padded_cols();
        const size_t words = static_cast<size_t>(rows) * (pad_cols / 8u);
        const size_t blocks = static_cast<size_t>(rows) * (pad_cols / 32u);
        out.q4.packed_q4.resize(words);
        out.q4.scales.resize(blocks);
        if (words > 0) {
            ifs.read(reinterpret_cast<char*>(out.q4.packed_q4.data()),
                     static_cast<std::streamsize>(words * sizeof(uint32_t)));
        }
        if (blocks > 0) {
            ifs.read(reinterpret_cast<char*>(out.q4.scales.data()),
                     static_cast<std::streamsize>(blocks * sizeof(float)));
        }
        if (!ifs) {
            set_err(err, "Unexpected EOF reading Q4_0 matrix from .exyllm file");
            return false;
        }
        return true;
    }
    if (quant_type == 3) {
        out.quant = QuantType::FP16;
        out.f16.rows = rows;
        out.f16.cols = cols;
        const uint32_t pad_cols = out.f16.padded_cols();
        const size_t words = static_cast<size_t>(rows) * (pad_cols / 2u);
        out.f16.packed_f16.resize(words);
        if (words > 0) {
            ifs.read(reinterpret_cast<char*>(out.f16.packed_f16.data()),
                     static_cast<std::streamsize>(words * sizeof(uint32_t)));
        }
        if (!ifs) {
            set_err(err, "Unexpected EOF reading FP16 matrix from .exyllm file");
            return false;
        }
        return true;
    }
    set_err(err, "Unsupported quantization type in .exyllm file");
    return false;
}

bool read_matrix_mapped(const uint8_t* base, size_t total_size, size_t& cursor,
                        uint32_t quant_type, uint32_t rows, uint32_t cols,
                        WeightMatrix& out, bool& used_mmap, std::string* err) {
    out = WeightMatrix{};
    out.rows = rows;
    out.cols = cols;

    auto consume_bytes = [&](size_t need, const uint8_t*& ptr) -> bool {
        if (need > total_size || cursor > total_size - need) {
            set_err(err, "Unexpected EOF in mapped .exyllm file");
            return false;
        }
        ptr = base + cursor;
        cursor += need;
        return true;
    };

    auto aligned4 = [](const void* p) -> bool {
        return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
    };

    if (quant_type == 0) {
        out.quant = QuantType::F32;
        const size_t count = static_cast<size_t>(rows) * cols;
        const uint8_t* p = nullptr;
        if (!consume_bytes(count * sizeof(float), p)) return false;
        if (count > 0 && aligned4(p)) {
            out.ext_f32 = reinterpret_cast<const float*>(p);
            used_mmap = true;
        } else if (count > 0) {
            out.f32.resize(count);
            std::memcpy(out.f32.data(), p, count * sizeof(float));
        }
        return true;
    }
    if (quant_type == 1) {
        out.quant = QuantType::Q8_0;
        out.q8.rows = rows;
        out.q8.cols = cols;
        const uint32_t pad_cols = out.q8.padded_cols();
        const size_t words = static_cast<size_t>(rows) * (pad_cols / 4u);
        const size_t blocks = static_cast<size_t>(rows) * (pad_cols / 32u);
        const uint8_t* pw = nullptr;
        const uint8_t* ps = nullptr;
        if (!consume_bytes(words * sizeof(int32_t), pw) ||
            !consume_bytes(blocks * sizeof(float), ps)) {
            return false;
        }
        if ((words == 0 || aligned4(pw)) && (blocks == 0 || aligned4(ps))) {
            out.q8.ext_packed_i8 = words ? reinterpret_cast<const int32_t*>(pw) : nullptr;
            out.q8.ext_scales = blocks ? reinterpret_cast<const float*>(ps) : nullptr;
            used_mmap = true;
        } else {
            out.q8.packed_i8.resize(words);
            out.q8.scales.resize(blocks);
            if (words) std::memcpy(out.q8.packed_i8.data(), pw, words * sizeof(int32_t));
            if (blocks) std::memcpy(out.q8.scales.data(), ps, blocks * sizeof(float));
        }
        return true;
    }
    if (quant_type == 2) {
        out.quant = QuantType::Q4_0;
        out.q4.rows = rows;
        out.q4.cols = cols;
        const uint32_t pad_cols = out.q4.padded_cols();
        const size_t words = static_cast<size_t>(rows) * (pad_cols / 8u);
        const size_t blocks = static_cast<size_t>(rows) * (pad_cols / 32u);
        const uint8_t* pw = nullptr;
        const uint8_t* ps = nullptr;
        if (!consume_bytes(words * sizeof(uint32_t), pw) ||
            !consume_bytes(blocks * sizeof(float), ps)) {
            return false;
        }
        if ((words == 0 || aligned4(pw)) && (blocks == 0 || aligned4(ps))) {
            out.q4.ext_packed_q4 = words ? reinterpret_cast<const uint32_t*>(pw) : nullptr;
            out.q4.ext_scales = blocks ? reinterpret_cast<const float*>(ps) : nullptr;
            used_mmap = true;
        } else {
            out.q4.packed_q4.resize(words);
            out.q4.scales.resize(blocks);
            if (words) std::memcpy(out.q4.packed_q4.data(), pw, words * sizeof(uint32_t));
            if (blocks) std::memcpy(out.q4.scales.data(), ps, blocks * sizeof(float));
        }
        return true;
    }
    if (quant_type == 3) {
        out.quant = QuantType::FP16;
        out.f16.rows = rows;
        out.f16.cols = cols;
        const uint32_t pad_cols = out.f16.padded_cols();
        const size_t words = static_cast<size_t>(rows) * (pad_cols / 2u);
        const uint8_t* pw = nullptr;
        if (!consume_bytes(words * sizeof(uint32_t), pw)) return false;
        if (words == 0 || aligned4(pw)) {
            out.f16.ext_packed_f16 = words ? reinterpret_cast<const uint32_t*>(pw) : nullptr;
            used_mmap = true;
        } else {
            out.f16.packed_f16.resize(words);
            if (words) std::memcpy(out.f16.packed_f16.data(), pw, words * sizeof(uint32_t));
        }
        return true;
    }
    set_err(err, "Unsupported quantization type in .exyllm file");
    return false;
}

bool read_f32_slice_mapped(const uint8_t* base, size_t total_size, size_t& cursor,
                           size_t count, FloatSliceView& out, bool& used_mmap,
                           std::string* err) {
    out.clear();
    const size_t need = count * sizeof(float);
    if (need > total_size || cursor > total_size - need) {
        set_err(err, "Unexpected EOF reading float slice in mapped .exyllm file");
        return false;
    }
    const uint8_t* p = base + cursor;
    cursor += need;
    if (count == 0) return true;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        out.ext = reinterpret_cast<const float*>(p);
        out.ext_count = count;
        used_mmap = true;
    } else {
        out.owned.resize(count);
        std::memcpy(out.owned.data(), p, need);
    }
    return true;
}

bool read_f32_slice_stream(std::istream& ifs, FloatSliceView& out, size_t count) {
    out.ext = nullptr;
    out.ext_count = 0;
    return read_f32_vec(ifs, out.owned, count);
}

bool file_exists(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary);
    return ifs.is_open();
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool validate_package_plan_impl(const ExyllmPackage& pkg,
                                const gpu::VulkanComputeBackend* vk,
                                std::string* err) {
    if (!pkg.valid || !pkg.has_plan()) {
        set_err(err, "Strict plan enforcement requires an .exyllm v4 package with an embedded PLAN section");
        return false;
    }
    const uint32_t gpu_vulkan_id = static_cast<uint32_t>(BackendKind::GPU_VULKAN);
    const uint32_t npu_enn_id = static_cast<uint32_t>(BackendKind::NPU_ENN);
    for (const auto& seg : pkg.plan.segments) {
        if (seg.backend == gpu_vulkan_id) {
            if (vk == nullptr || !vk->is_initialized()) {
                set_err(err, "Strict plan violation: segment " + std::to_string(seg.id) +
                                 " requires GPU_VULKAN (backend=2) but VulkanComputeBackend is unavailable or uninitialized");
                return false;
            }
        } else if (seg.backend == npu_enn_id ||
                   seg.backend == static_cast<uint32_t>(BackendKind::NPU_NNAPI) ||
                   seg.backend == static_cast<uint32_t>(BackendKind::NPU_LITECORE) ||
                   seg.backend == static_cast<uint32_t>(BackendKind::NPU_EXPERIMENTAL)) {
            set_err(err, "Strict plan violation: segment " + std::to_string(seg.id) +
                             " requires NPU backend (" + std::to_string(seg.backend) +
                             "), which cannot execute in LlmEngine without silent fallback");
            return false;
        } else if (seg.backend != static_cast<uint32_t>(BackendKind::CPU_REFERENCE) &&
                   seg.backend != static_cast<uint32_t>(BackendKind::CPU_NEON)) {
            set_err(err, "Strict plan violation: segment " + std::to_string(seg.id) +
                             " uses unsupported backend id " + std::to_string(seg.backend));
            return false;
        }
    }
    return true;
}

}  // namespace

uint16_t float32_to_float16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13);
    return static_cast<uint16_t>(half);
}

float float16_to_float32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f32_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 15 + 1;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f32_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f32_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f32_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

Q8_0Matrix quantize_q8_0(const float* src, uint32_t rows, uint32_t cols) {
    Q8_0Matrix mat;
    mat.rows = rows;
    mat.cols = cols;
    if (rows == 0 || cols == 0 || !src) {
        return mat;
    }

    const uint32_t pad_cols = mat.padded_cols();
    const uint32_t blocks_per_row = pad_cols / 32u;
    const uint32_t words_per_row = pad_cols / 4u;

    mat.packed_i8.assign(static_cast<size_t>(rows) * words_per_row, 0);
    mat.scales.assign(static_cast<size_t>(rows) * blocks_per_row, 0.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row_ptr = src + static_cast<size_t>(r) * cols;
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const uint32_t k_start = b * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint32_t k = k_start + i;
                const float v = (k < cols) ? row_ptr[k] : 0.0f;
                amax = std::max(amax, std::fabs(v));
            }
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            mat.scales[static_cast<size_t>(r) * blocks_per_row + b] = scale;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            for (uint32_t g = 0; g < 8u; ++g) {
                uint32_t word = 0u;
                for (uint32_t byte_i = 0; byte_i < 4u; ++byte_i) {
                    const uint32_t k = k_start + g * 4u + byte_i;
                    const float v = (k < cols) ? row_ptr[k] : 0.0f;
                    long q = std::lround(v * inv_scale);
                    q = std::max(-127L, std::min(127L, q));
                    const uint8_t u8 = static_cast<uint8_t>(static_cast<int8_t>(q));
                    word |= (static_cast<uint32_t>(u8) << (byte_i * 8u));
                }
                mat.packed_i8[static_cast<size_t>(r) * words_per_row + b * 8u + g] =
                    static_cast<int32_t>(word);
            }
        }
    }

    return mat;
}

std::vector<float> dequantize_q8_0(const Q8_0Matrix& mat) {
    std::vector<float> out(static_cast<size_t>(mat.rows) * mat.cols, 0.0f);
    if (mat.rows == 0 || mat.cols == 0) {
        return out;
    }

    const uint32_t pad_cols = mat.padded_cols();
    const uint32_t blocks_per_row = pad_cols / 32u;
    const uint32_t words_per_row = pad_cols / 4u;

    const float* s_ptr = mat.scales_ptr();
    const int32_t* p_ptr = mat.packed_ptr();
    for (uint32_t r = 0; r < mat.rows; ++r) {
        float* row_out = out.data() + static_cast<size_t>(r) * mat.cols;
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const float scale = s_ptr[static_cast<size_t>(r) * blocks_per_row + b];
            const uint32_t k_start = b * 32u;
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint32_t word = static_cast<uint32_t>(
                    p_ptr[static_cast<size_t>(r) * words_per_row + b * 8u + g]);
                for (uint32_t byte_i = 0; byte_i < 4u; ++byte_i) {
                    const uint32_t k = k_start + g * 4u + byte_i;
                    if (k < mat.cols) {
                        const int8_t q = static_cast<int8_t>((word >> (byte_i * 8u)) & 0xFFu);
                        row_out[k] = static_cast<float>(q) * scale;
                    }
                }
            }
        }
    }
    return out;
}

Q4_0Matrix quantize_q4_0(const float* src, uint32_t rows, uint32_t cols) {
    Q4_0Matrix mat;
    mat.rows = rows;
    mat.cols = cols;
    if (rows == 0 || cols == 0 || !src) {
        return mat;
    }

    const uint32_t pad_cols = mat.padded_cols();
    const uint32_t blocks_per_row = pad_cols / 32u;
    const uint32_t words_per_row = pad_cols / 8u;

    mat.packed_q4.assign(static_cast<size_t>(rows) * words_per_row, 0u);
    mat.scales.assign(static_cast<size_t>(rows) * blocks_per_row, 0.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row_ptr = src + static_cast<size_t>(r) * cols;
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const uint32_t k_start = b * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint32_t k = k_start + i;
                const float v = (k < cols) ? row_ptr[k] : 0.0f;
                amax = std::max(amax, std::fabs(v));
            }
            const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            mat.scales[static_cast<size_t>(r) * blocks_per_row + b] = scale;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            for (uint32_t g = 0; g < 4u; ++g) {
                uint32_t word = 0u;
                for (uint32_t nib = 0; nib < 8u; ++nib) {
                    const uint32_t k = k_start + g * 8u + nib;
                    const float v = (k < cols) ? row_ptr[k] : 0.0f;
                    long q = std::lround(v * inv_scale);
                    q = std::max(-8L, std::min(7L, q));
                    const uint32_t u4 = static_cast<uint32_t>(q + 8L) & 0xFu;
                    word |= (u4 << (nib * 4u));
                }
                mat.packed_q4[static_cast<size_t>(r) * words_per_row + b * 4u + g] = word;
            }
        }
    }
    return mat;
}

std::vector<float> dequantize_q4_0(const Q4_0Matrix& mat) {
    std::vector<float> out(static_cast<size_t>(mat.rows) * mat.cols, 0.0f);
    if (mat.rows == 0 || mat.cols == 0) {
        return out;
    }

    const uint32_t pad_cols = mat.padded_cols();
    const uint32_t blocks_per_row = pad_cols / 32u;
    const uint32_t words_per_row = pad_cols / 8u;

    const float* s_ptr = mat.scales_ptr();
    const uint32_t* p_ptr = mat.packed_ptr();
    for (uint32_t r = 0; r < mat.rows; ++r) {
        float* row_out = out.data() + static_cast<size_t>(r) * mat.cols;
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const float scale = s_ptr[static_cast<size_t>(r) * blocks_per_row + b];
            const uint32_t k_start = b * 32u;
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t word =
                    p_ptr[static_cast<size_t>(r) * words_per_row + b * 4u + g];
                for (uint32_t nib = 0; nib < 8u; ++nib) {
                    const uint32_t k = k_start + g * 8u + nib;
                    if (k < mat.cols) {
                        const int32_t q = static_cast<int32_t>((word >> (nib * 4u)) & 0xFu) - 8;
                        row_out[k] = static_cast<float>(q) * scale;
                    }
                }
            }
        }
    }
    return out;
}

FP16Matrix quantize_f16(const float* src, uint32_t rows, uint32_t cols) {
    FP16Matrix mat;
    mat.rows = rows;
    mat.cols = cols;
    if (rows == 0 || cols == 0 || !src) {
        return mat;
    }

    const uint32_t pad_cols = mat.padded_cols();
    const uint32_t words_per_row = pad_cols / 2u;
    mat.packed_f16.assign(static_cast<size_t>(rows) * words_per_row, 0u);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row_ptr = src + static_cast<size_t>(r) * cols;
        for (uint32_t p = 0; p < words_per_row; ++p) {
            const uint32_t k0 = p * 2u;
            const uint32_t k1 = k0 + 1u;
            const uint16_t h0 = float32_to_float16(row_ptr[k0]);
            const uint16_t h1 = (k1 < cols) ? float32_to_float16(row_ptr[k1]) : 0u;
            mat.packed_f16[static_cast<size_t>(r) * words_per_row + p] =
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
    }
    return mat;
}

std::vector<float> dequantize_f16(const FP16Matrix& mat) {
    std::vector<float> out(static_cast<size_t>(mat.rows) * mat.cols, 0.0f);
    if (mat.rows == 0 || mat.cols == 0) {
        return out;
    }

    const uint32_t pad_cols = mat.padded_cols();
    const uint32_t words_per_row = pad_cols / 2u;
    const uint32_t* p_ptr = mat.packed_ptr();
    for (uint32_t r = 0; r < mat.rows; ++r) {
        float* row_out = out.data() + static_cast<size_t>(r) * mat.cols;
        for (uint32_t p = 0; p < words_per_row; ++p) {
            const uint32_t word = p_ptr[static_cast<size_t>(r) * words_per_row + p];
            const uint32_t k0 = p * 2u;
            const uint32_t k1 = k0 + 1u;
            row_out[k0] = float16_to_float32(static_cast<uint16_t>(word & 0xFFFFu));
            if (k1 < mat.cols) {
                row_out[k1] = float16_to_float32(static_cast<uint16_t>((word >> 16) & 0xFFFFu));
            }
        }
    }
    return out;
}

struct LlmEngine::MappedFileState {
    const uint8_t* data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE map_handle = nullptr;
#else
    int fd = -1;
#endif

    ~MappedFileState() { close(); }

    void close() {
#ifdef _WIN32
        if (data) {
            UnmapViewOfFile(data);
            data = nullptr;
        }
        if (map_handle) {
            CloseHandle(map_handle);
            map_handle = nullptr;
        }
        if (file_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle);
            file_handle = INVALID_HANDLE_VALUE;
        }
#else
        if (data && size > 0) {
            munmap(const_cast<uint8_t*>(data), size);
        }
        data = nullptr;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0;
    }

    bool open_ro(const std::string& path, std::string* err, MmapAdvice advice) {
        close();
#ifdef _WIN32
        const DWORD file_flags = FILE_ATTRIBUTE_NORMAL |
            (advice == MmapAdvice::Sequential ? FILE_FLAG_SEQUENTIAL_SCAN : 0u);
        std::wstring wpath;
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen > 0) {
            wpath.resize(static_cast<size_t>(wlen));
            MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
            file_handle = CreateFileW(wpath.c_str(), GENERIC_READ,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, file_flags, nullptr);
        } else {
            file_handle = CreateFileA(path.c_str(), GENERIC_READ,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, file_flags, nullptr);
        }
        if (file_handle == INVALID_HANDLE_VALUE) {
            set_err(err, "CreateFile failed for mmap: " + path);
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(file_handle, &fsz) || fsz.QuadPart <= 0) {
            close();
            set_err(err, "GetFileSizeEx failed for mmap: " + path);
            return false;
        }
        size = static_cast<size_t>(fsz.QuadPart);
        map_handle = CreateFileMappingW(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map_handle) {
            close();
            set_err(err, "CreateFileMapping failed for mmap: " + path);
            return false;
        }
        void* view = MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            close();
            set_err(err, "MapViewOfFile failed for mmap: " + path);
            return false;
        }
        data = static_cast<const uint8_t*>(view);
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            set_err(err, "open(O_RDONLY) failed for mmap: " + path);
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            close();
            set_err(err, "fstat failed for mmap: " + path);
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* view = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) {
            close();
            set_err(err, "mmap(PROT_READ) failed for: " + path);
            return false;
        }
        int kernel_advice = MADV_RANDOM;
        if (advice == MmapAdvice::Normal) kernel_advice = MADV_NORMAL;
        if (advice == MmapAdvice::Sequential) kernel_advice = MADV_SEQUENTIAL;
        ::madvise(view, size, kernel_advice);
#ifdef POSIX_FADV_SEQUENTIAL
        if (advice == MmapAdvice::Sequential) {
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        }
#endif
        data = static_cast<const uint8_t*>(view);
        return true;
#endif
    }
};

LlmEngine::~LlmEngine() {
    if (vk_) {
        vk_->clear_weight_cache();
    }
    mapped_file_.reset();
}

size_t LlmEngine::model_bytes() const {
    const size_t f16_emb_bytes = token_embedding_f16_ext_
        ? token_embedding_f16_count_ * sizeof(uint16_t)
        : token_embedding_f16_.size() * sizeof(uint16_t);
    size_t total = token_embedding_.size() * sizeof(float) +
                   f16_emb_bytes +
                   final_norm_.size() * sizeof(float) +
                   lm_head_.storage_bytes();
    for (const auto& lw : layers_) {
        total += lw.attn_norm.size() * sizeof(float) + lw.ffn_norm.size() * sizeof(float);
        total += lw.wq.storage_bytes() + lw.wk.storage_bytes() +
                 lw.wv.storage_bytes() + lw.wo.storage_bytes();
        total += lw.w1.storage_bytes() + lw.w2.storage_bytes() + lw.w3.storage_bytes();
    }
    return total;
}

bool LlmEngine::validate_config(const LlmConfig& cfg, std::string* err) const {
    if (cfg.vocab_size == 0 || cfg.dim == 0 || cfg.hidden_dim == 0 ||
        cfg.n_layers == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0 ||
        cfg.max_seq_len == 0) {
        set_err(err, "LlmConfig fields must all be positive");
        return false;
    }
    if (cfg.dim % cfg.n_heads != 0) {
        set_err(err, "dim must be divisible by n_heads");
        return false;
    }
    if (cfg.n_heads % cfg.n_kv_heads != 0) {
        set_err(err, "n_heads must be divisible by n_kv_heads");
        return false;
    }
    return true;
}

size_t LlmEngine::kv_cache_bytes() const {
    const uint32_t head_dim = cfg_.dim / cfg_.n_heads;
    const uint32_t kv_dim = cfg_.n_kv_heads * head_dim;
    const size_t values = static_cast<size_t>(cfg_.n_layers) * cfg_.max_seq_len * kv_dim * 2u;
    if (kv_cache_q8_) {
        return values * sizeof(int8_t) +
               static_cast<size_t>(cfg_.n_layers) * cfg_.max_seq_len * 2u * sizeof(float);
    }
    return values * sizeof(float);
}

namespace {

/// Symmetric per-row int8 quantization for one KV position vector.
void quantize_kv_row(const float* src, uint32_t n, int8_t* dst, float* scale) {
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::fabs(src[i]));
    }
    const float s = max_abs > 0.0f ? max_abs / 127.0f : 0.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        long q = std::lround(static_cast<double>(src[i]) * static_cast<double>(inv));
        q = std::max<long>(-127, std::min<long>(127, q));
        dst[i] = static_cast<int8_t>(q);
    }
    *scale = s;
}

}  // namespace

void LlmEngine::allocate_state() {
    const uint32_t head_dim = cfg_.dim / cfg_.n_heads;
    const uint32_t kv_dim = cfg_.n_kv_heads * head_dim;

    k_cache_.clear();
    v_cache_.clear();
    k_cache_q8_.clear();
    v_cache_q8_.clear();
    k_cache_scales_.clear();
    v_cache_scales_.clear();
    if (kv_cache_q8_) {
        k_cache_q8_.assign(cfg_.n_layers,
                           std::vector<int8_t>(static_cast<size_t>(cfg_.max_seq_len) * kv_dim, 0));
        v_cache_q8_.assign(cfg_.n_layers,
                           std::vector<int8_t>(static_cast<size_t>(cfg_.max_seq_len) * kv_dim, 0));
        k_cache_scales_.assign(cfg_.n_layers, std::vector<float>(cfg_.max_seq_len, 0.0f));
        v_cache_scales_.assign(cfg_.n_layers, std::vector<float>(cfg_.max_seq_len, 0.0f));
    } else {
        k_cache_.assign(cfg_.n_layers, std::vector<float>(static_cast<size_t>(cfg_.max_seq_len) * kv_dim, 0.0f));
        v_cache_.assign(cfg_.n_layers, std::vector<float>(static_cast<size_t>(cfg_.max_seq_len) * kv_dim, 0.0f));
    }

    x_.assign(cfg_.dim, 0.0f);
    xb_.assign(cfg_.dim, 0.0f);
    xb2_.assign(cfg_.dim, 0.0f);
    q_.assign(cfg_.dim, 0.0f);
    q_rot_.assign(cfg_.dim, 0.0f);
    k_.assign(kv_dim, 0.0f);
    k_rot_.assign(kv_dim, 0.0f);
    v_.assign(kv_dim, 0.0f);
    hb_.assign(cfg_.hidden_dim, 0.0f);
    hb_act_.assign(cfg_.hidden_dim, 0.0f);
    hb2_.assign(cfg_.hidden_dim, 0.0f);
    att_scores_.assign(static_cast<size_t>(cfg_.n_heads) * cfg_.max_seq_len, 0.0f);
    att_probs_.assign(static_cast<size_t>(cfg_.n_heads) * cfg_.max_seq_len, 0.0f);
    const uint32_t half_dim = head_dim / 2u;
    rope_inv_freq_.resize(half_dim);
    for (uint32_t j = 0; j < half_dim; ++j) {
        const double exponent = -2.0 * static_cast<double>(j) / static_cast<double>(head_dim);
        rope_inv_freq_[j] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta), exponent));
    }
}

void LlmEngine::reset_kv_cache() {
    for (auto& kc : k_cache_) {
        std::fill(kc.begin(), kc.end(), 0.0f);
    }
    for (auto& vc : v_cache_) {
        std::fill(vc.begin(), vc.end(), 0.0f);
    }
    for (auto& kc : k_cache_q8_) {
        std::fill(kc.begin(), kc.end(), static_cast<int8_t>(0));
    }
    for (auto& vc : v_cache_q8_) {
        std::fill(vc.begin(), vc.end(), static_cast<int8_t>(0));
    }
    for (auto& ks : k_cache_scales_) {
        std::fill(ks.begin(), ks.end(), 0.0f);
    }
    for (auto& vs : v_cache_scales_) {
        std::fill(vs.begin(), vs.end(), 0.0f);
    }
    cached_tokens_.clear();
    kv_shift_count_ = 0u;
}

void LlmEngine::shift_kv_cache(uint32_t keep_sink, uint32_t drop_count) {
    const uint32_t max_seq = cfg_.max_seq_len;
    if (max_seq == 0u || drop_count == 0u) {
        return;
    }
    if (keep_sink >= max_seq) {
        keep_sink = 0u;
    }
    drop_count = std::min(drop_count, max_seq - keep_sink);
    if (drop_count == 0u) {
        return;
    }

    const uint32_t src_start = keep_sink + drop_count;
    const uint32_t move_count = (max_seq > src_start) ? (max_seq - src_start) : 0u;
    const size_t tail_pos = static_cast<size_t>(keep_sink) + move_count;
    const size_t tail_slots = static_cast<size_t>(max_seq) - tail_pos;

    const uint32_t head_dim = cfg_.dim / cfg_.n_heads;
    const uint32_t kv_dim = cfg_.n_kv_heads * head_dim;

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (kv_cache_q8_) {
            if (move_count > 0u) {
                std::memmove(k_cache_q8_[l].data() + static_cast<size_t>(keep_sink) * kv_dim,
                             k_cache_q8_[l].data() + static_cast<size_t>(src_start) * kv_dim,
                             static_cast<size_t>(move_count) * kv_dim * sizeof(int8_t));
                std::memmove(v_cache_q8_[l].data() + static_cast<size_t>(keep_sink) * kv_dim,
                             v_cache_q8_[l].data() + static_cast<size_t>(src_start) * kv_dim,
                             static_cast<size_t>(move_count) * kv_dim * sizeof(int8_t));
                std::memmove(k_cache_scales_[l].data() + keep_sink,
                             k_cache_scales_[l].data() + src_start,
                             static_cast<size_t>(move_count) * sizeof(float));
                std::memmove(v_cache_scales_[l].data() + keep_sink,
                             v_cache_scales_[l].data() + src_start,
                             static_cast<size_t>(move_count) * sizeof(float));
            }
            if (tail_slots > 0u) {
                std::memset(k_cache_q8_[l].data() + tail_pos * kv_dim, 0,
                            tail_slots * kv_dim * sizeof(int8_t));
                std::memset(v_cache_q8_[l].data() + tail_pos * kv_dim, 0,
                            tail_slots * kv_dim * sizeof(int8_t));
                std::fill(k_cache_scales_[l].begin() + static_cast<std::ptrdiff_t>(tail_pos),
                          k_cache_scales_[l].end(), 0.0f);
                std::fill(v_cache_scales_[l].begin() + static_cast<std::ptrdiff_t>(tail_pos),
                          v_cache_scales_[l].end(), 0.0f);
            }
        } else {
            if (move_count > 0u) {
                std::memmove(k_cache_[l].data() + static_cast<size_t>(keep_sink) * kv_dim,
                             k_cache_[l].data() + static_cast<size_t>(src_start) * kv_dim,
                             static_cast<size_t>(move_count) * kv_dim * sizeof(float));
                std::memmove(v_cache_[l].data() + static_cast<size_t>(keep_sink) * kv_dim,
                             v_cache_[l].data() + static_cast<size_t>(src_start) * kv_dim,
                             static_cast<size_t>(move_count) * kv_dim * sizeof(float));
            }
            if (tail_slots > 0u) {
                std::fill(k_cache_[l].begin() + static_cast<std::ptrdiff_t>(tail_pos * kv_dim),
                          k_cache_[l].end(), 0.0f);
                std::fill(v_cache_[l].begin() + static_cast<std::ptrdiff_t>(tail_pos * kv_dim),
                          v_cache_[l].end(), 0.0f);
            }
        }
    }

    if (cached_tokens_.size() > keep_sink) {
        const size_t avail_after_sink = cached_tokens_.size() - keep_sink;
        const size_t erase_n = std::min<size_t>(drop_count, avail_after_sink);
        cached_tokens_.erase(cached_tokens_.begin() + static_cast<std::ptrdiff_t>(keep_sink),
                             cached_tokens_.begin() + static_cast<std::ptrdiff_t>(keep_sink + erase_n));
    }
    ++kv_shift_count_;
}

bool LlmEngine::init_demo_tiny_lm(const LlmConfig& cfg,
                                  gpu::VulkanComputeBackend* vk,
                                  std::string* err,
                                  QuantType quant) {
    package_ = ExyllmPackage{};
    if (!validate_config(cfg, err)) {
        return false;
    }
    if (vk_) {
        vk_->clear_weight_cache();
    }

    cfg_ = cfg;
    vk_ = vk;
    is_demo_ = true;
    has_vocab_ = false;
    vocab_.clear();
    piece_to_id_.clear();
    cached_tokens_.clear();
    quant_type_ = quant;

    const uint32_t head_dim = cfg_.dim / cfg_.n_heads;
    const uint32_t kv_dim = cfg_.n_kv_heads * head_dim;
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(cfg_.dim));
    const float inv_sqrt_hid = 1.0f / std::sqrt(static_cast<float>(cfg_.hidden_dim));

    uint32_t rng = 0x13572468u;
    mapped_file_.reset();
    mmap_weights_active_ = false;
    token_embedding_f16_.clear();
    token_embedding_f16_ext_ = nullptr;
    token_embedding_f16_count_ = 0;
    token_embedding_.clear();
    token_embedding_.owned = make_seeded_weights(
        static_cast<size_t>(cfg_.vocab_size) * cfg_.dim, rng, 0.25f);

    layers_.resize(cfg_.n_layers);
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.attn_norm.assign(cfg_.dim, 1.0f);
        lw.ffn_norm.assign(cfg_.dim, 1.0f);

        auto fq = make_seeded_weights(static_cast<size_t>(cfg_.dim) * cfg_.dim, rng, inv_sqrt_dim);
        auto fk = make_seeded_weights(static_cast<size_t>(kv_dim) * cfg_.dim, rng, inv_sqrt_dim);
        auto fv = make_seeded_weights(static_cast<size_t>(kv_dim) * cfg_.dim, rng, inv_sqrt_dim);
        auto fo = make_seeded_weights(static_cast<size_t>(cfg_.dim) * cfg_.dim, rng, inv_sqrt_dim);
        lw.wq = make_weight_matrix(fq.data(), cfg_.dim, cfg_.dim, quant);
        lw.wk = make_weight_matrix(fk.data(), kv_dim, cfg_.dim, quant);
        lw.wv = make_weight_matrix(fv.data(), kv_dim, cfg_.dim, quant);
        lw.wo = make_weight_matrix(fo.data(), cfg_.dim, cfg_.dim, quant);

        auto f1 = make_seeded_weights(static_cast<size_t>(cfg_.hidden_dim) * cfg_.dim, rng, inv_sqrt_dim);
        auto f2 = make_seeded_weights(static_cast<size_t>(cfg_.dim) * cfg_.hidden_dim, rng, inv_sqrt_hid);
        auto f3 = make_seeded_weights(static_cast<size_t>(cfg_.hidden_dim) * cfg_.dim, rng, inv_sqrt_dim);
        lw.w1 = make_weight_matrix(f1.data(), cfg_.hidden_dim, cfg_.dim, quant);
        lw.w2 = make_weight_matrix(f2.data(), cfg_.dim, cfg_.hidden_dim, quant);
        lw.w3 = make_weight_matrix(f3.data(), cfg_.hidden_dim, cfg_.dim, quant);
    }

    final_norm_.assign(cfg_.dim, 1.0f);
    auto fhead = make_seeded_weights(static_cast<size_t>(cfg_.vocab_size) * cfg_.dim, rng, inv_sqrt_dim);
    lm_head_ = make_weight_matrix(fhead.data(), cfg_.vocab_size, cfg_.dim, quant);

    allocate_state();
    initialized_ = true;
    return true;
}

bool LlmEngine::load_vocab_file(const std::string& tok_path, std::string* err) {
    std::ifstream ifs(tok_path, std::ios::binary);
    if (!ifs.is_open()) {
        set_err(err, "Failed to open tokenizer file: " + tok_path);
        return false;
    }
    return load_vocab_stream(ifs, err);
}

bool LlmEngine::load_vocab_stream(std::istream& ifs, std::string* err) {
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "ETOK", 4) != 0) {
        set_err(err, "Invalid tokenizer magic (expected 'ETOK')");
        return false;
    }

    uint32_t ver = 0;
    uint32_t vocab_sz = 0;
    uint32_t bos = 1;
    uint32_t eos = 2;
    uint32_t style = 0;
    if (!read_pod(ifs, ver) || ver != 1 ||
        !read_pod(ifs, vocab_sz) ||
        !read_pod(ifs, bos) ||
        !read_pod(ifs, eos) ||
        !read_pod(ifs, style) ||
        vocab_sz == 0) {
        set_err(err, "Invalid ETOK header");
        return false;
    }

    std::vector<VocabEntry> entries(vocab_sz);
    std::unordered_map<std::string, uint32_t> p2i;
    p2i.reserve(vocab_sz);

    for (uint32_t i = 0; i < vocab_sz; ++i) {
        float score = 0.0f;
        uint32_t len = 0;
        if (!read_pod(ifs, score) || !read_pod(ifs, len) || len > 4096u) {
            set_err(err, "Truncated ETOK vocab entry");
            return false;
        }
        std::string piece(len, '\0');
        if (len > 0) {
            ifs.read(&piece[0], static_cast<std::streamsize>(len));
            if (!ifs) {
                set_err(err, "Unexpected EOF reading ETOK piece");
                return false;
            }
        }
        entries[i] = {piece, score};
        if (p2i.find(piece) == p2i.end()) {
            p2i.emplace(piece, i);
        }
    }

    vocab_ = std::move(entries);
    piece_to_id_ = std::move(p2i);
    cfg_.bos_token_id = bos;
    cfg_.eos_token_id = eos;
    tok_style_ = style;
    has_vocab_ = true;
    return true;
}

bool LlmEngine::validate_execution_plan(std::string* err) const {
    return validate_package_plan_impl(package_, vk_, err);
}

bool LlmEngine::load_exyllm_file(const std::string& path,
                                 gpu::VulkanComputeBackend* vk,
                                 std::string* err) {
    uint32_t version = 0;
    uint64_t file_size = 0;
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe.is_open()) {
            set_err(err, "Failed to open .exyllm file: " + path);
            return false;
        }
        char magic[4] = {};
        if (!probe.read(magic, 4) || std::memcmp(magic, "ELLM", 4) != 0) {
            set_err(err, "Invalid .exyllm magic header (expected 'ELLM')");
            return false;
        }
        if (!read_pod(probe, version)) {
            set_err(err, "Failed to read .exyllm header");
            return false;
        }
        probe.seekg(0, std::ios::end);
        file_size = static_cast<uint64_t>(probe.tellg());
    }

    const bool full_digest = verify_package_ || (file_size <= 1024ULL * 1024ULL * 1024ULL);
    if (version == EXYLLM_V4_VERSION) {
        ExyllmPackage pkg;
        std::string perr;
        if (!ExyllmPackage::open(path, pkg, &perr, full_digest)) {
            set_err(err, "Invalid .exyllm v4 package: " + perr);
            return false;
        }
        if (strict_plan_ && !validate_package_plan_impl(pkg, vk, err)) {
            return false;
        }
        const ExyllmSection* core = pkg.find("CORE");
        if (core == nullptr) {
            set_err(err, "v4 package has no CORE section");
            return false;
        }
        bool loaded = false;
        if (use_mmap_) {
            auto mapping = std::make_shared<MappedFileState>();
            std::string merr;
            if (mapping->open_ro(path, &merr, mmap_advice_)) {
                loaded = load_exyllm_mapped(mapping, core->offset, core->length, vk, err);
                if (!loaded) {
                    return false;
                }
            }
        }
        if (!loaded) {
            std::ifstream core_stream(path, std::ios::binary);
            if (!core_stream.is_open()) {
                set_err(err, "Failed to reopen .exyllm file for CORE streaming");
                return false;
            }
            core_stream.seekg(static_cast<std::streamoff>(core->offset), std::ios::beg);
            if (!load_exyllm_stream(core_stream, vk, err)) {
                return false;
            }
        }
        package_ = std::move(pkg);
        if (!package_.tokenizer_bytes.empty()) {
            std::istringstream tok_stream(
                std::string(reinterpret_cast<const char*>(package_.tokenizer_bytes.data()),
                            package_.tokenizer_bytes.size()));
            std::string terr;
            if (!load_vocab_stream(tok_stream, &terr)) {
                set_err(err, "v4 embedded tokenizer: " + terr);
                return false;
            }
        }
        if (strict_plan_ && !validate_execution_plan(err)) {
            initialized_ = false;
            return false;
        }
        return true;
    }

    if (strict_plan_) {
        set_err(err, "Strict plan enforcement requires an .exyllm v4 package with an embedded PLAN section");
        return false;
    }

    bool loaded = false;
    if (use_mmap_) {
        auto mapping = std::make_shared<MappedFileState>();
        std::string merr;
        if (mapping->open_ro(path, &merr, mmap_advice_)) {
            loaded = load_exyllm_mapped(mapping, 0ULL, static_cast<uint64_t>(mapping->size), vk, err);
            if (!loaded) {
                return false;
            }
        }
    }
    if (!loaded) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            set_err(err, "Failed to open .exyllm file: " + path);
            return false;
        }
        if (!load_exyllm_stream(ifs, vk, err)) {
            return false;
        }
    }
    const std::string sidecar_tok = path + ".tok";
    if (file_exists(sidecar_tok)) {
        std::string tok_err;
        load_vocab_file(sidecar_tok, &tok_err);
    }
    return true;
}

bool LlmEngine::load_exyllm_mapped(const std::shared_ptr<MappedFileState>& mapping,
                                   uint64_t core_offset, uint64_t core_length,
                                   gpu::VulkanComputeBackend* vk, std::string* err) {
    package_ = ExyllmPackage{};
    if (!mapping || !mapping->data || core_offset + 16u > mapping->size ||
        core_offset + core_length > mapping->size) {
        set_err(err, "Invalid mapped CORE range");
        return false;
    }
    const uint8_t* base = mapping->data + core_offset;
    const size_t total_size = static_cast<size_t>(core_length);
    size_t cursor = 0;

    auto read_u32_m = [&](uint32_t& out) -> bool {
        if (cursor + 4u > total_size) return false;
        std::memcpy(&out, base + cursor, 4u);
        cursor += 4u;
        return true;
    };
    auto read_f32_m = [&](float& out) -> bool {
        if (cursor + 4u > total_size) return false;
        std::memcpy(&out, base + cursor, 4u);
        cursor += 4u;
        return true;
    };

    if (total_size < 4u || std::memcmp(base, "ELLM", 4) != 0) {
        set_err(err, "Invalid .exyllm magic header (expected 'ELLM')");
        return false;
    }
    cursor = 4u;

    uint32_t version = 0;
    uint32_t quant_type = 0;
    LlmConfig cfg;
    if (!read_u32_m(version) || (version < 1 || version > 3) ||
        !read_u32_m(cfg.vocab_size) ||
        !read_u32_m(cfg.dim) ||
        !read_u32_m(cfg.hidden_dim) ||
        !read_u32_m(cfg.n_layers) ||
        !read_u32_m(cfg.n_heads) ||
        !read_u32_m(cfg.n_kv_heads) ||
        !read_u32_m(cfg.max_seq_len) ||
        !read_f32_m(cfg.rms_eps) ||
        !read_f32_m(cfg.rope_theta) ||
        !read_u32_m(quant_type)) {
        set_err(err, "Failed to read mapped .exyllm header");
        return false;
    }
    if (version >= 2) {
        if (!read_u32_m(cfg.rope_mode) ||
            !read_u32_m(cfg.bos_token_id) ||
            !read_u32_m(cfg.eos_token_id)) {
            set_err(err, "Failed to read mapped .exyllm v2 header");
            return false;
        }
    }
    bool fp16_emb = false;
    bool per_matrix_quant = false;
    uint32_t head_quant = quant_type;
    if (version >= 3) {
        uint32_t flags = 0;
        if (!read_u32_m(flags) || !read_u32_m(cfg.alt_eos_token_id)) {
            set_err(err, "Failed to read mapped .exyllm v3 header");
            return false;
        }
        cfg.has_qkv_bias = (flags & 1u) != 0u;
        fp16_emb = (flags & 2u) != 0u;
        if ((flags & 4u) != 0u) {
            head_quant = 1u;
        }
        per_matrix_quant = (flags & 8u) != 0u;
    }
    if (max_seq_len_override_ > 0u) {
        cfg.max_seq_len = std::min(cfg.max_seq_len, max_seq_len_override_);
    }
    if (!validate_config(cfg, err)) {
        return false;
    }
    if (quant_type > 3u) {
        set_err(err, "Unsupported quant_type in .exyllm header");
        return false;
    }

    const uint32_t head_dim = cfg.dim / cfg.n_heads;
    const uint32_t kv_dim = cfg.n_kv_heads * head_dim;
    bool used_mmap = false;

    FloatSliceView emb;
    std::vector<uint16_t> emb_f16;
    const uint16_t* emb_f16_ext = nullptr;
    size_t emb_f16_count = 0;
    const size_t emb_elems = static_cast<size_t>(cfg.vocab_size) * cfg.dim;
    if (fp16_emb) {
        const size_t need = emb_elems * sizeof(uint16_t);
        if (need > total_size || cursor > total_size - need) {
            set_err(err, "Failed to read FP16 embeddings from mapped .exyllm");
            return false;
        }
        const uint8_t* p = base + cursor;
        cursor += need;
        if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            emb_f16_ext = reinterpret_cast<const uint16_t*>(p);
            emb_f16_count = emb_elems;
            used_mmap = true;
        } else {
            emb_f16.resize(emb_elems);
            std::memcpy(emb_f16.data(), p, need);
        }
    } else if (!read_f32_slice_mapped(base, total_size, cursor, emb_elems, emb, used_mmap, err)) {
        return false;
    }

    auto read_layer_matrix_mapped = [&](uint32_t default_qt, uint32_t rows, uint32_t cols,
                                        WeightMatrix& out) -> bool {
        uint32_t mq = default_qt;
        if (per_matrix_quant) {
            if (!read_u32_m(mq)) {
                set_err(err, "Unexpected EOF reading per-matrix quant id in mapped .exyllm");
                return false;
            }
            if (mq > 3u) {
                set_err(err, "Unsupported per-matrix quant id in mapped .exyllm: " + std::to_string(mq));
                return false;
            }
        }
        return read_matrix_mapped(base, total_size, cursor, mq, rows, cols, out, used_mmap, err);
    };

    std::vector<TransformerLayerWeights> layers(cfg.n_layers);
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lw = layers[l];
        if (!read_f32_slice_mapped(base, total_size, cursor, cfg.dim, lw.attn_norm, used_mmap, err) ||
            !read_layer_matrix_mapped(quant_type, cfg.dim, cfg.dim, lw.wq) ||
            !read_layer_matrix_mapped(quant_type, kv_dim, cfg.dim, lw.wk) ||
            !read_layer_matrix_mapped(quant_type, kv_dim, cfg.dim, lw.wv)) {
            return false;
        }
        if (cfg.has_qkv_bias) {
            if (!read_f32_slice_mapped(base, total_size, cursor, cfg.dim, lw.bq, used_mmap, err) ||
                !read_f32_slice_mapped(base, total_size, cursor, kv_dim, lw.bk, used_mmap, err) ||
                !read_f32_slice_mapped(base, total_size, cursor, kv_dim, lw.bv, used_mmap, err)) {
                return false;
            }
        }
        if (!read_layer_matrix_mapped(quant_type, cfg.dim, cfg.dim, lw.wo) ||
            !read_f32_slice_mapped(base, total_size, cursor, cfg.dim, lw.ffn_norm, used_mmap, err) ||
            !read_layer_matrix_mapped(quant_type, cfg.hidden_dim, cfg.dim, lw.w1) ||
            !read_layer_matrix_mapped(quant_type, cfg.dim, cfg.hidden_dim, lw.w2) ||
            !read_layer_matrix_mapped(quant_type, cfg.hidden_dim, cfg.dim, lw.w3)) {
            return false;
        }
    }

    FloatSliceView fnorm;
    if (!read_f32_slice_mapped(base, total_size, cursor, cfg.dim, fnorm, used_mmap, err)) {
        return false;
    }
    WeightMatrix head;
    if (!read_layer_matrix_mapped(head_quant, cfg.vocab_size, cfg.dim, head)) {
        return false;
    }

    if (vk_) {
        vk_->clear_weight_cache();
    }

    cfg_ = cfg;
    vk_ = vk;
    mapped_file_ = mapping;
    mmap_weights_active_ = used_mmap;
    is_demo_ = false;
    has_vocab_ = false;
    vocab_.clear();
    piece_to_id_.clear();
    cached_tokens_.clear();
    quant_type_ = static_cast<QuantType>(quant_type);
    token_embedding_ = std::move(emb);
    token_embedding_f16_ = std::move(emb_f16);
    token_embedding_f16_ext_ = emb_f16_ext;
    token_embedding_f16_count_ = emb_f16_count;
    layers_ = std::move(layers);
    final_norm_ = std::move(fnorm);
    lm_head_ = std::move(head);
    allocate_state();
    initialized_ = true;
    return true;
}

bool LlmEngine::load_exyllm_stream(std::istream& ifs,
                                   gpu::VulkanComputeBackend* vk,
                                   std::string* err) {
    package_ = ExyllmPackage{};
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "ELLM", 4) != 0) {
        set_err(err, "Invalid .exyllm magic header (expected 'ELLM')");
        return false;
    }

    uint32_t version = 0;
    uint32_t quant_type = 0;
    LlmConfig cfg;
    if (!read_pod(ifs, version) || (version < 1 || version > 3) ||
        !read_pod(ifs, cfg.vocab_size) ||
        !read_pod(ifs, cfg.dim) ||
        !read_pod(ifs, cfg.hidden_dim) ||
        !read_pod(ifs, cfg.n_layers) ||
        !read_pod(ifs, cfg.n_heads) ||
        !read_pod(ifs, cfg.n_kv_heads) ||
        !read_pod(ifs, cfg.max_seq_len) ||
        !read_pod(ifs, cfg.rms_eps) ||
        !read_pod(ifs, cfg.rope_theta) ||
        !read_pod(ifs, quant_type)) {
        set_err(err, "Failed to read .exyllm header");
        return false;
    }

    if (version >= 2) {
        if (!read_pod(ifs, cfg.rope_mode) ||
            !read_pod(ifs, cfg.bos_token_id) ||
            !read_pod(ifs, cfg.eos_token_id)) {
            set_err(err, "Failed to read .exyllm v2 extended header");
            return false;
        }
    }
    bool fp16_emb = false;
    bool per_matrix_quant = false;
    uint32_t head_quant = quant_type;
    if (version >= 3) {
        uint32_t flags = 0;
        if (!read_pod(ifs, flags) ||
            !read_pod(ifs, cfg.alt_eos_token_id)) {
            set_err(err, "Failed to read .exyllm v3 extended header");
            return false;
        }
        cfg.has_qkv_bias = (flags & 1u) != 0u;
        fp16_emb = (flags & 2u) != 0u;
        if ((flags & 4u) != 0u) {
            head_quant = 1u;  // Mixed Q8_0 output head for cleaner logits
        }
        per_matrix_quant = (flags & 8u) != 0u;
    }

    if (max_seq_len_override_ > 0u) {
        cfg.max_seq_len = std::min(cfg.max_seq_len, max_seq_len_override_);
    }
    if (!validate_config(cfg, err)) {
        return false;
    }
    if (quant_type > 3u) {
        set_err(err, "Unsupported quant_type in .exyllm header");
        return false;
    }

    const uint32_t head_dim = cfg.dim / cfg.n_heads;
    const uint32_t kv_dim = cfg.n_kv_heads * head_dim;

    FloatSliceView emb;
    std::vector<uint16_t> emb_f16;
    const size_t emb_elems = static_cast<size_t>(cfg.vocab_size) * cfg.dim;
    if (fp16_emb) {
        emb_f16.resize(emb_elems);
        ifs.read(reinterpret_cast<char*>(emb_f16.data()),
                 static_cast<std::streamsize>(emb_elems * sizeof(uint16_t)));
        if (!ifs) {
            set_err(err, "Failed to read FP16 token embeddings from .exyllm file");
            return false;
        }
    } else if (!read_f32_slice_stream(ifs, emb, emb_elems)) {
        set_err(err, "Failed to read token embeddings from .exyllm file");
        return false;
    }

    auto read_layer_matrix_stream = [&](uint32_t default_qt, uint32_t rows, uint32_t cols,
                                        WeightMatrix& out) -> bool {
        uint32_t mq = default_qt;
        if (per_matrix_quant) {
            if (!read_pod(ifs, mq)) {
                set_err(err, "Unexpected EOF reading per-matrix quant id in .exyllm stream");
                return false;
            }
            if (mq > 3u) {
                set_err(err, "Unsupported per-matrix quant id in .exyllm stream: " + std::to_string(mq));
                return false;
            }
        }
        return read_matrix(ifs, mq, rows, cols, out, err);
    };

    std::vector<TransformerLayerWeights> layers(cfg.n_layers);
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lw = layers[l];
        if (!read_f32_slice_stream(ifs, lw.attn_norm, cfg.dim) ||
            !read_layer_matrix_stream(quant_type, cfg.dim, cfg.dim, lw.wq) ||
            !read_layer_matrix_stream(quant_type, kv_dim, cfg.dim, lw.wk) ||
            !read_layer_matrix_stream(quant_type, kv_dim, cfg.dim, lw.wv)) {
            return false;
        }
        if (cfg.has_qkv_bias) {
            if (!read_f32_slice_stream(ifs, lw.bq, cfg.dim) ||
                !read_f32_slice_stream(ifs, lw.bk, kv_dim) ||
                !read_f32_slice_stream(ifs, lw.bv, kv_dim)) {
                set_err(err, "Failed to read QKV bias vectors from .exyllm v3 file");
                return false;
            }
        }
        if (!read_layer_matrix_stream(quant_type, cfg.dim, cfg.dim, lw.wo) ||
            !read_f32_slice_stream(ifs, lw.ffn_norm, cfg.dim) ||
            !read_layer_matrix_stream(quant_type, cfg.hidden_dim, cfg.dim, lw.w1) ||
            !read_layer_matrix_stream(quant_type, cfg.dim, cfg.hidden_dim, lw.w2) ||
            !read_layer_matrix_stream(quant_type, cfg.hidden_dim, cfg.dim, lw.w3)) {
            return false;
        }
    }

    FloatSliceView fnorm;
    if (!read_f32_slice_stream(ifs, fnorm, cfg.dim)) {
        set_err(err, "Failed to read final_norm from .exyllm file");
        return false;
    }
    WeightMatrix head;
    if (!read_layer_matrix_stream(head_quant, cfg.vocab_size, cfg.dim, head)) {
        return false;
    }

    if (vk_) {
        vk_->clear_weight_cache();
    }

    cfg_ = cfg;
    vk_ = vk;
    mapped_file_.reset();
    mmap_weights_active_ = false;
    is_demo_ = false;
    has_vocab_ = false;
    vocab_.clear();
    piece_to_id_.clear();
    cached_tokens_.clear();
    quant_type_ = static_cast<QuantType>(quant_type);
    token_embedding_ = std::move(emb);
    token_embedding_f16_ = std::move(emb_f16);
    token_embedding_f16_ext_ = nullptr;
    token_embedding_f16_count_ = 0;
    layers_ = std::move(layers);
    final_norm_ = std::move(fnorm);
    lm_head_ = std::move(head);
    allocate_state();
    initialized_ = true;
    return true;
}

std::vector<uint32_t> LlmEngine::encode_prompt(const std::string& prompt) const {
    if (!has_vocab_ || vocab_.empty()) {
        std::vector<uint32_t> tokens;
        if (prompt.empty()) {
            tokens.push_back(1u % cfg_.vocab_size);
        } else {
            tokens.reserve(prompt.size());
            for (unsigned char ch : prompt) {
                tokens.push_back(static_cast<uint32_t>(ch) % cfg_.vocab_size);
            }
        }
        return tokens;
    }

    std::vector<uint32_t> tokens;
    tokens.reserve(prompt.size() + 4);
    // Only prepend BOS automatically when prompt doesn't already start with a ChatML special tag
    const bool starts_with_special = (prompt.rfind("<|", 0) == 0);
    if (!starts_with_special && tok_style_ == 0 && cfg_.bos_token_id < cfg_.vocab_size) {
        tokens.push_back(cfg_.bos_token_id);
    }
    if (prompt.empty()) {
        return tokens;
    }

    auto run_bpe_piece = [&](const std::string& norm) {
        std::vector<uint32_t> seq;
        size_t i = 0;
        while (i < norm.size()) {
            const unsigned char b = static_cast<unsigned char>(norm[i]);
            size_t cp_len = 1;
            if ((b & 0xE0u) == 0xC0u) cp_len = 2;
            else if ((b & 0xF0u) == 0xE0u) cp_len = 3;
            else if ((b & 0xF8u) == 0xF0u) cp_len = 4;
            if (i + cp_len > norm.size()) cp_len = 1;

            std::string ch = norm.substr(i, cp_len);
            auto it = piece_to_id_.find(ch);
            if (it != piece_to_id_.end()) {
                seq.push_back(it->second);
            } else {
                for (size_t k = 0; k < ch.size(); ++k) {
                    char byte_tok[16];
                    std::snprintf(byte_tok, sizeof(byte_tok), "<0x%02X>",
                                  static_cast<unsigned char>(ch[k]));
                    auto bit = piece_to_id_.find(byte_tok);
                    if (bit != piece_to_id_.end()) {
                        seq.push_back(bit->second);
                    } else {
                        auto raw_it = piece_to_id_.find(ch.substr(k, 1));
                        if (raw_it != piece_to_id_.end()) {
                            seq.push_back(raw_it->second);
                        }
                    }
                }
            }
            i += cp_len;
        }

        while (seq.size() >= 2) {
            float best_score = -1e30f;
            uint32_t best_id = 0;
            size_t best_pos = seq.size();
            for (size_t p = 0; p + 1 < seq.size(); ++p) {
                if (seq[p] >= vocab_.size() || seq[p + 1] >= vocab_.size()) continue;
                std::string merged = vocab_[seq[p]].piece + vocab_[seq[p + 1]].piece;
                auto it = piece_to_id_.find(merged);
                if (it != piece_to_id_.end()) {
                    const float sc = vocab_[it->second].score;
                    if (sc > best_score) {
                        best_score = sc;
                        best_id = it->second;
                        best_pos = p;
                    }
                }
            }
            if (best_pos == seq.size()) break;
            seq[best_pos] = best_id;
            seq.erase(seq.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
        }

        for (uint32_t id : seq) {
            if (id < cfg_.vocab_size) tokens.push_back(id);
        }
    };

    auto bpe_encode_chunk = [&](const std::string& chunk) {
        if (tok_style_ == 2) {
            auto is_letter = [](unsigned char b) -> bool {
                return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b >= 0x80u;
            };
            size_t ci = 0;
            const size_t n = chunk.size();
            while (ci < n) {
                const unsigned char c = static_cast<unsigned char>(chunk[ci]);
                if (c == '\r' || c == '\n') {
                    size_t end = ci + 1;
                    while (end < n && (chunk[end] == '\r' || chunk[end] == '\n')) ++end;
                    run_bpe_piece(chunk.substr(ci, end - ci));
                    ci = end;
                } else if (is_letter(c) || (c == ' ' && ci + 1 < n && is_letter(static_cast<unsigned char>(chunk[ci + 1])))) {
                    size_t end = ci + 1;
                    while (end < n && is_letter(static_cast<unsigned char>(chunk[end]))) ++end;
                    run_bpe_piece(chunk.substr(ci, end - ci));
                    ci = end;
                } else if (c >= '0' && c <= '9') {
                    run_bpe_piece(chunk.substr(ci, 1));
                    ++ci;
                } else if (c == ' ' || c == '\t') {
                    size_t end = ci + 1;
                    while (end < n && (chunk[end] == ' ' || chunk[end] == '\t')) {
                        if (end + 1 < n && is_letter(static_cast<unsigned char>(chunk[end + 1]))) break;
                        ++end;
                    }
                    run_bpe_piece(chunk.substr(ci, end - ci));
                    ci = end;
                } else {
                    run_bpe_piece(chunk.substr(ci, 1));
                    ++ci;
                }
            }
            return;
        }

        std::string norm;
        if (tok_style_ == 0) {
            norm.reserve(chunk.size() * 2 + 4);
            if (piece_to_id_.find("\xE2\x96\x81") != piece_to_id_.end()) {
                norm += "\xE2\x96\x81";
            }
            for (unsigned char c : chunk) {
                if (c == ' ') norm += "\xE2\x96\x81";
                else norm.push_back(static_cast<char>(c));
            }
        } else {
            for (unsigned char c : chunk) {
                if (c == ' ') norm += "\xC4\xA0";
                else if (c == '\n') norm += "\xC4\x8A";
                else norm.push_back(static_cast<char>(c));
            }
        }
        run_bpe_piece(norm);
    };

    // Match known atomic special tokens (<|im_start|>, <|im_end|>, <|endoftext|>, <s>, </s>)
    static const char* kSpecialTags[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|assistant|>", "<|user|>", "<|system|>"
    };
    size_t pos = 0;
    while (pos < prompt.size()) {
        size_t next_tag_pos = std::string::npos;
        size_t next_tag_len = 0;
        uint32_t next_tag_id = 0;
        for (const char* tag : kSpecialTags) {
            auto it = piece_to_id_.find(tag);
            if (it == piece_to_id_.end()) continue;
            size_t found = prompt.find(tag, pos);
            if (found != std::string::npos && (next_tag_pos == std::string::npos || found < next_tag_pos)) {
                next_tag_pos = found;
                next_tag_len = std::strlen(tag);
                next_tag_id = it->second;
            }
        }
        if (next_tag_pos == std::string::npos) {
            bpe_encode_chunk(prompt.substr(pos));
            break;
        }
        if (next_tag_pos > pos) {
            bpe_encode_chunk(prompt.substr(pos, next_tag_pos - pos));
        }
        if (next_tag_id < cfg_.vocab_size) {
            tokens.push_back(next_tag_id);
        }
        pos = next_tag_pos + next_tag_len;
    }

    if (tokens.empty()) {
        tokens.push_back(cfg_.bos_token_id < cfg_.vocab_size ? cfg_.bos_token_id : 0u);
    }
    return tokens;
}

std::string LlmEngine::decode_token(uint32_t token_id) const {
    if (!has_vocab_ || token_id >= vocab_.size()) {
        return std::string(1, static_cast<char>(token_id & 0xFFu));
    }
    std::string piece = vocab_[token_id].piece;
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        char* endptr = nullptr;
        unsigned long val = std::strtoul(piece.c_str() + 3, &endptr, 16);
        if (endptr && *endptr == '>') {
            return std::string(1, static_cast<char>(val & 0xFFul));
        }
    }
    replace_all(piece, "\xE2\x96\x81", " ");
    replace_all(piece, "\xC4\xA0", " ");
    replace_all(piece, "\xC4\x8A", "\n");
    return piece;
}

bool LlmEngine::run_rmsnorm(const float* x, const float* w, float* out,
                            uint32_t cols, std::string* err) {
    (void)err;
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
        const float v = x[c];
        sum_sq += v * v;
    }
    const float scale =
        1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + cfg_.rms_eps);
    for (uint32_t c = 0; c < cols; ++c) {
        out[c] = x[c] * scale * w[c];
    }
    return true;
}

void LlmEngine::matvec_q4_0_cpu_range(const Q4_0Matrix& q4,
                                      uint32_t cols,
                                      const float* x,
                                      float* y,
                                      uint32_t row_begin,
                                      uint32_t row_end) {
    const uint32_t pad_cols = q4.padded_cols();
    const uint32_t* w_ptr = q4.packed_ptr();
    const float* s_ptr = q4.scales_ptr();
    const uint32_t words_per_row = pad_cols / 8u;
    const uint32_t blocks_per_row = pad_cols / 32u;
    for (uint32_t m = row_begin; m < row_end; ++m) {
        double acc = 0.0;
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const float scale = s_ptr[static_cast<size_t>(m) * blocks_per_row + b];
            const uint32_t k_start = b * 32u;
            double block_dot = 0.0;
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t word =
                    w_ptr[static_cast<size_t>(m) * words_per_row + b * 4u + g];
                for (uint32_t nib = 0; nib < 8u; ++nib) {
                    const uint32_t k = k_start + g * 8u + nib;
                    if (k < cols) {
                        const int32_t q = static_cast<int32_t>((word >> (nib * 4u)) & 0xFu) - 8;
                        block_dot += static_cast<double>(q) * static_cast<double>(x[k]);
                    }
                }
            }
            acc += static_cast<double>(scale) * block_dot;
        }
        y[m] = static_cast<float>(acc);
    }
}

bool LlmEngine::cpu_gpu_coop_matvec_split(const WeightMatrix& w,
                                          const float* x,
                                          float* y,
                                          std::string* err,
                                          const CoopGpuDispatchFn& gpu_dispatch_override) {
    if (w.quant != QuantType::Q4_0) {
        set_err(err, "cpu_gpu_coop_matvec_split requires Q4_0 weights");
        return false;
    }
    if (w.rows == 0u || w.cols == 0u) {
        return true;
    }
    if (!gpu_dispatch_override && (!vk_ || !vk_->is_initialized())) {
        set_err(err, "cpu_gpu_coop_matvec_split requires an initialized VulkanComputeBackend");
        return false;
    }

    const uint32_t pad_cols = w.q4.padded_cols();
    const uint32_t* w_ptr = w.q4.packed_ptr();
    const float* s_ptr = w.q4.scales_ptr();
    const uint32_t words_per_row = pad_cols / 8u;
    const uint32_t blocks_per_row = pad_cols / 32u;

    const float* x_ptr = x;
    if (pad_cols != w.cols) {
        x_pad_.assign(pad_cols, 0.0f);
        std::memcpy(x_pad_.data(), x, static_cast<size_t>(w.cols) * sizeof(float));
        x_ptr = x_pad_.data();
    }

    const uint32_t cpu_rows = (w.rows >= 256u) ? std::max<uint32_t>(1u, w.rows / 5u) : 0u;
    const uint32_t gpu_rows = w.rows - cpu_rows;

    auto dispatch_gpu_slice = [&](uint32_t r_start, uint32_t r_count) -> bool {
        if (r_count == 0u) return true;
        if (gpu_dispatch_override) {
            return gpu_dispatch_override(r_start, r_count, x_ptr, y + r_start, err);
        }
        const uint32_t* gw = w_ptr + static_cast<size_t>(r_start) * words_per_row;
        const float* gs = s_ptr + static_cast<size_t>(r_start) * blocks_per_row;
        const size_t gpu_bytes = static_cast<size_t>(r_count) * words_per_row * sizeof(uint32_t);
        const size_t cache_cap = static_cast<size_t>(vk_->max_cache_bytes());
        constexpr size_t kMaxStreamChunkBytes = 64ULL * 1024ULL * 1024ULL;
        if (gpu_bytes > kMaxStreamChunkBytes && gpu_bytes > cache_cap) {
            const uint32_t row_bytes = std::max<uint32_t>(1u, words_per_row * sizeof(uint32_t));
            const uint32_t chunk_rows =
                std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxStreamChunkBytes / row_bytes));
            for (uint32_t r0 = 0u; r0 < r_count; r0 += chunk_rows) {
                const uint32_t rc = std::min<uint32_t>(chunk_rows, r_count - r0);
                if (!vk_->matvec_q4_0(gw + static_cast<size_t>(r0) * words_per_row,
                                      gs + static_cast<size_t>(r0) * blocks_per_row,
                                      x_ptr, y + r_start + r0, rc, pad_cols, nullptr, err, false)) {
                    return false;
                }
            }
            return true;
        }
        return vk_->matvec_q4_0(gw, gs, x_ptr, y + r_start,
                                r_count, pad_cols, nullptr, err, true);
    };

    if (cpu_rows == 0u) {
        return dispatch_gpu_slice(0u, w.rows);
    }

    double cpu_thread_ms = 0.0;
    std::thread cpu_worker([&]() {
        const auto c0 = std::chrono::steady_clock::now();
        matvec_q4_0_cpu_range(w.q4, w.cols, x_ptr, y, 0u, cpu_rows);
        const auto c1 = std::chrono::steady_clock::now();
        cpu_thread_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
    });

    const auto g0 = std::chrono::steady_clock::now();
    const bool gpu_ok = dispatch_gpu_slice(cpu_rows, gpu_rows);
    const auto g1 = std::chrono::steady_clock::now();
    const double gpu_thread_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();

    cpu_worker.join();
    coop_cpu_ms_ += cpu_thread_ms;
    coop_gpu_ms_ += gpu_thread_ms;
    ++coop_split_count_;
    return gpu_ok;
}

bool LlmEngine::run_matvec(const WeightMatrix& w, const float* x, float* y,
                           std::string* err) {
    if (w.quant == QuantType::Q8_0) {
        const uint32_t pad_cols = w.q8.padded_cols();
        const int32_t* w_ptr = w.q8.packed_ptr();
        const float* s_ptr = w.q8.scales_ptr();
        if (vk_ && vk_->is_initialized()) {
            const float* x_ptr = x;
            if (pad_cols != w.cols) {
                x_pad_.assign(pad_cols, 0.0f);
                std::memcpy(x_pad_.data(), x, static_cast<size_t>(w.cols) * sizeof(float));
                x_ptr = x_pad_.data();
            }
            const uint32_t words_per_row = pad_cols / 4u;
            const uint32_t blocks_per_row = pad_cols / 32u;
            const size_t total_bytes = static_cast<size_t>(w.rows) * words_per_row * sizeof(int32_t);
            const size_t cache_cap = static_cast<size_t>(vk_->max_cache_bytes());
            // When streaming a huge matrix (e.g. 7B lm_head ~545 MiB) that won't fit in cache,
            // chunk by rows (~64 MiB per dispatch) so slot_buffers[0] never triggers OOM/maxStorageBufferRange.
            constexpr size_t kMaxStreamChunkBytes = 64ULL * 1024ULL * 1024ULL;
            if (total_bytes > kMaxStreamChunkBytes && total_bytes > cache_cap) {
                const uint32_t row_bytes = std::max<uint32_t>(1u, words_per_row * sizeof(int32_t));
                const uint32_t chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxStreamChunkBytes / row_bytes));
                for (uint32_t r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                    const uint32_t rc = std::min<uint32_t>(chunk_rows, w.rows - r0);
                    if (!vk_->matvec_q8_0(w_ptr + static_cast<size_t>(r0) * words_per_row,
                                          s_ptr + static_cast<size_t>(r0) * blocks_per_row,
                                          x_ptr, y + r0, rc, pad_cols, nullptr, err, false)) {
                        return false;
                    }
                }
                return true;
            }
            return vk_->matvec_q8_0(w_ptr, s_ptr, x_ptr, y,
                                    w.rows, pad_cols, nullptr, err, true);
        }
        const uint32_t words_per_row = pad_cols / 4u;
        const uint32_t blocks_per_row = pad_cols / 32u;
        for (uint32_t m = 0; m < w.rows; ++m) {
            double acc = 0.0;
            for (uint32_t b = 0; b < blocks_per_row; ++b) {
                const float scale = s_ptr[static_cast<size_t>(m) * blocks_per_row + b];
                const uint32_t k_start = b * 32u;
                double block_dot = 0.0;
                for (uint32_t g = 0; g < 8u; ++g) {
                    const uint32_t word = static_cast<uint32_t>(
                        w_ptr[static_cast<size_t>(m) * words_per_row + b * 8u + g]);
                    for (uint32_t byte_i = 0; byte_i < 4u; ++byte_i) {
                        const uint32_t k = k_start + g * 4u + byte_i;
                        if (k < w.cols) {
                            const int8_t q = static_cast<int8_t>((word >> (byte_i * 8u)) & 0xFFu);
                            block_dot += static_cast<double>(q) * static_cast<double>(x[k]);
                        }
                    }
                }
                acc += static_cast<double>(scale) * block_dot;
            }
            y[m] = static_cast<float>(acc);
        }
        return true;
    }

    if (w.quant == QuantType::Q4_0) {
        if (vk_ && vk_->is_initialized()) {
            if (cpu_gpu_coop_ && w.rows >= 256u) {
                return cpu_gpu_coop_matvec_split(w, x, y, err);
            }
            const uint32_t pad_cols = w.q4.padded_cols();
            const uint32_t* w_ptr = w.q4.packed_ptr();
            const float* s_ptr = w.q4.scales_ptr();
            const float* x_ptr = x;
            if (pad_cols != w.cols) {
                x_pad_.assign(pad_cols, 0.0f);
                std::memcpy(x_pad_.data(), x, static_cast<size_t>(w.cols) * sizeof(float));
                x_ptr = x_pad_.data();
            }
            const uint32_t words_per_row = pad_cols / 8u;
            const uint32_t blocks_per_row = pad_cols / 32u;
            const size_t total_bytes = static_cast<size_t>(w.rows) * words_per_row * sizeof(uint32_t);
            const size_t cache_cap = static_cast<size_t>(vk_->max_cache_bytes());
            constexpr size_t kMaxStreamChunkBytes = 64ULL * 1024ULL * 1024ULL;
            if (total_bytes > kMaxStreamChunkBytes && total_bytes > cache_cap) {
                const uint32_t row_bytes = std::max<uint32_t>(1u, words_per_row * sizeof(uint32_t));
                const uint32_t chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxStreamChunkBytes / row_bytes));
                for (uint32_t r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                    const uint32_t rc = std::min<uint32_t>(chunk_rows, w.rows - r0);
                    if (!vk_->matvec_q4_0(w_ptr + static_cast<size_t>(r0) * words_per_row,
                                          s_ptr + static_cast<size_t>(r0) * blocks_per_row,
                                          x_ptr, y + r0, rc, pad_cols, nullptr, err, false)) {
                        return false;
                    }
                }
                return true;
            }
            return vk_->matvec_q4_0(w_ptr, s_ptr, x_ptr, y,
                                    w.rows, pad_cols, nullptr, err, true);
        }
        matvec_q4_0_cpu_range(w.q4, w.cols, x, y, 0u, w.rows);
        return true;
    }

    if (w.quant == QuantType::FP16) {
        const uint32_t pad_cols = w.f16.padded_cols();
        const uint32_t* w_ptr = w.f16.packed_ptr();
        if (vk_ && vk_->is_initialized()) {
            const float* x_ptr = x;
            if (pad_cols != w.cols) {
                x_pad_.assign(pad_cols, 0.0f);
                std::memcpy(x_pad_.data(), x, static_cast<size_t>(w.cols) * sizeof(float));
                x_ptr = x_pad_.data();
            }
            return vk_->matvec_f16(w_ptr, x_ptr, y,
                                   w.rows, pad_cols, nullptr, err, true);
        }
        const uint32_t words_per_row = pad_cols / 2u;
        for (uint32_t m = 0; m < w.rows; ++m) {
            double acc = 0.0;
            for (uint32_t p = 0; p < words_per_row; ++p) {
                const uint32_t word = w_ptr[static_cast<size_t>(m) * words_per_row + p];
                const uint32_t k0 = p * 2u;
                const uint32_t k1 = k0 + 1u;
                acc += static_cast<double>(float16_to_float32(static_cast<uint16_t>(word & 0xFFFFu))) *
                       static_cast<double>(x[k0]);
                if (k1 < w.cols) {
                    acc += static_cast<double>(float16_to_float32(static_cast<uint16_t>((word >> 16) & 0xFFFFu))) *
                           static_cast<double>(x[k1]);
                }
            }
            y[m] = static_cast<float>(acc);
        }
        return true;
    }

    // F32
    const float* w_ptr = w.f32_ptr();
    if (vk_ && vk_->is_initialized()) {
        return vk_->matmul(w_ptr, x, y, w.rows, 1u, w.cols, nullptr, err);
    }
    for (uint32_t m = 0; m < w.rows; ++m) {
        const float* row_ptr = w_ptr + static_cast<size_t>(m) * w.cols;
        double acc = 0.0;
        for (uint32_t k = 0; k < w.cols; ++k) {
            acc += static_cast<double>(row_ptr[k]) * static_cast<double>(x[k]);
        }
        y[m] = static_cast<float>(acc);
    }
    return true;
}

bool LlmEngine::run_matvec_batch(const WeightMatrix* const* mats, float* const* outs,
                                 uint32_t count, const float* x, std::string* err) {
    if (count == 0u) return true;
    if (cpu_gpu_coop_ && vk_ && vk_->is_initialized()) {
        bool has_coop_q4 = false;
        for (uint32_t i = 0; i < count; ++i) {
            if (mats[i]->quant == QuantType::Q4_0 && mats[i]->rows >= 256u) {
                has_coop_q4 = true;
                break;
            }
        }
        if (has_coop_q4) {
            for (uint32_t i = 0; i < count; ++i) {
                if (!run_matvec(*mats[i], x, outs[i], err)) return false;
            }
            return true;
        }
    }
    if (vk_ && vk_->is_initialized() && count <= 4u) {
        const QuantType q = mats[0]->quant;
        const uint32_t cols = mats[0]->cols;
        bool uniform = (q == QuantType::Q4_0 || q == QuantType::Q8_0);
        for (uint32_t i = 1; i < count && uniform; ++i) {
            if (mats[i]->quant != q || mats[i]->cols != cols) {
                uniform = false;
            }
        }
        if (uniform) {
            const uint32_t pad_cols = (q == QuantType::Q4_0)
                ? mats[0]->q4.padded_cols() : mats[0]->q8.padded_cols();
            const float* x_ptr = x;
            if (pad_cols != cols) {
                x_pad_.assign(pad_cols, 0.0f);
                std::memcpy(x_pad_.data(), x, static_cast<size_t>(cols) * sizeof(float));
                x_ptr = x_pad_.data();
            }
            if (q == QuantType::Q4_0) {
                gpu::VulkanComputeBackend::Q4_0BatchItem items[4]{};
                for (uint32_t i = 0; i < count; ++i) {
                    items[i] = {mats[i]->q4.packed_ptr(), mats[i]->q4.scales_ptr(), outs[i], mats[i]->rows};
                }
                return vk_->matvec_q4_0_batch(items, count, x_ptr, pad_cols, nullptr, err, true);
            } else {
                gpu::VulkanComputeBackend::Q8_0BatchItem items[4]{};
                for (uint32_t i = 0; i < count; ++i) {
                    items[i] = {mats[i]->q8.packed_ptr(), mats[i]->q8.scales_ptr(), outs[i], mats[i]->rows};
                }
                return vk_->matvec_q8_0_batch(items, count, x_ptr, pad_cols, nullptr, err, true);
            }
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!run_matvec(*mats[i], x, outs[i], err)) return false;
    }
    return true;
}

bool LlmEngine::run_rope(const float* in, float* out, uint32_t num_heads,
                         uint32_t head_dim, uint32_t pos, std::string* err) {
    (void)err;
    const uint32_t half_dim = head_dim / 2u;
    const float fpos = static_cast<float>(pos);
    for (uint32_t j = 0; j < half_dim; ++j) {
        const float freq = (j < rope_inv_freq_.size())
            ? rope_inv_freq_[j]
            : static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta),
                                          -2.0 * static_cast<double>(j) / static_cast<double>(head_dim)));
        const float angle = fpos * freq;
        const float c = std::cosf(angle);
        const float s = std::sinf(angle);
        for (uint32_t h = 0; h < num_heads; ++h) {
            const size_t h_base = static_cast<size_t>(h) * head_dim;
            const size_t i0 = (cfg_.rope_mode == 1u) ? (h_base + j) : (h_base + 2u * j);
            const size_t i1 = (cfg_.rope_mode == 1u) ? (h_base + half_dim + j) : (i0 + 1u);
            const float x0 = in[i0];
            const float x1 = in[i1];
            out[i0] = x0 * c - x1 * s;
            out[i1] = x0 * s + x1 * c;
        }
    }
    if ((head_dim & 1u) != 0u) {
        for (uint32_t h = 0; h < num_heads; ++h) {
            const size_t h_base = static_cast<size_t>(h) * head_dim;
            out[h_base + head_dim - 1u] = in[h_base + head_dim - 1u];
        }
    }
    return true;
}

bool LlmEngine::run_silu(const float* in, float* out, uint32_t count, std::string* err) {
    (void)err;
    for (uint32_t i = 0; i < count; ++i) {
        const float v = in[i];
        out[i] = v / (1.0f + std::expf(-v));
    }
    return true;
}

bool LlmEngine::run_softmax(const float* in, float* out, uint32_t rows, uint32_t cols,
                            std::string* err) {
    (void)err;
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * cols;
        float row_max = in[base];
        for (uint32_t c = 1; c < cols; ++c) {
            row_max = std::max(row_max, in[base + c]);
        }
        float sum = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            const float e = std::expf(in[base + c] - row_max);
            out[base + c] = e;
            sum += e;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            out[base + c] *= inv;
        }
    }
    return true;
}

void LlmEngine::load_token_embedding(uint32_t token_id, float* dst) const {
    const uint32_t dim = cfg_.dim;
    if (token_embedding_f16_ext_ != nullptr || !token_embedding_f16_.empty()) {
        const uint16_t* emb_ptr = token_embedding_f16_ext_
            ? token_embedding_f16_ext_
            : token_embedding_f16_.data();
        const size_t base = static_cast<size_t>(token_id) * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            dst[i] = float16_to_float32(emb_ptr[base + i]);
        }
    } else {
        std::memcpy(dst,
                    token_embedding_.data() + static_cast<size_t>(token_id) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
    }
}

bool LlmEngine::run_attention_step(uint32_t layer_idx,
                                   uint32_t pos,
                                   float* q_buf,
                                   float* k_buf,
                                   float* v_buf,
                                   float* attn_out,
                                   std::string* err) {
    const auto& lw = layers_[layer_idx];
    const uint32_t dim = cfg_.dim;
    const uint32_t head_dim = dim / cfg_.n_heads;
    const uint32_t kv_dim = cfg_.n_kv_heads * head_dim;
    const uint32_t kv_mul = cfg_.n_heads / cfg_.n_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const uint32_t seq_len = pos + 1u;

    if (cfg_.has_qkv_bias) {
        const float* bq = lw.bq.data();
        const float* bk = lw.bk.data();
        const float* bv = lw.bv.data();
        for (uint32_t i = 0; i < dim && i < lw.bq.size(); ++i) q_buf[i] += bq[i];
        for (uint32_t i = 0; i < kv_dim && i < lw.bk.size(); ++i) k_buf[i] += bk[i];
        for (uint32_t i = 0; i < kv_dim && i < lw.bv.size(); ++i) v_buf[i] += bv[i];
    }
    if (!run_rope(q_buf, q_rot_.data(), cfg_.n_heads, head_dim, pos, err) ||
        !run_rope(k_buf, k_rot_.data(), cfg_.n_kv_heads, head_dim, pos, err)) {
        return false;
    }

    const size_t cache_off = static_cast<size_t>(pos) * kv_dim;
    if (kv_cache_q8_) {
        quantize_kv_row(k_rot_.data(), kv_dim, k_cache_q8_[layer_idx].data() + cache_off,
                        &k_cache_scales_[layer_idx][pos]);
        quantize_kv_row(v_buf, kv_dim, v_cache_q8_[layer_idx].data() + cache_off,
                        &v_cache_scales_[layer_idx][pos]);
    } else {
        std::memcpy(k_cache_[layer_idx].data() + cache_off, k_rot_.data(),
                    static_cast<size_t>(kv_dim) * sizeof(float));
        std::memcpy(v_cache_[layer_idx].data() + cache_off, v_buf,
                    static_cast<size_t>(kv_dim) * sizeof(float));
    }

    for (uint32_t h = 0; h < cfg_.n_heads; ++h) {
        const float* qh = q_rot_.data() + static_cast<size_t>(h) * head_dim;
        const uint32_t kv_h = h / kv_mul;
        float* att_row = att_scores_.data() + static_cast<size_t>(h) * seq_len;
        for (uint32_t t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            if (kv_cache_q8_) {
                const int8_t* kh = k_cache_q8_[layer_idx].data() +
                                   static_cast<size_t>(t) * kv_dim +
                                   static_cast<size_t>(kv_h) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                }
                dot *= static_cast<double>(k_cache_scales_[layer_idx][t]);
            } else {
                const float* kh = k_cache_[layer_idx].data() +
                                  static_cast<size_t>(t) * kv_dim +
                                  static_cast<size_t>(kv_h) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                }
            }
            att_row[t] = static_cast<float>(dot) * inv_sqrt_hd;
        }
    }

    if (!run_softmax(att_scores_.data(), att_probs_.data(), cfg_.n_heads, seq_len, err)) {
        return false;
    }

    std::fill(attn_out, attn_out + dim, 0.0f);
    for (uint32_t h = 0; h < cfg_.n_heads; ++h) {
        float* xbh = attn_out + static_cast<size_t>(h) * head_dim;
        const uint32_t kv_h = h / kv_mul;
        const float* probs = att_probs_.data() + static_cast<size_t>(h) * seq_len;
        for (uint32_t t = 0; t < seq_len; ++t) {
            const float p = probs[t];
            if (kv_cache_q8_) {
                const int8_t* vh = v_cache_q8_[layer_idx].data() +
                                   static_cast<size_t>(t) * kv_dim +
                                   static_cast<size_t>(kv_h) * head_dim;
                const float vs = p * v_cache_scales_[layer_idx][t];
                for (uint32_t d = 0; d < head_dim; ++d) {
                    xbh[d] += vs * static_cast<float>(vh[d]);
                }
            } else {
                const float* vh = v_cache_[layer_idx].data() +
                                  static_cast<size_t>(t) * kv_dim +
                                  static_cast<size_t>(kv_h) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    xbh[d] += p * vh[d];
                }
            }
        }
    }
    return true;
}

bool LlmEngine::forward_token(uint32_t token_id, uint32_t pos,
                              std::vector<float>& logits, std::string* err) {
    if (!initialized_) {
        set_err(err, "LlmEngine is not initialized");
        return false;
    }
    if (token_id >= cfg_.vocab_size) {
        set_err(err, "token_id out of range");
        return false;
    }
    if (pos >= cfg_.max_seq_len) {
        set_err(err, "Sequence position exceeds max_seq_len");
        return false;
    }

    const uint32_t dim = cfg_.dim;
    load_token_embedding(token_id, x_.data());

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];

        if (!run_rmsnorm(x_.data(), lw.attn_norm.data(), xb_.data(), dim, err)) {
            return false;
        }
        {
            const WeightMatrix* qkv_mats[3] = {&lw.wq, &lw.wk, &lw.wv};
            float* qkv_outs[3] = {q_.data(), k_.data(), v_.data()};
            if (!run_matvec_batch(qkv_mats, qkv_outs, 3u, xb_.data(), err)) {
                return false;
            }
        }
        if (!run_attention_step(l, pos, q_.data(), k_.data(), v_.data(), xb_.data(), err)) {
            return false;
        }
        if (!run_matvec(lw.wo, xb_.data(), xb2_.data(), err)) {
            return false;
        }
        for (uint32_t i = 0; i < dim; ++i) {
            x_[i] += xb2_[i];
        }

        if (!run_rmsnorm(x_.data(), lw.ffn_norm.data(), xb_.data(), dim, err)) {
            return false;
        }
        {
            const WeightMatrix* ffn_mats[2] = {&lw.w1, &lw.w3};
            float* ffn_outs[2] = {hb_.data(), hb2_.data()};
            if (!run_matvec_batch(ffn_mats, ffn_outs, 2u, xb_.data(), err)) {
                return false;
            }
        }
        for (uint32_t i = 0; i < cfg_.hidden_dim; ++i) {
            const float h = hb_[i];
            hb_act_[i] = (h / (1.0f + std::expf(-h))) * hb2_[i];
        }
        if (!run_matvec(lw.w2, hb_act_.data(), xb_.data(), err)) {
            return false;
        }
        for (uint32_t i = 0; i < dim; ++i) {
            x_[i] += xb_[i];
        }
    }

    if (!run_rmsnorm(x_.data(), final_norm_.data(), xb_.data(), dim, err)) {
        return false;
    }

    logits.resize(cfg_.vocab_size);
    return run_matvec(lm_head_, xb_.data(), logits.data(), err);
}

bool LlmEngine::prefill_tokens_batched(const uint32_t* token_ids,
                                       uint32_t count,
                                       uint32_t start_pos,
                                       std::vector<float>& logits,
                                       bool compute_last_logits,
                                       std::string* err) {
    if (!initialized_) {
        set_err(err, "LlmEngine is not initialized");
        return false;
    }
    if (count == 0u) {
        return true;
    }
    if (!token_ids) {
        set_err(err, "Null token_ids passed to prefill_tokens_batched");
        return false;
    }
    if (start_pos + count > cfg_.max_seq_len) {
        set_err(err, "Sequence range exceeds max_seq_len in prefill_tokens_batched");
        return false;
    }
    for (uint32_t b = 0; b < count; ++b) {
        if (token_ids[b] >= cfg_.vocab_size) {
            set_err(err, "token_id out of range in prefill_tokens_batched");
            return false;
        }
    }
    if (count == 1u) {
        if (!forward_token(token_ids[0], start_pos, logits, err)) {
            return false;
        }
        return true;
    }

    const uint32_t dim = cfg_.dim;
    const uint32_t hidden_dim = cfg_.hidden_dim;
    const uint32_t head_dim = dim / cfg_.n_heads;
    const uint32_t kv_dim = cfg_.n_kv_heads * head_dim;

    std::vector<float> X(static_cast<size_t>(count) * dim);
    std::vector<float> XB(static_cast<size_t>(count) * dim);
    std::vector<float> XB2(static_cast<size_t>(count) * dim);
    std::vector<float> Q(static_cast<size_t>(count) * dim);
    std::vector<float> K(static_cast<size_t>(count) * kv_dim);
    std::vector<float> V(static_cast<size_t>(count) * kv_dim);
    std::vector<float> HB(static_cast<size_t>(count) * hidden_dim);
    std::vector<float> HB2(static_cast<size_t>(count) * hidden_dim);
    std::vector<float> HB_ACT(static_cast<size_t>(count) * hidden_dim);

    for (uint32_t b = 0; b < count; ++b) {
        load_token_embedding(token_ids[b], X.data() + static_cast<size_t>(b) * dim);
    }

    auto run_batched_linear = [&](const WeightMatrix& w, const float* x_in, float* y_out) -> bool {
        if (w.quant == QuantType::Q4_0 && vk_ && vk_->is_initialized()) {
            const uint32_t pad_cols = w.q4.padded_cols();
            const uint32_t words_per_row = pad_cols / 8u;
            const size_t total_bytes = static_cast<size_t>(w.rows) * words_per_row * sizeof(uint32_t);
            const size_t cache_cap = static_cast<size_t>(vk_->max_cache_bytes());
            constexpr size_t kMaxStreamChunkBytes = 64ULL * 1024ULL * 1024ULL;
            if (total_bytes <= kMaxStreamChunkBytes || total_bytes <= cache_cap) {
                return vk_->matmul_q4_0_batched(
                    w.q4.packed_ptr(), w.q4.scales_ptr(),
                    x_in, y_out, count, w.rows, w.cols, pad_cols, err, nullptr, true);
            }
        }
        for (uint32_t b = 0; b < count; ++b) {
            if (!run_matvec(w,
                            x_in + static_cast<size_t>(b) * w.cols,
                            y_out + static_cast<size_t>(b) * w.rows,
                            err)) {
                return false;
            }
        }
        return true;
    };

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];

        for (uint32_t b = 0; b < count; ++b) {
            if (!run_rmsnorm(X.data() + static_cast<size_t>(b) * dim,
                             lw.attn_norm.data(),
                             XB.data() + static_cast<size_t>(b) * dim,
                             dim, err)) {
                return false;
            }
        }

        if (!run_batched_linear(lw.wq, XB.data(), Q.data()) ||
            !run_batched_linear(lw.wk, XB.data(), K.data()) ||
            !run_batched_linear(lw.wv, XB.data(), V.data())) {
            return false;
        }

        for (uint32_t b = 0; b < count; ++b) {
            if (!run_attention_step(l, start_pos + b,
                                    Q.data() + static_cast<size_t>(b) * dim,
                                    K.data() + static_cast<size_t>(b) * kv_dim,
                                    V.data() + static_cast<size_t>(b) * kv_dim,
                                    XB.data() + static_cast<size_t>(b) * dim,
                                    err)) {
                return false;
            }
        }

        if (!run_batched_linear(lw.wo, XB.data(), XB2.data())) {
            return false;
        }
        const size_t x_total = static_cast<size_t>(count) * dim;
        for (size_t i = 0; i < x_total; ++i) {
            X[i] += XB2[i];
        }

        for (uint32_t b = 0; b < count; ++b) {
            if (!run_rmsnorm(X.data() + static_cast<size_t>(b) * dim,
                             lw.ffn_norm.data(),
                             XB.data() + static_cast<size_t>(b) * dim,
                             dim, err)) {
                return false;
            }
        }

        if (!run_batched_linear(lw.w1, XB.data(), HB.data()) ||
            !run_batched_linear(lw.w3, XB.data(), HB2.data())) {
            return false;
        }
        const size_t h_total = static_cast<size_t>(count) * hidden_dim;
        for (size_t i = 0; i < h_total; ++i) {
            const float h = HB[i];
            HB_ACT[i] = (h / (1.0f + std::expf(-h))) * HB2[i];
        }
        if (!run_batched_linear(lw.w2, HB_ACT.data(), XB.data())) {
            return false;
        }
        for (size_t i = 0; i < x_total; ++i) {
            X[i] += XB[i];
        }
    }

    if (compute_last_logits) {
        const float* last_x = X.data() + static_cast<size_t>(count - 1u) * dim;
        if (!run_rmsnorm(last_x, final_norm_.data(), xb_.data(), dim, err)) {
            return false;
        }
        logits.resize(cfg_.vocab_size);
        return run_matvec(lm_head_, xb_.data(), logits.data(), err);
    }
    return true;
}

uint32_t LlmEngine::sample_token(const std::vector<float>& logits,
                                 float temperature,
                                 uint64_t& rng_state) const {
    if (logits.empty()) {
        return 0;
    }
    if (temperature <= 0.05f) {
        uint32_t best_idx = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < static_cast<uint32_t>(logits.size()); ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        return best_idx;
    }

    const double inv_t = 1.0 / static_cast<double>(temperature);
    double max_v = static_cast<double>(logits[0]) * inv_t;
    for (size_t i = 1; i < logits.size(); ++i) {
        max_v = std::max(max_v, static_cast<double>(logits[i]) * inv_t);
    }

    std::vector<double> probs(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double p = std::exp(static_cast<double>(logits[i]) * inv_t - max_v);
        probs[i] = p;
        sum += p;
    }

    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>(rng_state >> 11) * (1.0 / 9007199254740992.0);
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i] / sum;
        if (u <= cdf) {
            return static_cast<uint32_t>(i);
        }
    }
    return static_cast<uint32_t>(probs.size() - 1);
}

namespace {

size_t utf8_complete_prefix_len(const std::string& s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        size_t need = 1;
        if (b < 0x80u) {
            need = 1;
        } else if ((b & 0xE0u) == 0xC0u) {
            need = 2;
        } else if ((b & 0xF0u) == 0xE0u) {
            need = 3;
        } else if ((b & 0xF8u) == 0xF0u) {
            need = 4;
        } else {
            // Unexpected continuation/invalid byte: emit immediately rather than stalling.
            ++i;
            continue;
        }
        if (i + need > n) {
            break;
        }
        bool valid_cont = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) {
                valid_cont = false;
                break;
            }
        }
        i += valid_cont ? need : 1u;
    }
    return i;
}

template <typename T>
bool write_pod_bin(std::ofstream& ofs, const T& v) {
    ofs.write(reinterpret_cast<const char*>(&v), sizeof(T));
    return static_cast<bool>(ofs);
}

bool write_matrix_bin(std::ofstream& ofs, const float* data, uint32_t rows, uint32_t cols,
                      QuantType quant) {
    switch (quant) {
        case QuantType::F32:
            ofs.write(reinterpret_cast<const char*>(data),
                      static_cast<std::streamsize>(static_cast<size_t>(rows) * cols * sizeof(float)));
            return static_cast<bool>(ofs);
        case QuantType::Q8_0: {
            auto q8 = quantize_q8_0(data, rows, cols);
            if (!q8.packed_i8.empty()) {
                ofs.write(reinterpret_cast<const char*>(q8.packed_i8.data()),
                          static_cast<std::streamsize>(q8.packed_i8.size() * sizeof(int32_t)));
            }
            if (!q8.scales.empty()) {
                ofs.write(reinterpret_cast<const char*>(q8.scales.data()),
                          static_cast<std::streamsize>(q8.scales.size() * sizeof(float)));
            }
            return static_cast<bool>(ofs);
        }
        case QuantType::Q4_0: {
            auto q4 = quantize_q4_0(data, rows, cols);
            if (!q4.packed_q4.empty()) {
                ofs.write(reinterpret_cast<const char*>(q4.packed_q4.data()),
                          static_cast<std::streamsize>(q4.packed_q4.size() * sizeof(uint32_t)));
            }
            if (!q4.scales.empty()) {
                ofs.write(reinterpret_cast<const char*>(q4.scales.data()),
                          static_cast<std::streamsize>(q4.scales.size() * sizeof(float)));
            }
            return static_cast<bool>(ofs);
        }
        case QuantType::FP16: {
            auto f16 = quantize_f16(data, rows, cols);
            if (!f16.packed_f16.empty()) {
                ofs.write(reinterpret_cast<const char*>(f16.packed_f16.data()),
                          static_cast<std::streamsize>(f16.packed_f16.size() * sizeof(uint32_t)));
            }
            return static_cast<bool>(ofs);
        }
    }
    return false;
}

}  // namespace

GenerationResult LlmEngine::generate(const std::string& prompt,
                                     uint32_t max_new_tokens,
                                     float temperature,
                                     StreamCallback on_token) {
    return generate_tokens(encode_prompt(prompt), max_new_tokens, temperature, std::move(on_token));
}

GenerationResult LlmEngine::generate_tokens(const std::vector<uint32_t>& prompt_tokens_in,
                                            uint32_t max_new_tokens,
                                            float temperature,
                                            StreamCallback on_token) {
    GenerationResult res;
    if (!initialized_) {
        res.error_msg = "LlmEngine is not initialized";
        return res;
    }
    reset_coop_stats();
    if (strict_plan_) {
        std::string plan_err;
        if (!validate_execution_plan(&plan_err)) {
            res.error_msg = plan_err;
            return res;
        }
    }

    res.used_vulkan_gpu = (vk_ != nullptr && vk_->is_initialized());
    res.is_demo_weights = is_demo_;
    res.used_bpe_vocab = has_vocab_;
    res.quant_name = quant_type_name(quant_type_);
    res.model_bytes = model_bytes();

    std::vector<uint32_t> prompt_tokens = prompt_tokens_in;
    if (prompt_tokens.empty()) {
        return res;
    }
    if (prompt_tokens.size() >= cfg_.max_seq_len && !sliding_window_) {
        const uint32_t keep = (cfg_.max_seq_len > 32u) ? (cfg_.max_seq_len - 32u) : (cfg_.max_seq_len - 1u);
        if (prompt_tokens.size() > keep && keep > 0u) {
            prompt_tokens.erase(prompt_tokens.begin(),
                                prompt_tokens.end() - static_cast<std::ptrdiff_t>(keep));
        } else {
            prompt_tokens.resize(cfg_.max_seq_len - 1u);
        }
        reset_kv_cache();
    }

    // Reuse matching KV-cache prefix across consecutive multi-turn prompts;
    // keep at least the final prompt token uncached so logits reflect it.
    size_t lcp = 0;
    while (lcp < cached_tokens_.size() &&
           lcp < cfg_.max_seq_len &&
           lcp + 1u < prompt_tokens.size() &&
           cached_tokens_[lcp] == prompt_tokens[lcp]) {
        ++lcp;
    }
    if (lcp == 0u) {
        reset_kv_cache();
    } else {
        cached_tokens_.resize(lcp);
    }
    res.cached_prefix_tokens = static_cast<uint32_t>(lcp);

    const uint32_t keep_sink = std::min<uint32_t>(4u, cfg_.max_seq_len / 8u);
    const uint32_t drop = std::max<uint32_t>(
        1u, (cfg_.max_seq_len > keep_sink) ? ((cfg_.max_seq_len - keep_sink) / 2u) : 1u);

    std::vector<float> logits;
    std::string err;
    uint32_t pos = static_cast<uint32_t>(lcp);

    const auto t_prefill_start = std::chrono::steady_clock::now();
    size_t i = lcp;
    while (i < prompt_tokens.size()) {
        if (pos >= cfg_.max_seq_len) {
            if (!sliding_window_) {
                break;
            }
            shift_kv_cache(keep_sink, drop);
            pos = (pos > drop) ? (pos - drop) : keep_sink;
            ++res.kv_shifts;
        }
        const uint32_t room = cfg_.max_seq_len - pos;
        const uint32_t rem = static_cast<uint32_t>(prompt_tokens.size() - i);
        const uint32_t chunk = std::min<uint32_t>(16u, std::min(room, rem));
        const bool is_final_chunk =
            (i + chunk >= prompt_tokens.size()) || (!sliding_window_ && chunk == room);
        if (vk_ && vk_->is_initialized() && chunk >= 2u) {
            if (!prefill_tokens_batched(prompt_tokens.data() + i, chunk, pos, logits,
                                        is_final_chunk, &err)) {
                reset_kv_cache();
                res.error_msg = err;
                return res;
            }
            for (uint32_t b = 0; b < chunk; ++b) {
                cached_tokens_.push_back(prompt_tokens[i + b]);
            }
            i += chunk;
            pos += chunk;
        } else {
            if (!forward_token(prompt_tokens[i], pos, logits, &err)) {
                reset_kv_cache();
                res.error_msg = err;
                return res;
            }
            cached_tokens_.push_back(prompt_tokens[i]);
            ++i;
            ++pos;
        }
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    uint64_t rng_state = 0xCAFEBABE12345678ULL;
    const uint32_t avail = (pos < cfg_.max_seq_len) ? (cfg_.max_seq_len - pos) : 0u;
    const uint32_t to_gen = sliding_window_ ? max_new_tokens : std::min(max_new_tokens, avail);

    const auto t_decode_start = std::chrono::steady_clock::now();
    std::vector<uint32_t> recent_tokens;
    recent_tokens.reserve(to_gen);
    std::string utf8_pending;
    static const char* const kStopTags[] = {
        "<|im_end|>", "<|endoftext|>", "</s>", "<|im_start|>"
    };
    bool stopped_by_tag = false;
    for (uint32_t step = 0; step < to_gen; ++step) {
        if (!logits.empty()) {
            const size_t hist_start = recent_tokens.size() > 48u ? recent_tokens.size() - 48u : 0u;
            // Parity contract with compiler/exynova_compile/reference.py:
            // every occurrence in the 48-token window applies the 1.12 penalty.
            for (size_t hi = hist_start; hi < recent_tokens.size(); ++hi) {
                const uint32_t rt = recent_tokens[hi];
                if (rt < logits.size()) {
                    logits[rt] = (logits[rt] > 0.0f) ? (logits[rt] / 1.12f) : (logits[rt] * 1.12f);
                }
            }
        }
        const uint32_t next_tok = sample_token(logits, temperature, rng_state);
        if (has_vocab_ && (next_tok == cfg_.eos_token_id ||
                           (cfg_.alt_eos_token_id != 0u && next_tok == cfg_.alt_eos_token_id))) {
            stopped_by_tag = true;
            break;
        }
        const std::string piece = decode_token(next_tok);
        if (has_vocab_ && (piece == "<|im_end|>" || piece == "<|endoftext|>" ||
                           piece == "</s>" || piece == "<|im_start|>")) {
            stopped_by_tag = true;
            break;
        }
        recent_tokens.push_back(next_tok);
        res.token_ids.push_back(next_tok);
        utf8_pending += piece;
        ++res.tokens_generated;

        if (has_vocab_) {
            size_t earliest_tag = std::string::npos;
            for (const char* tag : kStopTags) {
                const size_t found = utf8_pending.find(tag);
                if (found != std::string::npos && (earliest_tag == std::string::npos || found < earliest_tag)) {
                    earliest_tag = found;
                }
            }
            if (earliest_tag != std::string::npos) {
                const std::string clean_prefix = utf8_pending.substr(0, earliest_tag);
                utf8_pending.clear();
                res.text += clean_prefix;
                if (on_token && !clean_prefix.empty()) {
                    if (!on_token(clean_prefix, res.tokens_generated)) {
                        res.stopped_early = true;
                    }
                }
                stopped_by_tag = true;
                break;
            }

            size_t ready = utf8_complete_prefix_len(utf8_pending);
            // Hold back any trailing '<...' prefix that could grow into a stop tag
            const size_t scan_from = (ready > 16u) ? (ready - 16u) : 0u;
            for (size_t k = scan_from; k < ready; ++k) {
                if (utf8_pending[k] != '<') continue;
                const size_t tail_len = ready - k;
                bool is_prefix = false;
                for (const char* tag : kStopTags) {
                    const size_t tlen = std::strlen(tag);
                    if (tail_len < tlen && std::memcmp(utf8_pending.data() + k, tag, tail_len) == 0) {
                        is_prefix = true;
                        break;
                    }
                }
                if (is_prefix) {
                    ready = k;
                    break;
                }
            }
            const std::string emit = (ready > 0u) ? utf8_pending.substr(0, ready) : std::string();
            if (ready > 0u) {
                utf8_pending.erase(0, ready);
            }
            res.text += emit;
            if (on_token) {
                if (!on_token(emit, res.tokens_generated)) {
                    res.stopped_early = true;
                    break;
                }
            }
        } else {
            res.text += piece;
            if (on_token) {
                const size_t ready = utf8_complete_prefix_len(utf8_pending);
                const std::string emit = (ready > 0u) ? utf8_pending.substr(0, ready) : std::string();
                if (ready > 0u) {
                    utf8_pending.erase(0, ready);
                }
                if (!on_token(emit, res.tokens_generated)) {
                    res.stopped_early = true;
                    break;
                }
            }
        }

        if (step + 1u >= to_gen) {
            break;
        }
        if (pos >= cfg_.max_seq_len) {
            if (!sliding_window_) {
                break;
            }
            shift_kv_cache(keep_sink, drop);
            pos = (pos > drop) ? (pos - drop) : keep_sink;
            ++res.kv_shifts;
        }
        if (!forward_token(next_tok, pos, logits, &err)) {
            break;
        }
        cached_tokens_.push_back(next_tok);
        ++pos;
    }
    if (!utf8_pending.empty() && !res.stopped_early && !stopped_by_tag) {
        if (has_vocab_) {
            // Strip any incomplete ChatML/special prefix left over at max_tokens boundary
            if (utf8_pending.rfind("<|", 0) == 0 || utf8_pending == "</" || utf8_pending == "</s") {
                utf8_pending.clear();
            }
            if (!utf8_pending.empty()) {
                res.text += utf8_pending;
                if (on_token) {
                    on_token(utf8_pending, res.tokens_generated);
                }
            }
        } else if (on_token) {
            on_token(utf8_pending, res.tokens_generated);
        }
    }
    const auto t_decode_end = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
    res.tokens_per_sec = (res.decode_ms > 0.0)
        ? (static_cast<double>(res.tokens_generated) / (res.decode_ms / 1000.0))
        : 0.0;

    return res;
}

bool convert_karpathy_bin_to_exyllm(const std::string& bin_path,
                                    const std::string& tok_bin_path,
                                    const std::string& out_exyllm_path,
                                    QuantType quant,
                                    std::string* err) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs.is_open()) {
        set_err(err, "Failed to open Karpathy .bin file: " + bin_path);
        return false;
    }

    int32_t hdr[7] = {};
    if (!ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        set_err(err, "Truncated Karpathy .bin header");
        return false;
    }
    const int32_t dim_i = hdr[0];
    const int32_t hidden_i = hdr[1];
    const int32_t n_layers_i = hdr[2];
    const int32_t n_heads_i = hdr[3];
    const int32_t n_kv_heads_i = hdr[4];
    const int32_t vocab_raw = hdr[5];
    const int32_t seq_len_i = hdr[6];

    const bool shared_weights = (vocab_raw > 0);
    const int32_t vocab_i = (vocab_raw < 0) ? -vocab_raw : vocab_raw;
    if (dim_i <= 0 || hidden_i <= 0 || n_layers_i <= 0 || n_heads_i <= 0 ||
        n_kv_heads_i <= 0 || vocab_i <= 0 || seq_len_i <= 0 ||
        (dim_i % n_heads_i) != 0 || (n_heads_i % n_kv_heads_i) != 0) {
        set_err(err, "Invalid hyperparameters in Karpathy .bin header");
        return false;
    }

    const uint32_t dim = static_cast<uint32_t>(dim_i);
    const uint32_t hidden_dim = static_cast<uint32_t>(hidden_i);
    const uint32_t n_layers = static_cast<uint32_t>(n_layers_i);
    const uint32_t n_heads = static_cast<uint32_t>(n_heads_i);
    const uint32_t n_kv_heads = static_cast<uint32_t>(n_kv_heads_i);
    const uint32_t vocab_size = static_cast<uint32_t>(vocab_i);
    const uint32_t head_dim = dim / n_heads;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t max_seq = std::min<uint32_t>(static_cast<uint32_t>(seq_len_i), 256u);

    // Byte offsets of each grouped tensor block after 28-byte header
    const uint64_t f32 = sizeof(float);
    const uint64_t off_emb = 28ULL;
    const uint64_t sz_emb = static_cast<uint64_t>(vocab_size) * dim * f32;
    const uint64_t off_rms_att = off_emb + sz_emb;
    const uint64_t sz_rms = static_cast<uint64_t>(n_layers) * dim * f32;
    const uint64_t off_wq = off_rms_att + sz_rms;
    const uint64_t sz_wq_l = static_cast<uint64_t>(dim) * dim * f32;
    const uint64_t off_wk = off_wq + static_cast<uint64_t>(n_layers) * sz_wq_l;
    const uint64_t sz_wk_l = static_cast<uint64_t>(kv_dim) * dim * f32;
    const uint64_t off_wv = off_wk + static_cast<uint64_t>(n_layers) * sz_wk_l;
    const uint64_t off_wo = off_wv + static_cast<uint64_t>(n_layers) * sz_wk_l;
    const uint64_t off_rms_ffn = off_wo + static_cast<uint64_t>(n_layers) * sz_wq_l;
    const uint64_t off_w1 = off_rms_ffn + sz_rms;
    const uint64_t sz_w1_l = static_cast<uint64_t>(hidden_dim) * dim * f32;
    const uint64_t off_w2 = off_w1 + static_cast<uint64_t>(n_layers) * sz_w1_l;
    const uint64_t sz_w2_l = static_cast<uint64_t>(dim) * hidden_dim * f32;
    const uint64_t off_w3 = off_w2 + static_cast<uint64_t>(n_layers) * sz_w2_l;
    const uint64_t off_rms_final = off_w3 + static_cast<uint64_t>(n_layers) * sz_w1_l;
    const uint64_t sz_freq_cis = static_cast<uint64_t>(seq_len_i) * head_dim * f32;
    const uint64_t off_wcls = off_rms_final + static_cast<uint64_t>(dim) * f32 + sz_freq_cis;

    auto read_slice = [&](uint64_t byte_off, size_t count, std::vector<float>& dst) -> bool {
        dst.resize(count);
        ifs.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(dst.data()),
                 static_cast<std::streamsize>(count * sizeof(float)));
        return static_cast<bool>(ifs);
    };

    std::ofstream ofs(out_exyllm_path, std::ios::binary);
    if (!ofs.is_open()) {
        set_err(err, "Failed to create output .exyllm file: " + out_exyllm_path);
        return false;
    }

    // Write .exyllm v3 header with flags=2 (FP16 token embeddings for 50% smaller RAM)
    const uint32_t ver = 3u;
    const uint32_t q_u32 = static_cast<uint32_t>(quant);
    const uint32_t rope_mode = 0u;
    const uint32_t bos = 1u;
    const uint32_t eos = 2u;
    const uint32_t flags = 2u;
    const uint32_t alt_eos = 0u;
    const float rms_eps = 1e-5f;
    const float rope_theta = 10000.0f;
    ofs.write("ELLM", 4);
    if (!write_pod_bin(ofs, ver) ||
        !write_pod_bin(ofs, vocab_size) ||
        !write_pod_bin(ofs, dim) ||
        !write_pod_bin(ofs, hidden_dim) ||
        !write_pod_bin(ofs, n_layers) ||
        !write_pod_bin(ofs, n_heads) ||
        !write_pod_bin(ofs, n_kv_heads) ||
        !write_pod_bin(ofs, max_seq) ||
        !write_pod_bin(ofs, rms_eps) ||
        !write_pod_bin(ofs, rope_theta) ||
        !write_pod_bin(ofs, q_u32) ||
        !write_pod_bin(ofs, rope_mode) ||
        !write_pod_bin(ofs, bos) ||
        !write_pod_bin(ofs, eos) ||
        !write_pod_bin(ofs, flags) ||
        !write_pod_bin(ofs, alt_eos)) {
        set_err(err, "Failed to write .exyllm v3 header");
        return false;
    }

    std::vector<float> buf;
    if (!read_slice(off_emb, static_cast<size_t>(vocab_size) * dim, buf)) {
        set_err(err, "Failed to read embedding weights from .bin");
        return false;
    }
    std::vector<uint16_t> emb_f16(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) {
        emb_f16[i] = float32_to_float16(buf[i]);
    }
    ofs.write(reinterpret_cast<const char*>(emb_f16.data()),
              static_cast<std::streamsize>(emb_f16.size() * sizeof(uint16_t)));

    for (uint32_t l = 0; l < n_layers; ++l) {
        const uint64_t lu = static_cast<uint64_t>(l);
        if (!read_slice(off_rms_att + lu * dim * f32, dim, buf)) return false;
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(dim * sizeof(float)));

        if (!read_slice(off_wq + lu * sz_wq_l, dim * dim, buf) || !write_matrix_bin(ofs, buf.data(), dim, dim, quant)) return false;
        if (!read_slice(off_wk + lu * sz_wk_l, kv_dim * dim, buf) || !write_matrix_bin(ofs, buf.data(), kv_dim, dim, quant)) return false;
        if (!read_slice(off_wv + lu * sz_wk_l, kv_dim * dim, buf) || !write_matrix_bin(ofs, buf.data(), kv_dim, dim, quant)) return false;
        if (!read_slice(off_wo + lu * sz_wq_l, dim * dim, buf) || !write_matrix_bin(ofs, buf.data(), dim, dim, quant)) return false;

        if (!read_slice(off_rms_ffn + lu * dim * f32, dim, buf)) return false;
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(dim * sizeof(float)));

        if (!read_slice(off_w1 + lu * sz_w1_l, hidden_dim * dim, buf) || !write_matrix_bin(ofs, buf.data(), hidden_dim, dim, quant)) return false;
        if (!read_slice(off_w2 + lu * sz_w2_l, dim * hidden_dim, buf) || !write_matrix_bin(ofs, buf.data(), dim, hidden_dim, quant)) return false;
        if (!read_slice(off_w3 + lu * sz_w1_l, hidden_dim * dim, buf) || !write_matrix_bin(ofs, buf.data(), hidden_dim, dim, quant)) return false;
    }

    if (!read_slice(off_rms_final, dim, buf)) {
        set_err(err, "Failed to read rms_final from .bin");
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(dim * sizeof(float)));

    const uint64_t wcls_off = shared_weights ? off_emb : off_wcls;
    if (!read_slice(wcls_off, static_cast<size_t>(vocab_size) * dim, buf) ||
        !write_matrix_bin(ofs, buf.data(), vocab_size, dim, quant)) {
        set_err(err, "Failed to read/write lm_head from .bin");
        return false;
    }
    if (!ofs) {
        set_err(err, "Write error while creating .exyllm");
        return false;
    }

    if (!tok_bin_path.empty()) {
        std::ifstream tifs(tok_bin_path, std::ios::binary);
        if (!tifs.is_open()) {
            set_err(err, "Failed to open tokenizer .bin: " + tok_bin_path);
            return false;
        }
        int32_t max_tok_len = 0;
        if (!read_pod(tifs, max_tok_len)) {
            set_err(err, "Invalid tokenizer .bin header");
            return false;
        }
        const std::string out_tok = out_exyllm_path + ".tok";
        std::ofstream tofs(out_tok, std::ios::binary);
        if (!tofs.is_open()) {
            set_err(err, "Failed to create sidecar tokenizer: " + out_tok);
            return false;
        }
        tofs.write("ETOK", 4);
        const uint32_t etok_ver = 1u, etok_style = 2u;
        write_pod_bin(tofs, etok_ver);
        write_pod_bin(tofs, vocab_size);
        write_pod_bin(tofs, bos);
        write_pod_bin(tofs, eos);
        write_pod_bin(tofs, etok_style);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            float sc = 0.0f;
            int32_t slen = 0;
            if (!read_pod(tifs, sc) || !read_pod(tifs, slen) || slen < 0 || slen > 4096) {
                set_err(err, "Truncated tokenizer.bin entry");
                return false;
            }
            std::string piece(static_cast<size_t>(slen), '\0');
            if (slen > 0 && !tifs.read(&piece[0], slen)) {
                set_err(err, "Unexpected EOF reading tokenizer.bin piece");
                return false;
            }
            const uint32_t ulen = static_cast<uint32_t>(slen);
            write_pod_bin(tofs, sc);
            write_pod_bin(tofs, ulen);
            if (ulen > 0) {
                tofs.write(piece.data(), slen);
            }
        }
        if (!tofs) {
            set_err(err, "Failed writing sidecar .tok file");
            return false;
        }
    }
    return true;
}

}  // namespace llm
}  // namespace exynova

#pragma once

#include "exynova/exyllm_package.h"

#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace exynova {

namespace gpu {
class VulkanComputeBackend;
}  // namespace gpu

namespace llm {

enum class QuantType : uint32_t {
    F32  = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    FP16 = 3,
};

/// Page-cache advice for the mmap'd CORE. Random was the historical default;
/// Sequential tells the kernel to read ahead through a large model instead of
/// faulting one 4 KiB page at a time (the 7B package is 5.39 GiB).
enum class MmapAdvice : uint32_t {
    Random = 0,
    Normal = 1,
    Sequential = 2,
};

inline const char* quant_type_name(QuantType qt) {
    switch (qt) {
        case QuantType::F32:  return "FP32";
        case QuantType::Q8_0: return "Q8_0";
        case QuantType::Q4_0: return "Q4_0";
        case QuantType::FP16: return "FP16";
    }
    return "UNKNOWN";
}

struct LlmConfig {
    uint32_t vocab_size = 256;
    uint32_t dim = 128;
    uint32_t hidden_dim = 256;
    uint32_t n_layers = 2;
    uint32_t n_heads = 4;
    uint32_t n_kv_heads = 4;
    uint32_t max_seq_len = 128;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    uint32_t rope_mode = 0;  // 0 = Llama interleaved, 1 = NeoX half-split
    uint32_t bos_token_id = 1;
    uint32_t eos_token_id = 2;
    bool has_qkv_bias = false;
    uint32_t alt_eos_token_id = 0;
};

struct Q8_0Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<int32_t> packed_i8;
    std::vector<float> scales;
    const int32_t* ext_packed_i8 = nullptr;
    const float* ext_scales = nullptr;

    uint32_t padded_cols() const {
        return ((cols + 31u) / 32u) * 32u;
    }
    const int32_t* packed_ptr() const {
        return ext_packed_i8 ? ext_packed_i8 : packed_i8.data();
    }
    const float* scales_ptr() const {
        return ext_scales ? ext_scales : scales.data();
    }
    size_t byte_size() const {
        const uint32_t pc = padded_cols();
        return static_cast<size_t>(rows) * (pc / 4u) * sizeof(int32_t) +
               static_cast<size_t>(rows) * (pc / 32u) * sizeof(float);
    }
};

struct Q4_0Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<uint32_t> packed_q4;  // 8 nibbles per uint32, 4 words per 32-block
    std::vector<float> scales;
    const uint32_t* ext_packed_q4 = nullptr;
    const float* ext_scales = nullptr;

    uint32_t padded_cols() const {
        return ((cols + 31u) / 32u) * 32u;
    }
    const uint32_t* packed_ptr() const {
        return ext_packed_q4 ? ext_packed_q4 : packed_q4.data();
    }
    const float* scales_ptr() const {
        return ext_scales ? ext_scales : scales.data();
    }
    size_t byte_size() const {
        const uint32_t pc = padded_cols();
        return static_cast<size_t>(rows) * (pc / 8u) * sizeof(uint32_t) +
               static_cast<size_t>(rows) * (pc / 32u) * sizeof(float);
    }
};

struct FP16Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<uint32_t> packed_f16;  // 2 IEEE-754 half floats per uint32
    const uint32_t* ext_packed_f16 = nullptr;

    uint32_t padded_cols() const {
        return ((cols + 1u) / 2u) * 2u;
    }
    const uint32_t* packed_ptr() const {
        return ext_packed_f16 ? ext_packed_f16 : packed_f16.data();
    }
    size_t byte_size() const {
        const uint32_t pc = padded_cols();
        return static_cast<size_t>(rows) * (pc / 2u) * sizeof(uint32_t);
    }
};

struct WeightMatrix {
    QuantType quant = QuantType::Q8_0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    Q8_0Matrix q8;
    Q4_0Matrix q4;
    FP16Matrix f16;
    std::vector<float> f32;
    const float* ext_f32 = nullptr;

    const float* f32_ptr() const {
        return ext_f32 ? ext_f32 : f32.data();
    }

    size_t storage_bytes() const {
        switch (quant) {
            case QuantType::Q8_0:
                return q8.byte_size();
            case QuantType::Q4_0:
                return q4.byte_size();
            case QuantType::FP16:
                return f16.byte_size();
            case QuantType::F32:
                return static_cast<size_t>(rows) * cols * sizeof(float);
        }
        return 0;
    }
};

uint16_t float32_to_float16(float value);
float float16_to_float32(uint16_t h);

Q8_0Matrix quantize_q8_0(const float* src, uint32_t rows, uint32_t cols);
std::vector<float> dequantize_q8_0(const Q8_0Matrix& mat);

Q4_0Matrix quantize_q4_0(const float* src, uint32_t rows, uint32_t cols);
std::vector<float> dequantize_q4_0(const Q4_0Matrix& mat);

FP16Matrix quantize_f16(const float* src, uint32_t rows, uint32_t cols);
std::vector<float> dequantize_f16(const FP16Matrix& mat);

struct FloatSliceView {
    std::vector<float> owned;
    const float* ext = nullptr;
    size_t ext_count = 0;

    const float* data() const { return ext ? ext : owned.data(); }
    size_t size() const { return ext ? ext_count : owned.size(); }
    bool empty() const { return size() == 0; }
    void assign(size_t count, float val) {
        ext = nullptr;
        ext_count = 0;
        owned.assign(count, val);
    }
    void clear() {
        ext = nullptr;
        ext_count = 0;
        owned.clear();
    }
};

struct TransformerLayerWeights {
    FloatSliceView attn_norm;
    WeightMatrix wq;
    WeightMatrix wk;
    WeightMatrix wv;
    FloatSliceView bq;
    FloatSliceView bk;
    FloatSliceView bv;
    WeightMatrix wo;

    FloatSliceView ffn_norm;
    WeightMatrix w1;
    WeightMatrix w2;
    WeightMatrix w3;
};

struct GenerationResult {
    std::string text;
    uint32_t tokens_generated = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double tokens_per_sec = 0.0;
    bool used_vulkan_gpu = false;
    bool is_demo_weights = false;
    bool used_bpe_vocab = false;
    bool stopped_early = false;
    uint32_t cached_prefix_tokens = 0;
    uint32_t kv_shifts = 0;
    std::string quant_name;
    size_t model_bytes = 0;
    std::vector<uint32_t> token_ids;
    std::string error_msg;
};

using StreamCallback = std::function<bool(const std::string& piece, uint32_t step)>;

class LlmEngine {
public:
    LlmEngine() = default;
    ~LlmEngine();

    LlmEngine(const LlmEngine&) = delete;
    LlmEngine& operator=(const LlmEngine&) = delete;

    bool init_demo_tiny_lm(const LlmConfig& cfg,
                           gpu::VulkanComputeBackend* vk = nullptr,
                           std::string* err = nullptr,
                           QuantType quant = QuantType::Q8_0);

    void set_use_mmap(bool enabled) { use_mmap_ = enabled; }
    void set_verify_package(bool enabled) { verify_package_ = enabled; }
    void set_strict_plan(bool enabled) { strict_plan_ = enabled; }
    bool strict_plan() const { return strict_plan_; }
    void set_cpu_gpu_coop(bool enabled) { cpu_gpu_coop_ = enabled; }
    bool cpu_gpu_coop() const { return cpu_gpu_coop_; }
    void set_vulkan_backend(gpu::VulkanComputeBackend* vk) { vk_ = vk; }
    gpu::VulkanComputeBackend* vulkan_backend() const { return vk_; }
    double last_coop_cpu_ms() const { return coop_cpu_ms_; }
    double last_coop_gpu_ms() const { return coop_gpu_ms_; }
    uint32_t last_coop_split_count() const { return coop_split_count_; }
    void reset_coop_stats() {
        coop_cpu_ms_ = 0.0;
        coop_gpu_ms_ = 0.0;
        coop_split_count_ = 0u;
    }
    bool validate_execution_plan(std::string* err = nullptr) const;
    void set_max_seq_len_override(uint32_t max_seq) { max_seq_len_override_ = max_seq; }

    using CoopGpuDispatchFn = std::function<bool(uint32_t row_start,
                                                 uint32_t row_count,
                                                 const float* x_padded,
                                                 float* y_out,
                                                 std::string* err)>;

    /// Compute Q4_0 matrix-vector product over a half-open row range [row_begin, row_end) on CPU.
    static void matvec_q4_0_cpu_range(const Q4_0Matrix& q4,
                                      uint32_t cols,
                                      const float* x,
                                      float* y,
                                      uint32_t row_begin,
                                      uint32_t row_end);

    /// Cooperative CPU+GPU Q4_0 matvec split: top 20% rows on ARM CPU std::thread,
    /// bottom 80% rows on Vulkan GPU (or explicit override) in parallel.
    bool cpu_gpu_coop_matvec_split(const WeightMatrix& w,
                                   const float* x,
                                   float* y,
                                   std::string* err = nullptr,
                                   const CoopGpuDispatchFn& gpu_dispatch_override = nullptr);

    /// Store the KV cache as per-row symmetric int8 (one scale per position).
    /// Halves-to-quarters the cache footprint versus FP32 with a measured
    /// logit drift far below the sampling noise. Must be set before init.
    void set_kv_cache_q8(bool enabled) { kv_cache_q8_ = enabled; }
    bool kv_cache_q8() const { return kv_cache_q8_; }
    void set_sliding_window(bool enabled) { sliding_window_ = enabled; }
    bool sliding_window() const { return sliding_window_; }
    uint32_t kv_shift_count() const { return kv_shift_count_; }
    void set_mmap_advice(MmapAdvice advice) { mmap_advice_ = advice; }
    MmapAdvice mmap_advice() const { return mmap_advice_; }
    /// Bytes reserved by the KV cache in its active precision.
    size_t kv_cache_bytes() const;
    bool is_mmap_weights() const { return mmap_weights_active_; }

    bool load_exyllm_file(const std::string& path,
                          gpu::VulkanComputeBackend* vk = nullptr,
                          std::string* err = nullptr);

    bool load_vocab_file(const std::string& tok_path, std::string* err = nullptr);

    void reset_kv_cache();

    bool forward_token(uint32_t token_id,
                       uint32_t pos,
                       std::vector<float>& logits,
                       std::string* err = nullptr);

    bool prefill_tokens_batched(const uint32_t* token_ids,
                                uint32_t count,
                                uint32_t start_pos,
                                std::vector<float>& logits,
                                bool compute_last_logits = true,
                                std::string* err = nullptr);

    GenerationResult generate(const std::string& prompt,
                              uint32_t max_new_tokens,
                              float temperature = 0.0f,
                              StreamCallback on_token = nullptr);

    /// Generate from explicit token ids (bypasses the tokenizer; used by tests
    /// and by callers that already own a token stream).
    GenerationResult generate_tokens(const std::vector<uint32_t>& prompt_tokens,
                                     uint32_t max_new_tokens,
                                     float temperature = 0.0f,
                                     StreamCallback on_token = nullptr);

    bool is_initialized() const { return initialized_; }
    bool is_demo_weights() const { return is_demo_; }
    bool has_vocab() const { return has_vocab_; }
    QuantType quant_type() const { return quant_type_; }
    size_t model_bytes() const;
    const LlmConfig& config() const { return cfg_; }
    std::vector<uint32_t> encode_prompt(const std::string& prompt) const;

    /// True when the model was loaded from a single-file v4 package.
    bool has_package() const { return package_.valid; }
    const ExyllmPackage& package() const { return package_; }

private:
    struct VocabEntry {
        std::string piece;
        float score = 0.0f;
    };

    bool validate_config(const LlmConfig& cfg, std::string* err) const;
    void allocate_state();
    void shift_kv_cache(uint32_t keep_sink, uint32_t drop_count);
    std::string decode_token(uint32_t token_id) const;
    struct MappedFileState;
    std::shared_ptr<MappedFileState> mapped_file_;

    bool load_vocab_stream(std::istream& ifs, std::string* err);
    bool load_exyllm_stream(std::istream& ifs, gpu::VulkanComputeBackend* vk, std::string* err);
    bool load_exyllm_mapped(const std::shared_ptr<MappedFileState>& mapping,
                            uint64_t core_offset, uint64_t core_length,
                            gpu::VulkanComputeBackend* vk, std::string* err);

    void load_token_embedding(uint32_t token_id, float* dst) const;
    bool run_attention_step(uint32_t layer_idx,
                            uint32_t pos,
                            float* q_buf,
                            float* k_buf,
                            float* v_buf,
                            float* attn_out,
                            std::string* err);
    bool run_rmsnorm(const float* x, const float* w, float* out,
                     uint32_t cols, std::string* err);
    bool run_matvec(const WeightMatrix& w, const float* x, float* y,
                    std::string* err);
    bool run_matvec_batch(const WeightMatrix* const* mats, float* const* outs,
                          uint32_t count, const float* x, std::string* err);
    bool run_rope(const float* in, float* out, uint32_t num_heads,
                  uint32_t head_dim, uint32_t pos, std::string* err);
    bool run_silu(const float* in, float* out, uint32_t count, std::string* err);
    bool run_softmax(const float* in, float* out, uint32_t rows, uint32_t cols,
                     std::string* err);
    uint32_t sample_token(const std::vector<float>& logits, float temperature,
                          uint64_t& rng_state) const;

    LlmConfig cfg_;
    gpu::VulkanComputeBackend* vk_ = nullptr;
    ExyllmPackage package_;  // set only for .exyllm v4 single-file packages
    bool initialized_ = false;
    bool is_demo_ = false;
    bool has_vocab_ = false;
    bool use_mmap_ = true;
    bool verify_package_ = false;
    bool strict_plan_ = false;
    bool cpu_gpu_coop_ = false;
    double coop_cpu_ms_ = 0.0;
    double coop_gpu_ms_ = 0.0;
    uint32_t coop_split_count_ = 0u;
    bool mmap_weights_active_ = false;
    uint32_t max_seq_len_override_ = 0;
    uint32_t tok_style_ = 0;  // 0 = SentencePiece '▁', 1 = Byte-level BPE 'Ġ'
    QuantType quant_type_ = QuantType::Q8_0;

    std::vector<VocabEntry> vocab_;
    std::unordered_map<std::string, uint32_t> piece_to_id_;

    FloatSliceView token_embedding_;
    std::vector<uint16_t> token_embedding_f16_;
    const uint16_t* token_embedding_f16_ext_ = nullptr;
    size_t token_embedding_f16_count_ = 0;
    std::vector<TransformerLayerWeights> layers_;
    FloatSliceView final_norm_;
    WeightMatrix lm_head_;

    // KV cache: [n_layers][max_seq_len * kv_dim] in FP32, or int8 + one scale
    // per position in Q8 mode (only one representation is allocated).
    bool kv_cache_q8_ = false;
    bool sliding_window_ = true;
    uint32_t kv_shift_count_ = 0;
    MmapAdvice mmap_advice_ = MmapAdvice::Random;
    std::vector<std::vector<float>> k_cache_;
    std::vector<std::vector<float>> v_cache_;
    std::vector<std::vector<int8_t>> k_cache_q8_;
    std::vector<std::vector<int8_t>> v_cache_q8_;
    std::vector<std::vector<float>> k_cache_scales_;
    std::vector<std::vector<float>> v_cache_scales_;
    std::vector<uint32_t> cached_tokens_;

    // Scratch buffers
    std::vector<float> x_;
    std::vector<float> xb_;
    std::vector<float> xb2_;
    std::vector<float> q_;
    std::vector<float> q_rot_;
    std::vector<float> k_;
    std::vector<float> k_rot_;
    std::vector<float> v_;
    std::vector<float> hb_;
    std::vector<float> hb_act_;
    std::vector<float> hb2_;
    std::vector<float> att_scores_;
    std::vector<float> att_probs_;
    std::vector<float> rope_inv_freq_;
    std::vector<float> x_pad_;
};

/// Convert a Karpathy llama2.c `.bin` (+ optional `tokenizer.bin`) directly to `.exyllm v3` + `.tok`.
bool convert_karpathy_bin_to_exyllm(const std::string& bin_path,
                                    const std::string& tok_bin_path,
                                    const std::string& out_exyllm_path,
                                    QuantType quant,
                                    std::string* err = nullptr);

}  // namespace llm
}  // namespace exynova

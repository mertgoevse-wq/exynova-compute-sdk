// test_llm_engine.cpp
// Unit tests for ExyNova LlmEngine (Q8_0 quantization, Transformer forward, determinism, KV-cache, ELLM loader).

#include "exynova/llm_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        printf("[PASS] %s\n", name);
    } else {
        printf("[FAIL] %s%s%s\n", name, detail.empty() ? "" : ": ", detail.c_str());
        ++g_failures;
    }
}

std::vector<float> make_det_weights(size_t n, float scale, uint32_t seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = static_cast<uint32_t>(i) * 1664525u + seed * 1013904223u;
        float unit = (static_cast<float>(x & 0xFFFFu) / 32767.5f) - 1.0f;
        v[i] = unit * scale;
    }
    return v;
}

template <typename T>
void write_pod(std::ofstream& ofs, const T& val) {
    ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

void write_f32_vec(std::ofstream& ofs, const std::vector<float>& vec) {
    ofs.write(reinterpret_cast<const char*>(vec.data()),
              static_cast<std::streamsize>(vec.size() * sizeof(float)));
}

void test_q8_0_roundtrip() {
    // 1) Multiple-of-32 columns
    {
        const uint32_t rows = 16;
        const uint32_t cols = 128;
        auto src = make_det_weights(static_cast<size_t>(rows) * cols, 2.0f, 1u);
        auto q = exynova::llm::quantize_q8_0(src.data(), rows, cols);
        auto dec = exynova::llm::dequantize_q8_0(q);

        float max_err = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) {
            max_err = std::max(max_err, std::fabs(src[i] - dec[i]));
        }
        // Max error for symmetric int8 [-127, 127] with max|x| <= 2.0 is <= (2.0/127)*0.5 ~= 0.0079
        check(q.rows == rows && q.cols == cols && max_err <= 0.01f,
              "Q8_0 roundtrip (16x128)", "max_err=" + std::to_string(max_err));
    }

    // 2) Non-multiple-of-32 columns (padded internally)
    {
        const uint32_t rows = 5;
        const uint32_t cols = 45;
        auto src = make_det_weights(static_cast<size_t>(rows) * cols, 1.0f, 2u);
        auto q = exynova::llm::quantize_q8_0(src.data(), rows, cols);
        auto dec = exynova::llm::dequantize_q8_0(q);

        float max_err = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) {
            max_err = std::max(max_err, std::fabs(src[i] - dec[i]));
        }
        check(q.padded_cols() == 64u && dec.size() == static_cast<size_t>(rows) * cols && max_err <= 0.005f,
              "Q8_0 roundtrip padded (5x45)", "max_err=" + std::to_string(max_err));
    }

    // 3) Q4_0 roundtrip (8x96)
    {
        const uint32_t rows = 8;
        const uint32_t cols = 96;
        auto src = make_det_weights(static_cast<size_t>(rows) * cols, 1.4f, 3u);
        auto q = exynova::llm::quantize_q4_0(src.data(), rows, cols);
        auto dec = exynova::llm::dequantize_q4_0(q);

        float max_err = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) {
            max_err = std::max(max_err, std::fabs(src[i] - dec[i]));
        }
        // Max error for symmetric int4 [-8, +7] with max|x| <= 1.4 is <= (1.4/7)*0.5 = 0.10 (+rounding)
        check(q.rows == rows && q.cols == cols && max_err <= 0.25f,
              "Q4_0 roundtrip (8x96)", "max_err=" + std::to_string(max_err));
    }

    // 4) FP16 roundtrip (8x64)
    {
        const uint32_t rows = 8;
        const uint32_t cols = 64;
        auto src = make_det_weights(static_cast<size_t>(rows) * cols, 3.0f, 4u);
        auto q = exynova::llm::quantize_f16(src.data(), rows, cols);
        auto dec = exynova::llm::dequantize_f16(q);

        float max_err = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) {
            max_err = std::max(max_err, std::fabs(src[i] - dec[i]));
        }
        check(q.rows == rows && q.cols == cols && max_err <= 0.003f,
              "FP16 roundtrip (8x64)", "max_err=" + std::to_string(max_err));
    }
}

void test_multi_quant_demo_and_etok() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 64;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 4;
    cfg.max_seq_len = 32;

    for (auto qt : {exynova::llm::QuantType::Q4_0, exynova::llm::QuantType::FP16, exynova::llm::QuantType::Q8_0}) {
        exynova::llm::LlmEngine engine;
        std::string err;
        bool ok = engine.init_demo_tiny_lm(cfg, nullptr, &err, qt);
        auto res = ok ? engine.generate("Hi", 6, 0.0f) : exynova::llm::GenerationResult{};
        check(ok && res.tokens_generated == 6 && res.quant_name == exynova::llm::quant_type_name(qt),
              (std::string("Multi-quant demo ") + exynova::llm::quant_type_name(qt)).c_str(), err);
    }

    // Verify ETOK BPE tokenizer loading + prompt encode/decode
    const std::filesystem::path tok_path =
        std::filesystem::temp_directory_path() / "exynova_test_vocab.tok";
    {
        std::ofstream ofs(tok_path, std::ios::binary);
        ofs.write("ETOK", 4);
        uint32_t ver = 1, vsz = 8, bos = 1, eos = 2, style = 0;
        write_pod(ofs, ver);
        write_pod(ofs, vsz);
        write_pod(ofs, bos);
        write_pod(ofs, eos);
        write_pod(ofs, style);
        const char* pieces[8] = {"<unk>", "<s>", "</s>", "\xE2\x96\x81", "H", "i", "\xE2\x96\x81H", "\xE2\x96\x81Hi"};
        for (int i = 0; i < 8; ++i) {
            float sc = static_cast<float>(i);
            std::string p(pieces[i]);
            uint32_t len = static_cast<uint32_t>(p.size());
            write_pod(ofs, sc);
            write_pod(ofs, len);
            ofs.write(p.data(), len);
        }
    }
    exynova::llm::LlmEngine tok_eng;
    std::string err;
    check(tok_eng.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q4_0) &&
              tok_eng.load_vocab_file(tok_path.string(), &err) && tok_eng.has_vocab(),
          "ETOK BPE vocab load", err);
    auto gen_bpe = tok_eng.generate("Hi", 4, 0.0f);
    check(gen_bpe.used_bpe_vocab, "ETOK BPE vocab generate flag");
    std::error_code ec;
    std::filesystem::remove(tok_path, ec);
}

void test_single_and_multi_token_determinism() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 256;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 4;
    cfg.max_seq_len = 64;

    exynova::llm::LlmEngine engine;
    std::string err;
    const bool init_ok = engine.init_demo_tiny_lm(cfg, nullptr, &err);
    check(init_ok && engine.is_initialized() && engine.is_demo_weights(),
          "LlmEngine init_demo_tiny_lm", err);

    std::vector<float> logits1, logits2;
    engine.reset_kv_cache();
    const bool fwd1 = engine.forward_token(65u, 0u, logits1, &err);
    engine.reset_kv_cache();
    const bool fwd2 = engine.forward_token(65u, 0u, logits2, &err);

    bool logits_ok = fwd1 && fwd2 && logits1.size() == cfg.vocab_size && logits1 == logits2;
    for (float v : logits1) {
        if (!std::isfinite(v)) {
            logits_ok = false;
            break;
        }
    }
    check(logits_ok, "Single-token forward determinism & finiteness");

    const auto gen1 = engine.generate("ExyNova", 12, 0.0f);
    const auto gen2 = engine.generate("ExyNova", 12, 0.0f);
    check(gen1.tokens_generated == 12 &&
              gen1.text.size() == 12 &&
              gen1.text == gen2.text &&
              !gen1.used_vulkan_gpu &&
              gen1.is_demo_weights,
          "Multi-token greedy generation determinism");
}

void test_kv_cache_consistency_and_gqa() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 128;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;  // GQA 2:1
    cfg.max_seq_len = 32;

    exynova::llm::LlmEngine engine;
    std::string err;
    check(engine.init_demo_tiny_lm(cfg, nullptr, &err), "LlmEngine GQA init", err);

    // Run 1: clean sequence [10, 20, 30]
    std::vector<float> l_clean;
    engine.reset_kv_cache();
    bool ok = engine.forward_token(10u, 0u, l_clean, &err) &&
              engine.forward_token(20u, 1u, l_clean, &err) &&
              engine.forward_token(30u, 2u, l_clean, &err);
    check(ok, "KV-cache clean sequence forward", err);

    // Pollute KV cache with a different sequence [99, 88, 77]
    std::vector<float> l_dirty;
    ok = engine.forward_token(99u, 0u, l_dirty, &err) &&
         engine.forward_token(88u, 1u, l_dirty, &err) &&
         engine.forward_token(77u, 2u, l_dirty, &err);

    // Run 2: reset and replay [10, 20, 30]
    std::vector<float> l_replay;
    engine.reset_kv_cache();
    ok = ok &&
         engine.forward_token(10u, 0u, l_replay, &err) &&
         engine.forward_token(20u, 1u, l_replay, &err) &&
         engine.forward_token(30u, 2u, l_replay, &err);

    float max_diff = 0.0f;
    if (l_clean.size() == l_replay.size()) {
        for (size_t i = 0; i < l_clean.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(l_clean[i] - l_replay[i]));
        }
    } else {
        max_diff = 999.0f;
    }
    check(ok && max_diff == 0.0f && l_clean != l_dirty,
          "KV-cache reset & replay consistency", "diff=" + std::to_string(max_diff));
}

void test_exyllm_binary_loader() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 64;
    cfg.dim = 32;
    cfg.hidden_dim = 64;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 16;

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "exynova_test_model.exyllm";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write("ELLM", 4);
        const uint32_t version = 1;
        const uint32_t quant_type = 0;  // F32 -> quantized on load
        write_pod(ofs, version);
        write_pod(ofs, cfg.vocab_size);
        write_pod(ofs, cfg.dim);
        write_pod(ofs, cfg.hidden_dim);
        write_pod(ofs, cfg.n_layers);
        write_pod(ofs, cfg.n_heads);
        write_pod(ofs, cfg.n_kv_heads);
        write_pod(ofs, cfg.max_seq_len);
        write_pod(ofs, cfg.rms_eps);
        write_pod(ofs, cfg.rope_theta);
        write_pod(ofs, quant_type);

        uint32_t seed = 100;
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 0.2f, seed++));
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // attn_norm
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));
            write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // ffn_norm
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.hidden_dim) * cfg.dim, 0.1f, seed++));
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.hidden_dim, 0.1f, seed++));
            write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.hidden_dim) * cfg.dim, 0.1f, seed++));
        }
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // final_norm
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 0.1f, seed++));
    }

    exynova::llm::LlmEngine engine;
    std::string err;
    const bool loaded = engine.load_exyllm_file(tmp_path.string(), nullptr, &err);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    const auto res = loaded ? engine.generate("Hi", 4, 0.0f) : exynova::llm::GenerationResult{};
    check(loaded && engine.is_initialized() && !engine.is_demo_weights() &&
              res.tokens_generated == 4 && !res.is_demo_weights,
          "ELLM binary loader & generate", err);
}

}  // namespace

int main() {
    printf("=== ExyNova LlmEngine Unit Tests ===\n\n");
    test_q8_0_roundtrip();
    test_multi_quant_demo_and_etok();
    test_single_and_multi_token_determinism();
    test_kv_cache_consistency_and_gqa();
    test_exyllm_binary_loader();
    printf("\nSummary: %d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}

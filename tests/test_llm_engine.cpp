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

void test_exyllm_v3_qkv_bias_and_chatml() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 64;
    cfg.dim = 16;
    cfg.hidden_dim = 32;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 32;
    cfg.has_qkv_bias = true;
    cfg.bos_token_id = 0;
    cfg.eos_token_id = 62;
    cfg.alt_eos_token_id = 61;

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "exynova_test_v3.exyllm";
    const std::filesystem::path tok_path =
        std::filesystem::temp_directory_path() / "exynova_test_v3.exyllm.tok";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write("ELLM", 4);
        const uint32_t version = 3;
        const uint32_t quant_type = 0;
        const uint32_t rope_mode = 0;
        const uint32_t qkv_bias_flag = 1u;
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
        write_pod(ofs, rope_mode);
        write_pod(ofs, cfg.bos_token_id);
        write_pod(ofs, cfg.eos_token_id);
        write_pod(ofs, qkv_bias_flag);
        write_pod(ofs, cfg.alt_eos_token_id);

        uint32_t seed = 300;
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 0.2f, seed++));
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // attn_norm
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));  // wq
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));  // wk
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));  // wv
        // bq, bk, bv biases directly after wv
        write_f32_vec(ofs, make_det_weights(cfg.dim, 0.05f, seed++));
        write_f32_vec(ofs, make_det_weights(cfg.dim, 0.05f, seed++));
        write_f32_vec(ofs, make_det_weights(cfg.dim, 0.05f, seed++));
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.dim, 0.1f, seed++));  // wo
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // ffn_norm
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.hidden_dim) * cfg.dim, 0.1f, seed++));
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.dim) * cfg.hidden_dim, 0.1f, seed++));
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.hidden_dim) * cfg.dim, 0.1f, seed++));
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // final_norm
        write_f32_vec(ofs, make_det_weights(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 0.1f, seed++));
    }
    {
        std::ofstream tofs(tok_path, std::ios::binary);
        tofs.write("ETOK", 4);
        const uint32_t tok_ver = 1;
        const uint32_t tok_style = 2;
        write_pod(tofs, tok_ver);
        write_pod(tofs, cfg.vocab_size);
        write_pod(tofs, cfg.bos_token_id);
        write_pod(tofs, cfg.eos_token_id);
        write_pod(tofs, tok_style);
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            std::string piece;
            float score = 0.0f;
            if (i == 61) piece = "<|endoftext|>";
            else if (i == 62) piece = "<|im_end|>";
            else if (i == 63) piece = "<|im_start|>";
            else if (i == 26) { piece = "ab"; score = 10.0f; }
            else piece = std::string(1, static_cast<char>('a' + (i % 26)));
            const uint32_t len = static_cast<uint32_t>(piece.size());
            write_pod(tofs, score);
            write_pod(tofs, len);
            tofs.write(piece.data(), static_cast<std::streamsize>(len));
        }
    }

    exynova::llm::LlmEngine engine;
    std::string err;
    const bool loaded = engine.load_exyllm_file(tmp_path.string(), nullptr, &err);
    const std::string chatml = "<|im_start|>ab<|im_end|>";
    const auto ids = engine.encode_prompt(chatml);
    const bool chatml_ok = loaded && ids.size() == 3 &&
                           ids[0] == 63u && ids[1] == 26u && ids[2] == 62u;
    std::vector<float> logits;
    const bool fwd_ok = loaded && engine.forward_token(26u, 0u, logits, &err) &&
                        logits.size() == cfg.vocab_size && std::isfinite(logits[0]);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::filesystem::remove(tok_path, ec);

    check(loaded && engine.config().has_qkv_bias &&
              engine.config().alt_eos_token_id == 61u && chatml_ok && fwd_ok,
          "ELLM v3 QKV-bias & ChatML atomic tokens", err);
}

void test_exyllm_v3_fp16_emb_word_split() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 64;
    cfg.dim = 32;
    cfg.hidden_dim = 64;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 32;
    cfg.has_qkv_bias = true;
    cfg.eos_token_id = 62;
    cfg.alt_eos_token_id = 61;

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "exynova_test_v3_mix.exyllm";
    const std::filesystem::path tok_path =
        std::filesystem::temp_directory_path() / "exynova_test_v3_mix.exyllm.tok";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write("ELLM", 4);
        const uint32_t version = 3;
        const uint32_t quant_type = 2;  // Q4_0 body
        const uint32_t rope_mode = 1;
        const uint32_t flags = 1u | 2u | 4u;  // qkv_bias + fp16_emb + q8_0 lm_head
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
        write_pod(ofs, rope_mode);
        write_pod(ofs, cfg.bos_token_id);
        write_pod(ofs, cfg.eos_token_id);
        write_pod(ofs, flags);
        write_pod(ofs, cfg.alt_eos_token_id);

        uint32_t seed = 500;
        const auto emb_f32 = make_det_weights(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 0.2f, seed++);
        const auto emb_f16 = exynova::llm::quantize_f16(emb_f32.data(), cfg.vocab_size, cfg.dim);
        // Write raw uint16 row-major FP16
        for (uint32_t w : emb_f16.packed_f16) {
            uint16_t h0 = static_cast<uint16_t>(w & 0xFFFFu);
            uint16_t h1 = static_cast<uint16_t>((w >> 16) & 0xFFFFu);
            write_pod(ofs, h0);
            write_pod(ofs, h1);
        }
        auto write_q4 = [&](uint32_t r, uint32_t c) {
            auto w = make_det_weights(static_cast<size_t>(r) * c, 0.1f, seed++);
            auto q4 = exynova::llm::quantize_q4_0(w.data(), r, c);
            ofs.write(reinterpret_cast<const char*>(q4.packed_q4.data()), q4.packed_q4.size() * sizeof(uint32_t));
            ofs.write(reinterpret_cast<const char*>(q4.scales.data()), q4.scales.size() * sizeof(float));
        };
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));
        write_q4(cfg.dim, cfg.dim);
        write_q4(cfg.dim, cfg.dim);
        write_q4(cfg.dim, cfg.dim);
        write_f32_vec(ofs, make_det_weights(cfg.dim, 0.05f, seed++));
        write_f32_vec(ofs, make_det_weights(cfg.dim, 0.05f, seed++));
        write_f32_vec(ofs, make_det_weights(cfg.dim, 0.05f, seed++));
        write_q4(cfg.dim, cfg.dim);
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));
        write_q4(cfg.hidden_dim, cfg.dim);
        write_q4(cfg.dim, cfg.hidden_dim);
        write_q4(cfg.hidden_dim, cfg.dim);
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));
        // Q8_0 lm_head (flags & 4)
        auto wcls = make_det_weights(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 0.1f, seed++);
        auto q8 = exynova::llm::quantize_q8_0(wcls.data(), cfg.vocab_size, cfg.dim);
        ofs.write(reinterpret_cast<const char*>(q8.packed_i8.data()), q8.packed_i8.size() * sizeof(int32_t));
        ofs.write(reinterpret_cast<const char*>(q8.scales.data()), q8.scales.size() * sizeof(float));
    }
    {
        std::ofstream tofs(tok_path, std::ios::binary);
        tofs.write("ETOK", 4);
        const uint32_t tok_ver = 1, tok_style = 2;
        write_pod(tofs, tok_ver);
        write_pod(tofs, cfg.vocab_size);
        write_pod(tofs, cfg.bos_token_id);
        write_pod(tofs, cfg.eos_token_id);
        write_pod(tofs, tok_style);
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            std::string piece;
            float score = 0.0f;
            if (i == 62) piece = "<|im_end|>";
            else if (i == 26) { piece = "ab"; score = 10.0f; }
            else if (i == 27) { piece = "ba"; score = 99.0f; }  // must NOT merge across word boundary
            else if (i == 28) piece = " ";
            else piece = std::string(1, static_cast<char>('a' + (i % 26)));
            const uint32_t len = static_cast<uint32_t>(piece.size());
            write_pod(tofs, score);
            write_pod(tofs, len);
            tofs.write(piece.data(), static_cast<std::streamsize>(len));
        }
    }

    exynova::llm::LlmEngine engine;
    std::string err;
    const bool loaded = engine.load_exyllm_file(tmp_path.string(), nullptr, &err);
    const auto ids = engine.encode_prompt("ab a");  // words "ab" and " a"
    const bool no_cross_merge = loaded && std::find(ids.begin(), ids.end(), 27u) == ids.end();
    std::vector<float> logits;
    const bool fwd_ok = loaded && engine.forward_token(26u, 0u, logits, &err) && std::isfinite(logits[0]);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::filesystem::remove(tok_path, ec);

    check(loaded && no_cross_merge && fwd_ok,
          "ELLM v3 FP16 emb + Q8 head + word-boundary BPE", err);
}

void test_streaming_cancel_kv_reuse_and_karpathy_bin() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 256;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 64;

    exynova::llm::LlmEngine eng;
    std::string err;
    check(eng.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q8_0),
          "Streaming/KV reuse init", err);

    // 1. Streaming full generation + early cancel
    std::string streamed;
    uint32_t callbacks = 0;
    auto full = eng.generate("AB", 6, 0.0f, [&](const std::string& piece, uint32_t) {
        streamed += piece;
        ++callbacks;
        return true;
    });
    check(!full.stopped_early && full.tokens_generated == 6 && streamed == full.text && callbacks == 6,
          "StreamCallback full match");

    auto cancelled = eng.generate("XY", 10, 0.0f, [&](const std::string&, uint32_t step) {
        return step < 3u;  // stop on 3rd emitted token
    });
    check(cancelled.stopped_early && cancelled.tokens_generated == 3,
          "StreamCallback early cancel");

    // 2. Multi-turn KV-cache prefix reuse parity
    eng.reset_kv_cache();
    eng.generate("AB", 3, 0.0f);
    auto r_reused = eng.generate("ABCD", 5, 0.0f);
    eng.reset_kv_cache();
    auto r_fresh = eng.generate("ABCD", 5, 0.0f);
    check(r_reused.cached_prefix_tokens >= 2u && r_reused.text == r_fresh.text && r_fresh.cached_prefix_tokens == 0u,
          "Multi-turn KV-cache prefix reuse parity",
          "cached=" + std::to_string(r_reused.cached_prefix_tokens));

    // 3. Karpathy .bin + tokenizer.bin -> .exyllm v3 + .tok converter
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto bin_path = tmp_dir / "exynova_test_karpathy.bin";
    const auto tok_bin_path = tmp_dir / "exynova_test_karpathy_tok.bin";
    const auto out_exy = tmp_dir / "exynova_test_karpathy.exyllm";
    const auto out_tok = std::filesystem::path(out_exy.string() + ".tok");
    {
        const int32_t dim = 32, hidden = 64, layers = 1, heads = 4, kv_heads = 2, vocab = 16, seq = 32;
        const int32_t head_dim = dim / heads;
        const int32_t kv_dim = kv_heads * head_dim;
        std::ofstream bofs(bin_path, std::ios::binary);
        for (int32_t v : {dim, hidden, layers, heads, kv_heads, vocab, seq}) {
            write_pod(bofs, v);
        }
        uint32_t seed = 91u;
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(vocab) * dim, 0.2f, seed++));      // emb (shared)
        write_f32_vec(bofs, std::vector<float>(static_cast<size_t>(layers) * dim, 1.0f));          // rms_att
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * dim * dim, 0.1f, seed++));
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * kv_dim * dim, 0.1f, seed++));
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * kv_dim * dim, 0.1f, seed++));
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * dim * dim, 0.1f, seed++));
        write_f32_vec(bofs, std::vector<float>(static_cast<size_t>(layers) * dim, 1.0f));          // rms_ffn
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * hidden * dim, 0.1f, seed++));
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * dim * hidden, 0.1f, seed++));
        write_f32_vec(bofs, make_det_weights(static_cast<size_t>(layers) * hidden * dim, 0.1f, seed++));
        write_f32_vec(bofs, std::vector<float>(dim, 1.0f));                                        // rms_final
        write_f32_vec(bofs, std::vector<float>(static_cast<size_t>(seq) * head_dim, 0.0f));        // freq_cis

        std::ofstream tofs(tok_bin_path, std::ios::binary);
        const int32_t max_len = 8;
        write_pod(tofs, max_len);
        for (int32_t i = 0; i < vocab; ++i) {
            const float sc = static_cast<float>(i);
            std::string piece = (i == 1) ? "<s>" : (i == 2 ? "</s>" : std::string(1, static_cast<char>('a' + i)));
            const int32_t slen = static_cast<int32_t>(piece.size());
            write_pod(tofs, sc);
            write_pod(tofs, slen);
            tofs.write(piece.data(), slen);
        }
    }

    exynova::llm::LlmEngine converted_eng;
    const bool conv_ok = exynova::llm::convert_karpathy_bin_to_exyllm(
        bin_path.string(), tok_bin_path.string(), out_exy.string(),
        exynova::llm::QuantType::Q4_0, &err);
    const bool load_conv_ok = conv_ok && converted_eng.load_exyllm_file(out_exy.string(), nullptr, &err);
    const auto conv_gen = load_conv_ok ? converted_eng.generate("de", 4, 0.0f) : exynova::llm::GenerationResult{};
    check(conv_ok && load_conv_ok && converted_eng.has_vocab() && conv_gen.tokens_generated > 0u,
          "convert_karpathy_bin_to_exyllm roundtrip", err);

    std::error_code ec;
    std::filesystem::remove(bin_path, ec);
    std::filesystem::remove(tok_bin_path, ec);
    std::filesystem::remove(out_exy, ec);
    std::filesystem::remove(out_tok, ec);
}

}  // namespace

int main() {
    printf("=== ExyNova LlmEngine Unit Tests ===\n\n");
    test_q8_0_roundtrip();
    test_multi_quant_demo_and_etok();
    test_single_and_multi_token_determinism();
    test_kv_cache_consistency_and_gqa();
    test_exyllm_binary_loader();
    test_exyllm_v3_qkv_bias_and_chatml();
    test_exyllm_v3_fp16_emb_word_split();
    test_streaming_cancel_kv_reuse_and_karpathy_bin();
    printf("\nSummary: %d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}

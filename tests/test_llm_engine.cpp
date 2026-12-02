// test_llm_engine.cpp
// Unit tests for ExyNova LlmEngine (Q8_0 quantization, Transformer forward, determinism, KV-cache, ELLM loader).

#include "exynova/llm_engine.h"
#include "exynova/sha256.h"
#include "exynova/vulkan_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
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
    cfg.max_seq_len = 128;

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

void test_kv_cache_q8_matches_fp32() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 128;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;  // GQA 2:1
    cfg.max_seq_len = 48;

    exynova::llm::LlmEngine fp32;
    exynova::llm::LlmEngine q8;
    std::string err;
    q8.set_kv_cache_q8(true);
    check(fp32.init_demo_tiny_lm(cfg, nullptr, &err) &&
              q8.init_demo_tiny_lm(cfg, nullptr, &err) &&
              !fp32.kv_cache_q8() && q8.kv_cache_q8(),
          "Q8 KV-cache init", err);
    check(q8.kv_cache_bytes() * 3u < fp32.kv_cache_bytes(),
          "Q8 KV-cache reserves less memory",
          "fp32=" + std::to_string(fp32.kv_cache_bytes()) +
              " q8=" + std::to_string(q8.kv_cache_bytes()));

    const uint32_t tokens[4] = {10u, 20u, 30u, 40u};
    bool ok = true;
    double min_cos = 1.0;
    float max_rel = 0.0f;
    size_t argmax_fp32 = 0, argmax_q8 = 0;
    for (uint32_t step = 0; step < 4u; ++step) {
        std::vector<float> lf, lq;
        ok = ok && fp32.forward_token(tokens[step], step, lf, &err) &&
             q8.forward_token(tokens[step], step, lq, &err);
        if (!ok || lf.size() != lq.size() || lf.empty()) {
            ok = false;
            break;
        }
        double dot = 0.0, nf = 0.0, nq = 0.0;
        float scale_ref = 1e-6f;
        for (float v : lf) scale_ref = std::max(scale_ref, std::fabs(v));
        for (size_t i = 0; i < lf.size(); ++i) {
            dot += static_cast<double>(lf[i]) * static_cast<double>(lq[i]);
            nf += static_cast<double>(lf[i]) * static_cast<double>(lf[i]);
            nq += static_cast<double>(lq[i]) * static_cast<double>(lq[i]);
            max_rel = std::max(max_rel, std::fabs(lf[i] - lq[i]) / scale_ref);
        }
        min_cos = std::min(min_cos, dot / std::sqrt(nf * nq + 1e-12));
        argmax_fp32 = static_cast<size_t>(std::max_element(lf.begin(), lf.end()) - lf.begin());
        argmax_q8 = static_cast<size_t>(std::max_element(lq.begin(), lq.end()) - lq.begin());
    }
    check(ok && min_cos > 0.999 && max_rel < 0.02f,
          "Q8 KV-cache logits stay close to FP32",
          "cos=" + std::to_string(min_cos) + " max_rel=" + std::to_string(max_rel));
    check(argmax_fp32 == argmax_q8, "Q8 KV-cache keeps the greedy token",
          "fp32=" + std::to_string(argmax_fp32) + " q8=" + std::to_string(argmax_q8));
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
    cfg.max_seq_len = 128;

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

void test_multiturn_prefix_kv_reuse() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 256;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 128;

    exynova::llm::LlmEngine eng_reused;
    exynova::llm::LlmEngine eng_fresh;
    std::string err;
    check(eng_reused.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q8_0) &&
              eng_fresh.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q8_0),
          "Multi-turn Prefix/KV reuse init", err);

    const std::string turn1_prompt = "System: ExyNova hybrid NPU+GPU.\nUser: Hi";
    const std::string turn2_prompt = turn1_prompt + "\nAssistant: Ok.\nUser: Next";

    // Turn 1 populates the KV cache without resetting afterwards.
    const auto r1 = eng_reused.generate(turn1_prompt, 6, 0.0f);
    // Turn 2 reuses the shared prefix from Turn 1 on the same engine.
    const auto r2 = eng_reused.generate(turn2_prompt, 8, 0.0f);
    // Fresh full-prompt baseline without cached prefix.
    const auto r_fresh = eng_fresh.generate(turn2_prompt, 8, 0.0f);

    const bool tokens_exact = (r2.token_ids.size() == 8u) &&
                              (r2.token_ids == r_fresh.token_ids) &&
                              (r2.text == r_fresh.text);
    check(r1.cached_prefix_tokens == 0u &&
              r2.cached_prefix_tokens >= turn1_prompt.size() &&
              r_fresh.cached_prefix_tokens == 0u &&
              tokens_exact,
          "Multi-turn Prefix/KV reuse bit-for-bit parity",
          "turn2_cached=" + std::to_string(r2.cached_prefix_tokens) +
              " t1_len=" + std::to_string(turn1_prompt.size()));
}

void test_sliding_window_kv_shift() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 256;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;  // GQA 2:1
    cfg.max_seq_len = 64;

    for (bool use_q8 : {false, true}) {
        exynova::llm::LlmEngine eng;
        eng.set_kv_cache_q8(use_q8);
        std::string err;
        const bool init_ok = eng.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q8_0);
        check(init_ok && eng.sliding_window(),
              use_q8 ? "Sliding-window Q8_0 init" : "Sliding-window FP32 init", err);

        const std::string prompt = "ExyNova Sliding Window Context Test:";
        const auto r1 = eng.generate(prompt, 80u, 0.0f);

        // Verify deterministic replay after reset
        eng.reset_kv_cache();
        const auto r2 = eng.generate(prompt, 80u, 0.0f);

        // Verify finite logits from forward_token after sliding-window generation
        std::vector<float> probe_logits;
        const bool probe_ok = !r1.token_ids.empty() &&
                              eng.forward_token(r1.token_ids.back(), 0u, probe_logits, &err);
        bool all_finite = probe_ok && probe_logits.size() == cfg.vocab_size;
        for (float v : probe_logits) {
            if (!std::isfinite(v)) {
                all_finite = false;
                break;
            }
        }
        bool ids_valid = (r1.token_ids.size() == 80u);
        for (uint32_t tid : r1.token_ids) {
            if (tid >= cfg.vocab_size) {
                ids_valid = false;
                break;
            }
        }

        const bool pass = (r1.tokens_generated == 80u) &&
                          (r1.kv_shifts > 0u) &&
                          (eng.kv_shift_count() == r1.kv_shifts) &&
                          ids_valid &&
                          all_finite &&
                          (r1.token_ids == r2.token_ids) &&
                          (r1.text == r2.text) &&
                          (r1.kv_shifts == r2.kv_shifts);
        check(pass,
              use_q8 ? "Sliding-window KV-shift 80 tokens (Q8_0 KV)" : "Sliding-window KV-shift 80 tokens (FP32 KV)",
              "gen=" + std::to_string(r1.tokens_generated) +
                  " shifts=" + std::to_string(r1.kv_shifts));

        // Verify prefill-overflow KV-shift when prompt itself > max_seq_len (72 > 64)
        eng.reset_kv_cache();
        std::vector<uint32_t> long_prompt(72u);
        for (uint32_t i = 0; i < 72u; ++i) {
            long_prompt[i] = 32u + (i % 90u);
        }
        const auto r_prefill = eng.generate_tokens(long_prompt, 20u, 0.0f);
        check(r_prefill.tokens_generated == 20u && r_prefill.kv_shifts > 0u,
              use_q8 ? "Sliding-window prefill overflow (Q8_0 KV)" : "Sliding-window prefill overflow (FP32 KV)",
              "gen=" + std::to_string(r_prefill.tokens_generated) +
                  " shifts=" + std::to_string(r_prefill.kv_shifts));
    }
}

template <typename T>
void push_pod(std::vector<uint8_t>& out, const T& val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    out.insert(out.end(), p, p + sizeof(T));
}

void push_f32(std::vector<uint8_t>& out, const std::vector<float>& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    out.insert(out.end(), p, p + v.size() * sizeof(float));
}

void push_quant_matrix(std::vector<uint8_t>& out, const std::vector<float>& wf,
                       uint32_t rows, uint32_t cols, uint32_t mq, bool write_mq) {
    if (write_mq) {
        push_pod(out, mq);
    }
    if (mq == 0u) {
        push_f32(out, wf);
    } else if (mq == 1u) {
        auto q8 = exynova::llm::quantize_q8_0(wf.data(), rows, cols);
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(q8.packed_i8.data()),
                   reinterpret_cast<const uint8_t*>(q8.packed_i8.data() + q8.packed_i8.size()));
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(q8.scales.data()),
                   reinterpret_cast<const uint8_t*>(q8.scales.data() + q8.scales.size()));
    } else if (mq == 2u) {
        auto q4 = exynova::llm::quantize_q4_0(wf.data(), rows, cols);
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(q4.packed_q4.data()),
                   reinterpret_cast<const uint8_t*>(q4.packed_q4.data() + q4.packed_q4.size()));
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(q4.scales.data()),
                   reinterpret_cast<const uint8_t*>(q4.scales.data() + q4.scales.size()));
    } else {
        auto f16 = exynova::llm::quantize_f16(wf.data(), rows, cols);
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(f16.packed_f16.data()),
                   reinterpret_cast<const uint8_t*>(f16.packed_f16.data() + f16.packed_f16.size()));
    }
}

std::vector<uint8_t> build_v4_test_file(const std::vector<uint32_t>& segment_backends,
                                        bool per_matrix_quant,
                                        bool include_plan = true,
                                        uint32_t bad_mq_override = 0xFFFFFFFFu) {
    const uint32_t vocab = 64, dim = 32, hidden = 64, layers = 1, heads = 2, kv_heads = 2, seq = 32;
    std::vector<uint8_t> core;
    core.insert(core.end(), {'E', 'L', 'L', 'M'});
    const uint32_t version = 3, quant = 2 /*Q4_0 default*/, rope_mode = 1, bos = 0, eos = 62;
    const uint32_t flags = 1u | 2u | (per_matrix_quant ? 8u : 0u);
    const uint32_t alt_eos = 0;
    const float eps = 1e-5f, theta = 10000.0f;
    push_pod(core, version);
    push_pod(core, vocab);
    push_pod(core, dim);
    push_pod(core, hidden);
    push_pod(core, layers);
    push_pod(core, heads);
    push_pod(core, kv_heads);
    push_pod(core, seq);
    push_pod(core, eps);
    push_pod(core, theta);
    push_pod(core, quant);
    push_pod(core, rope_mode);
    push_pod(core, bos);
    push_pod(core, eos);
    push_pod(core, flags);
    push_pod(core, alt_eos);

    uint32_t seed = 800;
    const auto emb_f32 = make_det_weights(static_cast<size_t>(vocab) * dim, 0.2f, seed++);
    const auto emb_f16 = exynova::llm::quantize_f16(emb_f32.data(), vocab, dim);
    core.insert(core.end(), reinterpret_cast<const uint8_t*>(emb_f16.packed_f16.data()),
                reinterpret_cast<const uint8_t*>(emb_f16.packed_f16.data() + emb_f16.packed_f16.size()));

    // Mixed quant IDs: wq=Q8(1), wk=Q4(2), wv=Q4(2), wo=FP16(3), w1=Q4(2), w2=Q8(1), w3=F32(0), head=Q8(1)
    const uint32_t q_wq = (bad_mq_override != 0xFFFFFFFFu) ? bad_mq_override : (per_matrix_quant ? 1u : quant);
    const uint32_t q_wk = per_matrix_quant ? 2u : quant;
    const uint32_t q_wv = per_matrix_quant ? 2u : quant;
    const uint32_t q_wo = per_matrix_quant ? 3u : quant;
    const uint32_t q_w1 = per_matrix_quant ? 2u : quant;
    const uint32_t q_w2 = per_matrix_quant ? 1u : quant;
    const uint32_t q_w3 = per_matrix_quant ? 0u : quant;
    const uint32_t q_hd = per_matrix_quant ? 1u : quant;

    push_f32(core, std::vector<float>(dim, 1.0f));
    if (bad_mq_override != 0xFFFFFFFFu) {
        push_pod(core, bad_mq_override);
    } else {
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++), dim, dim, q_wq, per_matrix_quant);
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++), dim, dim, q_wk, per_matrix_quant);
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++), dim, dim, q_wv, per_matrix_quant);
        push_f32(core, make_det_weights(dim, 0.05f, seed++));
        push_f32(core, make_det_weights(dim, 0.05f, seed++));
        push_f32(core, make_det_weights(dim, 0.05f, seed++));
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++), dim, dim, q_wo, per_matrix_quant);
        push_f32(core, std::vector<float>(dim, 1.0f));
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(hidden) * dim, 0.1f, seed++), hidden, dim, q_w1, per_matrix_quant);
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(dim) * hidden, 0.1f, seed++), dim, hidden, q_w2, per_matrix_quant);
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(hidden) * dim, 0.1f, seed++), hidden, dim, q_w3, per_matrix_quant);
        push_f32(core, std::vector<float>(dim, 1.0f));
        push_quant_matrix(core, make_det_weights(static_cast<size_t>(vocab) * dim, 0.1f, seed++), vocab, dim, q_hd, per_matrix_quant);
    }

    std::vector<uint8_t> tok;
    tok.insert(tok.end(), {'E', 'T', 'O', 'K'});
    push_pod(tok, static_cast<uint32_t>(1));
    push_pod(tok, vocab);
    push_pod(tok, bos);
    push_pod(tok, eos);
    push_pod(tok, static_cast<uint32_t>(2));
    for (uint32_t i = 0; i < vocab; ++i) {
        std::string piece = (i == eos) ? "<|im_end|>" : std::string(1, static_cast<char>('a' + (i % 26)));
        push_pod(tok, 0.0f);
        push_pod(tok, static_cast<uint32_t>(piece.size()));
        tok.insert(tok.end(), piece.begin(), piece.end());
    }

    struct Sec {
        std::string name;
        std::vector<uint8_t> data;
    };
    std::vector<Sec> secs = {{"TOK", tok}};
    if (include_plan) {
        std::vector<uint8_t> plan;
        plan.insert(plan.end(), {'E', 'X', 'E', 'P'});
        const uint32_t nseg = static_cast<uint32_t>(segment_backends.size());
        const uint32_t nodes = nseg * 4u;
        push_pod(plan, static_cast<uint32_t>(1));
        push_pod(plan, static_cast<uint32_t>(3));
        push_pod(plan, nseg);
        push_pod(plan, nodes);
        push_pod(plan, static_cast<uint32_t>(0));
        push_pod(plan, static_cast<uint64_t>(1000));
        push_pod(plan, static_cast<uint16_t>(0));
        char target[22] = {};
        std::strncpy(target, "host", sizeof(target) - 1);
        plan.insert(plan.end(), target, target + 22);
        for (uint32_t i = 0; i < nseg; ++i) {
            push_pod(plan, i);
            push_pod(plan, segment_backends[i]);
            push_pod(plan, i * 4u);
            push_pod(plan, static_cast<uint32_t>(4));
            push_pod(plan, static_cast<int32_t>(0));
            push_pod(plan, static_cast<uint32_t>(0));
            push_pod(plan, static_cast<uint64_t>(250));
        }
        secs.push_back({"PLAN", plan});
    }
    secs.push_back({"CORE", core});

    std::string manifest = "{\"format\":\"exyllm-v4\"}";
    const size_t payload_off = ((40 + manifest.size() + 40 * secs.size() + 4095) / 4096) * 4096;
    std::vector<uint8_t> file(payload_off, 0);
    std::memcpy(file.data(), "ELLM", 4);
    const uint32_t v4 = 4, v4_flags = include_plan ? 3u : 1u;
    const uint32_t mlen = static_cast<uint32_t>(manifest.size());
    const uint32_t scnt = static_cast<uint32_t>(secs.size());
    const uint64_t poff64 = payload_off;
    std::memcpy(file.data() + 4, &v4, 4);
    std::memcpy(file.data() + 8, &v4_flags, 4);
    std::memcpy(file.data() + 12, &mlen, 4);
    std::memcpy(file.data() + 16, &scnt, 4);
    std::memcpy(file.data() + 20, &poff64, 8);
    std::memcpy(file.data() + 40, manifest.data(), manifest.size());
    size_t cursor = payload_off;
    for (size_t i = 0; i < secs.size(); ++i) {
        uint8_t* e = file.data() + 40 + manifest.size() + i * 40;
        std::memset(e, 0, 40);
        std::memcpy(e, secs[i].name.data(), std::min<size_t>(secs[i].name.size(), 16));
        std::memcpy(e + 16, &cursor, 8);
        const uint64_t len = secs[i].data.size();
        std::memcpy(e + 24, &len, 8);
        const uint32_t crc = exynova::llm::exyllm_crc32(secs[i].data.data(), secs[i].data.size());
        std::memcpy(e + 32, &crc, 4);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        cursor += secs[i].data.size();
    }
    uint8_t digest[32];
    exynova::crypto::sha256(file.data(), file.size(), digest);
    file.insert(file.end(), digest, digest + 32);
    return file;
}

void write_bytes_file(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void test_per_matrix_quant_v4() {
    const auto dir = std::filesystem::temp_directory_path();
    const auto p_mixed = dir / "exynova_test_v4_per_matrix_quant.exyllm";
    const auto p_bad = dir / "exynova_test_v4_bad_mq.exyllm";
    write_bytes_file(p_mixed, build_v4_test_file({1u /*CPU_NEON*/}, true));
    write_bytes_file(p_bad, build_v4_test_file({1u}, true, true, 9u));

    exynova::llm::LlmEngine eng_mmap;
    exynova::llm::LlmEngine eng_stream;
    eng_mmap.set_use_mmap(true);
    eng_stream.set_use_mmap(false);
    std::string err_m, err_s;
    const bool ok_m = eng_mmap.load_exyllm_file(p_mixed.string(), nullptr, &err_m);
    const bool ok_s = eng_stream.load_exyllm_file(p_mixed.string(), nullptr, &err_s);

    std::vector<float> lm, ls;
    const bool fwd_m = ok_m && eng_mmap.forward_token(5u, 0u, lm, &err_m);
    const bool fwd_s = ok_s && eng_stream.forward_token(5u, 0u, ls, &err_s);
    bool finite_eq = fwd_m && fwd_s && lm.size() == 64u && lm == ls;
    for (float v : lm) {
        if (!std::isfinite(v)) {
            finite_eq = false;
            break;
        }
    }

    eng_mmap.reset_kv_cache();
    eng_stream.reset_kv_cache();
    const auto gm = eng_mmap.generate("ab", 4u, 0.0f);
    const auto gs = eng_stream.generate("ab", 4u, 0.0f);

    exynova::llm::LlmEngine eng_bad;
    std::string bad_err;
    const bool bad_rejected = !eng_bad.load_exyllm_file(p_bad.string(), nullptr, &bad_err) && !bad_err.empty();

    std::error_code ec;
    std::filesystem::remove(p_mixed, ec);
    std::filesystem::remove(p_bad, ec);

    check(ok_m && ok_s && finite_eq && gm.tokens_generated == 4u && gm.token_ids == gs.token_ids && bad_rejected,
          "v4 per-matrix mixed quant (flags & 8) mmap+stream+greedy", err_m + " " + err_s);
}

void test_strict_plan_enforcement() {
    const auto dir = std::filesystem::temp_directory_path();
    const auto p_cpu = dir / "exynova_strict_cpu.exyllm";
    const auto p_gpu = dir / "exynova_strict_gpu.exyllm";
    const auto p_npu = dir / "exynova_strict_npu.exyllm";
    const auto p_noplan = dir / "exynova_strict_noplan.exyllm";
    write_bytes_file(p_cpu, build_v4_test_file({1u /*CPU_NEON*/}, false));
    write_bytes_file(p_gpu, build_v4_test_file({2u /*GPU_VULKAN*/}, false));
    write_bytes_file(p_npu, build_v4_test_file({5u /*NPU_ENN*/}, false));
    write_bytes_file(p_noplan, build_v4_test_file({}, false, false));

    // 1. CPU_NEON plan passes with strict_plan=true even without Vulkan
    {
        exynova::llm::LlmEngine eng;
        eng.set_strict_plan(true);
        std::string err;
        const bool ok = eng.load_exyllm_file(p_cpu.string(), nullptr, &err) &&
                        eng.strict_plan() && eng.validate_execution_plan(&err);
        const auto res = ok ? eng.generate("ab", 3u, 0.0f) : exynova::llm::GenerationResult{};
        check(ok && res.tokens_generated == 3u && res.error_msg.empty(),
              "strict-plan allows CPU_NEON plan on host", err);
    }

    // 2. GPU_VULKAN plan fails loudly with vk==nullptr (load AND generate_tokens)
    {
        exynova::llm::LlmEngine eng;
        eng.set_strict_plan(true);
        std::string err;
        const bool load_failed = !eng.load_exyllm_file(p_gpu.string(), nullptr, &err);
        check(load_failed && err.find("GPU_VULKAN") != std::string::npos,
              "strict-plan load fails loudly when GPU_VULKAN unavailable", err);

        exynova::llm::LlmEngine eng2;
        const bool loaded_relaxed = eng2.load_exyllm_file(p_gpu.string(), nullptr, &err);
        eng2.set_strict_plan(true);
        const auto res2 = eng2.generate_tokens({1u, 2u}, 3u, 0.0f);
        check(loaded_relaxed && res2.tokens_generated == 0u && !res2.error_msg.empty(),
              "strict-plan generate_tokens fails loudly when GPU_VULKAN unavailable", res2.error_msg);
    }

    // 3. NPU_ENN plan fails loudly on load AND generate_tokens
    {
        exynova::llm::LlmEngine eng;
        eng.set_strict_plan(true);
        std::string err;
        const bool load_failed = !eng.load_exyllm_file(p_npu.string(), nullptr, &err);
        check(load_failed && err.find("NPU") != std::string::npos,
              "strict-plan load fails loudly when NPU_ENN segment present", err);

        exynova::llm::LlmEngine eng2;
        const bool loaded_relaxed = eng2.load_exyllm_file(p_npu.string(), nullptr, &err);
        eng2.set_strict_plan(true);
        const auto res2 = eng2.generate_tokens({1u, 2u}, 3u, 0.0f);
        check(loaded_relaxed && res2.tokens_generated == 0u && !res2.error_msg.empty(),
              "strict-plan generate_tokens fails loudly when NPU_ENN segment present", res2.error_msg);
    }

    // 4. Missing PLAN section fails loudly when strict_plan=true
    {
        exynova::llm::LlmEngine eng;
        eng.set_strict_plan(true);
        std::string err;
        const bool load_failed = !eng.load_exyllm_file(p_noplan.string(), nullptr, &err);
        check(load_failed && err.find("PLAN") != std::string::npos,
              "strict-plan rejects package missing PLAN section", err);
    }

    std::error_code ec;
    std::filesystem::remove(p_cpu, ec);
    std::filesystem::remove(p_gpu, ec);
    std::filesystem::remove(p_npu, ec);
    std::filesystem::remove(p_noplan, ec);
}

void test_prefill_tokens_batched_parity() {
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 128;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 64;

    const std::vector<uint32_t> prompt = {5u, 11u, 23u, 37u, 41u, 53u, 67u, 79u};
    for (auto qt : {exynova::llm::QuantType::Q4_0, exynova::llm::QuantType::Q8_0}) {
        exynova::llm::LlmEngine eng_seq, eng_bat;
        std::string err;
        bool ok = eng_seq.init_demo_tiny_lm(cfg, nullptr, &err, qt) &&
                  eng_bat.init_demo_tiny_lm(cfg, nullptr, &err, qt);
        std::vector<float> l_seq, l_bat;
        for (uint32_t i = 0; ok && i < static_cast<uint32_t>(prompt.size()); ++i) {
            ok = eng_seq.forward_token(prompt[i], i, l_seq, &err);
        }
        ok = ok && eng_bat.prefill_tokens_batched(
            prompt.data(), static_cast<uint32_t>(prompt.size()), 0u, l_bat, true, &err);
        float max_diff = 0.0f;
        if (ok && l_seq.size() == l_bat.size()) {
            for (size_t i = 0; i < l_seq.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(l_seq[i] - l_bat[i]));
            }
        } else {
            max_diff = 999.0f;
        }
        // Verify subsequent decode step uses the exact same KV cache state
        std::vector<float> n_seq, n_bat;
        ok = ok && eng_seq.forward_token(91u, static_cast<uint32_t>(prompt.size()), n_seq, &err) &&
             eng_bat.forward_token(91u, static_cast<uint32_t>(prompt.size()), n_bat, &err);
        float next_diff = 0.0f;
        if (ok && n_seq.size() == n_bat.size()) {
            for (size_t i = 0; i < n_seq.size(); ++i) {
                next_diff = std::max(next_diff, std::fabs(n_seq[i] - n_bat[i]));
            }
        } else {
            next_diff = 999.0f;
        }
        check(ok && max_diff <= 1e-5f && next_diff <= 1e-5f,
              (std::string("prefill_tokens_batched parity ") + exynova::llm::quant_type_name(qt)).c_str(),
              "max_diff=" + std::to_string(max_diff) + " next_diff=" + std::to_string(next_diff));
    }

    // Host VulkanComputeBackend::matmul_q4_0_batched returns false honestly (no silent fallback)
    exynova::gpu::VulkanComputeBackend vk_host;
    std::string vk_err;
    uint32_t dummy_w[4] = {};
    float dummy_s[1] = {}, dummy_x[32] = {}, dummy_y[1] = {};
    const bool host_fails = !vk_host.matmul_q4_0_batched(
        dummy_w, dummy_s, dummy_x, dummy_y, 1u, 1u, 32u, 32u, &vk_err);
    check(host_fails && !vk_err.empty(),
          "Host Vulkan matmul_q4_0_batched fails honestly", vk_err);
}

void test_cpu_gpu_coop_row_split_parity() {
    exynova::llm::LlmEngine eng;
    check(!eng.cpu_gpu_coop(), "LlmEngine cpu_gpu_coop defaults to false");
    eng.set_cpu_gpu_coop(true);
    check(eng.cpu_gpu_coop(), "LlmEngine set_cpu_gpu_coop(true) persists");

    // Without Vulkan backend or override, cpu_gpu_coop_matvec_split fails honestly
    {
        auto src = make_det_weights(256u * 64u, 0.5f, 11u);
        exynova::llm::WeightMatrix wm;
        wm.quant = exynova::llm::QuantType::Q4_0;
        wm.rows = 256u;
        wm.cols = 64u;
        wm.q4 = exynova::llm::quantize_q4_0(src.data(), wm.rows, wm.cols);
        std::vector<float> x(wm.cols, 0.25f), y(wm.rows, 0.0f);
        std::string err;
        const bool ok = eng.cpu_gpu_coop_matvec_split(wm, x.data(), y.data(), &err);
        check(!ok && !err.empty(),
              "cpu_gpu_coop_matvec_split fails honestly when Vulkan unavailable", err);
    }

    // Verify exact 20%/80% row-split parity across padded and unpadded Q4_0 matrices
    for (auto dims : {std::pair<uint32_t, uint32_t>{256u, 128u},
                      std::pair<uint32_t, uint32_t>{300u, 45u}}) {
        const uint32_t rows = dims.first;
        const uint32_t cols = dims.second;
        auto src = make_det_weights(static_cast<size_t>(rows) * cols, 0.8f, rows + cols);
        exynova::llm::WeightMatrix wm;
        wm.quant = exynova::llm::QuantType::Q4_0;
        wm.rows = rows;
        wm.cols = cols;
        wm.q4 = exynova::llm::quantize_q4_0(src.data(), rows, cols);

        auto x = make_det_weights(cols, 1.0f, 77u);
        std::vector<float> y_ref(rows, 0.0f);
        exynova::llm::LlmEngine::matvec_q4_0_cpu_range(wm.q4, cols, x.data(), y_ref.data(), 0u, rows);

        uint32_t seen_gpu_start = 0u;
        uint32_t seen_gpu_count = 0u;
        std::vector<float> y_coop(rows, -999.0f);
        eng.reset_coop_stats();
        std::string err;
        const bool ok = eng.cpu_gpu_coop_matvec_split(
            wm, x.data(), y_coop.data(), &err,
            [&](uint32_t row_start, uint32_t row_count, const float* x_padded,
                float* y_out, std::string* /*e*/) -> bool {
                seen_gpu_start = row_start;
                seen_gpu_count = row_count;
                exynova::llm::LlmEngine::matvec_q4_0_cpu_range(
                    wm.q4, cols, x_padded, y_out - row_start, row_start, row_start + row_count);
                return true;
            });

        float max_diff = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            max_diff = std::max(max_diff, std::fabs(y_ref[r] - y_coop[r]));
        }
        const uint32_t expected_cpu_rows = rows / 5u;
        check(ok &&
                  seen_gpu_start == expected_cpu_rows &&
                  seen_gpu_count == (rows - expected_cpu_rows) &&
                  eng.last_coop_split_count() == 1u &&
                  max_diff == 0.0f,
              ("cpu_gpu_coop_matvec_split 20/80 parity (" + std::to_string(rows) + "x" +
               std::to_string(cols) + ")")
                  .c_str(),
              "max_diff=" + std::to_string(max_diff) +
                  " gpu_start=" + std::to_string(seen_gpu_start));
    }

    // Verify LlmEngine generate parity with set_cpu_gpu_coop(true/false) on rows>=256
    {
        exynova::llm::LlmConfig cfg;
        cfg.vocab_size = 256;
        cfg.dim = 256;
        cfg.hidden_dim = 512;
        cfg.n_layers = 1;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 4;
        cfg.max_seq_len = 32;

        exynova::llm::LlmEngine e0, e1;
        std::string err;
        e1.set_cpu_gpu_coop(true);
        const bool ok = e0.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q4_0) &&
                        e1.init_demo_tiny_lm(cfg, nullptr, &err, exynova::llm::QuantType::Q4_0);
        auto r0 = ok ? e0.generate("Coop", 4u, 0.0f) : exynova::llm::GenerationResult{};
        auto r1 = ok ? e1.generate("Coop", 4u, 0.0f) : exynova::llm::GenerationResult{};
        check(ok && r0.token_ids == r1.token_ids && r0.text == r1.text,
              "LlmEngine cpu_gpu_coop generate parity", err);
    }
}

void test_qa_precision_temp_and_stop_tag_streaming() {
    // Build deterministic 1-layer ELLM v3 model where residual stream directly selects next token
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 32;
    cfg.dim = 16;
    cfg.hidden_dim = 32;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.max_seq_len = 32;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.alt_eos_token_id = 3;

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto mdl_path = tmp_dir / "exynova_test_qa_stop.exyllm";
    const auto tok_path = tmp_dir / "exynova_test_qa_stop.exyllm.tok";
    {
        std::ofstream ofs(mdl_path, std::ios::binary);
        ofs.write("ELLM", 4);
        const uint32_t version = 3, quant = 0, rope_mode = 0, flags = 0;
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
        write_pod(ofs, quant);
        write_pod(ofs, rope_mode);
        write_pod(ofs, cfg.bos_token_id);
        write_pod(ofs, cfg.eos_token_id);
        write_pod(ofs, flags);
        write_pod(ofs, cfg.alt_eos_token_id);

        std::vector<float> emb(cfg.vocab_size * cfg.dim, 0.0f);
        auto set_emb = [&](uint32_t tok, uint32_t col) {
            emb[tok * cfg.dim + col] = 10.0f;
        };
        set_emb(5, 5);   // "Par"
        set_emb(6, 6);   // "is"
        set_emb(7, 7);   // "<|"
        set_emb(8, 8);   // "im_end"
        set_emb(9, 9);   // "|>"
        set_emb(10, 10); // "<"
        set_emb(11, 11); // "3"
        write_f32_vec(ofs, emb);

        // Zero attn_norm & ffn_norm so residual stream preserves embedding exactly
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.dim * cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.dim * cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.dim * cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.dim * cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.hidden_dim * cfg.dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.dim * cfg.hidden_dim, 0.0f));
        write_f32_vec(ofs, std::vector<float>(cfg.hidden_dim * cfg.dim, 0.0f));

        write_f32_vec(ofs, std::vector<float>(cfg.dim, 1.0f));  // final_norm
        std::vector<float> lm_head(cfg.vocab_size * cfg.dim, 0.0f);
        auto add_edge = [&](uint32_t from_col, uint32_t to_tok) {
            lm_head[to_tok * cfg.dim + from_col] = 10.0f;
        };
        // 5("Par") -> 6("is") -> 7("<|") -> 8("im_end") -> 9("|>")
        add_edge(5, 6);
        add_edge(6, 7);
        add_edge(7, 8);
        add_edge(8, 9);
        // 10("<") -> 11("3") -> 3(alt_eos)
        add_edge(10, 11);
        add_edge(11, 3);
        write_f32_vec(ofs, lm_head);

        std::ofstream tofs(tok_path, std::ios::binary);
        tofs.write("ETOK", 4);
        const uint32_t tver = 1, style = 0;
        write_pod(tofs, tver);
        write_pod(tofs, cfg.vocab_size);
        write_pod(tofs, cfg.bos_token_id);
        write_pod(tofs, cfg.eos_token_id);
        write_pod(tofs, style);
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            std::string p = "<t" + std::to_string(i) + ">";
            if (i == 0) p = "<unk>";
            else if (i == 1) p = "<s>";
            else if (i == 2) p = "</s>";
            else if (i == 3) p = "<|im_end|>";
            else if (i == 4) p = "<|endoftext|>";
            else if (i == 5) p = "Par";
            else if (i == 6) p = "is";
            else if (i == 7) p = "<|";
            else if (i == 8) p = "im_end";
            else if (i == 9) p = "|>";
            else if (i == 10) p = "<";
            else if (i == 11) p = "3";
            const float sc = 0.0f;
            const uint32_t len = static_cast<uint32_t>(p.size());
            write_pod(tofs, sc);
            write_pod(tofs, len);
            tofs.write(p.data(), len);
        }
    }

    exynova::llm::LlmEngine eng;
    std::string err;
    const bool loaded = eng.load_exyllm_file(mdl_path.string(), nullptr, &err);

    // 1. Split stop tag (<| + im_end + |>) must never leak into streamed pieces or final text
    std::string streamed_split;
    const auto r_split = loaded
        ? eng.generate_tokens({5u}, 8u, 0.05f,
                              [&](const std::string& piece, uint32_t) {
                                  streamed_split += piece;
                                  return true;
                              })
        : exynova::llm::GenerationResult{};
    check(loaded && r_split.text == "is" && streamed_split == "is",
          "Split <|im_end|> stop tag suppressed cleanly without leakage",
          "text='" + r_split.text + "' streamed='" + streamed_split + "'");

    // 2. temperature <= 0.05f forces deterministic greedy argmax identical to 0.0f
    eng.reset_kv_cache();
    const auto r_zero = loaded ? eng.generate_tokens({5u}, 8u, 0.0f) : exynova::llm::GenerationResult{};
    check(loaded && r_zero.text == r_split.text && r_zero.token_ids == r_split.token_ids,
          "temperature <= 0.05f forces greedy argmax");

    // 3. Non-stop '<' followed by '3' flushes cleanly before alt_eos_token_id terminates
    eng.reset_kv_cache();
    std::string streamed_lt3;
    const auto r_lt3 = loaded
        ? eng.generate_tokens({10u}, 8u, 0.0f,
                              [&](const std::string& piece, uint32_t) {
                                  streamed_lt3 += piece;
                                  return true;
                              })
        : exynova::llm::GenerationResult{};
    check(loaded && r_lt3.text == "3" && streamed_lt3 == "3",
          "alt_eos_token_id terminates cleanly without leaking tag",
          "text='" + r_lt3.text + "' streamed='" + streamed_lt3 + "'");

    std::error_code ec;
    std::filesystem::remove(mdl_path, ec);
    std::filesystem::remove(tok_path, ec);
}

}  // namespace

int main() {
    printf("=== ExyNova LlmEngine Unit Tests ===\n\n");
    test_q8_0_roundtrip();
    test_multi_quant_demo_and_etok();
    test_single_and_multi_token_determinism();
    test_kv_cache_consistency_and_gqa();
    test_kv_cache_q8_matches_fp32();
    test_exyllm_binary_loader();
    test_exyllm_v3_qkv_bias_and_chatml();
    test_exyllm_v3_fp16_emb_word_split();
    test_streaming_cancel_kv_reuse_and_karpathy_bin();
    test_multiturn_prefix_kv_reuse();
    test_sliding_window_kv_shift();
    test_per_matrix_quant_v4();
    test_strict_plan_enforcement();
    test_prefill_tokens_batched_parity();
    test_cpu_gpu_coop_row_split_parity();
    test_qa_precision_temp_and_stop_tag_streaming();
    printf("\nSummary: %d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}

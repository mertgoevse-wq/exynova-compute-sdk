// test_exyllm_v4.cpp
// Tests the .exyllm v4 single-file package: SHA-256, section integrity, embedded
// tokenizer, execution-plan parsing and end-to-end generation without sidecars.

#include "exynova/exyllm_package.h"
#include "exynova/heterogeneous_executor.h"
#include "exynova/llm_engine.h"
#include "exynova/sha256.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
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
        const uint32_t x = static_cast<uint32_t>(i) * 1664525u + seed * 1013904223u;
        const float unit = (static_cast<float>(x & 0xFFFFu) / 32767.5f) - 1.0f;
        v[i] = unit * scale;
    }
    return v;
}

template <typename T>
void put(std::vector<uint8_t>& out, const T& value) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}

void put_f32_vec(std::vector<uint8_t>& out, const std::vector<float>& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    out.insert(out.end(), p, p + v.size() * sizeof(float));
}

std::vector<uint8_t> make_core() {
    const uint32_t vocab = 64, dim = 32, hidden = 64, layers = 1, heads = 2, kv_heads = 2, seq = 32;
    std::vector<uint8_t> out;
    out.insert(out.end(), {'E', 'L', 'L', 'M'});
    const uint32_t version = 3, quant = 0, rope_mode = 1, bos = 0, eos = 62, flags = 0, alt_eos = 0;
    const float eps = 1e-5f, theta = 10000.0f;
    put(out, version); put(out, vocab); put(out, dim); put(out, hidden); put(out, layers);
    put(out, heads); put(out, kv_heads); put(out, seq); put(out, eps); put(out, theta);
    put(out, quant); put(out, rope_mode); put(out, bos); put(out, eos); put(out, flags); put(out, alt_eos);
    uint32_t seed = 500;
    put_f32_vec(out, make_det_weights(static_cast<size_t>(vocab) * dim, 0.2f, seed++));
    put_f32_vec(out, std::vector<float>(dim, 1.0f));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(dim) * dim, 0.1f, seed++));
    put_f32_vec(out, std::vector<float>(dim, 1.0f));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(hidden) * dim, 0.1f, seed++));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(dim) * hidden, 0.1f, seed++));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(hidden) * dim, 0.1f, seed++));
    put_f32_vec(out, std::vector<float>(dim, 1.0f));
    put_f32_vec(out, make_det_weights(static_cast<size_t>(vocab) * dim, 0.1f, seed++));
    return out;
}

std::vector<uint8_t> make_etok() {
    const uint32_t vocab = 64;
    std::vector<uint8_t> out;
    out.insert(out.end(), {'E', 'T', 'O', 'K'});
    put(out, static_cast<uint32_t>(1));
    put(out, vocab);
    put(out, static_cast<uint32_t>(0));
    put(out, static_cast<uint32_t>(62));
    put(out, static_cast<uint32_t>(2));
    for (uint32_t i = 0; i < vocab; ++i) {
        std::string piece = (i == 62) ? "<|im_end|>" : std::string(1, static_cast<char>('a' + (i % 26)));
        put(out, 0.0f);
        put(out, static_cast<uint32_t>(piece.size()));
        out.insert(out.end(), piece.begin(), piece.end());
    }
    return out;
}

std::vector<uint8_t> make_plan() {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'E', 'X', 'E', 'P'});
    const uint32_t version = 1, mode = 3, segments = 2, nodes = 12, npu = 0;
    const uint64_t flops = 123456789ULL;
    const uint16_t npu_status = 2;
    put(out, version); put(out, mode); put(out, segments); put(out, nodes); put(out, npu);
    put(out, flops); put(out, npu_status);
    char target[22] = {};
    std::strncpy(target, "sm-a566b", sizeof(target) - 1);
    out.insert(out.end(), target, target + 22);
    for (uint32_t i = 0; i < segments; ++i) {
        put(out, i);                 // id
        put(out, i == 0 ? 2u : 1u);  // backend
        put(out, i * 6u);            // node_start
        put(out, 6u);                // node_count
        put(out, static_cast<int32_t>(-1));
        put(out, 0u);
        put(out, static_cast<uint64_t>(i * 100));
    }
    return out;
}

struct Sec {
    std::string name;
    std::vector<uint8_t> data;
};

bool write_v4(const std::filesystem::path& path, const std::vector<Sec>& sections, std::string* err) {
    std::string manifest = "{\"format\":\"exyllm-v4\",\"test\":true}";
    const size_t header_size = 40;
    const size_t table_size = 40 * sections.size();
    const size_t payload_offset = (header_size + manifest.size() + table_size + 4095) / 4096 * 4096;
    std::vector<uint8_t> file;
    file.resize(payload_offset, 0);
    std::memcpy(file.data(), "ELLM", 4);
    const uint32_t version = 4, flags = 7, manifest_len = static_cast<uint32_t>(manifest.size());
    const uint32_t count = static_cast<uint32_t>(sections.size());
    const uint64_t payload64 = payload_offset;
    std::memcpy(file.data() + 4, &version, 4);
    std::memcpy(file.data() + 8, &flags, 4);
    std::memcpy(file.data() + 12, &manifest_len, 4);
    std::memcpy(file.data() + 16, &count, 4);
    std::memcpy(file.data() + 20, &payload64, 8);
    std::memcpy(file.data() + 40, manifest.data(), manifest.size());
    size_t cursor = payload_offset;
    for (size_t i = 0; i < sections.size(); ++i) {
        const Sec& s = sections[i];
        uint8_t* entry = file.data() + 40 + manifest.size() + i * 40;
        std::memset(entry, 0, 40);
        std::memcpy(entry, s.name.data(), std::min<size_t>(s.name.size(), 16));
        std::memcpy(entry + 16, &cursor, 8);
        const uint64_t len = s.data.size();
        std::memcpy(entry + 24, &len, 8);
        const uint32_t crc = exynova::llm::exyllm_crc32(s.data.data(), s.data.size());
        std::memcpy(entry + 32, &crc, 4);
        file.insert(file.end(), s.data.begin(), s.data.end());
        cursor += s.data.size();
    }
    uint8_t digest[32];
    exynova::crypto::sha256(file.data(), file.size(), digest);
    file.insert(file.end(), digest, digest + 32);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "cannot write " + path.string();
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return static_cast<bool>(ofs);
}

void test_sha256_vectors() {
    const char* cases[] = {"", "abc", "The quick brown fox jumps over the lazy dog"};
    const char* expect[] = {
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"};
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        uint8_t out[32];
        exynova::crypto::sha256(reinterpret_cast<const uint8_t*>(cases[i]), std::strlen(cases[i]), out);
        ok = ok && exynova::crypto::to_hex(out, 32) == expect[i];
    }
    check(ok, "SHA-256 FIPS-180-4 vectors");
}

void test_v4_container_roundtrip() {
    const auto dir = std::filesystem::temp_directory_path();
    const auto path = dir / "exynova_test_v4.exyllm";
    std::vector<Sec> sections = {{"TOK", make_etok()}, {"PLAN", make_plan()}, {"CORE", make_core()}};
    std::string err;
    const bool wrote = write_v4(path, sections, &err);
    exynova::llm::ExyllmPackage pkg;
    const bool opened = wrote && exynova::llm::ExyllmPackage::open(path.string(), pkg, &err);
    check(opened && pkg.valid && pkg.sections.size() == 3 && pkg.plan.segment_count == 2 &&
              pkg.plan.npu_status == 2 && pkg.plan.target == "sm-a566b" &&
              pkg.plan.segments.size() == 2 && pkg.plan.segments[0].backend == 2 &&
              !pkg.tokenizer_bytes.empty(),
          "v4 package open/verify/plan/tokenizer", err);

    {
        exynova::llm::LlmEngine engine;
        const bool loaded = opened && engine.load_exyllm_file(path.string(), nullptr, &err);
        const auto res = loaded ? engine.generate("abc", 4, 0.0f) : exynova::llm::GenerationResult{};
        check(loaded && engine.is_initialized() && engine.has_package() && engine.has_vocab() &&
                  res.tokens_generated == 4 && res.token_ids.size() == 4,
              "v4 load + embedded tokenizer + generate (no sidecar)", err);
    }

    // Corrupt one payload byte: SHA-256 must reject the container.
    {
        std::vector<uint8_t> raw;
        {
            std::ifstream in(path, std::ios::binary);
            raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        if (raw.size() > 5000) {
            raw[raw.size() / 2] ^= 0x5A;
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        }
    }
    exynova::llm::ExyllmPackage corrupt;
    std::string cerr;
    const bool rejected = !exynova::llm::ExyllmPackage::open(path.string(), corrupt, &cerr);
    check(rejected && cerr.find("SHA-256") != std::string::npos,
          "v4 rejects tampered payload (SHA-256)", cerr);

    // Bad segment bounds must be rejected by the plan parser.
    std::vector<uint8_t> bad = make_plan();
    const uint32_t huge = 999;
    std::memcpy(bad.data() + 4 + 52 + 12, &huge, 4);  // first segment node_count
    exynova::llm::ExecPlan plan;
    std::string perr;
    check(!plan.parse(bad, &perr), "v4 plan rejects out-of-range segments", perr);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void test_v4_npu_segment_extraction_and_overlap() {
    const auto dir = std::filesystem::temp_directory_path();
    const auto v4_path = dir / "exynova_test_v4_npu.exyllm";
    const auto cache_dir = dir / "exynova_test_npu_cache";
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);

    // Synthetic ENNC payload (magic "ENNC" at offset 4)
    std::vector<uint8_t> ennc_blob(64, 0u);
    ennc_blob[0] = 0x18;
    std::memcpy(ennc_blob.data() + 4, "ENNC", 4);
    for (size_t i = 8; i < ennc_blob.size(); ++i) {
        ennc_blob[i] = static_cast<uint8_t>((i * 7u) & 0xFFu);
    }

    std::vector<Sec> sections = {
        {"TOK", make_etok()},
        {"PLAN", make_plan()},
        {"NPU0", ennc_blob},
        {"CORE", make_core()}
    };
    std::string err;
    const bool wrote = write_v4(v4_path, sections, &err);
    exynova::llm::ExyllmPackage pkg;
    const bool opened = wrote && exynova::llm::ExyllmPackage::open(v4_path.string(), pkg, &err);
    check(opened && pkg.npu_segments.size() == 1u,
          "v4 package loads embedded NPU0 segment", err);

    std::string out_path;
    const bool extracted = opened && exynova::runtime::extract_v4_npu_segment(
        pkg, 0, cache_dir.string(), out_path, &err);
    std::vector<uint8_t> disk_bytes;
    if (extracted) {
        std::ifstream ifs(out_path, std::ios::binary);
        disk_bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }
    // Atomic re-extract overwrite check
    std::string out_path2;
    const bool reextracted = extracted && exynova::runtime::extract_v4_npu_segment(
        pkg, 0, cache_dir.string(), out_path2, &err);
    check(extracted && reextracted && out_path == out_path2 &&
              out_path.find("exynova_npu_seg_0_") != std::string::npos &&
              disk_bytes == ennc_blob,
          "extract_v4_npu_segment atomic write & byte-exact match", err);

    // Negative cases: bad index, traversal, bad magic, truncated payload
    std::string bad_out;
    std::string neg_err;
    check(!exynova::runtime::extract_v4_npu_segment(pkg, 1, cache_dir.string(), bad_out, &neg_err),
          "extract_v4_npu_segment rejects out-of-range index");
    check(!exynova::runtime::extract_v4_npu_segment(
              pkg, 0, (cache_dir / ".." / "escape").string(), bad_out, &neg_err),
          "extract_v4_npu_segment rejects '..' path traversal");
    check(!exynova::runtime::extract_v4_npu_segment(pkg, 0, "../bad", bad_out, &neg_err),
          "extract_v4_npu_segment rejects relative '..' path");

    exynova::llm::ExyllmPackage bad_pkg = pkg;
    bad_pkg.npu_segments[0][4] = 'X';
    check(!exynova::runtime::extract_v4_npu_segment(
              bad_pkg, 0, cache_dir.string(), bad_out, &neg_err),
          "extract_v4_npu_segment rejects invalid magic at offset 4");

    bad_pkg.npu_segments[0].resize(6);
    check(!exynova::runtime::extract_v4_npu_segment(
              bad_pkg, 0, cache_dir.string(), bad_out, &neg_err),
          "extract_v4_npu_segment rejects <8 byte payload");

    // Concurrent overlap measurement accuracy
    double seq_ms = 0.0, overlap_ms = 0.0, speedup = 0.0;
    const bool ov_ok = exynova::runtime::measure_concurrent_overlap_fn(
        []() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return true;
        },
        []() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return true;
        },
        seq_ms, overlap_ms, speedup, &err, true);
    check(ov_ok && seq_ms >= 80.0 && overlap_ms < seq_ms * 0.80 &&
              speedup > 1.25 && std::fabs(speedup - (seq_ms / overlap_ms)) < 1e-6,
          "measure_concurrent_overlap_fn measures real wall-clock overlap",
          "seq=" + std::to_string(seq_ms) + "ms ov=" + std::to_string(overlap_ms) +
              "ms x=" + std::to_string(speedup));

    // No silent CPU fallback when ENN fails on host / missing device
    exynova::llm::LlmEngine eng;
    exynova::llm::LlmConfig cfg;
    cfg.vocab_size = 64; cfg.dim = 32; cfg.hidden_dim = 64; cfg.n_layers = 1;
    cfg.n_heads = 2; cfg.n_kv_heads = 2; cfg.max_seq_len = 32;
    eng.init_demo_tiny_lm(cfg, nullptr, &err);
    exynova::npu::EnnNpuBackend enn;
    const auto hrep = exynova::runtime::run_heterogeneous_overlap(
        &enn, &eng, out_path, "hi", 4, "exyllm_v4_npu0", true);
    check(!hrep.ok && !hrep.npu_executed && !hrep.error_msg.empty(),
          "run_heterogeneous_overlap fails honestly with no silent CPU fallback", hrep.error_msg);

    std::filesystem::remove(v4_path, ec);
    std::filesystem::remove_all(cache_dir, ec);
}

}  // namespace

int main() {
    test_sha256_vectors();
    test_v4_container_roundtrip();
    test_v4_npu_segment_extraction_and_overlap();
    if (g_failures == 0) {
        printf("\nALL EXYLLM V4 TESTS PASSED\n");
        return 0;
    }
    printf("\n%d FAILURE(S)\n", g_failures);
    return 1;
}

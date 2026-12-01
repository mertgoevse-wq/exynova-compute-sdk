#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace exynova {
namespace llm {

constexpr uint32_t EXYLLM_V4_VERSION = 4u;
constexpr size_t EXYLLM_V4_HEADER_SIZE = 40u;
constexpr size_t EXYLLM_V4_SECTION_ENTRY = 40u;
constexpr size_t EXYLLM_V4_DIGEST_SIZE = 32u;

struct ExyllmSection {
    std::string name;
    uint64_t offset = 0;
    uint64_t length = 0;
    uint32_t crc32 = 0;
};

struct ExecSegment {
    uint32_t id = 0;
    uint32_t backend = 0;
    uint32_t node_start = 0;
    uint32_t node_count = 0;
    int32_t layer = -1;
    uint64_t flops = 0;
};

/// Binary execution plan stored in the PLAN section ("EXEP").
struct ExecPlan {
    uint32_t version = 0;
    uint32_t mode = 0;
    uint32_t segment_count = 0;
    uint32_t node_count = 0;
    uint32_t npu_segment_count = 0;
    uint64_t total_flops = 0;
    uint16_t npu_status = 0;
    std::string target;
    std::vector<ExecSegment> segments;

    bool parse(const std::vector<uint8_t>& data, std::string* err = nullptr);
    const char* npu_status_name() const;
    std::string dump_summary() const;
};

/// Parsed header + manifest + plan + NPU payloads of an .exyllm v4 container.
/// The CORE object stream is deliberately not copied: callers seek to it.
struct ExyllmPackage {
    bool valid = false;
    uint32_t flags = 0;
    uint64_t payload_offset = 0;
    uint64_t file_size = 0;
    std::string manifest_json;
    std::vector<ExyllmSection> sections;
    std::vector<uint8_t> tokenizer_bytes;
    std::vector<std::vector<uint8_t>> npu_segments;
    ExecPlan plan;
    std::string digest_hex;

    bool has_tokenizer() const { return find("TOK") != nullptr; }
    bool has_plan() const { return find("PLAN") != nullptr; }
    size_t npu_segment_count() const { return npu_segments.size(); }

    const ExyllmSection* find(const std::string& name) const;

    /// Parse and verify an .exyllm v4 file (SHA-256 over the whole prefix + CRC32
    /// per section).  Does not load the CORE weights.
    static bool open(const std::string& path, ExyllmPackage& out, std::string* err = nullptr);

    bool read_section(const std::string& path, const std::string& name,
                      std::vector<uint8_t>& out, std::string* err = nullptr) const;

    /// Open a stream positioned at the CORE object stream.  The caller owns it.
    bool open_core_stream(const std::string& path, std::vector<uint8_t>& out,
                          std::string* err = nullptr) const;
};

uint32_t exyllm_crc32(const uint8_t* data, size_t size);

}  // namespace llm
}  // namespace exynova

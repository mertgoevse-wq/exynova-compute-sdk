#include "exynova/exyllm_package.h"

#include "exynova/sha256.h"

#include <cstring>
#include <fstream>

namespace exynova {
namespace llm {
namespace {

inline uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) {
        *err = msg;
    }
}

const char* backend_name(uint32_t b) {
    switch (b) {
        case 0: return "CPU_REFERENCE";
        case 1: return "CPU_NEON";
        case 2: return "GPU_VULKAN";
        case 5: return "NPU_ENN";
        default: return "UNKNOWN";
    }
}

}  // namespace

uint32_t exyllm_crc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = (crc & 1u) ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ mask;
        }
    }
    return ~crc;
}

const ExyllmSection* ExyllmPackage::find(const std::string& name) const {
    for (const auto& s : sections) {
        if (s.name == name) {
            return &s;
        }
    }
    return nullptr;
}

const char* ExecPlan::npu_status_name() const {
    switch (npu_status) {
        case 0: return "none";
        case 1: return "ready";
        case 2: return "blocked";
        case 3: return "packaged";
        default: return "unknown";
    }
}

std::string ExecPlan::dump_summary() const {
    std::string s;
    s += "mode=";
    switch (mode) {
        case 0: s += "cpu"; break;
        case 1: s += "gpu"; break;
        case 2: s += "npu"; break;
        case 3: s += "auto"; break;
        case 4: s += "hybrid"; break;
        default: s += "unknown"; break;
    }
    s += " target=" + target;
    s += " nodes=" + std::to_string(node_count);
    s += " segments=" + std::to_string(segment_count);
    s += " npu=" + std::string(npu_status_name());
    if (npu_segment_count > 0) {
        s += " npu_payloads=" + std::to_string(npu_segment_count);
    }
    uint32_t gpu = 0;
    uint32_t cpu = 0;
    for (const auto& seg : segments) {
        if (seg.backend == 2) {
            gpu += seg.node_count;
        } else {
            cpu += seg.node_count;
        }
    }
    s += " gpu_nodes=" + std::to_string(gpu) + " cpu_nodes=" + std::to_string(cpu);
    return s;
}

bool ExecPlan::parse(const std::vector<uint8_t>& data, std::string* err) {
    if (data.size() < 4 + 52) {
        set_err(err, "PLAN section too small");
        return false;
    }
    if (std::memcmp(data.data(), "EXEP", 4) != 0) {
        set_err(err, "PLAN section has no EXEP magic");
        return false;
    }
    const uint8_t* p = data.data() + 4;
    version = read_u32(p + 0);
    mode = read_u32(p + 4);
    segment_count = read_u32(p + 8);
    node_count = read_u32(p + 12);
    npu_segment_count = read_u32(p + 16);
    total_flops = read_u64(p + 20);
    npu_status = static_cast<uint16_t>(p[28] | (p[29] << 8));
    char target_buf[23] = {};
    std::memcpy(target_buf, p + 30, 22);
    target = target_buf;
    if (version != 1) {
        set_err(err, "unsupported PLAN version " + std::to_string(version));
        return false;
    }
    const size_t need = 4 + 52 + static_cast<size_t>(segment_count) * 32u;
    if (data.size() < need) {
        set_err(err, "PLAN section truncates its segment table");
        return false;
    }
    segments.clear();
    segments.reserve(segment_count);
    const uint8_t* q = p + 52;
    for (uint32_t i = 0; i < segment_count; ++i, q += 32) {
        ExecSegment seg;
        seg.id = read_u32(q + 0);
        seg.backend = read_u32(q + 4);
        seg.node_start = read_u32(q + 8);
        seg.node_count = read_u32(q + 12);
        seg.layer = static_cast<int32_t>(read_u32(q + 16));
        seg.flops = read_u64(q + 24);
        if (seg.node_start + seg.node_count > node_count) {
            set_err(err, "PLAN segment " + std::to_string(seg.id) + " exceeds the node count");
            return false;
        }
        segments.push_back(seg);
    }
    (void)backend_name;
    return true;
}

bool ExyllmPackage::open(const std::string& path, ExyllmPackage& out, std::string* err) {
    out = ExyllmPackage{};
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        set_err(err, "cannot open " + path);
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff end = ifs.tellg();
    if (end < static_cast<std::streamoff>(EXYLLM_V4_HEADER_SIZE + EXYLLM_V4_DIGEST_SIZE)) {
        set_err(err, "file is too small to be an .exyllm v4 container");
        return false;
    }
    out.file_size = static_cast<uint64_t>(end);
    ifs.seekg(0, std::ios::beg);
    uint8_t header[EXYLLM_V4_HEADER_SIZE];
    if (!ifs.read(reinterpret_cast<char*>(header), sizeof(header))) {
        set_err(err, "failed to read v4 header");
        return false;
    }
    if (std::memcmp(header, "ELLM", 4) != 0) {
        set_err(err, "bad magic (expected ELLM)");
        return false;
    }
    const uint32_t version = read_u32(header + 4);
    if (version != EXYLLM_V4_VERSION) {
        set_err(err, "version " + std::to_string(version) + " is not the v4 container format");
        return false;
    }
    out.flags = read_u32(header + 8);
    const uint32_t manifest_len = read_u32(header + 12);
    const uint32_t section_count = read_u32(header + 16);
    out.payload_offset = read_u64(header + 20);
    if (manifest_len > 8u * 1024u * 1024u || section_count > 64u) {
        set_err(err, "unreasonable manifest/section count");
        return false;
    }
    const uint64_t table_end = EXYLLM_V4_HEADER_SIZE + manifest_len +
                               static_cast<uint64_t>(section_count) * EXYLLM_V4_SECTION_ENTRY;
    if (out.payload_offset < table_end || out.payload_offset + EXYLLM_V4_DIGEST_SIZE > out.file_size) {
        set_err(err, "invalid payload offset / truncated container");
        return false;
    }
    out.manifest_json.resize(manifest_len);
    if (manifest_len > 0 && !ifs.read(&out.manifest_json[0], static_cast<std::streamsize>(manifest_len))) {
        set_err(err, "failed to read manifest");
        return false;
    }
    out.sections.reserve(section_count);
    for (uint32_t i = 0; i < section_count; ++i) {
        uint8_t raw[EXYLLM_V4_SECTION_ENTRY];
        if (!ifs.read(reinterpret_cast<char*>(raw), sizeof(raw))) {
            set_err(err, "truncated section table");
            return false;
        }
        ExyllmSection s;
        char name[17] = {};
        std::memcpy(name, raw, 16);
        s.name = name;
        s.offset = read_u64(raw + 16);
        s.length = read_u64(raw + 24);
        s.crc32 = read_u32(raw + 32);
        if (s.offset < out.payload_offset || s.length > out.file_size ||
            s.offset + s.length > out.file_size - EXYLLM_V4_DIGEST_SIZE) {
            set_err(err, "section " + s.name + " is out of bounds");
            return false;
        }
        out.sections.push_back(s);
    }

    // Verify the trailing SHA-256 over everything before it.
    ifs.seekg(0, std::ios::beg);
    crypto::Sha256 hasher;
    uint64_t remaining = out.file_size - EXYLLM_V4_DIGEST_SIZE;
    std::vector<uint8_t> chunk(4u * 1024u * 1024u);
    while (remaining > 0) {
        const size_t take = static_cast<size_t>(
            remaining < chunk.size() ? remaining : chunk.size());
        if (!ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(take))) {
            set_err(err, "failed to read container body");
            return false;
        }
        hasher.update(chunk.data(), take);
        remaining -= take;
    }
    uint8_t digest[32];
    hasher.final(digest);
    ifs.seekg(static_cast<std::streamoff>(out.file_size - EXYLLM_V4_DIGEST_SIZE), std::ios::beg);
    uint8_t stored[32];
    if (!ifs.read(reinterpret_cast<char*>(stored), sizeof(stored))) {
        set_err(err, "failed to read container digest");
        return false;
    }
    if (std::memcmp(digest, stored, 32) != 0) {
        set_err(err, "SHA-256 mismatch: container is corrupt or was modified");
        return false;
    }
    out.digest_hex = crypto::to_hex(digest, 32);

    if (const ExyllmSection* plan_section = out.find("PLAN")) {
        std::vector<uint8_t> plan_bytes;
        if (!out.read_section(path, "PLAN", plan_bytes, err)) {
            return false;
        }
        if (!out.plan.parse(plan_bytes, err)) {
            return false;
        }
        (void)plan_section;
    }
    if (const ExyllmSection* tok = out.find("TOK")) {
        if (!out.read_section(path, tok->name, out.tokenizer_bytes, err)) {
            return false;
        }
        if (out.tokenizer_bytes.size() < 4 ||
            std::memcmp(out.tokenizer_bytes.data(), "ETOK", 4) != 0) {
            set_err(err, "embedded tokenizer has no ETOK magic");
            return false;
        }
    }
    // NPU payload sections are small by contract (<=256 MiB each, max 10).
    for (size_t i = 0; i < 10; ++i) {
        const std::string name = "NPU" + std::to_string(i);
        if (out.find(name) == nullptr) {
            continue;
        }
        std::vector<uint8_t> blob;
        if (!out.read_section(path, name, blob, err)) {
            return false;
        }
        out.npu_segments.push_back(std::move(blob));
    }
    out.valid = true;
    return true;
}

bool ExyllmPackage::read_section(const std::string& path, const std::string& name,
                                 std::vector<uint8_t>& out, std::string* err) const {
    const ExyllmSection* s = find(name);
    if (s == nullptr) {
        set_err(err, "section " + name + " not present");
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        set_err(err, "cannot open " + path);
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(s->offset), std::ios::beg);
    out.resize(static_cast<size_t>(s->length));
    if (s->length > 0 &&
        !ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(s->length))) {
        set_err(err, "failed to read section " + name);
        return false;
    }
    if (exyllm_crc32(out.data(), out.size()) != s->crc32) {
        set_err(err, "section " + name + " failed CRC32 verification");
        return false;
    }
    return true;
}

bool ExyllmPackage::open_core_stream(const std::string& path, std::vector<uint8_t>& out,
                                     std::string* err) const {
    return read_section(path, "CORE", out, err);
}

}  // namespace llm
}  // namespace exynova

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace exynova {
namespace crypto {

/// FIPS 180-4 SHA-256 over a contiguous buffer.
void sha256(const uint8_t* data, size_t size, uint8_t out[32]);

/// Streaming SHA-256 (used for large containers without loading them twice).
class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t size);
    void final(uint8_t out[32]);

private:
    uint32_t state_[8];
    uint64_t bit_count_;
    uint8_t buffer_[64];
    size_t buffer_len_;
    void compress(const uint8_t block[64]);
};

std::string to_hex(const uint8_t* data, size_t size);
std::string sha256_hex(const uint8_t* data, size_t size);

}  // namespace crypto
}  // namespace exynova

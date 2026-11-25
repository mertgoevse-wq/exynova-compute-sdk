// cpu_ref_test.cpp
// Unit tests for exynova::runtime::cpu_ref::compute<T>.
// Runs on host without any GPU/NPU — pure CPU verification.
//
// Build: cmake --build build-host --target test_cpu_ref
// Run:   .\build-host\Release\test_cpu_ref.exe

#include "exynova/cpu_ref.h"

#include <cmath>
#include <cstdio>
#include <vector>

static constexpr float EPSILON = 1e-5f;

static int g_tests_run  = 0;
static int g_tests_pass = 0;
static int g_tests_fail = 0;

static void assert_near(float a, float b, const char* expr,
                        const char* file, int line) {
    ++g_tests_run;
    if (std::fabs(a - b) <= EPSILON) {
        ++g_tests_pass;
    } else {
        ++g_tests_fail;
        fprintf(stderr, "FAIL: %s\n  got=%.6f expected=%.6f\n",
                expr, a, b);
        fprintf(stderr, "  at %s:%d\n", file, line);
    }
}
#define ASSERT_NEAR(a, b) assert_near((a), (b), #a " ≈ " #b, __FILE__, __LINE__)

// ---- helpers ----------------------------------------------------------------

static void seed_seq(std::vector<float>& v, size_t n) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<float>(i);
}

// ---- tests ------------------------------------------------------------------

void test_add_identity() {
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = {0.0f, 0.0f, 0.0f};
    std::vector<float> out(3);
    exynova::runtime::cpu_ref::compute<
        exynova::runtime::cpu_ref::OpAdd>(a.data(), b.data(), out.data(), 3);
    ASSERT_NEAR(out[0], 1.0f);
    ASSERT_NEAR(out[1], 2.0f);
    ASSERT_NEAR(out[2], 3.0f);
}

void test_mul_by_one() {
    std::vector<float> a = {2.0f, 5.0f, 7.0f};
    std::vector<float> b = {1.0f, 1.0f, 1.0f};
    std::vector<float> out(3);
    exynova::runtime::cpu_ref::compute<
        exynova::runtime::cpu_ref::OpMul>(a.data(), b.data(), out.data(), 3);
    ASSERT_NEAR(out[0], 2.0f);
    ASSERT_NEAR(out[1], 5.0f);
    ASSERT_NEAR(out[2], 7.0f);
}

void test_dotprod_known() {
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = {4.0f, 5.0f, 6.0f};
    // 1*4 + 2*5 + 3*6 = 32
    float out = 0.0f;
    exynova::runtime::cpu_ref::compute<
        exynova::runtime::cpu_ref::OpDotProd>(a.data(), b.data(), &out, 3);
    ASSERT_NEAR(out, 32.0f);
}

void test_add_large_vector() {
    const size_t N = 1024;
    std::vector<float> a(N), b(N), out(N);
    seed_seq(a, N);
    seed_seq(b, N);
    exynova::runtime::cpu_ref::compute<
        exynova::runtime::cpu_ref::OpAdd>(a.data(), b.data(), out.data(), N);
    for (size_t i = 0; i < N; ++i)
        ASSERT_NEAR(out[i], static_cast<float>(i) * 2.0f);
}

void test_empty_input() {
    float dummy = 0.0f;
    exynova::runtime::cpu_ref::compute<
        exynova::runtime::cpu_ref::OpMul>(&dummy, &dummy, &dummy, 0);
    // No assertion needed — just must not crash
    ++g_tests_run; ++g_tests_pass;
}

// ---- main -------------------------------------------------------------------

int main() {
    printf("=== ExyNova CPU Ref Backend Tests ===\n\n");

    test_add_identity();
    test_mul_by_one();
    test_dotprod_known();
    test_add_large_vector();
    test_empty_input();

    printf("\n--- Results ---\n");
    printf("Passed: %d\n", g_tests_pass);
    printf("Failed: %d\n", g_tests_fail);
    printf("Total:  %d\n", g_tests_run);

    return g_tests_fail > 0 ? 1 : 0;
}

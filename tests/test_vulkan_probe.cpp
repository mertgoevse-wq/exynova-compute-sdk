// vulkan_probe_test.cpp
// Unit tests for exynova::gpu probe.
// Runs on host (Windows/Linux) without a Vulkan GPU — validates data structures.
//
// Build: cmake --build build --target test_vulkan_probe
// Run:   .\build\tests\test_vulkan_probe.exe

#include "exynova/gpu_probe.h"

#include <cstdio>
#include <string>

// -----------------------------------------------------------------------------
// Test runner
// -----------------------------------------------------------------------------
static int g_tests_run  = 0;
static int g_tests_pass = 0;
static int g_tests_fail = 0;

static void assert_eq(bool cond, const char* expr, const char* file, int line) {
    ++g_tests_run;
    if (cond) { ++g_tests_pass; }
    else {
        ++g_tests_fail;
        fprintf(stderr, "FAIL: %s\n  at %s:%d\n", expr, file, line);
    }
}

#define ASSERT_EQ(a, b)  assert_eq((a) == (b), #a " == " #b, __FILE__, __LINE__)
#define ASSERT_NE(a, b)  assert_eq((a) != (b), #a " != " #b, __FILE__, __LINE__)
#define ASSERT_GE(a, b)  assert_eq((a) >= (b), #a " >= " #b, __FILE__, __LINE__)
#define ASSERT_TRUE(x)   assert_eq(!!(x), #x, __FILE__, __LINE__)
#define ASSERT_FALSE(x)  assert_eq(!(x), "!" #x, __FILE__, __LINE__)

// -----------------------------------------------------------------------------
// Tests for ProbeResult status enum values
// -----------------------------------------------------------------------------

void test_status_success_is_zero() {
    using S = exynova::gpu::ProbeResult::Status;
    ASSERT_EQ(static_cast<int>(S::SUCCESS),           0);
    ASSERT_EQ(static_cast<int>(S::NO_DEVICE),         -1);
    ASSERT_EQ(static_cast<int>(S::VERSION_TOO_LOW),   -2);
    ASSERT_EQ(static_cast<int>(S::NO_COMPUTE_QUEUE),  -3);
    ASSERT_EQ(static_cast<int>(S::MISSING_FLOAT16),   -4);
    ASSERT_EQ(static_cast<int>(S::GENERIC_ERROR),     -5);
}

// -----------------------------------------------------------------------------
// Tests for default-constructed ProbeResult
// -----------------------------------------------------------------------------

void test_probe_result_default_construction() {
    exynova::gpu::ProbeResult r;
    ASSERT_EQ(static_cast<int>(r.status), static_cast<int>(exynova::gpu::ProbeResult::Status::GENERIC_ERROR));
    ASSERT_TRUE(r.error_msg.empty());
    ASSERT_TRUE(r.caps.queue_families.empty());
    ASSERT_TRUE(r.caps.extensions.empty());
    ASSERT_FALSE(r.caps.has_compute_queue);
    ASSERT_FALSE(r.caps.supports_float16_int8);
    ASSERT_FALSE(r.caps.supports_shader_core_props);
}

// -----------------------------------------------------------------------------
// Tests for PhysicalDeviceCaps field defaults
// -----------------------------------------------------------------------------

void test_physical_device_caps_defaults() {
    exynova::gpu::PhysicalDeviceCaps c;
    ASSERT_TRUE(c.device_name.empty());
    ASSERT_TRUE(c.driver_version.empty());
    ASSERT_EQ(c.api_version, 0u);
    ASSERT_EQ(c.vendor_id, 0u);
    ASSERT_EQ(c.device_id, 0u);
    ASSERT_EQ(c.pipeline_cache_uuid[0], 0u);
    ASSERT_TRUE(c.queue_families.empty());
    ASSERT_TRUE(c.extensions.empty());
}

// -----------------------------------------------------------------------------
// Tests for QueueFamilyInfo field defaults
// -----------------------------------------------------------------------------

void test_queue_family_info_defaults() {
    exynova::gpu::QueueFamilyInfo q;
    ASSERT_EQ(q.index, 0u);
    ASSERT_EQ(q.queue_count, 0u);
    ASSERT_EQ(q.queue_time, 0.0f);
    ASSERT_FALSE(q.graphics);
    ASSERT_FALSE(q.compute);
    ASSERT_FALSE(q.transfer);
    ASSERT_FALSE(q.sparse_binding);
}

// -----------------------------------------------------------------------------
// Tests for ExtensionDesc field defaults
// -----------------------------------------------------------------------------

void test_extension_desc_defaults() {
    exynova::gpu::ExtensionDesc e;
    ASSERT_TRUE(e.name.empty());
    ASSERT_EQ(e.spec_version, 0u);
}

// -----------------------------------------------------------------------------
// Integration-style: manually populated ProbeResult serialisation readiness
// -----------------------------------------------------------------------------

void test_probe_result_with_mock_data() {
    exynova::gpu::ProbeResult r;
    r.status                           = exynova::gpu::ProbeResult::Status::SUCCESS;
    r.caps.device_name                 = "Samsung Xclipse 540";
    r.caps.driver_version              = "25.6.3";
    r.caps.api_version                 = VK_MAKE_VERSION(1, 3, 0);
    r.caps.vendor_id                   = 0x10DE;
    r.caps.device_id                   = 0x1234;
    r.caps.has_compute_queue           = true;
    r.caps.supports_float16_int8       = true;
    r.caps.supports_shader_core_props  = true;

    exynova::gpu::QueueFamilyInfo qf;
    qf.index       = 2;
    qf.queue_count = 1;
    qf.compute     = true;
    qf.graphics    = false;
    r.caps.queue_families.push_back(qf);

    exynova::gpu::ExtensionDesc ext;
    ext.name      = "VK_KHR_shader_float16_int8";
    ext.spec_version = 1;
    r.caps.extensions.push_back(ext);

    ASSERT_EQ(static_cast<int>(r.status), static_cast<int>(exynova::gpu::ProbeResult::Status::SUCCESS));
    ASSERT_EQ(r.caps.device_name, "Samsung Xclipse 540");
    ASSERT_EQ(r.caps.api_version, VK_MAKE_VERSION(1, 3, 0));
    ASSERT_EQ(r.caps.vendor_id, 0x10DE);
    ASSERT_EQ(r.caps.queue_families.size(), 1u);
    ASSERT_TRUE(r.caps.queue_families[0].compute);
    ASSERT_EQ(r.caps.extensions.size(), 1u);
    ASSERT_EQ(r.caps.extensions[0].name, "VK_KHR_shader_float16_int8");
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main() {
    printf("=== ExyNova GPU Probe Tests ===\n\n");

    test_status_success_is_zero();
    test_probe_result_default_construction();
    test_physical_device_caps_defaults();
    test_queue_family_info_defaults();
    test_extension_desc_defaults();
    test_probe_result_with_mock_data();

    printf("\n--- Results ---\n");
    printf("Passed: %d\n", g_tests_pass);
    printf("Failed: %d\n", g_tests_fail);
    printf("Total:  %d\n", g_tests_run);

    return g_tests_fail > 0 ? 1 : 0;
}

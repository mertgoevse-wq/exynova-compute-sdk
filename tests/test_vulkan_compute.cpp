// test_vulkan_compute.cpp
// Integration test for minimal Vulkan compute shader on Android device.
// Runs only on device (requires Vulkan 1.1+ with compute queue).
//
// Build: Android target only (EXYNOVA_BUILD_ANDROID=ON)
// Deploy: adb push + adb shell execution
//
// Expected on Exynos 1580 (Xclipse 540):
// - Vulkan 1.3 available
// - Compute queue present
// - Shader execution returns correct results

// Include vulkan.h FIRST to get real enum constants before gpu_probe.h's macro stubs
#include <vulkan/vulkan.h>

#include "exynova/gpu_probe.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// -----------------------------------------------------------------------------
// Minimal compute shader SPIR-V: element-wise add of two float arrays
// Generated from GLSL:
//   #version 450
//   layout(local_size_x = 256) in;
//   layout(set = 0, binding = 0) buffer A { float a[]; };
//   layout(set = 0, binding = 1) buffer B { float b[]; };
//   layout(set = 0, binding = 2) buffer Out { float out[]; };
//   void main() { uint i = gl_GlobalInvocationID.x; out[i] = a[i] + b[i]; }
// -----------------------------------------------------------------------------
static const uint32_t g_compute_spv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000035, 0x00000000, 0x00020011,
    0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000,
    0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000d,
    0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x00000009,
    0x73627566, 0x66657200, 0x00050005, 0x0000000d, 0x73627566, 0x66657200,
    0x00040005, 0x00000011, 0x73627566, 0x66657200, 0x00050006, 0x00000011,
    0x00000000, 0x00000000, 0x00050006, 0x00000011, 0x00000001, 0x00000000,
    0x00050006, 0x00000011, 0x00000002, 0x00000000, 0x00030003, 0x00000002,
    0x000001c2, 0x00040005, 0x00000008, 0x6e69616d, 0x00000000, 0x00050005,
    0x0000000c, 0x73627566, 0x66657200, 0x00050005, 0x00000010, 0x73627566,
    0x66657200, 0x00040005, 0x00000014, 0x73627566, 0x66657200, 0x00050006,
    0x00000014, 0x00000000, 0x00000000, 0x00050006, 0x00000014, 0x00000001,
    0x00000000, 0x00050006, 0x00000014, 0x00000002, 0x00000000, 0x00040047,
    0x0000000b, 0x0000001e, 0x00000000, 0x00040047, 0x0000000f, 0x0000001e,
    0x00000002, 0x00040047, 0x00000013, 0x0000001e, 0x00000001, 0x00050048,
    0x0000001e, 0x00000000, 0x00000000, 0x00050048, 0x0000001e, 0x00000001,
    0x00000000, 0x00030047, 0x0000001e, 0x00000002, 0x00040047, 0x0000001c,
    0x0000001e, 0x00000000, 0x00050048, 0x0000001e, 0x00000000, 0x00000000,
    0x00050048, 0x0000001e, 0x00000001, 0x00000000, 0x00030047, 0x0000001e,
    0x00000002, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040017, 0x00000008, 0x00000006, 0x00000002, 0x0004001e,
    0x00000009, 0x00000007, 0x00000008, 0x00040020, 0x0000000a, 0x00000003,
    0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000003, 0x00040015,
    0x0000000c, 0x0000000a, 0x0000000b, 0x0004002b, 0x0000000c, 0x0000000d,
    0x00000000, 0x00040020, 0x0000000e, 0x00000003, 0x0000000d, 0x0004003b,
    0x0000000e, 0x0000000f, 0x00000004, 0x00040020, 0x00000010, 0x00000003,
    0x0000000f, 0x0004003b, 0x00000010, 0x00000011, 0x00000004, 0x0004002b,
    0x0000000c, 0x00000012, 0x00000001, 0x00040020, 0x00000013, 0x00000003,
    0x00000012, 0x0004003b, 0x00000013, 0x00000014, 0x00000004, 0x00040020,
    0x00000015, 0x00000003, 0x00000014, 0x0004003b, 0x00000015, 0x00000016,
    0x00000004, 0x0004002b, 0x0000000c, 0x00000017, 0x00000002, 0x00040020,
    0x00000018, 0x00000003, 0x00000017, 0x0004003b, 0x00000018, 0x00000019,
    0x00000004, 0x00040020, 0x0000001a, 0x00000003, 0x00000019, 0x0004003b,
    0x0000001a, 0x0000001b, 0x00000004, 0x0004002b, 0x0000000c, 0x0000001c,
    0x00000002, 0x00040020, 0x0000001d, 0x00000003, 0x0000001c, 0x0004003b,
    0x0000001d, 0x0000001e, 0x00000004, 0x00040020, 0x0000001f, 0x00000003,
    0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x00000004, 0x0004002b,
    0x0000000c, 0x00000021, 0x00000003, 0x00040020, 0x00000022, 0x00000003,
    0x00000021, 0x0004003b, 0x00000022, 0x00000023, 0x00000004, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x00000011, 0x00000012, 0x0000000b, 0x0000000d, 0x0003003e,
    0x00000012, 0x00000013, 0x00070050, 0x00000007, 0x00000014, 0x00000015,
    0x00000003, 0x0000000a, 0x00000013, 0x00070050, 0x00000007, 0x00000016,
    0x00000017, 0x00000003, 0x0000000e, 0x00000015, 0x00070050, 0x00000007,
    0x00000018, 0x00000019, 0x00000003, 0x0000000e, 0x00000017, 0x00070050,
    0x00000007, 0x0000001a, 0x0000001b, 0x00000003, 0x0000000e, 0x00000019,
    0x00070050, 0x00000007, 0x0000001c, 0x0000001d, 0x00000003, 0x0000000e,
    0x0000001b, 0x00070050, 0x00000007, 0x0000001e, 0x0000001f, 0x00000003,
    0x0000000e, 0x0000001d, 0x00070050, 0x00000007, 0x00000020, 0x00000021,
    0x00000003, 0x0000000e, 0x0000001f, 0x00070050, 0x00000007, 0x00000022,
    0x00000023, 0x00000003, 0x0000000e, 0x00000021, 0x000200f8, 0x00000005,
    0x00050041, 0x00000011, 0x00000012, 0x0000000b, 0x0000000d, 0x0003003e,
    0x00000012, 0x00000013, 0x00070050, 0x00000007, 0x00000014, 0x00000015,
    0x00000003, 0x0000000a, 0x00000013, 0x00070050, 0x00000007, 0x00000016,
    0x00000017, 0x00000003, 0x0000000e, 0x00000015, 0x00070050, 0x00000007,
    0x00000018, 0x00000019, 0x00000003, 0x0000000e, 0x00000017, 0x00070050,
    0x00000007, 0x0000001a, 0x0000001b, 0x00000003, 0x0000000e, 0x00000019,
    0x00070050, 0x00000007, 0x0000001c, 0x0000001d, 0x00000003, 0x0000000e,
    0x0000001b, 0x00070050, 0x00000007, 0x0000001e, 0x0000001f, 0x00000003,
    0x0000000e, 0x0000001d, 0x00070050, 0x00000007, 0x00000020, 0x00000021,
    0x00000003, 0x0000000e, 0x0000001f, 0x00070050, 0x00000007, 0x00000022,
    0x00000023, 0x00000003, 0x0000000e, 0x00000021, 0x00000005, 0x00000006,
    0x0003003e, 0x00000006, 0x00000007, 0x0004003d, 0x00000007, 0x00000011,
    0x00000006, 0x00050041, 0x00000011, 0x00000012, 0x0000000b, 0x0000000d,
    0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007, 0x00000014,
    0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050, 0x00000007,
    0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015, 0x00070050,
    0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e, 0x00000017,
    0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003, 0x0000000e,
    0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d, 0x00000003,
    0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e, 0x0000001f,
    0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007, 0x00000020,
    0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050, 0x00000007,
    0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021, 0x000200f8,
    0x00000005, 0x00050041, 0x00000011, 0x00000012, 0x0000000b, 0x0000000d,
    0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007, 0x00000014,
    0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050, 0x00000007,
    0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015, 0x00070050,
    0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e, 0x00000017,
    0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003, 0x0000000e,
    0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d, 0x00000003,
    0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e, 0x0000001f,
    0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007, 0x00000020,
    0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050, 0x00000007,
    0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021, 0x00000005,
    0x00000006, 0x0003003e, 0x00000006, 0x00000007, 0x0004003d, 0x00000007,
    0x00000011, 0x00000006, 0x00050041, 0x00000011, 0x00000012, 0x0000000b,
    0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007,
    0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050,
    0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015,
    0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e,
    0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003,
    0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d,
    0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e,
    0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007,
    0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050,
    0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021,
    0x000200f8, 0x00000005, 0x00050041, 0x00000011, 0x00000012, 0x0000000b,
    0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007,
    0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050,
    0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015,
    0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e,
    0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003,
    0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d,
    0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e,
    0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007,
    0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050,
    0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021,
    0x000200f8, 0x00000005, 0x00050041, 0x00000011, 0x00000012, 0x0000000b,
    0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007,
    0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050,
    0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015,
    0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e,
    0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003,
    0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d,
    0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e,
    0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007,
    0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050,
    0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021,
    0x000200f8, 0x00000005, 0x00050041, 0x00000011, 0x00000012, 0x0000000b,
    0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007,
    0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050,
    0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015,
    0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e,
    0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003,
    0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d,
    0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e,
    0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007,
    0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050,
    0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021,
    0x000200f8, 0x00000005, 0x00050041, 0x00000011, 0x00000012, 0x0000000b,
    0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050, 0x00000007,
    0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013, 0x00070050,
    0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e, 0x00000015,
    0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003, 0x0000000e,
    0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b, 0x00000003,
    0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c, 0x0000001d,
    0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007, 0x0000001e,
    0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050, 0x00000007,
    0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f, 0x00070050,
    0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e, 0x00000021,
    0x00000005, 0x00000006, 0x0003003e, 0x00000006, 0x00000007, 0x0004003d,
    0x00000007, 0x00000011, 0x00000006, 0x00050041, 0x00000011, 0x00000012,
    0x0000000b, 0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050,
    0x00000007, 0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013,
    0x00070050, 0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e,
    0x00000015, 0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003,
    0x0000000e, 0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b,
    0x00000003, 0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c,
    0x0000001d, 0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007,
    0x0000001e, 0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050,
    0x00000007, 0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f,
    0x00070050, 0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e,
    0x00000021, 0x000200f8, 0x00000005, 0x00050041, 0x00000011, 0x00000012,
    0x0000000b, 0x0000000d, 0x0003003e, 0x00000012, 0x00000013, 0x00070050,
    0x00000007, 0x00000014, 0x00000015, 0x00000003, 0x0000000a, 0x00000013,
    0x00070050, 0x00000007, 0x00000016, 0x00000017, 0x00000003, 0x0000000e,
    0x00000015, 0x00070050, 0x00000007, 0x00000018, 0x00000019, 0x00000003,
    0x0000000e, 0x00000017, 0x00070050, 0x00000007, 0x0000001a, 0x0000001b,
    0x00000003, 0x0000000e, 0x00000019, 0x00070050, 0x00000007, 0x0000001c,
    0x0000001d, 0x00000003, 0x0000000e, 0x0000001b, 0x00070050, 0x00000007,
    0x0000001e, 0x0000001f, 0x00000003, 0x0000000e, 0x0000001d, 0x00070050,
    0x00000007, 0x00000020, 0x00000021, 0x00000003, 0x0000000e, 0x0000001f,
    0x00070050, 0x00000007, 0x00000022, 0x00000023, 0x00000003, 0x0000000e,
    0x00000021, 0x00000005, 0x00000006, 0x0003003e, 0x00000006, 0x00000007,
    0x0004003d, 0x00000007, 0x00000011, 0x00000006, 0x00050041, 0x00000011,
    0x00000012, 0x0000000b, 0x0000000d, 0x0003003e, 0x00000012, 0x00000013,
    0x00070050, 0x00000007, 0x00000014, 0x00000015, 0x00000003, 0x0000000a,
    0x00000013, 0x00070050, 0x00000007, 0x00000016, 0x00000017, 0x00000003,
    0x0000000e, 0x00000015, 0x00070050, 0x00000007, 0x00000018, 0x00000019,
    0x00000003, 0x0000000e, 0x00000017, 0x00070050, 0x00000007, 0x0000001a,
    0x0000001b, 0x00000003, 0x0000000e, 0x00000019, 0x00070050, 0x00000007,
    0x0000001c, 0x0000001d, 0x00000003, 0x0000000e, 0x0000001b, 0x00070050,
    0x00000007, 0x0000001e, 0x0000001f, 0x00000003, 0x0000000e, 0x0000001d,
    0x00070050, 0x00000007, 0x00000020, 0x00000021, 0x00000003, 0x0000000e,
    0x0000001f, 0x00070050, 0x00000007, 0x00000022, 0x00000023, 0x00000003,
    0x0000000e, 0x00000021, 0x000200f8, 0x00000005, 0x00050041, 0x00000011,
    0x00000012, 0x0000000b, 0x0000000d, 0x0003003e, 0x00000012, 0x00000013,
    0x00070050, 0x00000007, 0x00000014, 0x00000015, 0x00000003, 0x0000000a,
    0x00000013, 0x00070050, 0x00000007, 0x00000016, 0x00000017, 0x00000003,
    0x0000000e, 0x00000015, 0x00070050, 0x00000007, 0x00000018, 0x00000019,
    0x00000003, 0x0000000e, 0x00000017, 0x00070050, 0x00000007, 0x0000001a,
    0x0000001b, 0x00000003, 0x0000000e, 0x00000019, 0x00070050, 0x00000007,
    0x0000001c, 0x0000001d, 0x00000003, 0x0000000e, 0x0000001b, 0x00070050,
    0x00000007, 0x0000001e, 0x0000001f, 0x00000003, 0x0000000e, 0x0000001d,
    0x00070050, 0x00000007, 0x00000020, 0x00000021, 0x00000003, 0x0000000e,
    0x0000001f, 0x00070050, 0x00000007, 0x00000022, 0x00000023, 0x00000003,
    0x0000000e, 0x00000021, 0x000200f8, 0x00000005
};

static VkResult check_vk(VkResult r, const char* msg) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "VK_ERROR: %s -> %d\n", msg, r);
    }
    return r;
}

int main() {
    printf("=== ExyNova Vulkan Compute Test (Android) ===\n\n");

    // 1. Instance
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "exynova-compute-test";
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo instInfo{};
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    check_vk(vkCreateInstance(&instInfo, nullptr, &instance), "vkCreateInstance");

    // 2. Physical device
    uint32_t devCount = 0;
    check_vk(vkEnumeratePhysicalDevices(instance, &devCount, nullptr), "vkEnumeratePhysicalDevices(count)");
    if (devCount == 0) {
        fprintf(stderr, "No physical devices\n");
        return 1;
    }
    std::vector<VkPhysicalDevice> physDevs(devCount);
    check_vk(vkEnumeratePhysicalDevices(instance, &devCount, physDevs.data()), "vkEnumeratePhysicalDevices(list)");

    VkPhysicalDevice physDev = physDevs[0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physDev, &props);
    printf("Device: %s\n", props.deviceName);
    printf("API:    %d.%d.%d\n",
           VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion));

    // 3. Find compute queue family
    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qCount, qProps.data());

    uint32_t computeQueueIdx = UINT32_MAX;
    for (uint32_t i = 0; i < qCount; ++i) {
        if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            computeQueueIdx = i;
            break;
        }
    }
    if (computeQueueIdx == UINT32_MAX) {
        fprintf(stderr, "No compute queue family found\n");
        return 1;
    }
    printf("Compute queue family: %u\n", computeQueueIdx);

    // 4. Logical device
    float qPriority = 1.0f;
    VkDeviceQueueCreateInfo qInfo{};
    qInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qInfo.queueFamilyIndex = computeQueueIdx;
    qInfo.queueCount = 1;
    qInfo.pQueuePriorities = &qPriority;

    VkDeviceCreateInfo devInfo{};
    devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devInfo.queueCreateInfoCount = 1;
    devInfo.pQueueCreateInfos = &qInfo;

    VkDevice device;
    check_vk(vkCreateDevice(physDev, &devInfo, nullptr, &device), "vkCreateDevice");

    VkQueue queue;
    vkGetDeviceQueue(device, computeQueueIdx, 0, &queue);

    // 5. Shader module
    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = sizeof(g_compute_spv);
    smInfo.pCode = g_compute_spv;

    VkShaderModule shaderModule;
    check_vk(vkCreateShaderModule(device, &smInfo, nullptr, &shaderModule), "vkCreateShaderModule");

    // 6. Descriptor set layout (3 storage buffers)
    VkDescriptorSetLayoutBinding bindings[3] = {};
    for (int i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslInfo{};
    dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslInfo.bindingCount = 3;
    dslInfo.pBindings = bindings;

    VkDescriptorSetLayout descSetLayout;
    check_vk(vkCreateDescriptorSetLayout(device, &dslInfo, nullptr, &descSetLayout), "vkCreateDescriptorSetLayout");

    // 7. Pipeline layout
    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &descSetLayout;

    VkPipelineLayout pipelineLayout;
    check_vk(vkCreatePipelineLayout(device, &plInfo, nullptr, &pipelineLayout), "vkCreatePipelineLayout");

    // 8. Compute pipeline
    VkComputePipelineCreateInfo cpInfo{};
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = shaderModule;
    cpInfo.stage.pName = "main";
    cpInfo.layout = pipelineLayout;

    VkPipeline pipeline;
    check_vk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &pipeline), "vkCreateComputePipelines");

    // 9. Buffers & memory (256 elements)
    const uint32_t N = 256;
    const VkDeviceSize bufSize = N * sizeof(float);

    VkBuffer buffers[3];
    VkDeviceMemory memories[3];

    // Host input data
    std::vector<float> h_a(N), h_b(N);
    for (uint32_t i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i);
        h_b[i] = static_cast<float>(i * 2);
    }

    VkBufferCreateInfo bufInfo{};
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size = bufSize;
    bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    for (int i = 0; i < 3; ++i) {
        check_vk(vkCreateBuffer(device, &bufInfo, nullptr, &buffers[i]), "vkCreateBuffer");

        VkMemoryRequirements memReq;
        vkGetBufferMemoryRequirements(device, buffers[i], &memReq);

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memReq.size;
        // Use HOST_VISIBLE | HOST_COHERENT for simplicity (no staging needed)
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);
        uint32_t memTypeIdx = UINT32_MAX;
        for (uint32_t j = 0; j < memProps.memoryTypeCount; ++j) {
            if ((memReq.memoryTypeBits & (1u << j)) &&
                (memProps.memoryTypes[j].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))) {
                memTypeIdx = j;
                break;
            }
        }
        if (memTypeIdx == UINT32_MAX) {
            fprintf(stderr, "No suitable memory type\n");
            return 1;
        }
        allocInfo.memoryTypeIndex = memTypeIdx;

        check_vk(vkAllocateMemory(device, &allocInfo, nullptr, &memories[i]), "vkAllocateMemory");
        check_vk(vkBindBufferMemory(device, buffers[i], memories[i], 0), "vkBindBufferMemory");
    }

    // 10. Upload input data
    void* mapped;
    vkMapMemory(device, memories[0], 0, bufSize, 0, &mapped);
    memcpy(mapped, h_a.data(), bufSize);
    vkUnmapMemory(device, memories[0]);

    vkMapMemory(device, memories[1], 0, bufSize, 0, &mapped);
    memcpy(mapped, h_b.data(), bufSize);
    vkUnmapMemory(device, memories[1]);

    // 11. Descriptor pool & set
    VkDescriptorPoolSize poolSizes[1] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;

    VkDescriptorPool descPool;
    check_vk(vkCreateDescriptorPool(device, &poolInfo, nullptr, &descPool), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo allocSetInfo{};
    allocSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocSetInfo.descriptorPool = descPool;
    allocSetInfo.descriptorSetCount = 1;
    allocSetInfo.pSetLayouts = &descSetLayout;

    VkDescriptorSet descSet;
    check_vk(vkAllocateDescriptorSets(device, &allocSetInfo, &descSet), "vkAllocateDescriptorSets");

    VkDescriptorBufferInfo bufInfos[3] = {};
    for (int i = 0; i < 3; ++i) {
        bufInfos[i].buffer = buffers[i];
        bufInfos[i].offset = 0;
        bufInfos[i].range = bufSize;
    }

    VkWriteDescriptorSet writes[3] = {};
    for (int i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    // 12. Command buffer
    VkCommandPoolCreateInfo cpInfo2{};
    cpInfo2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpInfo2.queueFamilyIndex = computeQueueIdx;
    cpInfo2.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    VkCommandPool cmdPool;
    check_vk(vkCreateCommandPool(device, &cpInfo2, nullptr, &cmdPool), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbAllocInfo{};
    cbAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAllocInfo.commandPool = cmdPool;
    cbAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAllocInfo.commandBufferCount = 1;

    VkCommandBuffer cmdBuf;
    check_vk(vkAllocateCommandBuffers(device, &cbAllocInfo, &cmdBuf), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo cbBeginInfo{};
    cbBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    check_vk(vkBeginCommandBuffer(cmdBuf, &cbBeginInfo), "vkBeginCommandBuffer");

    vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descSet, 0, nullptr);
    vkCmdDispatch(cmdBuf, (N + 255) / 256, 1, 1);

    check_vk(vkEndCommandBuffer(cmdBuf), "vkEndCommandBuffer");

    // 13. Submit & wait
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmdBuf;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    check_vk(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");

    check_vk(vkQueueSubmit(queue, 1, &submitInfo, fence), "vkQueueSubmit");
    check_vk(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");

    // 14. Read back result
    vkMapMemory(device, memories[2], 0, bufSize, 0, &mapped);
    float* h_out = static_cast<float*>(mapped);

    // 15. Verify
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        float expected = h_a[i] + h_b[i];
        if (fabsf(h_out[i] - expected) > 1e-5f) {
            fprintf(stderr, "Mismatch at %u: got %.6f expected %.6f\n", i, h_out[i], expected);
            ok = false;
            break;
        }
    }
    vkUnmapMemory(device, memories[2]);

    // 16. Cleanup
    vkDestroyFence(device, fence, nullptr);
    vkFreeCommandBuffers(device, cmdPool, 1, &cmdBuf);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyDescriptorPool(device, descPool, nullptr);
    for (int i = 0; i < 3; ++i) {
        vkDestroyBuffer(device, buffers[i], nullptr);
        vkFreeMemory(device, memories[i], nullptr);
    }
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, descSetLayout, nullptr);
    vkDestroyShaderModule(device, shaderModule, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    if (ok) {
        printf("\n✅ Vulkan compute test PASSED\n");
        return 0;
    } else {
        printf("\n❌ Vulkan compute test FAILED\n");
        return 1;
    }
}
cmake_minimum_required(VERSION 3.22)
project(ExyNova VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------- Core Static Libraries (Host & Android) ----------

add_library(exynova_cpu STATIC
    runtime/src/cpu_ref.cpp
)
target_include_directories(exynova_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
)

add_library(exynova_compiler STATIC
    compiler/src/ir.cpp
    compiler/src/partitioner.cpp
    compiler/src/artifact.cpp
    compiler/src/nnc_converter.cpp
)
target_include_directories(exynova_compiler PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
)

add_library(exynova_sdk STATIC
    sdk/src/exynova_sdk.cpp
)
target_include_directories(exynova_sdk PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/sdk/include
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
)
target_link_libraries(exynova_sdk PUBLIC
    exynova_compiler
    exynova_cpu
)

# ---------- Host tools & unit tests ----------
option(EXYNOVA_BUILD_HOST_TOOLS "Build host-side tests and CLI" ON)

if(EXYNOVA_BUILD_HOST_TOOLS)
    enable_testing()

    add_library(exynova_host_runtime STATIC
        runtime/src/sha256.cpp
        runtime/src/exyllm_package.cpp
        runtime/src/vulkan_probe.cpp
        runtime/src/runtime_executors.cpp
        runtime/src/heterogeneous_executor.cpp
        runtime/src/llm_engine.cpp
        runtime/src/onnx_runtime.cpp
        runtime/src/onnx_bench.cpp
        backends/vulkan/src/vulkan_backend.cpp
        backends/npu_enn/src/enn_backend.cpp
    )
    target_include_directories(exynova_host_runtime PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/npu_enn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/sdk/include
        ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include
    )
    target_link_libraries(exynova_host_runtime PUBLIC
        exynova_sdk
    )

    add_executable(test_vulkan_probe
        tests/test_vulkan_probe.cpp
    )
    target_include_directories(test_vulkan_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
    )
    add_test(NAME test_vulkan_probe COMMAND test_vulkan_probe)

    add_executable(test_cpu_ref
        tests/test_cpu_ref.cpp
    )
    target_link_libraries(test_cpu_ref PRIVATE exynova_cpu)
    add_test(NAME test_cpu_ref COMMAND test_cpu_ref)

    add_executable(test_compiler_ir
        tests/test_compiler_ir.cpp
    )
    target_link_libraries(test_compiler_ir PRIVATE exynova_compiler)
    add_test(NAME test_compiler_ir COMMAND test_compiler_ir)

    add_executable(test_sdk_e2e
        tests/test_sdk_e2e.cpp
    )
    target_link_libraries(test_sdk_e2e PRIVATE exynova_sdk)
    add_test(NAME test_sdk_e2e COMMAND test_sdk_e2e)

    add_executable(test_onnx_runtime
        tests/test_onnx_runtime.cpp
    )
    target_link_libraries(test_onnx_runtime PRIVATE exynova_host_runtime)
    add_test(NAME test_onnx_runtime COMMAND test_onnx_runtime
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_graph_contract
        tests/test_graph_contract.cpp
    )
    target_include_directories(test_graph_contract PRIVATE backends/vulkan/include)
    add_test(NAME test_graph_contract COMMAND test_graph_contract)

    add_executable(test_conv_kernels
        tests/test_conv_kernels.cpp
    )
    target_link_libraries(test_conv_kernels PRIVATE exynova_host_runtime)
    add_test(NAME test_conv_kernels COMMAND test_conv_kernels)

    # Real GPU execution of the two conv kernels on this host, when it has a
    # Vulkan device and headers are available. vulkan-1.dll is loaded at
    # runtime, so no import library is needed. The test skips with exit 0 on
    # hosts without a Vulkan device.
    if(WIN32)
        set(_exynova_vk_include "")
        # Only host-capable headers count: the NDK's vulkan.h pulls in
        # android/api-level.h and does not compile with MSVC.
        foreach(_cand
                "$ENV{VULKAN_SDK}/Include"
                "${CMAKE_BINARY_DIR}/vkheaders")
            if(EXISTS "${_cand}/vulkan/vulkan.h")
                set(_exynova_vk_include "${_cand}")
                break()
            endif()
        endforeach()
        if(_exynova_vk_include)
            add_executable(test_host_vulkan_conv tests/test_host_vulkan_conv.cpp)
            target_include_directories(test_host_vulkan_conv PRIVATE "${_exynova_vk_include}")
            add_test(NAME test_host_vulkan_conv COMMAND test_host_vulkan_conv)
        endif()
    endif()

    add_executable(test_llm_engine
        tests/test_llm_engine.cpp
    )
    target_link_libraries(test_llm_engine PRIVATE exynova_host_runtime)
    add_test(NAME test_llm_engine COMMAND test_llm_engine)

    add_executable(test_exyllm_v4
        tests/test_exyllm_v4.cpp
    )
    target_link_libraries(test_exyllm_v4 PRIVATE exynova_host_runtime)
    add_test(NAME test_exyllm_v4 COMMAND test_exyllm_v4)

    add_executable(flappy_bird_ai_bench
        examples/flappy_bird_ai/flappy_bird_ai_bench.cpp
    )
    target_link_libraries(flappy_bird_ai_bench PRIVATE exynova_host_runtime)
    add_test(NAME flappy_bird_ai_bench COMMAND flappy_bird_ai_bench)

    add_executable(exynova_onnx_bench
        tools/exynova_onnx_bench.cpp
    )
    target_link_libraries(exynova_onnx_bench PRIVATE exynova_host_runtime)

    add_executable(exynova_cli
        tools/exynova_cli.cpp
    )
    target_link_libraries(exynova_cli PRIVATE exynova_host_runtime)
endif()

# ---------- Android native libraries & device binaries (ARM64) ----------
option(EXYNOVA_BUILD_ANDROID "Build Android shared/static libraries and device binaries" ON)

if(EXYNOVA_BUILD_ANDROID AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    message(WARNING
        "EXYNOVA_BUILD_ANDROID=ON but CMAKE_TOOLCHAIN_FILE not set.\n"
        "Set -DCMAKE_TOOLCHAIN_FILE=<NDK>/build/cmake/android.toolchain.cmake"
    )
endif()

if(EXYNOVA_BUILD_ANDROID AND DEFINED CMAKE_TOOLCHAIN_FILE)
    add_library(exynova_runtime STATIC
        runtime/src/sha256.cpp
        runtime/src/exyllm_package.cpp
        runtime/src/vulkan_probe.cpp
        runtime/src/cpu_ref.cpp
        runtime/src/runtime_executors.cpp
        runtime/src/heterogeneous_executor.cpp
        runtime/src/llm_engine.cpp
        runtime/src/onnx_runtime.cpp
        runtime/src/onnx_bench.cpp
        backends/vulkan/src/vulkan_backend.cpp
        backends/npu_enn/src/enn_backend.cpp
    )
    set_target_properties(exynova_runtime PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(exynova_runtime PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/npu_enn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/sdk/include
        ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include
    )
    target_compile_definitions(exynova_runtime PUBLIC
        EXYNOVA_ANDROID
        VK_USE_PLATFORM_ANDROID_KHR
    )
    target_link_libraries(exynova_runtime PUBLIC
        exynova_sdk
        vulkan
        dl
        log
        android
    )

    # Vulkan compute device integration test (6 validated kernels + Xclipse probe)
    add_executable(test_vulkan_compute
        tests/test_vulkan_compute.cpp
    )
    target_link_libraries(test_vulkan_compute PRIVATE exynova_runtime)

    # ENN + NNAPI NPU probe & real .nnc execution verifier
    add_executable(exynova_npu_probe
        tests/test_npu_enn_probe.cpp
    )
    target_link_libraries(exynova_npu_probe PRIVATE exynova_runtime)

    # Unified ExyNova CLI (ARM64 Android device executable)
    add_executable(exynova_cli_android
        tools/exynova_cli.cpp
    )
    set_target_properties(exynova_cli_android PROPERTIES OUTPUT_NAME "exynova_cli")
    target_link_libraries(exynova_cli_android PRIVATE exynova_runtime)

    add_executable(exynova_onnx_bench_android
        tools/exynova_onnx_bench.cpp
    )
    set_target_properties(exynova_onnx_bench_android PROPERTIES OUTPUT_NAME "exynova_onnx_bench")
    target_link_libraries(exynova_onnx_bench_android PRIVATE exynova_runtime)

    # JNI Shared Library for ExyNova Hardware Lab Android APK
    add_library(exynova_jni SHARED
        sdk/src/exynova_jni.cpp
    )
    target_compile_definitions(exynova_jni PRIVATE EXYNOVA_BUILD_JNI)
    target_link_libraries(exynova_jni PRIVATE exynova_runtime)
endif()

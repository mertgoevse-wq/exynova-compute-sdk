cmake_minimum_required(VERSION 3.22)
project(ExyNova VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------- Host tools (runs on dev machine, no GPU needed) ----------
option(EXYNOVA_BUILD_HOST_TOOLS "Build host-side tests" ON)

if(EXYNOVA_BUILD_HOST_TOOLS)
    enable_testing()

    # ---- Vulkan probe tests --------------------------------------------------
    add_executable(test_vulkan_probe
        tests/test_vulkan_probe.cpp
    )
    target_include_directories(test_vulkan_probe PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/include
    )
    add_test(NAME test_vulkan_probe COMMAND test_vulkan_probe)

    # ---- CPU reference backend tests -----------------------------------------
    add_executable(test_cpu_ref
        runtime/src/cpu_ref.cpp
        tests/test_cpu_ref.cpp
    )
    target_include_directories(test_cpu_ref PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/include
    )
    add_test(NAME test_cpu_ref COMMAND test_cpu_ref)
endif()

# ---------- Android native library (ARM64 only) ----------
option(EXYNOVA_BUILD_ANDROID "Build Android shared/static libraries" ON)

if(EXYNOVA_BUILD_ANDROID AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    message(WARNING
        "EXYNOVA_BUILD_ANDROID=ON but CMAKE_TOOLCHAIN_FILE not set.\n"
        "Set it before configuring:\n"
        "  cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$env:ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake\n"
        "or export ANDROID_NDK_HOME first."
    )
endif()

if(EXYNOVA_BUILD_ANDROID AND DEFINED CMAKE_TOOLCHAIN_FILE)
    add_library(exynova_runtime STATIC
        runtime/src/vulkan_probe.cpp
        runtime/src/cpu_ref.cpp
    )
    set_target_properties(exynova_runtime PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(exynova_runtime PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
    )
    target_compile_definitions(exynova_runtime PRIVATE
        EXYNOVA_ANDROID
        VK_USE_PLATFORM_ANDROID_KHR
    )
    target_link_libraries(exynova_runtime PRIVATE
        vulkan
    )

    # ---- Minimal Vulkan compute test (device executable) -----------------------
    add_executable(test_vulkan_compute
        tests/test_vulkan_compute.cpp
    )
    target_include_directories(test_vulkan_compute PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
    )
    target_compile_definitions(test_vulkan_compute PRIVATE
        EXYNOVA_ANDROID
        VK_USE_PLATFORM_ANDROID_KHR
    )
    target_link_libraries(test_vulkan_compute PRIVATE
        vulkan
        log
        android
        c++_shared
    )
    # Required for Vulkan on Android: link against libandroid for ANativeWindow
    set_target_properties(test_vulkan_compute PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
        ANDROID_EXECUTABLE TRUE
    )
endif()

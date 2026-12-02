#ifdef EXYNOVA_ANDROID
#  undef VK_QUEUE_GRAPHICS_BIT
#  undef VK_QUEUE_COMPUTE_BIT
#  undef VK_QUEUE_TRANSFER_BIT
#  undef VK_QUEUE_SPARSE_BINDING_BIT
#  include <vulkan/vulkan.h>
#endif

#include "exynova/vulkan_backend.h"
#include "exynova/vulkan_graph_contract.h"

#ifdef EXYNOVA_ANDROID
#  include "../generated/shaders_spv.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace exynova {
namespace gpu {

namespace {

inline void set_error(std::string* err, const std::string& msg) {
    if (err) {
        *err = msg;
    }
}

}  // namespace

#ifndef EXYNOVA_ANDROID

struct VulkanComputeBackend::Impl {
    bool initialized = false;
    bool supports_subgroup_arithmetic = false;
    uint32_t q4_workgroup_mode = 0u;
    uint32_t active_q4_wg = 64u;
};

VulkanComputeBackend::VulkanComputeBackend() : impl_(std::make_unique<Impl>()) {}
VulkanComputeBackend::~VulkanComputeBackend() = default;

bool VulkanComputeBackend::initialize(std::string* err) {
    set_error(err, "VulkanComputeBackend is only supported on Android (EXYNOVA_ANDROID not defined)");
    return false;
}

void VulkanComputeBackend::shutdown() {
    if (impl_) {
        impl_->initialized = false;
    }
    caps_ = PhysicalDeviceCaps{};
}

void VulkanComputeBackend::clear_weight_cache() {
}

void VulkanComputeBackend::set_max_cache_bytes(uint64_t) {
}

uint64_t VulkanComputeBackend::max_cache_bytes() const {
    return 0;
}

uint64_t VulkanComputeBackend::cached_weight_bytes() const {
    return 0;
}

bool VulkanComputeBackend::is_initialized() const {
    return impl_ && impl_->initialized;
}

const PhysicalDeviceCaps& VulkanComputeBackend::device_caps() const {
    return caps_;
}

bool VulkanComputeBackend::supports_subgroup_arithmetic() const {
    return impl_ && impl_->supports_subgroup_arithmetic;
}

bool VulkanComputeBackend::add(const float*, const float*, float*, size_t, double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::mul(const float*, const float*, float*, size_t, double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::relu(const float*, float*, size_t, double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::silu(const float*, float*, size_t, double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::softmax(const float*, float*, uint32_t, uint32_t, double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matmul(const float*, const float*, float*, uint32_t, uint32_t, uint32_t, double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::rmsnorm(const float*, const float*, float*, uint32_t, uint32_t, float, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::rope(const float*, float*, uint32_t, uint32_t, uint32_t, float, double*, std::string* err, uint32_t) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q8_0(const int32_t*, const float*, const float*, float*, uint32_t, uint32_t, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q4_0(const uint32_t*, const float*, const float*, float*, uint32_t, uint32_t, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q4_0_scalar_ref(const uint32_t*, const float*, const float*, float*, uint32_t, uint32_t, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q4_0_tiled4(const uint32_t*, const float*, const float*, float*, uint32_t, uint32_t, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q4_0_tiled4_w128(const uint32_t*, const float*, const float*, float*, uint32_t, uint32_t, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

void VulkanComputeBackend::set_q4_workgroup_size(uint32_t wg) {
    if (!impl_) return;
    if (wg == 64u || wg == 128u) {
        impl_->q4_workgroup_mode = wg;
        impl_->active_q4_wg = wg;
    } else {
        impl_->q4_workgroup_mode = 0u;
        impl_->active_q4_wg = 64u;
    }
}

uint32_t VulkanComputeBackend::active_q4_workgroup_size() const {
    return impl_ ? impl_->active_q4_wg : 64u;
}

bool VulkanComputeBackend::autotune_q4_workgroup(uint32_t, uint32_t,
                                                 double* wave64_us, double* wave128_us,
                                                 std::string* err) {
    if (wave64_us) *wave64_us = 0.0;
    if (wave128_us) *wave128_us = 0.0;
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_f16(const uint32_t*, const float*, float*, uint32_t, uint32_t, double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q4_0_batch(const Q4_0BatchItem*, uint32_t, const float*, uint32_t,
                                             double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matmul_q4_0_batched(const uint32_t*, const float*,
                                               const float*, float*,
                                               uint32_t, uint32_t, uint32_t, uint32_t,
                                               std::string* err, double*, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::matvec_q8_0_batch(const Q8_0BatchItem*, uint32_t, const float*, uint32_t,
                                             double*, std::string* err, bool) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::conv2d_nchw(const float*, const float*, const float*, float*,
                                       uint32_t, uint32_t, uint32_t, uint32_t,
                                       uint32_t, uint32_t, uint32_t,
                                       uint32_t, uint32_t, uint32_t, uint32_t,
                                       double*, std::string* err) {
    set_error(err, "VulkanComputeBackend is not available on host");
    return false;
}

bool VulkanComputeBackend::graph_supported() { return false; }
void VulkanComputeBackend::graph_note_plan(const std::string&) {}
bool VulkanComputeBackend::graph_begin(std::string* err) {
    set_error(err, "VulkanComputeBackend is only supported on Android");
    return false;
}
bool VulkanComputeBackend::graph_conv(const float*, const float*, const float*, float*, uint32_t,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, uint32_t, uint32_t, std::string* err) {
    set_error(err, "VulkanComputeBackend is only supported on Android");
    return false;
}
bool VulkanComputeBackend::graph_conv_depthwise(const float*, const float*, const float*, float*,
                                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                std::string* err) {
    set_error(err, "VulkanComputeBackend is only supported on Android");
    return false;
}
bool VulkanComputeBackend::graph_relu(const float*, float*, size_t, std::string*) { return false; }
bool VulkanComputeBackend::graph_add(const float*, const float*, float*, size_t, std::string*) {
    return false;
}
bool VulkanComputeBackend::graph_softmax(const float*, float*, uint32_t, uint32_t, std::string*) {
    return false;
}
bool VulkanComputeBackend::graph_matmul(const float*, const float*, float*, uint32_t, uint32_t,
                                        uint32_t, bool, std::string*) {
    return false;
}
bool VulkanComputeBackend::graph_end(std::string*, const std::vector<const void*>*) {
    return false;
}

#else  // EXYNOVA_ANDROID

namespace {

enum class KernelId : uint32_t {
    Add = 0,
    Mul,
    Relu,
    Silu,
    Softmax,
    MatMul,
    RMSNorm,
    RoPE,
    MatVecQ8_0,
    MatVecQ4_0,
    MatVecQ4_0Tiled4,
    MatVecQ4_0Tiled4W128,
    MatMulQ4_0Batched,
    MatVecF16,
    Conv2D,
    Conv2DTiled,
    Conv2DDepthwise,
};

inline bool is_tiled4_kernel(KernelId id) {
    return id == KernelId::MatVecQ4_0Tiled4 || id == KernelId::MatVecQ4_0Tiled4W128;
}

struct KernelSpec {
    const char*     name;
    const uint32_t* code;
    size_t          code_bytes;
    uint32_t        num_buffers;
    uint32_t        push_const_bytes;
};

KernelSpec get_kernel_spec(KernelId id) {
    switch (id) {
        case KernelId::Add:
            return {"vec_add", spv::kShader_vec_add, sizeof(spv::kShader_vec_add), 3, sizeof(uint32_t)};
        case KernelId::Mul:
            return {"vec_mul", spv::kShader_vec_mul, sizeof(spv::kShader_vec_mul), 3, sizeof(uint32_t)};
        case KernelId::Relu:
            return {"relu", spv::kShader_relu, sizeof(spv::kShader_relu), 2, sizeof(uint32_t)};
        case KernelId::Silu:
            return {"silu", spv::kShader_silu, sizeof(spv::kShader_silu), 2, sizeof(uint32_t)};
        case KernelId::Softmax:
            return {"softmax", spv::kShader_softmax, sizeof(spv::kShader_softmax), 2, 2 * sizeof(uint32_t)};
        case KernelId::MatMul:
            return {"matmul_f32", spv::kShader_matmul_f32, sizeof(spv::kShader_matmul_f32), 3, 3 * sizeof(uint32_t)};
        case KernelId::RMSNorm:
            return {"rmsnorm", spv::kShader_rmsnorm, sizeof(spv::kShader_rmsnorm), 3, 2 * sizeof(uint32_t)};
        case KernelId::RoPE:
            return {"rope_f32", spv::kShader_rope_f32, sizeof(spv::kShader_rope_f32), 2, 5 * sizeof(uint32_t)};
        case KernelId::MatVecQ8_0:
            return {"matvec_q8_0", spv::kShader_matvec_q8_0, sizeof(spv::kShader_matvec_q8_0), 4, 2 * sizeof(uint32_t)};
        case KernelId::MatVecQ4_0:
            return {"matvec_q4_0", spv::kShader_matvec_q4_0, sizeof(spv::kShader_matvec_q4_0), 4, 2 * sizeof(uint32_t)};
        case KernelId::MatVecQ4_0Tiled4:
            return {"matvec_q4_0_tiled4", spv::kShader_matvec_q4_0_tiled4, sizeof(spv::kShader_matvec_q4_0_tiled4), 4, 2 * sizeof(uint32_t)};
        case KernelId::MatVecQ4_0Tiled4W128:
            return {"matvec_q4_0_tiled4_w128", spv::kShader_matvec_q4_0_tiled4_w128, sizeof(spv::kShader_matvec_q4_0_tiled4_w128), 4, 2 * sizeof(uint32_t)};
        case KernelId::MatMulQ4_0Batched:
            return {"matmul_q4_0_batched", spv::kShader_matmul_q4_0_batched, sizeof(spv::kShader_matmul_q4_0_batched), 4, 4 * sizeof(uint32_t)};
        case KernelId::MatVecF16:
            return {"matvec_f16", spv::kShader_matvec_f16, sizeof(spv::kShader_matvec_f16), 3, 2 * sizeof(uint32_t)};
        case KernelId::Conv2D:
            return {"conv2d_f32", spv::kShader_conv2d_f32, sizeof(spv::kShader_conv2d_f32), 4, 13 * sizeof(uint32_t)};
        case KernelId::Conv2DTiled:
            return {"conv2d_f32_tiled", spv::kShader_conv2d_f32_tiled, sizeof(spv::kShader_conv2d_f32_tiled), 4,
                    13 * sizeof(uint32_t)};
        case KernelId::Conv2DDepthwise:
            return {"conv2d_depthwise_f32", spv::kShader_conv2d_depthwise_f32, sizeof(spv::kShader_conv2d_depthwise_f32), 4,
                    13 * sizeof(uint32_t)};
    }
    return {nullptr, nullptr, 0, 0, 0};
}

struct KernelPipeline {
    VkShaderModule        shader_module   = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout      pipeline_layout = VK_NULL_HANDLE;
    VkPipeline            pipeline        = VK_NULL_HANDLE;
    uint32_t              num_buffers     = 0;
    uint32_t              push_const_bytes = 0;
    const char*           name            = nullptr;
};

struct GpuBuffer {
    VkBuffer       buffer   = VK_NULL_HANDLE;
    VkDeviceMemory memory   = VK_NULL_HANDLE;
    VkDeviceSize   size     = 0;
    bool           coherent = true;
    void*          mapped   = nullptr;
};

struct ScopeTimer {
    std::chrono::steady_clock::time_point start;
    double* sink;
    ~ScopeTimer() {
        if (sink) {
            *sink += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
        }
    }
};

struct BufferBinding {
    const void*  upload_data   = nullptr;
    void*        download_data = nullptr;
    VkDeviceSize size_bytes    = 0;
    bool         cache_upload  = false;
};

}  // namespace

struct VulkanComputeBackend::Impl {
    bool                             initialized          = false;
    VkInstance                       instance             = VK_NULL_HANDLE;
    VkPhysicalDevice                 phys_dev             = VK_NULL_HANDLE;
    VkDevice                         device               = VK_NULL_HANDLE;
    VkQueue                          queue                = VK_NULL_HANDLE;
    uint32_t                         compute_queue_family = UINT32_MAX;
    uint32_t                         timestamp_valid_bits = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkCommandPool                    cmd_pool             = VK_NULL_HANDLE;
    VkCommandBuffer                  cmd_buf              = VK_NULL_HANDLE;
    VkDescriptorPool                 desc_pool            = VK_NULL_HANDLE;
    // Separate pool for graph descriptor sets: the single-shot kernels reset
    // desc_pool, which would invalidate every cached graph set.
    VkDescriptorPool                 graph_desc_pool      = VK_NULL_HANDLE;
    VkFence                          fence                = VK_NULL_HANDLE;
    VkQueryPool                      query_pool           = VK_NULL_HANDLE;
    float                            timestamp_period_ns  = 0.0f;
    bool                             supports_subgroup_arithmetic = false;
    const KernelPipeline*            pipe_matvec_q4_0_tiled4 = nullptr;
    const KernelPipeline*            pipe_matvec_q4_0_tiled4_w128 = nullptr;
    uint32_t                         q4_workgroup_mode = 0u;
    uint32_t                         active_q4_wg = 64u;
    uint32_t                         autotuned_q4_wg = 64u;
    std::unordered_map<uint32_t, KernelPipeline> pipelines;
    std::unordered_map<const void*, GpuBuffer>   weight_cache;
    VkDeviceSize                                 cached_bytes = 0;
    VkDeviceSize                                 max_cache_bytes = 1408ULL * 1024ULL * 1024ULL;
    GpuBuffer                                    slot_buffers[12]{};

    void evict_cached_ptr(const void* ptr) {
        if (!ptr) return;
        auto it = weight_cache.find(ptr);
        if (it != weight_cache.end()) {
            cached_bytes -= it->second.size;
            if (device != VK_NULL_HANDLE) {
                destroy_buffer(it->second);
            }
            weight_cache.erase(it);
        }
    }

    void clear_weight_cache() {
        if (device != VK_NULL_HANDLE) {
            for (auto& kv : weight_cache) {
                destroy_buffer(kv.second);
            }
        }
        weight_cache.clear();
        cached_bytes = 0;
    }

    void destroy_all() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            clear_weight_cache();
            for (int i = 0; i < 12; ++i) {
                destroy_buffer(slot_buffers[i]);
            }
            for (auto& kv : pipelines) {
                KernelPipeline& kp = kv.second;
                if (kp.pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, kp.pipeline, nullptr);
                if (kp.pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, kp.pipeline_layout, nullptr);
                if (kp.desc_set_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, kp.desc_set_layout, nullptr);
                if (kp.shader_module != VK_NULL_HANDLE)
                    vkDestroyShaderModule(device, kp.shader_module, nullptr);
            }
            pipelines.clear();

            if (query_pool != VK_NULL_HANDLE) {
                vkDestroyQueryPool(device, query_pool, nullptr);
                query_pool = VK_NULL_HANDLE;
            }
            if (fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, fence, nullptr);
                fence = VK_NULL_HANDLE;
            }
            for (auto& spare : graph_spare) destroy_buffer(spare);
            graph_spare.clear();
            if (desc_pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, desc_pool, nullptr);
                desc_pool = VK_NULL_HANDLE;
            }
            if (graph_desc_pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, graph_desc_pool, nullptr);
                graph_desc_pool = VK_NULL_HANDLE;
            }
            if (cmd_pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, cmd_pool, nullptr);
                cmd_pool = VK_NULL_HANDLE;
                cmd_buf = VK_NULL_HANDLE;
            }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        phys_dev = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        compute_queue_family = UINT32_MAX;
        timestamp_valid_bits = 0;
        timestamp_period_ns = 0.0f;
        supports_subgroup_arithmetic = false;
        pipe_matvec_q4_0_tiled4 = nullptr;
        pipe_matvec_q4_0_tiled4_w128 = nullptr;
        active_q4_wg = (q4_workgroup_mode == 128u) ? 128u : 64u;
        autotuned_q4_wg = 64u;
        initialized = false;
    }

    uint32_t find_memory_type(uint32_t type_bits, bool* out_coherent) const {
        const VkMemoryPropertyFlags ideal =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) &&
                (mem_props.memoryTypes[i].propertyFlags & ideal) == ideal) {
                *out_coherent = true;
                return i;
            }
        }
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) &&
                (mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                *out_coherent = false;
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool create_buffer(VkDeviceSize size_bytes, GpuBuffer& out_buf, std::string* err) {
        out_buf = GpuBuffer{};
        out_buf.size = size_bytes;

        VkBufferCreateInfo buf_info{};
        buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_info.size = size_bytes;
        buf_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult res = vkCreateBuffer(device, &buf_info, nullptr, &out_buf.buffer);
        if (res != VK_SUCCESS) {
            set_error(err, "vkCreateBuffer failed: " + std::to_string(res));
            return false;
        }

        VkMemoryRequirements mem_req{};
        vkGetBufferMemoryRequirements(device, out_buf.buffer, &mem_req);

        uint32_t mem_type = find_memory_type(mem_req.memoryTypeBits, &out_buf.coherent);
        if (mem_type == UINT32_MAX) {
            vkDestroyBuffer(device, out_buf.buffer, nullptr);
            out_buf.buffer = VK_NULL_HANDLE;
            set_error(err, "No HOST_VISIBLE memory type found for storage buffer");
            return false;
        }

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.allocationSize = mem_req.size;
        alloc_info.memoryTypeIndex = mem_type;

        res = vkAllocateMemory(device, &alloc_info, nullptr, &out_buf.memory);
        if (res != VK_SUCCESS) {
            vkDestroyBuffer(device, out_buf.buffer, nullptr);
            out_buf.buffer = VK_NULL_HANDLE;
            set_error(err, "vkAllocateMemory failed: " + std::to_string(res));
            return false;
        }

        res = vkBindBufferMemory(device, out_buf.buffer, out_buf.memory, 0);
        if (res != VK_SUCCESS) {
            vkFreeMemory(device, out_buf.memory, nullptr);
            vkDestroyBuffer(device, out_buf.buffer, nullptr);
            out_buf.memory = VK_NULL_HANDLE;
            out_buf.buffer = VK_NULL_HANDLE;
            set_error(err, "vkBindBufferMemory failed: " + std::to_string(res));
            return false;
        }

        res = vkMapMemory(device, out_buf.memory, 0, VK_WHOLE_SIZE, 0, &out_buf.mapped);
        if (res != VK_SUCCESS || !out_buf.mapped) {
            vkFreeMemory(device, out_buf.memory, nullptr);
            vkDestroyBuffer(device, out_buf.buffer, nullptr);
            out_buf.memory = VK_NULL_HANDLE;
            out_buf.buffer = VK_NULL_HANDLE;
            out_buf.mapped = nullptr;
            set_error(err, "vkMapMemory (persistent) failed: " + std::to_string(res));
            return false;
        }

        return true;
    }

    void destroy_buffer(GpuBuffer& buf) {
        if (buf.mapped && buf.memory != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            vkUnmapMemory(device, buf.memory);
            buf.mapped = nullptr;
        }
        if (buf.buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, buf.buffer, nullptr);
            buf.buffer = VK_NULL_HANDLE;
        }
        if (buf.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, buf.memory, nullptr);
            buf.memory = VK_NULL_HANDLE;
        }
        buf.size = 0;
    }

    bool ensure_slot_buffer(uint32_t slot_idx, VkDeviceSize needed_bytes, std::string* err) {
        GpuBuffer& sb = slot_buffers[slot_idx];
        if (sb.buffer != VK_NULL_HANDLE && sb.size >= needed_bytes && sb.mapped != nullptr) {
            return true;
        }
        destroy_buffer(sb);
        const VkDeviceSize alloc_sz = (needed_bytes < 65536ULL) ? 65536ULL : needed_bytes;
        return create_buffer(alloc_sz, sb, err);
    }

    // ---- device-resident graph state -------------------------------------
    struct GraphEntry {
        GpuBuffer buf;
        VkDeviceSize bytes = 0;
        bool constant = false;
        bool written = false;
    };
    std::unordered_map<const void*, GraphEntry> graph_buffers;
    // Device buffers of the previous inference are reused instead of being
    // destroyed: a MobileNet graph needs ~100 activation buffers, and creating
    // plus freeing 100 host-visible allocations per inference dominated the
    // 161 ms GPU run (only 84 ms of it was actual submission). Sizes repeat
    // exactly between inferences, so a best-fit spare removes that cost.
    std::vector<GpuBuffer> graph_spare;
    std::string graph_plan_tag;
    bool graph_active = false;
    bool graph_need_barrier = false;
    // Trace-only counters for EXYNOVA_ONNX_TRACE. They feed one line and are
    // never read by a correctness or benchmark decision.
    struct GraphProfile {
        double submit_ms = 0.0;
        double record_ms = 0.0;
        double readback_ms = 0.0;
        double begin_ms = 0.0;
        uint32_t allocs = 0;
        uint32_t set_updates = 0;
        uint64_t upload_bytes = 0;
        void reset_timings() {
            submit_ms = 0.0;
            record_ms = 0.0;
            readback_ms = 0.0;
            allocs = 0;
            set_updates = 0;
            upload_bytes = 0;
        }
    } graph_profile;

    GpuBuffer take_spare(VkDeviceSize bytes) {
        size_t best = graph_spare.size();
        for (size_t i = 0; i < graph_spare.size(); ++i) {
            if (graph_spare[i].size >= bytes &&
                (best == graph_spare.size() || graph_spare[i].size < graph_spare[best].size)) {
                best = i;
            }
        }
        if (best == graph_spare.size()) return GpuBuffer{};
        GpuBuffer out = graph_spare[best];
        graph_spare.erase(graph_spare.begin() + static_cast<std::ptrdiff_t>(best));
        return out;
    }

    void keep_spare(GpuBuffer buf) {
        if (buf.buffer == VK_NULL_HANDLE) return;
        graph_spare.push_back(buf);
        // Bound the pool: a process that loads many different shapes must not
        // accumulate every activation buffer it has ever seen.
        if (graph_spare.size() > 512) {
            destroy_buffer(graph_spare.front());
            graph_spare.erase(graph_spare.begin());
        }
    }

    bool graph_ensure(const void* host, VkDeviceSize bytes, bool constant, std::string* err,
                      bool upload = true) {
        auto it = graph_buffers.find(host);
        if (it != graph_buffers.end() && it->second.bytes >= bytes) {
            GraphEntry& e = it->second;
            if (!constant && !e.written && upload) {
                graph_profile.upload_bytes += bytes;
                std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));
                if (!e.buf.coherent) {
                    VkMappedMemoryRange range{};
                    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                    range.memory = e.buf.memory;
                    range.offset = 0;
                    range.size = VK_WHOLE_SIZE;
                    vkFlushMappedMemoryRanges(device, 1, &range);
                }
            }
            return true;
        }
        if (it != graph_buffers.end()) {
            keep_spare(it->second.buf);
            graph_buffers.erase(it);
        }
        GraphEntry e;
        e.bytes = bytes;
        e.constant = constant;
        e.buf = constant ? GpuBuffer{} : take_spare(bytes);
        if (e.buf.buffer == VK_NULL_HANDLE) {
            ++graph_profile.allocs;
            if (!create_buffer(bytes, e.buf, err)) return false;
        }
        if (constant) {
            graph_profile.upload_bytes += bytes;
            std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));
            if (!e.buf.coherent) {
                VkMappedMemoryRange range{};
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = e.buf.memory;
                range.offset = 0;
                range.size = VK_WHOLE_SIZE;
                vkFlushMappedMemoryRanges(device, 1, &range);
            }
        } else if (upload) {
            graph_profile.upload_bytes += bytes;
            std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));
            if (!e.buf.coherent) {
                VkMappedMemoryRange range{};
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = e.buf.memory;
                range.offset = 0;
                range.size = VK_WHOLE_SIZE;
                vkFlushMappedMemoryRanges(device, 1, &range);
            }
        }
        graph_buffers.emplace(host, std::move(e));
        return true;
    }

    bool graph_record(KernelId id, const void* const* hosts, const VkDeviceSize* sizes,
                      const bool* constants, uint32_t n, uint32_t write_only_mask, const void* pc,
                      uint32_t pc_size, uint32_t gx, std::string* err) {
        ScopeTimer record_timer{std::chrono::steady_clock::now(), &graph_profile.record_ms};
        if (!graph_active) {
            set_error(err, "graph_record without graph_begin");
            return false;
        }
        const KernelPipeline* kp = get_or_create_pipeline(id, err);
        if (!kp || n != kp->num_buffers) {
            set_error(err, "graph_record binding count mismatch");
            return false;
        }
        const std::string contract_error =
            graph_write_only_contract_error(kp->name, n, write_only_mask);
        if (!contract_error.empty()) {
            set_error(err, std::string("graph_record(") + (kp->name ? kp->name : "?") +
                               "): " + contract_error);
            return false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            // Only bindings the shader actually reads are uploaded. Which ones
            // those are is an explicit per-kernel contract, checked above.
            const bool upload = graph_binding_needs_upload(write_only_mask, i);
            if (!graph_ensure(hosts[i], sizes[i], constants && constants[i], err, upload))
                return false;
        }

        VkDescriptorSetAllocateInfo ds_alloc{};
        ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_alloc.descriptorPool = graph_desc_pool;
        ds_alloc.descriptorSetCount = 1;
        ds_alloc.pSetLayouts = &kp->desc_set_layout;
        VkDescriptorSet desc_set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &ds_alloc, &desc_set) != VK_SUCCESS) {
            set_error(err, "vkAllocateDescriptorSets failed in graph_record");
            return false;
        }

        std::vector<VkDescriptorBufferInfo> infos(n);
        std::vector<VkWriteDescriptorSet> writes(n);
        for (uint32_t i = 0; i < n; ++i) {
            auto it = graph_buffers.find(hosts[i]);
            infos[i].buffer = it->second.buf.buffer;
            infos[i].offset = 0;
            infos[i].range = sizes[i];
            writes[i] = VkWriteDescriptorSet{};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, n, writes.data(), 0, nullptr);
        ++graph_profile.set_updates;

        if (graph_need_barrier) {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                                 nullptr);
        }
        vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, kp->pipeline);
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, kp->pipeline_layout, 0, 1,
                                &desc_set, 0, nullptr);
        if (pc && pc_size > 0) {
            vkCmdPushConstants(cmd_buf, kp->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               pc_size, pc);
        }
        vkCmdDispatch(cmd_buf, gx, 1, 1);
        graph_need_barrier = true;
        return true;
    }

    const KernelPipeline* get_or_create_pipeline(KernelId id, std::string* err) {
        const uint32_t key = static_cast<uint32_t>(id);
        auto it = pipelines.find(key);
        if (it != pipelines.end()) {
            return &it->second;
        }

        KernelSpec spec = get_kernel_spec(id);
        if (!spec.code || spec.code_bytes == 0) {
            set_error(err, "Invalid kernel specification");
            return nullptr;
        }

        KernelPipeline kp;
        kp.name = spec.name;
        kp.num_buffers = spec.num_buffers;
        kp.push_const_bytes = spec.push_const_bytes;

        auto cleanup_partial = [&]() {
            if (kp.pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, kp.pipeline, nullptr);
            if (kp.pipeline_layout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device, kp.pipeline_layout, nullptr);
            if (kp.desc_set_layout != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device, kp.desc_set_layout, nullptr);
            if (kp.shader_module != VK_NULL_HANDLE)
                vkDestroyShaderModule(device, kp.shader_module, nullptr);
        };

        VkShaderModuleCreateInfo sm_info{};
        sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_info.codeSize = spec.code_bytes;
        sm_info.pCode = spec.code;

        VkResult res = vkCreateShaderModule(device, &sm_info, nullptr, &kp.shader_module);
        if (res != VK_SUCCESS) {
            set_error(err, "vkCreateShaderModule failed: " + std::to_string(res));
            return nullptr;
        }

        std::vector<VkDescriptorSetLayoutBinding> bindings(spec.num_buffers);
        for (uint32_t i = 0; i < spec.num_buffers; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo dsl_info{};
        dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_info.bindingCount = spec.num_buffers;
        dsl_info.pBindings = bindings.data();

        res = vkCreateDescriptorSetLayout(device, &dsl_info, nullptr, &kp.desc_set_layout);
        if (res != VK_SUCCESS) {
            cleanup_partial();
            set_error(err, "vkCreateDescriptorSetLayout failed: " + std::to_string(res));
            return nullptr;
        }

        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = spec.push_const_bytes;

        VkPipelineLayoutCreateInfo pl_info{};
        pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_info.setLayoutCount = 1;
        pl_info.pSetLayouts = &kp.desc_set_layout;
        if (spec.push_const_bytes > 0) {
            pl_info.pushConstantRangeCount = 1;
            pl_info.pPushConstantRanges = &push_range;
        }

        res = vkCreatePipelineLayout(device, &pl_info, nullptr, &kp.pipeline_layout);
        if (res != VK_SUCCESS) {
            cleanup_partial();
            set_error(err, "vkCreatePipelineLayout failed: " + std::to_string(res));
            return nullptr;
        }

        VkComputePipelineCreateInfo cp_info{};
        cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_info.stage.module = kp.shader_module;
        cp_info.stage.pName = "main";
        cp_info.layout = kp.pipeline_layout;

        res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_info, nullptr, &kp.pipeline);
        if (res != VK_SUCCESS) {
            cleanup_partial();
            set_error(err, "vkCreateComputePipelines failed: " + std::to_string(res));
            return nullptr;
        }

        auto inserted = pipelines.emplace(key, kp);
        return &inserted.first->second;
    }

    bool dispatch_kernel(KernelId id,
                         const BufferBinding* bindings,
                         uint32_t binding_count,
                         const void* push_constants,
                         uint32_t push_size,
                         uint32_t gx,
                         uint32_t gy,
                         uint32_t gz,
                         double* gpu_us,
                         std::string* err) {
        if (!initialized) {
            set_error(err, "VulkanComputeBackend is not initialized");
            return false;
        }

        const KernelPipeline* kp = get_or_create_pipeline(id, err);
        if (!kp) {
            return false;
        }
        if (binding_count != kp->num_buffers) {
            set_error(err, "Buffer binding count mismatch");
            return false;
        }

        std::vector<GpuBuffer> gpu_bufs(binding_count);
        std::vector<bool> keep_alive(binding_count, false);
        auto cleanup_bufs = [&]() {
            for (uint32_t i = 0; i < binding_count; ++i) {
                if (!keep_alive[i]) {
                    destroy_buffer(gpu_bufs[i]);
                }
            }
        };

        for (uint32_t i = 0; i < binding_count; ++i) {
            if (bindings[i].cache_upload && bindings[i].upload_data && !bindings[i].download_data) {
                auto it = weight_cache.find(bindings[i].upload_data);
                if (it != weight_cache.end() && it->second.size == bindings[i].size_bytes) {
                    gpu_bufs[i] = it->second;
                    keep_alive[i] = true;
                    continue;
                }
                if (it != weight_cache.end()) {
                    cached_bytes -= it->second.size;
                    destroy_buffer(it->second);
                    weight_cache.erase(it);
                }
                if (max_cache_bytes > 0 && cached_bytes + bindings[i].size_bytes <= max_cache_bytes) {
                    if (!create_buffer(bindings[i].size_bytes, gpu_bufs[i], err)) {
                        cleanup_bufs();
                        return false;
                    }
                    std::memcpy(gpu_bufs[i].mapped, bindings[i].upload_data, static_cast<size_t>(bindings[i].size_bytes));
                    if (!gpu_bufs[i].coherent) {
                        VkMappedMemoryRange range{};
                        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                        range.memory = gpu_bufs[i].memory;
                        range.offset = 0;
                        range.size = VK_WHOLE_SIZE;
                        vkFlushMappedMemoryRanges(device, 1, &range);
                    }
                    weight_cache.emplace(bindings[i].upload_data, gpu_bufs[i]);
                    cached_bytes += bindings[i].size_bytes;
                    keep_alive[i] = true;
                    continue;
                }
                // Exceeded VRAM budget: stream via persistent slot_buffers[i] without evicting active cache
            }

            if (i < 4u) {
                if (!ensure_slot_buffer(i, bindings[i].size_bytes, err)) {
                    cleanup_bufs();
                    return false;
                }
                gpu_bufs[i] = slot_buffers[i];
                keep_alive[i] = true;
            } else {
                if (!create_buffer(bindings[i].size_bytes, gpu_bufs[i], err)) {
                    cleanup_bufs();
                    return false;
                }
            }

            if (bindings[i].upload_data) {
                std::memcpy(gpu_bufs[i].mapped, bindings[i].upload_data, static_cast<size_t>(bindings[i].size_bytes));
                if (!gpu_bufs[i].coherent) {
                    VkMappedMemoryRange range{};
                    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                    range.memory = gpu_bufs[i].memory;
                    range.offset = 0;
                    range.size = VK_WHOLE_SIZE;
                    vkFlushMappedMemoryRanges(device, 1, &range);
                }
            }
        }

        VkResult res = vkResetDescriptorPool(device, desc_pool, 0);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkResetDescriptorPool failed: " + std::to_string(res));
            return false;
        }

        VkDescriptorSetAllocateInfo ds_alloc{};
        ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_alloc.descriptorPool = desc_pool;
        ds_alloc.descriptorSetCount = 1;
        ds_alloc.pSetLayouts = &kp->desc_set_layout;

        VkDescriptorSet desc_set = VK_NULL_HANDLE;
        res = vkAllocateDescriptorSets(device, &ds_alloc, &desc_set);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkAllocateDescriptorSets failed: " + std::to_string(res));
            return false;
        }

        std::vector<VkDescriptorBufferInfo> buf_infos(binding_count);
        std::vector<VkWriteDescriptorSet> writes(binding_count);
        for (uint32_t i = 0; i < binding_count; ++i) {
            buf_infos[i].buffer = gpu_bufs[i].buffer;
            buf_infos[i].offset = 0;
            buf_infos[i].range = bindings[i].size_bytes;

            writes[i] = VkWriteDescriptorSet{};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buf_infos[i];
        }
        vkUpdateDescriptorSets(device, binding_count, writes.data(), 0, nullptr);

        res = vkResetCommandBuffer(cmd_buf, 0);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkResetCommandBuffer failed: " + std::to_string(res));
            return false;
        }

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        res = vkBeginCommandBuffer(cmd_buf, &begin_info);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkBeginCommandBuffer failed: " + std::to_string(res));
            return false;
        }

        if (gpu_us && query_pool != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd_buf, query_pool, 0, 2);
            vkCmdWriteTimestamp(cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        }

        vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, kp->pipeline);
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                kp->pipeline_layout, 0, 1, &desc_set, 0, nullptr);
        if (push_constants && push_size > 0) {
            vkCmdPushConstants(cmd_buf, kp->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, push_size, push_constants);
        }
        vkCmdDispatch(cmd_buf, gx, gy, gz);

        if (gpu_us && query_pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(cmd_buf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
        }

        res = vkEndCommandBuffer(cmd_buf);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkEndCommandBuffer failed: " + std::to_string(res));
            return false;
        }

        res = vkResetFences(device, 1, &fence);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkResetFences failed: " + std::to_string(res));
            return false;
        }

        VkSubmitInfo submit_info{};
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &cmd_buf;

        const auto t_start = std::chrono::steady_clock::now();
        res = vkQueueSubmit(queue, 1, &submit_info, fence);
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkQueueSubmit failed: " + std::to_string(res));
            return false;
        }

        res = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        const auto t_end = std::chrono::steady_clock::now();
        if (res != VK_SUCCESS) {
            cleanup_bufs();
            set_error(err, "vkWaitForFences failed: " + std::to_string(res));
            return false;
        }

        if (gpu_us) {
            double measured_us =
                std::chrono::duration<double, std::micro>(t_end - t_start).count();
            if (query_pool != VK_NULL_HANDLE && timestamp_period_ns > 0.0f) {
                uint64_t timestamps[2] = {};
                VkResult qres = vkGetQueryPoolResults(
                    device, query_pool, 0, 2, sizeof(timestamps), timestamps,
                    sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (qres == VK_SUCCESS) {
                    const uint64_t mask = (timestamp_valid_bits >= 64)
                        ? ~0ULL
                        : ((1ULL << timestamp_valid_bits) - 1ULL);
                    const uint64_t delta = (timestamps[1] - timestamps[0]) & mask;
                    measured_us = static_cast<double>(delta) *
                                  static_cast<double>(timestamp_period_ns) / 1000.0;
                }
            }
            *gpu_us = measured_us;
        }

        for (uint32_t i = 0; i < binding_count; ++i) {
            if (bindings[i].download_data) {
                if (!gpu_bufs[i].coherent) {
                    VkMappedMemoryRange range{};
                    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                    range.memory = gpu_bufs[i].memory;
                    range.offset = 0;
                    range.size = VK_WHOLE_SIZE;
                    vkInvalidateMappedMemoryRanges(device, 1, &range);
                }
                std::memcpy(bindings[i].download_data, gpu_bufs[i].mapped,
                            static_cast<size_t>(bindings[i].size_bytes));
            }
        }

        cleanup_bufs();
        return true;
    }

    bool prepare_cached_input(const void* data, VkDeviceSize size_bytes,
                              bool cache_upload, uint32_t fallback_slot,
                              GpuBuffer& out_buf, bool& keep_alive,
                              std::vector<GpuBuffer>& temp_bufs, std::string* err) {
        if (cache_upload && data) {
            auto it = weight_cache.find(data);
            if (it != weight_cache.end() && it->second.size == size_bytes) {
                out_buf = it->second;
                keep_alive = true;
                return true;
            }
            if (it != weight_cache.end()) {
                cached_bytes -= it->second.size;
                destroy_buffer(it->second);
                weight_cache.erase(it);
            }
            if (max_cache_bytes > 0 && cached_bytes + size_bytes <= max_cache_bytes) {
                if (!create_buffer(size_bytes, out_buf, err)) {
                    return false;
                }
                std::memcpy(out_buf.mapped, data, static_cast<size_t>(size_bytes));
                if (!out_buf.coherent) {
                    VkMappedMemoryRange range{};
                    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                    range.memory = out_buf.memory;
                    range.offset = 0;
                    range.size = VK_WHOLE_SIZE;
                    vkFlushMappedMemoryRanges(device, 1, &range);
                }
                weight_cache.emplace(data, out_buf);
                cached_bytes += size_bytes;
                keep_alive = true;
                return true;
            }
        }
        if (fallback_slot < 12u) {
            if (!ensure_slot_buffer(fallback_slot, size_bytes, err)) {
                return false;
            }
            out_buf = slot_buffers[fallback_slot];
            keep_alive = true;
        } else {
            if (!create_buffer(size_bytes, out_buf, err)) {
                return false;
            }
            keep_alive = false;
            temp_bufs.push_back(out_buf);
        }
        if (data) {
            std::memcpy(out_buf.mapped, data, static_cast<size_t>(size_bytes));
            if (!out_buf.coherent) {
                VkMappedMemoryRange range{};
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = out_buf.memory;
                range.offset = 0;
                range.size = VK_WHOLE_SIZE;
                vkFlushMappedMemoryRanges(device, 1, &range);
            }
        }
        return true;
    }

    bool dispatch_q4_0(KernelId id,
                       const uint32_t* packed_q4, const float* scales,
                       const float* x, float* y,
                       uint32_t M, uint32_t K,
                       double* gpu_us, std::string* err,
                       bool cache_weights) {
        if (M == 0 || K == 0) {
            if (gpu_us) *gpu_us = 0.0;
            return true;
        }
        if (!packed_q4 || !scales || !x || !y) {
            set_error(err, "Null pointer passed to Q4_0 matvec");
            return false;
        }
        if (K % 32u != 0u) {
            set_error(err, "Q4_0 matvec requires K to be a multiple of 32");
            return false;
        }
        const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(M) * (K / 8u) * sizeof(uint32_t);
        const VkDeviceSize bytes_s = static_cast<VkDeviceSize>(M) * (K / 32u) * sizeof(float);
        const VkDeviceSize bytes_x = static_cast<VkDeviceSize>(K) * sizeof(float);
        const VkDeviceSize bytes_y = static_cast<VkDeviceSize>(M) * sizeof(float);
        const uint32_t pc[2] = {M, K};
        const BufferBinding bindings[4] = {
            {packed_q4, nullptr, bytes_w, cache_weights},
            {scales, nullptr, bytes_s, cache_weights},
            {x, nullptr, bytes_x, false},
            {nullptr, y, bytes_y, false},
        };
        const uint32_t groups = is_tiled4_kernel(id) ? ((M + 3u) / 4u) : M;
        const uint32_t gx = std::min(groups, 32768u);
        const uint32_t gy = (groups + 32767u) / 32768u;
        return dispatch_kernel(id, bindings, 4, pc, sizeof(pc), gx, gy, 1, gpu_us, err);
    }

    bool dispatch_matvec_batch(KernelId id,
                               const BufferBinding* w_binds,
                               const BufferBinding* s_binds,
                               float* const* outs,
                               const uint32_t* Ms,
                               uint32_t count,
                               const float* x,
                               uint32_t K,
                               double* gpu_us,
                               std::string* err) {
        if (!initialized) {
            set_error(err, "VulkanComputeBackend is not initialized");
            return false;
        }
        if (count == 0u) {
            if (gpu_us) *gpu_us = 0.0;
            return true;
        }
        if (count > 4u) {
            set_error(err, "Batch size > 4 not supported in dispatch_matvec_batch");
            return false;
        }

        const KernelPipeline* kp = get_or_create_pipeline(id, err);
        if (!kp) return false;

        std::vector<GpuBuffer> temp_bufs;
        auto cleanup_temps = [&]() {
            for (auto& b : temp_bufs) destroy_buffer(b);
        };

        // Slot 0: shared x[K]
        const VkDeviceSize bytes_x = static_cast<VkDeviceSize>(K) * sizeof(float);
        GpuBuffer x_buf{};
        bool x_keep = false;
        if (!prepare_cached_input(x, bytes_x, false, 0u, x_buf, x_keep, temp_bufs, err)) {
            cleanup_temps();
            return false;
        }

        std::vector<GpuBuffer> w_gpu(count), s_gpu(count), y_gpu(count);
        for (uint32_t b = 0; b < count; ++b) {
            bool wk = false, sk = false;
            if (!prepare_cached_input(w_binds[b].upload_data, w_binds[b].size_bytes,
                                      w_binds[b].cache_upload, 4u + b * 2u, w_gpu[b], wk, temp_bufs, err) ||
                !prepare_cached_input(s_binds[b].upload_data, s_binds[b].size_bytes,
                                      s_binds[b].cache_upload, 5u + b * 2u, s_gpu[b], sk, temp_bufs, err)) {
                cleanup_temps();
                return false;
            }
            const VkDeviceSize bytes_y = static_cast<VkDeviceSize>(Ms[b]) * sizeof(float);
            if (!ensure_slot_buffer(1u + b, bytes_y, err)) {
                cleanup_temps();
                return false;
            }
            y_gpu[b] = slot_buffers[1u + b];
        }

        VkResult res = vkResetDescriptorPool(device, desc_pool, 0);
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkResetDescriptorPool failed: " + std::to_string(res));
            return false;
        }

        std::vector<VkDescriptorSetLayout> layouts(count, kp->desc_set_layout);
        VkDescriptorSetAllocateInfo ds_alloc{};
        ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_alloc.descriptorPool = desc_pool;
        ds_alloc.descriptorSetCount = count;
        ds_alloc.pSetLayouts = layouts.data();

        std::vector<VkDescriptorSet> dsets(count, VK_NULL_HANDLE);
        res = vkAllocateDescriptorSets(device, &ds_alloc, dsets.data());
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkAllocateDescriptorSets(batch) failed: " + std::to_string(res));
            return false;
        }

        std::vector<VkDescriptorBufferInfo> binfos(count * 4u);
        std::vector<VkWriteDescriptorSet> writes(count * 4u);
        for (uint32_t b = 0; b < count; ++b) {
            const VkDeviceSize bytes_y = static_cast<VkDeviceSize>(Ms[b]) * sizeof(float);
            const uint32_t base = b * 4u;
            binfos[base + 0] = {w_gpu[b].buffer, 0, w_binds[b].size_bytes};
            binfos[base + 1] = {s_gpu[b].buffer, 0, s_binds[b].size_bytes};
            binfos[base + 2] = {x_buf.buffer, 0, bytes_x};
            binfos[base + 3] = {y_gpu[b].buffer, 0, bytes_y};
            for (uint32_t j = 0; j < 4u; ++j) {
                writes[base + j] = VkWriteDescriptorSet{};
                writes[base + j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[base + j].dstSet = dsets[b];
                writes[base + j].dstBinding = j;
                writes[base + j].descriptorCount = 1;
                writes[base + j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[base + j].pBufferInfo = &binfos[base + j];
            }
        }
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        res = vkResetCommandBuffer(cmd_buf, 0);
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkResetCommandBuffer failed: " + std::to_string(res));
            return false;
        }

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        res = vkBeginCommandBuffer(cmd_buf, &begin_info);
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkBeginCommandBuffer failed: " + std::to_string(res));
            return false;
        }

        if (gpu_us && query_pool != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd_buf, query_pool, 0, 2);
            vkCmdWriteTimestamp(cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        }

        vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, kp->pipeline);
        for (uint32_t b = 0; b < count; ++b) {
            vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    kp->pipeline_layout, 0, 1, &dsets[b], 0, nullptr);
            const uint32_t pc[2] = {Ms[b], K};
            vkCmdPushConstants(cmd_buf, kp->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t groups = is_tiled4_kernel(id) ? ((Ms[b] + 3u) / 4u) : Ms[b];
            const uint32_t gx = std::min(groups, 32768u);
            const uint32_t gy = (groups + 32767u) / 32768u;
            vkCmdDispatch(cmd_buf, gx, gy, 1u);
        }

        if (gpu_us && query_pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(cmd_buf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
        }

        res = vkEndCommandBuffer(cmd_buf);
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkEndCommandBuffer failed: " + std::to_string(res));
            return false;
        }

        res = vkResetFences(device, 1, &fence);
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkResetFences failed: " + std::to_string(res));
            return false;
        }

        VkSubmitInfo submit_info{};
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &cmd_buf;

        const auto t_start = std::chrono::steady_clock::now();
        res = vkQueueSubmit(queue, 1, &submit_info, fence);
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkQueueSubmit(batch) failed: " + std::to_string(res));
            return false;
        }
        res = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        const auto t_end = std::chrono::steady_clock::now();
        if (res != VK_SUCCESS) {
            cleanup_temps();
            set_error(err, "vkWaitForFences(batch) failed: " + std::to_string(res));
            return false;
        }

        if (gpu_us) {
            double measured_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
            if (query_pool != VK_NULL_HANDLE && timestamp_period_ns > 0.0f) {
                uint64_t timestamps[2] = {};
                if (vkGetQueryPoolResults(device, query_pool, 0, 2, sizeof(timestamps), timestamps,
                                          sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    const uint64_t mask = (timestamp_valid_bits >= 64) ? ~0ULL : ((1ULL << timestamp_valid_bits) - 1ULL);
                    measured_us = static_cast<double>((timestamps[1] - timestamps[0]) & mask) *
                                  static_cast<double>(timestamp_period_ns) / 1000.0;
                }
            }
            *gpu_us = measured_us;
        }

        for (uint32_t b = 0; b < count; ++b) {
            if (!y_gpu[b].coherent) {
                VkMappedMemoryRange range{};
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = y_gpu[b].memory;
                range.offset = 0;
                range.size = VK_WHOLE_SIZE;
                vkInvalidateMappedMemoryRanges(device, 1, &range);
            }
            std::memcpy(outs[b], y_gpu[b].mapped, static_cast<size_t>(Ms[b]) * sizeof(float));
        }

        cleanup_temps();
        return true;
    }
};

VulkanComputeBackend::VulkanComputeBackend() : impl_(std::make_unique<Impl>()) {}

VulkanComputeBackend::~VulkanComputeBackend() {
    shutdown();
}

bool VulkanComputeBackend::initialize(std::string* err) {
    if (impl_->initialized) {
        return true;
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "ExyNova";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "ExyNova";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo inst_info{};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app_info;

    VkResult res = vkCreateInstance(&inst_info, nullptr, &impl_->instance);
    if (res != VK_SUCCESS) {
        set_error(err, "vkCreateInstance failed: " + std::to_string(res));
        return false;
    }

    uint32_t dev_count = 0;
    res = vkEnumeratePhysicalDevices(impl_->instance, &dev_count, nullptr);
    if (res != VK_SUCCESS || dev_count == 0) {
        impl_->destroy_all();
        set_error(err, "No Vulkan physical devices found");
        return false;
    }

    std::vector<VkPhysicalDevice> phys_devs(dev_count);
    res = vkEnumeratePhysicalDevices(impl_->instance, &dev_count, phys_devs.data());
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkEnumeratePhysicalDevices failed: " + std::to_string(res));
        return false;
    }

    ProbeResult best_probe;
    VkPhysicalDevice chosen_dev = VK_NULL_HANDLE;
    for (VkPhysicalDevice dev : phys_devs) {
        ProbeResult pr = probe_first_compute_device(impl_->instance, dev);
        if (pr.status == ProbeResult::Status::SUCCESS) {
            chosen_dev = dev;
            best_probe = std::move(pr);
            break;
        }
        if (pr.caps.has_compute_queue && chosen_dev == VK_NULL_HANDLE &&
            pr.status == ProbeResult::Status::MISSING_FLOAT16) {
            chosen_dev = dev;
            best_probe = std::move(pr);
        }
    }

    if (chosen_dev == VK_NULL_HANDLE) {
        impl_->destroy_all();
        set_error(err, "No suitable Vulkan compute device found");
        return false;
    }

    impl_->phys_dev = chosen_dev;
    caps_ = std::move(best_probe.caps);
    impl_->timestamp_period_ns = caps_.timestamp_period_ns;
    impl_->supports_subgroup_arithmetic = false;
    if (caps_.api_version >= VK_MAKE_VERSION(1, 1, 0)) {
        auto pfn_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(impl_->instance, "vkGetPhysicalDeviceProperties2"));
        if (pfn_props2) {
            VkPhysicalDeviceSubgroupProperties subgroup_props{};
            subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &subgroup_props;
            pfn_props2(impl_->phys_dev, &props2);

            const VkSubgroupFeatureFlags required_ops =
                VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
            if ((subgroup_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                (subgroup_props.supportedOperations & required_ops) == required_ops) {
                impl_->supports_subgroup_arithmetic = true;
            }
        }
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys_dev, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys_dev, &qf_count, qf_props.data());

    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            impl_->compute_queue_family = i;
            impl_->timestamp_valid_bits = qf_props[i].timestampValidBits;
            break;
        }
    }
    if (impl_->compute_queue_family == UINT32_MAX) {
        impl_->destroy_all();
        set_error(err, "No compute queue family available");
        return false;
    }

    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = impl_->compute_queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &queue_priority;

    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;

    res = vkCreateDevice(impl_->phys_dev, &dev_info, nullptr, &impl_->device);
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkCreateDevice failed: " + std::to_string(res));
        return false;
    }

    vkGetDeviceQueue(impl_->device, impl_->compute_queue_family, 0, &impl_->queue);
    vkGetPhysicalDeviceMemoryProperties(impl_->phys_dev, &impl_->mem_props);

    VkCommandPoolCreateInfo cp_info{};
    cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.queueFamilyIndex = impl_->compute_queue_family;
    cp_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    res = vkCreateCommandPool(impl_->device, &cp_info, nullptr, &impl_->cmd_pool);
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkCreateCommandPool failed: " + std::to_string(res));
        return false;
    }

    VkCommandBufferAllocateInfo cb_info{};
    cb_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_info.commandPool = impl_->cmd_pool;
    cb_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_info.commandBufferCount = 1;

    res = vkAllocateCommandBuffers(impl_->device, &cb_info, &impl_->cmd_buf);
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkAllocateCommandBuffers failed: " + std::to_string(res));
        return false;
    }

    // graph_record allocates one descriptor set per node, and a MobileNet graph
    // has ~100 nodes. The old 8-set pool silently stopped the graph at node 8,
    // so the whole rest of the model ran per dispatch. Size the pool for full
    // graphs; graph_begin resets it before every recording.
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 4096;

    VkDescriptorPoolCreateInfo dp_info{};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.maxSets = 1024;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &pool_size;

    res = vkCreateDescriptorPool(impl_->device, &dp_info, nullptr, &impl_->desc_pool);
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkCreateDescriptorPool failed: " + std::to_string(res));
        return false;
    }
    dp_info.maxSets = 1024;
    VkDescriptorPoolSize graph_pool_size{};
    graph_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    graph_pool_size.descriptorCount = 4096;
    dp_info.pPoolSizes = &graph_pool_size;
    res = vkCreateDescriptorPool(impl_->device, &dp_info, nullptr, &impl_->graph_desc_pool);
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkCreateDescriptorPool (graph) failed: " + std::to_string(res));
        return false;
    }

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    res = vkCreateFence(impl_->device, &fence_info, nullptr, &impl_->fence);
    if (res != VK_SUCCESS) {
        impl_->destroy_all();
        set_error(err, "vkCreateFence failed: " + std::to_string(res));
        return false;
    }

    if (impl_->timestamp_period_ns > 0.0f && impl_->timestamp_valid_bits > 0) {
        VkQueryPoolCreateInfo qp_info{};
        qp_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qp_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp_info.queryCount = 2;
        if (vkCreateQueryPool(impl_->device, &qp_info, nullptr, &impl_->query_pool) != VK_SUCCESS) {
            impl_->query_pool = VK_NULL_HANDLE;
        }
    }

    if (impl_->supports_subgroup_arithmetic) {
        std::string pipe_err;
        impl_->pipe_matvec_q4_0_tiled4 =
            impl_->get_or_create_pipeline(KernelId::MatVecQ4_0Tiled4, &pipe_err);
        if (!impl_->pipe_matvec_q4_0_tiled4) {
            impl_->supports_subgroup_arithmetic = false;
        } else if (caps_.max_workgroup_invocations >= 128u) {
            std::string w128_err;
            impl_->pipe_matvec_q4_0_tiled4_w128 =
                impl_->get_or_create_pipeline(KernelId::MatVecQ4_0Tiled4W128, &w128_err);
        }
    }
    if (impl_->q4_workgroup_mode == 128u && impl_->pipe_matvec_q4_0_tiled4_w128 != nullptr) {
        impl_->active_q4_wg = 128u;
    } else {
        impl_->active_q4_wg = 64u;
    }

    impl_->initialized = true;
    return true;
}

void VulkanComputeBackend::shutdown() {
    if (impl_) {
        impl_->destroy_all();
    }
    caps_ = PhysicalDeviceCaps{};
}

void VulkanComputeBackend::clear_weight_cache() {
    if (impl_ && impl_->initialized) {
        if (impl_->device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(impl_->device);
        }
        impl_->clear_weight_cache();
    }
}

void VulkanComputeBackend::set_max_cache_bytes(uint64_t max_bytes) {
    if (!impl_) return;
    impl_->max_cache_bytes = static_cast<VkDeviceSize>(max_bytes);
    if (impl_->initialized && impl_->cached_bytes > impl_->max_cache_bytes) {
        if (impl_->device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(impl_->device);
        }
        impl_->clear_weight_cache();
    }
}

uint64_t VulkanComputeBackend::max_cache_bytes() const {
    return impl_ ? static_cast<uint64_t>(impl_->max_cache_bytes) : 0ULL;
}

uint64_t VulkanComputeBackend::cached_weight_bytes() const {
    return impl_ ? static_cast<uint64_t>(impl_->cached_bytes) : 0ULL;
}

bool VulkanComputeBackend::is_initialized() const {
    return impl_ && impl_->initialized;
}

const PhysicalDeviceCaps& VulkanComputeBackend::device_caps() const {
    return caps_;
}

bool VulkanComputeBackend::supports_subgroup_arithmetic() const {
    return impl_ && impl_->supports_subgroup_arithmetic;
}

bool VulkanComputeBackend::add(const float* a, const float* b, float* out, size_t count,
                               double* gpu_us, std::string* err) {
    if (count == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!a || !b || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::add");
        return false;
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(float);
    const uint32_t pc_count = static_cast<uint32_t>(count);
    const BufferBinding bindings[3] = {
        {a, nullptr, bytes},
        {b, nullptr, bytes},
        {nullptr, out, bytes},
    };
    const uint32_t gx = (pc_count + 255u) / 256u;
    return impl_->dispatch_kernel(KernelId::Add, bindings, 3,
                                  &pc_count, sizeof(pc_count), gx, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::mul(const float* a, const float* b, float* out, size_t count,
                               double* gpu_us, std::string* err) {
    if (count == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!a || !b || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::mul");
        return false;
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(float);
    const uint32_t pc_count = static_cast<uint32_t>(count);
    const BufferBinding bindings[3] = {
        {a, nullptr, bytes},
        {b, nullptr, bytes},
        {nullptr, out, bytes},
    };
    const uint32_t gx = (pc_count + 255u) / 256u;
    return impl_->dispatch_kernel(KernelId::Mul, bindings, 3,
                                  &pc_count, sizeof(pc_count), gx, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::relu(const float* in, float* out, size_t count,
                                double* gpu_us, std::string* err) {
    if (count == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!in || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::relu");
        return false;
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(float);
    const uint32_t pc_count = static_cast<uint32_t>(count);
    const BufferBinding bindings[2] = {
        {in, nullptr, bytes},
        {nullptr, out, bytes},
    };
    const uint32_t gx = (pc_count + 255u) / 256u;
    return impl_->dispatch_kernel(KernelId::Relu, bindings, 2,
                                  &pc_count, sizeof(pc_count), gx, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::silu(const float* in, float* out, size_t count,
                                double* gpu_us, std::string* err) {
    if (count == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!in || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::silu");
        return false;
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(float);
    const uint32_t pc_count = static_cast<uint32_t>(count);
    const BufferBinding bindings[2] = {
        {in, nullptr, bytes},
        {nullptr, out, bytes},
    };
    const uint32_t gx = (pc_count + 255u) / 256u;
    return impl_->dispatch_kernel(KernelId::Silu, bindings, 2,
                                  &pc_count, sizeof(pc_count), gx, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::softmax(const float* in, float* out, uint32_t rows, uint32_t cols,
                                   double* gpu_us, std::string* err) {
    if (rows == 0 || cols == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!in || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::softmax");
        return false;
    }
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(rows) * static_cast<VkDeviceSize>(cols) * sizeof(float);
    const uint32_t pc[2] = {rows, cols};
    const BufferBinding bindings[2] = {
        {in, nullptr, bytes},
        {nullptr, out, bytes},
    };
    return impl_->dispatch_kernel(KernelId::Softmax, bindings, 2,
                                  pc, sizeof(pc), rows, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::matmul(const float* a, const float* b, float* c,
                                  uint32_t M, uint32_t N, uint32_t K,
                                  double* gpu_us, std::string* err) {
    if (M == 0 || N == 0 || K == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!a || !b || !c) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::matmul");
        return false;
    }
    const VkDeviceSize bytes_a = static_cast<VkDeviceSize>(M) * K * sizeof(float);
    const VkDeviceSize bytes_b = static_cast<VkDeviceSize>(K) * N * sizeof(float);
    const VkDeviceSize bytes_c = static_cast<VkDeviceSize>(M) * N * sizeof(float);
    const uint32_t pc[3] = {M, N, K};
    const BufferBinding bindings[3] = {
        {a, nullptr, bytes_a},
        {b, nullptr, bytes_b},
        {nullptr, c, bytes_c},
    };
    const uint32_t gx = (N + 15u) / 16u;
    const uint32_t gy = (M + 15u) / 16u;
    return impl_->dispatch_kernel(KernelId::MatMul, bindings, 3,
                                  pc, sizeof(pc), gx, gy, 1, gpu_us, err);
}

bool VulkanComputeBackend::rmsnorm(const float* x, const float* weight, float* out,
                                   uint32_t rows, uint32_t cols, float eps,
                                   double* gpu_us, std::string* err, bool cache_weights) {
    if (rows == 0 || cols == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!x || !weight || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::rmsnorm");
        return false;
    }
    const VkDeviceSize bytes_x = static_cast<VkDeviceSize>(rows) * cols * sizeof(float);
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(cols) * sizeof(float);
    struct PushConst {
        uint32_t cols;
        float eps;
    } pc{cols, eps};
    const BufferBinding bindings[3] = {
        {x, nullptr, bytes_x, false},
        {weight, nullptr, bytes_w, cache_weights},
        {nullptr, out, bytes_x, false},
    };
    return impl_->dispatch_kernel(KernelId::RMSNorm, bindings, 3,
                                  &pc, sizeof(pc), rows, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::rope(const float* in, float* out,
                                uint32_t num_heads, uint32_t head_dim, uint32_t pos,
                                float theta_base, double* gpu_us, std::string* err,
                                uint32_t rope_mode) {
    if (num_heads == 0 || head_dim == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!in || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::rope");
        return false;
    }
    const uint32_t half_dim = head_dim / 2u;
    if (half_dim == 0) {
        std::memcpy(out, in, static_cast<size_t>(num_heads) * sizeof(float));
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(num_heads) * head_dim * sizeof(float);
    struct PushConst {
        uint32_t num_heads;
        uint32_t head_dim;
        uint32_t pos;
        float theta_base;
        uint32_t rope_mode;
    } pc{num_heads, head_dim, pos, theta_base, rope_mode};
    const BufferBinding bindings[2] = {
        {in, nullptr, bytes, false},
        {nullptr, out, bytes, false},
    };
    const uint32_t gx = (num_heads * half_dim + 255u) / 256u;
    return impl_->dispatch_kernel(KernelId::RoPE, bindings, 2,
                                  &pc, sizeof(pc), gx, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::matvec_q8_0(const int32_t* packed_i8, const float* scales,
                                       const float* x, float* y,
                                       uint32_t M, uint32_t K,
                                       double* gpu_us, std::string* err,
                                       bool cache_weights) {
    if (M == 0 || K == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!packed_i8 || !scales || !x || !y) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::matvec_q8_0");
        return false;
    }
    if (K % 32u != 0u) {
        set_error(err, "VulkanComputeBackend::matvec_q8_0 requires K to be a multiple of 32");
        return false;
    }
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(M) * (K / 4u) * sizeof(int32_t);
    const VkDeviceSize bytes_s = static_cast<VkDeviceSize>(M) * (K / 32u) * sizeof(float);
    const VkDeviceSize bytes_x = static_cast<VkDeviceSize>(K) * sizeof(float);
    const VkDeviceSize bytes_y = static_cast<VkDeviceSize>(M) * sizeof(float);
    const uint32_t pc[2] = {M, K};
    const BufferBinding bindings[4] = {
        {packed_i8, nullptr, bytes_w, cache_weights},
        {scales, nullptr, bytes_s, cache_weights},
        {x, nullptr, bytes_x, false},
        {nullptr, y, bytes_y, false},
    };
    const uint32_t gx = std::min(M, 32768u);
    const uint32_t gy = (M + 32767u) / 32768u;
    return impl_->dispatch_kernel(KernelId::MatVecQ8_0, bindings, 4,
                                  pc, sizeof(pc), gx, gy, 1, gpu_us, err);
}

bool VulkanComputeBackend::matvec_q4_0(const uint32_t* packed_q4, const float* scales,
                                       const float* x, float* y,
                                       uint32_t M, uint32_t K,
                                       double* gpu_us, std::string* err,
                                       bool cache_weights) {
    // Use tiled4 (Wave64 or Wave128) only on wide layers where (M/4) workgroups saturate CUs.
    if (impl_->supports_subgroup_arithmetic && (K % 32u) == 0u && M >= 1536u) {
        if (impl_->active_q4_wg == 128u && impl_->pipe_matvec_q4_0_tiled4_w128 != nullptr) {
            return matvec_q4_0_tiled4_w128(packed_q4, scales, x, y, M, K, gpu_us, err, cache_weights);
        }
        if (impl_->pipe_matvec_q4_0_tiled4 != nullptr) {
            return matvec_q4_0_tiled4(packed_q4, scales, x, y, M, K, gpu_us, err, cache_weights);
        }
    }
    return matvec_q4_0_scalar_ref(packed_q4, scales, x, y, M, K, gpu_us, err, cache_weights);
}

bool VulkanComputeBackend::matvec_q4_0_scalar_ref(const uint32_t* weights_q4, const float* scales,
                                                  const float* x, float* y,
                                                  uint32_t M, uint32_t K,
                                                  double* out_gpu_us, std::string* err,
                                                  bool cache_weights) {
    return impl_->dispatch_q4_0(KernelId::MatVecQ4_0, weights_q4, scales, x, y, M, K,
                                out_gpu_us, err, cache_weights);
}

bool VulkanComputeBackend::matvec_q4_0_tiled4(const uint32_t* weights_q4, const float* scales,
                                              const float* x, float* y,
                                              uint32_t M, uint32_t K,
                                              double* out_gpu_us, std::string* err,
                                              bool cache_weights) {
    if (!impl_->initialized) {
        set_error(err, "VulkanComputeBackend is not initialized");
        return false;
    }
    if (!impl_->supports_subgroup_arithmetic || impl_->pipe_matvec_q4_0_tiled4 == nullptr) {
        set_error(err, "VulkanComputeBackend::matvec_q4_0_tiled4 requires subgroup arithmetic support");
        return false;
    }
    return impl_->dispatch_q4_0(KernelId::MatVecQ4_0Tiled4, weights_q4, scales, x, y, M, K,
                                out_gpu_us, err, cache_weights);
}

bool VulkanComputeBackend::matvec_q4_0_tiled4_w128(const uint32_t* weights_q4, const float* scales,
                                                   const float* x, float* y,
                                                   uint32_t M, uint32_t K,
                                                   double* out_gpu_us, std::string* err,
                                                   bool cache_weights) {
    if (!impl_->initialized) {
        set_error(err, "VulkanComputeBackend is not initialized");
        return false;
    }
    if (!impl_->supports_subgroup_arithmetic || impl_->pipe_matvec_q4_0_tiled4_w128 == nullptr) {
        set_error(err, "VulkanComputeBackend::matvec_q4_0_tiled4_w128 requires subgroup arithmetic and >=128 wg invocations");
        return false;
    }
    return impl_->dispatch_q4_0(KernelId::MatVecQ4_0Tiled4W128, weights_q4, scales, x, y, M, K,
                                out_gpu_us, err, cache_weights);
}

void VulkanComputeBackend::set_q4_workgroup_size(uint32_t wg) {
    if (!impl_) return;
    if (wg == 64u || wg == 128u) {
        impl_->q4_workgroup_mode = wg;
        if (wg == 128u && impl_->initialized && impl_->pipe_matvec_q4_0_tiled4_w128 == nullptr) {
            impl_->active_q4_wg = 64u;
        } else {
            impl_->active_q4_wg = wg;
        }
    } else {
        impl_->q4_workgroup_mode = 0u;
        impl_->active_q4_wg = impl_->autotuned_q4_wg;
    }
}

uint32_t VulkanComputeBackend::active_q4_workgroup_size() const {
    return impl_ ? impl_->active_q4_wg : 64u;
}

bool VulkanComputeBackend::autotune_q4_workgroup(uint32_t M, uint32_t K,
                                                 double* wave64_us,
                                                 double* wave128_us,
                                                 std::string* err) {
    if (wave64_us) *wave64_us = 0.0;
    if (wave128_us) *wave128_us = 0.0;
    if (!impl_->initialized) {
        set_error(err, "VulkanComputeBackend is not initialized");
        return false;
    }
    if (!impl_->supports_subgroup_arithmetic || impl_->pipe_matvec_q4_0_tiled4 == nullptr) {
        set_error(err, "autotune_q4_workgroup requires subgroup arithmetic support");
        return false;
    }
    if (M == 0u || K == 0u || (K % 32u) != 0u) {
        set_error(err, "autotune_q4_workgroup requires M > 0 and K > 0 multiple of 32");
        return false;
    }

    std::vector<uint32_t> w_q4(static_cast<size_t>(M) * (K / 8u), 0x89ABCDEFu);
    std::vector<float> scales(static_cast<size_t>(M) * (K / 32u), 0.05f);
    std::vector<float> x(K, 0.125f);
    std::vector<float> y(M, 0.0f);

    auto cleanup_synth_cache = [&]() {
        impl_->evict_cached_ptr(w_q4.data());
        impl_->evict_cached_ptr(scales.data());
    };

    constexpr int kIters = 5;
    std::vector<double> lat64;
    lat64.reserve(kIters);
    if (!matvec_q4_0_tiled4(w_q4.data(), scales.data(), x.data(), y.data(), M, K, nullptr, err, true)) {
        cleanup_synth_cache();
        return false;
    }
    for (int it = 0; it < kIters; ++it) {
        double t_us = 0.0;
        if (!matvec_q4_0_tiled4(w_q4.data(), scales.data(), x.data(), y.data(), M, K, &t_us, err, true)) {
            cleanup_synth_cache();
            return false;
        }
        lat64.push_back(t_us);
    }
    std::sort(lat64.begin(), lat64.end());
    const double w64_p50 = lat64[kIters / 2];

    double w128_p50 = 0.0;
    uint32_t winner = 64u;
    if (impl_->pipe_matvec_q4_0_tiled4_w128 != nullptr) {
        std::vector<double> lat128;
        lat128.reserve(kIters);
        if (matvec_q4_0_tiled4_w128(w_q4.data(), scales.data(), x.data(), y.data(), M, K, nullptr, err, true)) {
            bool ok128 = true;
            for (int it = 0; it < kIters; ++it) {
                double t_us = 0.0;
                if (!matvec_q4_0_tiled4_w128(w_q4.data(), scales.data(), x.data(), y.data(), M, K, &t_us, err, true)) {
                    ok128 = false;
                    break;
                }
                lat128.push_back(t_us);
            }
            if (ok128 && lat128.size() == static_cast<size_t>(kIters)) {
                std::sort(lat128.begin(), lat128.end());
                w128_p50 = lat128[kIters / 2];
                if (w128_p50 > 0.0 && w128_p50 < w64_p50) {
                    winner = 128u;
                }
            }
        }
    }

    cleanup_synth_cache();
    impl_->autotuned_q4_wg = winner;
    impl_->active_q4_wg = winner;
    if (wave64_us) *wave64_us = w64_p50;
    if (wave128_us) *wave128_us = w128_p50;
    return true;
}

bool VulkanComputeBackend::matvec_f16(const uint32_t* packed_f16x2,
                                      const float* x, float* y,
                                      uint32_t M, uint32_t K,
                                      double* gpu_us, std::string* err,
                                      bool cache_weights) {
    if (M == 0 || K == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!packed_f16x2 || !x || !y) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::matvec_f16");
        return false;
    }
    if (K % 2u != 0u) {
        set_error(err, "VulkanComputeBackend::matvec_f16 requires K to be even");
        return false;
    }
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(M) * (K / 2u) * sizeof(uint32_t);
    const VkDeviceSize bytes_x = static_cast<VkDeviceSize>(K) * sizeof(float);
    const VkDeviceSize bytes_y = static_cast<VkDeviceSize>(M) * sizeof(float);
    const uint32_t pc[2] = {M, K};
    const BufferBinding bindings[3] = {
        {packed_f16x2, nullptr, bytes_w, cache_weights},
        {x, nullptr, bytes_x, false},
        {nullptr, y, bytes_y, false},
    };
    const uint32_t gx = std::min(M, 32768u);
    const uint32_t gy = (M + 32767u) / 32768u;
    return impl_->dispatch_kernel(KernelId::MatVecF16, bindings, 3,
                                  pc, sizeof(pc), gx, gy, 1, gpu_us, err);
}

bool VulkanComputeBackend::matvec_q4_0_batch(const Q4_0BatchItem* items, uint32_t count,
                                             const float* x, uint32_t K,
                                             double* gpu_us, std::string* err,
                                             bool cache_weights) {
    if (count == 0u || K == 0u) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!items || !x) {
        set_error(err, "Null pointer passed to matvec_q4_0_batch");
        return false;
    }
    if (K % 32u != 0u || count > 4u) {
        set_error(err, "matvec_q4_0_batch requires K%32==0 and 1..4 items");
        return false;
    }
    BufferBinding wb[4]{}, sb[4]{};
    float* outs[4]{};
    uint32_t Ms[4]{};
    bool all_wide = true;
    for (uint32_t b = 0; b < count; ++b) {
        if (!items[b].packed_q4 || !items[b].scales || !items[b].y || items[b].M == 0u) {
            set_error(err, "Invalid Q4_0BatchItem");
            return false;
        }
        Ms[b] = items[b].M;
        if (Ms[b] < 1536u) {
            all_wide = false;
        }
        outs[b] = items[b].y;
        wb[b] = {items[b].packed_q4, nullptr,
                 static_cast<VkDeviceSize>(items[b].M) * (K / 8u) * sizeof(uint32_t), cache_weights};
        sb[b] = {items[b].scales, nullptr,
                 static_cast<VkDeviceSize>(items[b].M) * (K / 32u) * sizeof(float), cache_weights};
    }
    KernelId kernel = KernelId::MatVecQ4_0;
    if (impl_->supports_subgroup_arithmetic && (K % 32u) == 0u && all_wide) {
        if (impl_->active_q4_wg == 128u && impl_->pipe_matvec_q4_0_tiled4_w128 != nullptr) {
            kernel = KernelId::MatVecQ4_0Tiled4W128;
        } else if (impl_->pipe_matvec_q4_0_tiled4 != nullptr) {
            kernel = KernelId::MatVecQ4_0Tiled4;
        }
    }
    return impl_->dispatch_matvec_batch(kernel, wb, sb, outs, Ms, count, x, K, gpu_us, err);
}

bool VulkanComputeBackend::matmul_q4_0_batched(const uint32_t* packed_q4, const float* scales,
                                               const float* x_batch, float* y_batch,
                                               uint32_t batch_tokens, uint32_t rows,
                                               uint32_t cols, uint32_t pad_cols,
                                               std::string* err, double* gpu_us,
                                               bool cache_weights) {
    if (batch_tokens == 0u || rows == 0u || cols == 0u) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!packed_q4 || !scales || !x_batch || !y_batch) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::matmul_q4_0_batched");
        return false;
    }
    if (pad_cols < cols || pad_cols == 0u || (pad_cols % 32u) != 0u) {
        set_error(err, "VulkanComputeBackend::matmul_q4_0_batched requires pad_cols >= cols and pad_cols % 32 == 0");
        return false;
    }
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(rows) * (pad_cols / 8u) * sizeof(uint32_t);
    const VkDeviceSize bytes_s = static_cast<VkDeviceSize>(rows) * (pad_cols / 32u) * sizeof(float);
    const uint32_t gx = std::min(rows, 32768u);
    const uint32_t gy = (rows + 32767u) / 32768u;

    double total_us = 0.0;
    for (uint32_t b0 = 0; b0 < batch_tokens; b0 += 16u) {
        const uint32_t bc = std::min(16u, batch_tokens - b0);
        const VkDeviceSize bytes_x = static_cast<VkDeviceSize>(bc) * cols * sizeof(float);
        const VkDeviceSize bytes_y = static_cast<VkDeviceSize>(bc) * rows * sizeof(float);
        const uint32_t pc[4] = {bc, rows, cols, pad_cols};
        const BufferBinding bindings[4] = {
            {packed_q4, nullptr, bytes_w, cache_weights},
            {scales, nullptr, bytes_s, cache_weights},
            {x_batch + static_cast<size_t>(b0) * cols, nullptr, bytes_x, false},
            {nullptr, y_batch + static_cast<size_t>(b0) * rows, bytes_y, false},
        };
        double chunk_us = 0.0;
        if (!impl_->dispatch_kernel(KernelId::MatMulQ4_0Batched, bindings, 4,
                                    pc, sizeof(pc), gx, gy, 1,
                                    gpu_us ? &chunk_us : nullptr, err)) {
            return false;
        }
        total_us += chunk_us;
    }
    if (gpu_us) {
        *gpu_us = total_us;
    }
    return true;
}

bool VulkanComputeBackend::matvec_q8_0_batch(const Q8_0BatchItem* items, uint32_t count,
                                             const float* x, uint32_t K,
                                             double* gpu_us, std::string* err,
                                             bool cache_weights) {
    if (count == 0u || K == 0u) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!items || !x) {
        set_error(err, "Null pointer passed to matvec_q8_0_batch");
        return false;
    }
    if (K % 32u != 0u || count > 4u) {
        set_error(err, "matvec_q8_0_batch requires K%32==0 and 1..4 items");
        return false;
    }
    BufferBinding wb[4]{}, sb[4]{};
    float* outs[4]{};
    uint32_t Ms[4]{};
    for (uint32_t b = 0; b < count; ++b) {
        if (!items[b].packed_i8 || !items[b].scales || !items[b].y || items[b].M == 0u) {
            set_error(err, "Invalid Q8_0BatchItem");
            return false;
        }
        Ms[b] = items[b].M;
        outs[b] = items[b].y;
        wb[b] = {items[b].packed_i8, nullptr,
                 static_cast<VkDeviceSize>(items[b].M) * (K / 4u) * sizeof(int32_t), cache_weights};
        sb[b] = {items[b].scales, nullptr,
                 static_cast<VkDeviceSize>(items[b].M) * (K / 32u) * sizeof(float), cache_weights};
    }
    return impl_->dispatch_matvec_batch(KernelId::MatVecQ8_0, wb, sb, outs, Ms, count, x, K, gpu_us, err);
}

bool VulkanComputeBackend::conv2d_nchw(const float* input, const float* weight, const float* bias, float* out,
                                       uint32_t N, uint32_t C_in, uint32_t H_in, uint32_t W_in,
                                       uint32_t C_out, uint32_t KH, uint32_t KW,
                                       uint32_t stride_h, uint32_t stride_w,
                                       uint32_t pad_h, uint32_t pad_w,
                                       double* gpu_us, std::string* err) {
    if (stride_h == 0 || stride_w == 0 || KH == 0 || KW == 0) {
        set_error(err, "Invalid stride or kernel size in VulkanComputeBackend::conv2d_nchw");
        return false;
    }
    if (H_in + 2u * pad_h < KH || W_in + 2u * pad_w < KW) {
        set_error(err, "Kernel size exceeds padded input dimensions in conv2d_nchw");
        return false;
    }
    const uint32_t H_out = (H_in + 2u * pad_h - KH) / stride_h + 1u;
    const uint32_t W_out = (W_in + 2u * pad_w - KW) / stride_w + 1u;
    if (N == 0 || C_in == 0 || C_out == 0 || H_out == 0 || W_out == 0) {
        if (gpu_us) *gpu_us = 0.0;
        return true;
    }
    if (!input || !weight || !out) {
        set_error(err, "Null pointer passed to VulkanComputeBackend::conv2d_nchw");
        return false;
    }

    std::vector<float> zero_bias;
    const float* bias_ptr = bias;
    if (!bias_ptr) {
        zero_bias.assign(C_out, 0.0f);
        bias_ptr = zero_bias.data();
    }

    const VkDeviceSize bytes_in = static_cast<VkDeviceSize>(N) * C_in * H_in * W_in * sizeof(float);
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(C_out) * C_in * KH * KW * sizeof(float);
    const VkDeviceSize bytes_b = static_cast<VkDeviceSize>(C_out) * sizeof(float);
    const VkDeviceSize bytes_out = static_cast<VkDeviceSize>(N) * C_out * H_out * W_out * sizeof(float);

    struct PushConst {
        uint32_t N;
        uint32_t C_in;
        uint32_t H_in;
        uint32_t W_in;
        uint32_t C_out;
        uint32_t H_out;
        uint32_t W_out;
        uint32_t KH;
        uint32_t KW;
        uint32_t stride_h;
        uint32_t stride_w;
        uint32_t pad_h;
        uint32_t pad_w;
    } pc{N, C_in, H_in, W_in, C_out, H_out, W_out, KH, KW, stride_h, stride_w, pad_h, pad_w};

    const BufferBinding bindings[4] = {
        {input, nullptr, bytes_in},
        {weight, nullptr, bytes_w},
        {bias_ptr, nullptr, bytes_b},
        {nullptr, out, bytes_out},
    };
    const uint32_t total_out = N * C_out * H_out * W_out;
    const uint32_t gx = (total_out + 255u) / 256u;
    return impl_->dispatch_kernel(KernelId::Conv2D, bindings, 4,
                                  &pc, sizeof(pc), gx, 1, 1, gpu_us, err);
}

bool VulkanComputeBackend::graph_supported() {
    return impl_ && impl_->initialized;
}

void VulkanComputeBackend::graph_note_plan(const std::string& plan_id) {
    if (!impl_ || !impl_->initialized || impl_->graph_active) return;
    if (impl_->graph_plan_tag == plan_id) return;
    for (auto& kv : impl_->graph_buffers) impl_->destroy_buffer(kv.second.buf);
    impl_->graph_buffers.clear();
    for (auto& spare : impl_->graph_spare) impl_->destroy_buffer(spare);
    impl_->graph_spare.clear();
    impl_->graph_plan_tag = plan_id;
}

bool VulkanComputeBackend::graph_begin(std::string* err) {
    if (impl_) impl_->graph_profile.begin_ms = 0.0;
    ScopeTimer begin_timer{std::chrono::steady_clock::now(),
                           impl_ ? &impl_->graph_profile.begin_ms : nullptr};
    if (!impl_ || !impl_->initialized) {
        set_error(err, "VulkanComputeBackend is not initialized");
        return false;
    }
    Impl& d = *impl_;
    if (d.graph_active) {
        set_error(err, "graph_begin while another graph is recording");
        return false;
    }
    // Fresh descriptor sets per inference. Reusing them across submissions
    // crashed inside the Samsung Vulkan driver; allocating 102 sets from the
    // dedicated graph pool costs under a millisecond, so correctness wins.
    if (vkResetDescriptorPool(d.device, d.graph_desc_pool, 0) != VK_SUCCESS) {
        set_error(err, "vkResetDescriptorPool (graph) failed in graph_begin");
        return false;
    }
    if (vkResetCommandBuffer(d.cmd_buf, 0) != VK_SUCCESS) {
        set_error(err, "vkResetCommandBuffer failed in graph_begin");
        return false;
    }
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(d.cmd_buf, &begin) != VK_SUCCESS) {
        set_error(err, "vkBeginCommandBuffer failed in graph_begin");
        return false;
    }
    // Activation buffers of the previous inference are not valid for this one,
    // so recycle them into the spare pool. Within a run they stay valid: a
    // branched plan can flush to the CPU and resume on the GPU with a tensor the
    // device produced earlier, and recycling mid-run would erase that copy.
    for (auto it = d.graph_buffers.begin(); it != d.graph_buffers.end();) {
        if (!it->second.constant) {
            d.keep_spare(it->second.buf);
            it = d.graph_buffers.erase(it);
        } else {
            it->second.written = false;
            ++it;
        }
    }
    d.graph_profile.reset_timings();
    d.graph_active = true;
    d.graph_need_barrier = false;
    d.graph_profile.submit_ms = 0.0;
    return true;
}

bool VulkanComputeBackend::graph_conv(const float* input, const float* weight, const float* bias,
                                      float* out, uint32_t N, uint32_t C_in, uint32_t H_in,
                                      uint32_t W_in, uint32_t C_out, uint32_t KH, uint32_t KW,
                                      uint32_t stride_h, uint32_t stride_w, uint32_t pad_h,
                                      uint32_t pad_w, std::string* err) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_conv without graph_begin");
        return false;
    }
    if (!input || !weight || !out) {
        set_error(err, "Null pointer passed to graph_conv");
        return false;
    }
    if (H_in + 2u * pad_h < KH || W_in + 2u * pad_w < KW) {
        set_error(err, "Kernel exceeds padded input in graph_conv");
        return false;
    }
    std::vector<float> zero_bias;
    const float* bias_ptr = bias;
    if (!bias_ptr) {
        zero_bias.assign(C_out, 0.0f);
        bias_ptr = zero_bias.data();
    }
    const uint32_t H_out = (H_in + 2u * pad_h - KH) / stride_h + 1u;
    const uint32_t W_out = (W_in + 2u * pad_w - KW) / stride_w + 1u;
    const VkDeviceSize bytes_in = static_cast<VkDeviceSize>(N) * C_in * H_in * W_in * sizeof(float);
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(C_out) * C_in * KH * KW * sizeof(float);
    const VkDeviceSize bytes_b = static_cast<VkDeviceSize>(C_out) * sizeof(float);
    const VkDeviceSize bytes_out = static_cast<VkDeviceSize>(N) * C_out * H_out * W_out * sizeof(float);
    struct PushConst {
        uint32_t N, C_in, H_in, W_in, C_out, H_out, W_out, KH, KW, stride_h, stride_w, pad_h, pad_w;
    } pc{N, C_in, H_in, W_in, C_out, H_out, W_out, KH, KW, stride_h, stride_w, pad_h, pad_w};
    const void* hosts[4] = {input, weight, bias_ptr, out};
    const VkDeviceSize sizes[4] = {bytes_in, bytes_w, bytes_b, bytes_out};
    const bool constants[4] = {false, true, true, false};
    // Four output pixels per invocation, one output row per tile, so the
    // dispatch count is N * C_out * H_out * ceil(W_out / 4).
    const uint32_t tasks = conv_dispatch::tiled_invocations(N, C_out, H_out, W_out);
    const uint32_t gx = conv_dispatch::workgroups(tasks);
    if (!impl_->graph_record(KernelId::Conv2DTiled, hosts, sizes, constants, 4, 0b1000u, &pc, sizeof(pc), gx,
                             err)) {
        return false;
    }
    impl_->graph_buffers[out].written = true;
    return true;
}

bool VulkanComputeBackend::graph_conv_depthwise(const float* input, const float* weight,
                                                const float* bias, float* out, uint32_t N,
                                                uint32_t C, uint32_t H_in, uint32_t W_in,
                                                uint32_t KH, uint32_t KW, uint32_t stride_h,
                                                uint32_t stride_w, uint32_t pad_h, uint32_t pad_w,
                                                std::string* err) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_conv_depthwise without graph_begin");
        return false;
    }
    if (!input || !weight || !out || C == 0u || KH == 0u || KW == 0u || stride_h == 0u ||
        stride_w == 0u) {
        set_error(err, "Invalid arguments in graph_conv_depthwise");
        return false;
    }
    if (H_in + 2u * pad_h < KH || W_in + 2u * pad_w < KW) {
        set_error(err, "Kernel exceeds padded input in graph_conv_depthwise");
        return false;
    }
    const uint32_t H_out = (H_in + 2u * pad_h - KH) / stride_h + 1u;
    const uint32_t W_out = (W_in + 2u * pad_w - KW) / stride_w + 1u;
    std::vector<float> zero_bias;
    const float* bias_ptr = bias;
    if (!bias_ptr) {
        zero_bias.assign(C, 0.0f);
        bias_ptr = zero_bias.data();
    }
    const VkDeviceSize bytes_in = static_cast<VkDeviceSize>(N) * C * H_in * W_in * sizeof(float);
    const VkDeviceSize bytes_w = static_cast<VkDeviceSize>(C) * KH * KW * sizeof(float);
    const VkDeviceSize bytes_b = static_cast<VkDeviceSize>(C) * sizeof(float);
    const VkDeviceSize bytes_out = static_cast<VkDeviceSize>(N) * C * H_out * W_out * sizeof(float);
    struct PushConst {
        uint32_t N, C_in, H_in, W_in, C_out, H_out, W_out, KH, KW, stride_h, stride_w, pad_h, pad_w;
    } pc{N, C, H_in, W_in, C, H_out, W_out, KH, KW, stride_h, stride_w, pad_h, pad_w};
    const void* hosts[4] = {input, weight, bias_ptr, out};
    const VkDeviceSize sizes[4] = {bytes_in, bytes_w, bytes_b, bytes_out};
    const bool constants[4] = {false, true, true, false};
    const uint32_t tasks = conv_dispatch::depthwise_invocations(N, C, H_out, W_out);
    const uint32_t gx = conv_dispatch::workgroups(tasks);
    if (!impl_->graph_record(KernelId::Conv2DDepthwise, hosts, sizes, constants, 4, 0b1000u, &pc, sizeof(pc),
                             gx, err)) {
        return false;
    }
    impl_->graph_buffers[out].written = true;
    return true;
}

bool VulkanComputeBackend::graph_relu(const float* in, float* out, size_t count,
                                      std::string* err) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_relu without graph_begin");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(count);
    const void* hosts[2] = {in, out};
    const VkDeviceSize sizes[2] = {count * sizeof(float), count * sizeof(float)};
    const bool constants[2] = {false, false};
    if (!impl_->graph_record(KernelId::Relu, hosts, sizes, constants, 2, 0b10u, &n, sizeof(n),
                             (n + 255u) / 256u, err)) {
        return false;
    }
    impl_->graph_buffers[out].written = true;
    return true;
}

bool VulkanComputeBackend::graph_add(const float* a, const float* b, float* out, size_t count,
                                     std::string* err) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_add without graph_begin");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(count);
    const void* hosts[3] = {a, b, out};
    const VkDeviceSize sizes[3] = {count * sizeof(float), count * sizeof(float),
                                   count * sizeof(float)};
    const bool constants[3] = {false, false, false};
    if (!impl_->graph_record(KernelId::Add, hosts, sizes, constants, 3, 0b100u, &n, sizeof(n),
                             (n + 255u) / 256u, err)) {
        return false;
    }
    impl_->graph_buffers[out].written = true;
    return true;
}

bool VulkanComputeBackend::graph_softmax(const float* in, float* out, uint32_t rows,
                                         uint32_t cols, std::string* err) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_softmax without graph_begin");
        return false;
    }
    const uint32_t pc[2] = {rows, cols};
    const void* hosts[2] = {in, out};
    const VkDeviceSize sizes[2] = {static_cast<VkDeviceSize>(rows) * cols * sizeof(float),
                                   static_cast<VkDeviceSize>(rows) * cols * sizeof(float)};
    const bool constants[2] = {false, false};
    if (!impl_->graph_record(KernelId::Softmax, hosts, sizes, constants, 2, 0b10u, pc, sizeof(pc), rows,
                             err)) {
        return false;
    }
    impl_->graph_buffers[out].written = true;
    return true;
}

bool VulkanComputeBackend::graph_matmul(const float* a, const float* b, float* c, uint32_t M,
                                        uint32_t N, uint32_t K, bool b_is_constant,
                                        std::string* err) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_matmul without graph_begin");
        return false;
    }
    const uint32_t pc[3] = {M, N, K};
    const void* hosts[3] = {a, b, c};
    const VkDeviceSize sizes[3] = {static_cast<VkDeviceSize>(M) * K * sizeof(float),
                                   static_cast<VkDeviceSize>(K) * N * sizeof(float),
                                   static_cast<VkDeviceSize>(M) * N * sizeof(float)};
    const bool constants[3] = {false, b_is_constant, false};
    const uint32_t gx = (M * N + 255u) / 256u;
    if (!impl_->graph_record(KernelId::MatMul, hosts, sizes, constants, 3, 0b100u, pc, sizeof(pc), gx,
                             err)) {
        return false;
    }
    impl_->graph_buffers[c].written = true;
    return true;
}

bool VulkanComputeBackend::graph_end(std::string* err, const std::vector<const void*>* host_needed) {
    if (!impl_ || !impl_->graph_active) {
        set_error(err, "graph_end without graph_begin");
        return false;
    }
    Impl& d = *impl_;
    if (vkEndCommandBuffer(d.cmd_buf) != VK_SUCCESS) {
        set_error(err, "vkEndCommandBuffer failed in graph_end");
        return false;
    }
    vkResetFences(d.device, 1, &d.fence);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &d.cmd_buf;
    const auto t0 = std::chrono::steady_clock::now();
    if (vkQueueSubmit(d.queue, 1, &submit, d.fence) != VK_SUCCESS) {
        set_error(err, "vkQueueSubmit failed in graph_end");
        return false;
    }
    if (vkWaitForFences(d.device, 1, &d.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        set_error(err, "vkWaitForFences failed in graph_end");
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    d.graph_profile.submit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto read_start = std::chrono::steady_clock::now();
    const bool has_needed_list = host_needed != nullptr;
    const void* const* needed_list =
        has_needed_list && !host_needed->empty() ? host_needed->data() : nullptr;
    const size_t needed_count = has_needed_list ? host_needed->size() : 0;
    for (auto& kv : d.graph_buffers) {
        if (!kv.second.written || !kv.second.buf.mapped) continue;
        if (!graph_readback_included(kv.first, needed_list, needed_count, has_needed_list)) continue;
        std::memcpy(const_cast<void*>(kv.first), kv.second.buf.mapped,
                    static_cast<size_t>(kv.second.bytes));
    }
    d.graph_profile.readback_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - read_start)
                              .count();
    if (std::getenv("EXYNOVA_ONNX_TRACE")) {
        std::fprintf(stderr,
                     "[graph] submit %.2f ms allocs %u spare %zu record %.2f read %.2f begin %.2f "
                     "sets %u up %.1f MB\n",
                     d.graph_profile.submit_ms, d.graph_profile.allocs, d.graph_spare.size(), d.graph_profile.record_ms,
                     d.graph_profile.readback_ms, d.graph_profile.begin_ms, d.graph_profile.set_updates,
                     static_cast<double>(d.graph_profile.upload_bytes) / (1024.0 * 1024.0));
    }
    // Keep the activation buffers alive until the next graph_begin: a branched
    // plan may resume on the GPU after this flush. graph_begin recycles them.
    for (auto& kv : d.graph_buffers) kv.second.written = false;
    d.graph_profile.allocs = 0;
    d.graph_active = false;
    d.graph_need_barrier = false;
    return true;
}

#endif  // EXYNOVA_ANDROID

}  // namespace gpu
}  // namespace exynova

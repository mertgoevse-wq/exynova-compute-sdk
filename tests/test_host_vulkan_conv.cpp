// Licensed under the Apache License, Version 2.0
//
// Runs the two compiled conv kernels on this machine's real Vulkan device and
// compares the result with the scalar reference. This is the step that the
// shader source alone cannot prove: the SPIR-V in
// backends/vulkan/generated/shaders_spv.h is executed by a driver, so any
// rounding or fusion the compiler applies shows up in the comparison.
//
// The test is self-contained: it loads vulkan-1.dll at runtime (no import
// library), creates a headless compute device, and skips cleanly with exit 0
// when the host has no Vulkan device. Bindings and push constants mirror the
// .comp files.

#include "../backends/vulkan/generated/shaders_spv.h"

#include <windows.h>

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
PFN_vkGetPhysicalDeviceMemoryProperties g_mem_props = nullptr;

void check(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
    if (!cond) ++g_failures;
}

struct Shape {
    uint32_t n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw;
    uint32_t h_out() const { return (h + 2 * ph - kh) / sh + 1; }
    uint32_t w_out() const { return (w + 2 * pw - kw) / sw + 1; }
};

std::vector<float> make_tensor(size_t count, uint32_t seed) {
    std::vector<float> v(count);
    uint32_t s = seed * 1664525u + 1013904223u;
    for (size_t i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = static_cast<float>(static_cast<int>(s >> 24) - 128) / 64.0f;
    }
    return v;
}

std::vector<float> conv_ref(const Shape& s, const std::vector<float>& x,
                            const std::vector<float>& w, const std::vector<float>& b,
                            uint32_t group) {
    const uint32_t per_group = s.c_out / group;
    std::vector<float> y(static_cast<size_t>(s.n) * s.c_out * s.h_out() * s.w_out());
    for (uint32_t n = 0; n < s.n; ++n) {
        for (uint32_t oc = 0; oc < s.c_out; ++oc) {
            const uint32_t g = oc / per_group;
            const uint32_t c0 = g * (s.c_in / group);
            float* plane = y.data() + (static_cast<size_t>(n) * s.c_out + oc) * s.h_out() * s.w_out();
            for (uint32_t oh = 0; oh < s.h_out(); ++oh) {
                for (uint32_t ow = 0; ow < s.w_out(); ++ow) {
                    float acc = b[oc];
                    for (uint32_t ic = 0; ic < s.c_in / group; ++ic) {
                        const float* xplane =
                            x.data() + (static_cast<size_t>(n) * s.c_in + c0 + ic) * s.h * s.w;
                        const float* wc = w.data() + (static_cast<size_t>(oc) * (s.c_in / group) + ic) *
                                                       s.kh * s.kw;
                        for (uint32_t kh = 0; kh < s.kh; ++kh) {
                            const int ih = static_cast<int>(oh * s.sh + kh) - static_cast<int>(s.ph);
                            if (ih < 0 || ih >= static_cast<int>(s.h)) continue;
                            for (uint32_t kw = 0; kw < s.kw; ++kw) {
                                const int iw = static_cast<int>(ow * s.sw + kw) - static_cast<int>(s.pw);
                                if (iw < 0 || iw >= static_cast<int>(s.w)) continue;
                                acc += xplane[static_cast<size_t>(ih) * s.w + iw] * wc[kh * s.kw + kw];
                            }
                        }
                    }
                    plane[static_cast<size_t>(oh) * s.w_out() + ow] = acc;
                }
            }
        }
    }
    return y;
}

struct Push {
    uint32_t N, C_in, H_in, W_in, C_out, H_out, W_out, KH, KW, stride_h, stride_w, pad_h, pad_w;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Ctx {
    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements buffer_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkCreateShaderModule create_shader = nullptr;
    PFN_vkCreateComputePipelines create_pipelines = nullptr;
    PFN_vkCreateDescriptorPool create_desc_pool = nullptr;
    PFN_vkAllocateDescriptorSets alloc_desc_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_desc_sets = nullptr;
    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd_buffers = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd = nullptr;
    PFN_vkEndCommandBuffer end_cmd = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_desc = nullptr;
    PFN_vkCmdPushConstants cmd_push = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
};

template <typename T>
T load_device(Ctx& c, const char* name) {
    return reinterpret_cast<T>(c.gdpa(c.dev, name));
}

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties props{};
    g_mem_props(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

Buffer make_buffer(Ctx& c, VkDeviceSize size, const void* data) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (c.create_buffer(c.dev, &info, nullptr, &b.buffer) != VK_SUCCESS) return b;
    VkMemoryRequirements req{};
    c.buffer_requirements(c.dev, b.buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_memory_type(c.phys, req.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (c.allocate_memory(c.dev, &alloc, nullptr, &b.memory) != VK_SUCCESS) return b;
    c.bind_buffer(c.dev, b.buffer, b.memory, 0);
    c.map_memory(c.dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped);
    if (data && b.mapped) std::memcpy(b.mapped, data, static_cast<size_t>(size));
    return b;
}

VkPipeline make_pipeline(Ctx& c, const uint32_t* spv, size_t words) {
    VkShaderModuleCreateInfo mod_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mod_info.codeSize = words * sizeof(uint32_t);
    mod_info.pCode = spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (c.create_shader(c.dev, &mod_info, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = c.pipe_layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    c.create_pipelines(c.dev, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    return pipeline;
}

bool run_kernel(Ctx& c, VkPipeline pipeline, const std::vector<float>& x,
                const std::vector<float>& w, const std::vector<float>& b, uint32_t tasks,
                const Push& pc, std::vector<float>& out) {
    const VkDeviceSize bytes_x = x.size() * sizeof(float);
    const VkDeviceSize bytes_w = w.size() * sizeof(float);
    const VkDeviceSize bytes_b = b.size() * sizeof(float);
    const VkDeviceSize bytes_y = out.size() * sizeof(float);
    Buffer bx = make_buffer(c, bytes_x, x.data());
    Buffer bw = make_buffer(c, bytes_w, w.data());
    Buffer bb = make_buffer(c, bytes_b, b.data());
    Buffer by = make_buffer(c, bytes_y, nullptr);
    if (!bx.buffer || !bw.buffer || !bb.buffer || !by.buffer) return false;

    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = c.desc_pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &c.set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (c.alloc_desc_sets(c.dev, &alloc, &set) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo infos[4] = {{bx.buffer, 0, VK_WHOLE_SIZE},
                                       {bw.buffer, 0, VK_WHOLE_SIZE},
                                       {bb.buffer, 0, VK_WHOLE_SIZE},
                                       {by.buffer, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet writes[4];
    for (int i = 0; i < 4; ++i) {
        writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    c.update_desc_sets(c.dev, 4, writes, 0, nullptr);

    VkCommandBufferAllocateInfo cmd_alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_alloc.commandPool = c.cmd_pool;
    cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (c.alloc_cmd_buffers(c.dev, &cmd_alloc, &cmd) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    c.begin_cmd(cmd, &begin);
    c.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    c.cmd_bind_desc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_layout, 0, 1, &set, 0, nullptr);
    c.cmd_push(cmd, c.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &pc);
    c.cmd_dispatch(cmd, (tasks + 255u) / 256u, 1, 1);
    c.end_cmd(cmd);

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    if (c.queue_submit(c.queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    c.queue_wait(c.queue);

    std::memcpy(out.data(), by.mapped, static_cast<size_t>(bytes_y));
    return true;
}

bool init(Ctx& c) {
    HMODULE dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) return false;
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
    if (!gipa) return false;
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    if (!create_instance) return false;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "exynova host conv check";
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo inst_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    inst_info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (create_instance(&inst_info, nullptr, &instance) != VK_SUCCESS) return false;

    auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        gipa(instance, "vkEnumeratePhysicalDevices"));
    uint32_t count = 0;
    if (!enumerate || enumerate(instance, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkPhysicalDevice> devices(count);
    enumerate(instance, &count, devices.data());

    auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        gipa(instance, "vkGetPhysicalDeviceProperties"));
    auto get_queues = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    c.phys = devices[0];
    bool found = false;
    for (VkPhysicalDevice dev : devices) {
        uint32_t qcount = 0;
        get_queues(dev, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(qcount);
        get_queues(dev, &qcount, queues.data());
        for (uint32_t i = 0; i < qcount; ++i) {
            if (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                c.phys = dev;
                c.family = i;
                found = true;
                break;
            }
        }
        if (found) break;
    }
    if (!found) return false;

    VkPhysicalDeviceProperties props{};
    get_props(c.phys, &props);
    std::printf("device: %s (API %u.%u.%u)\n", props.deviceName,
                VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                VK_VERSION_PATCH(props.apiVersion));

    g_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        gipa(instance, "vkGetPhysicalDeviceMemoryProperties"));

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = c.family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo dev_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    auto create_device = reinterpret_cast<PFN_vkCreateDevice>(gipa(instance, "vkCreateDevice"));
    if (!create_device || create_device(c.phys, &dev_info, nullptr, &c.dev) != VK_SUCCESS) return false;
    c.gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(instance, "vkGetDeviceProcAddr"));
    auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(c.gdpa(c.dev, "vkGetDeviceQueue"));
    get_queue(c.dev, c.family, 0, &c.queue);

    c.create_buffer = load_device<PFN_vkCreateBuffer>(c, "vkCreateBuffer");
    c.buffer_requirements =
        load_device<PFN_vkGetBufferMemoryRequirements>(c, "vkGetBufferMemoryRequirements");
    c.allocate_memory = load_device<PFN_vkAllocateMemory>(c, "vkAllocateMemory");
    c.bind_buffer = load_device<PFN_vkBindBufferMemory>(c, "vkBindBufferMemory");
    c.map_memory = load_device<PFN_vkMapMemory>(c, "vkMapMemory");
    c.create_shader = load_device<PFN_vkCreateShaderModule>(c, "vkCreateShaderModule");
    c.create_pipelines = load_device<PFN_vkCreateComputePipelines>(c, "vkCreateComputePipelines");
    c.create_desc_pool = load_device<PFN_vkCreateDescriptorPool>(c, "vkCreateDescriptorPool");
    c.alloc_desc_sets = load_device<PFN_vkAllocateDescriptorSets>(c, "vkAllocateDescriptorSets");
    c.update_desc_sets = load_device<PFN_vkUpdateDescriptorSets>(c, "vkUpdateDescriptorSets");
    c.create_cmd_pool = load_device<PFN_vkCreateCommandPool>(c, "vkCreateCommandPool");
    c.alloc_cmd_buffers = load_device<PFN_vkAllocateCommandBuffers>(c, "vkAllocateCommandBuffers");
    c.begin_cmd = load_device<PFN_vkBeginCommandBuffer>(c, "vkBeginCommandBuffer");
    c.end_cmd = load_device<PFN_vkEndCommandBuffer>(c, "vkEndCommandBuffer");
    c.cmd_bind_pipeline = load_device<PFN_vkCmdBindPipeline>(c, "vkCmdBindPipeline");
    c.cmd_bind_desc = load_device<PFN_vkCmdBindDescriptorSets>(c, "vkCmdBindDescriptorSets");
    c.cmd_push = load_device<PFN_vkCmdPushConstants>(c, "vkCmdPushConstants");
    c.cmd_dispatch = load_device<PFN_vkCmdDispatch>(c, "vkCmdDispatch");
    c.queue_submit = load_device<PFN_vkQueueSubmit>(c, "vkQueueSubmit");
    c.queue_wait = load_device<PFN_vkQueueWaitIdle>(c, "vkQueueWaitIdle");

    VkDescriptorSetLayoutBinding bindings[4];
    for (int i = 0; i < 4; ++i) {
        bindings[i] = VkDescriptorSetLayoutBinding{};
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 4;
    layout_info.pBindings = bindings;
    auto create_layout = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(
        c.gdpa(c.dev, "vkCreateDescriptorSetLayout"));
    create_layout(c.dev, &layout_info, nullptr, &c.set_layout);

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = sizeof(Push);
    VkPipelineLayoutCreateInfo pipe_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipe_info.setLayoutCount = 1;
    pipe_info.pSetLayouts = &c.set_layout;
    pipe_info.pushConstantRangeCount = 1;
    pipe_info.pPushConstantRanges = &range;
    auto create_pipe_layout = reinterpret_cast<PFN_vkCreatePipelineLayout>(
        c.gdpa(c.dev, "vkCreatePipelineLayout"));
    create_pipe_layout(c.dev, &pipe_info, nullptr, &c.pipe_layout);

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 32;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    c.create_desc_pool(c.dev, &pool_info, nullptr, &c.desc_pool);

    VkCommandPoolCreateInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmd_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmd_info.queueFamilyIndex = c.family;
    c.create_cmd_pool(c.dev, &cmd_info, nullptr, &c.cmd_pool);
    return true;
}

void compare(const std::string& name, const std::vector<float>& ref, const std::vector<float>& got) {
    bool equal = ref.size() == got.size() &&
                 std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
    double max_diff = 0.0;
    size_t first_bad = 0;
    bool any = false;
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
        const double d = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        if (d > max_diff) max_diff = d;
        if (d != 0.0 && !any) {
            any = true;
            first_bad = i;
        }
    }
    if (!equal) {
        std::printf("  first difference at %zu: ref=%.9g gpu=%.9g (max |diff| %.3g)\n", first_bad,
                    static_cast<double>(ref[first_bad]), static_cast<double>(got[first_bad]),
                    max_diff);
    }
    check(equal, name + " gpu output bit-identical to scalar reference");
}

void run_case(Ctx& c, const std::string& name, const Shape& s, uint32_t group, bool depthwise) {
    auto x = make_tensor(static_cast<size_t>(s.n) * s.c_in * s.h * s.w, 21);
    auto w = make_tensor(depthwise ? static_cast<size_t>(s.c_out) * s.kh * s.kw
                                   : static_cast<size_t>(s.c_out) * s.c_in * s.kh * s.kw,
                         22);
    auto b = make_tensor(s.c_out, 23);
    auto ref = conv_ref(s, x, w, b, group);
    std::vector<float> got(ref.size(), 0.0f);
    Push pc{s.n,   s.c_in,   s.h,     s.w,     s.c_out, s.h_out(),
            s.w_out(), s.kh, s.kw, s.sh, s.sw, s.ph, s.pw};
    const uint32_t tasks = depthwise
                               ? s.n * s.c_out * s.h_out() * s.w_out()
                               : s.n * s.c_out * s.h_out() * ((s.w_out() + 3u) / 4u);
    const uint32_t* spv = depthwise ? exynova::gpu::spv::kShader_conv2d_depthwise_f32
                                    : exynova::gpu::spv::kShader_conv2d_f32_tiled;
    const size_t words = depthwise
                             ? sizeof(exynova::gpu::spv::kShader_conv2d_depthwise_f32) /
                                   sizeof(uint32_t)
                             : sizeof(exynova::gpu::spv::kShader_conv2d_f32_tiled) / sizeof(uint32_t);
    VkPipeline pipeline = make_pipeline(c, spv, words);
    if (!pipeline) {
        check(false, name + " pipeline creation");
        return;
    }
    if (!run_kernel(c, pipeline, x, w, b, tasks, pc, got)) {
        check(false, name + " dispatch");
        return;
    }
    compare(name, ref, got);
}

}  // namespace

int main() {
    Ctx c;
    if (!init(c)) {
        std::printf("SKIP no Vulkan compute device on this host\n");
        return 0;
    }
    // Depthwise 3x3 s1 p1, MobileNet-like channel count.
    run_case(c, "depthwise 3x3 s1 p1", {1, 8, 7, 5, 8, 3, 3, 1, 1, 1, 1}, 8, true);
    // Depthwise stride 2.
    run_case(c, "depthwise 3x3 s2 p1", {1, 4, 9, 9, 4, 3, 3, 2, 2, 1, 1}, 4, true);
    // General conv, W_out = 5 is not a multiple of the 4-pixel tile.
    run_case(c, "general 3x3 s2 p1 W_out=5", {1, 3, 8, 10, 5, 3, 3, 2, 2, 1, 1}, 1, false);
    // 1x1 pointwise.
    run_case(c, "general 1x1", {1, 4, 3, 3, 6, 1, 1, 1, 1, 0, 0}, 1, false);
    // The shape MobileNet's first depthwise block actually dispatches.
    run_case(c, "depthwise 112x112 C=32", {1, 32, 112, 112, 32, 3, 3, 1, 1, 1, 1}, 32, true);
    // Batch 2 and a multi-row general conv, so N and H both vary.
    run_case(c, "depthwise N=2", {2, 8, 7, 5, 8, 3, 3, 1, 1, 1, 1}, 8, true);
    run_case(c, "general 3x3 s1 p1 N=2 C=8", {2, 8, 6, 17, 4, 3, 3, 1, 1, 1, 1}, 1, false);

    std::printf("%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}

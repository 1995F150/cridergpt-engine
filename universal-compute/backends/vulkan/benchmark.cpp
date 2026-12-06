// CriderGPT Universal Compute Engine FP32 Vulkan correctness benchmark.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <string>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
    require(argc == 3 || argc == 6, "Use shader device [input output dispatch_count]");
    const bool layer_run = argc == 6;
    std::ifstream shader(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff length = shader.tellg();
    require(length > 0 && length <= 64 * 1024 && length % 4 == 0, "Invalid SPIR-V");
    std::vector<uint32_t> code(static_cast<size_t>(length) / 4);
    shader.seekg(0);
    require(bool(shader.read(reinterpret_cast<char*>(code.data()), length)), "Reading SPIR-V failed");

    require(code.front() == 0x07230203, "Invalid SPIR-V magic");

    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    VkInstance instance;
    require(vkCreateInstance(&instance_info, nullptr, &instance) == VK_SUCCESS, "Vulkan unavailable");
    uint32_t count = 0;
    require(vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count > 0, "No GPU");
    std::vector<VkPhysicalDevice> devices(count);
    require(vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS, "Cannot enumerate devices");
    const unsigned long index = std::stoul(argv[2]);
    require(index < devices.size(), "Invalid physical device index");
    VkPhysicalDevice gpu = devices[index];
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(gpu, &properties);
    require(properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, "Selected Vulkan device is not a physical GPU");
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    uint32_t family = 0;
    while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
    require(family < count, "GPU has no compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    VkDevice device;
    require(vkCreateDevice(gpu, &device_info, nullptr, &device) == VK_SUCCESS, "Failed to open GPU");
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);

    std::ifstream input;
    uint32_t elements = 1411;
    uint32_t modes = 4;
    if (layer_run) {
        input.open(argv[3], std::ios::binary | std::ios::ate);
        const auto size = input.tellg();
        require(size > 0 && size <= 64 * 1024 * 1024 && size % sizeof(float) == 0,
                "Invalid layer buffer size");
        elements = static_cast<uint32_t>(size / sizeof(float));
        modes = std::stoul(argv[5]);
        require(modes >= 1 && modes <= 32, "Invalid dispatch count");
        input.seekg(0);
    }
    const VkDeviceSize bytes = elements * sizeof(float);
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = bytes;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buffer;
    require(vkCreateBuffer(device, &buffer_info, nullptr, &buffer) == VK_SUCCESS, "Failed to create buffer");
    VkMemoryRequirements requirement;
    vkGetBufferMemoryRequirements(device, buffer, &requirement);
    VkPhysicalDeviceMemoryProperties memory_properties;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory_properties);
    const auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t memory_type = 0;
    for (; memory_type < memory_properties.memoryTypeCount; ++memory_type) {
        if ((requirement.memoryTypeBits & (1u << memory_type)) &&
            (memory_properties.memoryTypes[memory_type].propertyFlags & flags) == flags) break;
    }
    require(memory_type < memory_properties.memoryTypeCount, "No coherent GPU buffer memory");
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirement.size;
    allocate.memoryTypeIndex = memory_type;
    VkDeviceMemory memory;
    require(vkAllocateMemory(device, &allocate, nullptr, &memory) == VK_SUCCESS, "Allocation failed");
    require(vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS, "Buffer bind failed");
    void* mapped;
    require(vkMapMemory(device, memory, 0, bytes, 0, &mapped) == VK_SUCCESS, "Buffer map failed");
    auto* data = static_cast<float*>(mapped);
    std::fill(data, data + elements, 0.0f);
    for (int i=0;i<256;++i) {
        data[i] = ((i % 17) - 8) / 16.0f;
        data[256+i] = ((i % 13) - 6) / 8.0f;
    }
    const float params[] = {0.25f, -0.125f, 0.375f, 0.25f, 0.5f, 0.375f, 0.5f, -0.25f, 0.125f};
    std::copy(params, params + 9, data + 1280);
    for (int i=0;i<8;++i) {
        data[1289+2*i] = (i-3) / 8.0f;
        data[1290+2*i] = ((i % 3)-1) / 4.0f;
        data[1305+i] = 0.625f + data[1289+2*i] * 0.5f;
    }

    if (layer_run)
        require(bool(input.read(reinterpret_cast<char*>(data), bytes)), "Layer buffer read failed");

    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 1;
    layout_info.pBindings = &binding;
    VkDescriptorSetLayout layout;
    require(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &layout) == VK_SUCCESS, "Descriptor layout failed");
    VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &layout;
    VkPushConstantRange operation{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &operation;
    VkPipelineLayout pipeline_layout;
    require(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout) == VK_SUCCESS, "Pipeline layout failed");
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    VkDescriptorPool pool;
    require(vkCreateDescriptorPool(device, &pool_info, nullptr, &pool) == VK_SUCCESS, "Descriptor pool failed");
    VkDescriptorSetAllocateInfo sets_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sets_info.descriptorPool = pool;
    sets_info.descriptorSetCount = 1;
    sets_info.pSetLayouts = &layout;
    VkDescriptorSet descriptors;
    require(vkAllocateDescriptorSets(device, &sets_info, &descriptors) == VK_SUCCESS, "Descriptor allocation failed");
    VkDescriptorBufferInfo memory_info{buffer, 0, bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptors;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &memory_info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_info.codeSize = code.size() * sizeof(uint32_t);
    shader_info.pCode = code.data();
    VkShaderModule module;
    require(vkCreateShaderModule(device, &shader_info, nullptr, &module) == VK_SUCCESS, "Shader creation failed");
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.layout = pipeline_layout;
    pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = "main";
    VkPipeline pipeline;
    require(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) == VK_SUCCESS, "Compute pipeline failed");

    VkCommandPoolCreateInfo commands_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    commands_info.queueFamilyIndex = family;
    VkCommandPool commands;
    require(vkCreateCommandPool(device, &commands_info, nullptr, &commands) == VK_SUCCESS, "Command pool failed");
    VkCommandBufferAllocateInfo command_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command_info.commandPool = commands;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    VkCommandBuffer command;
    require(vkAllocateCommandBuffers(device, &command_info, &command) == VK_SUCCESS, "Command buffer failed");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS, "Command recording failed");
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &descriptors, 0, nullptr);
    for (uint32_t mode=0; mode<modes; ++mode) {
        vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mode), &mode);
        vkCmdDispatch(command, layer_run ? 192 : (mode < 2 ? 4 : 1), 1, 1);
        VkMemoryBarrier between{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &between, 0, nullptr, 0, nullptr);
    }
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &barrier, 0, nullptr, 0, nullptr);
    require(vkEndCommandBuffer(command) == VK_SUCCESS, "Command recording failed");
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    require(vkCreateFence(device, &fence_info, nullptr, &fence) == VK_SUCCESS, "Fence failed");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    auto start = std::chrono::steady_clock::now();
    require(vkQueueSubmit(queue, 1, &submit, fence) == VK_SUCCESS, "GPU submit failed");
    require(vkWaitForFences(device, 1, &fence, VK_TRUE, 5'000'000'000) == VK_SUCCESS, "GPU compute timed out");

    const double elapsed_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::cout << "{\"pci_vendor_id\":" << properties.vendorID << ",\"pci_device_id\":"
              << properties.deviceID << ",\"submit_and_wait_ms\":" << elapsed_ms
              << ",\"buffer_bytes\":" << bytes;
    if (!layer_run) {
        std::cout << ",\"tensor\":[";
        for (uint32_t i=0;i<elements;++i) {
            require(std::isfinite(data[i]), "GPU output is nonfinite");
            std::cout << (i ? "," : "") << std::setprecision(9) << data[i];
        }
        std::cout << "]";
    } else {
        std::ofstream output(argv[4], std::ios::binary);
        require(bool(output.write(reinterpret_cast<const char*>(data), bytes)), "Layer buffer write failed");
    }
    std::cout << "}\n";
    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, module, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, layout, nullptr);
    vkUnmapMemory(device, memory);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}

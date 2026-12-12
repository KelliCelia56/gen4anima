// Same driver queries in an Android JNI namespace and as a standalone shell executable.
// All entry points are resolved from system sonames, without private vendor paths.
#define _GNU_SOURCE
#define CL_TARGET_OPENCL_VERSION 120
#define VK_NO_PROTOTYPES
#include <CL/cl.h>
#include <vulkan/vulkan_core.h>
#include <android/log.h>
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1000.0 * ts.tv_sec + ts.tv_nsec / 1e6;
}

static void info(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
#ifdef PROBE_JNI
    __android_log_vprint(ANDROID_LOG_INFO, "HexAnimaGPU", fmt, args);
#else
    vprintf(fmt, args);
    putchar('\n');
    fflush(stdout);
#endif
    va_end(args);
}

static void *library(const char *name, const char *symbol) {
    void *h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (!h) { info("dlopen %s failed: %s", name, dlerror()); return NULL; }
    Dl_info di = {0};
    if (dladdr(dlsym(h, symbol), &di)) info("dlopen %s OK path=%s", name, di.dli_fname);
    return h;
}

#define CL_FN(fn) __typeof__(&fn) p##fn = dlsym(lib, #fn); \
    if (!p##fn) { info(#fn " missing"); return 12; }
#define CL_CHECK(expr) do { cl_int rc = (expr); \
    if (rc != CL_SUCCESS) { info(#expr " rc=%d", rc); return 13; } } while (0)

static int opencl(void) {
    void *lib = library("libOpenCL.so", "clGetPlatformIDs");
    if (!lib) return 11;
    CL_FN(clGetPlatformIDs)
    CL_FN(clGetDeviceIDs)
    CL_FN(clGetDeviceInfo)
    CL_FN(clCreateContext)
    CL_FN(clReleaseContext)
    CL_FN(clCreateCommandQueue)
    CL_FN(clReleaseCommandQueue)
    cl_platform_id platform;
    cl_device_id dev;
    cl_uint platforms = 0, devices = 0;
    CL_CHECK(pclGetPlatformIDs(1, &platform, &platforms));
    if (!platforms) return 14;
    CL_CHECK(pclGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &dev, &devices));
    if (!devices) return 15;
    info("CL platforms=%u gpu_devices_on_first_platform=%u", platforms, devices);
    const cl_device_info keys[] = {CL_DEVICE_NAME, CL_DEVICE_VERSION, CL_DRIVER_VERSION,
                                   CL_DEVICE_OPENCL_C_VERSION, CL_DEVICE_EXTENSIONS};
    const char *labels[] = {"name", "version", "driver", "language", "extensions"};
    for (size_t i = 0; i < sizeof keys / sizeof *keys; i++) {
        char value[8192] = {0};
        CL_CHECK(pclGetDeviceInfo(dev, keys[i], sizeof value, value, NULL));
        if (keys[i] == CL_DEVICE_EXTENSIONS) {
            info("CL cl_khr_fp16=%d cl_khr_subgroups=%d", !!strstr(value,"cl_khr_fp16"),
                 !!strstr(value,"cl_khr_subgroups"));
        }
        info("CL %s=%s", labels[i], value);
    }
    cl_uint cu = 0;
    size_t group = 0;
    cl_bool images = 0, compiler = 0;
    CL_CHECK(pclGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL));
    CL_CHECK(pclGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof group, &group, NULL));
    CL_CHECK(pclGetDeviceInfo(dev, CL_DEVICE_IMAGE_SUPPORT, sizeof images, &images, NULL));
    CL_CHECK(pclGetDeviceInfo(dev, CL_DEVICE_COMPILER_AVAILABLE, sizeof compiler, &compiler, NULL));
    info("CL computeUnits=%u maxWorkGroupSize=%zu images=%u compiler=%u", cu, group, images, compiler);
    cl_int err = -1;
    cl_context ctx = pclCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    info("clCreateContext rc=%d", err);
    if (err || !ctx) return 16;
    cl_command_queue queue = pclCreateCommandQueue(ctx, dev, 0, &err);
    info("clCreateCommandQueue rc=%d", err);
    if (queue) pclReleaseCommandQueue(queue);
    pclReleaseContext(ctx);
    return err || !queue ? 17 : 0;
}

#define VK_FN(fn) PFN_##fn fn = (PFN_##fn)get(instance, #fn); \
    if (!fn) { info(#fn " missing"); return 22; }
#define VK_CHECK(expr) do { VkResult rc = (expr); \
    if (rc != VK_SUCCESS) { info(#expr " rc=%d", rc); return 23; } } while (0)
#define VER(x) VK_API_VERSION_MAJOR(x), VK_API_VERSION_MINOR(x), VK_API_VERSION_PATCH(x)

static int query_gpu(PFN_vkGetInstanceProcAddr get, VkInstance instance, VkPhysicalDevice gpu) {
    VK_FN(vkGetPhysicalDeviceProperties)
    VK_FN(vkGetPhysicalDeviceQueueFamilyProperties)
    VK_FN(vkEnumerateDeviceExtensionProperties)
    VK_FN(vkGetPhysicalDeviceFeatures2)
    VK_FN(vkCreateDevice)
    VK_FN(vkGetDeviceQueue)
    VK_FN(vkDestroyDevice)
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    info("VK name=%s api=%u.%u.%u vendor=0x%x device=0x%x driver=0x%x maxComputeWorkGroupInvocations=%u",
         props.deviceName, VER(props.apiVersion), props.vendorID, props.deviceID, props.driverVersion,
         props.limits.maxComputeWorkGroupInvocations);
    if (props.apiVersion < VK_API_VERSION_1_2) return 24;
    uint32_t count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL));
    VkExtensionProperties ext[512];
    if (count > 512) return 25;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, ext));
    int khr = 0, nv = 0, storage = 0, half = 0, dot = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const char *s = ext[i].extensionName;
        khr |= !strcmp(s, "VK_KHR_cooperative_matrix");
        nv |= !strcmp(s, "VK_NV_cooperative_matrix");
        storage |= !strcmp(s, "VK_KHR_16bit_storage");
        half |= !strcmp(s, "VK_KHR_shader_float16_int8");
        dot |= !strcmp(s, "VK_KHR_shader_integer_dot_product");
        if (strstr(s, "cooperative") || strstr(s, "matrix")) info("VK extension=%s", s);
    }
    info("VK extensions=%u KHR_16bit_storage=%d KHR_shader_float16_int8=%d KHR_shader_integer_dot_product=%d KHR_cooperative_matrix=%d NV_cooperative_matrix=%d",
         count, storage, half, dot, khr, nv);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR km = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesNV nm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV,
        .pNext = khr ? &km : NULL};
    VkPhysicalDeviceShaderFloat16Int8Features f16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        .pNext = nv ? (void *)&nm : nm.pNext};
    VkPhysicalDevice16BitStorageFeatures s16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f16};
    VkPhysicalDeviceFeatures2 features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16};
    vkGetPhysicalDeviceFeatures2(gpu, &features);
    info("VK shaderFloat16=%u shaderInt8=%u storageBuffer16BitAccess=%u uniformAndStorageBuffer16BitAccess=%u storagePushConstant16=%u storageInputOutput16=%u",
         f16.shaderFloat16, f16.shaderInt8, s16.storageBuffer16BitAccess, s16.uniformAndStorageBuffer16BitAccess,
         s16.storagePushConstant16, s16.storageInputOutput16);
    if (khr) info("VK cooperativeMatrixKHR=%u", km.cooperativeMatrix);
    if (nv) info("VK cooperativeMatrixNV=%u", nm.cooperativeMatrix);
    if (!khr && !nv) info("VK cooperativeMatrix=not_advertised");
    VkQueueFamilyProperties queues[32];
    count = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues);
    uint32_t family = 0;
    while (family < count && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
    if (family == count) return 26;
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    // Only enable the promoted core features reported by this GPU.
    f16.pNext = NULL;
    VkDeviceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &s16,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
    VkDevice dev = VK_NULL_HANDLE;
    VkResult rc = vkCreateDevice(gpu, &ci, NULL, &dev);
    info("vkCreateDevice rc=%d compute_family=%u", rc, family);
    if (rc) return 27;
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, family, 0, &queue);
    info("vkGetDeviceQueue compute=%u", queue != VK_NULL_HANDLE);
    vkDestroyDevice(dev, NULL);
    return queue ? 0 : 28;
}

static int vulkan(void) {
    void *lib = library("libvulkan.so", "vkGetInstanceProcAddr");
    if (!lib) return 21;
    PFN_vkGetInstanceProcAddr get = dlsym(lib, "vkGetInstanceProcAddr");
    if (!get) return 22;
    VkInstance instance = VK_NULL_HANDLE;
    VK_FN(vkEnumerateInstanceVersion)
    VK_FN(vkCreateInstance)
    uint32_t loader;
    VK_CHECK(vkEnumerateInstanceVersion(&loader));
    info("VK loader=%u.%u.%u", VER(loader));
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "SM8735",
                              .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VK_CHECK(vkCreateInstance(&ci, NULL, &instance));
    info("vkCreateInstance api=1.3 rc=0");
    VK_FN(vkDestroyInstance)
    VK_FN(vkEnumeratePhysicalDevices)
    VkPhysicalDevice gpus[16];
    uint32_t count = 16;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, gpus));
    info("VK physical_devices=%u", count);
    int rc = count ? query_gpu(get, instance, gpus[0]) : 29;
    vkDestroyInstance(instance, NULL);
    return rc;
}

static int run(void) {
    info("start pid=%d uid=%d", getpid(), getuid());
    double start = now_ms();
    int vk = vulkan();
    double split = now_ms();
    int cl = opencl();
    info("done vk_rc=%d vk_ms=%.3f cl_rc=%d cl_ms=%.3f", vk, split-start, cl, now_ms()-split);
    return vk ? vk : cl;
}

#ifdef PROBE_JNI
#include <jni.h>
JNIEXPORT jint JNICALL Java_com_hexanima_npu_sm8735_probe_Main_runGpu(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    return run();
}
#else
int main(void) { return run(); }
#endif

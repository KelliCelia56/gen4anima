// The same entry point runs as a standalone executable or in the app's JNI namespace.
#define _GNU_SOURCE
#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <link.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "QnnInterface.h"
#include "HTP/QnnHtpCommon.h"

static void report(const char *fmt, ...) {
    char line[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    __android_log_write(ANDROID_LOG_INFO, "HexAnimaProbe", line);
#ifndef PROBE_JNI
    puts(line);
    fflush(stdout);
#endif
}

static void qlog(const char *fmt, QnnLog_Level_t level, uint64_t ts, va_list args) {
    (void)ts;
    char buf[1600];
    vsnprintf(buf, sizeof buf, fmt, args);
    buf[strcspn(buf, "\r\n")] = 0;
    report("QNN[%d] %s", level, buf);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0 * t.tv_sec + t.tv_nsec / 1.e6;
}

static int loaded(struct dl_phdr_info *info, size_t n, void *arg) {
    (void)n; (void)arg;
    const char *p = info->dlpi_name;
    if (p && (strstr(p, "libQnn") || strstr(p, "dsprpc.so"))) report("mapped=%s", p);
    return 0;
}

static void *open_lib(const char *dir, const char *name) {
    char path[1024];
    if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int)sizeof path) return NULL;
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    report("dlopen %s %s", path, lib ? "OK" : dlerror());
    return lib;
}

#ifdef PROBE_GRAPH
#include "graph.h"
#endif

static int probe(const char *dir, const char *adsp, const char *mode) {
    setenv("ADSP_LIBRARY_PATH", adsp, 1);
    report("start mode=%s pid=%d uid=%d ADSP_LIBRARY_PATH=%s", mode, getpid(), getuid(), adsp);
    int fd = open("/dev/fastrpc-cdsp", O_RDONLY | O_CLOEXEC);
    if (fd < 0) report("open cdsp errno=%d %s", errno, strerror(errno));
    else { report("open cdsp OK"); close(fd); }
    void *rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    report("dlopen libcdsprpc.so %s", rpc ? "OK" : dlerror());
    // Do not pre-load the stub. Its actual choice is part of the test.
    open_lib(dir, "libQnnSystem.so");
    void *htp = open_lib(dir, "libQnnHtp.so");
    if (!htp) return 10;
    __typeof__(&QnnInterface_getProviders) providers = dlsym(htp, "QnnInterface_getProviders");
    if (!providers) { report("dlsym %s", dlerror()); return 11; }
    const QnnInterface_t **list = NULL;
    uint32_t count = 0;
    Qnn_ErrorHandle_t rc = providers(&list, &count);
    report("getProviders rc=0x%" PRIx64 " count=%u", (uint64_t)rc, count);
    if (rc || !list) return 12;
    const QNN_INTERFACE_VER_TYPE *q = NULL;
    for (uint32_t i = 0; i < count; i++) {
        const QnnInterface_t *p = list[i];
        Qnn_Version_t c = p->apiVersion.coreApiVersion, b = p->apiVersion.backendApiVersion;
        report("id=%u name=%s core=%u.%u.%u backend=%u.%u.%u", p->backendId,
               p->providerName ? p->providerName : "-", c.major, c.minor, c.patch, b.major, b.minor, b.patch);
        // Use only the original v2 prefix by pointer, never copy a newer table from an older ROM.
        if (p->backendId == QNN_BACKEND_ID_HTP && c.major == QNN_API_VERSION_MAJOR)
            q = &p->QNN_INTERFACE_VER_NAME;
    }
    if (!q || !q->backendCreate || !q->deviceCreate) return 13;
    const char *build = NULL;
    if (q->backendGetBuildId) {
        rc = q->backendGetBuildId(&build);
        report("buildId rc=0x%" PRIx64 " value=%s", (uint64_t)rc, build ? build : "-");
    }
    Qnn_LogHandle_t log = NULL;
    Qnn_BackendHandle_t backend = NULL;
    Qnn_DeviceHandle_t device = NULL;
    if (q->logCreate) {
        rc = q->logCreate(qlog, QNN_LOG_LEVEL_VERBOSE, &log);
        report("logCreate rc=0x%" PRIx64, (uint64_t)rc);
        if (rc) log = NULL;
    }
    double start = now_ms();
    rc = q->backendCreate(log, NULL, &backend);
    report("backendCreate rc=0x%" PRIx64 " ms=%.3f", (uint64_t)rc, now_ms() - start);
    int result = 14;
    if (!rc && backend) {
        start = now_ms();
        rc = q->deviceCreate(log, NULL, &device);
        report("deviceCreate rc=0x%" PRIx64 " ms=%.3f", (uint64_t)rc, now_ms() - start);
        result = !rc && device ? 0 : 15;
    }
#ifdef PROBE_GRAPH
#ifdef PROBE_MATMUL
    // Keep the initial HTP/Skel version trace, but never log each kernel in the timing loop.
    if (!result && log) {
        rc = q->logSetLogLevel(log, QNN_LOG_LEVEL_WARN);
        report("logSetLogLevel WARN rc=0x%" PRIx64, (uint64_t)rc);
        if (rc) result = 17;
    }
#endif
    if (!result) result = test_graph(q, backend, device);
#endif
    dl_iterate_phdr(loaded, NULL);
    if (device) report("deviceFree rc=0x%" PRIx64, (uint64_t)q->deviceFree(device));
    if (backend) report("backendFree rc=0x%" PRIx64, (uint64_t)q->backendFree(backend));
    if (log) q->logFree(log);
    return result;
}

#ifdef PROBE_JNI
#include <jni.h>
JNIEXPORT jint JNICALL Java_com_hexanima_npu_sm8735_probe_Main_runProbe(
        JNIEnv *env, jclass cls, jstring path, jboolean vendor) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, path, NULL);
    if (!dir) return 16;
    int r = vendor ? probe("/vendor/lib64", "/vendor/lib/rfsa/adsp", "jni-vendor")
                   : probe(dir, dir, "jni-sdk");
    (*env)->ReleaseStringUTFChars(env, path, dir);
    return r;
}
#else
int main(int argc, char **argv) {
    if (argc != 2 || argv[1][0] != '/') return 2;
    int r = probe(argv[1], !strcmp(argv[1], "/vendor/lib64") ? "/vendor/lib/rfsa/adsp" : argv[1], "cli");
    report("done exit=%d", r);
    return r;
}
#endif

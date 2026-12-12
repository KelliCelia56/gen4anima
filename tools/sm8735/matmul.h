// CLI only. Run one graph per process. The reference is computed independently on the host.
#include <assert.h>
#include "HTP/QnnHtpDevice.h"

static uint32_t next_u32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

static int sort_ms(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Match chainrun's default (no optional HMX votes). Never time a rejected vote.
static int burst(const QNN_INTERFACE_VER_TYPE *q, QnnHtpDevice_PerfInfrastructure_t **perf,
                 uint32_t *id) {
    QnnDevice_Infrastructure_t infra = NULL;
    if (!q->deviceGetInfrastructure) return 30;
    Qnn_ErrorHandle_t err = q->deviceGetInfrastructure(&infra);
    report("deviceGetInfrastructure rc=0x%" PRIx64, (uint64_t)err);
    if (err || !infra) return 30;
    QnnHtpDevice_PerfInfrastructure_t *p = &((QnnHtpDevice_Infrastructure_t *)infra)->perfInfra;
    if (!p->createPowerConfigId || !p->setPowerConfig || !p->destroyPowerConfigId) return 31;
    err = p->createPowerConfigId(0, 0, id);
    report("createPowerConfigId rc=0x%" PRIx64 " id=%u", (uint64_t)err, *id);
    if (err) return 31;
    *perf = p;
    QnnHtpPerfInfrastructure_PowerConfig_t dc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    QnnHtpPerfInfrastructure_PowerConfig_t rpc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    dc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    QnnHtpPerfInfrastructure_DcvsV3_t *d = &dc.dcvsV3Config;
    d->contextId = *id;
    d->setDcvsEnable = 1;
    d->dcvsEnable = 0;
    d->powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    d->setSleepLatency = d->setSleepDisable = d->sleepDisable = 1;
    d->sleepLatency = 40;
    d->setBusParams = d->setCoreParams = 1;
    d->busVoltageCornerMin = d->busVoltageCornerTarget = d->busVoltageCornerMax =
        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    d->coreVoltageCornerMin = d->coreVoltageCornerTarget = d->coreVoltageCornerMax =
        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    rpc.rpcControlLatencyConfig = 100;
    const QnnHtpPerfInfrastructure_PowerConfig_t *cfg[] = {&dc, &rpc, NULL};
    err = p->setPowerConfig(*id, cfg);
    report("setPowerConfig rc=0x%" PRIx64 " DCVS_V3 dcvs=0 bus=MAX core=MAX rpc_control_latency=100",
           (uint64_t)err);
    return err ? 32 : 0;
}

static int test_graph(const QNN_INTERFACE_VER_TYPE *q, Qnn_BackendHandle_t backend,
                      Qnn_DeviceHandle_t device) {
    const char *dtype = getenv("DTYPE"), *shape = getenv("SHAPE");
    if (!dtype || !shape) return 20;
    int a16 = !strcmp(dtype, "w8a16");
    if (!a16 && strcmp(dtype, "w8a8")) return 20;
    uint32_t m, k, n;
    float range;
    if (!strcmp(shape, "small")) { m = 32; k = 64; n = 128; range = 16; }
    else if (!strcmp(shape, "mid")) { m = 512; k = n = 1024; range = 64; }
    else if (!strcmp(shape, "large")) {
        m = 1536; k = n = 2048;
        // Reproduce the original range (a few saturations) with MM_RANGE64=1.
        range = getenv("MM_RANGE64") && !strcmp(getenv("MM_RANGE64"), "1") ? 64 : 80;
    }
    else return 20;
    const uint32_t xb = m*k*(a16 ? 2 : 1), yb = m*n*(a16 ? 2 : 1), wb = k*n;
    void *x = malloc(xb), *y = malloc(yb), *blob = NULL;
    int8_t *w = malloc(wb);
    uint32_t seed = 12345;
    float sx = a16 ? 1.f/32768 : 1.f/128, sw = 1.f/128, sy = range*sx;
    int zp = a16 ? 32768 : 0;
    uint32_t dims[3][2] = {{m,k},{k,n},{m,n}};
    const char *names[] = {"x","w","y"};
    Qnn_ContextHandle_t ctx = NULL;
    Qnn_GraphHandle_t graph = NULL;
    QnnHtpDevice_PerfInfrastructure_t *perf = NULL;
    uint32_t power_id = 0;
    Qnn_Tensor_t t[3] = {QNN_TENSOR_INIT, QNN_TENSOR_INIT, QNN_TENSOR_INIT};
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    Qnn_ContextBinarySize_t size = 0, written = 0;
    enum { WARM = 8, RUNS = 41 };
    double ms[WARM+RUNS], sum = 0;
    int result = 21;
    if (!x || !w || !y) goto out;
    report("graph op=MatMul dtype=%s m=%u k=%u n=%u seed=%u sx=%.10g sw=%.10g sy=%.10g zp=%d",
           dtype, m,k,n,seed,sx,sw,sy,zp);
    for (uint32_t i = 0; i < m*k; i++) {
        uint32_t r = next_u32(&seed);
        if (a16) ((uint16_t *)x)[i] = 32768 - 28672 + r % 57345;
        else ((int8_t *)x)[i] = (int)(r % 225) - 112;
    }
    for (uint32_t i = 0; i < wb; i++) w[i] = (int)(next_u32(&seed) % 239) - 119;
    if (save_bytes("x.raw", x, xb) || save_bytes("w.raw", w, wb)) goto out;
    result = 22;
#define CHECK(fn, ...) do { \
    double t0 = now_ms(); \
    Qnn_ErrorHandle_t err = q->fn(__VA_ARGS__); \
    report(#fn " rc=0x%" PRIx64 " ms=%.3f", (uint64_t)err, now_ms() - t0); \
    if (err) goto out; \
} while (0)
    CHECK(contextCreate, backend, device, NULL, &ctx);
    CHECK(graphCreate, ctx, "mm", NULL, &graph);
    for (int j = 0; j < 3; j++) {
        Qnn_TensorV1_t *v = &t[j].v1;
        v->name = names[j];
        v->type = j == 0 ? QNN_TENSOR_TYPE_APP_WRITE :
                  j == 1 ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_READ;
        v->dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        v->dataType = a16 && j != 1 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_SFIXED_POINT_8;
        v->dimensions = dims[j];
        v->rank = 2;
        v->memType = QNN_TENSORMEMTYPE_RAW;
        v->quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        v->quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        v->quantizeParams.scaleOffsetEncoding.scale = j == 0 ? sx : j == 1 ? sw : sy;
        v->quantizeParams.scaleOffsetEncoding.offset = j == 1 ? 0 : -zp;
        if (j == 1) { v->clientBuf.data = w; v->clientBuf.dataSize = wb; }
        CHECK(tensorCreateGraphTensor, graph, &t[j]);
    }
    op.v1.name = "projection";
    op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = QNN_OP_MAT_MUL;
    op.v1.numOfInputs = 2;
    op.v1.inputTensors = t;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = t+2;
    CHECK(graphAddNode, graph, op);
    CHECK(graphFinalize, graph, NULL, NULL);
    CHECK(contextGetBinarySize, ctx, &size);
    if (!size || !(blob = malloc(size))) goto out;
    CHECK(contextGetBinary, ctx, blob, size, &written);
    report("context bytes=%" PRIu64, (uint64_t)written);
    if (!written || written > size || save_bytes("mm.bin", blob, written)) goto out;
    t[0].v1.clientBuf.data = x; t[0].v1.clientBuf.dataSize = xb;
    t[2].v1.clientBuf.data = y; t[2].v1.clientBuf.dataSize = yb;
    result = burst(q, &perf, &power_id);
    if (result) goto out;
    for (int i = 0; i < WARM+RUNS; i++) {
        double start = now_ms();
        Qnn_ErrorHandle_t err = q->graphExecute(graph, t, 1, t+2, 1, NULL, NULL);
        ms[i] = now_ms() - start;
        if (err || ms[i] <= 0) {
            report("graphExecute i=%d rc=0x%" PRIx64 " ms=%.6f", i, (uint64_t)err, ms[i]);
            result = 33;
            goto out;
        }
        if (i >= WARM) sum += ms[i];
    }
    for (int i = 0; i < WARM+RUNS; i++)
        report("graphExecute i=%d warmup=%d rc=0x0 ms=%.6f", i, i<WARM, ms[i]);
    qsort(ms+WARM, RUNS, sizeof(double), sort_ms);
    report("burst warmup=%d runs=%d min_ms=%.6f p50_ms=%.6f mean_ms=%.6f p50_TOPS=%.6f",
           WARM, RUNS, ms[WARM], ms[WARM+RUNS/2], sum/RUNS, 2.0*m*k*n/ms[WARM+RUNS/2]/1e9);
    if (save_bytes("direct.raw", y, yb)) result = 21;
out:
    if (perf) {
        Qnn_ErrorHandle_t e = perf->destroyPowerConfigId(power_id);
        report("destroyPowerConfigId rc=0x%" PRIx64, (uint64_t)e);
        if (e && !result) result = 34;
    }
    if (ctx) {
        Qnn_ErrorHandle_t e = q->contextFree(ctx, NULL);
        report("contextFree rc=0x%" PRIx64, (uint64_t)e);
        if (e && !result) result = 35;
    }
    free(blob); free(x); free(w); free(y);
    return result;
#undef CHECK
}

// Included only by the CLI built with -DPROBE_GRAPH. Run in a fresh directory per dtype.
#include "QnnOpDef.h"
#include "HTP/QnnHtpGraph.h"

static int save_bytes(const char *name, const void *data, size_t size) {
    FILE *f = fopen(name, "wb");
    if (!f) return -1;
    size_t written = fwrite(data, 1, size, f);
    return fclose(f) || written != size;
}

#ifdef PROBE_MATMUL
#include "matmul.h"
#else
// Exact binary fractions, no overflow or saturation. qnn-net-run independently reloads
// the context and consumes these files with --use_native_input_files.
static int test_graph(const QNN_INTERFACE_VER_TYPE *q, Qnn_BackendHandle_t backend,
                      Qnn_DeviceHandle_t device) {
    const char *dtype = getenv("DTYPE");
    if (!dtype) return 20;
    const int fp = !strcmp(dtype, "fp16"), u8 = !strcmp(dtype, "uint8");
    if (!fp && !u8 && strcmp(dtype, "int8")) return 20;
    report("graph dtype=%s op=ElementWiseAdd shape=1x4x8x32", dtype);
    enum { N = 1024 };
    uint32_t dims[] = {1, 4, 8, 32};
    const char *names[] = {"x", "y", "sum"};
    union { __fp16 h[N]; uint8_t b[N]; } data[4] = {0};
    for (int i = 0; i < N; i++) {
        int x = (i * 17 + 3) % 119 - 59, y = (i * 5 + 7) % 115 - 57;
        int codes[3] = { x, y, x + y };
        for (int j = 0; j < 3; j++) {
            int k = j == 2 ? 3 : j;
            if (fp) data[k].h[i] = (__fp16)(codes[j] / 16.f);
            else data[k].b[i] = (uint8_t)(codes[j] + (u8 ? 128 : 0));
        }
    }
    const uint32_t bytes = N * (fp ? 2 : 1);
    if (save_bytes("x.raw", &data[0], bytes) || save_bytes("y.raw", &data[1], bytes) ||
        save_bytes("cpu.raw", &data[3], bytes)) return 21;
    Qnn_ContextHandle_t ctx = NULL;
    Qnn_GraphHandle_t graph = NULL;
    Qnn_Tensor_t t[3] = { QNN_TENSOR_INIT, QNN_TENSOR_INIT, QNN_TENSOR_INIT };
    QnnHtpGraph_CustomConfig_t precision = {
        .option = QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION, .precision = QNN_PRECISION_FLOAT16
    };
    QnnGraph_Config_t config = {.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM, .customConfig = &precision};
    const QnnGraph_Config_t *options[] = { &config, NULL };
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    Qnn_ContextBinarySize_t size = 0, written = 0;
    void *blob = NULL;
    int result = 22;
#define CHECK(fn, ...) do { \
    double t0 = now_ms(); \
    Qnn_ErrorHandle_t err = q->fn(__VA_ARGS__); \
    report(#fn " rc=0x%" PRIx64 " ms=%.3f", (uint64_t)err, now_ms() - t0); \
    if (err) goto out; \
} while (0)
    CHECK(contextCreate, backend, device, NULL, &ctx);
    CHECK(graphCreate, ctx, "test_add", fp ? options : NULL, &graph);
    for (int j = 0; j < 3; j++) {
        Qnn_TensorV1_t *v = &t[j].v1;
        v->name = names[j];
        v->type = j == 2 ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_APP_WRITE;
        v->dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        v->dataType = fp ? QNN_DATATYPE_FLOAT_16 :
                      u8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_SFIXED_POINT_8;
        v->dimensions = dims;
        v->rank = 4;
        v->memType = QNN_TENSORMEMTYPE_RAW;
        if (!fp) {
            v->quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
            v->quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
            v->quantizeParams.scaleOffsetEncoding.scale = 1.f / 16;
            v->quantizeParams.scaleOffsetEncoding.offset = u8 ? -128 : 0;
        }
        CHECK(tensorCreateGraphTensor, graph, &t[j]);
    }
    op.v1.name = "add";
    op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = QNN_OP_ELEMENT_WISE_ADD;
    op.v1.numOfInputs = 2;
    op.v1.inputTensors = t;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = &t[2];
    CHECK(graphAddNode, graph, op);
    CHECK(graphFinalize, graph, NULL, NULL);
    CHECK(contextGetBinarySize, ctx, &size);
    if (!size || !(blob = malloc(size))) goto out;
    CHECK(contextGetBinary, ctx, blob, size, &written);
    report("context bytes=%" PRIu64, (uint64_t)written);
    if (!written || written > size || save_bytes("add.bin", blob, written)) goto out;
    for (int j = 0; j < 3; j++) {
        t[j].v1.clientBuf.data = &data[j];
        t[j].v1.clientBuf.dataSize = bytes;
    }
    CHECK(graphExecute, graph, t, 2, &t[2], 1, NULL, NULL);
    if (save_bytes("direct.raw", &data[2], bytes)) goto out;
    result = memcmp(&data[2], &data[3], bytes) ? 23 : 0;
    report("compare n=%d exact=%d", N, result == 0);
out:
    if (ctx) q->contextFree(ctx, NULL);
    free(blob);
    return result;
#undef CHECK
}
#endif

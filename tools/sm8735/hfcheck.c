// Independent V73-only control. Return the raw tile, with no layout conversion.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include "qhblas_hmx.h"
#include "hfcheck.h"

void hmx_acc(uint8_t *, uint32_t, uint8_t *, uint32_t);
void hmx_store_cvt(uint8_t *, uint32_t, uint8_t *);

int hfcheck_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    *h = (remote_handle64)malloc(1);
    return *h ? 0 : -1;
}
int hfcheck_close(remote_handle64 h) { free((void *)h); return 0; }

int hfcheck_tile(remote_handle64 h, int use_sdk, int bias_only, uint8_t *data, int len) {
    if (len != 2048) return -2;
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    if (HAP_compute_res_attr_set_vtcm_param(&attr, 8u << 20, 1)) return -3;
    if (HAP_compute_res_attr_set_hmx_param(&attr, 1)) return -4;
    uint32_t ctx = HAP_compute_res_acquire(&attr, 500000);
    if (!ctx) return -5;
    uint8_t *vt = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    int rc = -6;
    if (!vt) goto release;
    HAP_power_request_t rq = {0};
    rq.type = HAP_power_set_HMX;
    rq.hmx.power_up = TRUE;
    rc = HAP_power_set((void *)h, &rq);
    if (rc) goto release;
    rq.type = HAP_power_set_HVX;
    rq.hvx.power_up = TRUE;
    rc = HAP_power_set((void *)h, &rq);
    if (rc) goto release;
    rc = HAP_compute_res_hmx_lock(ctx);
    if (rc) goto release;
    uint8_t *a = vt, *w = vt + 4096, *bias = vt + 12288, *out = vt + 16384;
    // Uniform FP16 bits make both input and output packing irrelevant. 1 x 1
    // summed 32 times is 32 (0x5000). The control is 0 x 0 plus output bias 1.
    for (int i = 0; i < 1024; ++i) {
        ((uint16_t *)a)[i] = ((uint16_t *)w)[i] = bias_only ? 0 : 0x3c00;
    }
    memset(bias, 0, 4096);
    for (int i = 0; i < 32; ++i)
        ((uint32_t *)bias)[i] = bias_only ? 0x3c003c00u : 0x00003c00u;
    memset(out, 0xa5, 2048);
    if (use_sdk == 2) {
        // Positive control for the VTCM -> FastRPC -> ARM path, without any HMX op.
        memcpy(out, a, 2048);
    } else if (use_sdk) {
        qhblas_hmx_matrix_matrix_mpy_hf_sm(a, 0x87c, w, 2047, out, 0, bias);
    } else {
        hmx_acc(a, 0x87c, w, 2047);
        hmx_store_cvt(out, 0, bias);
    }
    memcpy(data, out, len);
    HAP_compute_res_hmx_unlock(ctx);
release:
    HAP_compute_res_release(ctx);
    return rc;
}

void __register_frame_info_bases(void) {}
void __deregister_frame_info_bases(void) {}

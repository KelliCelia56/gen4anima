#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "remote.h"
#include "hfcheck.h"

#define CAP(id) do { \
    fastrpc_capability c = { CDSP_DOMAIN_ID, id, 0 }; \
    int e = remote_handle_control(DSPRPC_GET_DSP_INFO, &c, sizeof c); \
    printf(#id " rc=0x%x value=%u (0x%x)\n", e, c.capability, c.capability); \
} while (0)

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    CAP(ARCH_VER); CAP(HVX_SUPPORT_128B); CAP(VTCM_PAGE); CAP(VTCM_COUNT);
    CAP(HMX_SUPPORT_DEPTH); CAP(HMX_SUPPORT_SPATIAL);
    struct remote_rpc_control_unsigned_module d = {CDSP_DOMAIN_ID, 1};
    int r = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &d, sizeof d);
    printf("unsigned ctl rc=0x%x\n", r);
    remote_handle64 h = 0;
    r = hfcheck_open(hfcheck_URI CDSP_DOMAIN, &h);
    printf("hfcheck_open rc=0x%x\n", r);
    if (r) return 1;
    int failed = 0;
    for (int sdk = 2; sdk >= 0; --sdk) for (int bias = 0; bias <= (sdk != 2); ++bias) {
        uint16_t tile[1024];
        memset(tile, 0xee, sizeof tile);
        r = hfcheck_tile(h, sdk, bias, (uint8_t *)tile, sizeof tile);
        unsigned want = bias || sdk == 2 ? 0x3c00 : 0x5000;
        int zero = 0, correct = 0, unwritten = 0;
        for (int i = 0; i < 1024; ++i) {
            zero += tile[i] == 0;
            correct += tile[i] == want;
            unwritten += tile[i] == 0xa5a5;
        }
        printf("%s %s rpc=0x%x expected=0x%04x first=0x%04x correct=%d zero=%d sentinel=%d n=1024\n",
               sdk == 2 ? "VTCM-copy" : sdk ? "QHL" : "HexAnima", bias ? "bias" : "ones",
               r, want, tile[0], correct, zero, unwritten);
        if (r || correct != 1024) failed = 1;
    }
    hfcheck_close(h);
    return failed ? 3 : 0;
}

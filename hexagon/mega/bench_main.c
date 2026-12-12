#include <stdio.h>
#include <stdlib.h>
#include "remote.h"
#include "mega.h"
int main(int argc, char **argv) {
  if (argc != 4) return 2;
  setvbuf(stdout, NULL, _IONBF, 0);
  int M = atoi(argv[1]), K = atoi(argv[2]), N = atoi(argv[3]);
  struct remote_rpc_control_unsigned_module d = {CDSP_DOMAIN_ID, 1};
  int r = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &d, sizeof d);
  printf("unsigned ctl rc=0x%x\n", r);
  remote_handle64 h = 0; r = mega_open(mega_URI CDSP_DOMAIN, &h);
  printf("mega_open rc=0x%x\n", r); if (r) return 1;
  long long us = 0; float err = -1; int rc = -999;
  r = mega_bench(h, M, K, N, &us, &err, &rc);
  double fl = 2.0 * M * K * N;
  printf("rc=0x%x inner=%d M=%d K=%d N=%d  %.3f ms  %.2f TFLOPS  maxerr=%g\n", r, rc, M, K, N, us / 1e3, us ? fl / us / 1e6 : 0, err);
  mega_close(h);
  if (rc == -7) fprintf(stderr, "all sampled HMX outputs are zero despite a nonzero reference\n");
  return r || rc || !(err >= 0);
}

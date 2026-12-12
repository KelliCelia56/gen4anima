// Direct backend call, no scheduler and no CPU fallback.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef USE_CL
#include "ggml-opencl.h"
#else
#include "ggml-vulkan.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
using clock_type=std::chrono::steady_clock;
static int test(ggml_backend_t b,int m,int n,int k) {
    auto *ctx=ggml_init({4<<20,nullptr,true});
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,k,n);
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,m);
    auto *y=ggml_mul_mat(ctx,w,x);
    ggml_set_output(y);
    if (!ggml_backend_supports_op(b,y)) return 3;
    auto *g=ggml_new_graph_custom(ctx,64,false);
    ggml_build_forward_expand(g,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,b);
    if (!buf) return 4;
    std::vector<float> a(k*n),input(k*m),out(m*n);
    std::vector<ggml_fp16_t> half(k*n);
    uint32_t s=12345;
    auto sample=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return float(int(s%5)-2)/16;};
    std::generate(a.begin(),a.end(),sample);
    std::generate(input.begin(),input.end(),sample);
    ggml_fp32_to_fp16_row(a.data(),half.data(),n*k);
    ggml_backend_tensor_set(w,half.data(),0,ggml_nbytes(w));
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    for(int i=0;i<4;++i) {
        auto start=clock_type::now();
        auto rc=ggml_backend_graph_compute(b,g);
        double ms=std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
        printf("backend=%s M=%d N=%d K=%d graph_compute rc=%d ms=%.4f GFLOP/s=%.2f\n",
               ggml_backend_name(b),m,n,k,int(rc),ms,2.*m*n*k/ms/1e6);
        if(rc!=GGML_STATUS_SUCCESS) return 5;
    }
    ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
    double maxerr=0;
    int nonzero=0,checked=0;
    for(int ij=0;ij<m*n;++ij){
        if(!std::isfinite(out[ij])) return 6;
        nonzero+=out[ij]!=0;
        if(m>64 && ij%12289) continue;
        double correct=0;
        for(int l=0;l<k;l++) correct+=a[(ij%n)*k+l]*input[(ij/n)*k+l];
        maxerr=std::max(maxerr,std::abs(correct-out[ij]));++checked;
    }
    printf("finite=%d nonzero=%d checked=%d maxabs=%.8g\n",m*n,nonzero,checked,maxerr);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return nonzero && maxerr<=0.01 ? 0 : 7;
}
int main(){
    setbuf(stdout,nullptr);
#ifdef USE_CL
    auto b=ggml_backend_opencl_init();
#else
    auto b=ggml_backend_vk_init(0);
#endif
    if (!b) return 2;
    int rc=test(b,64,128,128);
    if(!rc) rc=test(b,1536,2048,2048);
    ggml_backend_free(b);
    return rc;
}

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace chain_io {
#if defined(__aarch64__)
// Round before zero-point subtraction as in nearbyint(x / scale) - offset.
// In particular, odd zero-points must not reverse ties-to-even.
inline uint16x4_t encode4(float32x4_t x, float inv, int32_t offset) {
    return vqmovun_s32(vqsubq_s32(vcvtnq_s32_f32(vmulq_n_f32(x,inv)),vdupq_n_s32(offset)));
}
inline float32x4_t decode4(uint16x4_t q, float scale, int32_t offset) {
    int32x4_t centered=vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(q)),vdupq_n_s32(offset));
    return vmulq_n_f32(vcvtq_f32_s32(centered),scale);
}
#endif
inline void encode(const float* x, uint16_t* q, size_t n, float scale, int32_t offset) {
    const float inv=1.f/scale;
    size_t i=0;
#if defined(__aarch64__)
    for (;i+8<=n;i+=8)
        vst1q_u16(q+i,vcombine_u16(encode4(vld1q_f32(x+i),inv,offset),encode4(vld1q_f32(x+i+4),inv,offset)));
#endif
    for (;i<n;++i) q[i]=(uint16_t)std::clamp(std::nearbyint(x[i]*inv)-offset,0.f,65535.f);
}
inline void decode(const uint16_t* q, float* x, size_t n, float scale, int32_t offset) {
    size_t i=0;
#if defined(__aarch64__)
    for (;i+8<=n;i+=8) {
        const auto v=vld1q_u16(q+i);
        vst1q_f32(x+i,decode4(vget_low_u16(v),scale,offset));
        vst1q_f32(x+i+4,decode4(vget_high_u16(v),scale,offset));
    }
#endif
    for (;i<n;++i) x[i]=(q[i]+offset)*scale;
}
// U16 -> U16. Retain both FP32 rounding points inside the registers. Precombining
// scale/nextScale would change half-way cases and drift from the C reference.
inline void requant(const uint16_t* src, uint16_t* dst, size_t n,
                    float scale, int32_t offset, float nextScale, int32_t nextOffset) {
    const float inv=1.f/nextScale;
    size_t i=0;
#if defined(__aarch64__)
    for (;i+8<=n;i+=8) {
        const auto v=vld1q_u16(src+i);
        const auto a=encode4(decode4(vget_low_u16(v),scale,offset),inv,nextOffset);
        const auto b=encode4(decode4(vget_high_u16(v),scale,offset),inv,nextOffset);
        vst1q_u16(dst+i,vcombine_u16(a,b));
    }
#endif
    for (;i<n;++i) dst[i]=(uint16_t)std::clamp(std::nearbyint(((src[i]+offset)*scale)*inv)-nextOffset,0.f,65535.f);
}
}

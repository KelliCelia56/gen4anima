#pragma once
#include "neon_boundary.h"

// Per-tensor QNN native U16 I/O. The model-specific runner owns the buffers.
struct U16IO {
    float scale=0;
    int32_t offset=0;
    bool bind(const Qnn_Tensor_t& t) {
        const auto& q=t.version==QNN_TENSOR_VERSION_1?t.v1.quantizeParams:t.v2.quantizeParams;
        if (q.quantizationEncoding!=QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) return false;
        scale=q.scaleOffsetEncoding.scale;
        offset=q.scaleOffsetEncoding.offset;
        return std::isfinite(scale) && scale>0;
    }
    void encode(const float *p, void *dst, size_t n) const {
        chain_io::encode(p, static_cast<uint16_t*>(dst),n,scale,offset);
    }
    void decode(const void *src,float *p,size_t n) const {
        chain_io::decode(static_cast<const uint16_t*>(src),p,n,scale,offset);
    }
    void next(const void *src, void *dst,size_t n,const U16IO& in) const {
        chain_io::requant(static_cast<const uint16_t*>(src),static_cast<uint16_t*>(dst),n,scale,offset,in.scale,in.offset);
    }
};

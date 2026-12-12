// Run directly on Android arm64 using the actual 28 pairs of boundary encodings.
#include "neon_boundary.h"
#include <cstdio>
#include <vector>
#include <cstring>

int main() {
    constexpr size_t n=65539; // all U16 codes and a scalar tail
    std::vector<uint16_t> q(n),r(n),v(n);
    std::vector<float> x(n);
    for (size_t i=0;i<n;i++) q[i]=uint16_t(i);
    float s=0,t=0;
    int a=0,b=0,pairs=0;
    while (scanf("%f %d %f %d",&s,&a,&t,&b)==4) {
        chain_io::decode(q.data(),x.data(),n,s,a);
        chain_io::requant(q.data(),r.data(),n,s,a,t,b);
        chain_io::encode(x.data(),v.data(),n,t,b);
        const float inv=1.f/t;
        for (size_t i=0;i<n;i++) {
            volatile float f=(int(q[i])+a)*s;
            volatile float g=f*inv;
            uint16_t want=(uint16_t)std::clamp(std::nearbyint(float(g))-b,0.f,65535.f);
            if (x[i]!=f || r[i]!=want || v[i]!=want) {
                printf("failure pair=%d code=%zu r=%u v=%u want=%u\n",pairs,i,r[i],v[i],want);
                return 1;
            }
        }
        ++pairs;
    }
    printf("pairs=%d tests=%zu including ties/saturation/tail\n",pairs,n*pairs);
    return pairs==30 ? 0 : 2;
}

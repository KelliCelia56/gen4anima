// Resident Qwen3-0.6B encoder for ARMv8.6-A. File format: external
// embedding followed by GGUF Q8_0 linears, FP32 norms. No tokenizer here.
#include <arm_neon.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

namespace q8te {
using V=std::vector<float>;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void require(bool ok) { if (!ok) { fprintf(stderr,"ERROR invalid Q8 encoder input\n"); exit(2); } }
struct Workers {
    std::mutex mu;
    std::condition_variable ready,done;
    std::vector<std::thread> threads;
    std::atomic<int> index{0};
    int n=0,epoch=0,pending=0;
    bool stop=false;
    std::function<void(int)> task;
    void consume(){
        for(;;){ int i=index.fetch_add(1,std::memory_order_relaxed); if(i>=n) break; task(i); }
    }
    Workers(int count) {
        for (int i=1;i<count;i++) threads.emplace_back([this]{
            int last=0;
            for(;;){
                std::unique_lock<std::mutex> lock(mu);
                ready.wait(lock,[&]{return stop || epoch!=last;});
                if(stop) return;
                last=epoch;
                lock.unlock();
                consume();
                lock.lock();
                if(--pending==0) done.notify_one();
            }
        });
    }
    void run(int items,std::function<void(int)> fn) {
        std::unique_lock<std::mutex> lock(mu);
        n=items;task=std::move(fn);index=0;pending=threads.size();epoch++;
        lock.unlock();ready.notify_all();consume();lock.lock();
        done.wait(lock,[&]{return pending==0;});
    }
    ~Workers(){ { std::lock_guard<std::mutex> l(mu);stop=true; } ready.notify_all(); for(auto& t:threads)t.join(); }
};

// Eight adjacent output rows (or eight tokens), arranged in pairs of 8-byte
// fragments for SMMLA. Each block keeps its own dequantization scale.
struct alignas(16) Block {
    float d[8];
    int8_t q[4][4][16];
};
struct Matrix {
    const uint16_t* bf16=nullptr;
    int rows=0,cols=0;
    std::vector<Block> b;
    void pack(Workers& pool,const uint8_t* src,int N,int K) {
        rows=N; cols=K;
        require(N%8==0 && K%32==0);
        int n=K/32;
        b.resize((size_t)N/8*n);
        pool.run(N/8,[&](int row){
            for(int k=0;k<n;k++){
                Block& t=b[row*n+k];
                for(int a=0;a<8;a++){
                    const uint8_t* p=src+((row*8+a)*n+k)*34;
                    __fp16 h; memcpy(&h,p,2); t.d[a]=(float)h;
                    for(int j=0;j<4;j++) memcpy(&t.q[j][a/2][(a%2)*8],p+2+j*8,8);
                }
            }
        });
    }
};
static inline void pack_x(const float* x,Block& b,int row){
    float32x4_t v[8],mx=vdupq_n_f32(0);
    for(int i=0;i<8;i++) {v[i]=vld1q_f32(x+i*4);mx=vmaxq_f32(mx,vabsq_f32(v[i]));}
    float maxval=vmaxvq_f32(mx);
    b.d[row]=maxval*(1.f/127.f);
    float inv=maxval>0?127.f/maxval:0;
    for(int i=0;i<4;i++) {
        auto l=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2*i],inv)));
        auto h=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2*i+1],inv)));
        vst1_s8(&b.q[i][row/2][(row%2)*8],vmovn_s16(vcombine_s16(l,h)));
    }
}
static inline void tile(const Block* a,const Block* b,float* c,int stride,int nk,int rows){
    float32x4_t z[4][4]={};
    for(int k=0;k<nk;k++){
        int32x4_t dot[4][4]={};
        #pragma clang loop unroll(full)
        for(int l=0;l<4;l++) {
            #pragma clang loop unroll(full)
            for(int i=0;i<4;i++){
                auto x=vld1q_s8(a[k].q[l][i]);
                #pragma clang loop unroll(full)
                for(int j=0;j<4;j++) dot[i][j]=vmmlaq_s32(dot[i][j],x,vld1q_s8(b[k].q[l][j]));
            }
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<4;i++){
            auto ds=vld1_f32(a[k].d+i*2);
            auto r=vcombine_f32(vdup_lane_f32(ds,0),vdup_lane_f32(ds,1));
            #pragma clang loop unroll(full)
            for(int j=0;j<4;j++) {
                auto ws=vld1_f32(b[k].d+j*2);
                z[i][j]=vfmaq_f32(z[i][j],vcvtq_f32_s32(dot[i][j]),vmulq_f32(r,vcombine_f32(ws,ws)));
            }
        }
    }
    for(int i=0;i<rows;i++) for(int j=0;j<4;j++){
        auto t=z[i/2][j];
        vst1_f32(c+i*stride+2*j,(i%2)?vget_high_f32(t):vget_low_f32(t));
    }
}
struct Reader {
    uint8_t *base;
    size_t len,at=0;
    Reader(const char* file){
        int fd=open(file,O_RDONLY); struct stat st;
        require(fd>=0 && !fstat(fd,&st) && st.st_size>0);
        len=st.st_size; base=(uint8_t*)mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        require(base!=MAP_FAILED);
    }
    ~Reader(){munmap(base,len);}
    template<typename T> T get(){ T value;require(at+sizeof(T)<=len);memcpy(&value,base+at,sizeof(T));at+=sizeof(T);return value; }
    std::string str(){uint64_t n=get<uint64_t>();require(n<1024 && at+n<=len);at+=n;return std::string((char*)base+at-n,n);}
};
struct Encoder {
    Workers pool;
    std::unique_ptr<Reader> source;
    std::map<std::string,Matrix> weights;
    std::map<std::string,V> norms;
    std::vector<Block> packed;
    Encoder(const char* path,int nt):pool(nt) {
        Reader r(path);
        require(r.get<uint32_t>()==0x46554747 && r.get<uint32_t>()==3);
        auto n=r.get<uint64_t>(),meta=r.get<uint64_t>();
        require(n==309 && meta<=64);
        while(meta--) {
            r.str(); auto t=r.get<uint32_t>();
            if(t==8) r.str(); else {require(t==4);r.get<uint32_t>();}
        }
        struct Entry {std::string name;int K,N;size_t pos;};
        std::vector<Entry> entries;
        while(n--){
            auto s=r.str();auto rank=r.get<uint32_t>();
            require(rank==1 || rank==2);
            int K=r.get<uint64_t>(),N=rank==2?r.get<uint64_t>():1;
            require(K>0 && K<=3072 && N>0 && N<=3072 && r.get<uint32_t>()==(rank==2?8u:0u));
            entries.push_back({s,K,N,r.get<uint64_t>()});
        }
        size_t data=(r.at+31)&~size_t(31);
        for(auto& e:entries){
            size_t bytes=e.N==1?e.K*4:e.N*e.K/32*34;
            require(data<r.len && e.pos<r.len-data && bytes<=r.len-data-e.pos);
            auto src=r.base+data+e.pos;
            if(e.N==1){ V& w=norms[e.name];w.resize(e.K);memcpy(w.data(),src,bytes); }
            else weights[e.name].pack(pool,src,e.N,e.K);
        }
        const char* src=getenv("ANIMAD_TE_BF16");
        if(src && *src){
            source.reset(new Reader(src));
            std::ifstream index(std::string(path).substr(0,std::string(path).find_last_of('/')+1)+"bf16.offsets");
            std::string key;size_t offset;
            while(index>>key>>offset){
                Matrix& m=weights.at(key);
                require(offset<source->len && (size_t)m.rows*m.cols*2<=source->len-offset && !(offset%2));
                m.bf16=(const uint16_t*)(source->base+offset);
            }
            for(const auto& w:weights) require(w.second.bf16!=nullptr);
        }
    }
    void norm(const V& x,V& out,const std::string& name){
        const V& g=norms.at(name);
        int d=g.size(), rows=x.size()/d;
        out.resize(x.size());
        pool.run((rows+15)/16,[&](int job){
            for(int i=16*job;i<std::min(rows,16*job+16);i++){
                const float* s=x.data()+i*d;
                float32x4_t sum=vdupq_n_f32(0);
                for(int k=0;k<d;k+=4){auto v=vld1q_f32(s+k);sum=vfmaq_f32(sum,v,v);}
                float r=1.f/sqrtf(vaddvq_f32(sum)/d+1.e-6f);
                for(int k=0;k<d;k+=4) vst1q_f32(out.data()+i*d+k,vmulq_f32(vmulq_n_f32(vld1q_f32(s+k),r),vld1q_f32(g.data()+k)));
            }
        });
    }
    void linear(const V& x,int S,V& y,const std::string& name){
        const Matrix& w=weights.at(name);
        int N=w.rows,K=w.cols,nt=(S+7)/8,nk=K/32;
        require(x.size()==(size_t)S*K);
        y.resize(S*N);
        // Short prompts are more sensitive to quantization. Decode BF16 in
        // registers directly from the original, read-only safetensors mapping.
        if(S<=64 && w.bf16){
            pool.run(N/8,[&](int group){
                for(int n=group*8;n<group*8+8;n++){
                    const uint16_t *pw=w.bf16+n*K;
                    for(int m=0;m<S;m+=8){
                        float32x4_t sums[8]={};
                        for(int k=0;k<K;k+=4){
                            auto weight=vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pw+k),16));
                            for(int i=0;i<8;i++) sums[i]=vfmaq_f32(sums[i],weight,
                                vld1q_f32(x.data()+std::min(S-1,m+i)*K+k));
                        }
                        for(int i=0;i<8 && m+i<S;i++) y[(m+i)*N+n]=vaddvq_f32(sums[i]);
                    }
                }
            });
            return;
        }
        packed.resize(nt*nk);
        pool.run(nt,[&](int i){
            for(int j=0;j<8;j++){
                auto *p=x.data()+std::min(S-1,i*8+j)*K;
                for(int k=0;k<nk;k++) pack_x(p+k*32,packed[i*nk+k],j);
            }
        });
        pool.run(N/8,[&](int j){
            const Block *b=w.b.data()+j*nk;
            for(int i=0;i<nt;i++) tile(packed.data()+i*nk,b,y.data()+i*8*N+j*8,N,nk,std::min(8,S-i*8));
        });
    }

    V encode(V x,int S){
        V q,k,v,h,aa,y,z,cs(S*64),sn(S*64);
        for(int i=0;i<S;i++) for(int j=0;j<64;j++){
            double theta=i*pow(1e6,-j/64.);
            cs[i*64+j]=cos(theta); sn[i*64+j]=sin(theta);
        }
        auto rotate=[&](V& a,int heads) {
            pool.run(S,[&](int t){
                for(int i=0;i<heads;i++) {
                    float* p=a.data()+(t*heads+i)*128;
                    for(int j=0;j<64;j++) {
                        float c=cs[t*64+j],s=sn[t*64+j],l=p[j],r=p[j+64];
                        p[j]=l*c-r*s; p[j+64]=l*s+r*c;
                    }
                }
            });
        };
        aa.resize(S*2048);
        for(int b=0;b<28;b++){
            std::string p="blk."+std::to_string(b)+".";
            norm(x,h,p+"attn_norm.weight");
            linear(h,S,q,p+"attn_q.weight");linear(h,S,k,p+"attn_k.weight");linear(h,S,v,p+"attn_v.weight");
            norm(q,q,p+"attn_q_norm.weight");norm(k,k,p+"attn_k_norm.weight");
            rotate(q,16);rotate(k,8);
            pool.run(S*2,[&](int job){
                int t=S-1-job/2;
                for(int head=8*(job%2);head<8*(job%2)+8;head++){
                    const float* qq=q.data()+(t*16+head)*128;
                    float scores[512],mx=-1e30f;
                    for(int i=0;i<=t;i++){
                        const float* kk=k.data()+(i*8+head/2)*128;
                        float32x4_t dot[4]={};
                        for(int l=0;l<128;l+=16) for(int a=0;a<4;a++)
                            dot[a]=vfmaq_f32(dot[a],vld1q_f32(qq+l+4*a),vld1q_f32(kk+l+4*a));
                        scores[i]=vaddvq_f32(vaddq_f32(vaddq_f32(dot[0],dot[1]),vaddq_f32(dot[2],dot[3])))*0.08838834765f;
                        mx=std::max(mx,scores[i]);
                    }
                    float den=0;
                    for(int i=0;i<=t;i++) den+=(scores[i]=expf(scores[i]-mx));
                    float *dst=aa.data()+(t*16+head)*128;
                    for(int l=0;l<128;l+=64) {
                        float32x4_t acc[16]={};
                        for(int i=0;i<=t;i++){
                            const float* vv=v.data()+(i*8+head/2)*128+l;
                            for(int j=0;j<16;j++) acc[j]=vfmaq_n_f32(acc[j],vld1q_f32(vv+4*j),scores[i]);
                        }
                        for(int j=0;j<16;j++) vst1q_f32(dst+l+4*j,vmulq_n_f32(acc[j],1.f/den));
                    }
                }
            });
            linear(aa,S,y,p+"attn_output.weight");
            for(size_t j=0;j<x.size();j++) x[j]+=y[j];
            norm(x,h,p+"ffn_norm.weight");
            linear(h,S,y,p+"ffn_gate.weight");linear(h,S,z,p+"ffn_up.weight");
            pool.run(S,[&](int i){for(int j=i*3072;j<(i+1)*3072;j++)y[j]=y[j]/(1.f+expf(-y[j]))*z[j];});
            linear(y,S,h,p+"ffn_down.weight");
            for(size_t j=0;j<x.size();j++) x[j]+=h[j];
        }
        norm(x,x,"output_norm.weight");
        return x;
    }
};

static int run(const char* path) {
    double start=now();
    int nt=std::clamp(getenv("TE_THREADS")?atoi(getenv("TE_THREADS")):8,1,8);
    Encoder model(path,nt);
    fprintf(stderr,"terun Q8_0 i8mm CPU threads=%d loaded_ms=%.2f\n",nt,(now()-start)*1e3);
    puts("ready");fflush(stdout);
    std::string line;
    while(std::getline(std::cin,line)){
        std::istringstream ss(line);std::string cmd,src,dst;
        ss>>cmd>>src>>dst;
        if(cmd=="quit")break;
        if(cmd!="run")continue;
        Reader mapping(src.c_str());
        require(mapping.len%4096==0 && mapping.len>0 && mapping.len<=512*4096);
        int S=mapping.len/4096;
        V x(S*1024);memcpy(x.data(),mapping.base,mapping.len);
        start=now();
        auto y=model.encode(std::move(x),S);
        double ms=(now()-start)*1e3;
        FILE* f=fopen(dst.c_str(),"wb");
        require(f && fwrite(y.data(),4,y.size(),f)==y.size() && fclose(f)==0);
        fprintf(stderr,"terun backend=%s S=%d ms=%.2f rc=0\n",S<=64 && model.source?"cpu_bf16_neon":"cpu_q8_0",S,ms);
        printf("done %.2f\n",ms);fflush(stdout);
    }
    return 0;
}
} // namespace q8te

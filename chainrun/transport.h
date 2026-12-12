#pragma once
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>

// Fixed 512x768 ABI. The command and completion pipes serialize access to this
// mapping. There is only one writer at a time and no persistent named file.
struct alignas(64) ChainTransport {
    static constexpr uint32_t X = 2048*1536, C = 1024*512;
    uint64_t request;
    float scale;
    int32_t offset;
    alignas(64) float x[X];
    alignas(64) uint16_t codes[X];
    alignas(64) float emb[2048], lora[6144], ctx[2][C];

    static ChainTransport* map(int fd) {
        struct stat st;
        if (fd < 0 || fstat(fd,&st) || st.st_size != sizeof(ChainTransport)) return nullptr;
        void* p = mmap(nullptr,sizeof(ChainTransport),PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        return p == MAP_FAILED ? nullptr : static_cast<ChainTransport*>(p);
    }
    static ChainTransport* create(const std::string& dir, int& fd) {
        std::string path=dir+"/chain.XXXXXX";
        fd=mkstemp(&path[0]);
        if (fd<0) return nullptr;
        if (unlink(path.c_str()) || ftruncate(fd,sizeof(ChainTransport)) || fcntl(fd,F_SETFD,0)) {
            close(fd); fd=-1; return nullptr;
        }
        return map(fd);
    }
};

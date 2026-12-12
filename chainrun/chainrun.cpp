// Persistent chain runner for QNN HTP context binaries (Android arm64): loads blk0..blk<N-1>.bin ONCE and runs them back to back
// in one process (x flows from block to block in memory). Commands on stdin:
//   run X_IN EMB LORA CTX X_OUT   -> runs all blocks, writes X_OUT, prints "done <ms>"
//   quit
// usage: chainrun BACKEND.so SYSTEM.so [OPPKG.so:PROVIDER|-] DIR FIRST COUNT
// Standard graphs omit the package. Keep explicit packages for legacy custom graphs.
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "neon_boundary.h"
#include "transport.h"

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

static QNN_INTERFACE_VER_TYPE qi;
static QNN_SYSTEM_INTERFACE_VER_TYPE qsi;

static bool check(Qnn_ErrorHandle_t e, const char* what) {
  if (e != QNN_SUCCESS) { fprintf(stderr, "ERROR %s: 0x%lx\n", what, (unsigned long)e); return false; }
  return true;
}

static std::vector<uint8_t> readFile(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  std::vector<uint8_t> v;
  if (!f) return v;
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  v.resize(n);
  if (fread(v.data(), 1, n, f) != (size_t)n) v.clear();
  fclose(f);
  return v;
}

static void setBuf(Qnn_Tensor_t& t, void* data, uint32_t bytes) {
  if (t.version == QNN_TENSOR_VERSION_1) {
    t.v1.memType = QNN_TENSORMEMTYPE_RAW; t.v1.clientBuf.data = data; t.v1.clientBuf.dataSize = bytes;
  } else {
    t.v2.memType = QNN_TENSORMEMTYPE_RAW; t.v2.clientBuf.data = data; t.v2.clientBuf.dataSize = bytes;
  }
}
static const char* tName(const Qnn_Tensor_t& t) { return t.version == QNN_TENSOR_VERSION_1 ? t.v1.name : t.v2.name; }
static bool fp32(const Qnn_Tensor_t& t) {
  return (t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType) == QNN_DATATYPE_FLOAT_32;
}
static uint32_t tElems(const Qnn_Tensor_t& t) {
  uint32_t rank = t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
  const uint32_t* d = t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
  uint32_t n = 1;
  for (uint32_t i = 0; i < rank; i++) n *= d[i];
  return n;
}

// The file protocol is always FP32. Some HTPs reject Convert(F32, u16) in a
// graph. For native W8A16 contexts use the actual per-tensor metadata on ARM.
struct Boundary {
  float* host = nullptr;
  unsigned role = 0;
  std::vector<uint16_t> codes;
  std::vector<uint16_t> negative;
  uint64_t ctxEpoch[2]{};
  Qnn_ScaleOffset_t enc{};
  bool bind(Qnn_Tensor_t& t, std::vector<float>& buf, bool trace) {
    const char* name = tName(t) ? tName(t) : "?";
    if (tElems(t) != buf.size()) return false;
    host = buf.data();
    if (fp32(t)) {
      setBuf(t, host, buf.size()*sizeof(float));
      if (trace) fprintf(stderr, "chainrun tensor=%s FP32 elements=%u\n", name, tElems(t));
      return true;
    }
    auto type = t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType;
    const auto& q = t.version == QNN_TENSOR_VERSION_1 ? t.v1.quantizeParams : t.v2.quantizeParams;
    if (type != QNN_DATATYPE_UFIXED_POINT_16 ||
        q.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
      fprintf(stderr, "ERROR tensor=%s type=0x%x encoding=%d\n", name, type, q.quantizationEncoding);
      return false;
    }
    enc = q.scaleOffsetEncoding;
    if (!std::isfinite(enc.scale) || enc.scale <= 0 || enc.offset > 0 || enc.offset < -65535) {
      fprintf(stderr, "ERROR tensor=%s scale=%g offset=%d\n", name, enc.scale, enc.offset); return false;
    }
    codes.resize(buf.size());
    setBuf(t, codes.data(), codes.size()*sizeof(uint16_t));
    if (trace) fprintf(stderr, "chainrun tensor=%s U16 elements=%u scale=%.10g offset=%d boundary=ARM\n",
                       name, tElems(t), enc.scale, enc.offset);
    return true;
  }
  void quantize(const float* src=nullptr) {
    chain_io::encode(src ? src : host,codes.data(),codes.size(),enc.scale,enc.offset);
  }
  void dequantize(float* dst=nullptr) {
    chain_io::decode(codes.data(),dst ? dst : host,codes.size(),enc.scale,enc.offset);
  }
  bool context(Qnn_Tensor_t& t, const ChainTransport& shared, int slot) {
    auto& v=slot ? negative : codes;
    if (v.empty()) v.resize(codes.size());
    bool hit=ctxEpoch[slot]==shared.request;
    if (!hit) {
      chain_io::encode(shared.ctx[slot],v.data(),v.size(),enc.scale,enc.offset);
      ctxEpoch[slot]=shared.request;
    }
    setBuf(t,v.data(),v.size()*sizeof(uint16_t));
    return hit;
  }
};

struct Block {
  Qnn_ContextHandle_t ctx = nullptr;
  Qnn_GraphHandle_t graph = nullptr;
  std::vector<Qnn_Tensor_t> in, out;
  Boundary inputs[4], output;
  int xIndex=-1;
};

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) { fprintf(stderr, "usage: chainrun BACKEND SYSTEM [OPPKG:PROVIDER|-] DIR FIRST COUNT\n"); return 2; }
  const bool trace = getenv("CHAINRUN_TRACE") != nullptr;
  ChainTransport* shared=nullptr;
  if (const char* fdStr=getenv("ANIMAD_CHAIN_FD")) {
    int fd=atoi(fdStr);
    if (fd<3 || !(shared=ChainTransport::map(fd))) { fprintf(stderr,"ERROR chain mapping\n"); return 1; }
    close(fd);
  }
  std::string opArg = argc == 7 ? argv[3] : "", dir = argv[argc-3];
  if (opArg == "-") opArg.clear();
  size_t sep = opArg.find(':');
  if (!opArg.empty() && (sep == std::string::npos || !sep || sep+1 == opArg.size())) {
    fprintf(stderr, "ERROR expected OPPKG:PROVIDER or -\n"); return 2;
  }
  int first = atoi(argv[argc-2]), count = atoi(argv[argc-1]);
  if (first < 0 || count <= 0) return 2;
  void* hb = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  void* hs = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!hb || !hs) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
  typedef Qnn_ErrorHandle_t (*GetP)(const QnnInterface_t***, uint32_t*);
  typedef Qnn_ErrorHandle_t (*GetSP)(const QnnSystemInterface_t***, uint32_t*);
  const QnnInterface_t** provs = nullptr; uint32_t np = 0;
  auto getP = (GetP)dlsym(hb, "QnnInterface_getProviders");
  auto getSP = (GetSP)dlsym(hs, "QnnSystemInterface_getProviders");
  if (!getP || !getSP) { fprintf(stderr, "ERROR missing QNN provider function\n"); return 1; }
  if (!check(getP(&provs, &np), "getProviders") || !np || !provs || !provs[0]) return 1;
  qi = provs[0]->QNN_INTERFACE_VER_NAME;
  const QnnSystemInterface_t** sprovs = nullptr; uint32_t nsp = 0;
  if (!check(getSP(&sprovs, &nsp), "getSystemProviders") || !nsp || !sprovs || !sprovs[0]) return 1;
  qsi = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

  Qnn_BackendHandle_t backend = nullptr;
  if (!check(qi.backendCreate(nullptr, nullptr, &backend), "backendCreate")) return 1;
  if (!opArg.empty()) {
    std::string opPath = opArg.substr(0, sep), opProv = opArg.substr(sep + 1);
    if (!check(qi.backendRegisterOpPackage(backend, opPath.c_str(), opProv.c_str(), "HTP"), "registerOpPackage")) return 1;
  }
  if (trace) {
    const char* build = nullptr;
    if (qi.backendGetBuildId) qi.backendGetBuildId(&build);
    fprintf(stderr, "chainrun backend=%s build=%s backendCreate rc=0x0 OpPackage=%s\n",
            argv[1], build ? build : "unknown", opArg.empty() ? "skipped" : opArg.c_str());
  }
  Qnn_DeviceHandle_t device = nullptr;
  if (!check(qi.deviceCreate(nullptr, nullptr, &device), "deviceCreate")) return 1;

  // burst power profile (what qnn-net-run --perf_profile burst does)
  QnnDevice_Infrastructure_t infra = nullptr;
  bool burst = false;
  if (qi.deviceGetInfrastructure && check(qi.deviceGetInfrastructure(&infra), "deviceGetInfrastructure") && infra) {
    auto* hi = (QnnHtpDevice_Infrastructure_t*)infra;
    uint32_t pid = 0;
    if (check(hi->perfInfra.createPowerConfigId(0, 0, &pid), "createPowerConfigId")) {
      QnnHtpPerfInfrastructure_PowerConfig_t dc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
      dc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
      auto& d = dc.dcvsV3Config;
      d.contextId = pid; d.setDcvsEnable = 1; d.dcvsEnable = 0;
      d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
      d.setSleepLatency = 1; d.sleepLatency = 40; d.setSleepDisable = 1; d.sleepDisable = 1;
      d.setBusParams = 1; d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      d.setCoreParams = 1; d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      QnnHtpPerfInfrastructure_PowerConfig_t rc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
      rc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
      rc.rpcControlLatencyConfig = 100;
      QnnHtpPerfInfrastructure_PowerConfig_t hm = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT, ht = hm, pl = hm;
      hm.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_V2;
      hm.hmxV2Config.hmxPickDefault = 0;
      hm.hmxV2Config.hmxVoltageCornerMin = hm.hmxV2Config.hmxVoltageCornerTarget = hm.hmxV2Config.hmxVoltageCornerMax = DCVS_EXP_VCORNER_MAX;
      hm.hmxV2Config.hmxPerfMode = QNN_HTP_PERF_INFRASTRUCTURE_CLK_PERF_HIGH;
      ht.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US;
      ht.hmxTimeoutIntervalUsConfig = getenv("PWR_HMXT") ? atoi(getenv("PWR_HMXT")) : 0;
      pl.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
      pl.rpcPollingTimeConfig = getenv("PWR_POLL") ? atoi(getenv("PWR_POLL")) : 0;
      std::vector<const QnnHtpPerfInfrastructure_PowerConfig_t*> cv = {&dc, &rc};
      if (getenv("PWR_HMX")) cv.push_back(&hm);
      if (getenv("PWR_HMXT")) cv.push_back(&ht);
      if (getenv("PWR_POLL")) cv.push_back(&pl);
      cv.push_back(nullptr);
      Qnn_ErrorHandle_t pe = hi->perfInfra.setPowerConfig(pid, cv.data());
      burst = check(pe, "setPowerConfig");
      if (trace) fprintf(stderr, "chainrun deviceCreate rc=0x0 setPowerConfig rc=0x%lx DCVS_V3 MAX rpc=100\n", (unsigned long)pe);
    }
  }

  if (!burst && getenv("CHAINRUN_REQUIRE_BURST")) return 3;
  const uint32_t XN = 2048u * 1536u, EN = 2048, LN = 6144, CN = 1024u * 512u;
  std::vector<float> xbuf(XN), obuf(XN), ebuf(EN), lbuf(LN), cbuf(CN);
  std::vector<Block> blocks(count);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < count; i++) {
    std::string path = dir + "/blk" + std::to_string(first + i) + ".bin";
    std::vector<uint8_t> bin = readFile(path);
    if (bin.empty()) { fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    QnnSystemContext_Handle_t sh = nullptr;
    if (!check(qsi.systemContextCreate(&sh), "systemContextCreate")) return 1;
    const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
    if (!check(qsi.systemContextGetBinaryInfo(sh, bin.data(), bin.size(), &bi, &bis), "getBinaryInfo")) return 1;
    if (!bi) return 1;
    const QnnSystemContext_GraphInfo_t* g = nullptr;
    if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) g = bi->contextBinaryInfoV1.graphs;
    else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) g = bi->contextBinaryInfoV2.graphs;
    else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
      const auto& meta = bi->contextBinaryInfoV3;
      g = meta.graphs;
#if QNN_SYSTEM_API_VERSION_MINOR >= 15
      if (trace) fprintf(stderr, "chainrun binary version=%d build=%s backendId=%u socModel=%u graphs=%u\n",
                         bi->version, meta.buildId ? meta.buildId : "unknown", meta.backendId, meta.socModel, meta.numGraphs);
#endif
    }
    if (!g) { fprintf(stderr, "ERROR no graph metadata for %s\n", path.c_str()); return 1; }
    const char* gname; uint32_t nin, nout; Qnn_Tensor_t *gin, *gout;
    if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { auto& v = g->graphInfoV1; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
    else if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { auto& v = g->graphInfoV2; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
    else { auto& v = g->graphInfoV3; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
    Block& b = blocks[i];
    if (!check(qi.contextCreateFromBinary(backend, device, nullptr, bin.data(), bin.size(), &b.ctx, nullptr), "contextCreateFromBinary")) {
      fprintf(stderr, "failed at block %d\n", i); return 1;
    }
    if (!check(qi.graphRetrieve(b.ctx, gname, &b.graph), "graphRetrieve")) return 1;
    if (trace) fprintf(stderr, "chainrun graph=%s contextCreateFromBinary rc=0x0 graphRetrieve rc=0x0 inputs=%u outputs=%u\n", gname, nin, nout);
    if (nin != 4 || nout != 1 || !gin || !gout || tElems(gout[0]) != XN) {
      fprintf(stderr, "ERROR expected four inputs and one 1536x2048 output\n"); return 1;
    }
    unsigned seen = 0;
    for (uint32_t k = 0; k < nin; k++) {
      Qnn_Tensor_t t = gin[k]; std::string n = tName(t) ? tName(t) : "";
      unsigned bit = n == "x" ? 1 : n == "emb" ? 2 : n == "lora" ? 4 : n == "ctx" ? 8 : 0;
      auto& buf = bit == 1 ? xbuf : bit == 2 ? ebuf : bit == 4 ? lbuf : cbuf;
      if (!bit || (seen & bit) || !b.inputs[k].bind(t, buf, trace)) {
        fprintf(stderr, "ERROR unexpected input %s elements=%u fp32=%d\n", n.c_str(), tElems(t), fp32(t)); return 1;
      }
      seen |= bit;
      b.inputs[k].role=bit;
      if (bit==1) b.xIndex=k;
      if (shared && b.inputs[k].codes.empty()) { fprintf(stderr,"ERROR shared mode requires U16\n"); return 1; }
      b.in.push_back(t);
    }
    b.out.push_back(gout[0]);
    if (!b.output.bind(b.out[0], obuf, trace)) return 1;
    if (shared && b.output.codes.empty()) return 1;
    if (shared && i+1==count && first+count<28)
      setBuf(b.out[0],shared->codes,sizeof(shared->codes));
    // the binary info (tensor names) must stay alive: the system context is intentionally not freed
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "loaded block %d (%.1fs)\n", first + i, s);
  }
  printf("ready\n"); fflush(stdout);

  bool cachedParams=false;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream ss(line); std::string cmd; ss >> cmd;
    if (cmd == "quit") break;
    if (cmd != "run" && cmd!="shared") continue;
    if ((cmd=="shared") != (shared!=nullptr)) { printf("error\n"); fflush(stdout); continue; }
    int slot=0;
    if (shared && (!(ss>>slot) || slot<0 || slot>1 || !shared->request)) {
      printf("error\n"); fflush(stdout); continue;
    }
    std::string xi, em, lo, cx, xo; ss >> xi >> em >> lo >> cx >> xo;
    auto rd = [&](const std::string& p, std::vector<float>& v) { auto b = readFile(p); if (b.size() != v.size() * 4) { fprintf(stderr, "bad size %s\n", p.c_str()); return false; } memcpy(v.data(), b.data(), b.size()); return true; };
    if (!shared && (!rd(xi, xbuf) || !rd(em, ebuf) || !rd(lo, lbuf) || !rd(cx, cbuf))) { printf("error\n"); fflush(stdout); continue; }
    auto s = std::chrono::steady_clock::now();
    bool ok = true;
    bool sameEmb=shared && cachedParams && !memcmp(ebuf.data(),shared->emb,sizeof(shared->emb));
    bool sameLora=shared && cachedParams && !memcmp(lbuf.data(),shared->lora,sizeof(shared->lora));
    if (shared && !sameEmb) memcpy(ebuf.data(),shared->emb,sizeof(shared->emb));
    if (shared && !sameLora) memcpy(lbuf.data(),shared->lora,sizeof(shared->lora));
    int ctxHits=0, nativeLinks=0;
    for (int i = 0; i < count && ok; i++) {
      Block& b = blocks[i];
      auto before = std::chrono::steady_clock::now();
      for (int k=0;k<4;k++) {
        auto& input=b.inputs[k];
        if (input.codes.empty()) continue;
        if (input.role==1) {
          if (i && !blocks[i-1].output.codes.empty()) {
            const auto& prev=blocks[i-1].output;
            chain_io::requant(prev.codes.data(),input.codes.data(),XN,prev.enc.scale,prev.enc.offset,input.enc.scale,input.enc.offset);
            ++nativeLinks;
          } else if (shared && first && !i) {
            chain_io::requant(shared->codes,input.codes.data(),XN,shared->scale,shared->offset,input.enc.scale,input.enc.offset);
            ++nativeLinks;
          } else input.quantize(shared ? shared->x : nullptr);
        } else if (shared && input.role==8) ctxHits+=input.context(b.in[k],*shared,slot);
        else if (!(input.role==2 && sameEmb) && !(input.role==4 && sameLora)) input.quantize();
      }
      auto start = std::chrono::steady_clock::now();
      auto rc = qi.graphExecute(b.graph, b.in.data(), b.in.size(), b.out.data(), b.out.size(), nullptr, nullptr);
      auto end = std::chrono::steady_clock::now();
      bool nativeNext=i+1<count && !b.output.codes.empty() &&
                      !blocks[i+1].inputs[blocks[i+1].xIndex].codes.empty();
      if (rc == QNN_SUCCESS && !nativeNext) {
        if (shared && i+1==count && first+count<28) {
          shared->scale=b.output.enc.scale;
          shared->offset=b.output.enc.offset;
        } else if (!b.output.codes.empty()) b.output.dequantize(shared ? shared->x : xbuf.data());
        else memcpy(xbuf.data(), obuf.data(), XN * 4);
      }
      if (trace || rc != QNN_SUCCESS) {
        using Ms = std::chrono::duration<double, std::milli>;
        fprintf(stderr, "chainrun graphExecute block=%d rc=0x%lx ms=%.3f arm_in_ms=%.3f arm_out_ms=%.3f\n",
                first+i, (unsigned long)rc, Ms(end-start).count(), Ms(start-before).count(),
                Ms(std::chrono::steady_clock::now()-end).count());
      }
      if (rc != QNN_SUCCESS) { ok = false; break; }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
    cachedParams=ok && shared;
    if (trace && shared) fprintf(stderr,"chainrun shared first=%d slot=%d ctxHits=%d embHit=%d loraHit=%d links=%d\n",
                                  first,slot,ctxHits,sameEmb,sameLora,nativeLinks);
    if (ok && !shared) {
      FILE* f = fopen(xo.c_str(), "wb");
      ok = f && fwrite(xbuf.data(), sizeof(float), XN, f) == XN;
      if (f && fclose(f)) ok = false;
    }
    if (ok) printf("done %.3f\n", ms);
    else printf("error\n");
    fflush(stdout);
  }
  return 0;
}

// vaerun: persistent runner for ONE single-input/single-output QNN HTP context binary (the TAEHV VAE decoder). Tensors may be fp32, fp16 or U16 in the
// binary; files are always fp32. Commands on stdin: "run IN OUT" -> prints "done <ms>"; "quit".
// usage: vaerun BACKEND.so SYSTEM.so CONTEXT.bin
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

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
static uint32_t tElems(const Qnn_Tensor_t& t) {
  uint32_t rank = t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
  const uint32_t* d = t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
  uint32_t n = 1;
  for (uint32_t i = 0; i < rank; i++) n *= d[i];
  return n;
}


static uint32_t tType(const Qnn_Tensor_t& t) { return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType; }

struct Endpoint {
  Qnn_ScaleOffset_t enc{};
  std::vector<float> host;
  std::vector<__fp16> fp16;
  std::vector<uint16_t> u16;
  bool bind(Qnn_Tensor_t& t) {
    const uint32_t n = tElems(t);
    const char* name = tName(t) ? tName(t) : "?";
    if (!n) return false;
    host.resize(n);
    switch (tType(t)) {
      case QNN_DATATYPE_FLOAT_32:
        setBuf(t, host.data(), n*4);
        break;
      case QNN_DATATYPE_FLOAT_16:
        fp16.resize(n);
        setBuf(t, fp16.data(), n*2);
        break;
      case QNN_DATATYPE_UFIXED_POINT_16: {
        const auto& q = t.version == QNN_TENSOR_VERSION_1 ? t.v1.quantizeParams : t.v2.quantizeParams;
        if (q.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) return false;
        enc = q.scaleOffsetEncoding;
        if (!std::isfinite(enc.scale) || enc.scale <= 0 || enc.offset > 0 || enc.offset < -65535) return false;
        u16.resize(n);
        setBuf(t, u16.data(), n*2);
        break;
      }
      default: return false;
    }
    fprintf(stderr,"vaerun tensor=%s type=%s elements=%u scale=%.10g offset=%d\n",name,
            u16.empty() ? (fp16.empty() ? "FP32" : "FP16") : "U16",n,enc.scale,enc.offset);
    return true;
  }
  bool encode() {
    for (float x:host) if (!std::isfinite(x)) return false;
    for (size_t i=0;i<fp16.size();++i) fp16[i]=host[i];
    if (!u16.empty()) {
      const float inv=1.f/enc.scale;
      for (size_t i=0;i<u16.size();++i)
        u16[i]=(uint16_t)std::clamp(std::nearbyint(host[i]*inv)-enc.offset,0.f,65535.f);
    }
    return true;
  }
  void decode() {
    for (size_t i=0;i<fp16.size();++i) host[i]=fp16[i];
    for (size_t i=0;i<u16.size();++i) host[i]=(u16[i]+enc.offset)*enc.scale;
  }
};

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: vaerun BACKEND SYSTEM CONTEXT.bin\n"); return 2; }
  void* hb = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  void* hs = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!hb || !hs) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
  typedef Qnn_ErrorHandle_t (*GetP)(const QnnInterface_t***, uint32_t*);
  typedef Qnn_ErrorHandle_t (*GetSP)(const QnnSystemInterface_t***, uint32_t*);
  const QnnInterface_t** provs = nullptr; uint32_t np = 0;
  if (!check(((GetP)dlsym(hb, "QnnInterface_getProviders"))(&provs, &np), "getProviders")) return 1;
  qi = provs[0]->QNN_INTERFACE_VER_NAME;
  const QnnSystemInterface_t** sprovs = nullptr; uint32_t nsp = 0;
  if (!check(((GetSP)dlsym(hs, "QnnSystemInterface_getProviders"))(&sprovs, &nsp), "getSystemProviders")) return 1;
  qsi = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  Qnn_BackendHandle_t backend = nullptr;
  if (!check(qi.backendCreate(nullptr, nullptr, &backend), "backendCreate")) return 1;
  Qnn_DeviceHandle_t device = nullptr;
  if (!check(qi.deviceCreate(nullptr, nullptr, &device), "deviceCreate")) return 1;
  bool burst=false;
  const bool trace=getenv("CHAINRUN_TRACE")!=nullptr;
  const char* build=nullptr;
  if (qi.backendGetBuildId) qi.backendGetBuildId(&build);
  if (trace) fprintf(stderr,"vaerun backend=%s build=%s backendCreate rc=0x0 deviceCreate rc=0x0 context=%s\n",argv[1],build?build:"?",argv[3]);
    // burst power profile (what qnn-net-run --perf_profile burst does)
  QnnDevice_Infrastructure_t infra = nullptr;
  if (qi.deviceGetInfrastructure && qi.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
    auto* hi = (QnnHtpDevice_Infrastructure_t*)infra;
    uint32_t pid = 0;
    if (hi->perfInfra.createPowerConfigId(0, 0, &pid) == QNN_SUCCESS) {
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
      const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dc, &rc, nullptr};
      auto rcPower=hi->perfInfra.setPowerConfig(pid, cfgs);
      burst=check(rcPower,"setPowerConfig");
      if (trace) fprintf(stderr,"vaerun setPowerConfig rc=0x%lx DCVS_V3 MAX rpc=100\n",(unsigned long)rcPower);
    }
  }


  if (!burst && getenv("CHAINRUN_REQUIRE_BURST")) { fprintf(stderr,"ERROR vaerun burst unavailable\n"); return 1; }
  std::vector<uint8_t> bin = readFile(argv[3]);
  if (bin.empty()) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
  QnnSystemContext_Handle_t sh = nullptr;
  if (!check(qsi.systemContextCreate(&sh), "systemContextCreate")) return 1;
  const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
  if (!check(qsi.systemContextGetBinaryInfo(sh, bin.data(), bin.size(), &bi, &bis), "getBinaryInfo")) return 1;
  const QnnSystemContext_GraphInfo_t* g = nullptr;
  if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) g = bi->contextBinaryInfoV1.graphs;
  else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) g = bi->contextBinaryInfoV2.graphs;
  else if (bi->version==QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) g = bi->contextBinaryInfoV3.graphs;
  if (!g) { fprintf(stderr,"ERROR vaerun no graph metadata\n"); return 1; }
  const char* gname; uint32_t nin, nout; Qnn_Tensor_t *gin, *gout;
  if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { auto& v = g->graphInfoV1; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
  else if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { auto& v = g->graphInfoV2; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
  else { auto& v = g->graphInfoV3; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
  Qnn_ContextHandle_t ctx = nullptr; Qnn_GraphHandle_t graph = nullptr;
  if (!check(qi.contextCreateFromBinary(backend, device, nullptr, bin.data(), bin.size(), &ctx, nullptr), "contextCreateFromBinary")) return 1;
  if (!check(qi.graphRetrieve(ctx, gname, &graph), "graphRetrieve")) return 1;
  if (nin != 1 || nout != 1) { fprintf(stderr, "expected 1 input and 1 output\n"); return 1; }
  Qnn_Tensor_t tin = gin[0], tout = gout[0];
  Endpoint input, output;
  if (!input.bind(tin) || !output.bind(tout)) { fprintf(stderr,"ERROR unsupported VAE tensor encoding\n"); return 1; }
  if (trace) fprintf(stderr,"vaerun graph=%s contextCreateFromBinary rc=0x0 graphRetrieve rc=0x0\n",gname);
  printf("ready\n"); fflush(stdout);
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream ss(line); std::string cmd, fi, fo; ss >> cmd >> fi >> fo;
    if (cmd == "quit") break;
    if (cmd != "run") continue;
    auto b = readFile(fi);
    if (b.size() != input.host.size() * 4) { fprintf(stderr, "bad input size %s\n", fi.c_str()); printf("error\n"); fflush(stdout); continue; }
    auto pre=std::chrono::steady_clock::now();
    memcpy(input.host.data(), b.data(), b.size());
    if (!input.encode()) { printf("error\n"); fflush(stdout); continue; }
    auto s0 = std::chrono::steady_clock::now();
    auto rc=qi.graphExecute(graph, &tin, 1, &tout, 1, nullptr, nullptr);
    auto end=std::chrono::steady_clock::now();
    if (rc==QNN_SUCCESS) output.decode();
    using Ms=std::chrono::duration<double,std::milli>;
    double ms=Ms(end-s0).count();
    if (trace || rc!=QNN_SUCCESS)
      fprintf(stderr,"vaerun graphExecute rc=0x%lx ms=%.3f arm_in_ms=%.3f arm_out_ms=%.3f\n",
              (unsigned long)rc,ms,Ms(s0-pre).count(),Ms(std::chrono::steady_clock::now()-end).count());
    FILE* f=rc==QNN_SUCCESS ? fopen(fo.c_str(),"wb") : nullptr;
    bool ok=f && fwrite(output.host.data(),4,output.host.size(),f)==output.host.size();
    if (f && fclose(f)) ok=false;
    if (ok) printf("done %.3f\n",ms); else printf("error\n");
    fflush(stdout);
  }
  return 0;
}

// sampler.cu: whether CUDA 13.5 on a GB10 loads and runs PTX with a sampler of its own (texmode_independent), module-scope .texref and
// .samplerref, and txq of a sampler, through the driver (cuModuleLoadData) and the runtime (cudaLibraryLoadData). Prints each call's result.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#define HEAD_IND ".version 9.0\n.target sm_121a, texmode_independent\n.address_size 64\n"
#define HEAD_UNI ".version 9.0\n.target sm_121a\n.address_size 64\n"
static const char* kObjects = HEAD_IND
    ".visible .entry k(.param .u64 t, .param .u64 s, .param .u64 out)\n{\n .reg .u64 %rd<8>; .reg .f32 %f<8>; .reg .b32 %r<4>;\n"
    " ld.param.u64 %rd1, [t]; ld.param.u64 %rd2, [s]; ld.param.u64 %rd3, [out];\n mov.f32 %f5, 0f3FC00000; mov.f32 %f6, 0f3F000000;\n"
    " tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, %rd2, {%f5, %f6}];\n st.global.f32 [%rd3], %f1;\n"
    " txq.filter_mode.b32 %r1, [%rd2]; st.global.b32 [%rd3+4], %r1;\n txq.width.b32 %r2, [%rd1]; st.global.b32 [%rd3+8], %r2;\n ret;\n}\n";
static const char* kRefsInd = HEAD_IND
    ".global .texref tr;\n.global .samplerref sr = { addr_mode_0 = clamp_to_edge, addr_mode_1 = clamp_to_edge, filter_mode = nearest };\n"
    ".visible .entry k(.param .u64 out)\n{\n .reg .u64 %rd<8>; .reg .f32 %f<8>; .reg .b32 %r<4>;\n ld.param.u64 %rd3, [out];\n"
    " mov.f32 %f5, 0f3FC00000; mov.f32 %f6, 0f3F000000;\n tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [tr, sr, {%f5, %f6}];\n st.global.f32 [%rd3], %f1;\n"
    " txq.filter_mode.b32 %r1, [sr]; st.global.b32 [%rd3+4], %r1;\n ret;\n}\n";
static const char* kRefsUni = HEAD_UNI
    ".global .texref tr;\n.visible .entry k(.param .u64 out)\n{\n .reg .u64 %rd<8>; .reg .f32 %f<8>;\n ld.param.u64 %rd3, [out];\n"
    " mov.f32 %f5, 0f3FC00000; mov.f32 %f6, 0f3F000000;\n tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [tr, {%f5, %f6}];\n st.global.f32 [%rd3], %f1;\n ret;\n}\n";

static CUarray make_array() {
  CUDA_ARRAY_DESCRIPTOR d = {4, 4, CU_AD_FORMAT_FLOAT, 1};
  CUarray a = nullptr;
  printf("array %d\n", (int)cuArrayCreate(&a, &d));
  float v[16];
  for (int i = 0; i < 16; i++) v[i] = float(i + 1);
  CUDA_MEMCPY2D c;
  memset(&c, 0, sizeof c);
  c.srcMemoryType = CU_MEMORYTYPE_HOST, c.srcHost = v, c.srcPitch = 16, c.dstMemoryType = CU_MEMORYTYPE_ARRAY, c.dstArray = a, c.WidthInBytes = 16, c.Height = 4;
  printf("copy %d\n", (int)cuMemcpy2D(&c));
  return a;
}
static CUtexObject object(CUarray a, CUfilter_mode filter) {
  CUDA_RESOURCE_DESC r;
  memset(&r, 0, sizeof r);
  r.resType = CU_RESOURCE_TYPE_ARRAY, r.res.array.hArray = a;
  CUDA_TEXTURE_DESC t;
  memset(&t, 0, sizeof t);
  t.addressMode[0] = t.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP, t.filterMode = filter;
  CUtexObject o = 0;
  printf("object filter%d %d\n", (int)filter, (int)cuTexObjectCreate(&o, &r, &t, nullptr));
  return o;
}
static void show(const char* what, CUresult launched, CUdeviceptr out) {
  const int sync = (int)cuCtxSynchronize();
  unsigned w[3] = {0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a};
  const int copy = (int)cuMemcpyDtoH(w, out, sizeof w);
  float f;
  memcpy(&f, &w[0], 4);
  printf("%s launch %d sync %d copy %d read %g (%08x) q1 %08x q2 %08x\n", what, (int)launched, sync, copy, f, w[0], w[1], w[2]);
}
int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  cuInit(0);
  cudaFree(0);
  CUcontext ctx;
  cuCtxGetCurrent(&ctx);
  CUdeviceptr out;
  cuMemAlloc(&out, 64);
  const CUarray a = make_array();
  const CUtexObject point = object(a, CU_TR_FILTER_MODE_POINT), linear = object(a, CU_TR_FILTER_MODE_LINEAR);
  char log[4096];
  for (int which = 0; which < 3; which++) {
    const char* src = which == 0 ? kObjects : which == 1 ? kRefsInd : kRefsUni;
    const char* name = which == 0 ? "independent_objects" : which == 1 ? "independent_refs" : "unified_texref";
    static char info[4096];
    CUjit_option opts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES};
    void* vals[] = {log, (void*)(size_t)sizeof log, info, (void*)(size_t)sizeof info};
    log[0] = 0, info[0] = 0;
    CUmodule m = nullptr;
    const int e = (int)cuModuleLoadDataEx(&m, src, 4, opts, vals);
    const char* text = nullptr;
    cuGetErrorName(CUresult(e), &text);
    printf("%s load %d %s log [%s] info [%s]\n", name, e, text ? text : "", log, info);
    if (!e) {
      int n = -1;
      cuModuleGetFunctionCount((unsigned*)&n, m);
      printf("%s functions %d\n", name, n);
      CUfunction fs[4] = {};
      const int en = (int)cuModuleEnumerateFunctions(fs, 4, m);
      for (int i = 0; i < n && i < 4; i++) {
        const char* fname = nullptr;
        const int gn = (int)cuFuncGetName(&fname, fs[i]);
        int regs = -1;
        const int ga = (int)cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fs[i]);
        printf("%s enumerate %d name %d [%s] regs %d %d\n", name, en, gn, fname ? fname : "", ga, regs);
        if (which == 0 && i == 0) {
          CUtexObject smp = point;
          void* args[] = {(void*)&point, (void*)&smp, (void*)&out};
          cuMemsetD8(out, 0x5a, 64);
          show("independent_objects enumerated_k", cuLaunchKernel(fs[i], 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr), out);
        }
      }
    }
    // the runtime's way
    cudaLibrary_t lib = nullptr;
    const int l = (int)cudaLibraryLoadData(&lib, src, nullptr, nullptr, 0, nullptr, nullptr, 0);
    printf("%s runtime_library %d last %d\n", name, l, (int)cudaGetLastError());
    if (!l) {
      cudaKernel_t k = nullptr;
      const int gk = (int)cudaLibraryGetKernel(&k, lib, "k");
      printf("%s runtime_kernel %d last %d\n", name, gk, (int)cudaGetLastError());
      if (!gk) {
        CUtexObject smp = point;
        void* both[] = {(void*)&point, (void*)&smp, (void*)&out};
        void* one[] = {(void*)&out};
        cuMemsetD8(out, 0x5a, 64);
        const int lk = (int)cudaLaunchKernel((const void*)k, dim3(1), dim3(1), which == 0 ? both : one, 0, nullptr);
        const int sk = (int)cudaDeviceSynchronize();
        unsigned w = 0;
        cuMemcpyDtoH(&w, out, 4);
        printf("%s runtime_launch %d sync %d last %d word %08x\n", name, lk, sk, (int)cudaGetLastError(), w);
      }
    }
    if (lib) cudaLibraryUnload(lib);
    if (e) continue;
    CUfunction f = nullptr;
    printf("%s function %d\n", name, (int)cuModuleGetFunction(&f, m, "k"));
    if (which == 0) {
      for (int s = 0; s < 3; s++) {
        CUtexObject smp = s == 0 ? point : s == 1 ? linear : 0;
        void* args[] = {(void*)&point, (void*)&smp, (void*)&out};
        cuMemsetD8(out, 0x5a, 64);
        char what[64];
        snprintf(what, sizeof what, "%s sampler%d", name, s);
        show(what, cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr), out);
      }
      void* args[] = {(void*)&linear, (void*)&point, (void*)&out};
      cuMemsetD8(out, 0x5a, 64);
      show("independent_objects texlinear_samplerpoint", cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr), out);
    } else {
      CUtexref r = nullptr;
      const int g = (int)cuModuleGetTexRef(&r, m, "tr");
      printf("%s gettexref %d\n", name, g);
      if (!g) {
        printf("%s setarray %d\n", name, (int)cuTexRefSetArray(r, a, CU_TRSA_OVERRIDE_FORMAT));
        printf("%s setformat %d\n", name, (int)cuTexRefSetFormat(r, CU_AD_FORMAT_FLOAT, 1));
        printf("%s setfilter %d\n", name, (int)cuTexRefSetFilterMode(r, CU_TR_FILTER_MODE_LINEAR));
      }
      void* args[] = {(void*)&out};
      cuMemsetD8(out, 0x5a, 64);
      show(name, cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr), out);
    }
    cuModuleUnload(m);
  }
  printf("end last %d\n", (int)cudaGetLastError());
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
#include "adapter.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

std::vector<uintptr_t> trace;
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
namespace {
int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("failed stage"); }
}
#include "k06_experts.cu"
SpkStatus spk_expert_ring(SpkRt*, const SpkExpertArgs*, void*) { emu::stop("ring"); }
SpkStatus spk_columns_w2(SpkRt*, const SpkExpertArgs*, bool, bool) { emu::stop("columns"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { emu::stop("prefill"); }
SpkStatus spk_mxfp4_prefill(SpkRt*, const SpkExpertArgs*) { emu::stop("prefill"); }
// The incompatible selectors are false on this record only. Refuse all other formats.
bool spk_s2_takes(const SpkExpertArgs* a) {
  if (a->experts.format != SPK_FMT_MXFP4 || a->experts.aux) emu::stop("not plain MXFP4");
  return false;
}
bool spk_expert_batch_takes(const SpkExpertArgs*) { emu::stop("line path"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { emu::stop("MX batch selector"); }
SpkStatus spk_mxfp4_batch_w1(SpkRt*, const SpkExpertArgs*) { emu::stop("MX batch"); }
SpkStatus spk_expert_batch(SpkRt*, const SpkExpertArgs*) { emu::stop("other batch"); }
SpkStatus spk_s2_experts(SpkRt*, const SpkExpertArgs*, uint32_t) { emu::stop("S2"); }

namespace {
void require(bool ok, const char* message) {
  if (!ok) { fprintf(stderr, "%s\n",message); exit(2); }
}
struct Guard {
  size_t n;
  std::vector<unsigned char> data;
  unsigned char* ptr;
  explicit Guard(size_t bytes, unsigned off=0):n(bytes),data(n+512,0xa5),ptr(data.data()+256-(uintptr_t(data.data())%128)+off) {
    memset(ptr,0,n);
  }
  void check() {
    for (auto p=data.data();p<ptr;p++) require(*p==0xa5,"front guard");
    for (auto p=ptr+n;p<data.data()+data.size();p++) require(*p==0xa5,"back guard");
  }
  void read() { require(fread(ptr,1,n,stdin)==n,"short input"); }
  void send() { check(); require(fwrite(ptr,1,n,stdout)==n,"short output"); }
};
} // namespace

static std::vector<Guard*> buffers;
void check_stage() {
  for (auto* b:buffers) b->check();
}

int main(int argc, char** argv) {
  constexpr unsigned record = 3342336, rows = 1, k = 768, mid = 4096;
  constexpr unsigned queue_bytes = 4*SPK_EXPERT_NEXT_BYTES+SPK_EXPERT_RING_BYTES;
  static_assert(queue_bytes==768);
  Guard w(12*record,64), norm(1536), x(rows*k*2), groups(4*(1+2*13+3*394));
  Guard h(rows*10*mid*2), y(rows*10*k*4), out(rows*k*2), queue(queue_bytes);
  buffers={&w,&norm,&x,&groups,&h,&y,&out,&queue};
  require(uintptr_t(w.ptr)%128==64,"expected 64-byte offset");
  memset(queue.ptr,0x6d,queue.n);
  const auto original_queue=queue.data;
  w.read(); norm.read();
  uint32_t n=0;
  require(fread(&n,4,1,stdin)==1 && n==rows,"wrong window");
  x.read(); groups.read();
  require(getchar()==EOF,"trailing input");
  const auto sw=w.data, sn=norm.data, sx=x.data, sg=groups.data;
  auto inputs_ok=[&] {
    require(w.data==sw && norm.data==sn && x.data==sx && groups.data==sg,"changed input or guard");
  };
  SpkRt* rt=emu::runtime(1);
  void* saved=rt->expert_next;
  rt->expert_next=queue.ptr;
  emu::B.rng=133;
  emu::weights(w.ptr,w.n);
  SpkExpertArgs a={};
  auto& t=a.experts;
  t.dev=w.ptr; t.bytes=w.n; t.stride_bytes=record; t.n=mid; t.k=k;
  t.format=SPK_FMT_MXFP4;
  t.sub_offsets[1]=1572864; t.sub_offsets[2]=1671168; t.sub_offsets[3]=3244032;
  a.rows=n; a.top_k=10; a.clamp=16; a.eps=1e-5f;
  a.a=x.ptr; a.groups=groups.ptr; a.h=h.ptr; a.y=y.ptr; a.out=out.ptr; a.latent_norm_weight=norm.ptr;
  if (argc==2 && !strcmp(argv[1],"refuse")) {
    const auto sh=h.data, sy=y.data, so=out.data, sq=queue.data;
    auto check=[&](SpkExpertArgs bad, SpkStatus want, const char* name) {
      auto got=spk_k_mxfp4_moe(rt,&bad);
      require(got==want && trace.empty(),name);
      inputs_ok();
      require(h.data==sh && y.data==sy && out.data==so && queue.data==sq,"refusal touched output/state");
      printf("%s %d %s\n",name,int(got),rt->err);
    };
    auto b=a; b.groups=nullptr; check(b,SPK_E_INVALID,"null_groups");
    b=a; b.experts.bytes--; check(b,SPK_E_INVALID,"partial_record");
    b=a; b.experts.k--; check(b,SPK_E_INVALID,"incomplete_group");
    b=a; b.top_k=33; check(b,SPK_E_INVALID,"top_k_overflow");
    b=a; b.h=h.ptr+2; check(b,SPK_E_UNSUPPORTED,"misaligned_h");
    b=a; b.experts.dev=w.ptr+2; check(b,SPK_E_UNSUPPORTED,"misaligned_records");
    b=a; b.latent_norm_weight=nullptr; check(b,SPK_E_INVALID,"missing_norm");
  } else {
    require(argc==1,"unexpected argument");
    require(spk_k_mxfp4_moe(rt,&a)==SPK_OK,rt->err);
    require(trace==std::vector<uintptr_t>{uintptr_t(k_expert<X_MXFP4,1,1>),
                                         uintptr_t(k_expert<X_MXFP4,2,1>),
                                         uintptr_t(k_expert_reduce)},"unexpected launch sequence");
    inputs_ok();
    require(queue.data==original_queue,"unexpected queue mutation");
    h.send(); y.send(); out.send(); queue.send();
  }
  rt->expert_next=saved;
  free(saved);
  delete rt;
}

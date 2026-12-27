/* entry.inc: what tests/l1_route/route.cpp includes as its L1_SOURCE here. It takes in the consumer's file (L1_COPY) and
 * makes the driver's call go to K13's spk_k_head_screen, which has to find the drafter's screen by its tag.
 *
 * Shared primitives are the core's. Two draft modes link now and are still refused: a sampled draft at its launch, and a
 * draft with a confidence at expf, which here is the C library's and not CUDA's. */
#include <cmath>

[[noreturn]] static float refused_expf(float) { emu::stop("k13_l1_route: REFUSED: expf of a draft's confidence"); }
#define expf refused_expf

template <class... K, class... A>
static void draft_launch(SpkRt* rt, void (*kernel)(K...), A&&... args) {
  if (letter((const void*)kernel) == 'D') emu::stop("k13_l1_route: REFUSED: k_pick_draw");
  observed_launch(rt, kernel, std::forward<A>(args)...);
}
#undef spk_launch
#define spk_launch draft_launch

#include L1_COPY

/* K13_CALL: "untagged" is the call without SPK_M2_HEAD_DRAFT, "full" asks for the full head, "x" and "untagged x" have no x. */
static SpkStatus through_k13(SpkRt* rt, SpkHeadArgs* a) {
  const char* set = getenv("K13_CALL");
  const std::string call = set ? set : "";
  std::vector<float> logits((size_t)a->rows * a->head.n);
  if (call.find("untagged") == std::string::npos) a->reserved = SPK_M2_HEAD_DRAFT;
  if (call == "full") a->ops = SPK_HEAD_FULL, a->logits = logits.data();
  if (!call.empty() && call.back() == 'x') a->x = nullptr;
  const SpkStatus status = spk_k_head_screen(rt, a);
  if (status != SPK_OK) fprintf(stderr, "%s\n", rt->err);
  return status;
}
#define spk_m2_draft_head_screen through_k13

#ifndef SPARKPLUG_TESTS_CLZ_CORE_PROBES_H
#define SPARKPLUG_TESTS_CLZ_CORE_PROBES_H

#include <stddef.h>
#include <stdint.h>

namespace clz_core_test {

bool run_coexist_probe(const uint32_t* masks, size_t n, uint64_t vis0_base, uint64_t* out_checksum);
bool run_optin_probe(const uint32_t* masks, size_t n, uint64_t vis0_base, uint64_t* out_checksum);

}  // namespace clz_core_test

#endif

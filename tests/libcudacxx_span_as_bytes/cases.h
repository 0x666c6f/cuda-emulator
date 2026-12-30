// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> fixed-extent as_bytes / as_writable_bytes replay cases and controls.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_SPANAB_HD __host__ __device__
#else
#define CUDA_EMU_SPANAB_HD
#endif

namespace span_as_bytes_checks {

struct alignas(8) Record {
  uint16_t tag;
  uint16_t flags;
  uint32_t payload;
};
static_assert(sizeof(Record) == 8);

using SpanR4 = cuda::std::span<Record, 4>;
using CSpanR4 = cuda::std::span<const Record, 4>;
using SpanR0 = cuda::std::span<Record, 0>;
using CSpanR0 = cuda::std::span<const Record, 0>;
using SpanRD = cuda::std::span<Record>;
using CSpanRD = cuda::std::span<const Record>;
using SpanU3 = cuda::std::span<uint64_t, 3>;
using CSpanU3 = cuda::std::span<const uint64_t, 3>;
using SpanI5 = cuda::std::span<int16_t, 5>;
using CSpanI5 = cuda::std::span<const int16_t, 5>;

// 1. Exact fixed-extent as_bytes return types and static byte extents:
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanR4>())),
                                   cuda::std::span<const cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanR4>())),
                                   cuda::std::span<const cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanU3>())),
                                   cuda::std::span<const cuda::std::byte, 24>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanU3>())),
                                   cuda::std::span<const cuda::std::byte, 24>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanI5>())),
                                   cuda::std::span<const cuda::std::byte, 10>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanI5>())),
                                   cuda::std::span<const cuda::std::byte, 10>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanR0>())),
                                   cuda::std::span<const cuda::std::byte, 0>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanR0>())),
                                   cuda::std::span<const cuda::std::byte, 0>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanRD>())),
                                   cuda::std::span<const cuda::std::byte, cuda::std::dynamic_extent>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanRD>())),
                                   cuda::std::span<const cuda::std::byte, cuda::std::dynamic_extent>>);

// 2. Exact fixed-extent as_writable_bytes return types and static byte extents:
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<SpanR4>())),
                                   cuda::std::span<cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<SpanU3>())),
                                   cuda::std::span<cuda::std::byte, 24>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<SpanI5>())),
                                   cuda::std::span<cuda::std::byte, 10>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<SpanR0>())),
                                   cuda::std::span<cuda::std::byte, 0>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<SpanRD>())),
                                   cuda::std::span<cuda::std::byte, cuda::std::dynamic_extent>>);

// 3. Nonzero-offset fixed subspan and round-trip byte-view return types:
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<SpanR4>().subspan<1, 2>())),
                                   cuda::std::span<cuda::std::byte, 16>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanR4>().subspan<2, 2>())),
                                   cuda::std::span<const cuda::std::byte, 16>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::as_writable_bytes(cuda::std::declval<SpanR4>()))),
                                   cuda::std::span<const cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::as_writable_bytes(cuda::std::declval<SpanR4>()))),
                                   cuda::std::span<cuda::std::byte, 32>>);

// 4. Negative compile-time controls (constness & wrong byte extent):
#ifdef CUDA_EMU_SPANAB_FAULT_WRITABLE_CONST
inline auto bad_writable_const(CSpanR4 s) { return cuda::std::as_writable_bytes(s); }
#endif

#ifdef CUDA_EMU_SPANAB_FAULT_MUTATE_AS_BYTES
inline void bad_mutate_as_bytes(SpanR4 s) { cuda::std::as_bytes(s)[0] = cuda::std::byte{0xFF}; }
#endif

#ifdef CUDA_EMU_SPANAB_FAULT_WRONG_BYTE_EXTENT_TYPE
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanR4>())),
                                   cuda::std::span<const cuda::std::byte, 4>>);
#endif

template <class ByteT, size_t E>
CUDA_EMU_SPANAB_HD inline uint64_t pack_le8(cuda::std::span<ByteT, E> b, size_t off) noexcept {
  uint64_t v = 0;
  for (size_t i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(cuda::std::to_integer<uint8_t>(b[off + i])) << (i * 8u);
  }
  return v;
}

CUDA_EMU_SPANAB_HD inline uint64_t pack_record(const Record& r) noexcept {
  return static_cast<uint64_t>(r.tag) |
         (static_cast<uint64_t>(r.flags) << 16u) |
         (static_cast<uint64_t>(r.payload) << 32u);
}

CUDA_EMU_SPANAB_HD inline uint64_t eval_case(int idx) noexcept {
  Record rbuf[4] = {
      {0x1122u, 0x3344u, 0x55667788u},
      {0xA1B2u, 0xC3D4u, 0x01020304u},
      {0xCAFEu, 0xBABEu, 0xDEADBEEFu},
      {0x0F1Eu, 0x2D3Cu, 0x4B5A6978u},
  };
  const Record cbuf[4] = {
      {0x1122u, 0x3344u, 0x55667788u},
      {0xA1B2u, 0xC3D4u, 0x01020304u},
      {0xCAFEu, 0xBABEu, 0xDEADBEEFu},
      {0x0F1Eu, 0x2D3Cu, 0x4B5A6978u},
  };
  uint64_t ubuf[3] = {
      0x0123456789ABCDEFull,
      0xFEDCBA9876543210ull,
      0x13579BDF2468ACE0ull,
  };
  int16_t ibuf[5] = {0x0102, -0x0304, 0x1234, -0x2345, 0x7F01};

  SpanR4 sr{rbuf};
  CSpanR4 csr{cbuf};
  SpanU3 su{ubuf};
  SpanI5 si{ibuf};

  switch (idx) {
    // Group 0: fixed_as_bytes_extents (0..7)
    case 0: {
      auto b = cuda::std::as_bytes(sr);
#ifdef CUDA_EMU_SPANAB_FAULT_WRONG_EXTENT
      size_t ext = sr.size();  // deliberate fault: element count 4 instead of byte extent 32
#else
      size_t ext = decltype(b)::extent;
#endif
      return ext * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(rbuf) ? 1ull : 0ull);
    }
    case 1: {
      auto b = cuda::std::as_bytes(csr);
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(cbuf) ? 1ull : 0ull);
    }
    case 2: {
      auto b = cuda::std::as_writable_bytes(sr);
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(rbuf) ? 1ull : 0ull);
    }
    case 3: {
      auto b = cuda::std::as_bytes(su);
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(ubuf) ? 1ull : 0ull);
    }
    case 4: {
      auto b = cuda::std::as_writable_bytes(su);
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(ubuf) ? 1ull : 0ull);
    }
    case 5: {
      auto b = cuda::std::as_bytes(si);
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(ibuf) ? 1ull : 0ull);
    }
    case 6: {
      auto b = cuda::std::as_writable_bytes(si);
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(ibuf) ? 1ull : 0ull);
    }
    case 7: {
      auto b = cuda::std::as_bytes(sr.subspan<1, 2>());
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull + b.size_bytes() * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(rbuf + 1) ? 1ull : 0ull);
    }

    // Group 1: fixed_as_bytes_object_rep (8..15)
    case 8:  return pack_le8(cuda::std::as_bytes(sr), 0);
    case 9:  return pack_le8(cuda::std::as_bytes(sr), 8);
    case 10: return pack_le8(cuda::std::as_bytes(sr), 16);
    case 11: return pack_le8(cuda::std::as_bytes(sr), 24);
    case 12: return pack_le8(cuda::std::as_bytes(csr), 16);
    case 13: return pack_le8(cuda::std::as_bytes(su), 8);
    case 14: return pack_le8(cuda::std::as_bytes(si), 0);
    case 15: {
      auto b = cuda::std::as_bytes(si);
      return (static_cast<uint64_t>(cuda::std::to_integer<uint8_t>(b[8])) |
              (static_cast<uint64_t>(cuda::std::to_integer<uint8_t>(b[9])) << 8u)) * 100ull +
             b.size();
    }

    // Group 2: fixed_as_writable_bytes_mutations (16..23)
    case 16: {
      auto wb = cuda::std::as_writable_bytes(sr).subspan<8, 8>();
      const uint8_t pat[8] = {0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u, 0x80u};
      for (size_t i = 0; i < 8; ++i) wb[i] = cuda::std::byte{pat[i]};
      return pack_record(rbuf[1]);
    }
    case 17: {
      auto wb = cuda::std::as_writable_bytes(sr).subspan<8, 8>();
      for (size_t i = 0; i < 8; ++i) wb[i] = cuda::std::byte{static_cast<uint8_t>(0xA0u + i)};
      return (pack_record(rbuf[0]) == 0x5566778833441122ull &&
              pack_record(rbuf[2]) == 0xDEADBEEFBABECAFEull)
                 ? pack_record(rbuf[0])
                 : 0ull;
    }
    case 18: {
      auto wb = cuda::std::as_writable_bytes(sr.subspan<1, 2>());
      const uint8_t pat[8] = {0xFEu, 0xDCu, 0xBAu, 0x98u, 0x76u, 0x54u, 0x32u, 0x10u};
      for (size_t i = 0; i < 8; ++i) wb[i] = cuda::std::byte{pat[i]};
      for (size_t i = 0; i < 8; ++i) wb[8 + i] = cuda::std::byte{static_cast<uint8_t>(0x11u * (i + 1))};
      return pack_record(rbuf[1]);
    }
    case 19: {
      auto wb = cuda::std::as_writable_bytes(sr.subspan<1, 2>());
      for (size_t i = 0; i < 8; ++i) wb[8 + i] = cuda::std::byte{static_cast<uint8_t>(0x11u * (i + 1))};
      return (pack_record(rbuf[0]) == 0x5566778833441122ull &&
              pack_record(rbuf[3]) == 0x4B5A69782D3C0F1Eull)
                 ? pack_record(rbuf[2])
                 : 0ull;
    }
    case 20: {
      auto wb = cuda::std::as_writable_bytes(su).last<8>();
      for (size_t i = 0; i < 8; ++i) wb[i] = cuda::std::byte{static_cast<uint8_t>(0x80u + i)};
      return (ubuf[0] == 0x0123456789ABCDEFull && ubuf[1] == 0xFEDCBA9876543210ull) ? ubuf[2] : 0ull;
    }
    case 21: {
      auto wb = cuda::std::as_writable_bytes(si).first<4>();
      wb[0] = cuda::std::byte{0xAAu};
      wb[1] = cuda::std::byte{0x55u};
      wb[2] = cuda::std::byte{0x01u};
      wb[3] = cuda::std::byte{0x80u};
      return (ibuf[2] == 0x1234 && ibuf[3] == -0x2345 && ibuf[4] == 0x7F01)
                 ? (static_cast<uint64_t>(static_cast<uint16_t>(ibuf[0])) |
                    (static_cast<uint64_t>(static_cast<uint16_t>(ibuf[1])) << 16u))
                 : 0ull;
    }
    case 22: {
      auto wb = cuda::std::as_writable_bytes(sr.first<1>());
      wb[0] = cuda::std::byte{0x77u};
      wb[7] = cuda::std::byte{0x99u};
      return pack_record(rbuf[0]);
    }
    case 23: {
      auto wb = cuda::std::as_writable_bytes(sr.last<1>());
      wb[2] = cuda::std::byte{0xEEu};
      wb[3] = cuda::std::byte{0xDDu};
      return pack_record(rbuf[3]);
    }

    // Group 3: byte_subspans_const_and_roundtrip (24..31)
    case 24: {
      auto b = cuda::std::as_bytes(cuda::std::as_writable_bytes(sr));
      return decltype(b)::extent * 1000000ull + b.size() * 1000ull +
             static_cast<uint64_t>(cuda::std::to_integer<uint8_t>(b[0])) * 10ull +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(rbuf) ? 1ull : 0ull);
    }
    case 25: {
      auto wb = cuda::std::as_writable_bytes(cuda::std::as_writable_bytes(sr));
      wb[0] = cuda::std::byte{0x42u};
      return decltype(wb)::extent * 1000000ull + static_cast<uint64_t>(rbuf[0].tag);
    }
    case 26: {
      auto sub = cuda::std::as_bytes(sr).first<8>();
      return decltype(sub)::extent * 100000000ull +
             static_cast<uint64_t>(sub.data() - cuda::std::as_bytes(sr).data()) * 1000000ull +
             (pack_le8(sub, 0) & 0xFFFFull);
    }
    case 27: {
      auto sub = cuda::std::as_bytes(sr).last<8>();
      return decltype(sub)::extent * 100000000ull +
             static_cast<uint64_t>(sub.data() - cuda::std::as_bytes(sr).data()) * 1000000ull +
             (pack_le8(sub, 0) & 0xFFFFull);
    }
    case 28: {
      auto sub = cuda::std::as_bytes(csr).subspan<16, 8>();
      return decltype(sub)::extent * 100000000ull +
             static_cast<uint64_t>(sub.data() - cuda::std::as_bytes(csr).data()) * 1000000ull +
             (pack_le8(sub, 0) & 0xFFFFull);
    }
    case 29: {
      SpanR0 z{rbuf + 2, 0};
      auto b = cuda::std::as_bytes(z);
      auto wb = cuda::std::as_writable_bytes(z);
      return (decltype(b)::extent == 0 ? 1000ull : 0ull) +
             (decltype(wb)::extent == 0 ? 100ull : 0ull) +
             (b.empty() && wb.empty() ? 10ull : 0ull) +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(rbuf + 2) &&
                      reinterpret_cast<const void*>(wb.data()) == reinterpret_cast<const void*>(rbuf + 2)
                  ? 1ull
                  : 0ull);
    }
    case 30: {
      CSpanR0 cz{cbuf + 3, 0};
      auto b = cuda::std::as_bytes(cz);
      return (decltype(b)::extent == 0 ? 1000ull : 0ull) +
             (b.size() == 0 && b.empty() ? 100ull : 0ull) +
             (reinterpret_cast<const void*>(b.data()) == reinterpret_cast<const void*>(cbuf + 3) ? 1ull : 0ull);
    }
    case 31: {
      SpanRD sd{rbuf, 4};
      auto b = cuda::std::as_bytes(sd);
      auto wb = cuda::std::as_writable_bytes(sd);
      wb[0] = cuda::std::byte{0x9Au};
      return (decltype(b)::extent == cuda::std::dynamic_extent ? 1000000ull : 0ull) +
             (decltype(wb)::extent == cuda::std::dynamic_extent ? 100000ull : 0ull) +
             b.size() * 1000ull +
             static_cast<uint64_t>(cuda::std::to_integer<uint8_t>(b[0]));
    }
  }
  return 0;
}

}  // namespace span_as_bytes_checks

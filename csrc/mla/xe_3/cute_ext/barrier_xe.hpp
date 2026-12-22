/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Upstream-ready Xe3P named hardware barrier & SLM fence primitives.
// Target SYCL-TLA header: <cute/arch/barrier_xe.hpp>
// Dependencies: <cute/config.hpp>, <cstdint> only (swap namespace to `cute`).

#include "../../../namespace_config.h"

#include <cute/config.hpp>

#include <cstdint>

namespace FLASH_NAMESPACE {
namespace cute_ext {

enum class XeBarrierRole : uint32_t {
  ProducerConsumer = 0u,
  Producer = 1u,
  Consumer = 2u,
};

CUTE_DEVICE void fence_slm() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_fence.slm.none.group\n" ::: "memory");
#endif
}

CUTE_DEVICE void fence_sw() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("fence_sw\n" ::: "memory");
#endif
}

// Runtime-ID hardware named barrier (for ring-slot indexed barriers).
struct XeRuntimeNamedBarrier {
  CUTE_DEVICE static void signal(uint32_t id, XeBarrierRole role,
                                 uint32_t producers, uint32_t consumers) {
#if defined(__SYCL_DEVICE_ONLY__)
    const uint32_t type = static_cast<uint32_t>(role);
    asm volatile("nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0> "
                 "%2(0,0)<0;1,0> %3(0,0)<0;1,0>\n"
                 :
                 : "rw.u"(id), "rw.u"(type), "rw.u"(producers),
                   "rw.u"(consumers));
#else
    (void)id;
    (void)role;
    (void)producers;
    (void)consumers;
#endif
  }

  CUTE_DEVICE static void wait(uint32_t id) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.wait %0(0,0)<0;1,0>\n" : : "rw.u"(id));
#else
    (void)id;
#endif
  }

  CUTE_DEVICE static void arrive_and_wait(uint32_t id, XeBarrierRole role,
                                          uint32_t producers,
                                          uint32_t consumers) {
    signal(id, role, producers, consumers);
    wait(id);
  }

  CUTE_DEVICE static void sync(uint32_t id, uint32_t count) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0>\n"
                 :
                 : "rw.u"(id), "rw.u"(count));
    asm volatile("nbarrier.wait %0(0,0)<0;1,0>\n" : : "rw.u"(id));
#else
    (void)id;
    (void)count;
#endif
  }

  CUTE_DEVICE static void signal_all(uint32_t id, uint32_t count) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0>\n"
                 :
                 : "rw.u"(id), "rw.u"(count));
#else
    (void)id;
    (void)count;
#endif
  }
};

// Compile-time immediate named barrier helpers: emitting immediate IDs lets
// vISA's updateNamedBarrier compute the exact barrier_count (e.g. 8 instead of
// conservatively setting all 32 barriers, which caps occupancy to 1 WG/XeCore).
template <uint32_t Id, XeBarrierRole Role, uint32_t Prod, uint32_t Cons>
CUTE_DEVICE void nbarrier_signal_imm() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("nbarrier.signal %0:ub %1:ub %2:ub %3:ub\n"
               :
               : "P"(Id), "P"(static_cast<uint32_t>(Role)), "P"(Prod),
                 "P"(Cons));
#endif
}

template <uint32_t Id> CUTE_DEVICE void nbarrier_wait_imm() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("nbarrier.wait %0:ub\n" : : "P"(Id));
#endif
}

template <uint32_t Id, XeBarrierRole Role, uint32_t Prod, uint32_t Cons>
CUTE_DEVICE void nbarrier_arrive_and_wait_imm() {
  nbarrier_signal_imm<Id, Role, Prod, Cons>();
  nbarrier_wait_imm<Id>();
}

template <uint32_t Id, uint32_t Count>
CUTE_DEVICE void nbarrier_signal_all_imm() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("nbarrier.signal %0:ub %1:ub\n" : : "P"(Id), "P"(Count));
#endif
}

template <uint32_t Id, uint32_t Count> CUTE_DEVICE void nbarrier_sync_imm() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("nbarrier.signal %0:ub %1:ub\n"
               "nbarrier.wait %0:ub\n"
               :
               : "P"(Id), "P"(Count));
#endif
}

template <uint32_t BaseId, XeBarrierRole Role, uint32_t Prod, uint32_t Cons>
CUTE_DEVICE void nbarrier_signal_slot2(uint32_t slot) {
  if (slot == 0u) {
    nbarrier_signal_imm<BaseId, Role, Prod, Cons>();
  } else {
    nbarrier_signal_imm<BaseId + 1u, Role, Prod, Cons>();
  }
}

template <uint32_t BaseId, XeBarrierRole Role, uint32_t Prod, uint32_t Cons>
CUTE_DEVICE void nbarrier_arrive_and_wait_slot2(uint32_t slot) {
  if (slot == 0u) {
    nbarrier_arrive_and_wait_imm<BaseId, Role, Prod, Cons>();
  } else {
    nbarrier_arrive_and_wait_imm<BaseId + 1u, Role, Prod, Cons>();
  }
}

template <uint32_t BaseId, XeBarrierRole Role, uint32_t Prod, uint32_t Cons>
CUTE_DEVICE void nbarrier_signal_slot3(uint32_t slot) {
  if (slot == 0u) {
    nbarrier_signal_imm<BaseId, Role, Prod, Cons>();
  } else if (slot == 1u) {
    nbarrier_signal_imm<BaseId + 1u, Role, Prod, Cons>();
  } else {
    nbarrier_signal_imm<BaseId + 2u, Role, Prod, Cons>();
  }
}

template <uint32_t BaseId, XeBarrierRole Role, uint32_t Prod, uint32_t Cons>
CUTE_DEVICE void nbarrier_arrive_and_wait_slot3(uint32_t slot) {
  if (slot == 0u) {
    nbarrier_arrive_and_wait_imm<BaseId, Role, Prod, Cons>();
  } else if (slot == 1u) {
    nbarrier_arrive_and_wait_imm<BaseId + 1u, Role, Prod, Cons>();
  } else {
    nbarrier_arrive_and_wait_imm<BaseId + 2u, Role, Prod, Cons>();
  }
}

template <uint32_t Slots, uint32_t BaseId, XeBarrierRole Role, uint32_t Prod,
          uint32_t Cons>
CUTE_DEVICE void nbarrier_signal_slot(uint32_t slot) {
  static_assert(Slots == 2u || Slots == 3u);
  if constexpr (Slots == 2u) {
    nbarrier_signal_slot2<BaseId, Role, Prod, Cons>(slot);
  } else {
    nbarrier_signal_slot3<BaseId, Role, Prod, Cons>(slot);
  }
}

template <uint32_t Slots, uint32_t BaseId, XeBarrierRole Role, uint32_t Prod,
          uint32_t Cons>
CUTE_DEVICE void nbarrier_arrive_and_wait_slot(uint32_t slot) {
  static_assert(Slots == 2u || Slots == 3u);
  if constexpr (Slots == 2u) {
    nbarrier_arrive_and_wait_slot2<BaseId, Role, Prod, Cons>(slot);
  } else {
    nbarrier_arrive_and_wait_slot3<BaseId, Role, Prod, Cons>(slot);
  }
}

CUTE_DEVICE uint32_t read_sr0() {
  uint32_t v = 0u;
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl OUT v_type=G type=UD num_elts=16 alias=<%0,0>\n"
               "mov (M1_NM, 16) OUT(0,0)<1> %%sr0(0,0)<0;1,0>\n"
               "}\n"
               : "=rw"(v));
#endif
  return v;
}

// Pre-encoded 1-GRF named-barrier gateway header (loop-invariant across tiles).
struct XeBarrierToken {
  uint32_t hdr;

  template <uint32_t BarId, XeBarrierRole Role, uint32_t ProdSgs,
            uint32_t ConsSgs>
  CUTE_DEVICE static XeBarrierToken make_imm() {
    uint32_t encoded = 0u;
    constexpr uint32_t kMsg =
        (BarId & 0xFFu) | ((static_cast<uint32_t>(Role) & 0x3u) << 14) |
        ((ProdSgs & 0xFFu) << 16) | ((ConsSgs & 0xFFu) << 24);
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl HDR v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 "mov (M1_NM, 1)  HDR(0,2)<1> %1:ud\n"
                 "}\n"
                 : "=rw"(encoded)
                 : "P"(kMsg));
#endif
    return XeBarrierToken{encoded};
  }

  template <uint32_t BarId, XeBarrierRole Role, uint32_t ProdSgs,
            uint32_t ConsSgs>
  CUTE_DEVICE static XeBarrierToken make_split(uint32_t hi_off) {
    uint32_t encoded = 0u;
    constexpr uint32_t kMsgBase =
        (BarId & 0xFFu) | ((static_cast<uint32_t>(Role) & 0x3u) << 14) |
        ((ProdSgs & 0xFFu) << 16) | ((ConsSgs & 0xFFu) << 24);
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl HDR v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 "add (M1_NM, 1) HDR(0,2)<1> %1(0,0)<0;1,0> %2:ud\n"
                 "}\n"
                 : "=rw"(encoded)
                 : "rw.u"(hi_off), "P"(kMsgBase));
#else
    (void)hi_off;
#endif
    return XeBarrierToken{encoded};
  }

  CUTE_DEVICE static XeBarrierToken make(uint32_t bar_id, XeBarrierRole role,
                                         uint32_t prod_sgs, uint32_t cons_sgs) {
    uint32_t encoded = 0u;
    const uint32_t msg =
        (bar_id & 0xFFu) | ((static_cast<uint32_t>(role) & 0x3u) << 14) |
        ((prod_sgs & 0xFFu) << 16) | ((cons_sgs & 0xFFu) << 24);
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl HDR v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 "mov (M1_NM, 1)  HDR(0,2)<1> %1(0,0)<0;1,0>\n"
                 "}\n"
                 : "=rw"(encoded)
                 : "rw.u"(msg));
#else
    (void)msg;
#endif
    return XeBarrierToken{encoded};
  }

  CUTE_DEVICE void arrive() const {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl HDR v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 "raw_sendg.0x3 (M1_NM, 1) %%null.0/0 HDR.0/64 %%null.0/0 "
                 "%%null(0,0)<0;1,0> %%null(0,0)<0;1,0> 0x5\n"
                 "}\n"
                 :
                 : "rw"(hdr)
                 : "memory");
#endif
  }

  // Keep lsc_fence.slm and raw_sendg barrier signal in one asm block so IGC
  // never loses the fence SBID wait across a basic-block merge.
  CUTE_DEVICE void fence_slm_and_arrive() const {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl HDR v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 "lsc_fence.slm.none.group\n"
                 "raw_sendg.0x3 (M1_NM, 1) %%null.0/0 HDR.0/64 %%null.0/0 "
                 "%%null(0,0)<0;1,0> %%null(0,0)<0;1,0> 0x5\n"
                 "}\n"
                 :
                 : "rw"(hdr)
                 : "memory");
#endif
  }

  CUTE_DEVICE void arrive_and_wait_dynamic() const {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl HDR    v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 ".decl HDR_UB v_type=G type=UB num_elts=64 alias=<%0,0>\n"
                 "raw_sendg.0x3 (M1_NM, 1) %%null.0/0 HDR.0/64 %%null.0/0 "
                 "%%null(0,0)<0;1,0> %%null(0,0)<0;1,0> 0x5\n"
                 "nbarrier.wait HDR_UB(0,8)<0;1,0>\n"
                 "}\n"
                 :
                 : "rw"(hdr)
                 : "memory");
#endif
  }
};

// Xe3P hardware named barrier (barId 1..15 / 17..31).
// IGC infers barrier_count=16 (or 32 when SplitPool=true) from immediate barId.
template <uint32_t BarId, XeBarrierRole Role, uint32_t ProdSgs,
          uint32_t ConsSgs, bool SplitPool = false>
struct XeNamedBarrier {
  static_assert(BarId >= 1u && BarId <= 31u, "Xe3P named barrier ID in 1..31");
  static_assert(
      !SplitPool || BarId <= 15u,
      "SplitPool adds +16 for the upper half, so BarId must be <= 15");

  CUTE_DEVICE static XeBarrierToken make_token(bool is_hi_half = false) {
    if constexpr (!SplitPool) {
      (void)is_hi_half;
      return XeBarrierToken::make_imm<BarId, Role, ProdSgs, ConsSgs>();
    } else {
      const uint32_t hi_off = is_hi_half ? 16u : 0u;
      return XeBarrierToken::make_split<BarId, Role, ProdSgs, ConsSgs>(hi_off);
    }
  }

  CUTE_DEVICE static void arrive(bool is_hi_half = false) {
    make_token(is_hi_half).arrive();
  }

  CUTE_DEVICE static void fence_slm_and_arrive(bool is_hi_half = false) {
    make_token(is_hi_half).fence_slm_and_arrive();
  }

  CUTE_DEVICE static void wait(bool is_hi_half = false) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (SplitPool) {
      if (is_hi_half) {
        asm volatile("nbarrier.wait %0:b\n" : : "P"(BarId + 16u) : "memory");
      } else {
        asm volatile("nbarrier.wait %0:b\n" : : "P"(BarId) : "memory");
      }
    } else {
      (void)is_hi_half;
      asm volatile("nbarrier.wait %0:b\n" : : "P"(BarId) : "memory");
    }
#else
    (void)is_hi_half;
#endif
  }

  CUTE_DEVICE static void arrive_and_wait(bool is_hi_half = false) {
    arrive(is_hi_half);
    wait(is_hi_half);
  }
};

} // namespace cute_ext
} // namespace FLASH_NAMESPACE

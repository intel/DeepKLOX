/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Upstream-ready Xe3P warp-specialized named-barrier pipeline primitives.
// Target SYCL-TLA header: <cutlass/pipeline/xe_pipeline.hpp>
// Dependencies: <cute/config.hpp>, <cute/arch/barrier_xe.hpp>, <cstdint> only.
//
// Provides Xe3P counterparts to CUTLASS's SM90/SM100 async pipeline utilities
// using hardware named barriers instead of mbarrier:
//   - XePipelineState<Stages>           : ring stage index + producer step
//   - XePingPong<T>                     : register-pinned 2-stage value pair
//   - XeNamedBarrierStage<...>          : 2-stage pre-encoded token channel
//                                         (single-pool 1..15 or split-pool
//                                         1..15 / 17..31)
//   - XeNamedBarrierRing<Stages, ...>   : 2/3-stage immediate-ID channel
//                                         (minimal barrier_count for 2-4 WG/EU)
//   - XeRuntimeBarrierRing<Prod, Cons>  : runtime-base multi-stage channel
//   - XePipelineAsync<Stages, ...>      : producer/consumer Ready+Free ring
//                                         (acquire/commit/wait/release/tail)

#include "../../../namespace_config.h"
#include "barrier_xe.hpp"

#include <cute/config.hpp>

#include <cstdint>

namespace FLASH_NAMESPACE {
namespace cute_ext {

// Ring stage cursor mirroring cutlass::PipelineState<Stages>.
template <uint32_t Stages> struct XePipelineState {
  static_assert(Stages >= 2u, "XePipelineState requires at least 2 stages");

  uint32_t index_ = 0u;
  uint32_t count_ = 0u;

  CUTE_DEVICE uint32_t index() const { return index_; }
  CUTE_DEVICE uint32_t count() const { return count_; }
  CUTE_DEVICE bool has_wrapped() const { return count_ >= Stages; }

  CUTE_DEVICE XePipelineState &operator++() {
    ++count_;
    if constexpr (Stages == 2u) {
      index_ ^= 1u;
    } else {
      index_ = (index_ + 1u == Stages) ? 0u : (index_ + 1u);
    }
    return *this;
  }
};

// Register-pinned 2-stage ping-pong pair (by-value select keeps both in GRFs).
template <typename T> struct XePingPong {
  T s0;
  T s1;

  CUTE_DEVICE T operator()(int stage) const { return stage ? s1 : s0; }
  CUTE_DEVICE T operator()(uint32_t stage) const { return stage ? s1 : s0; }
};

// 2-stage token-backed hardware named-barrier channel.
// Pre-encodes each stage's gateway header once outside the loop so hot-loop
// signals emit a single raw_sendg with zero address/header ALU. When SplitPool
// is true, is_hi_half selects barrier pool 17..31 (second 16-SG team in a
// 32-SG full-XeCore work-group).
template <uint32_t Id0, uint32_t Id1, uint32_t ProdSgs, uint32_t ConsSgs,
          bool SplitPool = false>
struct XeNamedBarrierStage {
  using Prod0 =
      XeNamedBarrier<Id0, XeBarrierRole::Producer, ProdSgs, ConsSgs, SplitPool>;
  using Prod1 =
      XeNamedBarrier<Id1, XeBarrierRole::Producer, ProdSgs, ConsSgs, SplitPool>;
  using Cons0 =
      XeNamedBarrier<Id0, XeBarrierRole::Consumer, ProdSgs, ConsSgs, SplitPool>;
  using Cons1 =
      XeNamedBarrier<Id1, XeBarrierRole::Consumer, ProdSgs, ConsSgs, SplitPool>;

  using Tokens = XePingPong<XeBarrierToken>;

  CUTE_DEVICE static Tokens make_producer(bool is_hi_half = false) {
    return {Prod0::make_token(is_hi_half), Prod1::make_token(is_hi_half)};
  }

  CUTE_DEVICE static Tokens make_consumer(bool is_hi_half = false) {
    return {Cons0::make_token(is_hi_half), Cons1::make_token(is_hi_half)};
  }

  CUTE_DEVICE static void arrive(const Tokens &tok, int stage) {
    tok(stage).arrive();
  }

  CUTE_DEVICE static void fence_and_arrive(const Tokens &tok, int stage) {
    tok(stage).fence_slm_and_arrive();
  }

  CUTE_DEVICE static void wait(const Tokens &tok, int stage,
                               bool is_hi_half = false) {
    if constexpr (SplitPool) {
      tok(stage).arrive_and_wait_dynamic();
    } else {
      tok(stage).arrive();
      if (stage == 0) {
        Cons0::wait(is_hi_half);
      } else {
        Cons1::wait(is_hi_half);
      }
    }
  }
};

// Compile-time immediate-ID multi-stage (2 or 3 stages) named-barrier channel.
// Immediate IDs let vISA's updateNamedBarrier compute the exact barrier_count
// (e.g. 8 or 10) required for 2-4 WGs/XeCore occupancy.
template <uint32_t Stages, uint32_t BaseId, uint32_t ProdSgs, uint32_t ConsSgs>
struct XeNamedBarrierRing {
  static_assert(Stages == 2u || Stages == 3u,
                "XeNamedBarrierRing supports 2 or 3 immediate stages");
  static_assert(BaseId >= 1u && BaseId + Stages - 1u <= 31u,
                "Xe3P named barrier IDs must stay in 1..31");

  CUTE_DEVICE static void signal(uint32_t stage) {
    nbarrier_signal_slot<Stages, BaseId, XeBarrierRole::Producer, ProdSgs,
                         ConsSgs>(stage);
  }

  CUTE_DEVICE static void fence_and_signal(uint32_t stage) {
    fence_slm();
    signal(stage);
  }

  CUTE_DEVICE static void arrive_and_wait(uint32_t stage) {
    nbarrier_arrive_and_wait_slot<Stages, BaseId, XeBarrierRole::Consumer,
                                  ProdSgs, ConsSgs>(stage);
  }
};

// Runtime-ID multi-stage named-barrier channel for arbitrary ring depths or
// split-pool base offsets (`bar_base = half_id * kHalfBarIds + BaseOff`).
template <uint32_t ProdSgs, uint32_t ConsSgs> struct XeRuntimeBarrierRing {
  CUTE_DEVICE static void signal(uint32_t bar_base, uint32_t stage) {
    XeRuntimeNamedBarrier::signal(bar_base + stage, XeBarrierRole::Producer,
                                  ProdSgs, ConsSgs);
  }

  CUTE_DEVICE static void fence_and_signal(uint32_t bar_base, uint32_t stage) {
    fence_slm();
    signal(bar_base, stage);
  }

  CUTE_DEVICE static void arrive_and_wait(uint32_t bar_base, uint32_t stage) {
    XeRuntimeNamedBarrier::arrive_and_wait(
        bar_base + stage, XeBarrierRole::Consumer, ProdSgs, ConsSgs);
  }
};

// Generic producer/consumer multi-stage SLM ring pipeline pairing an immediate
// Ready barrier ring (Producer -> Consumer) with a Free barrier ring
// (Releaser -> Producer), matching cutlass::PipelineAsync's protocol.
// ReleaseSgs defaults to ConsSgs for 2-role pipelines and may differ in 3-role
// pipelines (e.g. LD -> QK -> PV -> LD where PV releases K slots to LD).
template <uint32_t Stages, uint32_t ReadyBaseId, uint32_t FreeBaseId,
          uint32_t ProdSgs, uint32_t ConsSgs, uint32_t ReleaseSgs = ConsSgs>
struct XePipelineAsync {
  using State = XePipelineState<Stages>;
  using Ready = XeNamedBarrierRing<Stages, ReadyBaseId, ProdSgs, ConsSgs>;
  using Free = XeNamedBarrierRing<Stages, FreeBaseId, ReleaseSgs, ProdSgs>;

  CUTE_DEVICE static void producer_acquire(const State &st) {
    if (st.has_wrapped()) {
      Free::arrive_and_wait(st.index());
    }
  }

  CUTE_DEVICE static void producer_commit(const State &st) {
    Ready::fence_and_signal(st.index());
  }

  // Drain outstanding consumer releases before the producer exits so no
  // consumer signals a Free barrier with zero waiting producers.
  CUTE_DEVICE static void producer_tail(const State &st) {
    const uint32_t drain_n = (st.count() < Stages) ? st.count() : Stages;
    uint32_t s = (st.count() < Stages) ? 0u : st.index();
    for (uint32_t m = 0u; m < drain_n; ++m) {
      Free::arrive_and_wait(s);
      if constexpr (Stages == 2u) {
        s ^= 1u;
      } else {
        s = (s + 1u == Stages) ? 0u : (s + 1u);
      }
    }
  }

  CUTE_DEVICE static void consumer_wait(const State &st) {
    Ready::arrive_and_wait(st.index());
  }

  CUTE_DEVICE static void consumer_release(const State &st) {
    Free::signal(st.index());
  }
};

} // namespace cute_ext
} // namespace FLASH_NAMESPACE

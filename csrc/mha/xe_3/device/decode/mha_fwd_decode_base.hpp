/****************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ***************************************************************************************************/
/*! \file
    \brief Flash Attention V2 forward decode: definition of
    xe_fmha_fwd_decode_base<HeadDim>().

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Lifts the two host-side booleans (causal mask and GQA KV prefetch) into
// template arguments for the individual-scheduler, GQA-fused decode kernels, and calls
// `visit(Config{}, Schedule{})` with the result.
template <class ElementQ, class ElementK, class ElementV, int PipelineStages,
          class ShapeQK, class ShapePV, class ShapeOut, class SubgroupLayoutQK,
          bool BlhdLayout = false, class DisableKVPrefetch, class Visitor>
decltype(auto) xe_fmha_fwd_decode_gqa_individual(FmhaFwdArguments const& args,
                                                 DisableKVPrefetch disable_kv_prefetch,
                                                 Visitor&& visit) {
  auto run = [&](auto causal, auto disable_prefetch) {
    return visit(XeFmhaFwdConfig<decltype(causal)::value, /*BlockScale=*/false,
                                 ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                                 PipelineStages, ElementQ, ElementK, ElementV, float,
                                 /*kGqaFusion=*/true>{},
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,
                                   decltype(disable_prefetch)::value, BlhdLayout>{});
  };

  constexpr auto kOn  = cute::bool_constant<true>{};
  constexpr auto kOff = cute::bool_constant<false>{};
  // A cute::bool_constant prefetch switch instantiates only its own kernel.
  auto dispatch = [&](auto causal) {
    if constexpr (std::is_same_v<DisableKVPrefetch, bool>) {
      return disable_kv_prefetch ? run(causal, kOn) : run(causal, kOff);
    } else {
      return run(causal, disable_kv_prefetch);
    }
  };
  return args.is_causal ? dispatch(kOn) : dispatch(kOff);
}

// Instantiates the generic `run` only when `Enabled`; the disabled branch is unreachable and
// takes its result type from `fallback`, a launch the caller instantiates anyway.
template <bool Enabled, class Run, class Fallback, class Visitor>
decltype(auto) fmha_decode_if(Run&& run, Fallback&& fallback, Visitor&& visit) {
  if constexpr (Enabled) {
    return run(visit);
  } else {
    using Result = decltype(fallback());
    if constexpr (std::is_same_v<Result, cutlass::Status>) {
      return cutlass::Status::kErrorInternal;
    } else {
      return Result{};
    }
  }
}

template <class ElementQ, class ElementK, class ElementV, int PipelineStages,
          class ShapeQK, class ShapePV, class ShapeOut, class SubgroupLayoutQK,
          class Visitor>
decltype(auto) xe_fmha_fwd_decode_individual(FmhaFwdArguments const& args, Visitor&& visit) {
  auto run = [&](auto causal) {
    return visit(XeFmhaFwdConfig<decltype(causal)::value, /*BlockScale=*/false,
                                 ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                                 PipelineStages, ElementQ, ElementK, ElementV, float,
                                 /*kGqaFusion=*/false>{},
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{});
  };
  return args.is_causal ? run(cute::bool_constant<true>{}) : run(cute::bool_constant<false>{});
}

// Configuration selection of xe_fmha_fwd_decode_base<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdDecodeBase;

template <>
struct XeFmhaFwdDecodeBase<64> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_fp8<D>, _128, _64>;
    using SubgroupsK = _4;
    using PVTileN    = _64;
    using QKTileK    = _64;
    using HeadDimSize = _64;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                            \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                               QK, PV, OUT, SGL>(args, visit)                                  \
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    const bool disable_gqa_kv_prefetch =
        MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch(kv_blocks);

    // This fused GQA kernel steps Q rows by the sequence stride only: multi-token BLHD Q runs unfused.
    #define FMHA_RUN_Q_BUCKET(QK, PV, OUT, SGL)                                                   \
      (use_dynamic_split || (q_len > 1 && fmha_blhd_layout(args))                                 \
         ? FMHA_RUN_Q(QK, PV, OUT, SGL)                                                           \
         : xe_fmha_fwd_decode_gqa_individual<ElementQ, ElementK, ElementV, PipelineStages, \
                                                    QK, PV, OUT, SGL>(args, disable_gqa_kv_prefetch, visit))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q_BUCKET(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q_BUCKET(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q_BUCKET(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q_BUCKET(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q_BUCKET(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q_BUCKET(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_Q_BUCKET
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<96> {
  using Formats = dtype::BaseDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_fp8<D>, _128, _64>;
    using SubgroupsK = _4;
    using PVTileN    = _32;
    using QKTileK    = _32;
    using HeadDimSize = _96;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                            \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                               QK, PV, OUT, SGL>(args, visit)                                  \
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<128> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using SubgroupsK = _8;
    using PVTileN    = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using QKTileK    = _128;
    using HeadDimSize = _128;

    using ShapeQK4  = Shape<_4, _256, _128>;
    using ShapePV4  = Shape<_4, _64, _256>;
    using ShapeOut4 = Shape<_4, _128>;
    using SubgroupLayoutQK4 = Layout<Shape<_1, _8, _1>>;

    using ShapeQK4KV128 = Shape<_4, _128, _128>;
    using ShapePV4KV128 = Shape<_4, _64, _128>;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;        // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = _64;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<_3, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK32LargeRows = Shape<_32, KVTileSizeLargeRows, QKTileK>;
    using ShapePV32LargeRows = Shape<_32, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK32LargeRows = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int total_kv_len = args.seq_len_kv_cache + args.seq_len_kv;
    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(total_kv_len, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool short_cache_q8_candidate = args.seq_len_qo <= 8 &&
                                          args.seq_len_kv_cache > 0 &&
                                          args.seq_len_kv_cache <= 1024;
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool split_short_cache_q_rows = can_use_dynamic_split
                                       && short_cache_q8_candidate;
    const bool split_large_kv_work = can_use_dynamic_split
                                  && base_units * kv_blocks > saturation_cores;
    const bool use_dynamic_split = split_short_cache_q_rows || split_large_kv_work;
    // BLHD (NHD) data, read from the Q strides.
    const bool blhd = fmha_blhd_layout(args);

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                                \
      (blhd                                                                                           \
         ? visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,               \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},        \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,    \
                                   /*DisableGqaKVPrefetch=*/-1,                                       \
                                   /*BlhdLayout=*/D::kind != dtype::Kind::Fp4>{})                     \
         : visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,               \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},        \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))

    #define FMHA_RUN_INDIVIDUAL_Q(CAUSAL, QK, PV, OUT, SGL)                                  \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,           \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},    \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (blhd && D::kind == dtype::Kind::Fp4                                                                \
        ? fmha_decode_if<D::kind == dtype::Kind::Fp4>([&](auto& v) {                                      \
            return xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,            \
                                                 QK, PV, OUT, SGL>(args, v); },                           \
                                                 [&] { return FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL); }, visit)\
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : blhd                                                                                           \
           ? fmha_decode_if<D::kind != dtype::Kind::Fp4>([&](auto& v) {                                   \
               return xe_fmha_fwd_decode_gqa_individual<ElementQ, ElementK, ElementV, PipelineStages,     \
                                                        QK, PV, OUT, SGL, /*BlhdLayout=*/true>(           \
                   args, cute::bool_constant<MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch<QK>()>{},\
                   v); },                                                                                 \
                   [&] { return FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL); }, visit)                      \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    // Splitting across Q rows leaves the GQA group unfused, so each of the
    // batch * num_heads_q workgroups re-reads the whole KV cache. Split-K keeps
    // the group packed and reads each KV block once, but pays a full fp32 copy
    // of O per partition. Calibrated on CRI against 44 forced-path
    // A/B points (causal, hdim128, bf16 and fp8, cache 256..1024, seq_len_qo
    // 1/4/8); the rule below matches 42 of them. Both terms are load-bearing:
    //   batch=1 num_heads_q=40 num_heads_kv=4 seq_len_qo=4 cache=256 fp8 has 40
    //   workgroups but only 2.5 MB, and Q rows still win there, so the
    //   workgroup count alone over-predicts split-K.
    //   batch=4 num_heads_q=8 num_heads_kv=1 seq_len_qo=8 cache=1024 bf16 moves
    //   8 MB with 32 workgroups and Q rows win, so the footprint alone
    //   over-predicts split-K too.
    // Known misses, both left as-is because moving either threshold costs more
    // elsewhere: batch=1 num_heads_q=24 num_heads_kv=2 cache=1024 bf16,
    // and batch=1 num_heads_q=64 num_heads_kv=1 seq_len_qo=1 cache=1024 fp8
    // (64 Q heads share a single 0.5 MB KV head, which neither term
    // expresses).
    const int q_row_groups = args.batch * args.num_heads_q;
    const long long qrow_kv_bytes =
        1ll * args.batch * args.num_heads_q
            * (args.seq_len_kv + args.seq_len_kv_cache)
            * args.head_size_vo * 2 * sizeof_bits_v<ElementK> / 8;
    const bool qrow_beats_split = q_row_groups < 34
                               || qrow_kv_bytes < 3ll * 1024 * 1024;
    if (!blhd && split_short_cache_q_rows && base_units < 8 && qrow_beats_split) {
      if constexpr (dtype::is_bf16<D>) {
        const int q_row_work = args.batch * args.num_heads_q * args.seq_len_qo;
        if (q_row_work >= 120)
          return args.is_causal
            ? FMHA_RUN_INDIVIDUAL_Q(
                true, ShapeQK4KV128, ShapePV4KV128, ShapeOut4, SubgroupLayoutQK4)
            : FMHA_RUN_INDIVIDUAL_Q(
                false, ShapeQK4KV128, ShapePV4KV128, ShapeOut4, SubgroupLayoutQK4);
      }
      return args.is_causal
        ? FMHA_RUN_INDIVIDUAL_Q(true, ShapeQK4, ShapePV4, ShapeOut4, SubgroupLayoutQK4)
        : FMHA_RUN_INDIVIDUAL_Q(false, ShapeQK4, ShapePV4, ShapeOut4, SubgroupLayoutQK4);
    }

    const bool q16_for_small_kv = kv_blocks <= 2
                               && total_rows <= 48;
    const bool q16_for_medium_kv = kv_blocks > 2 && kv_blocks <= 8
                                && total_rows >= 24 && total_rows <= 48;
    const bool q32_for_many_rows = total_rows > 48;
    const bool q32_for_large_kv = kv_blocks > 40;
    const bool q32_rereads_kv = use_dynamic_split && total_rows > 32 && total_rows <= 48;
    const bool needs_more_parallelism = base_units < 32;
    const bool use_q16_tile = needs_more_parallelism
                           && (q16_for_small_kv || q16_for_medium_kv);
    const bool use_q32_tile = needs_more_parallelism
                           && (q32_for_many_rows || q32_for_large_kv)
                           && !q32_rereads_kv;

    // FP8 tiles must precede the Q8 branch, which also catches rows 49..64 with short KV.
    // The FP8 Q16 tile reuses the rows16 launch; `if constexpr` keeps other formats off FP8 Q32.
    constexpr bool kFp8E4M3 = std::is_same_v<D, dtype::Fp8E4M3>;
    const bool fp8_q16 = kFp8E4M3 && use_q16_tile;
    if constexpr (kFp8E4M3) {
      // fmha-split-label: fp8_q32
      if (!fp8_q16 && use_q32_tile)
        return FMHA_RUN_Q(ShapeQK32LargeRows, ShapePV32LargeRows, ShapeOut32,
                          SubgroupLayoutQK32LargeRows);
    }
    if (!fp8_q16 && (total_rows <= 8 || split_short_cache_q_rows))
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (fp8_q16 || total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_INDIVIDUAL_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<192> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = _128;
    using SubgroupsK = std::conditional_t<dtype::is_fp8<D>, _4, _8>;
    using PVTileN    = _32;
    using QKTileK    = _64;
    using HeadDimSize = _192;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                            \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                               QK, PV, OUT, SGL>(args, visit)                                  \
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<256> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using SubgroupsK = _4;
    using PVTileN    = _64;
    using QKTileK    = _128;
    using HeadDimSize = _256;

    using SGTileQ = _4;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _2;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, _32, _128>;
    using ShapePV64  = Shape<_64, _64, _32>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<_8, _1, _1>>;

    using ShapeQK8Small  = Shape<_8, KVTileSizeLargeRows, QKTileK>;
    using ShapePV8Small  = Shape<_8, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK8Small = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK16Small = Shape<_16, KVTileSizeLargeRows, QKTileK>;
    using ShapePV16Small = Shape<_16, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK16Small = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool tune_decode = (dtype::is_bf16<D> || dtype::is_fp8<D>) &&
        !args.is_causal && gqa_group >= 2;
    const int64_t total_kv = int64_t(args.seq_len_kv) + args.seq_len_kv_cache;
    const bool decode_persistent = tune_decode && total_rows <= 64 && base_units <= 32 && total_kv > 128;
    const bool use_dynamic_split = (can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores)
                                || decode_persistent;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                            \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                               QK, PV, OUT, SGL>(args, visit)                                  \
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if constexpr (dtype::is_bf16<D>) {
      if (tune_decode && gqa_group == 8 && total_rows <= 8 && base_units < 32 && total_kv >= 32768) {
        // fmha-split-label: rows8_bf16_small_split
        return FMHA_RUN_DYNAMIC(false, ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
      }

      // Small short-KV GQA8 grids are faster on the existing per-head path.
      const bool short_gqa8 = gqa_group == 8 &&
          ((base_units <= 4 && total_kv <= 1024) || (base_units <= 8 && kv_blocks == 1));
      if (fmha_blhd_layout(args) && q_len == 1 && (gqa_group == 8 || gqa_group == 16)
          && !short_gqa8) {
        // Pack the shared-KV heads as in varlen decode; P=1 writes the final output directly.
        #define FMHA_RUN_NHD(QK, PV, OUT, SGL)                                             \
          visit(XeFmhaFwdConfig<false, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                                ElementQ, ElementK, ElementV, float>{},                   \
                XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                                  /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>{})
        if (gqa_group == 8 && !(total_kv >= 4096 && base_units >= 256))
          // fmha-split-label: rows8_bf16_nhd
          return FMHA_RUN_NHD(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
        // fmha-split-label: rows16_bf16_nhd
        return FMHA_RUN_NHD(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
        #undef FMHA_RUN_NHD
      }
    } else if constexpr (dtype::is_fp8<D>) {
      if (tune_decode && total_rows <= 16) {
        if (total_rows <= 8)
          // fmha-split-label: rows8_fp8_small
          return FMHA_RUN_Q(ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
        // fmha-split-label: rows16_fp8_small
        return FMHA_RUN_Q(ShapeQK16Small, ShapePV16Small, ShapeOut16, SubgroupLayoutQK16Small);
      }
    }

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<512> {
  using Formats = dtype::BaseDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // 4 Q rows per subgroup (128 GRF O accumulator) keep Q resident in registers.
    using KVTileSize  = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using SubgroupsK  = _4;
    using PVTileN     = _64;
    using QKTileK     = _64;
    using HeadDimSize = _512;

    using SGTileQ = _4;

    constexpr bool kFp8 = dtype::is_fp8<D>;
    using ShapeQK8        = std::conditional_t<kFp8, Shape<_8, _128, _128>, Shape<_8, _128, _64>>;   // (q,k,d)
    using ShapePV8Split   = std::conditional_t<kFp8, Shape<_8, _256, _128>, Shape<_8, _64, _128>>;   // (q,v,k)
    using ShapePV8Gqa     = std::conditional_t<kFp8, Shape<_8, _128, _128>, Shape<_8, _64, _128>>;   // (q,v,k)
    using ShapeOut8       = Shape<_8, HeadDimSize>;                                                  // (q,v)
    using SubgroupLayoutQK8Split = std::conditional_t<kFp8, Layout<Shape<_2, _4, _1>>, Layout<Shape<_2, _8, _1>>>;
    using SubgroupLayoutQK8Gqa   = std::conditional_t<kFp8, Layout<Shape<_4, _4, _1>>, Layout<Shape<_2, _8, _1>>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using SubgroupsKLargeRows = _2;

    using ShapeQK32  = Shape<_32, KVTileSizeLargeRows, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, std::conditional_t<kFp8, _128, QKTileK>>;
    using ShapePV64  = Shape<_64, std::conditional_t<kFp8, _128, PVTileN>, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_CONFIG(CAUSAL, GQA, QK, PV, OUT, SGL)                                    \
      XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,               \
                      ElementQ, ElementK, ElementV, float, GQA>

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/false, QK, PV, OUT, SGL){},                \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                             \
         ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                                         QK, PV, OUT, SGL>(args, visit)                                   \
         : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(FMHA_CONFIG(/*CausalMask=*/true, /*kGqaFusion=*/true, QK, PV, OUT, SGL){},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(FMHA_CONFIG(/*CausalMask=*/false, /*kGqaFusion=*/true, QK, PV, OUT, SGL){},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    #define FMHA_RUN_DYNAMIC_NO_KV_PREFETCH(CAUSAL, QK, PV, OUT, SGL)                     \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/false, QK, PV, OUT, SGL){},                \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, 1>{})

    if (total_rows <= 8)
      return fmha_blhd_layout(args)
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,
                                        ShapeQK8, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa>(args, visit)
        : use_dynamic_split
        ? (args.is_causal
             ? FMHA_RUN_DYNAMIC_NO_KV_PREFETCH(true, ShapeQK8, ShapePV8Split, ShapeOut8, SubgroupLayoutQK8Split)
             : FMHA_RUN_DYNAMIC_NO_KV_PREFETCH(false, ShapeQK8, ShapePV8Split, ShapeOut8, SubgroupLayoutQK8Split))
        : (args.is_causal
             ? visit(FMHA_CONFIG(true, /*kGqaFusion=*/true, ShapeQK8, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa){},
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})
             : visit(FMHA_CONFIG(false, /*kGqaFusion=*/true, ShapeQK8, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa){},
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{}));
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_DYNAMIC_NO_KV_PREFETCH
    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
    #undef FMHA_CONFIG
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_decode_base(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeBase<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device

/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE compile-time configuration.
#pragma once

#include <type_traits>

namespace megamoe {

struct SoftmaxTopK;
struct SigmoidBiasTopK;
struct SqrtSoftplusBiasTopK;

// Sub-group width.
constexpr int kSG = 16;

// MXFP4 MegaMOE parameters of one token capacity.
template <int MaxTokens> struct Mxfp4Moe {
  static_assert(MaxTokens <= kSG && MaxTokens % 8 == 0);
  static constexpr int kMaxTokens = MaxTokens;
  // Work-group geometry and register file.
  static constexpr int kSubgroups = 64;
  static constexpr int kHalfSG = kSubgroups / 2;
  static constexpr int kThreads = kSG * kSubgroups;
  // Register file: 0 lets the compiler pick it. Before DPC++ 2026.3 the
  // library links in the 512-GRF legacy mode, which cannot hold 1024 items.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260300
  static constexpr int kGrf = 0;
#else
  static constexpr int kGrf = 128;
#endif
  static constexpr int kMaxTopK = 16;
  static constexpr int kMaxPairs = kMaxTokens * kMaxTopK;
  // In-kernel router, used only with router_weight: softmax top-kTopK of
  // kExperts logits, renormalized (Qwen3.8's). Caller top-k takes any expert
  // count and top-k.
  using Router = SoftmaxTopK;
  static constexpr int kExperts = 512;
  static constexpr int kTopK = 10;
  // x arrives in bf16 and the kernel quantizes it.
  static constexpr bool kGivenX = false;
  // No SwiGLU limit on the activations.
  static constexpr bool kSwigluClamp = false;
  // Shared expert weights in BF16.
  static constexpr bool kSharedMx8 = false;
  // Routed experts in MXFP4 (W4A4).
  static constexpr bool kW16 = false;
  // Routed experts in MXFP8 (W8A8) instead of MXFP4.
  static constexpr bool kRoutedMx8 = false;
  // A routed task is one unit on every sub-group, not two units on a half each.
  static constexpr bool kOneUnit = false;
  // The tasks past the last full round (at most half a round) run one unit a
  // task on a whole work-group, so that the last round is half as long.
  static constexpr bool kTailSplit = false;
  // The MXFP4 shared expert (expert index Args::n_local) is held apart from
  // the expert tables: Args::shared_ptrs.
  static constexpr bool kSharedApart = false;
  // Per-expert FP32 GEMM bias with caller top-k.
  static constexpr bool kBiasedRouted = false;
  static constexpr bool kFp16 = false;
  static constexpr bool kPairOut = false;
  static constexpr int kPairHidden = 0;
  static constexpr bool kPairSerialDown = false;
  // Sub-groups of the top-k sort: 16 keys each, a power of two.
  static constexpr int kRouteSG =
      1 << (32 - __builtin_clz((kExperts + kSG - 1) / kSG - 1));
  // Activation columns of a routed unit.
  static constexpr int kSlice = 64;
  static constexpr int kSliceBlocks = 2 * kSlice / kSG;
  // Tiles per w13 / w2 2D load.
  static constexpr int kBL13 = 2;
  static constexpr int kBL2 = 2;
  // Dense task: 16-column blocks, each on kSubgroups / kDenseBlk sub-groups.
  static constexpr int kDenseBlk = 2;
  // Router GEMM task: as kDenseBlk.
  static constexpr int kRouterBlk = 2;
  // The router and shared-gate_up tasks share one dense_task call site
  // (SoftmaxRouter256 only; other kernels keep their two call sites).
  static constexpr bool kUnifyDense = false;
  // Shared down task: output columns and K parts.
  static constexpr int kSh2Blk = 16;
  static constexpr int kSh2Cols = kSh2Blk * kSG;
  static constexpr int kSh2Parts = kSubgroups / kSh2Blk;
  static constexpr int kSyncLen = 6 + 3 * kSG + 2 * kMaxPairs;
};

// Base with x already in MXFP4 from the caller (Args::xq_in / xs_in).
template <class Base> struct GivenX : Base {
  static constexpr bool kGivenX = true;
};

// Base with Args::swiglu_limit applied to the routed and shared activations.
template <class Base> struct SwigluClamp : Base {
  static constexpr bool kSwigluClamp = true;
};

// Base whose last partial round of routed tasks is split (see kTailSplit).
template <class Base> struct TailSplit : Base {
  static constexpr bool kTailSplit = true;
};

// Base with the shared expert in tensors of its own.
template <class Base> struct SharedApart : Base {
  static constexpr bool kSharedApart = true;
};

// Base with an MXFP8 (W8A8) shared expert.
template <class Base> struct SharedMxfp8 : Base {
  static constexpr bool kSharedMx8 = true;
};

// Bias uses the logits and shared-gate slots and is added once per routed row.
template <class Base> struct BiasedRouted : Base {
  static_assert(!Base::kSharedApart && !Base::kSharedMx8 && !Base::kW16 &&
                !Base::kRoutedMx8 && !Base::kPairOut && !Base::kGivenX &&
                !Base::kOneUnit && !Base::kTailSplit && Base::kSwigluClamp &&
                std::is_same_v<typename Base::Router, SoftmaxTopK>);
  static constexpr bool kBiasedRouted = true;
  // Keep eight hardware threads per EU for the 1024-work-item group.
  // maximum_registers<192> needs DPC++ 2026.4; older compilers take 128.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
  static constexpr int kGrf = 192;
#else
  static constexpr int kGrf = 128;
#endif
};

// Base with MXFP8 (W8A8) routed experts: e4m3 weights in the grouped GEMM's
// prepacked image, x and the activations MXFP8-quantized in the kernel.
template <class Base> struct RoutedMxfp8 : Base {
  static constexpr bool kRoutedMx8 = true;
};

// Unweighted expert rows, checkpoint MXFP4 weights and OCP activation scales.
template <class Base> struct PairRows : Base {
  static constexpr bool kPairOut = true;
  // maximum_registers<192> needs DPC++ 2026.4; older compilers take 128, which
  // still fits the 1024-work-item work-group.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
  static constexpr int kGrf = 192;
#else
  static constexpr int kGrf = 128;
#endif
};

constexpr int kPairWideSlice = 128;
constexpr int kPairFixedHidden = 4096;
constexpr int kPairLargeSlice = 256;

template <class Base> struct WidePairRows : PairRows<Base> {
  static constexpr int kSlice = kPairWideSlice;
  static constexpr int kSliceBlocks = 2 * kSlice / kSG;
};

template <class Base> struct FixedHiddenPairRows : WidePairRows<Base> {
  static constexpr int kPairHidden = kPairFixedHidden;
  static_assert(kPairHidden % 128 == 0);
};

template <class Base> struct LargeSlicePairRows : FixedHiddenPairRows<Base> {
  static constexpr int kSlice = kPairLargeSlice;
  static constexpr int kSliceBlocks = 2 * kSlice / kSG;
  static constexpr bool kPairSerialDown = true;
};

inline int pair_slice(int64_t intermediate) {
  return intermediate % kPairWideSlice == 0 ? kPairWideSlice : 64;
}

// Base with the GLM-5.x router: sigmoid + bias, top-8 of 256 experts
// (Args::router_bias), weights renormalized.
template <class Base> struct SigmoidBiasRouter : Base {
  using Router = SigmoidBiasTopK;
  static constexpr int kExperts = 256;
  static constexpr int kTopK = 8;
  static constexpr int kRouterBlk = 1;
  static constexpr int kRouteSG =
      1 << (32 - __builtin_clz((kExperts + kSG - 1) / kSG - 1));
};

// Base with the DSv4 / DSv4.1 router: sqrt(softplus(logit)) + bias, top-6 of
// NumExperts (256 or 384) experts (Args::router_bias), unbiased scores
// renormalized.
template <class Base, int NumExperts = 384>
struct SqrtSoftplusBiasRouter : Base {
  using Router = SqrtSoftplusBiasTopK;
  static constexpr int kExperts = NumExperts;
  static constexpr int kTopK = 6;
  static constexpr int kRouterBlk = NumExperts == 256 ? 1 : 2;
  static constexpr int kRouteSG =
      1 << (32 - __builtin_clz((kExperts + kSG - 1) / kSG - 1));
};
template <class Base>
using SqrtSoftplusBiasRouter256 = SqrtSoftplusBiasRouter<Base, 256>;
template <class Base>
using SqrtSoftplusBiasRouter384 = SqrtSoftplusBiasRouter<Base, 384>;

// Base with 256-expert top-8 softmax router, weights renormalized.
template <class Base> struct SoftmaxRouter256 : Base {
  using Router = SoftmaxTopK;
  static constexpr int kExperts = 256;
  static constexpr int kTopK = 8;
  static constexpr int kRouterBlk = 2;
  static constexpr bool kUnifyDense = true;
  static constexpr int kRouteSG =
      1 << (32 - __builtin_clz((kExperts + kSG - 1) / kSG - 1));
};

// Base whose routed task is one unit on every sub-group.
template <class Base> struct OneUnitTasks : Base {
  static constexpr bool kOneUnit = true;
};

// Tokens of a BF16 / FP16 call.
constexpr int kW16MaxTokens = 4;

// Task layout by the tasks of the default one (two slice-column units a
// task, tasks = pairs * I / slice / 2): 0 the default, 1 one unit a task on
// all sub-groups, 2 one half-width unit (if max_mode allows). A task is a
// work-group's chain of work, so with fewer tasks than work-groups split
// them (the largest count that fits), and (if more) with a few more than one
// a work-group split them to avoid a second round of a few.
inline int task_mode(int64_t pairs, int64_t intermediate, int slice,
                     int64_t workers, int max_mode, bool more) {
  const int64_t tasks = (pairs * (intermediate / slice) + 1) / 2;
  if (tasks > workers)
    return more && tasks <= workers + workers / 2 ? 1 : 0;
  if (2 * tasks > workers)
    return 0;
  return max_mode >= 2 && 4 * tasks <= workers ? 2 : 1;
}

// Routed tasks of a layout (see task_mode).
inline int64_t routed_task_count(int64_t pairs, int64_t intermediate, int slice,
                                 int mode) {
  const int64_t units =
      pairs * (intermediate / (mode == 2 ? slice / 2 : slice));
  return mode ? units : (units + 1) / 2;
}

// Base with BF16 or FP16 routed experts: weights in the grouped GEMM's DPAS B
// image, x and the activations unquantized, on half-size work-groups with the
// large register file.
template <class Base, bool Fp16, int Slice = 32, bool OneUnit = false>
struct RoutedW16 : Base {
  static constexpr bool kW16 = true;
  static constexpr bool kFp16 = Fp16;
  static constexpr bool kOneUnit = OneUnit;
  static constexpr int kSubgroups = 32;
  static constexpr int kHalfSG = kSubgroups / 2;
  static constexpr int kThreads = kSG * kSubgroups;
  static constexpr int kGrf = 256;
  // Narrower units: no activation quantization groups to keep whole.
  static constexpr int kSlice = Slice;
  static constexpr int kSliceBlocks = 2 * kSlice / kSG;
  // One 16-column block a sub-group, two K atoms a load.
  static constexpr int kBL13 = 1;
  static constexpr int kBL2 = 1;
  static constexpr int kSh2Parts = kSubgroups / Base::kSh2Blk;
};

} // namespace megamoe

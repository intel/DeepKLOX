/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE compile-time configuration.
#pragma once

namespace megamoe_small {

struct SoftmaxTopK;

// Work-group geometry: 16-lane sub-groups, 64 a work-group.
constexpr int kSG = 16;
constexpr int kSubgroups = 64;
constexpr int kHalfSG = kSubgroups / 2;
constexpr int kThreads = kSG * kSubgroups;

// Model and partitioning parameters of one MegaMOE instantiation.
template <int MaxTokens> struct Qwen38Mxfp4 {
  static_assert(MaxTokens <= kSG && MaxTokens % 8 == 0);
  static constexpr int kMaxTokens = MaxTokens;
  static constexpr int kMaxTopK = 16;
  static constexpr int kMaxPairs = kMaxTokens * kMaxTopK;
  // In-kernel router: softmax top-kTopK of kExperts logits, renormalized.
  using Router = SoftmaxTopK;
  static constexpr int kExperts = 512;
  static constexpr int kTopK = 10;
  // x arrives in bf16 and the kernel quantizes it.
  static constexpr bool kGivenX = false;
  // Top-k from the in-kernel router.
  static constexpr bool kGivenIds = false;
  // No SwiGLU limit on the activations.
  static constexpr bool kSwigluClamp = false;
  // Shared expert weights in BF16.
  static constexpr bool kSharedMx8 = false;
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

// Base with the top-k ids and weights from the caller (Args::ids / wts).
template <class Base> struct GivenIds : Base {
  static constexpr bool kGivenIds = true;
};

// Base with Args::swiglu_limit applied to the routed and shared activations.
template <class Base> struct SwigluClamp : Base {
  static constexpr bool kSwigluClamp = true;
};

// Base with an MXFP8 (W8A8) shared expert.
template <class Base> struct SharedMxfp8 : Base {
  static constexpr bool kSharedMx8 = true;
};

// Base with 256-expert top-8 softmax router, weights renormalized.
template <class Base> struct SoftmaxRouter256 : Base {
  static constexpr int kExperts = 256;
  static constexpr int kTopK = 8;
  static constexpr int kRouteSG =
      1 << (32 - __builtin_clz((kExperts + kSG - 1) / kSG - 1));
};

} // namespace megamoe_small

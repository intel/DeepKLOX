/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

/*! \file
    \brief Single source of truth for the MoE scale-surface geometry, shared by
           the device kernels and the host scale packer.

    Dependency-free on purpose: the device scale tensors (collective/moe_dtype_mma.hpp)
    and the host-side scale surface geometry (scale_surface_geom in
    runner/moe_setup_inputs.hpp) both include this, so the padding
    constants cannot drift between host allocation and kernel strides. A mismatch
    is silent: the kernel reads into the next expert's stripe rather than faulting.
*/

#pragma once

namespace deepklox::moe {

// Per-expert padding of the scale-B N extent (and the tensor N stripe) for the
// 2D block-scale load surface. Power of two — the kernels use bitwise round-up.
constexpr int kScaleAlign = 64;

// Legacy spelling, kept so host call sites read naturally next to round_up_align.
constexpr int kBlockScaleAlign = kScaleAlign;

// Per-expert padding of the scale-A rows: keeps each 2D load pitch a multiple of
// 4 bytes. Power of two.
constexpr int kScaleAlignA = 4;

// Every expert's scale-A block starts on this byte boundary (the 2D block load base rule).
constexpr int kScaleBaseAlignBytes = 64;

// One expert's scale-A block: round_up(m, kScaleAlignA) rows x scale_k elements, padded so
// the next expert's block starts kScaleBaseAlignBytes aligned. align_elems is
// kScaleBaseAlignBytes / element bytes (a power of two); scale_k == 0 means no scales.
struct ScaleABlock {
  int scale_k = 0;
  int align_elems = 1;
  constexpr ScaleABlock() = default;
  constexpr ScaleABlock(int scale_k, int elem_bytes)
      : scale_k(scale_k), align_elems(kScaleBaseAlignBytes / elem_bytes) {}
  // m rounded up to kScaleAlignA: the block's leading dimension.
  template <class Int>
  static constexpr Int rows(Int m) {
    return (m + kScaleAlignA - 1) & ~Int(kScaleAlignA - 1);
  }
  template <class Int>
  constexpr Int elems(Int m) const {
    const Int n = rows(m) * scale_k;
    return (n + align_elems - 1) & ~Int(align_elems - 1);
  }
  // An upper bound on the surface of any counts that sum to total_m over num_experts.
  template <class Int>
  constexpr Int max_elems(Int total_m, Int num_experts) const {
    const Int n = (total_m + (kScaleAlignA - 1) * num_experts) * scale_k + (align_elems - 1) * num_experts;
    return n & ~Int(align_elems - 1);
  }
};

// Zeroes the padding of an expert's A-scale block: rows rows_e..ld of each of scale_k columns
// (ld = ScaleABlock::rows(rows_e)), then up to block_elems (the next expert's block start).
// Work-item `lid` of `wg_size` takes every wg_size-th element.
template <class T>
inline void zero_scale_a_padding(T *block, long long rows_e, long long block_elems, int scale_k,
                                 int lid, int wg_size) {
  const long long ld = ScaleABlock::rows(rows_e);
  for (long long k = lid; k < scale_k; k += wg_size) {
    for (long long r = rows_e; r < ld; ++r) block[k * ld + r] = T(0);
  }
  for (long long j = ld * scale_k + lid; j < block_elems; j += wg_size) block[j] = T(0);
}

// Writes row `local` of an expert's A-scale block: block[k * ld + local] = value(k) for k <
// scale_k; work-item `lid` of `wg_size` takes every wg_size-th k. The expert's last row also
// zeroes the padding (zero_scale_a_padding).
template <class T, class Value>
inline void write_scale_a_row(T *block, long long local, long long rows_e, long long block_elems,
                              int scale_k, Value value, int lid, int wg_size) {
  const long long ld = ScaleABlock::rows(rows_e);
  for (long long k = lid; k < scale_k; k += wg_size) block[k * ld + local] = value(k);
  if (local == rows_e - 1) zero_scale_a_padding(block, rows_e, block_elems, scale_k, lid, wg_size);
}

// Element offset of (mn, k) in one MN-major scale slice whose MN extent is padded to
// padded_mn: MN is contiguous, one padded_mn-wide row per K block. Scale A is one
// [scale_k][padded M_e] slice per expert, back to back; scale B is one
// [scale_k][padded scale_n] slice per expert. Shared by every host-side and
// device-side scale packer that lays out a surface on this geometry.
constexpr long long scale_surface_offset(int mn, int k, int padded_mn) {
  return (long long)mn + (long long)k * padded_mn;
}

// TENSOR scale-path surface geometry (ScaleKind::Tensor). Fixed, NOT derived
// from the workgroup tile:
//   * height 2 — the BDPAS register-offset scheme requires Height=2; both K slots
//     hold the same duplicated scale value.
//   * one kScaleAlign-wide N stripe per expert — the 2D scale load walks the
//     surface in kScaleAlign-wide steps, covering the whole subgroup N extent as
//     long as SG_N <= kScaleAlign (static_assert'd in both kernels). PITFALL: an
//     M-heavy SG layout can push SG_N = BLK_N/SG_N past kScaleAlign and trip that
//     assert — keep tensor-scaled tiles on an SG layout with SG_N <= kScaleAlign.
//
// Both values are 8-bit-only: the height follows from the DPAS K (kMoeMmaK,
// collective/moe_dtype_mma.hpp; 32 for an 8-bit element) against the tensor
// tiles' BLK_K of 64. The tensor-scale paths static_assert fp8, so a future
// 4-bit tensor config fails loudly rather than silently mis-striding.
constexpr int kTensorScaleK = 2;
constexpr int kTensorPaddedScaleN = kScaleAlign;

// FP8 BLOCK-scale (ScaleKind::BlockFp8) group extents: the DeepSeek-style fp8 `weight_block_size: [128, 128]`.
// Fixed, not a build-time knob: Fp8BlockGreedy (device, runner/moe_kernel_instantiate.hpp) and
// Fp8BlockE4m3Config (host, runner/moe_setup_inputs.hpp) are both built on them, and the .in
// `fp8_block_moe` token selects that kernel. No override macro: a mismatch between the host
// packer and the device kernel would silently mis-stride.
constexpr int kFp8BlockScaleN = 128;
constexpr int kFp8BlockScaleK = 128;

} // namespace deepklox::moe

/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Hybrid (MXFP4 Q/K + MXFP8 E4M3 P/V) device quantization and FMHA launch
 * helpers for DeepKloX. The device namespace is deepklox::sageattn::hybrid so
 * helper types and their kernel-name tags stay isolated from other libraries.
 **************************************************************************************************/
#pragma once

#include <cstdint>
#include <limits>
#include <ATen/ATen.h>
#include "namespace_config.h"
#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"
#include "sycl/ext/oneapi/bfloat16.hpp"
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"
#include "../sageattn_mx_quant.hpp"
#include "sageattn_v3_hybrid_mainloop.hpp"
#include "sageattn_v3_hybrid_kernel.hpp"

namespace deepklox::sageattn::hybrid {

using namespace cute;

// Shared MXFP4 Q/K quantizer helpers (see sageattn_mx_quant.hpp).
using mxquant::SourceStrides;
using mxquant::Transform;
using mxquant::bf16_rne_bits;
using mxquant::e8m0_scale_exponent_from_bf16_magnitude;
using mxquant::kGroupSize;
using mxquant::kHadamardNorm128;
using mxquant::quant_group32_bf16_core;
using mxquant::quant_group32_rotated_bf16_tail;
using mxquant::quant_group32_rotated_bf16_threshold_tail;
using mxquant::quantize_bf16_e2m1_rne;
using mxquant::quantize_e2m1_threshold_fp32;
using mxquant::rotated_bf16_threshold_domain;

// kGroupSize comes from the shared MX quantizer header: one definition for
// both MXFP4 engines.
constexpr int kSequenceAlignment = 64;

// Everything that varies with the head dimension lives here: the buffer and
// layout shapes in the bridge, the FMHA tile policy, and the sequence bound.
// Each head dim gets exactly one instantiation per template argument set, so
// the config struct and the problem shape it feeds must agree by construction
// (the kernel's can_implement re-checks the agreement at every launch).
template <int HeadDim, bool ShortSequence = false>
struct HybridKernelConfig {
  static_assert(HeadDim % 8 == 0,
                "the quantizer and crop read 8 head_dim elements per vector");
  static_assert(HeadDim % kGroupSize == 0,
                "MX scale groups must tile the head dim exactly");

  static constexpr int kHeadDim = HeadDim;

  // Longest padded sequence this config can address. Element offsets are
  // 64-bit, so this is not an element-count limit: what is left is the
  // FMHA's head stride, `padded_sequence * kHeadDim`, which is still carried
  // in a 32-bit layout stride. The CRI block-2D descriptor height (2**24
  // elements) sits just above the D=128 value, so one bound covers both.
  // Heads are bounded only by device memory.
  static constexpr int kMaxPaddedSequence = 2147483647 / HeadDim;  // (2**31 - 1)/D

  // FMHA tile policy. BLK_QK_D tiles the QK GEMM's K extent (the head dim of
  // both operands); DTiles is how many such d-tiles one work-group sweeps
  // before the softmax is row-complete -- it must multiply out to exactly
  // kHeadDim (asserted below and re-checked at runtime in can_implement).
  // VTiles * BLK_V is the per-work-group V/output coverage; ShapeOut's N is
  // what one work-group stores, so the scheduler's grid.x covers
  // kHeadDim / kOutN independent output tiles per row block. At D=256 one
  // work group owns the FULL head: it sweeps both QK d-tiles once for a
  // row-complete softmax, then runs two sequential PV tiles (VTiles=2) into
  // one wide accumulator -- no per-output-half QK re-sweep. The 256-row Q
  // tile pays for the doubled accumulator: rows-per-subgroup halves from 16
  // to 8, which also drops the packed-FP8-P reorder fast path (sized for
  // exactly 16 rows) into the generic reorder.
  static constexpr int kBlkQ =
      (HeadDim == 128 && !ShortSequence) ? 512 : 256;
  static constexpr int kSubgroups =
      (HeadDim == 128 && ShortSequence) ? 16 : 32;
  static constexpr int kStages = 2;
  static constexpr int kBlkK = 64;
  static constexpr int kBlkQkD = 128;
  static constexpr int kBlkV = 128;
  static constexpr int kBlkPvD = 64;
  static constexpr int kVTiles = (HeadDim == 128) ? 1 : 2;
  static constexpr int kDTiles = HeadDim / kBlkQkD;
  static constexpr int kOutN = kVTiles * kBlkV;
  using ShapeQK = Shape<C<kBlkQ>, C<kBlkK>, C<kBlkQkD>>;
  using ShapePV = Shape<C<kBlkQ>, C<kBlkV>, C<kBlkPvD>>;
  using ShapeOut = Shape<C<kBlkQ>, C<kOutN>>;

  static_assert(kHeadDim == kDTiles * kBlkQkD,
                "QK d-tiles must cover the full head dim or the softmax is "
                "computed from a truncated dot product");
  static_assert(kHeadDim == kVTiles * kBlkV * (kHeadDim / kOutN),
                "per-WG V coverage times output tiles must cover the head dim");
  static_assert(kHeadDim % kOutN == 0,
                "output tiles must partition head_size_vo for the scheduler");
};

// Kernel NAME tags. The quantizer and the crop are head-dim agnostic -- the
// dim arrives as a runtime layout extent -- but the extension instantiates
// the whole pipeline once per supported head dim in a single TU, and SYCL
// requires distinct kernel names per instantiation. The leading HeadDim tag
// carries no behavioral weight; it only splits the mangled names.
// QuantizeMxKernel / QuantizeMxPairKernel come from the shared header, whose
// kernel names carry the payload precision instead of a head dim (the head dim
// only arrives as a runtime layout extent).
template <int HeadDim, class...>
class QuantizeMxQkCoopPairKernel;

template <int HeadDim>
class CropOutputKernel;
// The kernel's body varies with the config's tile policy, not only its head
// dim: `HybridKernelConfig<128>` and `HybridKernelConfig<128, true>` share a
// head dim but not a BLK_Q. Naming the kernel by head dim alone made the two
// instantiations collide ("definition with same mangled name"), which only
// surfaced once the split entry started selecting the short-sequence config
// too. The extra tag is what keeps one kernel name per instantiation.
template <int HeadDim, int BlkQ = 0>
class MergeOutputKernel;


// The E4M3 hardware-convert helper and the source-pitch struct now live in the
// shared quantizer header; only the engine-specific alias is kept.
using HybridSourceStrides = SourceStrides;

// ---------------------------------------------------------------------------
// Generic MX quantizer: BF16 -> E2M1 or E4M3 payload + UE8M0 group scales.
//
// The implementation lives in the shared sageattn_mx_quant.hpp. DstElement
// picks the precision, so MXFP4 Q/K and MXFP8 V are ONE kernel rather than one
// per engine per precision. The per-engine names below are thin forwarders kept
// so the surrounding code reads unchanged.
// ---------------------------------------------------------------------------
using mxquant::SourceStrides;
using mxquant::to_e4m3_hw;

// The engines instantiate per head dim, so their call sites pass HeadDim
// explicitly. The shared implementation derives the geometry from the operand
// layout, so these forwarders accept and ignore it -- keeping the call sites
// unchanged is what made the removal of the local copies safe.
template <int HeadDim, class DstElement, class Layout, class ElementScale,
          class ScaleLayout>
void quantize_mx_from_bf16_device(sycl::queue& queue, DstElement* dst_buffer,
                                  bfloat16_t const* src_buffer,
                                  Layout operand_layout,
                                  ElementScale* scale_buffer,
                                  ScaleLayout scale_layout, SourceStrides src,
                                  int src_seq_len = 0,
                                  int const* head_map = nullptr) {
  mxquant::quantize_mx_from_bf16_device(queue, dst_buffer, src_buffer,
                                        operand_layout, scale_buffer,
                                        scale_layout, src, src_seq_len,
                                        head_map);
}

template <int HeadDim, class DstElement, class Layout, class ElementScale,
          class ScaleLayout>
void quantize_mx_pair_from_bf16_device(
    sycl::queue& queue, DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src, Layout q_layout,
    Layout k_layout, ElementScale* q_scale, ElementScale* k_scale,
    ScaleLayout q_scale_layout, ScaleLayout k_scale_layout,
    SourceStrides q_strides, SourceStrides k_strides, int q_seq_len,
    int k_seq_len, int const* head_map = nullptr) {
  mxquant::quantize_mx_pair_from_bf16_device(
      queue, q_dst, k_dst, q_src, k_src, q_layout, k_layout, q_scale, k_scale,
      q_scale_layout, k_scale_layout, q_strides, k_strides, q_seq_len,
      k_seq_len, head_map);
}

// ---------------------------------------------------------------------------
// Cooperative Q/K MXFP4 quantizer (HMT path).
//
// The algorithm lives in the shared sageattn_mx_quant.hpp, which the V3 pure
// engine includes as well: both engines quantize Q/K bit-identically, so one
// implementation removes the drift risk. HMT here is the pure Hadamard
// transform with no sign flips; the shared header also carries the rh128 mode
// that the V2 MXFP8 engine uses, selected at compile time so neither engine's
// numbers change.
// ---------------------------------------------------------------------------

template <class DstElement, class ElementScale>
using HybridQuantizeMxQkCoopFunctor =
    mxquant::QuantizeMxQkCoopFunctor<DstElement, ElementScale, Transform::Hmt>;

template <class Functor>
using HybridQuantizeMxQkCoopPairFunctor =
    mxquant::QuantizeMxQkCoopPairFunctor<Functor>;

// Thin forwarders: the shared launcher already rounds the range up to a whole
// work-group and names the kernel by transform mode.
template <class DstElement, class ElementScale>
void launch_qk_coop(sycl::queue& queue, DstElement* dst_buffer,
                    bfloat16_t const* src_buffer, ElementScale* scale_buffer,
                    int dim0, int dim1, int dim2, int blocks, int64_t op_s0,
                    int64_t op_s1, int64_t op_s2, int64_t sc_s0, int64_t sc_s1,
                    int64_t sc_s2, SourceStrides src, int src_seq_len,
                    size_t groups, int const* head_map = nullptr) {
  mxquant::launch_qk_coop<Transform::Hmt>(
      queue, dst_buffer, src_buffer, scale_buffer, dim0, dim1, dim2, blocks,
      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2, src, src_seq_len, groups,
      head_map);
}

template <class DstElement, class Layout, class ElementScale,
          class ScaleLayout>
void quantize_mx_qk_from_bf16_device(
    sycl::queue& queue, DstElement* dst_buffer, bfloat16_t const* src_buffer,
    Layout operand_layout, ElementScale* scale_buffer, ScaleLayout scale_layout,
    SourceStrides src, int src_seq_len = 0, int const* head_map = nullptr) {
  mxquant::quantize_qk_from_bf16_device<Transform::Hmt>(
      queue, dst_buffer, src_buffer, operand_layout, scale_buffer, scale_layout,
      src, src_seq_len, head_map);
}

// The explicit HeadDim is kept for call-site compatibility; the shared
// implementation derives the geometry from the operand layout.
template <int HeadDim, class DstElement, class Layout, class ElementScale,
          class ScaleLayout>
void quantize_mx_qk_pair_from_bf16_device(
    sycl::queue& queue, DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src, Layout operand_layout,
    ElementScale* q_scale, ElementScale* k_scale, ScaleLayout scale_layout,
    SourceStrides q_strides, SourceStrides k_strides, int q_seq_len,
    int k_seq_len, int const* head_map = nullptr) {
  mxquant::quantize_qk_pair_from_bf16_device<Transform::Hmt>(
      queue, q_dst, k_dst, q_src, k_src, operand_layout, q_scale, k_scale,
      scale_layout, q_strides, k_strides, q_seq_len, k_seq_len, head_map);
}

// ---------------------------------------------------------------------------
// Padding is folded into the quantizer: it reads the LOGICAL (unpadded) BF16
// source and writes the 0x00 code + 127 scale pair that a 0.0f row produces for
// the S..padded_sequence-1 tail. The scale/packed grids still span the padded
// row count, so every row the FMHA may read is covered by a valid code+scale,
// and no BF16 padding buffer or pad launch exists.
// ---------------------------------------------------------------------------

template <class FMHAKernel>
void launch_fmha(
    sycl::queue& queue,
    typename FMHAKernel::Params const& params) {
  namespace syclex = sycl::ext::oneapi::experimental;

  dim3 const block = FMHAKernel::get_block_shape();
  dim3 const grid = FMHAKernel::get_grid_shape(params);
  compat::experimental::launch_properties launch_props{
      syclex::work_group_scratch_size(FMHAKernel::SharedStorageSize)};
  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<cute::intel::sg_size>,
      DEEPKLOX_GRF_PROP(512)};
  compat::experimental::launch_policy policy{
      compat::dim3(grid.x, grid.y, grid.z),
      compat::dim3(block.x, block.y, block.z),
      launch_props,
      kernel_props};
  compat::experimental::launch<
      cutlass::device_kernel<FMHAKernel>, FMHAKernel, false>(
      policy, queue, params);
}

    }  // namespace deepklox::sageattn::hybrid

/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Pure-MXFP4 device quantization and FMHA launch helpers for DeepKloX
 * sageattn_v3. The device namespace is deepklox::sageattn::pure so helper
 * types and their kernel-name tags stay isolated from other libraries.
 *
 * Q/K use the same BF16 -> MXFP4 E2M1 group quantizer as v3_hybrid (4-bit
 * branch of sageattn_v3_hybrid_device.hpp; scale_exponent =
 * floor_log2(amax) - 2 + (mantissa > 64), RNE payload). V additionally
 * requires the PREPACKED V layout: payload bytes are written in the PV
 * BDPAS copy-fragment order, so the block-2D loads hand the MMA B operand
 * directly in fragment order with no register layout shuffles. The fixed
 * 128x64 load-slot -> (n, k) map matches the mainloop's PV geometry; CuTe
 * layouts are decoded on the host, not carried into the V kernel identity.
 * SOURCE reads use the caller's logical pitches and pad-tail masking like the
 * hybrid quantizer: sequence rows >= src_seq_len read as +0.0 bits.
 **************************************************************************************************/
#pragma once
#include <sycl/sycl.hpp>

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
#include "sycl/ext/oneapi/experimental/float_4bit/types.hpp"
#include "../sageattn_mx_quant.hpp"
#include "sageattn_v3_pure_mainloop.hpp"
#include "sageattn_v3_pure_kernel.hpp"

namespace deepklox::sageattn::pure {

using namespace cute;

// Shared MXFP4 Q/K quantizer helpers (see sageattn_mx_quant.hpp).
using mxquant::SourceStrides;
using mxquant::Transform;
// The RNE encoders and group helpers are shared with the Hybrid engine.
using mxquant::bf16_rne_bits;
using mxquant::e8m0_scale_exponent_from_bf16_magnitude;
using mxquant::kGroupSize;
using mxquant::kHadamardNorm128;
using mxquant::quant_group32_bf16_core;
using mxquant::quant_group32_rotated_bf16_tail;
using mxquant::quant_group32_rotated_bf16_threshold_tail;
using mxquant::e8m0_scale_exponent_from_amax;
using mxquant::quantize_bf16_e2m1_rne;
using mxquant::quantize_bf16_pair_e2m1_rne;
using mxquant::quantize_e2m1_threshold_fp32;
using mxquant::rotated_bf16_threshold_domain;
using mxquant::round_shift_right_rne;

constexpr int kHeadDim = 128;
// kGroupSize comes from the shared MX quantizer header: one definition for both
// engines, so a future change cannot desynchronize them.
constexpr int kSequenceAlignment = 64;

// These naming types are private to DeepKloX. Functor template arguments
// distinguish operand/layout specializations, not changes to class members:
// incompatible definitions must not share a kernel identity across libraries.
template <class>
class QuantizeMxKernel;
template <int HeadDim, class...>
class QuantizeMxQkCoopKernel;
template <int HeadDim, class...>
class QuantizeMxQkCoopPairKernel;

// V's device body only depends on the element types and runtime pitches.
// Keep the unused CuTe layout/copy/MMA type chain out of both the kernel name
// and its defining launch template so SYCL integration metadata is independent
// of the host-side geometry types.
template <class DstElement, class ElementScale>
class QuantizePrepackedVKernel;

template <int>
class CropOutputKernel;
template <int>
class MergeOutputKernel;


// Source pitches for the three operand modes of a BF16 quantization input
// (same convention as sycl_hybrid: Q/K walk mode0 = sequence, mode1 =
// head_dim; V walks mode0 = head_dim, mode1 = sequence; mode2 is always the
// head). Only SOURCE reads are layout-aware; destination grids are the
// padded HND operand layouts the FMHA consumes.
// Same shape as the shared SourceStrides; aliased so the pre-existing name
// keeps working while there is only one definition.
using PureSourceStrides = SourceStrides;

// ---------------------------------------------------------------------------
// Q / K: BF16 -> packed E2M1 + UE8M0 group scales along head_dim.
//
// Forwards to the shared sageattn_mx_quant.hpp kernel, which serves MXFP8 too
// (DstElement picks the precision). This engine's local variant was removed
// after the shared kernel was brought up to parity on the three things that
// made the local one competitive (128-bit group loads, the hardware
// BF16->E2M1 pair convert, one 16 B store per group). Cold-L2 measurement at
// H40/D128 now puts the shared kernel AHEAD at every size:
//
//   S= 8192   local 1.58 ms   shared 0.41 ms
//   S=16384   local 3.23 ms   shared 0.78 ms
//   S=76800   local 4.63 ms   shared 3.69 ms   (per-kernel, Q+K fused)
//
// Output is byte identical on every shape tested, including non-64-aligned
// sequences.
// ---------------------------------------------------------------------------
// KImage: K is stored as the register image of the QK B operand, which the
// long-KV mainloop reads with plain 16-row block loads.
template <bool KImage = false, class DstElement, class Layout,
          class ElementScale, class ScaleLayout>
void quantize_e2m1_from_bf16_device(
    sycl::queue& queue, DstElement* dst_q, bfloat16_t const* src_q,
    ElementScale* scale_q, DstElement* dst_k, bfloat16_t const* src_k,
    ElementScale* scale_k, Layout q_layout, Layout k_layout,
    ScaleLayout q_scale_layout, ScaleLayout k_scale_layout,
    SourceStrides src_q_strides, SourceStrides src_k_strides, int q_seq_len,
    int kv_seq_len, int const* head_map = nullptr) {
  // ALWAYS one launch: the pair entry masks each operand to its own padded
  // extent, so unequal Sq/Skv costs nothing extra. Falling back to two launches
  // here measured ~55% slower at H40/S29696>Skv30080.
  mxquant::quantize_mx_pair_from_bf16_device<KImage>(
      queue, dst_q, dst_k, src_q, src_k, q_layout, k_layout, scale_q, scale_k,
      q_scale_layout, k_scale_layout, src_q_strides, src_k_strides, q_seq_len,
      kv_seq_len, head_map);
}

// ---------------------------------------------------------------------------
// Cooperative Q/K MXFP4 quantizer (hmt path).
//
// The algorithm lives in the shared sageattn_mx_quant.hpp, which the V3 Hybrid
// engine includes too: both engines quantize hmt Q/K bit-identically, so one
// implementation removes the drift risk.
// ---------------------------------------------------------------------------
template <class DstElement, class ElementScale>
using PureQuantizeMxQkCoopFunctor =
    mxquant::QuantizeMxQkCoopFunctor<DstElement, ElementScale, Transform::Hmt>;

template <class Functor>
using PureQuantizeMxQkCoopPairFunctor =
    mxquant::QuantizeMxQkCoopPairFunctor<Functor>;

template <class DstElement, class ElementScale>
void launch_pure_qk_coop(sycl::queue& queue, DstElement* dst_buffer,
                         bfloat16_t const* src_buffer,
                         ElementScale* scale_buffer, int dim0, int dim1,
                         int dim2, int blocks, int64_t op_s0, int64_t op_s1,
                         int64_t op_s2, int64_t sc_s0, int64_t sc_s1,
                         int64_t sc_s2, SourceStrides src, int src_seq_len,
                         size_t groups, int const* head_map = nullptr) {
  mxquant::launch_qk_coop<Transform::Hmt>(
      queue, dst_buffer, src_buffer, scale_buffer, dim0, dim1, dim2, blocks,
      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2, src, src_seq_len, groups,
      head_map);
}

template <bool KImage = false, class DstElement, class Layout,
          class ElementScale, class ScaleLayout>
void quantize_pure_mx_qk_from_bf16_device(
    sycl::queue& queue, DstElement* dst_buffer, bfloat16_t const* src_buffer,
    Layout operand_layout, ElementScale* scale_buffer, ScaleLayout scale_layout,
    SourceStrides src, int src_seq_len = 0, int const* head_map = nullptr) {
  mxquant::quantize_qk_from_bf16_device<Transform::Hmt, KImage>(
      queue, dst_buffer, src_buffer, operand_layout, scale_buffer, scale_layout,
      src, src_seq_len, head_map);
}

template <int HeadDim, bool KImage = false, class DstElement, class Layout,
          class ElementScale, class ScaleLayout>
void quantize_pure_mx_qk_pair_from_bf16_device(
    sycl::queue& queue, DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src, Layout operand_layout,
    ElementScale* q_scale, ElementScale* k_scale, ScaleLayout scale_layout,
    SourceStrides q_strides, SourceStrides k_strides, int q_seq_len,
    int k_seq_len, int const* head_map = nullptr) {
  // `operand_layout`/`scale_layout` describe BOTH operands: this entry is only
  // valid when the padded extents are equal, which is what the coop kernel's
  // flat group count requires. The caller enforces that.
  mxquant::quantize_qk_pair_from_bf16_device<Transform::Hmt, KImage>(
      queue, q_dst, k_dst, q_src, k_src, operand_layout, q_scale, k_scale,
      scale_layout, q_strides, k_strides, q_seq_len, k_seq_len, head_map);
}


// ---------------------------------------------------------------------------
// V: BF16 -> E2M1 + UE8M0 group scales along the sequence.
//
// The quantizer lives in the shared sageattn_mx_quant.hpp, next to the Q/K one,
// so the MXFP4 kernels are no longer split across two engine headers. Its
// payload order is this engine's PV BDPAS fragment layout; Hybrid's V is MXFP8
// E4M3 from a different kernel, so there is nothing to parameterize.
// ---------------------------------------------------------------------------
// The CuTe geometry types are accepted for call-site compatibility only: the
// prepacked slot map is a closed form inside the kernel, so the launch no
// longer needs the TiledCopyV / TiledMMAPV typedef chain.
// Image: the tile is stored as the PV register image (long-KV kernels).
template <class DstElement, class Layout, class ElementScale, class ScaleLayout,
          class TiledCopyV = void, class TiledMMAPV = void, bool Image = false>
void quantize_prepacked_v_e2m1_device(
    sycl::queue& queue, DstElement* dst_buffer, bfloat16_t const* src_buffer,
    Layout operand_layout, ElementScale* scale_buffer, ScaleLayout scale_layout,
    SourceStrides src, int src_seq_len, int const* head_map = nullptr,
    bool interleave_keys = false, bool bf16_scores = false) {
  mxquant::quantize_v_from_bf16_device<DstElement, Layout, ElementScale,
                                       ScaleLayout, Image>(
      queue, dst_buffer, src_buffer, operand_layout, scale_buffer, scale_layout,
      src, src_seq_len, head_map, interleave_keys, bf16_scores);
}

// ---------------------------------------------------------------------------
// Padding is folded into the quantizers: they read the LOGICAL (unpadded)
// BF16 source and write the 0x00 code + 127 scale pair that a 0.0f row/col
// produces for the S..padded_sequence-1 tail. The scale/padded grids still
// span the padded extents, so every element the FMHA may read is covered by
// a valid code+scale, and no BF16 padding buffer or pad launch exists.
// ---------------------------------------------------------------------------

template <class FMHAKernel>
void launch_fmha(
    sycl::queue& queue,
    typename FMHAKernel::Params const& params) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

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

    }  // namespace deepklox::sageattn::pure

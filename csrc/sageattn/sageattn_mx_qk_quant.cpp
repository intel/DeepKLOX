/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

// ===========================================================================
// Shared MXFP4 Q/K quantization for EVERY engine that consumes it.
//
// Why this file exists
// --------------------
// Both V3 engines quantize Q/K with the same bytes: `mxquant::*` in
// sageattn_mx_quant.hpp already holds that one algorithm. What was still
// duplicated was the HOST layer around it -- tensor validation, packed payload /
// scale-grid allocation, layout construction, and the one-vs-two launch
// decision for unequal Sq/Skv. Each engine carried its own copy of that, wired
// to its own build flag, so a Hybrid-only build had no Q/K quantizer binding at
// all even though Hybrid is a legitimate consumer of exactly these bytes.
//
// Selection is by *format*, not by which engine happens to be compiled:
// ``fmt``-driven callers ask for MXFP4 Q/K and get it whenever any MX engine
// can consume it. This translation unit is therefore compiled when any of
// V3-pure / V3-Hybrid / V2 is enabled (see DEEPKLOX_ENABLED_SAGE_MX_QUANT in
// setup.py), and its bindings are registered under that same aggregate macro.
//
// What is NOT here
// ----------------
// V. Pure prepacks V into the PV BDPAS copy-fragment order and Hybrid stores V
// as MXFP8 E4M3; those are different formats whose consumers read different
// layouts, so each engine keeps its own V entry. Only Q/K is genuinely shared.
//
// The two V3 engines' Q/K are byte-identical, which is why one implementation
// is correct rather than merely convenient: `hmt` is the only transform either
// engine uses here, and both take the cooperative rotated pair path.
// ===========================================================================

#include <torch/torch.h>

#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"

#include "../../namespace_config.h"
#include "../../utils.h"
#include "hmt/sageattn_hmt_launch.hpp"
#include "sageattn_mx_qk_quant.hpp"
#include "sageattn_mx_quant.hpp"

namespace {

using namespace cute;
// The shared device quantizers live in deepklox::sageattn::mxquant (declared in
// sageattn_mx_quant.hpp), which this TU's enclosing FLASH_NAMESPACE does not
// otherwise name.
namespace mxquant = deepklox::sageattn::mxquant;
using mxquant::kGroupSize;
using mxquant::kSequenceAlignment;
using mxquant::SourceStrides;

// MXFP4 Q/K payloads are E2M1 (4 bits) with one UE8M0 scale per 32 channels.
using ElementMX = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
using ElementScale = typename ElementMX::ScaleFactorType;
using ElementQ = typename ElementMX::DataType;

// (heads, sequence) of a [1,H,S,D] (HND) or [1,S,H,D] (NHD) tensor.
std::pair<int64_t, int64_t> mx_heads_sequence(at::Tensor const& tensor,
                                              bool nhd) {
  return nhd ? std::pair<int64_t, int64_t>{tensor.size(2), tensor.size(1)}
             : std::pair<int64_t, int64_t>{tensor.size(1), tensor.size(2)};
}

// Element pitches of a rank-4 Q/K input in (sequence, head_dim, head) mode
// order, read straight off the tensor so an NHD view keeps its own pitches.
SourceStrides mx_source_strides(at::Tensor const& tensor, bool nhd) {
  return SourceStrides{int64_t(nhd ? tensor.stride(1) : tensor.stride(2)),
                       int64_t(tensor.stride(3)),
                       int64_t(nhd ? tensor.stride(2) : tensor.stride(1))};
}

// Packed destination stride for (mode0, mode1, mode2, mode3) where mode1 is
// head_dim (unit pitch) or, for the scale grid, the channel-block axis.
template <class IntT, class Shape>
auto mx_packed_operand_stride(Stride<IntT, _1, IntT, IntT> stride,
                              Shape shape) {
  auto copy = stride;
  int64_t const dim0 = int64_t(get<0>(shape));
  int64_t const dim1 = int64_t(get<1>(shape));
  int64_t const dim2 = int64_t(get<2>(shape));
  int64_t const dim3 = int64_t(get<3>(shape));
  get<0>(copy) = IntT(dim1);
  get<2>(copy) = dim2 <= 1 ? IntT(0) : IntT(dim0 * dim1);
  get<3>(copy) = dim2 * dim3 <= 1 ? IntT(0) : IntT(dim0 * dim1 * dim2);
  return copy;
}

template <class IntT, class Shape>
auto mx_packed_scale_stride(Stride<_1, IntT, IntT, IntT> stride, Shape shape) {
  auto copy = stride;
  int64_t const dim0 = int64_t(get<0>(shape));
  int64_t const dim1 = int64_t(get<1>(shape));
  int64_t const dim2 = int64_t(get<2>(shape));
  int64_t const dim3 = int64_t(get<3>(shape));
  get<1>(copy) = IntT(dim0);
  get<2>(copy) = dim2 <= 1 ? IntT(0) : IntT(dim0 * dim1);
  get<3>(copy) = dim2 * dim3 <= 1 ? IntT(0) : IntT(dim0 * dim1 * dim2);
  return copy;
}

// Shared validation for one Q/K operand of the pair.
//
// This is deliberately NOT `is_contiguous()`: both engines accept a sliced
// fused-QKV projection view, whose sequence/head pitches are not canonical, and
// the quantizer addresses the source through explicit pitches (see
// mx_source_strides). What the device loads require is that the alignment they
// actually assume holds:
//
//   * 8 bytes is enough for every path that reads `uint64_t` at a time -- the
//     8-bit (E4M3) branch, and all of the rotated (`hmt`) kernels. That reduces
//     to a contiguous head_dim plus 8-byte-aligned base and outer pitches,
//     which is what `validate_pure` / `validate_hybrid` require, so a shared
//     entry accepts exactly what the engines accept.
//
//   * 16 bytes is required by the PLAIN (unrotated) 4-bit branch only. Its
//     E2M1 kernel reads a whole 32-element group as two `alignas(16)
//     SourceWords`, so the group base has to be 16 B aligned. Group starts are
//     `begin * 2` bytes into a row at `kGroupSize` stride, and head_dim is a
//     multiple of kGroupSize (validated below), so a 16 B-aligned row start is
//     sufficient and necessary.
//
// `require_16` is set by the caller only for that branch. Relaxing it for the
// others keeps a 8-byte-offset view legal there, which the fused engines already
// accept, instead of making the split stricter than the kernels it mirrors.
void mx_check_qk_operand(at::Tensor const& t, char const* name, char const* op,
                         bool require_16 = false) {
  int const align = require_16 ? 16 : 8;
  bool const ok =
      t.defined() && t.device().is_xpu() && t.scalar_type() == at::kBFloat16 &&
      t.dim() == 4 && t.stride(3) == 1 &&
      reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0;
  TORCH_CHECK(ok, op, ": ", name,
              " must be a BF16 XPU rank-4 tensor with a contiguous head_dim "
              "and a ",
              align, "-byte-aligned base pointer (got ",
              reinterpret_cast<uintptr_t>(t.data_ptr()) % align,
              "-byte offset from a ", align, "-byte boundary)");
  for (int dim = 0; dim < 3; ++dim) {
    TORCH_CHECK(t.size(dim) <= 1 || (t.stride(dim) * 2) % align == 0, op, ": ",
                name, " needs ", align, "-byte-aligned pitches, but dim ", dim,
                " has stride ", t.stride(dim), " (", t.stride(dim) * 2,
                " bytes)");
  }
  TORCH_CHECK(!t.requires_grad(), op, " is forward/inference-only");
}

}  // namespace

namespace FLASH_NAMESPACE {

// Quantize the Q/K pair of an MXFP4 operand set.
//
// Q and K travel together: the rotated (`hmt`) path has a cooperative pair
// entry that walks one flat group count, and even the plain path launches both
// in a single kernel. Splitting them would cost a second launch for half the
// work (measured ~3.8% end to end), so the caller always supplies both.
//
// Returns {q_payload, q_scale, k_payload, k_scale}, each a flat uint8 buffer
// padded on the 64-row grid, in the packed order the MXFMHA consumers read.
std::vector<at::Tensor> sageattn_mx_qk_quantize(
    const at::Tensor& q, const at::Tensor& k, bool nhd, int64_t batch,
    int64_t heads, int64_t seq_q, int64_t seq_kv, int64_t head_dim, bool hmt,
    int const* head_map, int64_t kv_src_seq_len) {
  char const* op = "sageattn_mx_qk_quantize";
  // The rotated path only exists for D=128. Hybrid has always ignored the flag
  // elsewhere (`if constexpr (HeadDim == 128)` around its hmt branch), and the
  // pure split entry rejects it upstream, so clamping here keeps both engines'
  // existing behaviour instead of introducing a third policy.
  //
  // This is resolved BEFORE the operand checks because it decides how strictly
  // they may validate alignment: only the plain 4-bit branch reads groups as
  // `alignas(16)` words. See mx_check_qk_operand.
  bool const rotated = hmt && head_dim == 128;
  mx_check_qk_operand(q, "q", op, /*require_16=*/!rotated);
  mx_check_qk_operand(k, "k", op, /*require_16=*/!rotated);
  TORCH_CHECK(q.device() == k.device(), op,
              ": q and k must be on the same device");
  TORCH_CHECK(q.scalar_type() == k.scalar_type(), op,
              ": q and k must share a dtype");
  // B arrives as a scalar argument, so checking it alone says nothing about the
  // tensors: a zero-batch operand passed B=1 would reach reads from empty
  // storage, and a larger one would silently quantize only batch zero. The
  // packed destination is allocated for exactly `batch` batches, so both
  // operand batch modes have to agree with it. In both layouts the batch mode
  // is dim 0 ([B,S,H,D] for NHD, [B,H,S,D] for HND).
  TORCH_CHECK(batch == 1, op, " supports B=1 only");
  TORCH_CHECK(q.size(0) == batch && k.size(0) == batch, op,
              ": operand batch modes must equal the supplied B=", batch,
              " (got q.size(0)=", q.size(0), ", k.size(0)=", k.size(0), ")");
  TORCH_CHECK(heads > 0 && heads <= std::numeric_limits<int>::max(),
              op, ": H must be positive and fit a 32-bit index (got ", heads,
              ")");
  TORCH_CHECK(head_dim == 128 || head_dim == 256, op,
              " supports head_dim 128 or 256 (got D=", head_dim, ")");
  TORCH_CHECK(q.size(3) == head_dim && k.size(3) == head_dim, op,
              ": head_dim must match both operands");
  // `rotated` is resolved at the top of this function, before the operand
  // checks, because it decides their alignment strictness.
  TORCH_CHECK(seq_q > 0 && seq_kv > 0, op, ": Sq and Skv must be positive");
  // The device work index is a 32-bit int: `QuantizeMxFunctor` (and the pair
  // functor that wraps two of them) computes `work_dim0 * blocks` as `int`.
  // For 4-bit Q/K `work_dim0` is the PADDED row count and `blocks` is
  // head_dim/32, so at D=256 a padded S of 2^28 makes that product exactly
  // 2^31 -- it wraps negative, the work item's early-out then compares against
  // a negative bound, and rows are left unwritten while the launch reports
  // success. The logical-length check below does not constrain the product, so
  // bound both operands here, in 64-bit, before anything is allocated.
  int64_t const qk_blocks = head_dim / kGroupSize;
  int64_t const max_padded_rows =
      std::numeric_limits<int>::max() / qk_blocks;
  TORCH_CHECK(cutlass::round_up(seq_q, kSequenceAlignment) <= max_padded_rows &&
                  cutlass::round_up(seq_kv, kSequenceAlignment) <=
                      max_padded_rows,
              op, ": padded Q/K lengths must stay within the quantizer's "
              "32-bit work index at D=", head_dim, " (each padded row costs ",
              qk_blocks, " scale blocks, so at most ", max_padded_rows,
              " rows; got padded Sq/Skv = ",
              cutlass::round_up(seq_q, kSequenceAlignment), "/",
              cutlass::round_up(seq_kv, kSequenceAlignment), ")");
  TORCH_CHECK(seq_q <= std::numeric_limits<int>::max() -
                          (kSequenceAlignment - 1) &&
                  seq_kv <= std::numeric_limits<int>::max() -
                                (kSequenceAlignment - 1),
              op, ": Q and K lengths must fit a 32-bit padded index");
  // The supplied extents drive allocation and source indexing, so check them
  // against the tensors under the caller's layout. A head-mapped call pads the
  // packed head count beyond the sources' own, so only that case skips the
  // check: there `heads` describes the destination, not the operand.
  auto const [q_heads, q_seq] = mx_heads_sequence(q, nhd);
  auto const [k_heads, k_seq] = mx_heads_sequence(k, nhd);
  if (head_map == nullptr) {
    TORCH_CHECK(q_heads == heads && k_heads == heads, op,
                ": both operands must have H=", heads, " (got ", q_heads,
                " and ", k_heads, ")");
  } else {
    TORCH_CHECK(q_heads == k_heads, op,
                ": head-mapped q and k must have the same head count (got ",
                q_heads, " and ", k_heads, ")");
  }
  TORCH_CHECK(q_seq == seq_q && k_seq == seq_kv, op, ": ",
              nhd ? "NHD [1,S,H,D]" : "HND [1,H,S,D]",
              " operand extents must match the supplied Sq/Skv (got ", q_seq,
              "/", k_seq, ", passed ", seq_q, "/", seq_kv, ")");
  TORCH_CHECK(kv_src_seq_len == -1 ||
                  (kv_src_seq_len > 0 && kv_src_seq_len <= seq_kv),
              op, ": kv_src_seq_len must be -1 (all rows valid) or in "
              "[1, Skv], got ", kv_src_seq_len);
  // Bound directly, so the Python wrapper's checks do not run for a direct
  // caller. The FMHA consumers are Xe3P-only.
  TORCH_CHECK(is_xe3p_arch(q.get_device()), op,
              ": requires an Xe3P (CRI) device");

  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
  auto const byte_options = q.options().dtype(at::kByte);
  int const d = int(head_dim);
  int const h = int(heads);

  int const padded_q = cutlass::round_up(int(seq_q), kSequenceAlignment);
  int const padded_kv = cutlass::round_up(int(seq_kv), kSequenceAlignment);

  auto q_payload =
      at::empty({int64_t(h) * padded_q * d / 2}, byte_options);
  auto k_payload =
      at::empty({int64_t(h) * padded_kv * d / 2}, byte_options);
  auto q_scale =
      at::empty({int64_t(padded_q) * (d / kGroupSize) * h}, byte_options);
  auto k_scale =
      at::empty({int64_t(padded_kv) * (d / kGroupSize) * h}, byte_options);

  using StrideQ = Stride<int64_t, _1, int64_t, int64_t>;
  using StrideScaleQ = Stride<_1, int64_t, int64_t, int64_t>;
  auto shape_q = make_shape(padded_q, d, h, 1);
  auto shape_k = make_shape(padded_kv, d, h, 1);
  auto stride_q = mx_packed_operand_stride(StrideQ{}, shape_q);
  auto stride_k = mx_packed_operand_stride(StrideQ{}, shape_k);
  auto shape_scale_q = make_shape(padded_q, d / kGroupSize, h, 1);
  auto shape_scale_k = make_shape(padded_kv, d / kGroupSize, h, 1);
  auto stride_scale_q = mx_packed_scale_stride(StrideScaleQ{}, shape_scale_q);
  auto stride_scale_k = mx_packed_scale_stride(StrideScaleQ{}, shape_scale_k);

  SourceStrides const q_read = mx_source_strides(q, nhd);
  SourceStrides const k_read = mx_source_strides(k, nhd);
  auto* qd = reinterpret_cast<ElementQ*>(q_payload.data_ptr<uint8_t>());
  auto* kd = reinterpret_cast<ElementQ*>(k_payload.data_ptr<uint8_t>());
  auto* qs = reinterpret_cast<ElementScale*>(q_scale.data_ptr<uint8_t>());
  auto* ks = reinterpret_cast<ElementScale*>(k_scale.data_ptr<uint8_t>());
  auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
  auto* k_src = reinterpret_cast<bfloat16_t const*>(k.data_ptr());

  // Rows at or past the valid K length are quantized exactly like the 64-row
  // pad tail (read as 0.0f), so a masked row never feeds a block scale. -1
  // means every Skv row is valid, which is what the pure engine passes.
  int const k_src_len = kv_src_seq_len < 0 ? int(seq_kv) : int(kv_src_seq_len);

  if (rotated && deepklox::sageattn::hmt::gemm_enabled()) {
    namespace common_hmt = deepklox::sageattn::hmt;
    auto matrix = common_hmt::make_matrix<bfloat16_t>(q, queue);
    common_hmt::launch_pair<common_hmt::PackedMxEpilogue<mxquant::HmtMxFp4Codec>>(
        queue, q_src, k_src, matrix, q_payload.data_ptr<uint8_t>(),
        q_scale.data_ptr<uint8_t>(), k_payload.data_ptr<uint8_t>(),
        k_scale.data_ptr<uint8_t>(), seq_q, k_src_len, padded_q, padded_kv,
        heads, heads, q_read.s0, q_read.s2, k_read.s0, k_read.s2, head_map,
        q_heads, k_heads);
  } else if (rotated) {
    // The cooperative pair entry walks ONE flat group count from a single
    // layout, so it needs equal padded extents; otherwise two launches.
    if (padded_q == padded_kv) {
      mxquant::quantize_qk_pair_from_bf16_device<mxquant::Transform::Hmt>(
          queue, qd, kd, q_src, k_src, make_layout(shape_q, stride_q), qs, ks,
          make_layout(shape_scale_q, stride_scale_q), q_read, k_read,
          int(seq_q), k_src_len, head_map);
    } else {
      mxquant::quantize_qk_from_bf16_device<mxquant::Transform::Hmt>(
          queue, qd, q_src, make_layout(shape_q, stride_q), qs,
          make_layout(shape_scale_q, stride_scale_q), q_read, int(seq_q),
          head_map);
      mxquant::quantize_qk_from_bf16_device<mxquant::Transform::Hmt>(
          queue, kd, k_src, make_layout(shape_k, stride_k), ks,
          make_layout(shape_scale_k, stride_scale_k), k_read, k_src_len,
          head_map);
    }
  } else {
    // The plain pair entry masks each operand to its own padded extent, so
    // unequal Sq/Skv is still ONE launch.
    mxquant::quantize_mx_pair_from_bf16_device(
        queue, qd, kd, q_src, k_src, make_layout(shape_q, stride_q),
        make_layout(shape_k, stride_k), qs, ks,
        make_layout(shape_scale_q, stride_scale_q),
        make_layout(shape_scale_k, stride_scale_k), q_read, k_read, int(seq_q),
        k_src_len, head_map);
  }
  return {q_payload, q_scale, k_payload, k_scale};
}

// ---------------------------------------------------------------------------
// V: MXFP8 E4M3 payload + UE8M0 group-32 scales, one tensor.
//
// This is Hybrid's V format, and it is byte-identical to what V2's
// `sageattn_mxfp8_quantize(kind=2)` emits at pad_to=64 with smooth_v=false --
// verified, which is why the two can share one implementation. Pure's V is a
// different format (MXFP4 prepacked into the PV BDPAS fragment order) and stays
// in the v3_pure TU.
//
// V walks the TRANSPOSED mode order, so the packed destination is
// (head_dim, padded_seq, heads) while the source pitches are the caller's own
// logical (sequence, head_dim, head) pitches reordered the same way.
// ---------------------------------------------------------------------------
namespace {

// (head_dim, sequence, head) dest stride with unit head_dim pitch. Not
// make_cute_packed_stride: its rank-4 form computes the batch mode as a 32-bit
// product that overflows past 2^31 elements. B is always 1 here, so that mode is
// extent-1 and never dereferenced.
template <int HeadDim>
std::vector<at::Tensor> mx_quantize_v_impl(at::Tensor const& v, bool nhd,
                                          int64_t heads, int64_t seq_len,
                                          int64_t pad_to, int const* head_map,
                                          int64_t kv_src_seq_len,
                                          char const* op) {
  using ElementPV = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  // Scale type taken from the MXFP4 wrapper, exactly as Hybrid does: both
  // wrappers carry the same UE8M0 factor type, and matching Hybrid's spelling
  // keeps this byte-identical to the fused path by construction.
  using ElementScale =
      typename cutlass::mx_float4_t<cutlass::float_e2m1_t>::ScaleFactorType;
  using ElementV = typename ElementPV::DataType;
  using StrideV = Stride<_1, int64_t, int64_t, int64_t>;
  using StrideScaleV = Stride<_1, int64_t, int64_t, int64_t>;

  auto const byte_options = v.options().dtype(at::kByte);
  int const h = int(heads);
  // `pad_to` is caller-supplied, and `(seq_len + pad_to - 1)` overflows int64
  // for a pad_to near 2^63 BEFORE the padding result is ever checked. The only
  // padding this engine has ever used is 64 (the block-2D V load granularity),
  // and the device quantizer carries the padded extent in a 32-bit field, so
  // anything above it is unusable regardless. Reject it up front so every
  // product below is computed from values already known to fit.
  constexpr int64_t kMaxPadTo = int64_t(std::numeric_limits<int>::max());
  TORCH_CHECK(pad_to <= kMaxPadTo, op,
              ": pad_to must not exceed ", kMaxPadTo, " (got ", pad_to, ")");
  int64_t const padded_seq =
      pad_to <= 1 ? seq_len : (seq_len + pad_to - 1) / pad_to * pad_to;
  // The device quantizer walks ceil(dim1 / kGroupSize) channel blocks, so the
  // scale grid has to be allocated, shaped and pitched with that same ceiling.
  // Flooring under-allocates whenever padded_seq is not a multiple of 32, and
  // pad_to accepts any power of two: at H=1, D=128, S=33, pad_to=1 this
  // allocated 128 scale bytes while the kernel wrote 256. Hybrid only ever
  // passes pad_to=64, so the shortfall was reachable through the bound entry
  // alone.
  int64_t const seq_blocks = (padded_seq + kGroupSize - 1) / kGroupSize;

  // The device quantizer is the tighter limit on the padded extent: it carries
  // that extent as an `int` dim0 and its work index is a 32-bit
  // `work_dim0 * blocks` product. A `pad_to` that passes the check above can
  // still land the padded extent past what that index addresses, so bound it
  // explicitly, in 64-bit, and do it BEFORE the element counts below are
  // computed from it.
  int64_t const v_blocks = HeadDim / kGroupSize;
  int64_t const max_padded_seq =
      std::numeric_limits<int>::max() / v_blocks;
  TORCH_CHECK(padded_seq <= max_padded_seq, op,
              ": padded S=", padded_seq, " (S=", seq_len, " padded to ",
              pad_to, ") exceeds the quantizer's 32-bit work index at D=",
              HeadDim, " (each padded row costs ", v_blocks,
              " scale blocks, so at most ", max_padded_seq, " rows)");
  // Same bound on the allocation span itself, so an h large enough to overflow
  // the element count is rejected rather than truncated.
  TORCH_CHECK(h <= std::numeric_limits<int64_t>::max() /
                       (padded_seq * HeadDim),
              op, ": H * padded S * D overflows a 64-bit element count (H=",
              h, ", padded S=", padded_seq, ", D=", HeadDim, ")");

  int64_t const kv_elements = int64_t(h) * padded_seq * HeadDim;

  auto payload = at::empty({kv_elements}, byte_options);
  auto scale = at::empty({int64_t(h) * seq_blocks * HeadDim}, byte_options);

  // Packed dest: modes are (head_dim, padded_seq, heads, 1) with head_dim
  // contiguous, so one sequence step is HeadDim bytes and one head is
  // HeadDim*padded_seq. (Not interchangeable with (1, padded_seq, ...): the two
  // coincide only when padded_seq == HeadDim.)
  auto shape_v = make_shape(HeadDim, padded_seq, h, 1);
  auto stride_v = make_stride(_1{}, int64_t(HeadDim),
                              int64_t(HeadDim) * padded_seq, int64_t(0));
  static_assert(std::is_same_v<decltype(stride_v), StrideV>,
                "operand stride types must not change");
  auto shape_scale_v = make_shape(HeadDim, seq_blocks, h, 1);
  // Same mode order as the payload: (head_dim, seq-block, head).
  auto stride_scale_v = StrideScaleV{
      _1{}, int64_t(HeadDim), int64_t(HeadDim) * seq_blocks,
      int64_t(HeadDim) * seq_blocks * h};
  static_assert(std::is_same_v<decltype(stride_scale_v), StrideScaleV>,
                "scale stride types must not change");

  // Source pitches: transposed (head_dim, sequence, head).
  //   HND [1,H,S,D]  -> {1, D, S*D}
  //   NHD [1,S,H,D]  -> {1, H*D, D}
  SourceStrides const v_read{
      int64_t(v.stride(3)),
      int64_t(nhd ? v.stride(1) : v.stride(2)),
      int64_t(nhd ? v.stride(2) : v.stride(1))};
  int const v_src_len =
      kv_src_seq_len < 0 ? int(seq_len) : int(kv_src_seq_len);

  mxquant::quantize_mx_from_bf16_device(
      c10::xpu::getCurrentXPUStream(v.get_device()).queue(),
      reinterpret_cast<ElementV*>(payload.data_ptr<uint8_t>()),
      reinterpret_cast<bfloat16_t const*>(v.data_ptr()),
      make_layout(shape_v, stride_v),
      reinterpret_cast<ElementScale*>(scale.data_ptr<uint8_t>()),
      make_layout(shape_scale_v, stride_scale_v), v_read, v_src_len, head_map);
  return {payload, scale};
}

}  // namespace

std::vector<at::Tensor> sageattn_mx_v_quantize(
    const at::Tensor& v, bool nhd, int64_t batch, int64_t heads,
    int64_t seq_len, int64_t head_dim, int64_t pad_to, int const* head_map,
    int64_t kv_src_seq_len) {
  char const* op = "sageattn_mx_v_quantize";
  mx_check_qk_operand(v, "v", op);
  TORCH_CHECK(batch == 1, op, " supports B=1 only");
  TORCH_CHECK(v.size(0) == batch, op,
              ": operand batch mode must equal the supplied B=", batch,
              " (got v.size(0)=", v.size(0), ")");
  TORCH_CHECK(heads > 0 && heads <= std::numeric_limits<int>::max(),
              op, ": H must be positive and fit a 32-bit index (got ", heads,
              ")");
  TORCH_CHECK(seq_len > 0 && seq_len <= std::numeric_limits<int>::max() -
                                             (kSequenceAlignment - 1),
              op, ": S must be positive and fit a 32-bit padded index (got ",
              seq_len, ")");
  TORCH_CHECK(pad_to >= 1 && (pad_to & (pad_to - 1)) == 0, op,
              ": pad_to must be a power of two (got ", pad_to, ")");
  TORCH_CHECK(v.size(3) == head_dim, op, ": head_dim must match the tensor");
  // Bound directly, so the Python wrapper's checks do not run for a direct
  // caller. The FMHA consumers are Xe3P-only.
  TORCH_CHECK(is_xe3p_arch(v.get_device()), op,
              ": requires an Xe3P (CRI) device");
  // The supplied extents drive allocation and source indexing, so check them
  // against the tensor under the caller's layout -- the same contract the Q/K
  // helper applies. Without this, `_C.sageattn_mx_v_quantize` accepted an HND V
  // shaped [1,1,64,128] with S=128 and read rows 64-127 past the storage.
  auto const [v_heads, v_seq] = mx_heads_sequence(v, nhd);
  if (head_map == nullptr) {
    TORCH_CHECK(v_heads == heads, op, ": v must have H=", heads, " (got ",
                v_heads, ")");
  }
  // A head-mapped call pads the packed head count beyond the sources' own, so
  // `heads` describes the destination and only the sequence extent is
  // checkable. (PHHYBRID passes `heads = h_main` with a map over all H heads,
  // so requiring equality there rejected every call that had an outlier.)
  TORCH_CHECK(v_seq == seq_len, op, ": ",
              nhd ? "NHD [1,S,H,D]" : "HND [1,H,S,D]",
              " operand extent must match the supplied S (got ", v_seq,
              ", passed ", seq_len, ")");
  // Hybrid never subtracts a V mean, so this entry produces the plain MXFP8 V
  // bytes only. A `fmt="mxfp8"` caller that wants smooth_v must go through V2's
  // own entry rather than get silently different numerics here.
  TORCH_CHECK(kv_src_seq_len == -1 ||
                  (kv_src_seq_len > 0 && kv_src_seq_len <= seq_len),
              op, ": kv_src_seq_len must be -1 (all rows valid) or in [1, S], "
              "got ", kv_src_seq_len);

  c10::DeviceGuard device_guard(v.device());
  switch (head_dim) {
    case 128:
      return mx_quantize_v_impl<128>(v, nhd, heads, seq_len, pad_to, head_map,
                                     kv_src_seq_len, op);
    case 256:
      return mx_quantize_v_impl<256>(v, nhd, heads, seq_len, pad_to, head_map,
                                     kv_src_seq_len, op);
    default:
      TORCH_CHECK(false, op, " supports head_dim 128 or 256 (got ", head_dim,
                  ")");
  }
}

}  // namespace FLASH_NAMESPACE

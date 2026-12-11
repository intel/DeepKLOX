/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V3 Hybrid (MXFP4 E2M1 Q/K + MXFP8 E4M3 P/V) bridge for
 * DeepKloX. BF16 HND [B,H,S,D] or NHD [B,S,H,D] in (B=1, MHA, D=128|256,
 * non-causal, independent positive Sq/Skv), BF16 output of Q's shape. This TU owns the
 * torch-side pipeline: MX quantization (with the 64-row pad folded in), the
 * hybrid FMHA, direct NHD BF16 output, and the HND output crop.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>
#include <cmath>

// The MX / BDPAS / stride helper types must be visible in this order for the
// single-TU instantiation below. The device side (mainloop + kernel +
// quantizer/crop) is pulled in after these.
//
// The FA2 headers this TU pulls in (directly below and via
// sageattn_v3_hybrid_device.hpp) switch on two SYCL-TLA build macros:
// PREFILL selects the prepared-K prefetch cache in the shared FA2 mainloop
// (the V2 TUs include the same header and must keep the non-PREFILL path),
// and CUTLASS_TEST_FOR_CRI selects the CRI build path in the vendored v3
// mainloop. Both are defined for exactly this TU and undefined again right
// after the include block so neither leaks into the rest of the extension.
#define PREFILL 1
#define CUTLASS_TEST_FOR_CRI 1
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"

#include "../../namespace_config.h"
#include "../../sycl_launch.h"
#include "../../utils.h"
#include "../sageattn_mx_qk_quant.hpp"
#include "sageattn_v3_hybrid_device.hpp"
#include "sageattn_v3_hybrid_sparse_mainloop.hpp"
#include "sageattn_v3_hybrid_sparse_kernel.hpp"

#undef PREFILL
#undef CUTLASS_TEST_FOR_CRI

namespace FLASH_NAMESPACE {
namespace {

// A local shorthand only; helper types and kernel-name tags belong to
// DeepKloX, not to DeepSymm's independently built global sycl_hybrid namespace.
namespace sycl_hybrid = ::deepklox::sageattn::hybrid;

using namespace cute;
using sycl_hybrid::kGroupSize;
using sycl_hybrid::kSequenceAlignment;
// Head-dim-specific constants (kHeadDim, kMaxPaddedSequence) and the FMHA
// tile policy live in sycl_hybrid::HybridKernelConfig<HeadDim>; every stage
// below is a template over that config and the entry point dispatches on
// q.size(3).

// Prepared (quantized + aligned) hybrid operands; the at::Tensors keep the
// device buffers alive for the attention phase.
struct HybridPrep {
  at::Tensor q_quant, k_quant, v_quant;    // MXFP4 Q/K, MXFP8 V payloads
  at::Tensor q_scale, k_scale, v_scale;    // block scales
  at::Tensor workspace;                    // FMHA workspace (may be empty)
  int padded_sequence = 0;  // Q extent
  int padded_sequence_kv = 0;
  int sequence_kv = 0;
};

// The quantizer reads four contiguous head_dim elements per 64-bit access,
// so the head_dim pitch must be 1 and every row start must be 8-byte aligned:
// the storage base pointer on an 8-byte boundary, and each pitch with a size
// greater than 1 a multiple of four BF16 elements. Canonical HND, canonical
// NHD and sliced QKV-projection views all satisfy this; a view with an
// odd-element base offset (e.g. t[..., 1:129]) or a 4-byte row pitch does
// not and is rejected instead of performing misaligned device loads. The
// prep/quant/crop kernels index element offsets with 64-bit integers, so
// there is no element-span limit here; the sequence bound lives at the
// entry point (HybridKernelConfig::kMaxPaddedSequence).
bool validate_hybrid(const at::Tensor& tensor, char const* name) {
  (void)name;
  if (!tensor.defined() || !tensor.device().is_xpu() ||
      tensor.scalar_type() != at::kBFloat16 || tensor.dim() != 4 ||
      tensor.stride(3) != 1) {
    return false;
  }
  if (reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 8 != 0) {
    return false;
  }
  for (int dim = 0; dim < 3; ++dim) {
    if (tensor.size(dim) > 1 && (tensor.stride(dim) * 2) % 8 != 0) {
      return false;
    }
  }
  // No element-span check: the prep/quantize/crop kernels index element
  // offsets with 64 bits, so a span past 2**31 is legal. The remaining
  // width limit is on the padded sequence length -- see
  // kMaxPaddedSequence, enforced at the entry point below.
  return true;
}

// (heads, sequence) of a [1,H,S,D] (HND) or [1,S,H,D] (NHD) tensor.
std::pair<int, int> hybrid_heads_sequence(at::Tensor const& tensor, bool nhd) {
  return nhd ? std::pair<int, int>{int(tensor.size(2)), int(tensor.size(1))}
             : std::pair<int, int>{int(tensor.size(1)), int(tensor.size(2))};
}

// Vector types for the crop epilogue: one work item converts 8 head_dim
// elements, i.e. one 32 B FP32 load and one 16 B BF16 store. Both layouts keep
// head_dim contiguous and kHeadDim (128) is a multiple of 8, so a vector never
// crosses a row and every access stays naturally aligned.
struct alignas(32) HybridF8 {
  float v[8];
};
struct alignas(16) HybridB8 {
  uint16_t v[8];
};

// Phase 1: MX quantization of Q/K/V. Non-64-aligned sequence lengths are padded
// by the quantizer itself, which reads the logical BF16 tensors and writes the
// pad tail's code+scale pair, so no BF16 padding buffer or pad kernel exists.
template <class Cfg>
HybridPrep hybrid_prep(const at::Tensor& q, const at::Tensor& k,
                       const at::Tensor& v, sycl::queue& queue,
                       int heads, int sequence, bool nhd, bool hmt,
                       int kv_len = -1,
                       int const* head_map = nullptr) {
  HybridPrep prep;
  // Kept in the signature for the caller's convenience: every launch now lives
  // behind the shared quantizers, which resolve the stream themselves.
  (void)queue;
  int const padded_sequence =
      cutlass::round_up(sequence, kSequenceAlignment);
  prep.padded_sequence = padded_sequence;
  prep.sequence_kv = hybrid_heads_sequence(k, nhd).second;
  prep.padded_sequence_kv = cutlass::round_up(prep.sequence_kv, kSequenceAlignment);
  // Phase 1 is entirely the SHARED quantizers' business now
  // (sageattn_mx_qk_quant.cpp): Q/K is byte-identical across every MX engine,
  // and V here is plain row-major MXFP8 E4M3 -- the same bytes V2 emits -- even
  // though pure's V is a different format. Keeping all three operands in the
  // shared TU is what lets a Hybrid-only build quantize and attend without V2
  // or V3 pure being compiled.
  int const src_seq_len = sequence;
  // K/V rows at or past the valid K/V length are quantized exactly like the
  // 64-row pad tail (read as 0.0f), so masked rows never feed a block scale:
  // K scales are per row (no sharing), and a V scale covering a 32-row block
  // that straddles kv_len is the amax of its valid rows only.
  int const kv_src_seq_len = kv_len < 0 ? prep.sequence_kv : kv_len;

  auto qk = FLASH_NAMESPACE::sageattn_mx_qk_quantize(
      q, k, nhd, /*batch=*/1, heads, src_seq_len, prep.sequence_kv,
      Cfg::kHeadDim, hmt, head_map, kv_src_seq_len);
  prep.q_quant = qk[0];
  prep.q_scale = qk[1];
  prep.k_quant = qk[2];
  prep.k_scale = qk[3];

  // pad_to = kSequenceAlignment (64): this engine's block-2D V loads address
  // 64-aligned rows, so a Skv that is not a multiple of 64 must be padded and
  // fully written.
  auto vq = FLASH_NAMESPACE::sageattn_mx_v_quantize(
      v, nhd, /*batch=*/1, heads, prep.sequence_kv, Cfg::kHeadDim,
      kSequenceAlignment, head_map, kv_src_seq_len);
  prep.v_quant = vq[0];
  prep.v_scale = vq[1];
  return prep;
}

// Phase 2: hybrid FMHA. Float output uses padded HND storage; BF16 output
// writes directly to the logical NHD tensor through the 16-bit epilogue.
template <bool AssumeAlignedK, class Cfg, bool SparseKV = false,
          typename OutputElement = float>
void hybrid_attn(const HybridPrep& prep, sycl::queue& queue,
                 OutputElement* output_padded, int heads, int sequence,
                 bool output_nhd, int device_id,
                 const at::TensorOptions& byte_options,
                 float* lse_ptr = nullptr, int kv_len = -1,
                 int const* head_map = nullptr,
                 int lse_heads = -1, int o_heads = -1,
                 deepklox::block_sparse::SparseKVParams const& sparse = {}) {
  using ElementQK = cutlass::mx_float4_t<float_e2m1_t>;
  using ElementPV = cutlass::mx_float8_t<float_e4m3_t>;
  using ElementScale = typename ElementQK::ScaleFactorType;
  using ElementQ = typename ElementQK::DataType;
  using ElementV = typename ElementPV::DataType;
  int const padded_sequence = prep.padded_sequence;
  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;
  using StrideScaleQ = Stride<_1, int, int, int>;
  using StrideScaleK = Stride<_1, int, int, int>;
  using StrideScaleV = Stride<_1, int, int, int>;

  auto shape_q = make_shape(padded_sequence, Cfg::kHeadDim, heads, 1);
  auto shape_k = make_shape(prep.padded_sequence_kv, Cfg::kHeadDim, heads, 1);
  auto shape_v = make_shape(Cfg::kHeadDim, prep.padded_sequence_kv, heads, 1);
  auto shape_o = make_shape(padded_sequence, Cfg::kHeadDim, heads, 1);
  // See the note in hybrid_prep. The batch mode is extent-1 under the
  // enforced B=1, so it is left at 0 rather than an overflowed product.
  auto stride_q =
      make_stride(get<1>(shape_q), _1{}, get<0>(shape_q) * get<1>(shape_q), 0);
  auto stride_k =
      make_stride(get<1>(shape_k), _1{}, get<0>(shape_k) * get<1>(shape_k), 0);
  auto stride_v =
      make_stride(_1{}, get<0>(shape_v), get<0>(shape_v) * get<1>(shape_v), 0);
  auto stride_o =
      make_stride(get<1>(shape_o), _1{}, get<0>(shape_o) * get<1>(shape_o), 0);
  static_assert(std::is_same_v<decltype(stride_q), StrideQ> &&
                    std::is_same_v<decltype(stride_k), StrideK> &&
                    std::is_same_v<decltype(stride_v), StrideV> &&
                    std::is_same_v<decltype(stride_o), StrideO>,
                "operand stride types must not change");
  int const output_heads = (o_heads < 0) ? heads : o_heads;
  int const lse_head_count = (lse_heads < 0) ? heads : lse_heads;
  if constexpr (sizeof(OutputElement) == 2) {
    // Direct BF16 output. The kernel exposes logical sequence bounds to the
    // block store, including the partial final query tile (e.g. S=75600), so
    // both layouts can write the caller's unpadded tensor directly.
    // The batch mode is extent-1 (B=1) and never dereferenced; its
    // nominal H*S*D product would overflow a 32-bit stride.
    stride_o = output_nhd
                   ? make_stride(output_heads * Cfg::kHeadDim, _1{},
                                 Cfg::kHeadDim, 0)
                   : make_stride(Cfg::kHeadDim, _1{},
                                 sequence * Cfg::kHeadDim, 0);
  }
  auto shape_scale_q =
      make_shape(padded_sequence, Cfg::kHeadDim / kGroupSize, heads, 1);
  auto shape_scale_k =
      make_shape(prep.padded_sequence_kv, Cfg::kHeadDim / kGroupSize, heads, 1);
  auto shape_scale_v =
      make_shape(Cfg::kHeadDim, prep.padded_sequence_kv / kGroupSize, heads, 1);
  auto stride_scale_q =
      cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_q);
  auto stride_scale_k =
      cutlass::make_cute_packed_stride(StrideScaleK{}, shape_scale_k);
  auto stride_scale_v =
      cutlass::make_cute_packed_stride(StrideScaleV{}, shape_scale_v);

  using QKOp = cute::XE_BDPAS_TT<8, float, ElementQ>;
  using PVOp = cute::XE_BDPAS_TT<8, float, ElementV>;
  using ShapeQK = typename Cfg::ShapeQK;
  using ShapePV = typename Cfg::ShapePV;
  using ShapeOut = typename Cfg::ShapeOut;
  using SubgroupLayoutQK =
      Layout<Shape<C<Cfg::kSubgroups>, _1, _1>>;
  using SubgroupLayoutPV = decltype(
      MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
  using TiledMMAQK = typename cute::TiledMMAHelper<
      MMA_Atom<QKOp>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV = typename cute::TiledMMAHelper<
      MMA_Atom<PVOp>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;

  auto make_dummy_tensor = [](auto value, auto stride) {
    return make_tensor(make_gmem_ptr(&value),
                       make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
  };
  using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(ElementQ{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(OutputElement{}, StrideO{}));
  using TensorScaleQ =
      decltype(make_dummy_tensor(ElementScale{}, StrideScaleQ{}));
  using TensorScaleK =
      decltype(make_dummy_tensor(ElementScale{}, StrideScaleK{}));
  using TensorScaleV =
      decltype(make_dummy_tensor(ElementScale{}, StrideScaleV{}));
  using ProblemShape = cutlass::fmha::kernel::HybridFMHAProblemShape<false>;
  using Scheduler =
      MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<true, true>;

  ProblemShape problem_shape;
  problem_shape.batch = 1;
  problem_shape.num_heads_q = heads;
  problem_shape.num_heads_kv = heads;
  problem_shape.seq_len_qo = sequence;
  // Key-padding mask: the FMHA's K/V extent is the valid K/V length, so whole
  // K blocks past it are never visited and the remainder-tile mask (-inf
  // logits) excludes the tail columns of the last block. Q rows are not
  // affected. kv_len < 0 means the full physical K/V length.
  problem_shape.seq_len_kv = kv_len < 0 ? prep.sequence_kv : kv_len;
  problem_shape.seq_len_kv_cache = 0;
  problem_shape.head_size_qk = Cfg::kHeadDim;
  problem_shape.head_size_vo = Cfg::kHeadDim;

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device_id;
  auto const& sycl_device = queue.get_device();
  hw_info.sm_count = int(sycl_device.get_info<
                             sycl::ext::intel::info::device::gpu_slices>() *
                         sycl_device.get_info<
                             sycl::ext::intel::info::device::gpu_subslices_per_slice>());

  ElementScale const one(1);
  using DenseMainloop = sage_v3::collective::FMHAFwdMainloop<
      sage_v3::XeDefault<Cfg::kStages>, false, true, false, false, false, false,
      AssumeAlignedK, TiledMMAQK, TiledMMAPV, Cfg::kVTiles, Cfg::kDTiles,
      TensorQ, TensorK, TensorV,
      TensorScaleQ, TensorScaleK, TensorScaleV,
      TensorK, TensorV,
      void, void, void, void, void>;
  using SparseMainloop = sage_v3_sparse::collective::FMHAFwdMainloop<
      sage_v3_sparse::XeDefault<Cfg::kStages>, false, true, false, false, false, false,
      AssumeAlignedK, TiledMMAQK, TiledMMAPV, Cfg::kVTiles, Cfg::kDTiles,
      TensorQ, TensorK, TensorV,
      TensorScaleQ, TensorScaleK, TensorScaleV,
      TensorK, TensorV,
      void, void, void, void, void, true>;
  using CollectiveMainloop = std::conditional_t<SparseKV, SparseMainloop, DenseMainloop>;
  using CollectiveEpilogue = cutlass::fmha::collective::HybridFwdEpilogue<
      CollectiveMainloop, ShapeOut, TensorO, void>;
  using FMHAKernel = std::conditional_t<SparseKV,
      cutlass::fmha::kernel::HybridSparseXeFMHAFwdKernel<
      ProblemShape, CollectiveMainloop, CollectiveEpilogue, Scheduler>,
      cutlass::fmha::kernel::HybridXeFMHAFwdKernel<
      ProblemShape, CollectiveMainloop, CollectiveEpilogue, Scheduler>>;

  using Mainloop = typename FMHAKernel::CollectiveMainloop;
  typename Mainloop::Arguments mainloop_args{
      1.0f / sycl::sqrt(float(Cfg::kHeadDim)), nullptr, 0, nullptr};
  if constexpr (SparseKV) mainloop_args.sparse = sparse;

  typename FMHAKernel::Arguments arguments{
      {problem_shape,
       reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
       stride_q,
       reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
       stride_k,
       reinterpret_cast<ElementV*>(prep.v_quant.data_ptr<uint8_t>()),
       stride_v,
       output_padded,
       stride_o,
       reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
       stride_scale_q,
       reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
       stride_scale_k,
       reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
       stride_scale_v,
       one, one, one,
       kGroupSize,
       nullptr, stride_k, nullptr, stride_v, head_map},
      mainloop_args,
      {lse_ptr, sequence, lse_head_count},
      hw_info};

  TORCH_CHECK(FMHAKernel::can_implement(arguments),
              "sageattn_v3_hybrid: kernel cannot implement S=", sequence,
              ", H=", heads, ", D=", Cfg::kHeadDim);
  size_t const workspace_size = FMHAKernel::get_workspace_size(arguments);
  at::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    workspace = at::empty({int64_t(workspace_size)}, byte_options);
    workspace_ptr = workspace.data_ptr();
  }
  auto const status = FMHAKernel::initialize_workspace(arguments, workspace_ptr);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "sageattn_v3_hybrid: failed to initialize the kernel workspace");
  auto params = FMHAKernel::to_underlying_arguments(arguments, workspace_ptr);
  sycl_hybrid::launch_fmha<FMHAKernel>(queue, params);
}

template <class Cfg, bool SparseKV = false>
void hybrid_attend(const HybridPrep& prep, sycl::queue& queue, at::Tensor& o,
                   int heads, int sequence, int kv_len, bool nhd,
                   int device_id, const at::TensorOptions& byte_options,
                   float* lse_ptr, int const* head_map = nullptr,
                   int lse_heads = -1, int o_heads = -1,
                   deepklox::block_sparse::SparseKVParams const& sparse = {}) {
  auto* output = reinterpret_cast<bfloat16_t*>(o.data_ptr());
  int const kv_extent = kv_len < 0 ? prep.sequence_kv : kv_len;
  if (kv_extent % kSequenceAlignment == 0) {
    hybrid_attn<true, Cfg, SparseKV, bfloat16_t>(
        prep, queue, output, heads, sequence, nhd, device_id, byte_options,
        lse_ptr, kv_len, head_map, lse_heads, o_heads, sparse);
  } else {
    hybrid_attn<false, Cfg, SparseKV, bfloat16_t>(
        prep, queue, output, heads, sequence, nhd, device_id, byte_options,
        lse_ptr, kv_len, head_map, lse_heads, o_heads, sparse);
  }
}

// Full pipeline: prep + FMHA (direct BF16 for NHD, FP32 + crop for HND).
template <class Cfg, bool SparseKV = false>
void hybrid_forward_into(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, at::Tensor& o, bool nhd, bool hmt,
                         float* lse_ptr = nullptr, int kv_len = -1,
                         int const* head_map = nullptr,
                         int heads_out = -1, int lse_heads = -1,
                         deepklox::block_sparse::SparseKVParams const& sparse =
                             {}) {
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
  int const device_id = q.get_device();
  int const n_out_heads = (heads_out < 0) ? heads : heads_out;

  // Phase 1.
  HybridPrep prep =
      hybrid_prep<Cfg>(q, k, v, queue, n_out_heads, sequence, nhd, hmt, kv_len,
                       head_map);
  // Phase 2: the same function the split's attend entry calls.
  hybrid_attend<Cfg, SparseKV>(prep, queue, o, n_out_heads, sequence, kv_len,
                               nhd, device_id, q.options().dtype(at::kByte),
                               lse_ptr, head_map, lse_heads, heads, sparse);
}

// Merge pass vector width (FP32 x 8 in, BF16 x 8 out); namespace scope so
// the kernel lambda never captures it.
constexpr int kMergeVec = 8;

// Phase 2 + a merging Phase 3: one ring block folded into a running result.
// The FMHA writes this block's FP32 output and log2 LSE as usual; then one work
// item per (head, row) rescales the block and the running FP32 accumulator by
// their LSEs (the online-softmax merge) and stores the new row LSE. `first`
// initialises the running state instead of reading it. With `out_bf16` set
// this is the last block: the merged row goes straight to BF16 in the caller's
// layout and `acc` is left untouched, so no separate cast pass runs.
// `acc`/`out_bf16` use the caller's layout; `acc_lse` is [H, S] (log2 domain).
template <class Cfg>
void hybrid_attn_merge_into(const HybridPrep& prep, sycl::queue& queue,
                            at::TensorOptions const& options, int heads,
                            int sequence, bool nhd, float* acc,
                            float* acc_lse, bool first, uint16_t* out_bf16) {
  int const device_id = options.device().index();
  auto const float_options = options.dtype(at::kFloat);
  int const padded_sequence = prep.padded_sequence;
  int64_t const padded_head_elements =
      int64_t(padded_sequence) * Cfg::kHeadDim;
  int64_t const logical_head_elements = int64_t(sequence) * Cfg::kHeadDim;

  at::Tensor output_padded =
      at::empty({1, heads, padded_sequence, Cfg::kHeadDim}, float_options);
  at::Tensor block_lse = at::empty({int64_t(heads) * sequence}, float_options);
  float* output_padded_ptr = output_padded.data_ptr<float>();
  float* block_lse_ptr = block_lse.data_ptr<float>();
  if (prep.sequence_kv % kSequenceAlignment == 0) {
    hybrid_attn<true, Cfg>(prep, queue, output_padded_ptr, heads, sequence,
                           false, device_id, options.dtype(at::kByte),
                           block_lse_ptr);
  } else {
    hybrid_attn<false, Cfg>(prep, queue, output_padded_ptr, heads, sequence,
                            false, device_id, options.dtype(at::kByte),
                            block_lse_ptr);
  }

  // One work-group per (head, row), one work item per 8-wide vector as in the
  // crop, so a row's loads and stores stay contiguous across the group. Every
  // item derives the merge weights from the row's two LSEs; the barrier keeps
  // item 0's acc_lse update behind all of the group's reads of the old value.
  // The body must not capture constexpr locals (kMergeVec is namespace scope,
  // Cfg::kHeadDim a static member): the host and device compilers lay such
  // captures out differently, which scrambled this kernel's arguments.
  int64_t const nhd_row_pitch = int64_t(heads) * Cfg::kHeadDim;
  static_assert(Cfg::kHeadDim % kMergeVec == 0,
                "merge vector must not span rows");
  size_t const vectors_per_row = Cfg::kHeadDim / kMergeVec;
  float const* block_src = output_padded_ptr;
  float const* block_lse_src = block_lse_ptr;
  struct Kernel {
    int sequence;
    float const* block_lse_src;
    bool first;
    float* acc_lse;
    int64_t const padded_head_elements;
    bool nhd;
    int64_t const nhd_row_pitch;
    int64_t const logical_head_elements;
    float const* block_src;
    float* acc;
    uint16_t* out_bf16;

    void operator()(sycl::nd_item<2> item) const {
        int64_t const head = item.get_global_id(0);
        int64_t const n = item.get_group(1);
        int64_t const d = int64_t(item.get_local_id(1)) * kMergeVec;
        int64_t const row = head * sequence + n;
        float const lb = block_lse_src[row];
        float wa = 0.0f, wb = 1.0f, m = lb;
        if (!first) {
          float const la = acc_lse[row];
          m = sycl::fmax(la, lb);
          wa = sycl::exp2(la - m);
          wb = sycl::exp2(lb - m);
        }
        float const sum = wa + wb;
        wa /= sum;
        wb /= sum;
        int64_t const src_index =
            head * padded_head_elements + n * Cfg::kHeadDim + d;
        int64_t const dst_index =
            nhd ? n * nhd_row_pitch + head * Cfg::kHeadDim + d
                : head * logical_head_elements + n * Cfg::kHeadDim + d;
        HybridF8 const b =
            reinterpret_cast<HybridF8 const*>(block_src)[src_index / kMergeVec];
        HybridF8 r = b;
        if (!first) {
          HybridF8 const a =
              reinterpret_cast<HybridF8 const*>(acc)[dst_index / kMergeVec];
          CUTE_UNROLL
          for (int i = 0; i < kMergeVec; ++i) {
            r.v[i] = wa * a.v[i] + wb * b.v[i];
          }
        }
        if (out_bf16 != nullptr) {
          HybridB8 converted;
          CUTE_UNROLL
          for (int i = 0; i < kMergeVec; ++i) {
            converted.v[i] = bfloat16_t(r.v[i]).storage;
          }
          reinterpret_cast<HybridB8*>(out_bf16)[dst_index / kMergeVec] =
              converted;
        } else {
          reinterpret_cast<HybridF8*>(acc)[dst_index / kMergeVec] = r;
        }
        sycl::group_barrier(item.get_group());
        if (d == 0) {
          acc_lse[row] = m + sycl::log2(sum);
        }
    }
  };
  // The kernel name carries the tile policy as well as the head dim: at D=128
  // the short-sequence config is a second instantiation with the same
  // kHeadDim, so naming the kernel by head dim alone collides.
  deepklox::nd_launch<sycl_hybrid::MergeOutputKernel<Cfg::kHeadDim, Cfg::kBlkQ>>(
      queue,
      sycl::nd_range<2>(
          sycl::range<2>(size_t(heads), size_t(sequence) * vectors_per_row),
          sycl::range<2>(1, vectors_per_row)),
      Kernel{sequence, block_lse_src, first, acc_lse, padded_head_elements,
             nhd, nhd_row_pitch, logical_head_elements, block_src, acc,
             out_bf16});
}

// Config-specific entry: the bound on the *padded* sequence, not the caller's
// logical length -- the quantizer rounds S up to a 64-row tile before writing
// its buffers, and the FMHA's head stride (padded_S * kHeadDim) is still a
// 32-bit layout stride. Element offsets themselves are 64-bit, so the tensor
// span is not bounded here.
template <class Cfg, bool SparseKV = false>
void hybrid_forward_d(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, at::Tensor& o, bool nhd, bool hmt,
                      int sequence, float* lse_ptr = nullptr, int kv_len = -1,
                      int const* head_map = nullptr,
                      int num_main_heads = -1, int lse_heads = -1,
                      deepklox::block_sparse::SparseKVParams const& sparse =
                          {}) {
  int64_t const padded_sequence =
      cutlass::round_up(sequence, kSequenceAlignment);
  TORCH_CHECK(padded_sequence <= Cfg::kMaxPaddedSequence &&
                  cutlass::round_up(int64_t(hybrid_heads_sequence(k, nhd).second),
                                    kSequenceAlignment) <= Cfg::kMaxPaddedSequence,
              "sageattn_v3_hybrid: padded S=", padded_sequence,
              " exceeds the longest sequence the FMHA head stride can "
              "address (", Cfg::kMaxPaddedSequence, ")");
  hybrid_forward_into<Cfg, SparseKV>(q, k, v, o, nhd, hmt, lse_ptr, kv_len,
                                    head_map, num_main_heads, lse_heads,
                                    sparse);
}

// Runs `fn(Cfg{})` with the HybridKernelConfig for `head_dim`, the same two
// instantiations sageattn_v3_hybrid dispatches to.
template <class Fn>
void dispatch_head_dim(int64_t head_dim, char const* op, Fn&& fn) {
  switch (head_dim) {
    case 128:
      fn(sycl_hybrid::HybridKernelConfig<128>{});
      break;
    case 256:
      fn(sycl_hybrid::HybridKernelConfig<256>{});
      break;
    default:
      TORCH_CHECK(false, op, " supports head_dim 128 or 256 (got D=", head_dim,
                  ")");
  }
}

// Q256/SG16 wins through the 37th complete 256-row tile; beyond that boundary
// its extra workgroup no longer offsets Q512/SG32's efficiency.
constexpr int kShortSequenceLimit = 37 * 256;  // 9472 rows

// Runs `fn(Cfg{})` with the shape-dependent config BOTH entries must use.
//
// `dispatch_head_dim` alone is not enough: at D=128 the fused entry picks
// Q256/SG16 for short sequences, and the split entry used to hardcode the Q512
// configuration for every shape. That silently made `sageattn_v3_hybrid` and
// `sageattn_v3_hybrid_attend` run different FMHA kernels on the same inputs, so
// the split's "same kernel the fused path runs" guarantee did not hold below
// 9472 rows. Keeping the choice here is what makes it impossible for the two
// entries to drift apart again.
template <class Fn>
void dispatch_hybrid_config(int64_t head_dim, int sequence, char const* op,
                            Fn&& fn) {
  switch (head_dim) {
    case 128:
      if (sequence <= kShortSequenceLimit) {
        fn(sycl_hybrid::HybridKernelConfig<128, true>{});
      } else {
        fn(sycl_hybrid::HybridKernelConfig<128>{});
      }
      break;
    case 256:
      fn(sycl_hybrid::HybridKernelConfig<256>{});
      break;
    default:
      TORCH_CHECK(false, op, " supports head_dim 128 or 256 (got D=", head_dim,
                  ")");
  }
}

template <class Cfg>
void check_padded_sequence(int sequence, char const* op) {
  int64_t const padded_sequence =
      cutlass::round_up(sequence, kSequenceAlignment);
  TORCH_CHECK(padded_sequence <= Cfg::kMaxPaddedSequence, op, ": padded S=",
              padded_sequence, " exceeds the longest sequence the FMHA head "
              "stride can address (", Cfg::kMaxPaddedSequence, ")");
}

// Byte sizes of the six prepared buffers for (heads, Sq, Skv), in the order
// q_quant, q_scale, k_quant, k_scale, v_quant, v_scale. Mirrors hybrid_prep.
template <class Cfg>
std::array<int64_t, 6> hybrid_prep_numels(int heads, int sequence, int sequence_kv) {
  int64_t const padded_sequence =
      cutlass::round_up(sequence, kSequenceAlignment);
  int64_t const padded_elements =
      int64_t(heads) * padded_sequence * Cfg::kHeadDim;
  int64_t const scale_elements = padded_elements / kGroupSize;
  int64_t const kv_elements = int64_t(heads) *
      cutlass::round_up(sequence_kv, kSequenceAlignment) * Cfg::kHeadDim;
  return {padded_elements / 2, scale_elements, kv_elements / 2,
          kv_elements / kGroupSize, kv_elements, kv_elements / kGroupSize};
}

void check_hybrid_inputs(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, bool nhd, char const* op) {
  TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") &&
                  validate_hybrid(v, "v"),
              op, " requires BF16 XPU rank-4 Q/K/V with an 8-byte-aligned "
              "contiguous head_dim");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
              op, ": q, k, and v must be on the same XPU device");
  TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
              op, " is forward/inference-only");
  TORCH_CHECK(k.sizes() == v.sizes(), op, ": K and V must have identical shapes");
  TORCH_CHECK(q.size(0) == 1 && k.size(0) == 1, op, " supports B=1 only");
  TORCH_CHECK(q.size(3) == k.size(3), op, ": Q and K/V head dimensions must match");
  int const head_axis = nhd ? 2 : 1;
  int const seq_axis = nhd ? 1 : 2;
  TORCH_CHECK(q.size(head_axis) > 0 && q.size(head_axis) == k.size(head_axis),
              op, ": Hq=Hkv must be positive and equal");
  for (auto const* tensor : {&q, &k}) {
    TORCH_CHECK(tensor->size(seq_axis) > 0 &&
                    tensor->size(seq_axis) <= std::numeric_limits<int>::max() -
                                                 (kSequenceAlignment - 1) &&
                    tensor->size(head_axis) <= std::numeric_limits<int>::max(),
                op, ": H and padded Sq/Skv must be positive and fit a 32-bit index");
  }
}

float* checked_lse_ptr(const at::Tensor& lse, at::Device device, int heads,
                       int sequence, char const* op) {
  if (!lse.defined() || lse.numel() == 0) {
    return nullptr;
  }
  TORCH_CHECK(lse.is_xpu() && lse.device() == device && lse.dim() == 3 &&
                  lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                  lse.size(0) == 1 && lse.size(1) == heads &&
                  lse.size(2) == sequence,
              op, ": lse must be packed contiguous float32 [B, H, S] (or "
              "empty to disable the LSE store)");
  return lse.data_ptr<float>();
}

// Wraps six buffers from sageattn_v3_hybrid_quantize as a HybridPrep after
// checking each one's dtype, device and size against (heads, Sq, Skv).
template <class Cfg>
HybridPrep checked_prep(const at::Tensor& q_quant, const at::Tensor& q_scale,
                        const at::Tensor& k_quant, const at::Tensor& k_scale,
                        const at::Tensor& v_quant, const at::Tensor& v_scale,
                        at::Device device, int heads, int sequence, int sequence_kv,
                        char const* op) {
  std::array<at::Tensor const*, 6> const buffers{
      &q_quant, &q_scale, &k_quant, &k_scale, &v_quant, &v_scale};
  std::array<char const*, 6> const names{"q_quant", "q_scale", "k_quant",
                                         "k_scale", "v_quant", "v_scale"};
  auto const numels = hybrid_prep_numels<Cfg>(heads, sequence, sequence_kv);
  for (size_t i = 0; i < buffers.size(); ++i) {
    at::Tensor const& t = *buffers[i];
    TORCH_CHECK(t.is_xpu() && t.device() == device &&
                    t.scalar_type() == at::kByte && t.is_contiguous() &&
                    t.numel() == numels[i],
                op, ": ", names[i], " must be a contiguous uint8 XPU tensor "
                "of ", numels[i], " bytes on the output's device (as returned "
                "by sageattn_v3_hybrid_quantize for H=", heads, ", Sq=",
                sequence, ", Skv=", sequence_kv, ", D=", Cfg::kHeadDim, "), got ", t.numel(), " ",
                t.scalar_type());
  }
  HybridPrep prep;
  prep.q_quant = q_quant;
  prep.q_scale = q_scale;
  prep.k_quant = k_quant;
  prep.k_scale = k_scale;
  prep.v_quant = v_quant;
  prep.v_scale = v_scale;
  prep.padded_sequence = cutlass::round_up(sequence, kSequenceAlignment);
  prep.padded_sequence_kv = cutlass::round_up(sequence_kv, kSequenceAlignment);
  prep.sequence_kv = sequence_kv;
  return prep;
}

// The FMHA half of the pipeline over already-quantized operands: exactly what
// hybrid_forward_into runs after its hybrid_prep. The quant/compute split's
// attend entry calls this rather than sageattn_v3_hybrid_prequant_accumulate,
// which always stages FP32 over the padded extent and then runs
// MergeOutputKernel -- a whole extra pass for a single block, given the hybrid
// epilogue can write the caller's BF16 tensor directly.
//
// There is no crop pass here: hybrid_attn with a 16-bit output element writes
// the logical tensor in either layout, so only the alignment flag and the
// query tile need selecting.

}  // namespace


// Public cross-TU entry used by the phhybrid bridge.
namespace sageattn_v3_hybrid {
void hybrid_forward_packed(const at::Tensor& q, const at::Tensor& k,
                           const at::Tensor& v, at::Tensor& o, bool nhd,
                           float* lse_ptr, int const* head_map,
                           int num_main_heads, int lse_heads, bool hmt) {
  auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
  switch (q.size(3)) {
    case 128:
      hybrid_forward_d<sycl_hybrid::HybridKernelConfig<128>>(
          q, k, v, o, nhd, hmt, sequence, lse_ptr, /*kv_len=*/-1, head_map, num_main_heads, lse_heads);
      break;
    case 256:
      hybrid_forward_d<sycl_hybrid::HybridKernelConfig<256>>(
          q, k, v, o, nhd, hmt, sequence, lse_ptr, /*kv_len=*/-1, head_map, num_main_heads, lse_heads);
      break;
    default:
      TORCH_CHECK(false, "sageattn_v3_hybrid supports head_dim 128 or 256 (got D=",
                  q.size(3), ")");
  }
}
}  // namespace sageattn_v3_hybrid

void sageattn_v3_hybrid_fwd(const at::Tensor& q, const at::Tensor& k,
                            const at::Tensor& v, at::Tensor& o, bool nhd,
                            const at::Tensor& lse, int64_t valid_kv_len, bool hmt) {
  check_hybrid_inputs(q, k, v, nhd, "sageattn_v3_hybrid");
  // The crop epilogue addresses the output directly on q's queue, so unlike
  // Q/K/V the output must be packed in its own layout on the same device.
  TORCH_CHECK(o.is_xpu() && o.device() == q.device() &&
                  o.scalar_type() == at::kBFloat16 && o.is_contiguous() &&
                  o.sizes() == q.sizes(),
              "sageattn_v3_hybrid: o must be packed contiguous BF16 on the "
              "same device as Q, matching Q's sizes");
  TORCH_CHECK(q.size(0) == 1, "sageattn_v3_hybrid supports B=1 only");
  auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
  TORCH_CHECK(heads > 0, "sageattn_v3_hybrid: Hq=Hkv must be positive");
  TORCH_CHECK(sequence > 0, "sageattn_v3_hybrid: S must be positive");
  TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                  sequence <= std::numeric_limits<int>::max() -
                                  (kSequenceAlignment - 1),
              "sageattn_v3_hybrid: H and padded S must fit in a 32-bit index");
  if (lse.defined() && lse.numel() > 0) {
    TORCH_CHECK(lse.is_xpu() && lse.device() == q.device() &&
                    lse.dim() == 3 && lse.scalar_type() == at::kFloat &&
                    lse.is_contiguous() && lse.size(0) == q.size(0) &&
                    lse.size(1) == heads && lse.size(2) == sequence,
                "sageattn_v3_hybrid: lse must be packed contiguous float32 "
                "[B, H, S] (or empty to disable the LSE store)");
  }
  float* lse_ptr =
      (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
  // valid_kv_len < 0 is the "full Skv" sentinel; it is normalised to -1 so the
  // default path is the exact pre-existing configuration. valid_kv_len == Skv is
  // also routed through the sentinel, so it is bit-identical to the default.
  int const sequence_kv = hybrid_heads_sequence(k, nhd).second;
  TORCH_CHECK(valid_kv_len < 0 || (valid_kv_len >= 1 && valid_kv_len <= sequence_kv),
              "sageattn_v3_hybrid: valid_kv_len must be in [1, Skv=", sequence_kv,
              "] (or -1 for full Skv), got ", valid_kv_len);
  int const kv_len =
      (valid_kv_len < 0 || valid_kv_len == sequence_kv) ? -1 : int(valid_kv_len);
  // One instantiation per supported head dim; every per-dim choice (buffer
  // shapes, FMHA tile policy, padded-S bound) flows from the selected config.
  // The short-sequence choice lives in `dispatch_hybrid_config` so this entry
  // and `sageattn_v3_hybrid_attend_fwd` cannot select different kernels for the
  // same shape.
  dispatch_hybrid_config(q.size(3), sequence, "sageattn_v3_hybrid",
                         [&](auto cfg) {
                           using Cfg = decltype(cfg);
                           hybrid_forward_d<Cfg>(q, k, v, o, nhd, hmt,
                                                 sequence, lse_ptr, kv_len);
                         });
}

// Phase 1 alone: returns the prepared operands [q_quant, q_scale, k_quant,
// k_scale, v_quant, v_scale] as flat uint8 tensors. They are plain device
// bytes with no pointer into Q/K/V, so a ring can rotate the K/V pairs to
// other ranks and feed them to sageattn_v3_hybrid_prequant_accumulate
// without requant.
std::vector<at::Tensor> sageattn_v3_hybrid_quantize_fwd(const at::Tensor& q,
                                                        const at::Tensor& k,
                                                        const at::Tensor& v,
                                                        bool nhd, bool hmt) {
  char const* op = "sageattn_v3_hybrid_quantize";
  check_hybrid_inputs(q, k, v, nhd, op);
  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
  auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
  HybridPrep prep;
  dispatch_head_dim(q.size(3), op, [&](auto cfg) {
    using Cfg = decltype(cfg);
    check_padded_sequence<Cfg>(sequence, op);
    check_padded_sequence<Cfg>(hybrid_heads_sequence(k, nhd).second, op);
    prep = hybrid_prep<Cfg>(q, k, v, queue, heads, sequence, nhd, hmt);
  });
  return {prep.q_quant, prep.q_scale, prep.k_quant,
          prep.k_scale, prep.v_quant, prep.v_scale};
}

// One ring block on prequantized operands, merged into a running FP32 result
// instead of written out: saves the separate BF16 block output, its re-read
// and the framework-side LSE merge. `acc` is FP32 in the caller's layout,
// `acc_lse` FP32 [1, H, S] in the log2 domain; `first` overwrites both. When
// `out` is defined (the last block) the merged result is written to it as
// BF16 and `acc` is not updated; `acc_lse` always is.
void sageattn_v3_hybrid_prequant_accumulate_fwd(
    const at::Tensor& q_quant, const at::Tensor& q_scale,
    const at::Tensor& k_quant, const at::Tensor& k_scale,
    const at::Tensor& v_quant, const at::Tensor& v_scale, at::Tensor& acc,
    at::Tensor& acc_lse, bool first, bool nhd, const at::Tensor& out, int64_t kv_seq_len) {
  char const* op = "sageattn_v3_hybrid_prequant_accumulate";
  TORCH_CHECK(acc.is_xpu() && acc.scalar_type() == at::kFloat &&
                  acc.is_contiguous() && acc.dim() == 4 && acc.size(0) == 1,
              op, ": acc must be packed contiguous float32 [1,H,S,D] (HND) "
              "or [1,S,H,D] (NHD) on XPU");
  auto const [heads, sequence] = hybrid_heads_sequence(acc, nhd);
  TORCH_CHECK(heads > 0 && sequence > 0 &&
                  sequence <= std::numeric_limits<int>::max() -
                                  (kSequenceAlignment - 1),
              op, ": H and S must be positive and fit a 32-bit index");
  TORCH_CHECK(kv_seq_len == -1 || (kv_seq_len > 0 &&
                  kv_seq_len <= std::numeric_limits<int>::max() - (kSequenceAlignment - 1)),
              op, ": kv_seq_len must be positive (or -1 for Sq)");
  int const sequence_kv = kv_seq_len == -1 ? sequence : int(kv_seq_len);
  TORCH_CHECK(acc_lse.defined() && acc_lse.numel() > 0,
              op, ": acc_lse is required");
  float* acc_lse_ptr =
      checked_lse_ptr(acc_lse, acc.device(), heads, sequence, op);
  uint16_t* out_ptr = nullptr;
  if (out.defined() && out.numel() > 0) {
    TORCH_CHECK(out.is_xpu() && out.device() == acc.device() &&
                    out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == acc.sizes(),
                op, ": out must be packed contiguous BF16 matching acc");
    out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  }
  c10::DeviceGuard device_guard(acc.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(acc.get_device()).queue();
  // Must select the SAME config the attend entry does for this shape, or the
  // ring merge path (`first=True`) and `sageattn_attention` would run different
  // FMHA kernels on identical operands -- the invariant the split tests assert.
  dispatch_hybrid_config(acc.size(3), sequence, op, [&](auto cfg) {
    using Cfg = decltype(cfg);
    check_padded_sequence<Cfg>(sequence, op);
    check_padded_sequence<Cfg>(sequence_kv, op);
    HybridPrep prep = checked_prep<Cfg>(q_quant, q_scale, k_quant, k_scale,
                                        v_quant, v_scale, acc.device(), heads,
                                        sequence, sequence_kv, op);
    hybrid_attn_merge_into<Cfg>(prep, queue, acc.options(), heads, sequence,
                                nhd, acc.data_ptr<float>(), acc_lse_ptr,
                                first, out_ptr);
  });
}

// (BLK_Q, BLK_K) of the FMHA work-group tile: one sparse metadata row per
// BLK_Q query rows, route K blocks must be a multiple of BLK_K.
std::vector<int64_t> sageattn_v3_hybrid_block_shape(int64_t head_dim) {
  std::vector<int64_t> shape;
  dispatch_head_dim(head_dim, "sageattn_v3_hybrid_block_shape", [&](auto cfg) {
    using Cfg = decltype(cfg);
    shape = {Cfg::kBlkQ, Cfg::kBlkK};
  });
  return shape;
}

// Block-sparse sageattn_v3_hybrid: each BLK_Q query block attends only the
// route K blocks listed in its metadata row. `index` is int32
// [1, H, ceil(S / BLK_Q), max_blocks] with ascending ids in the first
// `count[0, h, q]` entries; ids, ordering and count >= 1 are the caller's
// contract (validated by the Python layer for user-supplied metadata).
void sageattn_v3_hybrid_block_sparse_fwd(const at::Tensor& q,
                                         const at::Tensor& k,
                                         const at::Tensor& v, at::Tensor& o,
                                         bool nhd, const at::Tensor& lse,
                                         const at::Tensor& index,
                                         const at::Tensor& count,
                                         int64_t k_block_size, bool hmt) {
  char const* op = "sageattn_v3_hybrid_block_sparse";
  check_hybrid_inputs(q, k, v, nhd, op);
  TORCH_CHECK(o.is_xpu() && o.device() == q.device() &&
                  o.scalar_type() == at::kBFloat16 && o.is_contiguous() &&
                  o.sizes() == q.sizes(),
              op, ": o must be packed contiguous BF16 on the same device as "
              "Q, matching Q's sizes");
  auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
  float* lse_ptr = checked_lse_ptr(lse, q.device(), heads, sequence, op);
  dispatch_head_dim(q.size(3), op, [&](auto cfg) {
    using Cfg = decltype(cfg);
    int const tile_shift =
        deepklox::block_sparse::tile_shift_of(k_block_size, Cfg::kBlkK);
    TORCH_CHECK(tile_shift >= 0, op, ": k_block_size must be ", Cfg::kBlkK,
                " times a power of two (got ", k_block_size, ")");
    int64_t const q_blocks = cute::ceil_div(int64_t(sequence), int64_t(Cfg::kBlkQ));
    TORCH_CHECK(index.is_xpu() && index.device() == q.device() &&
                    index.scalar_type() == at::kInt && index.is_contiguous() &&
                    index.dim() == 4 && index.size(0) == 1 &&
                    index.size(1) == heads && index.size(2) == q_blocks &&
                    index.size(3) > 0,
                op, ": index must be contiguous int32 [1, H, ", q_blocks,
                ", max_blocks>0] on Q's device");
    TORCH_CHECK(count.is_xpu() && count.device() == q.device() &&
                    count.scalar_type() == at::kInt && count.is_contiguous() &&
                    count.dim() == 3 && count.size(0) == 1 &&
                    count.size(1) == heads && count.size(2) == q_blocks,
                op, ": count must be contiguous int32 [1, H, ", q_blocks,
                "] on Q's device");
    deepklox::block_sparse::SparseKVParams sparse;
    sparse.index = index.data_ptr<int>();
    sparse.count = count.data_ptr<int>();
    sparse.max_blocks = int(index.size(3));
    sparse.num_q_blocks = int(q_blocks);
    sparse.tile_shift = tile_shift;
    hybrid_forward_d<Cfg, true>(q, k, v, o, nhd, hmt, sequence, lse_ptr, -1,
                               /*head_map=*/nullptr, /*num_main_heads=*/-1,
                               /*lse_heads=*/-1, sparse);
  });
}


// Phase 2 of the quant/compute split for the hybrid engine; see
// sageattn_v3_pure_attend_fwd for why the merge entry is not reused.
void sageattn_v3_hybrid_attend_fwd(
    const at::Tensor& q_quant, const at::Tensor& q_scale,
    const at::Tensor& k_quant, const at::Tensor& k_scale,
    const at::Tensor& v_quant, const at::Tensor& v_scale, at::Tensor& o,
    bool nhd, const at::Tensor& lse, int64_t kv_seq_len) {
  char const* op = "sageattn_v3_hybrid_attend";
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.dim() == 4 && o.size(0) == 1,
              op, ": out must be packed contiguous BF16 [1,H,Sq,D] (HND) or "
              "[1,Sq,H,D] (NHD) on XPU");
  // hybrid_heads_sequence() narrows both extents to int, which would make the
  // `heads <= INT_MAX` check below tautological and let an extent that wraps to
  // a positive value through. Bound the original int64 sizes first, as
  // check_hybrid_inputs does for the fused entry.
  int64_t const raw_heads = nhd ? o.size(2) : o.size(1);
  int64_t const raw_sequence = nhd ? o.size(1) : o.size(2);
  TORCH_CHECK(raw_heads > 0 && raw_heads <= std::numeric_limits<int>::max(),
              op, ": H=", raw_heads,
              " must be positive and fit a 32-bit index");
  TORCH_CHECK(raw_sequence > 0 &&
                  raw_sequence <= std::numeric_limits<int>::max() -
                                      (kSequenceAlignment - 1),
              op, ": Sq=", raw_sequence,
              " must be positive and fit a 32-bit padded index");
  auto const [heads, sequence] = hybrid_heads_sequence(o, nhd);
  TORCH_CHECK(kv_seq_len == -1 ||
                  (kv_seq_len > 0 &&
                   kv_seq_len <= std::numeric_limits<int>::max() -
                                     (kSequenceAlignment - 1)),
              op, ": kv_seq_len must be positive (or -1 for Sq)");
  int const sequence_kv = kv_seq_len == -1 ? sequence : int(kv_seq_len);
  // `heads`/`sequence` are already bounded above; the padded-extent guard is
  // applied per head-dim config below, where kMaxPaddedSequence is known.
  TORCH_CHECK(heads > 0 && sequence > 0,
              op, ": H and Sq must be positive");
  // This entry binds directly, so the Python wrapper's checks do not apply.
  // The FMHA lanes are Xe3P-only; reject anything else before allocating.
  TORCH_CHECK(is_xe3p_arch(o.get_device()), op,
              ": requires an Xe3P (CRI) device");

  float* lse_ptr = checked_lse_ptr(lse, o.device(), heads, sequence, op);
  c10::DeviceGuard device_guard(o.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(o.get_device()).queue();
  auto const byte_options = o.options().dtype(at::kByte);
  int const device_id = o.get_device();
  // checked_prep is templated on the head-dim config, so the preparation has to
  // happen inside the same dispatch as the launch. Using the SHAPE-DEPENDENT
  // selector (not `dispatch_head_dim`) is what makes this entry launch the same
  // FMHA kernel the fused entry does: at D=128 with Sq <= 9472 the fused path
  // runs Q256/SG16, and hardcoding Q512/SG32 here silently bypassed that tuning.
  dispatch_hybrid_config(o.size(3), sequence, op, [&](auto cfg) {
    using Cfg = decltype(cfg);
    // The quantizer rounds S up to a 64-row tile before writing, and the FMHA
    // head stride is int32 padded_S * D. Check both padded extents, as the
    // fused and prequantized paths already do.
    check_padded_sequence<Cfg>(sequence, op);
    check_padded_sequence<Cfg>(sequence_kv, op);
    HybridPrep prep = checked_prep<Cfg>(
        q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, o.device(), heads,
        sequence, sequence_kv, op);
    hybrid_attend<Cfg>(prep, queue, o, heads, sequence, kv_seq_len, nhd,
                       device_id, byte_options, lse_ptr);
  });
}

}  // namespace FLASH_NAMESPACE


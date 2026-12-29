/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V3 pure-MXFP4 (E2M1 QK + E2M1 PV) bridge for DeepKloX.
 * BF16 HND [B,H,S,D] or NHD [B,S,H,D] in (B=1, MHA, D=128, non-causal,
 * independent positive Q and K/V lengths), BF16 output of Q's shape. This TU owns the
 * torch-side pipeline: MX quantization with the 64-row pad folded in, the pure
 * FMHA (online-P fused softmax with the dequantized-P XMX denominator), FP32
 * staged output, and the BF16 crop.
 *
 * Numerics are intentionally target-specific: the probability denominator is
 * the BDPAS sum of the SAME dequantized E2M1 probabilities the PV atoms
 * multiply (native-denominator scheme), not the FP32 pre-quantization sum, so
 * output is not bitwise-equal to sageattn_v3_hybrid or the FP32 baseline.
 **************************************************************************************************/
#include "sageattn_v3_pure_common.hpp"
#include "../hmt/sageattn_hmt_launch.hpp"

namespace FLASH_NAMESPACE {
namespace {

using namespace sage_v3_pure;
constexpr int kQ256MaxSequence = 351168;
// KV length from which the dense BF16-score path runs the long-KV kernels (K / V stored as load register images, a
// fixed-max first K pass): below it their setup and the K quantizer's scattered stores cost more than the K loop
// gains. The rule uses the score mode and the KV length only, so prequantized operands need no layout tag.
constexpr int kLongKVMinSequence = 512;

constexpr int64_t kMaxPaddedSequenceForIntHeadStride =
    std::numeric_limits<int>::max() / kHeadDim;

int64_t round_up_sequence64(int sequence) {
  return ((int64_t(sequence) + kSequenceAlignment - 1) / kSequenceAlignment) *
         kSequenceAlignment;
}

bool padded_sequence_head_stride_fits_int(int sequence) {
  return round_up_sequence64(sequence) <= kMaxPaddedSequenceForIntHeadStride;
}

// The long-KV fixed-max pass runs two panels per trip where the K loop is bound by the softmax instruction stream
// and not by the XMX (CRI SKU1, is_cri_sku1()); same results as the one-panel steps. DEEPKLOX_SAGE_V3_PAIR=1 / =0
// forces it on / off on any device. From 1024 keys only: below, the pass is a few trips long and the prefetch
// lead and the last trip cost what the pairing saves.
constexpr int kPairPassMinSequence = 1024;
inline bool pair_pass_enabled(sycl::queue& queue, int sequence_kv) {
  if (sequence_kv < kPairPassMinSequence) return false;
  if (char const* v = std::getenv("DEEPKLOX_SAGE_V3_PAIR")) {
    if (std::strcmp(v, "1") == 0) return true;
    if (std::strcmp(v, "0") == 0) return false;
  }
  return is_cri_sku1(queue);
}

template <class Codec = deepklox::sageattn::mxquant::HmtMxFp4Codec>
struct PureLongKvHmtEpilogue {
  uint8_t* k_payload;

  auto for_long_pair() const {
    return PureLongKvHmtEpilogue<typename Codec::LongPair>{k_payload};
  }

  CUTLASS_DEVICE void store(float const (&values)[32], uint8_t* payload,
                            uint8_t* scales, int64_t head, int64_t row,
                            int channel, int64_t padded, int dimension,
                            int64_t sequence) const {
    if (payload != k_payload) {
      deepklox::sageattn::hmt::PackedMxEpilogue<Codec>::store(
          values, payload, scales, head, row, channel, padded, dimension, sequence);
      return;
    }
    alignas(16) uint32_t packed[4];
    Codec::encode(values, reinterpret_cast<uint8_t*>(packed),
                  scales + (head * (dimension / 32) + channel / 32) * padded + row);
    uint8_t* group = payload + (head * padded * dimension + (row & ~int64_t(15)) * dimension) / 2 +
                     (row & 15) * 4;
    CUTLASS_PRAGMA_UNROLL
    for (int w = 0; w < 4; ++w) {
      *reinterpret_cast<uint32_t*>(group + (channel / 32 * 4 + w) * (dimension / 2)) =
          packed[w];
    }
  }
};

// The quantizers read four contiguous head_dim elements per 64-bit access for
// Q/K (and 16-bit access for V), so the head_dim pitch must be 1 and every
// row start must be 8-byte aligned: the storage base pointer on an 8-byte
// boundary, and each pitch with a size greater than 1 a multiple of four BF16
// elements. Canonical HND, canonical NHD and sliced QKV-projection views all
// satisfy this; a view with an odd-element base offset or a 4-byte row pitch
// does not and is rejected instead of performing misaligned device loads. The
// prep/crop kernels use 64-bit source offsets; large rectangular BSA tensors
// can exceed INT_MAX elements even when each sequence length fits in int.
bool validate_pure(const at::Tensor& tensor, char const* name) {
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
  return true;
}

// (heads, sequence) of a [1,H,S,D] (HND) or [1,S,H,D] (NHD) tensor.
std::pair<int, int> pure_heads_sequence(at::Tensor const& tensor, bool nhd) {
  return nhd ? std::pair<int, int>{int(tensor.size(2)), int(tensor.size(1))}
             : std::pair<int, int>{int(tensor.size(1)), int(tensor.size(2))};
}

// Element pitches of a rank-4 QKV input in (sequence, head_dim, head) mode
// order, read straight off the tensor (same zero-copy NHD reasoning as
// v3_hybrid's logical_source_strides).
sycl_pure::PureSourceStrides pure_source_strides(at::Tensor const& tensor,
                                                 bool nhd) {
  return sycl_pure::PureSourceStrides{
      int64_t(nhd ? tensor.stride(1) : tensor.stride(2)),
      int64_t(tensor.stride(3)),
      int64_t(nhd ? tensor.stride(2) : tensor.stride(1))};
}

// The V quantizer walks the transposed mode order (head_dim, sequence, head).
sycl_pure::PureSourceStrides pure_transposed_strides(
    sycl_pure::PureSourceStrides seq_first) {
  return sycl_pure::PureSourceStrides{seq_first.s1, seq_first.s0, seq_first.s2};
}

// Vector types for the crop epilogue: one work item converts 8 head_dim
// elements, i.e. one 32 B FP32 load and one 16 B BF16 store. Both layouts keep
// head_dim contiguous and kHeadDim (128) is a multiple of 8, so a vector never
// crosses a row and every access stays naturally aligned.
struct alignas(32) PureF8 {
  float v[8];
};
struct alignas(16) PureB8 {
  uint16_t v[8];
};
constexpr int kCropVec = 8;

// Phase 1: MX quantization of Q/K/V. Non-64-aligned sequence lengths are
// padded by the quantizers themselves, which read the logical BF16 tensors
// and write the pad tail's code+scale pairs, so no BF16 padding buffer or pad
// kernel exists. V is written directly in the PV BDPAS prepacked layout.
// LongKV: K and V are stored for the long-KV kernels (pure_prep_kv selects).
template <int QueryTile, bool BF16S, bool LongKV = false>
PurePrep pure_prep(const at::Tensor& q, const at::Tensor& k,
                   const at::Tensor& v, sycl::queue& queue,
                   int heads, int sequence_q, int sequence_kv, bool nhd,
                   int const* head_map = nullptr, bool hmt = false) {
  PurePrep prep;
  int const padded_sequence_q = cutlass::round_up(sequence_q, kSequenceAlignment);
  int const padded_sequence_kv = cutlass::round_up(sequence_kv, kSequenceAlignment);
  prep.padded_sequence_q = padded_sequence_q;
  prep.padded_sequence_kv = padded_sequence_kv;
  auto const byte_options = q.options().dtype(at::kByte);
  int64_t const q_elements = int64_t(heads) * padded_sequence_q * kHeadDim;
  int64_t const kv_elements = int64_t(heads) * padded_sequence_kv * kHeadDim;

  using Types = PureTypes<QueryTile, BF16S>;
  using StrideQ = typename Types::StrideQ;
  using StrideK = typename Types::StrideK;
  using StrideV = typename Types::StrideV;
  using StrideScaleQ = typename Types::StrideScaleQ;
  using StrideScaleK = typename Types::StrideScaleK;
  using StrideScaleV = typename Types::StrideScaleV;
  using ElementQ = typename Types::ElementQ;
  using ElementScale = typename Types::ElementScale;

  auto shape_q = make_shape(padded_sequence_q, kHeadDim, heads, 1);
  auto shape_k = make_shape(padded_sequence_kv, kHeadDim, heads, 1);
  auto shape_v = make_shape(kHeadDim, padded_sequence_kv, heads, 1);
  auto stride_q = pure_packed_stride(StrideQ{}, shape_q);
  auto stride_k = pure_packed_stride(StrideK{}, shape_k);
  auto stride_v = pure_packed_stride(StrideV{}, shape_v);
  auto shape_scale_q =
    make_shape(padded_sequence_q, kHeadDim / kGroupSize, heads, 1);
  auto shape_scale_k =
    make_shape(padded_sequence_kv, kHeadDim / kGroupSize, heads, 1);
  auto shape_scale_v =
    make_shape(kHeadDim, padded_sequence_kv / kGroupSize, heads, 1);
  auto stride_scale_q = pure_packed_stride(StrideScaleQ{}, shape_scale_q);
  auto stride_scale_k = pure_packed_stride(StrideScaleK{}, shape_scale_k);
  auto stride_scale_v = pure_packed_stride(StrideScaleV{}, shape_scale_v);

  // The quantizers read the caller's tensors in place, so these are the
  // inputs themselves: no BF16 buffer is ever padded.
  auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
  auto* k_src = reinterpret_cast<bfloat16_t const*>(k.data_ptr());
  auto* v_src = reinterpret_cast<bfloat16_t const*>(v.data_ptr());

  prep.q_quant = at::empty({q_elements / 2}, byte_options);
  prep.k_quant = at::empty({kv_elements / 2}, byte_options);
  prep.v_quant = at::empty({kv_elements / 2}, byte_options);
  prep.q_scale = at::empty({int64_t(size(shape_scale_q))}, byte_options);
  prep.k_scale = at::empty({int64_t(size(shape_scale_k))}, byte_options);
  prep.v_scale = at::empty({int64_t(size(shape_scale_v))}, byte_options);

  sycl_pure::PureSourceStrides const q_read = pure_source_strides(q, nhd);
  sycl_pure::PureSourceStrides const k_read = pure_source_strides(k, nhd);
  sycl_pure::PureSourceStrides const v_read =
      pure_transposed_strides(pure_source_strides(v, nhd));
  // Q and K go through ONE merged launch: the functor carries both pointer
  // sets and the slowest grid axis selects the operand. The two operands
  // have independent padded head strides and source pitches.
  bool const use_hmt = hmt && (kHeadDim == 128) && (q.size(3) == 128);
  if (use_hmt && deepklox::sageattn::hmt::gemm_enabled()) {
    namespace common_hmt = deepklox::sageattn::hmt;
    auto matrix = common_hmt::make_matrix<bfloat16_t>(q, queue);
    using Epilogue = std::conditional_t<
        LongKV, PureLongKvHmtEpilogue<>,
        common_hmt::PackedMxEpilogue<deepklox::sageattn::mxquant::HmtMxFp4Codec>>;
    Epilogue epilogue{};
    if constexpr (LongKV) epilogue.k_payload = prep.k_quant.data_ptr<uint8_t>();
    common_hmt::launch_pair<Epilogue>(
        queue, q_src, k_src, matrix, prep.q_quant.data_ptr<uint8_t>(),
        prep.q_scale.data_ptr<uint8_t>(), prep.k_quant.data_ptr<uint8_t>(),
        prep.k_scale.data_ptr<uint8_t>(), sequence_q, sequence_kv,
        padded_sequence_q, padded_sequence_kv, heads, heads,
        q_read.s0, q_read.s2, k_read.s0, k_read.s2, head_map,
        q.size(nhd ? 2 : 1), k.size(nhd ? 2 : 1), epilogue);
  } else if (use_hmt) {
    if (padded_sequence_q == padded_sequence_kv) {
      sycl_pure::quantize_pure_mx_qk_pair_from_bf16_device<kHeadDim, LongKV>(
          queue,
          reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
          reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
          q_src, k_src,
          make_layout(shape_q, stride_q),
          reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
          reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
          make_layout(shape_scale_q, stride_scale_q),
          q_read, k_read,
          sequence_q, sequence_kv, head_map);
    } else {
      sycl_pure::quantize_pure_mx_qk_from_bf16_device(
          queue,
          reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
          q_src, make_layout(shape_q, stride_q),
          reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
          make_layout(shape_scale_q, stride_scale_q), q_read, sequence_q, head_map);
      sycl_pure::quantize_pure_mx_qk_from_bf16_device<LongKV>(
          queue,
          reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
          k_src, make_layout(shape_k, stride_k),
          reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
          make_layout(shape_scale_k, stride_scale_k), k_read, sequence_kv, head_map);
    }
  } else {
    sycl_pure::quantize_e2m1_from_bf16_device<LongKV>(
        queue,
        reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()), q_src,
        reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
        reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()), k_src,
        reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
        make_layout(shape_q, stride_q), make_layout(shape_k, stride_k),
        make_layout(shape_scale_q, stride_scale_q),
        make_layout(shape_scale_k, stride_scale_k), q_read, k_read,
        sequence_q, sequence_kv, head_map);
  }
  // Prepacked V needs the same TiledCopyV / TiledMMAPV geometry the FMHA
  // mainloop builds its loads from -- the destination slot order IS the PV
  // copy-fragment order.
  {
    auto layout_v = make_layout(shape_v, stride_v);
    auto layout_scale_v = make_layout(shape_scale_v, stride_scale_v);
    sycl_pure::quantize_prepacked_v_e2m1_device<
        ElementQ, decltype(layout_v), ElementScale, decltype(layout_scale_v),
        typename Types::TiledCopyV, typename Types::TiledMMAPV, LongKV>(
        queue,
        reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
        v_src, layout_v,
        reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
        layout_scale_v, v_read, sequence_kv, head_map,
        /*interleave_keys=*/true, /*bf16_scores=*/BF16S);
  }
  return prep;
}

// Prep with the K / V layout of the kernels that will run on it: both sides
// apply the same rule (dense BF16 scores, KV length), so the prepared operands
// carry no layout tag.
template <int QueryTile, bool BF16S, bool SparseKV = false>
PurePrep pure_prep_kv(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, sycl::queue& queue,
                      int heads, int sequence_q, int sequence_kv, bool nhd,
                      int const* head_map, bool hmt) {
  if constexpr (BF16S && !SparseKV) {
    if (sequence_kv >= kLongKVMinSequence) {
      return pure_prep<QueryTile, BF16S, true>(q, k, v, queue, heads, sequence_q,
                                               sequence_kv, nhd, head_map, hmt);
    }
  }
  return pure_prep<QueryTile, BF16S>(q, k, v, queue, heads, sequence_q,
                                     sequence_kv, nhd, head_map, hmt);
}

// Query-tile selection of the prep phase, shared by the forward and the
// quantize-only entry.
template <bool BF16S>
PurePrep pure_prep_sel(const at::Tensor& q, const at::Tensor& k,
                       const at::Tensor& v, sycl::queue& queue, int heads,
                       int sequence_q, int sequence_kv, bool nhd,
                       int const* head_map, bool hmt) {
  return sequence_q <= kQ256MaxSequence
             ? pure_prep_kv<256, BF16S>(q, k, v, queue, heads, sequence_q,
                                        sequence_kv, nhd, head_map, hmt)
             : pure_prep_kv<512, BF16S>(q, k, v, queue, heads, sequence_q,
                                        sequence_kv, nhd, head_map, hmt);
}

// Phase 2: pure-MXFP4 FMHA. Float output (OutputElement = float) uses padded
// HND storage and is followed by the FP32 -> BF16 crop; BF16 output
// (bfloat16_t) writes directly into the caller's NHD tensor through the
// 16-bit epilogue store. The direct store applies the same float -> BF16
// rounding the crop did (the epilogue's static_cast<ElementO> on the same
// fp32 value), so the two paths are bitwise-equal -- enforced by
// tests/test_sageattn_v3.py::test_pure_nhd_matches_hnd_bitwise*. The
//
// Store cache policy: production uses
// lsc_store_block2d.ugm.uc.wb.uc for every CRI O-store (ref asm pc 0x47B0:
// sendgx 0x49007 = store_block2d.ugm.d32.a64 with the .uc.wb.uc modifier),
// while the newer submodule header parameterizes it and the no-modifier
// kDefault was the port's prior behavior (port asm pc 0x48F0: sendgx
// 0x9007). kUC_WB_UC restores the reference policy for the O-write stream.
template <int QueryTile, bool AssumeAlignedK, typename OutputElement = float,
          bool CacheQScale = false, bool BF16S = false, bool SparseKV = false,
          bool LongKV = false, bool PairPass = false>
void pure_attn(const PurePrep& prep, sycl::queue& queue,
               OutputElement* output, int heads, int sequence_q,
               int sequence_kv, int device_id,
               const at::TensorOptions& byte_options,
               float* lse_ptr = nullptr, int const* head_map = nullptr,
               int lse_heads = -1, int o_heads = -1,
               deepklox::block_sparse::SparseKVParams const& sparse = {}) {
  using Types = PureTypes<QueryTile, BF16S>;
  using ElementQ = typename Types::ElementQ;
  using ElementScale = typename Types::ElementScale;
  int const padded_sequence_q = prep.padded_sequence_q;
  int const padded_sequence_kv = prep.padded_sequence_kv;
  using StrideQ = typename Types::StrideQ;
  using StrideK = typename Types::StrideK;
  using StrideV = typename Types::StrideV;
  using StrideO = typename Types::StrideO;
  using StrideScaleQ = typename Types::StrideScaleQ;
  using StrideScaleK = typename Types::StrideScaleK;
  using StrideScaleV = typename Types::StrideScaleV;
  int const output_heads = (o_heads < 0) ? heads : o_heads;
  int const lse_head_count = (lse_heads < 0) ? heads : lse_heads;

  auto shape_q = make_shape(padded_sequence_q, kHeadDim, heads, 1);
  auto shape_k = make_shape(padded_sequence_kv, kHeadDim, heads, 1);
  auto shape_v = make_shape(kHeadDim, padded_sequence_kv, heads, 1);
  auto shape_o = make_shape(padded_sequence_q, kHeadDim, output_heads, 1);
  auto stride_q = pure_packed_stride(StrideQ{}, shape_q);
  auto stride_k = pure_packed_stride(StrideK{}, shape_k);
  auto stride_v = pure_packed_stride(StrideV{}, shape_v);
  auto stride_o = pure_packed_stride(StrideO{}, shape_o);
  if constexpr (sizeof(OutputElement) == 2) {
    // Direct NHD output: rows are H*D apart and each head starts D elements
    // apart (the hybrid bridge's stride trick).
    stride_o = make_stride(int64_t(output_heads) * kHeadDim, _1{}, int64_t(kHeadDim),
                 int64_t(sequence_q) * output_heads * kHeadDim);
  }
  auto shape_scale_q =
      make_shape(padded_sequence_q, kHeadDim / kGroupSize, heads, 1);
  auto shape_scale_k =
      make_shape(padded_sequence_kv, kHeadDim / kGroupSize, heads, 1);
  auto shape_scale_v =
      make_shape(kHeadDim, padded_sequence_kv / kGroupSize, heads, 1);
    auto stride_scale_q = pure_packed_stride(StrideScaleQ{}, shape_scale_q);
    auto stride_scale_k = pure_packed_stride(StrideScaleK{}, shape_scale_k);
    auto stride_scale_v = pure_packed_stride(StrideScaleV{}, shape_scale_v);

  using ProblemShape = typename Types::ProblemShape;

  ProblemShape problem_shape;
  problem_shape.batch = 1;
  problem_shape.num_heads_q = heads;
  problem_shape.num_heads_kv = heads;
  problem_shape.seq_len_qo = sequence_q;
  problem_shape.seq_len_kv = sequence_kv;
  problem_shape.seq_len_kv_cache = 0;
  problem_shape.head_size_qk = kHeadDim;
  problem_shape.head_size_vo = kHeadDim;

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device_id;
  auto const& sycl_device = queue.get_device();
  hw_info.sm_count = int(sycl_device.get_info<
                             sycl::ext::intel::info::device::gpu_slices>() *
                         sycl_device.get_info<
                             sycl::ext::intel::info::device::gpu_subslices_per_slice>());

  ElementScale const one(1);
  using TensorO = decltype(pure_dummy_tensor(OutputElement{}, StrideO{}));
  using CollectiveMainloop = typename Types::template CollectiveMainloopT<
      AssumeAlignedK, CacheQScale, SparseKV, LongKV, PairPass>;
  using DenseEpilogue = cutlass::fmha::collective::PureFwdEpilogue<
      CollectiveMainloop,
      typename Types::ShapeOut,
      TensorO, void,
      cute::XeStoreCachePolicy::kUC_WB_UC>;
  using SparseEpilogue = cutlass::fmha::collective::PureSparseFwdEpilogue<
      CollectiveMainloop,
      typename Types::ShapeOut,
      TensorO, void,
      cute::XeStoreCachePolicy::kUC_WB_UC>;
  using CollectiveEpilogue = std::conditional_t<SparseKV, SparseEpilogue, DenseEpilogue>;
  using FMHAKernel = std::conditional_t<SparseKV,
      cutlass::fmha::kernel::PureSparseXeFMHAFwdKernel<
      ProblemShape,
      CollectiveMainloop,
      CollectiveEpilogue, typename Types::Scheduler>,
      cutlass::fmha::kernel::PureXeFMHAFwdKernel<
      ProblemShape,
      CollectiveMainloop,
      CollectiveEpilogue, typename Types::Scheduler>>;

  using Mainloop = typename FMHAKernel::CollectiveMainloop;
  typename Mainloop::Arguments mainloop_args{
      1.0f / sycl::sqrt(float(kHeadDim)), nullptr, 0, nullptr};
  if constexpr (SparseKV) mainloop_args.sparse = sparse;

  typename FMHAKernel::Arguments arguments{
      {problem_shape,
       reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
       stride_q,
       reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
       stride_k,
       reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
       stride_v,
       output,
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
      {lse_ptr, sequence_q, lse_head_count},
      hw_info};

  TORCH_CHECK(FMHAKernel::can_implement(arguments),
              "sageattn_v3: kernel cannot implement Sq=", sequence_q,
              ", Skv=", sequence_kv,
              ", H=", heads, ", D=", kHeadDim);
  size_t const workspace_size = FMHAKernel::get_workspace_size(arguments);
  at::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    workspace = at::empty({int64_t(workspace_size)}, byte_options);
    workspace_ptr = workspace.data_ptr();
  }
  auto const status = FMHAKernel::initialize_workspace(arguments, workspace_ptr);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "sageattn_v3: failed to initialize the kernel workspace");
  auto params = FMHAKernel::to_underlying_arguments(arguments, workspace_ptr);
  sycl_pure::launch_fmha<FMHAKernel>(queue, params);
}

// Cached-Q-scale landing gate: that mainloop build deterministically
// wedges the NHD(bf16-out) instantiation's LSE-store epilogue schedule on
// Xe3P (xe Timedout -> ccs reset).
// Dispatch on the runtime LSE flag: no-LSE (serving) calls run the cacheQ
// instantiation; return_lse calls run the classic Q-scale path unchanged.
template <int QueryTile, bool AssumeAlignedK, typename OutputElement, bool BF16S,
          bool SparseKV = false>
void pure_attn_sel(const PurePrep& prep, sycl::queue& queue,
                   OutputElement* output, int heads, int sequence_q,
                   int sequence_kv,
                   int device_id, const at::TensorOptions& byte_options,
                   float* lse_ptr, int const* head_map = nullptr,
                   int lse_heads = -1, int o_heads = -1,
                   deepklox::block_sparse::SparseKVParams const& sparse = {}) {
  if constexpr (BF16S && !SparseKV) {
    if (sequence_kv >= kLongKVMinSequence) {
      if (lse_ptr == nullptr && pair_pass_enabled(queue, sequence_kv)) {
        pure_attn<QueryTile, AssumeAlignedK, OutputElement, true, BF16S, false, true, true>(
            prep, queue, output, heads, sequence_q, sequence_kv, device_id,
            byte_options, lse_ptr, head_map, lse_heads, o_heads);
      } else if (lse_ptr == nullptr) {
        pure_attn<QueryTile, AssumeAlignedK, OutputElement, true, BF16S, false, true>(
            prep, queue, output, heads, sequence_q, sequence_kv, device_id,
            byte_options, lse_ptr, head_map, lse_heads, o_heads);
      } else if (pair_pass_enabled(queue, sequence_kv)) {
        pure_attn<QueryTile, AssumeAlignedK, OutputElement, false, BF16S, false, true, true>(
            prep, queue, output, heads, sequence_q, sequence_kv, device_id,
            byte_options, lse_ptr, head_map, lse_heads, o_heads);
      } else {
        pure_attn<QueryTile, AssumeAlignedK, OutputElement, false, BF16S, false, true>(
            prep, queue, output, heads, sequence_q, sequence_kv, device_id,
            byte_options, lse_ptr, head_map, lse_heads, o_heads);
      }
      return;
    }
  }
  if (lse_ptr == nullptr) {
    pure_attn<QueryTile, AssumeAlignedK, OutputElement, true, BF16S, SparseKV>(
        prep, queue, output, heads, sequence_q, sequence_kv, device_id,
        byte_options, lse_ptr, head_map, lse_heads, o_heads, sparse);
  } else {
    pure_attn<QueryTile, AssumeAlignedK, OutputElement, false, BF16S, SparseKV>(
        prep, queue, output, heads, sequence_q, sequence_kv, device_id,
        byte_options, lse_ptr, head_map, lse_heads, o_heads, sparse);
  }
}

// Phase 3: FP32 -> BF16 crop (HND; no-op length pass -- the padded rows are
// dropped, and the FMHA already masked pad-K columns out of both the
// numerator and the dequantized-P denominator). This pass is also the
// output layout adapter: it is the only place the caller's NHD ordering
// shows up, which keeps every FMHA store message HND-ordered. Templated on
// BF16S only because the kernel name tag carries it; the body itself does not
// depend on the score precision.
template <bool BF16S>
void pure_crop_output(sycl::queue& queue, float const* output_src,
                      at::Tensor& o, int heads, int out_heads, int sequence,
                      int padded_sequence, bool nhd, int const* head_map) {
  int64_t const logical_head_elements = int64_t(sequence) * kHeadDim;
  int64_t const padded_head_elements = int64_t(padded_sequence) * kHeadDim;
  auto* output_dst = reinterpret_cast<bfloat16_t*>(o.data_ptr());
  int64_t const nhd_row_pitch = int64_t(heads) * kHeadDim;
  static_assert(kHeadDim % kCropVec == 0, "crop vector must not span rows");
  int64_t const vectors_per_row = kHeadDim / kCropVec;
  size_t const crop_items = size_t(sequence) * vectors_per_row;
  struct CropKernel {
    int const* head_map;
    int64_t vectors_per_row;
    int64_t padded_head_elements;
    bool nhd;
    int64_t nhd_row_pitch;
    int64_t logical_head_elements;
    float const* output_src;
    bfloat16_t* output_dst;
    size_t crop_items;
    void operator()(sycl::nd_item<2> item) const {
        if (item.get_global_id(1) >= crop_items) return;
        sycl::id<2> const id = item.get_global_id();
        int64_t const slot = id[0];
        int64_t const head = head_map ? head_map[slot] : slot;
        int64_t const vector_index = id[1];
        int64_t const n = vector_index / vectors_per_row;
        int64_t const d = (vector_index % vectors_per_row) * kCropVec;
        int64_t const src_index = head * padded_head_elements + n * kHeadDim + d;
        int64_t const dst_index =
            nhd ? n * nhd_row_pitch + head * kHeadDim + d
                : head * logical_head_elements + n * kHeadDim + d;
        auto const* src8 = reinterpret_cast<PureF8 const*>(output_src);
        auto* dst8 = reinterpret_cast<PureB8*>(output_dst);
        PureF8 const values = src8[src_index / kCropVec];
        PureB8 converted;
        CUTE_UNROLL
        for (int i = 0; i < kCropVec; ++i) {
          converted.v[i] = bfloat16_t(values.v[i]).storage;
        }
        dst8[dst_index / kCropVec] = converted;
    }
  };
  deepklox::nd_launch<sycl_pure::CropOutputKernel<int(BF16S)>>(
      queue,
      sycl::range<2>(size_t(out_heads), (crop_items + 255) / 256 * 256),
      sycl::range<2>(1, 256),
      CropKernel{head_map, vectors_per_row, padded_head_elements, nhd,
                 nhd_row_pitch, logical_head_elements, output_src, output_dst,
                 crop_items});
}

// Full pipeline: prep + FMHA (direct BF16 for NHD, FP32 + crop for HND).
// The LSE store is independent of the output path: both branches emit it from
// the same epilogue state (rA_max + log2(rA_sum)). A block-sparse call always
// runs the Q256 tile its metadata rows are sized for, so it never instantiates
// the Q512 mainloop (which has no sparse counterpart).
template <bool BF16S, bool SparseKV = false>
void pure_attend_prepped(const PurePrep& prep, sycl::queue& queue,
                         at::Tensor& o, const at::TensorOptions& src_options,
                         bool nhd, int heads, int n_out_heads, int sequence_q,
                         int sequence_kv, int device_id, float* lse_ptr,
                         int const* head_map, int lse_heads,
                         deepklox::block_sparse::SparseKVParams const& sparse) {
  auto const float_options = src_options.dtype(at::kFloat);
  bool const use_q256 = SparseKV || sequence_q <= kQ256MaxSequence;
  // The aligned instantiation compiles the remainder-panel score mask out and
  // keeps the shipped aligned code path bit-identical; the unaligned instantiation
  // adds the coordinate mask for the padded final K panel. Selected on the
  // logical K/V sequence, exactly as v3_hybrid does.
  bool const aligned = (sequence_kv % kSequenceAlignment == 0);
  if (nhd) {
    // Direct NHD output through the 16-bit epilogue: no FP32 staging buffer,
    // no crop pass. Bitwise-equal to the staging+crop path (same fp32 value,
    // same RTNE rounding; enforced by the NHD/HND bitwise tests). The block-2D
    // O-store is bounded by the logical seq_len_qo, so pad rows are never
    // written even for unaligned NHD.
    auto* output = reinterpret_cast<bfloat16_t*>(o.data_ptr());
    if (aligned) {
      if (use_q256) {
        pure_attn_sel<256, true, bfloat16_t, BF16S, SparseKV>(
            prep, queue, output, n_out_heads, sequence_q, sequence_kv, device_id,
            src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads,
            sparse);
      } else if constexpr (!SparseKV) {
        pure_attn_sel<512, true, bfloat16_t, BF16S>(
            prep, queue, output, n_out_heads, sequence_q, sequence_kv, device_id,
            src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads);
      }
    } else {
      if (use_q256) {
        pure_attn_sel<256, false, bfloat16_t, BF16S, SparseKV>(
            prep, queue, output, n_out_heads, sequence_q, sequence_kv, device_id,
            src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads,
            sparse);
      } else if constexpr (!SparseKV) {
        pure_attn_sel<512, false, bfloat16_t, BF16S>(
            prep, queue, output, n_out_heads, sequence_q, sequence_kv, device_id,
            src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads);
      }
    }
    return;
  }
  int const padded_sequence = prep.padded_sequence_q;

  at::Tensor output_padded =
      at::empty({1, heads, padded_sequence, kHeadDim}, float_options);
  float* output_padded_ptr = output_padded.data_ptr<float>();
  if (aligned) {
    if (use_q256) {
      pure_attn_sel<256, true, float, BF16S, SparseKV>(
          prep, queue, output_padded_ptr, n_out_heads, sequence_q, sequence_kv,
          device_id,
          src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads,
          sparse);
    } else if constexpr (!SparseKV) {
      pure_attn_sel<512, true, float, BF16S>(
          prep, queue, output_padded_ptr, n_out_heads, sequence_q, sequence_kv,
          device_id,
          src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads);
    }
  } else {
    if (use_q256) {
      pure_attn_sel<256, false, float, BF16S, SparseKV>(
          prep, queue, output_padded_ptr, n_out_heads, sequence_q, sequence_kv,
          device_id,
          src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads,
          sparse);
    } else if constexpr (!SparseKV) {
      pure_attn_sel<512, false, float, BF16S>(
          prep, queue, output_padded_ptr, n_out_heads, sequence_q, sequence_kv,
          device_id,
          src_options.dtype(at::kByte), lse_ptr, head_map, lse_heads, heads);
    }
  }
  pure_crop_output<BF16S>(queue, output_padded_ptr, o, heads, n_out_heads,
                          sequence_q, padded_sequence, nhd, head_map);
}

// ---------------------------------------------------------------------------
// Transposed-QK dense BF16-score path (sage_v3_tqk_mainloop.hpp). It owns its operand storage (K and V^T panels
// in VNNI order, quantizers in sage_v3_tqk_quant.hpp). The fused sageattn_v3 call, sageattn_v3_quantize and the
// attend / accumulate entries use it from tqk_format on; both halves of a split call derive the format from the
// same host-known values (bf16_scores, K/V length).
// ---------------------------------------------------------------------------
namespace sycl_tqk = ::deepklox::sageattn::pure::tqk;

// Dense calls whose K/V length is at most this run 128-row Q tiles.
constexpr int kTqkQ128MaxSequenceKV = 16384;
// Shortest K/V length that runs this path.
constexpr int kTqkMinSequenceKV = 1024;

// Byte format of the quantized operands (sageattn_v3_quantize, attend, prequant_accumulate): the transposed-QK
// panels for BF16 scores and K/V of at least kTqkMinSequenceKV keys, the other formats otherwise. Both halves of a
// split call must see the same bf16_scores and K/V length.
inline bool tqk_format(bool bf16_scores, int sequence_kv) {
  return bf16_scores && sequence_kv >= kTqkMinSequenceKV;
}

// The row quantizers read Q / K / V with 16-byte loads.
inline bool tqk_source_aligned(at::Tensor const& t) {
  if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 != 0) return false;
  for (int dim = 0; dim < 3; ++dim) {
    if (t.size(dim) > 1 && (t.stride(dim) * 2) % 16 != 0) return false;
  }
  return true;
}

// Host-known conditions of the transposed-QK path: Q/K/V rows the quantizers read with 16-byte loads, and the plain
// entry (no head map, no rotation).
inline bool tqk_eligible(at::Tensor const& q, at::Tensor const& k, at::Tensor const& v, int sequence_q,
                         int sequence_kv, bool nhd, int const* head_map, int heads_out, int lse_heads, bool hmt) {
  if (hmt || head_map != nullptr || heads_out >= 0 || lse_heads >= 0) return false;
  if (sequence_kv < kTqkMinSequenceKV) return false;
  for (at::Tensor const* t : {&q, &k, &v}) {
    if (!tqk_source_aligned(*t)) return false;
  }
  return true;
}

// Quantize Q, K and V into the transposed-QK operand format. Sources that are not 16-byte aligned are copied first.
// hmt: Q and K go through the rotated quantizer into the plain layout and K is repacked into the panels.
// fold (not with hmt): Q is quantized times fold_multiplier (q_quant); prep keeps the Q source for tqk_attn_fold.
PurePrep tqk_prep(const at::Tensor& q_in, const at::Tensor& k_in, const at::Tensor& v_in, sycl::queue& queue,
                  int heads, int sequence_q, int sequence_kv, bool nhd, bool hmt = false, bool fold = false) {
  at::Tensor const q = tqk_source_aligned(q_in) ? q_in : q_in.clone(at::MemoryFormat::Contiguous);
  at::Tensor const k = tqk_source_aligned(k_in) ? k_in : k_in.clone(at::MemoryFormat::Contiguous);
  at::Tensor const v = tqk_source_aligned(v_in) ? v_in : v_in.clone(at::MemoryFormat::Contiguous);
  using Types = PureTypes<256, true>;
  using ElementQ = typename Types::ElementQ;
  using ElementScale = typename Types::ElementScale;
  PurePrep prep;
  int const padded_sequence_q = cutlass::round_up(sequence_q, kSequenceAlignment);
  int const padded_sequence_kv = cutlass::round_up(sequence_kv, kSequenceAlignment);
  prep.padded_sequence_q = padded_sequence_q;
  prep.padded_sequence_kv = padded_sequence_kv;
  auto const byte_options = q.options().dtype(at::kByte);
  int64_t const q_elements = int64_t(heads) * padded_sequence_q * kHeadDim;
  int64_t const kv_elements = int64_t(heads) * padded_sequence_kv * kHeadDim;
  int64_t const q_scale_bytes = int64_t(heads) * padded_sequence_q * (kHeadDim / kGroupSize);
  int64_t const kv_scale_bytes = int64_t(heads) * padded_sequence_kv * (kHeadDim / kGroupSize);
  prep.q_quant = at::empty({q_elements / 2}, byte_options);
  prep.k_quant = at::empty({kv_elements / 2}, byte_options);
  prep.v_quant = at::empty({kv_elements / 2}, byte_options);
  prep.q_scale = at::empty({q_scale_bytes}, byte_options);
  if (fold) {
    prep.q_source = q;
    prep.q_source_strides = pure_source_strides(q, nhd);
    prep.k_source = k;
    prep.k_source_strides = pure_source_strides(k, nhd);
    prep.q_plain = at::empty({q_elements / 2}, byte_options);
    prep.q_plain_scale = at::empty({q_scale_bytes}, byte_options);
    prep.fold_k_n2 = at::empty({int64_t(heads) * (padded_sequence_kv / 16)}, q.options().dtype(at::kFloat));
    prep.fold_q_n2 = at::empty({int64_t(heads) * (padded_sequence_q / 16)}, q.options().dtype(at::kFloat));
  }
  prep.k_scale = at::empty({kv_scale_bytes}, byte_options);
  prep.v_scale = at::empty({kv_scale_bytes}, byte_options);

  auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
  auto* k_src = reinterpret_cast<bfloat16_t const*>(k.data_ptr());
  auto* v_src = reinterpret_cast<bfloat16_t const*>(v.data_ptr());
  sycl_pure::PureSourceStrides const q_read = pure_source_strides(q, nhd);
  sycl_pure::PureSourceStrides const k_read = pure_source_strides(k, nhd);
  sycl_pure::PureSourceStrides const v_read = pure_transposed_strides(pure_source_strides(v, nhd));
  auto* q_quant = reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>());
  auto* k_quant = reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>());
  auto* v_quant = reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>());
  auto* q_scale = reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>());
  auto* k_scale = reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>());
  auto* v_scale = reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>());
  constexpr int kScaleGroups = kHeadDim / kGroupSize;
  if (hmt) {
    // Q: plain layout, as in the other formats. K: plain layout in a temporary, then panels.
    at::Tensor k_plain = at::empty({kv_elements / 2}, byte_options);
    at::Tensor k_scale_plain = at::empty({kv_scale_bytes}, byte_options);
    auto* k_plain_quant = reinterpret_cast<ElementQ*>(k_plain.data_ptr<uint8_t>());
    auto* k_plain_scale = reinterpret_cast<ElementScale*>(k_scale_plain.data_ptr<uint8_t>());
    auto shape_q = make_shape(padded_sequence_q, kHeadDim, heads, 1);
    auto shape_k = make_shape(padded_sequence_kv, kHeadDim, heads, 1);
    auto shape_scale_q = make_shape(padded_sequence_q, kScaleGroups, heads, 1);
    auto shape_scale_k = make_shape(padded_sequence_kv, kScaleGroups, heads, 1);
    auto layout_q = make_layout(shape_q, pure_packed_stride(typename Types::StrideQ{}, shape_q));
    auto layout_k = make_layout(shape_k, pure_packed_stride(typename Types::StrideK{}, shape_k));
    auto layout_scale_q = make_layout(shape_scale_q, pure_packed_stride(typename Types::StrideScaleQ{}, shape_scale_q));
    auto layout_scale_k = make_layout(shape_scale_k, pure_packed_stride(typename Types::StrideScaleK{}, shape_scale_k));
    if (padded_sequence_q == padded_sequence_kv) {
      sycl_pure::quantize_pure_mx_qk_pair_from_bf16_device<kHeadDim, false>(
          queue, q_quant, k_plain_quant, q_src, k_src, layout_q, q_scale, k_plain_scale, layout_scale_q, q_read,
          k_read, sequence_q, sequence_kv, nullptr);
    } else {
      sycl_pure::quantize_pure_mx_qk_from_bf16_device(queue, q_quant, q_src, layout_q, q_scale, layout_scale_q,
                                                      q_read, sequence_q, nullptr);
      sycl_pure::quantize_pure_mx_qk_from_bf16_device<false>(queue, k_plain_quant, k_src, layout_k,
                                                             k_plain_scale, layout_scale_k, k_read, sequence_kv,
                                                             nullptr);
    }
    sycl_tqk::repack_k(queue, k_quant, k_scale, static_cast<ElementQ const*>(k_plain_quant),
                       static_cast<ElementScale const*>(k_plain_scale), padded_sequence_kv, heads,
                       int64_t(padded_sequence_kv) * kHeadDim, int64_t(padded_sequence_kv) * kScaleGroups,
                       padded_sequence_kv);
  } else {
    sycl_tqk::quantize_qk_rows(
        queue, q_quant, q_src, q_scale, k_quant, k_src, k_scale, padded_sequence_q, padded_sequence_kv, heads,
        int64_t(padded_sequence_q) * kHeadDim, int64_t(padded_sequence_kv) * kHeadDim, 1, padded_sequence_q,
        int64_t(padded_sequence_q) * kScaleGroups, int64_t(padded_sequence_kv) * kScaleGroups, q_read, k_read,
        sequence_q, sequence_kv, fold ? sage_v3_online_p_mxfp4::tqk::fold_multiplier(tqk_qk_scale()) : 0.f,
        fold ? prep.fold_k_n2.data_ptr<float>() : nullptr, fold ? prep.fold_q_n2.data_ptr<float>() : nullptr);
  }
  sycl_tqk::quantize_vt(queue, v_quant, v_src, v_scale, v_read, sequence_kv, padded_sequence_kv, heads,
                        int64_t(padded_sequence_kv) * kHeadDim, int64_t(padded_sequence_kv) * kScaleGroups);
  return prep;
}

// AllowQ128: 128-row tiles for K/V up to kTqkQ128MaxSequenceKV (not for the FP32 ring blocks, where 256-row tiles are
// faster). Fold: operands from tqk_prep with fold, run as FoldPass 1 then 2 with 256-row tiles (see tqk_fold).
template <bool AssumeAlignedK, typename OutputElement, bool AllowQ128 = true, bool Fold = false>
void tqk_attn_sel(const PurePrep& prep, sycl::queue& queue, OutputElement* output, int heads, int sequence_q,
                  int sequence_kv, int device_id, float* lse_ptr) {
  if constexpr (Fold) {
    tqk_attn_fold<AssumeAlignedK, OutputElement>(prep, queue, output, heads, sequence_q, sequence_kv, device_id,
                                                 lse_ptr);
  } else if (sequence_q > kQ256MaxSequence) {
    tqk_attn<512, AssumeAlignedK, OutputElement>(prep, queue, output, heads, sequence_q, sequence_kv, device_id, lse_ptr);
  } else if (AllowQ128 && sequence_kv <= kTqkQ128MaxSequenceKV) {
    tqk_attn<128, AssumeAlignedK, OutputElement>(prep, queue, output, heads, sequence_q, sequence_kv, device_id, lse_ptr);
  } else {
    tqk_attn<256, AssumeAlignedK, OutputElement>(prep, queue, output, heads, sequence_q, sequence_kv, device_id, lse_ptr);
  }
}

// The fused call runs the folded kernel (Q quantized with the score scale folded in) where tqk_attn_sel picks
// 256-row tiles.
inline bool tqk_fold(int sequence_q, int sequence_kv) {
  return sequence_q <= kQ256MaxSequence && sequence_kv > kTqkQ128MaxSequenceKV;
}

// Attention over operands in the transposed-QK format into `o` (BF16): NHD is stored by the kernel itself, HND
// goes through FP32 staging and the crop. lse_ptr may be null.
template <bool Fold = false>
void tqk_attend(const PurePrep& prep, sycl::queue& queue, at::Tensor& o, bool nhd, int heads, int sequence_q,
                int sequence_kv, int device_id, float* lse_ptr) {
  bool const aligned = (sequence_kv % kSequenceAlignment == 0);
  if (nhd) {
    auto* output = reinterpret_cast<bfloat16_t*>(o.data_ptr());
    if (aligned)
      tqk_attn_sel<true, bfloat16_t, true, Fold>(prep, queue, output, heads, sequence_q, sequence_kv, device_id,
                                                 lse_ptr);
    else
      tqk_attn_sel<false, bfloat16_t, true, Fold>(prep, queue, output, heads, sequence_q, sequence_kv, device_id,
                                                  lse_ptr);
    return;
  }
  at::Tensor output_padded = at::empty({1, heads, prep.padded_sequence_q, kHeadDim}, o.options().dtype(at::kFloat));
  float* output_padded_ptr = output_padded.data_ptr<float>();
  if (aligned)
    tqk_attn_sel<true, float, true, Fold>(prep, queue, output_padded_ptr, heads, sequence_q, sequence_kv, device_id,
                                          lse_ptr);
  else
    tqk_attn_sel<false, float, true, Fold>(prep, queue, output_padded_ptr, heads, sequence_q, sequence_kv, device_id,
                                           lse_ptr);
  pure_crop_output<true>(queue, output_padded_ptr, o, heads, heads, sequence_q, prep.padded_sequence_q, nhd, nullptr);
}

// Fused quantize + attend of the transposed-QK path.
void tqk_forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, bool nhd,
                 float* lse_ptr, sycl::queue& queue, int heads, int sequence_q, int sequence_kv) {
  bool const fold = tqk_fold(sequence_q, sequence_kv);
  PurePrep const prep = tqk_prep(q, k, v, queue, heads, sequence_q, sequence_kv, nhd, false, fold);
  if (fold) tqk_attend<true>(prep, queue, o, nhd, heads, sequence_q, sequence_kv, q.get_device(), lse_ptr);
  else tqk_attend(prep, queue, o, nhd, heads, sequence_q, sequence_kv, q.get_device(), lse_ptr);
}

// Full pipeline, expressed as the two phases the split exposes separately:
// quantize (pure_prep) then attend (pure_attend_prepped). Written this way so
// the fused entry cannot drift from the split -- neither half has a second copy.
template <bool BF16S, bool SparseKV = false>
void pure_forward_into_t(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, at::Tensor& o, bool nhd,
                         float* lse_ptr, int const* head_map, int heads_out,
                         int lse_heads,
                         deepklox::block_sparse::SparseKVParams const& sparse,
                         bool hmt) {
  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
  auto const [heads, sequence_q] = pure_heads_sequence(q, nhd);
  int const sequence_kv = pure_heads_sequence(k, nhd).second;
  int const device_id = q.get_device();
  int const n_out_heads = (heads_out < 0) ? heads : heads_out;

  if constexpr (BF16S && !SparseKV) {
    if (tqk_eligible(q, k, v, sequence_q, sequence_kv, nhd, head_map, heads_out, lse_heads, hmt)) {
      tqk_forward(q, k, v, o, nhd, lse_ptr, queue, heads, sequence_q, sequence_kv);
      return;
    }
  }

  // Phase 1.
  bool const use_q256 = SparseKV || sequence_q <= kQ256MaxSequence;
  PurePrep prep = use_q256
      ? pure_prep_kv<256, BF16S, SparseKV>(q, k, v, queue, n_out_heads, sequence_q,
                                           sequence_kv, nhd, head_map, hmt)
      : pure_prep_kv<512, BF16S, SparseKV>(q, k, v, queue, n_out_heads, sequence_q,
                                           sequence_kv, nhd, head_map, hmt);
  // Phase 2 + 3.
  pure_attend_prepped<BF16S, SparseKV>(prep, queue, o, q.options(), nhd, heads,
                                       n_out_heads, sequence_q, sequence_kv,
                                       device_id, lse_ptr, head_map, lse_heads,
                                       sparse);
}

// The score precision of the QK accumulation (BF16 or FP32) and the matching
// prepacked-V key order are selected by the `bf16_scores` argument; both
// kernels are compiled.
template <bool SparseKV = false>
void pure_forward_into(const at::Tensor& q, const at::Tensor& k,
                       const at::Tensor& v, at::Tensor& o, bool nhd,
                       float* lse_ptr = nullptr, int const* head_map = nullptr,
                       int heads_out = -1, int lse_heads = -1,
                       deepklox::block_sparse::SparseKVParams const& sparse = {},
                       bool hmt = false, bool bf16_scores = false) {
  if (bf16_scores) {
    pure_forward_into_t<true, SparseKV>(q, k, v, o, nhd, lse_ptr, head_map,
                                        heads_out, lse_heads, sparse, hmt);
  } else {
    pure_forward_into_t<false, SparseKV>(q, k, v, o, nhd, lse_ptr, head_map,
                                         heads_out, lse_heads, sparse, hmt);
  }
}

// Merge pass vector width (FP32 x 8 in, BF16 x 8 out); namespace scope so
// the kernel lambda never captures it.
constexpr int kMergeVec = 8;

// Phase 2 + a merging Phase 3: one ring block folded into a running result.
// The FMHA writes this block's FP32 output (padded HND staging) and log2 LSE
// as usual; then one work item per (head, row, 8-wide vector) rescales the
// block and the running FP32 accumulator by their LSEs (the online-softmax
// merge) and stores the new row LSE. `first` initialises the running state
// instead of reading it. With `out_bf16` set this is the last block: the
// merged row goes straight to BF16 in the caller's layout and `acc` is left
// untouched, so no separate cast pass runs. `acc`/`out_bf16` use the caller's
// layout; `acc_lse` is [H, S] (log2 domain). The block LSE comes from the
// same dequantized-E2M1 denominator that normalized the block output, so the
// merge weights stay consistent with the O being merged.
template <bool BF16S, bool Tqk = false>
void pure_attn_merge_into(const PurePrep& prep, sycl::queue& queue,
                          at::TensorOptions const& options, int heads,
                          int sequence, int sequence_kv, bool nhd,
                          float* acc, float* acc_lse,
                          bool first, uint16_t* out_bf16) {
  int const device_id = options.device().index();
  auto const float_options = options.dtype(at::kFloat);
  int const padded_sequence = prep.padded_sequence_q;
  int64_t const padded_head_elements = int64_t(padded_sequence) * kHeadDim;
  int64_t const logical_head_elements = int64_t(sequence) * kHeadDim;

  at::Tensor output_padded =
      at::empty({1, heads, padded_sequence, kHeadDim}, float_options);
  at::Tensor block_lse = at::empty({int64_t(heads) * sequence}, float_options);
  float* output_padded_ptr = output_padded.data_ptr<float>();
  float* block_lse_ptr = block_lse.data_ptr<float>();
  if constexpr (Tqk) {
    // Operands in the transposed-QK format (tqk_format): the block comes from that kernel, LSE included.
    if (sequence_kv % kSequenceAlignment == 0) {
      tqk_attn_sel<true, float, false>(prep, queue, output_padded_ptr, heads, sequence, sequence_kv, device_id,
                                       block_lse_ptr);
    } else {
      tqk_attn_sel<false, float, false>(prep, queue, output_padded_ptr, heads, sequence, sequence_kv, device_id,
                                        block_lse_ptr);
    }
  } else {
  // A non-null LSE pointer selects the classic Q-scale path in
  // pure_attn_sel, the one validated with the LSE store enabled.
  bool const use_q256 = sequence <= kQ256MaxSequence;
  if (sequence_kv % kSequenceAlignment == 0) {
    if (use_q256) {
      pure_attn_sel<256, true, float, BF16S>(
          prep, queue, output_padded_ptr, heads, sequence, sequence_kv,
          device_id,
          options.dtype(at::kByte), block_lse_ptr);
    } else {
      pure_attn_sel<512, true, float, BF16S>(
          prep, queue, output_padded_ptr, heads, sequence, sequence_kv,
          device_id,
          options.dtype(at::kByte), block_lse_ptr);
    }
  } else {
    if (use_q256) {
      pure_attn_sel<256, false, float, BF16S>(
          prep, queue, output_padded_ptr, heads, sequence, sequence_kv,
          device_id,
          options.dtype(at::kByte), block_lse_ptr);
    } else {
      pure_attn_sel<512, false, float, BF16S>(
          prep, queue, output_padded_ptr, heads, sequence, sequence_kv,
          device_id,
          options.dtype(at::kByte), block_lse_ptr);
    }
  }

  }

  // One work-group per (head, row), one work item per 8-wide vector as in the
  // crop, so a row's loads and stores stay contiguous across the group. Every
  // item derives the merge weights from the row's two LSEs; the barrier keeps
  // item 0's acc_lse update behind all of the group's reads of the old value.
  // The body must not capture constexpr locals (kMergeVec and kHeadDim are
  // namespace scope): the host and device compilers lay such captures out
  // differently, which scrambled the v3_hybrid merge kernel's arguments.
  int64_t const nhd_row_pitch = int64_t(heads) * kHeadDim;
  static_assert(kHeadDim % kMergeVec == 0, "merge vector must not span rows");
  size_t const vectors_per_row = kHeadDim / kMergeVec;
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
            head * padded_head_elements + n * kHeadDim + d;
        int64_t const dst_index =
            nhd ? n * nhd_row_pitch + head * kHeadDim + d
                : head * logical_head_elements + n * kHeadDim + d;
        PureF8 const b =
            reinterpret_cast<PureF8 const*>(block_src)[src_index / kMergeVec];
        PureF8 r = b;
        if (!first) {
          PureF8 const a =
              reinterpret_cast<PureF8 const*>(acc)[dst_index / kMergeVec];
          CUTE_UNROLL
          for (int i = 0; i < kMergeVec; ++i) {
            r.v[i] = wa * a.v[i] + wb * b.v[i];
          }
        }
        if (out_bf16 != nullptr) {
          PureB8 converted;
          CUTE_UNROLL
          for (int i = 0; i < kMergeVec; ++i) {
            converted.v[i] = bfloat16_t(r.v[i]).storage;
          }
          reinterpret_cast<PureB8*>(out_bf16)[dst_index / kMergeVec] =
              converted;
        } else {
          reinterpret_cast<PureF8*>(acc)[dst_index / kMergeVec] = r;
        }
        sycl::group_barrier(item.get_group());
        if (d == 0) {
          acc_lse[row] = m + sycl::log2(sum);
        }
    }
  };
  deepklox::nd_launch<sycl_pure::MergeOutputKernel<int(BF16S) + (Tqk ? 2 : 0)>>(
      queue,
      sycl::nd_range<2>(
          sycl::range<2>(size_t(heads), size_t(sequence) * vectors_per_row),
          sycl::range<2>(1, vectors_per_row)),
      Kernel{sequence, block_lse_src, first, acc_lse, padded_head_elements,
             nhd, nhd_row_pitch, logical_head_elements, block_src, acc,
             out_bf16});
}

// Byte sizes of the six prepared buffers for (heads, Sq, Skv), in the order
// q_quant, q_scale, k_quant, k_scale, v_quant, v_scale. Mirrors pure_prep:
// all three payloads are E2M1 (two codes per byte) and every operand carries
// one UE8M0 scale per 32 elements.
std::array<int64_t, 6> pure_prep_numels(int heads, int sequence_q,
                                       int sequence_kv) {
  int64_t const q_elements =
      int64_t(heads) * cutlass::round_up(sequence_q, kSequenceAlignment) * kHeadDim;
  int64_t const kv_elements =
      int64_t(heads) * cutlass::round_up(sequence_kv, kSequenceAlignment) * kHeadDim;
  return {q_elements / 2, q_elements / kGroupSize,
          kv_elements / 2, kv_elements / kGroupSize,
          kv_elements / 2, kv_elements / kGroupSize};
}

void check_pure_inputs(const at::Tensor& q, const at::Tensor& k,
                       const at::Tensor& v, bool nhd, char const* op) {
  TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") &&
                  validate_pure(v, "v"),
              op, " requires BF16 XPU rank-4 Q/K/V with a "
          "contiguous head_dim and 8-byte-aligned row starts");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
              op, ": q, k, and v must be on the same XPU device");
  TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
              op, " is forward/inference-only");
  TORCH_CHECK(k.sizes() == v.sizes(),
              op, ": k and v must have identical shapes");
  TORCH_CHECK(q.size(0) == 1 && k.size(0) == 1 && v.size(0) == 1,
              op, " supports B=1 only");
  TORCH_CHECK(q.size(3) == kHeadDim && k.size(3) == kHeadDim &&
                  v.size(3) == kHeadDim,
              op, ": only D=128");
  auto const [heads, sequence_q] = pure_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = pure_heads_sequence(k, nhd);
  auto const [heads_v, sequence_v] = pure_heads_sequence(v, nhd);
  TORCH_CHECK(heads > 0 && heads == heads_k && heads == heads_v,
              op, ": Hq=Hkv must be positive and equal");
  TORCH_CHECK(sequence_q > 0 && sequence_kv > 0 && sequence_v > 0,
              op, ": Sq and Skv must be positive");
  TORCH_CHECK(sequence_kv == sequence_v,
              op, ": K and V must have identical sequence lengths");
  TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                  padded_sequence_head_stride_fits_int(sequence_q) &&
                  padded_sequence_head_stride_fits_int(sequence_kv),
              op,
              ": H and padded Sq/Skv head strides must fit in a 32-bit index");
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

// Wraps six buffers from sageattn_v3_quantize as a PurePrep after checking
// each one's dtype, device and size against (heads, Sq, Skv).
PurePrep checked_prep(const at::Tensor& q_quant, const at::Tensor& q_scale,
                      const at::Tensor& k_quant, const at::Tensor& k_scale,
                      const at::Tensor& v_quant, const at::Tensor& v_scale,
                      at::Device device, int heads, int sequence_q,
                      int sequence_kv,
                      char const* op) {
  std::array<at::Tensor const*, 6> const buffers{
      &q_quant, &q_scale, &k_quant, &k_scale, &v_quant, &v_scale};
  std::array<char const*, 6> const names{"q_quant", "q_scale", "k_quant",
                                         "k_scale", "v_quant", "v_scale"};
  auto const numels = pure_prep_numels(heads, sequence_q, sequence_kv);
  for (size_t i = 0; i < buffers.size(); ++i) {
    at::Tensor const& t = *buffers[i];
    TORCH_CHECK(t.is_xpu() && t.device() == device &&
                    t.scalar_type() == at::kByte && t.is_contiguous() &&
                    t.numel() == numels[i],
                op, ": ", names[i], " must be a contiguous uint8 XPU tensor "
                "of ", numels[i], " bytes on the output's device (as returned "
                "by sageattn_v3_quantize for H=", heads, ", Sq=", sequence_q,
                ", Skv=", sequence_kv,
                ", D=", kHeadDim, "), got ", t.numel(), " ", t.scalar_type());
  }
  PurePrep prep;
  prep.q_quant = q_quant;
  prep.q_scale = q_scale;
  prep.k_quant = k_quant;
  prep.k_scale = k_scale;
  prep.v_quant = v_quant;
  prep.v_scale = v_scale;
  prep.padded_sequence_q = cutlass::round_up(sequence_q, kSequenceAlignment);
  prep.padded_sequence_kv = cutlass::round_up(sequence_kv, kSequenceAlignment);
  return prep;
}

}  // namespace

// Public cross-TU entry used by the phhybrid bridge.
namespace sageattn_v3_pure {
void pure_forward_packed(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, at::Tensor& o, bool nhd,
                         float* lse_ptr, int const* head_map,
                         int num_main_heads, int lse_heads, bool hmt,
                         bool bf16_scores) {
  pure_forward_into(q, k, v, o, nhd, lse_ptr, head_map,
                    num_main_heads, lse_heads, {}, hmt, bf16_scores);
}
}  // namespace sageattn_v3_pure

void sageattn_v3_pure_fwd(const at::Tensor& q, const at::Tensor& k,
                          const at::Tensor& v, at::Tensor& o, bool nhd,
                          const at::Tensor& lse, bool hmt,
                          bool bf16_scores) {
  char const* op = "sageattn_v3";
  check_pure_inputs(q, k, v, nhd, op);
  TORCH_CHECK(o.is_xpu() && o.device() == q.device() &&
                  o.scalar_type() == at::kBFloat16 && o.is_contiguous() &&
                  o.sizes() == q.sizes(),
              op, ": o must be packed contiguous BF16 on the "
              "same device as Q, matching Q's sizes");
  auto const [heads, sequence] = pure_heads_sequence(q, nhd);
  float* lse_ptr = checked_lse_ptr(lse, q.device(), heads, sequence, op);
  pure_forward_into(q, k, v, o, nhd, lse_ptr, nullptr, -1, -1, {}, hmt,
                    bf16_scores);
}

// (BLK_Q, BLK_K) of the block-sparse pure FMHA: one metadata row per Q256
// work-group tile, route K blocks a power-of-two multiple of BLK_K.
std::vector<int64_t> sageattn_v3_pure_block_shape(int64_t head_dim) {
  TORCH_CHECK(head_dim == kHeadDim,
              "sageattn_v3_block_shape supports head_dim 128 only (got D=",
              head_dim, ")");
  // The QK tile geometry does not depend on the score precision, so any
  // BF16S value yields the same ShapeQK.
  using ShapeQK = typename PureTypes<256, /*BF16S=*/true>::ShapeQK;
  return {int64_t(cute::size<0>(ShapeQK{})), int64_t(cute::size<1>(ShapeQK{}))};
}

// Block-sparse sageattn_v3: each Q256 query block attends only the route K
// blocks listed in its metadata row. `index` is int32
// [1, H, ceil(Sq / 256), max_blocks] with ascending ids in the first
// `count[0, h, q]` entries; ids, ordering and count >= 1 are the caller's
// contract (validated by the Python layer for user-supplied metadata).
void sageattn_v3_pure_block_sparse_fwd(const at::Tensor& q,
                                       const at::Tensor& k,
                                       const at::Tensor& v, at::Tensor& o,
                                       bool nhd, const at::Tensor& lse,
                                       const at::Tensor& index,
                                       const at::Tensor& count,
                                       int64_t k_block_size,
                                       bool bf16_scores) {
  char const* op = "sageattn_v3_block_sparse";
  // The block-sparse path has no BF16-score kernel. `SparseMainloopT` does not
  // take the score-precision argument at all (its
  // `sage_v3_online_p_sparse::collective::FMHAFwdMainloop` has no BF16Scores_
  // slot) and `sageattn_v3_pure_sparse_mainloop.hpp` never mentions BF16 scores,
  // so the FMHA always accumulates FP32 scores here.
  //
  // Accepting the flag is actively harmful rather than merely useless, because
  // `pure_prep<QueryTile, BF16S>` DOES honour it: it prepacks V for the
  // dense BF16-score PV fragment order while this mainloop reads V in the FP32
  // order. Measured at H1/D128/S128 with every block kept, the returned output
  // correlates 0.35 with a torch SDPA reference while the bf16_scores=False
  // call of the same entry reaches 0.97, and `sageattn_v3_quantize` produces
  // different v_quant/v_scale bytes for the two flag values. Reject it here so
  // the C++ boundary refuses the combination instead of returning scrambled
  // output to a direct caller; the Python entries check it too, but they are
  // not the only way in.
  TORCH_CHECK(!bf16_scores, op,
              ": the block-sparse path does not implement BF16 scores -- "
              "pass bf16_scores=False, or drop the block-sparse metadata to "
              "use the dense BF16-score kernel");
  check_pure_inputs(q, k, v, nhd, op);
  TORCH_CHECK(o.is_xpu() && o.device() == q.device() &&
                  o.scalar_type() == at::kBFloat16 && o.is_contiguous() &&
                  o.sizes() == q.sizes(),
              op, ": o must be packed contiguous BF16 on the "
              "same device as Q, matching Q's sizes");
  auto const [heads, sequence] = pure_heads_sequence(q, nhd);
  TORCH_CHECK(sequence <= kQ256MaxSequence, op, ": Sq=", sequence,
              " exceeds the Q256 tile's limit (", kQ256MaxSequence, ")");
  float* lse_ptr = checked_lse_ptr(lse, q.device(), heads, sequence, op);
  // The QK tile geometry does not depend on the score precision, so any
  // BF16S value yields the same ShapeQK.
  using ShapeQK = typename PureTypes<256, /*BF16S=*/true>::ShapeQK;
  constexpr int kBlkQ = cute::size<0>(ShapeQK{});
  constexpr int kBlkK = cute::size<1>(ShapeQK{});
  int const tile_shift =
      deepklox::block_sparse::tile_shift_of(k_block_size, kBlkK);
  TORCH_CHECK(tile_shift >= 0, op, ": k_block_size must be ", kBlkK,
              " times a power of two (got ", k_block_size, ")");
  int64_t const q_blocks = cute::ceil_div(int64_t(sequence), int64_t(kBlkQ));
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
  pure_forward_into<true>(q, k, v, o, nhd, lse_ptr, /*head_map=*/nullptr,
                          /*heads_out=*/-1, /*lse_heads=*/-1, sparse,
                          /*hmt=*/false, bf16_scores);
}

// Phase 1 alone: returns the prepared operands [q_quant, q_scale, k_quant,
// k_scale, v_quant, v_scale] as flat uint8 tensors (the MXFP4 cache). They
// are plain device bytes with no pointer into Q/K/V, so a ring can rotate the
// K/V four to other ranks and feed them to sageattn_v3_prequant_accumulate
// without requant.
std::vector<at::Tensor> sageattn_v3_pure_quantize_fwd(const at::Tensor& q,
                                                      const at::Tensor& k,
                                                      const at::Tensor& v,
                                                      bool nhd,
                                                      bool hmt,
                                                      bool bf16_scores) {
  char const* op = "sageattn_v3_quantize";
  check_pure_inputs(q, k, v, nhd, op);
  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
  auto const [heads, sequence] = pure_heads_sequence(q, nhd);
  int const sequence_kv = pure_heads_sequence(k, nhd).second;
  PurePrep prep = tqk_format(bf16_scores, sequence_kv)
                      ? tqk_prep(q, k, v, queue, heads, sequence, sequence_kv,
                                 nhd, hmt)
                  : bf16_scores
                      ? pure_prep_sel<true>(q, k, v, queue, heads, sequence,
                                            sequence_kv, nhd, nullptr, hmt)
                      : pure_prep_sel<false>(q, k, v, queue, heads, sequence,
                                             sequence_kv, nhd, nullptr, hmt);
  return {prep.q_quant, prep.q_scale, prep.k_quant,
          prep.k_scale, prep.v_quant, prep.v_scale};
}

// ===========================================================================
// Quant / compute split, MXFP4 (E2M1 + UE8M0 group-32 scales)
//
// Mirrors `sageattn_mxfp4_quantize` in the V2 file: ONE entry, `kind` selects
// which operand(s) it produces. Q and K are quantized by the SAME calls the
// fused v3 entry makes, and that means they travel together:
//
//   kind 0 (Q) or 1 (K)  -> {q_payload, q_scale, k_payload, k_scale}
//   kind 2 (V)           -> {v_payload, v_scale}
//
// Q and K are atomic because the fused dispatch has TWO Q/K paths that do not
// emit the same bytes (hmt -> cooperative rotated pair; none -> plain E2M1
// pair), and reproducing them requires both tensors at once. Splitting Q from K
// would also cost a second launch for half the work: measured 3.8% end to end.
//
// This is why `partner` is required for kind 0/1: the caller passes Q and K
// together, exactly as it does for the fused entry.
// ===========================================================================
std::vector<at::Tensor> sageattn_mxfp4_quantize(
    const at::Tensor& x, int64_t kind, bool nhd, int64_t batch, int64_t heads,
    int64_t seq_len, int64_t head_dim, int64_t transform,
    const std::optional<at::Tensor>& partner, int64_t partner_seq_len,
    bool interleave_keys) {
  char const* op = "sageattn_mxfp4_quantize";
  TORCH_CHECK(kind >= 0 && kind <= 2, op, ": kind must be 0 (Q), 1 (K) or 2 (V)");
  TORCH_CHECK(transform >= 0 && transform <= 1,
              op, ": transform must be 0 (none) or 1 (hmt)");
  TORCH_CHECK(batch == 1, op, " supports B=1 only");
  TORCH_CHECK(x.is_xpu() && x.dim() == 4 && x.is_contiguous() &&
                  x.scalar_type() == at::kBFloat16 && !x.requires_grad(),
              op, " requires a contiguous BF16 XPU rank-4 tensor");
  // Validate the int64 arguments before narrowing them. A declared head_dim of
  // 2^32 + 128 would otherwise truncate to 128 and pass the per-kind D checks
  // below, silently quantizing only the first 128 channels.
  TORCH_CHECK(kind == 2 ? (head_dim == kHeadDim)
                        : (head_dim == 128 || head_dim == 256),
              op, kind == 2 ? ": V supports head_dim 128 only"
                            : " supports head_dim 128 or 256",
              " (got D=", head_dim, ")");
  TORCH_CHECK(x.size(3) == head_dim, op, ": head_dim must match the tensor");
  TORCH_CHECK(heads > 0 && heads <= std::numeric_limits<int>::max(),
              op, ": H must be positive and fit a 32-bit index (got ", heads,
              ")");
  TORCH_CHECK(seq_len > 0 && seq_len <= std::numeric_limits<int64_t>::max() -
                                        (kSequenceAlignment - 1),
              op, ": S must be positive (got ", seq_len, ")");
  // batch/heads/seq_len drive allocation and source indexing, so check them
  // against the tensor under the caller's layout; a [1,1,64,128] tensor with
  // heads=2 would otherwise launch reads past its storage.
  auto const [tensor_heads, tensor_seq] = pure_heads_sequence(x, nhd);
  TORCH_CHECK(int64_t(tensor_heads) == heads && int64_t(tensor_seq) == seq_len,
              op, ": ", nhd ? "NHD [1,S,H,D]" : "HND [1,H,S,D]",
              " tensor has H=", tensor_heads, ", S=", tensor_seq,
              " but heads=", heads, ", seq_len=", seq_len, " were supplied");
  TORCH_CHECK(transform == 0 || kind != 2, op, ": V is never transformed");
  // hmt only exists for D=128; the fused entry silently skips it elsewhere
  // (`use_hmt = hmt && kHeadDim == 128`). Rejecting it here keeps the split from
  // returning a payload the caller did not ask for, which would then differ
  // from the fused entry the split is supposed to mirror.
  TORCH_CHECK(transform == 0 || head_dim == 128,
              op, ": transform=1 (hmt) requires head_dim 128, got ", head_dim);
  // The new public quantizer binds directly as `_C.sageattn_mxfp4_quantize`, so
  // the Python convenience wrapper's device check does not protect direct
  // callers. Reject non-Xe3P hardware before allocating or launching.
  TORCH_CHECK(is_xe3p_arch(x.get_device()), op,
              ": requires an Xe3P (CRI) device");

  c10::DeviceGuard device_guard(x.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(x.get_device()).queue();
  auto const byte_options = x.options().dtype(at::kByte);
  int const d = int(head_dim);
  int const h = int(heads);

  using ElementMX = cutlass::mx_float4_t<float_e2m1_t>;
  using ElementScale = typename ElementMX::ScaleFactorType;
  using ElementQ = typename ElementMX::DataType;

  if (kind == 2) {
    // ---- V ---------------------------------------------------------------
    // Prepacked E2M1 in the PV BDPAS fragment order the mainloop reads;
    // `interleave_keys` is part of that order, not an option the caller can set
    // independently of the engine.
    TORCH_CHECK(d == kHeadDim, op, ": V supports head_dim 128 only");
    TORCH_CHECK(seq_len <= std::numeric_limits<int>::max() -
                                (kSequenceAlignment - 1),
                op, ": padded S must fit a 32-bit index");
    int const sequence = int(seq_len);
    int const padded_sequence = cutlass::round_up(sequence, kSequenceAlignment);

    auto payload =
        at::empty({int64_t(h) * padded_sequence * d / 2}, byte_options);
    auto scale =
        at::empty({int64_t(d) * padded_sequence / kGroupSize * h}, byte_options);

    using StrideV = Stride<_1, int64_t, int64_t, int64_t>;
    using StrideScaleV = Stride<_1, int64_t, int64_t, int64_t>;
    // V walks (head_dim, sequence, head): head_dim is the unit-pitch mode.
    auto shape_v = make_shape(d, padded_sequence, h, 1);
    auto stride_v = pure_packed_stride(StrideV{}, shape_v);
    auto shape_scale_v = make_shape(d, padded_sequence / kGroupSize, h, 1);
    auto stride_scale_v = pure_packed_stride(StrideScaleV{}, shape_scale_v);

    sycl_pure::PureSourceStrides const read =
        pure_transposed_strides(pure_source_strides(x, nhd));
    sycl_pure::quantize_prepacked_v_e2m1_device(
        queue, reinterpret_cast<ElementQ*>(payload.data_ptr<uint8_t>()),
        reinterpret_cast<bfloat16_t const*>(x.data_ptr()),
        make_layout(shape_v, stride_v),
        reinterpret_cast<ElementScale*>(scale.data_ptr<uint8_t>()),
        make_layout(shape_scale_v, stride_scale_v), read, sequence, nullptr,
        interleave_keys);
    return {payload, scale};
  }

  // ---- Q and K, ONE shared entry -----------------------------------------
  // The host half of this (validation, packed layout construction, and the
  // one-vs-two launch decision for unequal Sq/Skv) is identical in every MX
  // engine, so it lives in sageattn_mx_qk_quant.cpp and is compiled whenever
  // any MX engine is. Only V stays engine-specific: pure prepacks V into the
  // PV BDPAS order above while Hybrid stores MXFP8 E4M3.
  const at::Tensor& other = *partner;
  return FLASH_NAMESPACE::sageattn_mx_qk_quantize(
      kind == 1 ? other : x, kind == 1 ? x : other, nhd, batch, heads,
      kind == 1 ? partner_seq_len : seq_len,
      kind == 1 ? seq_len : partner_seq_len, head_dim, transform == 1,
      nullptr, -1);
}

// One ring block on prequantized operands, merged into a running FP32 result
// instead of written out: saves the separate BF16 block output, its re-read
// and the framework-side LSE merge. `acc` is FP32 in the caller's layout,
// `acc_lse` FP32 [1, H, S] in the log2 domain; `first` overwrites both. When
// `out` is defined (the last block) the merged result is written to it as
// BF16 and `acc` is not updated; `acc_lse` always is.
void sageattn_v3_pure_prequant_accumulate_fwd(
    const at::Tensor& q_quant, const at::Tensor& q_scale,
    const at::Tensor& k_quant, const at::Tensor& k_scale,
    const at::Tensor& v_quant, const at::Tensor& v_scale, at::Tensor& acc,
    at::Tensor& acc_lse, bool first, bool nhd, const at::Tensor& out,
    int64_t kv_seq_len, bool bf16_scores) {
  char const* op = "sageattn_v3_prequant_accumulate";
  TORCH_CHECK(acc.is_xpu() && acc.scalar_type() == at::kFloat &&
                  acc.is_contiguous() && acc.dim() == 4 && acc.size(0) == 1,
              op, ": acc must be packed contiguous float32 [1,H,S,D] (HND) "
              "or [1,S,H,D] (NHD) on XPU");
  TORCH_CHECK(acc.size(3) == kHeadDim, op, ": only D=128");
  auto const [heads, sequence] = pure_heads_sequence(acc, nhd);
  TORCH_CHECK(kv_seq_len == -1 ||
                  (kv_seq_len > 0 &&
                   kv_seq_len <= std::numeric_limits<int>::max() -
                                     (kSequenceAlignment - 1)),
              op, ": kv_seq_len must be positive and fit a 32-bit padded "
              "index (or -1 for the Q length)");
  int const sequence_kv = kv_seq_len == -1 ? sequence : int(kv_seq_len);
  TORCH_CHECK(heads > 0 && sequence > 0 &&
                  padded_sequence_head_stride_fits_int(sequence) &&
                  padded_sequence_head_stride_fits_int(sequence_kv),
              op,
              ": H and padded Q/KV head strides must fit in a 32-bit index");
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
  PurePrep prep = checked_prep(q_quant, q_scale, k_quant, k_scale, v_quant,
                               v_scale, acc.device(), heads, sequence,
                               sequence_kv, op);
  // The V operand's key order was fixed by sageattn_v3_quantize, so the caller
  // must pass the same bf16_scores value it used there.
  if (tqk_format(bf16_scores, sequence_kv)) {
    pure_attn_merge_into<true, true>(prep, queue, acc.options(), heads,
                                     sequence, sequence_kv, nhd,
                                     acc.data_ptr<float>(), acc_lse_ptr, first,
                                     out_ptr);
  } else if (bf16_scores) {
    pure_attn_merge_into<true>(prep, queue, acc.options(), heads, sequence,
                               sequence_kv, nhd, acc.data_ptr<float>(),
                               acc_lse_ptr, first, out_ptr);
  } else {
    pure_attn_merge_into<false>(prep, queue, acc.options(), heads, sequence,
                                sequence_kv, nhd, acc.data_ptr<float>(),
                                acc_lse_ptr, first, out_ptr);
  }
}

// Phase 2 of the quant/compute split: attention over operands that are already
// quantized, with no quantizer and no BF16 input in sight. It calls
// pure_attend_prepped, the same function the fused entry's phase 2 uses, so the
// two cannot drift apart.
void sageattn_v3_pure_attend_fwd(
    const at::Tensor& q_quant, const at::Tensor& q_scale,
    const at::Tensor& k_quant, const at::Tensor& k_scale,
    const at::Tensor& v_quant, const at::Tensor& v_scale, at::Tensor& o,
    bool nhd, const at::Tensor& lse, int64_t kv_seq_len,
    bool bf16_scores) {
  char const* op = "sageattn_v3_attend";
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.dim() == 4 && o.size(0) == 1,
              op, ": out must be packed contiguous BF16 [1,H,Sq,D] (HND) or "
              "[1,Sq,H,D] (NHD) on XPU");
  TORCH_CHECK(o.size(3) == kHeadDim, op, ": only D=128");
  auto const [heads, sequence_q] = pure_heads_sequence(o, nhd);
  TORCH_CHECK(heads > 0 && sequence_q > 0, op, ": H and Sq must be positive");
  TORCH_CHECK(kv_seq_len == -1 ||
                  (kv_seq_len > 0 &&
                   kv_seq_len <= std::numeric_limits<int>::max() -
                                     (kSequenceAlignment - 1)),
              op, ": kv_seq_len must be positive (or -1 for Sq)");
  int const sequence_kv = kv_seq_len == -1 ? sequence_q : int(kv_seq_len);
  TORCH_CHECK(padded_sequence_head_stride_fits_int(sequence_q) &&
                  padded_sequence_head_stride_fits_int(sequence_kv),
              op, ": H and padded Q/KV head strides must fit a 32-bit index");
  // Bound directly as `_C.sageattn_v3_attend`, so the Python wrapper's device
  // check does not run for direct callers. Neither checked_prep nor
  // pure_attend_prepped rejects a non-Xe3P device, so do it here before any
  // allocation or launch (AGENTS.md:132).
  TORCH_CHECK(is_xe3p_arch(o.get_device()), op,
              ": requires an Xe3P (CRI) device");

  float* lse_ptr = checked_lse_ptr(lse, o.device(), heads, sequence_q, op);
  c10::DeviceGuard device_guard(o.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(o.get_device()).queue();
  PurePrep prep = checked_prep(q_quant, q_scale, k_quant, k_scale, v_quant,
                               v_scale, o.device(), heads, sequence_q,
                               sequence_kv, op);
  int const device_id = o.get_device();
  static const deepklox::block_sparse::SparseKVParams kDense{};
  // Same BF16S choice the caller used for sageattn_v3_quantize.
  if (tqk_format(bf16_scores, sequence_kv)) {
    tqk_attend(prep, queue, o, nhd, heads, sequence_q, sequence_kv, device_id,
               lse_ptr);
  } else if (bf16_scores) {
    pure_attend_prepped<true, false>(prep, queue, o, o.options(), nhd, heads,
                                     heads, sequence_q, sequence_kv, device_id,
                                     lse_ptr, nullptr, -1, kDense);
  } else {
    pure_attend_prepped<false, false>(prep, queue, o, o.options(), nhd, heads,
                                      heads, sequence_q, sequence_kv, device_id,
                                      lse_ptr, nullptr, -1, kDense);
  }
}

}  // namespace FLASH_NAMESPACE

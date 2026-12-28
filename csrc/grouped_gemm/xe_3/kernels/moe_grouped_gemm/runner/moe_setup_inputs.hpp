/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

/*! \file
    \brief Sets up the inputs: everything a client fills before a launch, all derived from
           a Config.
             VendorTensorMapping   the client's buffers and problem (type-erased per Config)
             the host twins        the per-dtype input Configs (MxFp8E4m3Config, ...)
             the scale packer      host grids -> the padded surface the kernel reads
                                   (scale_surface_geom)
             prepack               B packed on the device (prepack_b), at weight-load time
             GreedyArguments       the launch's buffers and shape (greedy_arguments)
    No MoE kernel is instantiated here (the prepack kernel only), so a host TU can include it.
*/

#pragma once

#include <cute/tensor.hpp>
#include <cute/arch/xe_util.hpp>
#include <cute/quantization/dequantize.hpp>
#include <sycl/sycl.hpp>
#include "register_policy.h"  // DEEPKLOX_GRF_PROP
#include "sycl_launch.h"      // deepklox::nd_launch_1d
#include "cutlass/numeric_types.h"   // bfloat16_t, float_e4m3_t, float_ue8m0_t, ...
#include "cutlass/layout/matrix.h"   // RowMajor / ColumnMajor
#include "cutlass/platform/platform.h"
// kBlockScaleAlign / kTensorScaleK / kTensorPaddedScaleN — shared with the
// device kernels so host padding and kernel strides cannot drift.
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_scale_layout.hpp"
// MOE_PREPACKED_B_ATOM_GROUP_{BF16,FP8}, read by prepack_atom_group below.
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_b_operand.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_bias.hpp"   // MoeBias

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace deepklox::moe {

using namespace cute;

// Round up to kBlockScaleAlign (or a custom alignment).
inline int round_up_align(int v, int align = kBlockScaleAlign) {
  return cute::round_up(v, align);
}

// Host clock readings of one timed benchmark launch (round-trip metrics; device
// time is the separate event-profiled ms the run returns).
struct LaunchTimes {
  using Clock = std::chrono::steady_clock;
  Clock::time_point entered;    // set by the caller, right before run_moe
  Clock::time_point submitted;  // moe_launch_kernel returned
  Clock::time_point completed;  // the queue wait returned
};

// Scale layout kind for a config.
//   Plain    : no scales — plain BF16.
//   Block    : per-row, K-blocked (and N-blocked) E8M0 scales via the BDPAS
//              hardware-scaling path.
//   Tensor   : one scale per operand tensor (broadcast). E8M0: per A row and per expert
//              of B, via BDPAS. FP32: one A scalar and one B scale per expert, multiplied
//              into D as it is stored (plain DPAS); taken raw, no packed surface.
//   BlockFp8 : FP32 block scales on a (group_k x group_n) grid (DeepSeek-style fp8), applied by a
//              software multiply (FP32 cannot go through BDPAS).
enum class ScaleKind { Plain, Block, Tensor, BlockFp8 };

// Kinds whose scales live on a (group_k x group_n) grid (share the Block
// surface geometry and host packer).
constexpr bool is_block_scale_kind(ScaleKind k) {
  return k == ScaleKind::Block || k == ScaleKind::BlockFp8;
}

// Whether Config's kernels apply scales: every kind but Plain.
template <class Config>
inline constexpr bool kIsScaled = Config::scale_kind != ScaleKind::Plain;

// Client-facing tensor mapping. The client owns the host scale grids, the
// problem description and the A/B/D device buffers, and points these fields at
// them before the launch. Pointers only — no cute / kernel types — so both TUs
// can name it. ElementB differs from ElementA only for W4A8.
template <class ElementA, class ElementScaleIn, class ElementD, class ElementB = ElementA>
struct VendorTensorMapping {
  // Dtype-independent fields first, so they sit at the same offset in every
  // instantiation.
  const int            *experts_token_count = nullptr; // host, length E
  // Same counts on device — the greedy kernel's M_per_group.
  const int32_t        *experts_token_count_device = nullptr; // device, length E
  int                   num_experts         = 0;
  int                   N                   = 0;
  int                   K                   = 0;
  const ElementA       *scatter_tokens      = nullptr; // [T, K]    (device; provider-filled)
  const ElementB       *experts_weight      = nullptr; // [E, N, K]  (device; provider-filled)
  // Logical (unpadded) host scale grids; verify compares against these, not
  // the packed surface below.
  const ElementScaleIn *per_token_scale     = nullptr; // host, rank per format
  const ElementScaleIn *experts_scale       = nullptr; // host, rank per format
  // Packed, padded DEVICE scale surfaces in the kernel's layout, uploaded by
  // the client. Null for ScaleKind::Plain. Layout: scale_surface_geom.
  const ElementScaleIn *packed_scale_a      = nullptr; // device, padded per expert
  const ElementScaleIn *packed_scale_b      = nullptr; // device, padded per expert
  ElementD             *y                   = nullptr; // device [T, N]
  // B in the reference ([E, N, K]) layout, for verify only; set when
  // experts_weight holds the prepacked B. Kept last so earlier fields keep
  // their offsets.
  const ElementB       *experts_weight_reference = nullptr; // device [E, N, K]
  // Set for a round-trip timed launch (no profiling): host clock at submission
  // and at the completion wait. Host, owned by the caller.
  LaunchTimes          *launch_times        = nullptr;
  // INT4 x INT8: packed_scale_a / packed_scale_b hold cutlass::half_t at the same
  // positions (GreedyArguments::scales_a_fp16); the host grids are fp16-rounded too.
  bool                  fp16_scales         = false;
  // Epilogue bias [E, N], row-major, fp32, bf16 or fp16 (PreparedKernel::bias); null data =
  // none. Kept last, as above.
  deepklox::moe::kernel::MoeBias bias{};   // device [E, N]
  // Gate/up only: D MX quantized into quant_out (the format A's: e4m3 bytes [T, N/2] or packed
  // e2m1 [T, N/4]) with its e8m0 scales in gemm2's padded A-scale surface quant_out_scale,
  // laid out by quant_out_scale_desc (moe_a_scale_desc, int32 [2, E + 1]); y is not written.
  // Null = bf16 y. Kept last, as above.
  void                 *quant_out           = nullptr; // device
  void                 *quant_out_scale     = nullptr; // device
  const int32_t        *quant_out_scale_desc = nullptr; // device
  bool                  quant_out_scale_ocp = false;    // MXFP4: OCP floor scale exponent
};

// [EXPERIMENT] B prepack + plain-load mainloop, gated per B width by
// MOE_PREPACKED_B_LOAD_MXFP4/FP8/BF16 (collective/moe_b_operand.hpp; host and
// kernel must agree). Without the mxfp4 prepack, B stays K-contiguous
// ([N, K], ColumnMajor) with a transpose load: there is no 4-bit VNNI load for
// an unprepacked N-contiguous fp4 B.

template <class Config, class = void>
struct ConfigScale { using type = float; };

template <class Config>
struct ConfigScale<Config,
                   cutlass::platform::enable_if_t<
                       !cutlass::platform::is_void<typename Config::ElementScale>::value>> {
  using type = typename Config::ElementScale;
};

template <class Config>
using ScaleStoreFor =
    cutlass::platform::conditional_t<!kIsScaled<Config>, float,
                                     typename ConfigScale<Config>::type>;

// Weight (B) element: Config::ElementB where a config declares one (W4A8), else
// Config::Element (A and B share the type).
template <class Config, class = void>
struct ConfigWeight { using type = typename Config::Element; };

template <class Config>
struct ConfigWeight<Config, cute::void_t<typename Config::ElementB>> {
  using type = typename Config::ElementB;
};

template <class Config>
using WeightFor = typename ConfigWeight<Config>::type;

// The mapping type a Config's inputs and kernels exchange.
template <class Config>
using VendorTensorMappingFor =
    VendorTensorMapping<typename Config::Element, ScaleStoreFor<Config>,
                        typename Config::ElementOutput, WeightFor<Config>>;

// Padded device scale-surface geometry for one Config and problem shape.
// scale_k / scale_n are the logical (pre-padding) B-grid extents: K / group_k and
// N / group_n, both ceil-divided (1 / 1 for ScaleKind::Tensor, one scale per expert).
// scale_k_store / padded_scale_n are the padded device-surface extents the kernel's
// strides use. The one home for both; callers take them from here instead of each
// re-deriving their own copy.
struct ScaleSurfaceGeom {
  int scale_k;
  int scale_n;
  int scale_k_store;
  int padded_scale_n;
};

template <class Config>
ScaleSurfaceGeom scale_surface_geom(int N, int K) {
  constexpr bool kIsTensor = (Config::scale_kind == ScaleKind::Tensor);
  // Tensor height kTensorScaleK follows from the BLK_K/MMA_K tile, an 8-bit-only
  // result; a 4-bit tensor config would need a different height.
  static_assert(!kIsTensor || cute::sizeof_bits_v<typename Config::Element> == 8,
                "ScaleKind::Tensor scale surface geometry is fp8-only.");
  if constexpr (kIsTensor) {
    return {1, 1, kTensorScaleK, kTensorPaddedScaleN};
  } else {
    const int scale_k = cute::ceil_div(K, Config::group_k);
    const int scale_n = cute::ceil_div(N, Config::group_n);
    return {scale_k, scale_n, scale_k, round_up_align(scale_n)};
  }
}

// INT4 x INT8's one K group of scales: it covers every K (Int4Int8Config, Int4Int8Greedy).
constexpr int kInt4Int8ScaleGroupK = 1 << 20;

///////////////////////////////////////////////////////////////////////////////////////////////////
// Per-dtype configs: each a pure bag of type/constant members (no kernel types) —
// Element/ElementB (input/weight dtype), ElementScale (scale storage), group_k/
// group_n (block-scale extents) and scale_kind.
///////////////////////////////////////////////////////////////////////////////////////////////////

// D's element type is per Config (Config::ElementOutput); fp16 D is unsupported
// here (incorrect writes on some wide-M tiles), so every path emits bf16.

template <class TElement, class TScale, int GroupK, int GroupN, ScaleKind Kind,
          class TOut = cutlass::bfloat16_t>
struct LowpConfig {
  using Element = TElement;
  using ElementScale = TScale;
  using ElementOutput = TOut;
  // Operand layouts (see make_moe_tensor for the operand convention).
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int group_k = GroupK;
  static constexpr int group_n = GroupN;
  static constexpr ScaleKind scale_kind = Kind;
};

// MXFP8 — 8-bit data, E8M0 block scale, K block = 32 (MX spec). group_n = 1:
// per-N-row B scaling via the 2D block-scale path.
using MxFp8E4m3Config =
    LowpConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block>;

// MXFP4 — 4-bit data, E8M0 scale, MX block size 32. The 4-bit DPAS atom-K is 64,
// so each MMA K-step spans two K-scale blocks (handled in make_scaled_offsets_k).
using MxFp4E2m1Config =
    LowpConfig<cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block>;

// W4A8 — mxfp8 activations, mxfp4 weights (ElementB), E8M0 scales per 32 K on both.
// Host twin of MxFp4MxFp8Greedy.
struct MxFp4MxFp8Config
    : LowpConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block> {
  using ElementB = cutlass::float_e2m1_t;
};

// INT4 x INT8 — int8 activations, s4 weights, fp32 scales per token ([M]) and per
// expert/channel ([E, N]). Host twin of Int4Int8Greedy.
struct Int4Int8Config
    : LowpConfig<int8_t, float, kInt4Int8ScaleGroupK, 1, ScaleKind::BlockFp8> {
  using ElementB = cutlass::int4b_t;
};

// FP8 with E8M0 per-row A / per-tensor B scale via the BDPAS path: A is one
// E8M0 per M row (replicated to scale_k=K/32), B is one E8M0 per expert
// broadcast into a padded surface.
using Fp8TensorE4m3Config =
    LowpConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::Tensor>;

// Host twin of Fp8BlockGreedy: FP8 block scales on a [kFp8BlockScaleN x
// kFp8BlockScaleK] grid. The runner reads only Element/ElementOutput/scale_kind/
// group_k/group_n/ScaleStoreFor, and all six must agree with the greedy config
// (static_assert'd in moe_kernel_instantiate.hpp).
//   - ElementScale is float, not ue8m0: the scale is applied in software after a
//     plain DPAS, not through the BDPAS E8M0 operand. FP32 is DeepSeek's width and a lossless superset of Qwen's BF16.
//   - group_n is 128, not 1: the B scale grid is [E, N/GroupN, K/GroupK], so
//     anything deriving scale_n must divide by group_n (see scale_surface_geom).
template <class TScale = float, int GroupK = kFp8BlockScaleK, int GroupN = kFp8BlockScaleN>
using Fp8BlockConfigT =
    LowpConfig<cutlass::float_e4m3_t, TScale, GroupK, GroupN, ScaleKind::BlockFp8>;

// Host config for the single fp8_block variant, matching Fp8BlockGreedy (moe_kernel_instantiate.hpp).
using Fp8BlockE4m3Config =
    Fp8BlockConfigT<float, kFp8BlockScaleK, kFp8BlockScaleN>;

///////////////////////////////////////////////////////////////////////////////////////////////////
// Prepack (device): B and the scale surfaces in the kernel's layout.
///////////////////////////////////////////////////////////////////////////////////////////////////

// bf16 / fp8 store G = MOE_PREPACKED_B_ATOM_GROUP_{BF16,FP8} K atoms back to back per N
// block; 4-bit uses G = 1 (cute::xe_vnni_pack).
inline constexpr int prepack_atom_group(int bits) {
  return bits == 16 ? int(MOE_PREPACKED_B_ATOM_GROUP_BF16) : bits == 8 ? int(MOE_PREPACKED_B_ATOM_GROUP_FP8) : 1;
}

// Moves every 4-bit value of the prepacked image to where the kernel's B dequantize
// reads it (cute::Xe_Dequantize_B<Element, ElementA>::place), one dword per work-item.
template <class Element, class ElementA>
struct PrepackPlaceKernel {
  uint32_t *packed_words;
  size_t count;  // deepklox::nd_launch_1d rounds the global range up past this

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const size_t w = item.get_global_id(0);
    if (w >= count) {
      return;
    }
    packed_words[w] = cute::Xe_Dequantize_B<Element, ElementA>::place(packed_words[w]);
  }
};

// One row of the prepacked image (one 64 B DPAS B register), the same for every
// element width: one expert's image is the B loader's block-2D surface of
// prepacked_b_bytes<Element>(1, N, K) / kPrepackedBRowBytes rows.
inline constexpr int kPrepackedBRowBytes =
    cute::XeVnniPack<16, prepack_atom_group(16)>::kRowBytes;

// Bytes of the prepacked image of num_experts N x K matrices (the size dst of
// prepack_b must have). Pads K to whole atom groups (64 for fp4, 32 for fp8/
// bf16); equal to num_experts*N*K elements only when K is already a multiple.
template <class Element>
inline std::size_t prepacked_b_bytes(int num_experts, int N, int K) {
  constexpr int kBits = cute::sizeof_bits_v<Element>;
  using Pack = cute::XeVnniPack<kBits, prepack_atom_group(kBits)>;
  return std::size_t(Pack::bytes(N, K, num_experts));
}

// The N mode of B as the pack reads it: B's own N rows (stride n_stride), or for the fused
// gate/up GEMM (GateUp) B's [gate | up] rows, N/2 each, interleaved per 16-row block: packed
// block 2j is gate block j, 2j + 1 up block j, so every run of whole block pairs a subgroup
// loads holds each gate column next to its up column (moe_activation.hpp). Packed row
// nl + 16 h + 32 j is B row nl + h N/2 + 16 j.
template <bool GateUp, class Stride>
inline auto prepack_b_n_mode(int N, Stride n_stride) {
  if constexpr (GateUp) {
    return cute::make_layout(cute::make_shape(cute::_16{}, cute::_2{}, N / 32),
                             cute::make_stride(n_stride, n_stride * int64_t(N / 2), n_stride * 16));
  } else {
    return cute::make_layout(N, n_stride);
  }
}

// Packs num_experts B matrices (each K x N, expert stride N*K elements) from
// device buffer src into device buffer dst (dst_bytes >=
// prepacked_b_bytes<Element>(num_experts, N, K); src/dst must not overlap).
// SourceLayout is each expert's B as a K x N matrix:
//   RowMajor    -- [E][K][N], N-contiguous
//   ColumnMajor -- [E][N][K], K-contiguous
// Sub-byte elements (e2m1) pack two per byte, lower K/N index in the low
// nibble; a K tail packs with zeros up to padded_k(K). ElementA is the
// kernel's activation element: when B is narrower (W4A8), a second kernel
// places each packed dword's bits for the in-register conversion
// (cute::Xe_Dequantize_B<Element, ElementA>::place). GateUp: B is the fused gate/up
// GEMM's [gate | up] weight, packed interleaved (prepack_b_n_mode); needs N % 32 == 0.
// Submitted to queue (in order, torch's XPU queue), not waited for; throws, writing nothing,
// on a bad shape or an undersized dst_bytes.
template <class Element, class SourceLayout = cutlass::layout::RowMajor,
          class ElementA = Element, bool GateUp = false>
inline void prepack_b(sycl::queue &queue, void *dst, std::size_t dst_bytes,
                             const void *src, int num_experts, int N, int K) {
  static_assert(cute::is_same_v<SourceLayout, cutlass::layout::RowMajor> ||
                    cute::is_same_v<SourceLayout, cutlass::layout::ColumnMajor>,
                "prepack_b: SourceLayout is cutlass::layout::RowMajor or ColumnMajor");
  constexpr int kBits  = cute::sizeof_bits_v<Element>;
  constexpr int kGroup = prepack_atom_group(kBits);
  if (GateUp && N % 32 != 0) {
    throw std::runtime_error("prepack_b: the gate/up weight needs N % 32 == 0 (whole 16-row "
                             "gate and up blocks)");
  }
  const int64_t matrix = int64_t(N) * K;
  auto pointer = cute::make_gmem_ptr<Element>(src);
  auto source  = [&] {
    if constexpr (cute::is_same_v<SourceLayout, cutlass::layout::RowMajor>) {
      return cute::make_layout(prepack_b_n_mode<GateUp>(N, int64_t(1)),
                               cute::make_layout(K, int64_t(N)), cute::make_layout(num_experts, matrix));
    } else {
      return cute::make_layout(prepack_b_n_mode<GateUp>(N, int64_t(K)),
                               cute::make_layout(K, cute::_1{}), cute::make_layout(num_experts, matrix));
    }
  }();
  if (!cute::xe_vnni_pack<kGroup>(queue, cute::make_tensor(pointer, source), dst, dst_bytes)) {
    throw std::runtime_error("prepack_b: needs N % 16 == 0, K > 0 and dst_bytes >= "
                             "prepacked_b_bytes(num_experts, N, K)");
  }
  if constexpr (kBits < cute::sizeof_bits_v<ElementA>) {
    // Every dword of the image, the padded K included (place(0) is 0 again).
    const std::size_t words = prepacked_b_bytes<Element>(num_experts, N, K) / 4;
    auto *packed_words = static_cast<uint32_t *>(dst);
    // The in-order queue runs it after the pack above.
    deepklox::nd_launch_1d(queue, words, PrepackPlaceKernel<Element, ElementA>{packed_words, words});
  }
}

// The buffers and the shape of one launch. Pointers are device memory: A [total M, K],
// B prepacked for the kernel (prepack_b, above) with an expert stride
// of N * padded_k(K) elements (prepacked_b_bytes / num_experts in bytes: N*K unless K has a
// tail past whole atom groups), D [total M, N], the per-expert token counts, and for scaled
// Configs the packed scale surfaces (scale_surface_geom). uniform_m is the shared per-expert M
// of a uniform-M launch (the kernel then needn't read the counts to classify).
template <class Config>
struct GreedyArguments {
  typename Config::Element const       *activations = nullptr;
  WeightFor<Config> const              *weights     = nullptr;  // == activations' type except W4A8
  ScaleStoreFor<Config> const          *scales_a    = nullptr;
  ScaleStoreFor<Config> const          *scales_b    = nullptr;
  // INT4 x INT8 only: fp16 scales, given instead of scales_a/scales_b (same
  // surfaces, no fp32-scale kernel is compiled for it).
  cutlass::half_t const                *scales_a_fp16 = nullptr;
  cutlass::half_t const                *scales_b_fp16 = nullptr;
  typename Config::ElementOutput       *outputs     = nullptr;
  int32_t const                        *expert_rows = nullptr;
  int num_experts = 0;
  int N = 0;
  int K = 0;
  int32_t uniform_m = 0;
};

// The launch arguments of a mapping, at uniform_m. Scales only for a scaled
// Config; INT4 x INT8 mappings with fp16 surfaces set the fp16 pointers instead.
template <class Config>
GreedyArguments<Config> greedy_arguments(VendorTensorMappingFor<Config> const &tm, int32_t uniform_m) {
  GreedyArguments<Config> args;
  args.activations = tm.scatter_tokens;
  args.weights     = tm.experts_weight;
  if constexpr (kIsScaled<Config>) {
    if (tm.fp16_scales) {
      args.scales_a_fp16 = reinterpret_cast<cutlass::half_t const *>(tm.packed_scale_a);
      args.scales_b_fp16 = reinterpret_cast<cutlass::half_t const *>(tm.packed_scale_b);
    } else {
      args.scales_a = tm.packed_scale_a;
      args.scales_b = tm.packed_scale_b;
    }
  }
  args.outputs     = tm.y;
  args.expert_rows = tm.experts_token_count_device;
  args.num_experts = tm.num_experts;
  args.N           = tm.N;
  args.K           = tm.K;
  args.uniform_m   = uniform_m;
  return args;
}

} // namespace deepklox::moe

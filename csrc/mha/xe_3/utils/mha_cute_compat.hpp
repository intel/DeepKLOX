/***************************************************************************************************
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
 **************************************************************************************************/

// Local compatibility wrappers for Xe block-2D payloads and height clamping, sliced/wide-vector
// FP8->FP16 reorder, and SLM subgroup block copies until third-party/sycl-tla exposes them.
#pragma once

#include <type_traits>

#include "cute/algorithm/reorder.hpp"
#include "cute/arch/reorder_xe.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/util/sycl_vec.hpp"

namespace deepklox::mha::detail {

template <class T, int N>
using fmha_slm_block_t = cute::conditional_t<
    N == 1,
    cute::uint_bit_t<cute::sizeof_bits_v<T>>,
    cute::intel::vector_t<cute::uint_bit_t<cute::sizeof_bits_v<T>>, N>>;

template <class S, class D = S>
struct MhaSlmBlockLoad {
  static_assert(sizeof(S) == 2 || sizeof(S) == 4, "SLM element must be 16 or 32 bits");
  static_assert(sizeof(D) % sizeof(S) == 0, "dst failed to vectorize into registers");
  static constexpr int N = sizeof(D) / sizeof(S);
  static_assert(N == 1 || N == 2 || N == 4 || N == 8, "register vector only supports 1, 2, 4, 8");

  template <class S_, class D_>
  CUTE_HOST_DEVICE static void copy(S_ const& src, D_& dst) {
#if defined(__SYCL_DEVICE_ONLY__)
    static_assert(sizeof(S_) == sizeof(S));
    static_assert(sizeof(D_) == sizeof(D));
    using Word = cute::uint_bit_t<cute::sizeof_bits_v<S>>;
    using Block = fmha_slm_block_t<S, N>;
    auto local = sycl::address_space_cast<sycl::access::address_space::local_space,
                                          sycl::access::decorated::yes>(
        reinterpret_cast<Word const*>(&src));
    *reinterpret_cast<Block*>(&dst) = __spirv_SubgroupBlockReadINTEL<Block>(local.get_decorated());
#else
    (void) src;
    (void) dst;
    CUTE_INVALID_CONTROL_PATH("SLM block loads are only available on SYCL device.");
#endif
  }
};

template <class S, class D = S>
struct MhaSlmBlockStore {
  static_assert(sizeof(D) == 2 || sizeof(D) == 4, "SLM element must be 16 or 32 bits");
  static_assert(sizeof(S) % sizeof(D) == 0, "src failed to vectorize into registers");
  static constexpr int N = sizeof(S) / sizeof(D);
  static_assert(N == 1 || N == 2 || N == 4 || N == 8, "register vector only supports 1, 2, 4, 8");

  template <class S_, class D_>
  CUTE_HOST_DEVICE static void copy(S_ const& src, D_& dst) {
#if defined(__SYCL_DEVICE_ONLY__)
    static_assert(sizeof(S_) == sizeof(S));
    static_assert(sizeof(D_) == sizeof(D));
    using Word = cute::uint_bit_t<cute::sizeof_bits_v<D>>;
    using Block = fmha_slm_block_t<D, N>;
    auto local = sycl::address_space_cast<sycl::access::address_space::local_space,
                                          sycl::access::decorated::yes>(
        reinterpret_cast<Word*>(&dst));
    __spirv_SubgroupBlockWriteINTEL(local.get_decorated(), *reinterpret_cast<Block const*>(&src));
#else
    (void) src;
    (void) dst;
    CUTE_INVALID_CONTROL_PATH("SLM block stores are only available on SYCL device.");
#endif
  }
};

template <int Field>
CUTE_DEVICE void
fmha_set_block2d_payload_field(int* payload, int32_t value) {
  static_assert(Field == 2 || Field == 3 || Field == 4 || Field == 5 || Field == 6,
                "Only surface width/height/pitch or block X/Y payload fields can be set.");
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile(
      "{\n"
      ".decl PAYLOAD_D v_type=G type=D num_elts=8 alias=<%0,0>\n"
      ".decl VAL_D v_type=G type=D num_elts=1 alias=<%1,0>\n"
      "mov (M1_NM, 1) PAYLOAD_D(0,%2)<1> VAL_D(0,0)<0;1,0>\n"
      "}\n"
      :
      : "rw.u"(payload), "rw.u"(value), "P"(Field));
#else
  (void) payload;
  (void) value;
  CUTE_INVALID_CONTROL_PATH("Xe 2D payload updates are only available on SYCL device.");
#endif
}

// Subset (init / set_xy) of cute::intel::Block2D from cute/util/xe_2d_payload.hpp.
// Width, height and pitch are real values in bytes / rows; the base must be 64-byte aligned.
// TODO: remove once the sycl-tla pin has cute/util/xe_2d_payload.hpp; use cute::intel::Block2D.
struct Block2D {
  int* payload = nullptr;

  CUTE_DEVICE void init(void const* base, uint32_t width_bytes, uint32_t height,
                        uint32_t pitch_bytes, int block_w, int block_h, int blocks) {
#ifdef __SYCL_DEVICE_ONLY__
    payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(base), static_cast<int>(width_bytes) - 1,
        static_cast<int>(height) - 1, static_cast<int>(pitch_bytes) - 1, 0, 0,
        block_w, block_h, blocks);
#else
    (void) base; (void) width_bytes; (void) height; (void) pitch_bytes;
    (void) block_w; (void) block_h; (void) blocks;
#endif
  }

  CUTE_DEVICE void set_xy(int x, int y) const {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payload, x);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, y);
#else
    (void) x; (void) y;
#endif
  }
};

template <class Prepared, int SeqMode, class = void>
struct HasSetSeqHeightMinusOne : std::false_type {};

template <class Prepared, int SeqMode>
struct HasSetSeqHeightMinusOne<
    Prepared,
    SeqMode,
    std::void_t<decltype(std::declval<Prepared&>().template set_seq_height_minus_one<SeqMode>(int32_t{}))>>
    : std::true_type {};

// Clamp the surface height (minus one) of all N payloads when SeqMode matches YMode.
template <int SeqMode, int N, class BaseT>
CUTE_DEVICE void
fmha_set_seq_height_minus_one(cute::Xe2DPreparedPayloads<N, BaseT>& prepared, int32_t height_minus_one) {
  if constexpr (HasSetSeqHeightMinusOne<cute::Xe2DPreparedPayloads<N, BaseT>, SeqMode>::value) {
    prepared.template set_seq_height_minus_one<SeqMode>(height_minus_one);
  } else if constexpr (decltype(BaseT::get_y_mode())::value == SeqMode && !BaseT::nontrivial_tiled_strides) {
    cute::for_each(cute::make_seq<N>{}, [&](auto i) {
      fmha_set_block2d_payload_field<3>(prepared.payloads[decltype(i)::value], height_minus_one);
    });
  }
}

template <class ReorderAtom, class = void>
struct IsDirectReorderAtom : std::false_type {};

template <class ReorderAtom>
struct IsDirectReorderAtom<
    ReorderAtom,
    std::void_t<typename ReorderAtom::SRegisters, typename ReorderAtom::DRegisters>>
    : std::true_type {};

template <class ReorderAtom, class = void>
struct HasNativePartialReorder : std::false_type {};

template <class ReorderAtom>
struct HasNativePartialReorder<
    ReorderAtom,
    std::void_t<decltype(ReorderAtom::template reorder_partial<0, 0>(
        std::declval<typename std::remove_extent<typename ReorderAtom::SRegisters>::type const&>(),
        std::declval<typename std::remove_extent<typename ReorderAtom::DRegisters>::type&>()))>>
    : std::true_type {};

template <class ReorderAtom>
struct PartialReorderCompat {
  static constexpr bool kSupported = HasNativePartialReorder<ReorderAtom>::value;

  template <int SrcIdx, int DstIdx, class WideSrc, class WideDst>
  CUTE_HOST_DEVICE static void apply(WideSrc const& src, WideDst& dst) {
    static_assert(kSupported, "WideAtomBits reorder requires reorder_partial support");
    ReorderAtom::template reorder_partial<SrcIdx, DstIdx>(src, dst);
  }
};

template <>
struct PartialReorderCompat<cute::Xe_Reorder<cute::ReorderKind::UU, cutlass::float_e4m3_t, cutlass::half_t>> {
  static constexpr bool kSupported = true;

  template <int SrcIdx, int DstIdx = 0, class WideSrc, class WideDst = cute::intel::ushort4>
  CUTE_HOST_DEVICE static void apply(WideSrc const& src, WideDst& dst) {
    static_assert(SrcIdx >= 0 && (SrcIdx + 1) * sizeof(cute::intel::uchar4) <= sizeof(WideSrc),
                  "SrcIdx out of bounds for partial reorder source");
    static_assert(DstIdx >= 0 && (DstIdx + 1) * sizeof(cute::intel::ushort4) <= sizeof(WideDst),
                  "DstIdx out of bounds for partial reorder destination");
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (sizeof(WideDst) == sizeof(cute::intel::ushort4)) {
      asm(
          "{\n"
          ".decl IN_B v_type=G type=B num_elts=64 alias=<%1,%2>\n"
          ".decl OUT_HF v_type=G type=HF num_elts=64 alias=<%0,0>\n"
          "fcvt (M1_NM, 32) OUT_HF(0,0)<1> IN_B(0,0)<1;1,0>\n"
          "fcvt (M1_NM, 32) OUT_HF(1,0)<1> IN_B(0,32)<1;1,0>\n"
          "}\n"
          : "=rw"(dst)
          : "rw"(src), "P"(SrcIdx * 64));
    } else {
      asm(
          "{\n"
          ".decl IN_B v_type=G type=B num_elts=64 alias=<%1,%2>\n"
          ".decl OUT_HF v_type=G type=HF num_elts=64 alias=<%0,%3>\n"
          "fcvt (M1_NM, 32) OUT_HF(0,0)<1> IN_B(0,0)<1;1,0>\n"
          "fcvt (M1_NM, 32) OUT_HF(1,0)<1> IN_B(0,32)<1;1,0>\n"
          "}\n"
          : "+rw"(dst)
          : "rw"(src), "P"(SrcIdx * 64), "P"(DstIdx * 128));
    }
#else
    (void) src;
    (void) dst;
    CUTE_INVALID_CONTROL_PATH("Partial Xe reorder is only available on SYCL device.");
#endif
  }
};

template <>
struct PartialReorderCompat<cute::Xe_Reorder<cute::ReorderKind::VV, cutlass::float_e4m3_t, cutlass::half_t>> {
  static constexpr bool kSupported = true;

  template <int SrcIdx, int DstIdx = 0, class WideSrc, class WideDst = cute::intel::ushort4>
  CUTE_HOST_DEVICE static void apply(WideSrc const& src, WideDst& dst) {
    static_assert(SrcIdx >= 0 && (SrcIdx + 1) * sizeof(cute::intel::uchar4) <= sizeof(WideSrc),
                  "SrcIdx out of bounds for partial reorder source");
    static_assert(DstIdx >= 0 && (DstIdx + 1) * sizeof(cute::intel::ushort4) <= sizeof(WideDst),
                  "DstIdx out of bounds for partial reorder destination");
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (sizeof(WideDst) == sizeof(cute::intel::ushort4)) {
      asm(
          "{\n"
          ".decl IN_B v_type=G type=B num_elts=64 alias=<%1,%2>\n"
          ".decl OUT_HF v_type=G type=HF num_elts=64 alias=<%0,0>\n"
          "fcvt (M1_NM, 32) OUT_HF(0,0)<1> IN_B(0,0)<4;2,1>\n"
          "fcvt (M1_NM, 32) OUT_HF(1,0)<1> IN_B(0,2)<4;2,1>\n"
          "}\n"
          : "=rw"(dst)
          : "rw"(src), "P"(SrcIdx * 64));
    } else {
      asm(
          "{\n"
          ".decl IN_B v_type=G type=B num_elts=64 alias=<%1,%2>\n"
          ".decl OUT_HF v_type=G type=HF num_elts=64 alias=<%0,%3>\n"
          "fcvt (M1_NM, 32) OUT_HF(0,0)<1> IN_B(0,0)<4;2,1>\n"
          "fcvt (M1_NM, 32) OUT_HF(1,0)<1> IN_B(0,2)<4;2,1>\n"
          "}\n"
          : "+rw"(dst)
          : "rw"(src), "P"(SrcIdx * 64), "P"(DstIdx * 128));
    }
#else
    (void) src;
    (void) dst;
    CUTE_INVALID_CONTROL_PATH("Partial Xe reorder is only available on SYCL device.");
#endif
  }
};

template <class SLayout, class DLayout>
CUTE_HOST_DEVICE constexpr auto
fmha_make_reorder_value_layout(SLayout const& slayout, DLayout const& dlayout) {
  using namespace cute;
  using _SG = intel::_SGSize;
  constexpr int values = size(SLayout{}) / size<0>(SLayout{});
  auto rlayout = coalesce(composition(right_inverse(dlayout), slayout));
  return composition(composition(Layout<Shape<_SG, Int<values>>, Stride<_0, _1>>{}, rlayout),
                     Layout<Shape<_1, Int<values>>, Stride<_0, _SG>>{});
}

template <int KLo, int KHi, int WideAtomBits,
          class ReorderAtom,
          class SEngine, class SLayoutWI,
          class DEngine, class DLayoutWI,
          class ValueLayout>
CUTE_HOST_DEVICE void
fmha_reorder_mapped_range(cute::Tensor<SEngine, SLayoutWI> const& src,
                          cute::Tensor<DEngine, DLayoutWI>& dst,
                          ValueLayout const& vrlayout) {
  using namespace cute;
  using SType = typename SEngine::element_type;
  using DType = typename DEngine::element_type;
  using RegistersSrc = typename ReorderAtom::SRegisters;
  using RegistersDst = typename ReorderAtom::DRegisters;
  using RegTypeSrc   = typename remove_extent<RegistersSrc>::type;
  using RegTypeDst   = typename remove_extent<RegistersDst>::type;
  constexpr int RegNumSrc = extent<RegistersSrc>::value;
  constexpr int RegNumDst = extent<RegistersDst>::value;
  constexpr int values = size(ValueLayout{});
  constexpr int vchunk = sizeof_bits_v<RegistersSrc> / sizeof_bits_v<SType>;
  constexpr int dchunk = sizeof_bits_v<RegistersDst> / sizeof_bits_v<DType>;

  static_assert(KLo >= 0 && KLo <= KHi && KHi <= values,
                "fmha_reorder_slice range [KLo, KHi) out of bounds");
  static_assert(KLo % dchunk == 0 && KHi % dchunk == 0,
                "fmha_reorder_slice bounds [KLo, KHi) must align to destination reorder atom width");

  if constexpr (WideAtomBits > 0) {
#ifdef __SYCL_DEVICE_ONLY__
    using Compat = PartialReorderCompat<ReorderAtom>;
    static_assert(Compat::kSupported,
                  "WideAtomBits reorder requires a ReorderAtom supporting reorder_partial");
    static_assert(RegNumSrc == 1 && RegNumDst == 1,
                  "Wide-source reorder requires single-register src/dst reorder atoms");
    constexpr int kAtomElems = WideAtomBits / sizeof_bits_v<SType>;
    static_assert(kAtomElems % vchunk == 0,
                  "Wide reorder atom width must be a multiple of reorder chunk width");
    using WideVec = intel::storage_vector_t<SType, WideAtomBits>;
    auto rSrc = recast<WideVec>(src);

    for_each(make_seq<values / vchunk>{}, [&](auto chunk_i) {
      constexpr int sv = decltype(chunk_i)::value * vchunk;
      constexpr int dv = decltype(vrlayout(Int<sv>{}))::value;
      if constexpr (dv >= KLo && dv < KHi) {
        static_assert(dv + dchunk <= KHi,
                      "fmha_reorder_slice atom write exceeds destination slice [KLo, KHi)");
        constexpr int w_idx = sv / kAtomElems;
        constexpr int g_idx = (sv % kAtomElems) / vchunk;
        auto pD = recast_ptr<RegTypeDst>(dst.data() + (dv - KLo));
        Compat::template apply<g_idx, 0>(rSrc(w_idx), *pD);
      }
    });
#else
    (void) src;
    (void) dst;
    (void) vrlayout;
    CUTE_INVALID_CONTROL_PATH("Wide-source reorder is only available on SYCL device.");
#endif
  } else if constexpr (KLo == 0 && KHi == values) {
    CUTE_UNROLL
    for (int sv = 0; sv < values; sv += vchunk) {
      auto pS = recast_ptr<RegTypeSrc>(src.data() + sv);
      auto pD = recast_ptr<RegTypeDst>(dst.data() + vrlayout(sv));

      cute::detail::explode(cute::detail::CallReorder<ReorderAtom>{},
                            pS, make_int_sequence<RegNumSrc>{},
                            pD, make_int_sequence<RegNumDst>{});
    }
  } else {
    for_each(make_seq<values / vchunk>{}, [&](auto chunk_i) {
      constexpr int sv = decltype(chunk_i)::value * vchunk;
      constexpr int dv = decltype(vrlayout(Int<sv>{}))::value;
      if constexpr (dv >= KLo && dv < KHi) {
        static_assert(dv + dchunk <= KHi,
                      "fmha_reorder_slice atom write exceeds destination slice [KLo, KHi)");
        auto pS = recast_ptr<RegTypeSrc>(src.data() + sv);
        auto pD = recast_ptr<RegTypeDst>(dst.data() + (dv - KLo));

        cute::detail::explode(cute::detail::CallReorder<ReorderAtom>{},
                              pS, make_int_sequence<RegNumSrc>{},
                              pD, make_int_sequence<RegNumDst>{});
      }
    });
  }
}

// Subgroup-cooperative reorder into a destination value slice [KLo, KHi) of full_dlayout.
template <int KLo, int KHi, int WideAtomBits = 0,
          class SEngine, class SLayoutWI, class SLayout,
          class DEngine, class DLayoutWI, class DLayout>
CUTE_HOST_DEVICE void
fmha_reorder_slice(cute::Tensor<SEngine, SLayoutWI> const& src,
                   cute::Tensor<DEngine, DLayoutWI>& dst_slice,
                   SLayout const& slayout,
                   DLayout const& full_dlayout) {
  using namespace cute;
  using SType = typename SEngine::element_type;
  using DType = typename DEngine::element_type;

  static_assert(is_static_v<SLayout>, "Reorder source layout must be static");
  static_assert(is_static_v<DLayout>, "Reorder destination layout must be static");

  auto sl0 = cute::detail::subbyte_sg_tv_swizzle<SType>(project_strides(slayout));
  auto dl0 = cute::detail::subbyte_sg_tv_swizzle<DType>(project_strides(full_dlayout));

#ifdef __SYCL_DEVICE_ONLY__
  using ReorderAtom = decltype(choose_xe_reorder_impl<SType, DType>(sl0, dl0));
  static_assert(IsDirectReorderAtom<ReorderAtom>::value,
                "fmha_reorder_slice requires a direct Xe reorder atom");
  static_assert(size(sl0) == size(dl0),
                "fmha_reorder_slice does not support broadcast layouts");
  if constexpr (IsDirectReorderAtom<ReorderAtom>::value) {
    auto vrlayout = fmha_make_reorder_value_layout(sl0, dl0);
    fmha_reorder_mapped_range<KLo, KHi, WideAtomBits, ReorderAtom>(src, dst_slice, vrlayout);
  }
#else
  (void) src;
  (void) dst_slice;
  (void) sl0;
  (void) dl0;
  CUTE_INVALID_CONTROL_PATH("Reorder is only available on SYCL device.");
#endif
}

template <int KLo, int KHi, int WideAtomBits = 0,
          class SEngine, class SLayoutWI, class SLayout,
          class DEngine, class DLayoutWI, class DLayout>
CUTE_HOST_DEVICE void
fmha_reorder_slice(cute::SubgroupTensor<SEngine, SLayoutWI, SLayout> const& src,
                   cute::Tensor<DEngine, DLayoutWI>& dst_slice,
                   DLayout const& full_dlayout) {
  fmha_reorder_slice<KLo, KHi, WideAtomBits>(src, dst_slice, src.tv_layout(), full_dlayout);
}

template <int WideAtomBits,
          class SEngine, class SLayoutWI, class SLayout,
          class DEngine, class DLayoutWI, class DLayout>
CUTE_HOST_DEVICE void
fmha_reorder_wide(cute::SubgroupTensor<SEngine, SLayoutWI, SLayout> const& src,
                  cute::SubgroupTensor<DEngine, DLayoutWI, DLayout>& dst) {
  constexpr int values = cute::size(SLayout{}) / cute::size<0>(SLayout{});
  fmha_reorder_slice<0, values, WideAtomBits>(src, dst, dst.tv_layout());
}

} // namespace deepklox::mha::detail

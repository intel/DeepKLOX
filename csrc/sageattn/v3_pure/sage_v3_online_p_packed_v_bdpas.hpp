/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Example-local BDPAS operation for V that consumes an already packed E2M1
 * B operand. The normal trait recasts a logical sub-byte tensor and rebuilds
 * the packed vector with shifts; this trait bitcasts the prepacked bytes.
 **************************************************************************************************/
#pragma once

#include "cute/atom/mma_traits_xe.hpp"

namespace sage_v3_online_p_mxfp4 {

struct PackedVBDPAS
    : cute::XE_BDPAS_TT<8, float, cutlass::float_e2m1_t,
                        cutlass::float_e2m1_t, float> {};

} // namespace sage_v3_online_p_mxfp4

namespace cute {

template <class... Args>
struct MMA_Traits<sage_v3_online_p_mxfp4::PackedVBDPAS, Args...>
    : public MMA_Traits<
          XE_DPAS_TT<8, float, cutlass::float_e2m1_t,
                     cutlass::float_e2m1_t, float>> {
  using MMAOp = sage_v3_online_p_mxfp4::PackedVBDPAS;

  // null-src0 (no-accumulate) atom variants, mirroring the upstream Xe
  // traits: the bool_constant<true> marker rides the traits argument pack.
  CUTE_HOST_DEVICE constexpr
  auto with_acc() const { return MMA_Atom<MMA_Traits<MMAOp>>{}; }

  CUTE_HOST_DEVICE constexpr
  auto without_acc() const {
    return MMA_Atom<MMA_Traits<MMAOp, bool_constant<true>>>{};
  }

  // The friend must take the enclosing specialization's pack (Args...) so it
  // is a distinct entity per instantiation (a fresh PackArgs here would make
  // the <Op> and <Op, C<true>> instantiations define the same function).
  template <class TD, class DLayout,
            class TA, class ALayout,
            class TB, class BLayout,
            class TC, class CLayout>
  CUTE_DEVICE friend void
  mma_unpack(MMA_Traits<MMAOp, Args...> const&,
             Tensor<TD, DLayout>& D,
             Tensor<TA, ALayout> const& A_zipped,
             Tensor<TB, BLayout> const& B_zipped,
             Tensor<TC, CLayout> const& C) {
    using RegTypeD = typename remove_extent<typename MMAOp::DRegisters>::type;
    using RegTypeA = typename remove_extent<typename MMAOp::ARegisters>::type;
    using RegTypeB = typename remove_extent<typename MMAOp::BRegisters>::type;
    using RegTypeC = typename remove_extent<typename MMAOp::CRegisters>::type;
    constexpr int RegNumD = extent<typename MMAOp::DRegisters>::value;
    constexpr int RegNumA = extent<typename MMAOp::ARegisters>::value;
    constexpr int RegNumB = extent<typename MMAOp::BRegisters>::value;
    constexpr int RegNumC = extent<typename MMAOp::CRegisters>::value;

    Tensor rD = recast<RegTypeD>(D);
    Tensor rC = recast<RegTypeC>(C);
    auto unzipped_A = unzip_tensor(A_zipped);
    auto unzipped_B = unzip_tensor(B_zipped);
    auto& A = get<0>(unzipped_A);
    auto& B = get<0>(unzipped_B);
    Tensor rA = recast<RegTypeA>(A);
    auto rB = make_tensor(
        make_rmem_ptr(recast_ptr<RegTypeB>(B.data())),
        make_layout(Int<RegNumB>{}));

    CUTE_STATIC_ASSERT_V(size(rD) == Int<RegNumD>{});
    CUTE_STATIC_ASSERT_V(size(rA) == Int<RegNumA>{});
    CUTE_STATIC_ASSERT_V(size(rB) == Int<RegNumB>{});
    CUTE_STATIC_ASSERT_V(size(rC) == Int<RegNumC>{});
    static_assert(tuple_size<decltype(unzipped_A)>::value == 4,
                  "Packed V BDPAS requires hardware block scales");

    auto& SFA = get<1>(unzipped_A);
    auto& SFB = get<1>(unzipped_B);
    auto& SFA_M_OFFSET = get<2>(unzipped_A);
    auto& SFA_K_OFFSET = get<3>(unzipped_A);
    auto& SFB_N_OFFSET = get<2>(unzipped_B);
    auto& SFB_K_OFFSET = get<3>(unzipped_B);
    auto sfa_offset = SFA_M_OFFSET[0] + SFA_K_OFFSET[0];
    auto sfb_offset = SFB_N_OFFSET[0] + SFB_K_OFFSET[0];

    constexpr bool WithoutAcc =
        detail::xe_pack_without_acc<Args...>::value;
    if constexpr (WithoutAcc) {
      cute::detail::explode_mma<MMAOp>(
          rD, make_int_sequence<RegNumD>{},
          rA, make_int_sequence<RegNumA>{},
          rB, make_int_sequence<RegNumB>{},
          SFA, make_int_sequence<1>{},
          SFB, make_int_sequence<1>{},
          sfa_offset, sfb_offset);
    } else {
      cute::detail::explode_mma<MMAOp>(
          rD, make_int_sequence<RegNumD>{},
          rA, make_int_sequence<RegNumA>{},
          rB, make_int_sequence<RegNumB>{},
          rC, make_int_sequence<RegNumC>{},
          SFA, make_int_sequence<1>{},
          SFB, make_int_sequence<1>{},
          sfa_offset, sfb_offset);
    }
  }
};

} // namespace cute

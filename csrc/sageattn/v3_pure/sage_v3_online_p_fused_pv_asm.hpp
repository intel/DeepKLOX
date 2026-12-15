/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Fused inline-VISA PV microkernel for the prepacked-V Sage V3 kernel.
 *
 * The production PV path routes the V block-2D load result through a CuTe
 * sub-byte tensor and lets `cute::gemm` slice a logical `float_e2m1_t` operand
 * per BDPAS.  This header bypasses that boundary completely:
 *
 *   1. Each of the four `lsc_load_block2d ... d8.4x8x32nn` operations writes a
 *      raw 64-byte-per-lane payload that is only ever named by an inline-asm
 *      output operand.  It never becomes an addressable C++ object, so it
 *      cannot be lowered to private memory.
 *   2. The exact load-to-atom permutation is expressed as a VISA `.decl` alias
 *      offset instead of register moves.  PV BDPAS-B atom `a` is
 *      `alias=<payload a/2, (a % 2) * 512>`; 512 bytes is one 32-byte-per-lane
 *      atom across the 16-lane subgroup.  The mapping is proven by
 *      `sage_v3_v_mapping_dump.cpp` and matches the production ISA.
 *   3. The BDPAS itself is emitted from the same inline-asm region, so the
 *      block-load destination register is the BDPAS source register.
 *
 * Only the FP32 accumulator, the PV-A operand, and the UE8M0 scale fragments
 * cross the asm boundary; they keep the production ABI.
 **************************************************************************************************/
#pragma once

#include "cute/arch/mma_xe.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/mma_traits_xe.hpp"
#include "cute/util/sycl_vec.hpp"

namespace sage_v3_online_p_mxfp4 {

// Sum the quantized P rows on XMX using a replicated ones column.
// Each atom produces eight row sums replicated over its sixteen columns.
struct OnesDenominator {
  using Op = cute::XE_BDPAS_TT<8, float, cutlass::float_e2m1_t,
                              cutlass::float_e2m1_t, float>;
  using D = typename cute::remove_extent<typename Op::DRegisters>::type;
  using A = typename cute::remove_extent<typename Op::ARegisters>::type;
  using B = cute::intel::uchar32;
  using S = cute::intel::vector_t<uint8_t, 4>;

  CUTE_DEVICE static void initialize_ones(B& ones, S& scale) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    // Materialize varying register operands once, not scalar byte broadcasts
    // at every BDPAS call. NM fills the complete subgroup payload.
    asm volatile ("{\n"
      ".decl ONE v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl OS v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      "mov (M1_NM,16) ONE(0,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(1,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(2,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(3,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(4,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(5,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(6,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) ONE(7,0)<1> 0x22222222:ud\n"
      "mov (M1_NM,16) OS(0,0)<1> 0x7f7f7f7f:ud\n"
      "}\n" : "=rw"(ones), "=rw"(scale));
#else
    CUTE_INVALID_CONTROL_PATH("Ones denominator requires Intel Xe");
#endif
  }

  template <int Half>
  CUTE_DEVICE static void rescale(D& d, float const& factor) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm ("{\n"
      ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl R v_type=G type=F num_elts=8 alias=<%1,%2>\n"
      "mul (M1,16) D(0,0)<1> D(0,0)<1;1,0> R(0,0)<0;1,0>\n"
      "mul (M1,16) D(1,0)<1> D(1,0)<1;1,0> R(0,1)<0;1,0>\n"
      "mul (M1,16) D(2,0)<1> D(2,0)<1;1,0> R(0,2)<0;1,0>\n"
      "mul (M1,16) D(3,0)<1> D(3,0)<1;1,0> R(0,3)<0;1,0>\n"
      "mul (M1,16) D(4,0)<1> D(4,0)<1;1,0> R(0,4)<0;1,0>\n"
      "mul (M1,16) D(5,0)<1> D(5,0)<1;1,0> R(0,5)<0;1,0>\n"
      "mul (M1,16) D(6,0)<1> D(6,0)<1;1,0> R(0,6)<0;1,0>\n"
      "mul (M1,16) D(7,0)<1> D(7,0)<1;1,0> R(0,7)<0;1,0>\n"
      "}\n" : "+rw"(d) : "rw"(factor), "P"(Half * 8 * sizeof(float)));
#else
    CUTE_INVALID_CONTROL_PATH("Ones denominator requires Intel Xe");
#endif
  }

  template <int Half>
  CUTE_DEVICE static void atom(D& d, A const& p, B const& ones,
                               S const& ps, S const& ones_scale) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile ("{\n"
      ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl P v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      ".decl ONE v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl PS v_type=G type=UB num_elts=64 alias=<%3,0>\n"
      ".decl OS v_type=G type=UB num_elts=64 alias=<%4,0>\n"
      "bdpas.e2m1.e2m1.8.8 (M1,16) D.0 D.0 ONE.0 P.0 OS(0,0) PS(0,%5)\n"
      "}\n" : "+rw"(d)
      : "rw"(p), "rw"(ones), "rw"(ps), "rw"(ones_scale), "P"(Half * 8));
#else
    CUTE_INVALID_CONTROL_PATH("Ones denominator requires Intel Xe");
#endif
  }
};

} // namespace sage_v3_online_p_mxfp4

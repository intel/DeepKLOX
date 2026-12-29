/*******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Shared MXFP4 (E2M1 + UE8M0/group-32) quantization of one Q or K tensor.
 *
 * Both MXFP4 engines (V3 pure and V3 Hybrid) quantize Q/K with the same
 * algorithm: a 32-element group is Hadamard-rotated across the kLanes
 * work-items that share a head_dim row, normalized, then encoded with the
 * composite-threshold E2M1 rule. That was previously copy-pasted into
 * sageattn_v3_pure_device.hpp and sageattn_v3_hybrid_device.hpp -- the two
 * copies had identical code and produced bit-identical bytes -- so the
 * algorithm lives here once and both engines include this header.
 *
 * V is deliberately NOT here: the two engines genuinely differ. Pure-MXFP4
 * prepacks V into the PV BDPAS copy-fragment order (a fixed 128x64 load-slot
 * map), while Hybrid stores V as MXFP8 E4M3. Those are different formats, not
 * duplication, so only Q/K is shared.
 *
 * Rotation modes
 * --------------
 * ``rh128``  random sign flip (rot_signs / rot_mask) followed by the
 *            normalized Hadamard transform. Used by the V2 MXFP8 engine.
 * ``hmt``    the same Hadamard transform with no sign flips. Used by both
 *            MXFP4 engines.
 * The two are kept distinct because collapsing them would change one engine's
 * numbers; ``mode`` selects which, and the sign tables are simply absent for
 * ``hmt``.
 *******************************************************************************/
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "sycl/ext/oneapi/bfloat16.hpp"
#include "sycl/ext/oneapi/experimental/float_4bit/types.hpp"
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"

#include "../namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

namespace deepklox::sageattn::mxquant {

using namespace cute;

constexpr int kGroupSize = 32;
// MX payloads are padded on this row grid by both MXFP4 engines.
constexpr int kSequenceAlignment = 64;

// Physical pitches of one logical (batch, heads, seq, dim) source tensor, in
// the (seq, dim, head) mode order the quantizers index with.
struct SourceStrides {
  int64_t s0, s1, s2;
};

// Which transform to apply before encoding.
enum class Transform {
  None,   // quantize as-is
  Hmt,    // normalized Hadamard, no sign flips (both MXFP4 engines)
  Rh128,  // random +-1 sign flip then normalized Hadamard (V2 MXFP8)
};

// NOTE on Transform::Rh128: it is defined but nothing instantiates it yet.
// The V2 MXFP8 engine still carries its own hand-written rotated quantizers
// (V2QuantMXFP8 / ...NHD / ...NHD16 / ...NHD8), because the two quantizer
// families here do not overlap in the combination V2 needs:
//
//   QuantizeMxQkCoopFunctor (below)  supports Transform, but is 4-bit only
//                                    (static_assert on sizeof_bits_v<Dst>).
//   QuantizeMxFunctor       (later)  supports 8-bit payloads, but applies no
//                                    transform at all.
//
// So "8-bit + rotation" is the missing cell, and moving V2 onto this header is
// new capability rather than de-duplication: the 8-bit path consumes 4
// elements per lane (a 32-element group spans 8 lanes) while the 4-bit path
// consumes 1 (a group spans 32 lanes), so the cross-lane FWHT stages cannot be
// reused as-is. Whoever does that work must prove bit-identical output against
// V2QuantMXFP8's bytes, not merely equal cosine. Until then Rh128 stays here
// as the intended target so the two variants can be compared side by side.

// ---------------------------------------------------------------------------
// BF16 -> E2M1 + UE8M0 group scale, one 32-element group at a time.
// ---------------------------------------------------------------------------

CUTLASS_DEVICE
uint8_t round_shift_right_rne(uint32_t value, int shift) {
  if (shift <= 0) {
    return uint8_t(value << -shift);
  }
  if (shift >= 32) {
    return 0;
  }
  uint32_t const truncated = value >> shift;
  uint32_t const remainder = value & ((uint32_t(1) << shift) - 1);
  uint32_t const halfway = uint32_t(1) << (shift - 1);
  return uint8_t(truncated +
                 (remainder > halfway ||
                  (remainder == halfway && (truncated & 1))));
}

// Reference RNE encode of one BF16 magnitude against a power-of-two scale.
CUTLASS_DEVICE
uint8_t quantize_bf16_e2m1_rne(uint16_t bits, int scale_exponent) {
  uint8_t const sign = uint8_t((bits >> 12) & 0x8);
  int source_exponent = int((bits >> 7) & 0xff);
  uint32_t mantissa = bits & 0x7f;

  int exponent;
  if (source_exponent == 0) {
    if (mantissa == 0) {
      return sign;
    }
    int const leading_bit = 31 - sycl::clz(mantissa);
    exponent = leading_bit - 133 - scale_exponent;
    mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
  } else {
    exponent = source_exponent - 127 - scale_exponent;
  }

  uint8_t magnitude;
  if (exponent >= 0) {
    magnitude = uint8_t((exponent + 1) << 1) | uint8_t(mantissa >> 6);
    uint32_t const remainder = mantissa & 0x3f;
    magnitude = uint8_t(magnitude +
                        (remainder > 32 ||
                         (remainder == 32 && (magnitude & 1))));
  } else {
    magnitude = round_shift_right_rne(128 + mantissa, 6 - exponent);
  }
  magnitude = sycl::min(uint8_t(7), magnitude);
  return uint8_t(sign | magnitude);
}

// Fast path: for finite normal BF16 the encode reduces to comparing the
// magnitude against seven thresholds on the biased mantissa, which is what the
// branchless threshold sum below evaluates.
CUTLASS_DEVICE
uint8_t quantize_bf16_e2m1_rne(uint16_t bits, int scale_exponent,
                               int scale_bias) {
  uint8_t const sign = uint8_t((bits >> 12) & 0x8);
  int source_exponent = int((bits >> 7) & 0xff);
  uint32_t mantissa = bits & 0x7f;

  if (source_exponent > 0 && source_exponent < 255) {
    int const scaled_bits = int(bits & 0x7fff) - scale_bias;
    uint8_t const magnitude =
        uint8_t(scaled_bits > 0x3e80) +
        uint8_t(scaled_bits >= 0x3f40) +
        uint8_t(scaled_bits > 0x3fa0) +
        uint8_t(scaled_bits >= 0x3fe0) +
        uint8_t(scaled_bits > 0x4020) +
        uint8_t(scaled_bits >= 0x4060) +
        uint8_t(scaled_bits > 0x40a0);
    return uint8_t(sign | magnitude);
  }

  // Denormals, zero, inf and NaN fall back to the reference path.
  int exponent;
  if (source_exponent == 0) {
    if (mantissa == 0) {
      return sign;
    }
    int const leading_bit = 31 - sycl::clz(mantissa);
    exponent = leading_bit - 133 - scale_exponent;
    mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
  } else {
    exponent = source_exponent - 127 - scale_exponent;
  }
  uint8_t magnitude;
  if (exponent >= 0) {
    magnitude = uint8_t((exponent + 1) << 1) | uint8_t(mantissa >> 6);
    uint32_t const remainder = mantissa & 0x3f;
    magnitude = uint8_t(magnitude +
                        (remainder > 32 ||
                         (remainder == 32 && (magnitude & 1))));
  } else {
    magnitude = round_shift_right_rne(128 + mantissa, 6 - exponent);
  }
  magnitude = sycl::min(uint8_t(7), magnitude);
  return uint8_t(sign | magnitude);
}

// Two elements per call. DPC++ 2026.2+ converts finite normal values with the
// hardware BF16->E2M1 instruction (RNE, saturating to +-6; measured
// bit-exact against the scalar reference on CRI). The Clamp* variant exists
// only in internal pre-2026.3 compiler builds and is not declared by public
// releases, so it must not be referenced; older toolchains
// take the scalar RNE below, which handles signs of zero, denormals, and
// out-of-range exponents bit-exactly (RNE).
CUTLASS_DEVICE
uint8_t quantize_bf16_pair_e2m1_rne(uint16_t bits0, uint16_t bits1,
                                    int scale_exponent) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__INTEL_LLVM_COMPILER) && \
    __INTEL_LLVM_COMPILER >= 20260200
  int const source_exponent0 = int((bits0 >> 7) & 0xff);
  int const source_exponent1 = int((bits1 >> 7) & 0xff);
  int const exponent0 = source_exponent0 - scale_exponent;
  int const exponent1 = source_exponent1 - scale_exponent;
  if (source_exponent0 > 0 && source_exponent0 < 255 &&
      source_exponent1 > 0 && source_exponent1 < 255 &&
      exponent0 > 0 && exponent0 < 255 &&
      exponent1 > 0 && exponent1 < 255) {
    uint16_t const scaled0 =
        uint16_t((bits0 & 0x807f) | (exponent0 << 7));
    uint16_t const scaled1 =
        uint16_t((bits1 & 0x807f) | (exponent1 << 7));
    sycl::detail::fp4_bfloat16_vec2 values{
        sycl::bit_cast<__bf16>(scaled0), sycl::bit_cast<__bf16>(scaled1)};
    return __builtin_spirv_ConvertBF16ToE2M1INTEL(values);
  }
#endif
  return uint8_t(quantize_bf16_e2m1_rne(bits0, scale_exponent) |
                 (quantize_bf16_e2m1_rne(bits1, scale_exponent) << 4));
}

CUTLASS_DEVICE
int e8m0_scale_exponent_from_amax(uint16_t amax_bits) {
  int scale_exponent = 0;
  if (amax_bits != 0) {
    int source_exponent = int(amax_bits >> 7);
    int mantissa = int(amax_bits & 0x7f);
    if (source_exponent == 0) {
      int const leading_bit = 31 - sycl::clz(uint32_t(mantissa));
      source_exponent = leading_bit - 133;
      mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
    } else {
      source_exponent -= 127;
    }
    // UOS (Qmax = 7.25 = 4 * 1.8125): mantissa > 104 (= 128 * 0.8125)
    // Minimizes global MXFP4 quantization error, avoiding small-value underflow.
    scale_exponent = source_exponent - 2 + int(mantissa > 104);
    scale_exponent = sycl::clamp(scale_exponent, -127, 127);
  }
  return scale_exponent;
}

CUTLASS_DEVICE
uint16_t bf16_rne_bits(float x) {
  uint32_t const u = sycl::bit_cast<uint32_t>(x);
  uint32_t const bias = 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t((u + bias) >> 16);
}

constexpr float kHadamardNorm128 = 0x1.6a09e6p-4f;

CUTLASS_DEVICE
int e8m0_scale_exponent_from_bf16_magnitude(uint16_t amax_bits) {
  if (amax_bits == 0) {
    return 0;
  }
  int source_exponent = int(amax_bits >> 7);
  int mantissa = int(amax_bits & 0x7f);
  if (source_exponent == 0) {
    int const leading_bit = 31 - sycl::clz(uint32_t(mantissa));
    source_exponent = leading_bit - 133;
    mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
  } else {
    source_exponent -= 127;
  }
  // UOS (Qmax = 7.25 = 4 * 1.8125): mantissa > 104 (= 128 * 0.8125)
  int const scale_exponent = source_exponent - 2 + int(mantissa > 104);
  return sycl::clamp(scale_exponent, -127, 127);
}

template <class GetBits>
CUTLASS_DEVICE
void quant_group32_bf16_core(GetBits get_bits,
                             sycl::vec<uint32_t, 4>& packed,
                             uint8_t& scale_byte) {
  uint16_t amax_bits = 0;
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    uint16_t const magnitude = uint16_t(get_bits(i) & 0x7fff);
    amax_bits = sycl::max(amax_bits, magnitude);
  }
  int const scale_exponent = e8m0_scale_exponent_from_bf16_magnitude(amax_bits);
  int const scale_bias = scale_exponent * 128;
  scale_byte = uint8_t(scale_exponent + 127);
  CUTE_UNROLL
  for (int w = 0; w < 4; ++w) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      word |= uint32_t(quantize_bf16_e2m1_rne(get_bits(w * 8 + i),
                                              scale_exponent, scale_bias))
              << (i * 4);
    }
    packed[w] = word;
  }
}

CUTLASS_DEVICE
void quant_group32_rotated_bf16_tail(float const (&y)[kGroupSize],
                                     sycl::vec<uint32_t, 4>& packed,
                                     uint8_t& scale_byte) {
  uint16_t rounded[kGroupSize];
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    rounded[i] = bf16_rne_bits(y[i]);
  }
  quant_group32_bf16_core([&](int i) { return rounded[i]; }, packed,
                          scale_byte);
}

CUTLASS_DEVICE
float pow2_exponent(int scale_exponent) {
  return sycl::bit_cast<float>(uint32_t(scale_exponent + 127) << 23);
}

CUTLASS_DEVICE
uint8_t quantize_e2m1_threshold_fp32(float value, int scale_exponent) {
  uint8_t const sign = sycl::signbit(value) ? 0x8u : 0x0u;
  float const a = sycl::fabs(value);
  float const s = pow2_exponent(scale_exponent);
  if (a <= 0.2509765625f * s) return uint8_t(sign | 0u);
  if (a < 0.748046875f * s) return uint8_t(sign | 1u);
  if (a <= 1.25390625f * s) return uint8_t(sign | 2u);
  if (a < 1.74609375f * s) return uint8_t(sign | 3u);
  if (a <= 2.5078125f * s) return uint8_t(sign | 4u);
  if (a < 3.4921875f * s) return uint8_t(sign | 5u);
  if (a <= 5.015625f * s) return uint8_t(sign | 6u);
  return uint8_t(sign | 7u);
}

CUTLASS_DEVICE
bool rotated_bf16_threshold_domain(float const (&y)[kGroupSize],
                                   int& scale_exponent) {
  float amax = 0.0f;
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    if (!sycl::isfinite(y[i])) {
      return false;
    }
    amax = sycl::fmax(amax, sycl::fabs(y[i]));
  }
  uint16_t const amax_bits = uint16_t(bf16_rne_bits(amax) & 0x7fff);
  if (amax_bits >= 0x7f80) {
    return false;
  }
  scale_exponent = e8m0_scale_exponent_from_bf16_magnitude(amax_bits);
  if (scale_exponent < -124 || scale_exponent > 125) {
    return false;
  }
  float const rounded_amax = sycl::bit_cast<float>(uint32_t(amax_bits) << 16);
  // UOS (Qmax = 7.25): valid for rounded_amax <= 7.25 * 2^s
  return rounded_amax <= 7.25f * pow2_exponent(scale_exponent);
}

// Quantize one rotated group with the composite-threshold rule; see
// rotated_bf16_threshold_domain for the domain and the fallback contract.
CUTLASS_DEVICE
void quant_group32_rotated_bf16_threshold_tail(float const (&y)[kGroupSize],
                                               sycl::vec<uint32_t, 4>& packed,
                                               uint8_t& scale_byte) {
  int scale_exponent = 0;
  if (!rotated_bf16_threshold_domain(y, scale_exponent)) {
    quant_group32_rotated_bf16_tail(y, packed, scale_byte);
    return;
  }
  scale_byte = uint8_t(scale_exponent + 127);
  CUTE_UNROLL
  for (int w = 0; w < 4; ++w) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      word |= uint32_t(quantize_e2m1_threshold_fp32(y[w * 8 + i],
                                                    scale_exponent))
              << (i * 4);
    }
    packed[w] = word;
  }
}

struct HmtMxFp4PairCodec {
  static constexpr int bytes_per_group = 16;
  CUTLASS_DEVICE static void encode(float const (&values)[32], uint8_t* payload,
                                    uint8_t* scale) {
    uint16_t bits[kGroupSize];
    uint16_t amax = 0;
    CUTE_UNROLL
    for (int i = 0; i < kGroupSize; ++i) {
      bits[i] = bf16_rne_bits(values[i]);
      amax = sycl::max(amax, uint16_t(bits[i] & 0x7fff));
    }
    int const exponent = e8m0_scale_exponent_from_bf16_magnitude(amax);
    *scale = uint8_t(exponent + 127);
    sycl::vec<uint32_t, 4> packed;
    CUTE_UNROLL
    for (int w = 0; w < 4; ++w) {
      uint32_t word = 0;
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        int const j = w * 8 + i * 2;
        word |= uint32_t(quantize_bf16_pair_e2m1_rne(bits[j], bits[j + 1], exponent))
                << (i * 8);
      }
      packed[w] = word;
    }
    *reinterpret_cast<sycl::vec<uint32_t, 4>*>(payload) = packed;
  }
};

struct HmtMxFp4Codec {
  using LongPair = HmtMxFp4PairCodec;
  static constexpr int bytes_per_group = 16;
  CUTLASS_DEVICE static void encode(float const (&values)[32], uint8_t* payload,
                                    uint8_t* scale) {
    sycl::vec<uint32_t, 4> packed;
    quant_group32_rotated_bf16_threshold_tail(values, packed, *scale);
    *reinterpret_cast<sycl::vec<uint32_t, 4>*>(payload) = packed;
  }
};

// ---------------------------------------------------------------------------
// Cooperative Q/K quantizer: the kLanes groups of one head_dim row are owned
// by kLanes consecutive work-items, which land in one sub-group -- the layout
// the cross-lane Hadamard butterflies need.
//
// Convergence: THE OPERATOR NEVER RETURNS EARLY. Out-of-range work-items clamp
// to group 0 and have only their store masked, so every lane of a sub-group
// reaches the collectives. A sub-group collective with a missing participant is
// a deadlock, not a slower path.
// ---------------------------------------------------------------------------
// KImage: the operand is K, stored as the register image of the QK B operand
// (per 16-key group: row = head_dim dword, column = key), which the V3 pure
// long-KV mainloop reads with plain 16-row block loads. Twin only names a
// second identical instantiation (see QuantizeMxQkCoopImagePairFunctor).
template <class DstElement, class ElementScale, Transform kTransform,
          bool KImage = false, int Twin = 0>
struct QuantizeMxQkCoopFunctor {
  static_assert(sizeof_bits_v<DstElement> == 4,
                "the Q/K quantizer is MXFP4 (E2M1) only");
  static constexpr int kChunks = kGroupSize / 4;   // 8 x 64-bit loads
  static constexpr int kLanes = 4;
  static constexpr int kFwhtLocalStages = 5;
  static constexpr int kFwhtCrossStages = 2;

  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  int dim0, dim1, dim2;
  int blocks;
  int64_t op_s0, op_s1, op_s2;
  int64_t sc_s0, sc_s1, sc_s2;
  SourceStrides src;
  int src_seq_len;
  size_t total_groups;
  int const* head_map = nullptr;
  // Sign flips for Transform::Rh128 only; ignored otherwise.
  float const* rot_signs = nullptr;
  uint32_t const* rot_mask = nullptr;

  int64_t src_offset(int mn, int k, int h) const {
    return mn * src.s0 + k * src.s1 + h * src.s2;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<32>,
                              DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    (*this)(item, item.get_global_id(0));
  }

  // `gid` is this operand's group index; a pair functor supplies it after
  // removing the other operand's offset, so it may run past total_groups.
  void operator()(sycl::nd_item<1> item, size_t gid) const {
    bool const active = gid < total_groups;
    size_t const safe = active ? gid : 0;

    int const lane = int(safe % size_t(kLanes));
    int const mn = int((safe / size_t(kLanes)) % size_t(dim0));
    int const h = int((safe / size_t(kLanes)) / size_t(dim0));
    int const begin = lane * kGroupSize;
    int const end = sycl::min(begin + kGroupSize, dim1);

    uint64_t raw[kChunks];
    CUTE_UNROLL
    for (int c = 0; c < kChunks; ++c) {
      uint64_t source = 0;
      int const k = begin + c * 4;
      if (k < end && mn < src_seq_len) {
        source = *reinterpret_cast<uint64_t const*>(
            src_buffer + src_offset(mn, k, head_map ? head_map[h] : h));
      }
      raw[c] = source;
    }

    sycl::vec<uint32_t, 4> packed(0u);
    uint8_t scale_byte = 0;

    {
      float v[kGroupSize];
      CUTE_UNROLL
      for (int c = 0; c < kChunks; ++c) {
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          v[c * 4 + i] =
              float(bfloat16_t::bitcast(uint16_t(raw[c] >> (i * 16))));
        }
      }

      // Sign flips come first for rh128, exactly as the V2 MXFP8 quantizer
      // does them: negate, then transform. hmt has no sign table at all.
      if constexpr (kTransform == Transform::Rh128) {
        CUTE_UNROLL
        for (int i = 0; i < kGroupSize; ++i) {
          v[i] *= rot_signs[begin + i];
        }
      }

      if constexpr (kTransform != Transform::None) {
        // H_D = H_32 (x) H_L over index = lane*kGroupSize + i, so the first
        // kFwhtLocalStages stages pair values inside the lane and the
        // remaining kFwhtCrossStages pair whole lanes at the same offset.
        CUTE_UNROLL
        for (int stage = 0; stage < kFwhtLocalStages; ++stage) {
          int const hbit = 1 << stage;
          CUTE_UNROLL
          for (int i = 0; i < kGroupSize; ++i) {
            if ((i & hbit) == 0) {
              float const a = v[i];
              float const b = v[i ^ hbit];
              v[i] = a + b;
              v[i ^ hbit] = a - b;
            }
          }
        }
        {
          auto sg = item.get_sub_group();
          int const sg_lane = int(sg.get_local_id()[0]);
          CUTE_UNROLL
          for (int stage = 0; stage < kFwhtCrossStages; ++stage) {
            int const lane_h = 1 << stage;
            int const partner = sg_lane ^ lane_h;
            bool const is_low = (lane & lane_h) == 0;
            CUTE_UNROLL
            for (int i = 0; i < kGroupSize; ++i) {
              float const other = sycl::select_from_group(sg, v[i], partner);
              v[i] = is_low ? (v[i] + other) : (other - v[i]);
            }
          }
        }
        CUTE_UNROLL
        for (int i = 0; i < kGroupSize; ++i) {
          v[i] *= kHadamardNorm128;
        }

        quant_group32_rotated_bf16_threshold_tail(v, packed, scale_byte);
      } else {
        // No transform: round the group to BF16 and encode that directly, which
        // is the same domain the rotation path lands in after normalizing.
        quant_group32_rotated_bf16_tail(v, packed, scale_byte);
      }
    }

    if (active) {
      scale_buffer[mn * sc_s0 + (begin / kGroupSize) * sc_s1 + h * sc_s2] =
          ElementScale::bitcast(scale_byte);
      int64_t const byte_offset = (mn * op_s0 + begin * op_s1 + h * op_s2) / 2;
      if constexpr (KImage) {
        uint8_t* const group = reinterpret_cast<uint8_t*>(dst_buffer) +
                               ((mn & ~15) * op_s0 + h * op_s2) / 2 +
                               (mn & 15) * 4;
        CUTE_UNROLL
        for (int w = 0; w < 4; ++w) {
          *reinterpret_cast<uint32_t*>(group + (lane * 4 + w) * (op_s0 / 2)) =
              packed[w];
        }
        return;
      }
      *reinterpret_cast<sycl::vec<uint32_t, 4>*>(
          reinterpret_cast<uint8_t*>(dst_buffer) + byte_offset) = packed;
    }
  }
};

// Q and K in one cooperative launch: global ids [0, groups) are Q,
// [groups, 2*groups) are K, and the rounded-up tail past 2*groups is K's
// masked tail.
//
// The operand is chosen by SELECTING the functor, not by branching into two
// calls, so every work-item of a sub-group runs the same collectives whichever
// operand it owns. `groups` is a multiple of kLanes, so the Q/K boundary never
// splits a row.
template <class Functor>
struct QuantizeMxQkCoopPairFunctor {
  Functor q, k;
  size_t groups;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return q.get(sycl::ext::oneapi::experimental::properties_tag{});
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t const gid = item.get_global_id(0);
    bool const is_k = gid >= groups;
    Functor const operand = is_k ? k : q;
    operand(item, is_k ? gid - groups : gid);
  }
};

// The pair launch with K stored as a register image. Q and K are different
// functor types here, so the operand is a branch: `groups` is a multiple of
// the work-group size (64-row padded sequences), so a sub-group never mixes
// operands. Q runs a twin instantiation of the functor: sharing the default
// one would give its operator() another caller, and the device compiler then
// generates different code for the default kernels.
template <class QFunctor, class KFunctor>
struct QuantizeMxQkCoopImagePairFunctor {
  QFunctor q;
  KFunctor k;
  size_t groups;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return q.get(sycl::ext::oneapi::experimental::properties_tag{});
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t const gid = item.get_global_id(0);
    if (gid >= groups) {
      k(item, gid - groups);
    } else {
      q(item, gid);
    }
  }
};

// Kernel-name tags. The transform and element types are part of the name, so
// the three transform modes never collide in SYCL integration metadata.
template <Transform kTransform, class...>
class QuantizeMxQkCoopKernel;
template <Transform kTransform, class...>
class QuantizeMxQkCoopPairKernel;
// Kernel-name tag of the variants that store K or V as a register image.
class RegisterImage;

// Launch the cooperative Q/K quantizer. The global range is rounded up to a
// whole work-group so every sub-group is complete.
template <Transform kTransform, bool KImage = false, class DstElement,
          class ElementScale>
void launch_qk_coop(sycl::queue& queue, DstElement* dst_buffer,
                    bfloat16_t const* src_buffer, ElementScale* scale_buffer,
                    int dim0, int dim1, int dim2, int blocks, int64_t op_s0,
                    int64_t op_s1, int64_t op_s2, int64_t sc_s0, int64_t sc_s1,
                    int64_t sc_s2, SourceStrides src, int src_seq_len,
                    size_t groups, int const* head_map = nullptr,
                    float const* rot_signs = nullptr,
                    uint32_t const* rot_mask = nullptr) {
  constexpr int kWorkGroupSize = 256;
  size_t const rounded =
      ((groups + kWorkGroupSize - 1) / kWorkGroupSize) * kWorkGroupSize;
  QuantizeMxQkCoopFunctor<DstElement, ElementScale, kTransform, KImage> func{
      dst_buffer, src_buffer, scale_buffer, dim0, dim1, dim2, blocks,
      op_s0,      op_s1,       op_s2,       sc_s0, sc_s1, sc_s2,
      src,        src_seq_len, groups,      head_map};
  func.rot_signs = rot_signs;
  func.rot_mask = rot_mask;
  using KernelName = std::conditional_t<
      KImage,
      QuantizeMxQkCoopKernel<kTransform, DstElement, ElementScale,
                             RegisterImage>,
      QuantizeMxQkCoopKernel<kTransform, DstElement, ElementScale>>;
  deepklox::nd_launch<KernelName>(
      queue, sycl::nd_range<1>(rounded, kWorkGroupSize), func);
}

// Quantize one Q or K tensor. `operand_layout` is the packed DESTINATION shape
// (seq, head_dim, heads, batch) with `scale_layout` its scale grid; source
// reads use the caller's own pitches in `src`.
template <Transform kTransform, bool KImage = false, class DstElement,
          class Layout, class ElementScale, class ScaleLayout>
void quantize_qk_from_bf16_device(sycl::queue& queue, DstElement* dst_buffer,
                                  bfloat16_t const* src_buffer,
                                  Layout operand_layout,
                                  ElementScale* scale_buffer,
                                  ScaleLayout scale_layout, SourceStrides src,
                                  int src_seq_len = 0,
                                  int const* head_map = nullptr,
                                  float const* rot_signs = nullptr,
                                  uint32_t const* rot_mask = nullptr) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const dim2 = int(size<2>(operand_layout));
  int const dim3 = int(size<3>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  size_t const groups = size_t(dim0) * blocks * dim2 * dim3;
  int64_t const op_s0 = int64_t(get<0>(operand_layout.stride()));
  int64_t const op_s1 = int64_t(get<1>(operand_layout.stride()));
  int64_t const op_s2 = int64_t(get<2>(operand_layout.stride()));
  int64_t const sc_s0 = int64_t(get<0>(scale_layout.stride()));
  int64_t const sc_s1 = int64_t(get<1>(scale_layout.stride()));
  int64_t const sc_s2 = int64_t(get<2>(scale_layout.stride()));

  launch_qk_coop<kTransform, KImage>(
      queue, dst_buffer, src_buffer, scale_buffer, dim0, dim1, dim2, blocks,
      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2, src, src_seq_len, groups,
      head_map, rot_signs, rot_mask);
}

// Quantize Q and K in one launch. The two operands share the destination shape
// and scale grid but have independent source pitches and lengths.
template <Transform kTransform, bool KImage = false, class DstElement,
          class Layout, class ElementScale, class ScaleLayout>
void quantize_qk_pair_from_bf16_device(
    sycl::queue& queue, DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src, Layout operand_layout,
    ElementScale* q_scale, ElementScale* k_scale, ScaleLayout scale_layout,
    SourceStrides q_strides, SourceStrides k_strides, int q_seq_len,
    int k_seq_len, int const* head_map = nullptr,
    float const* rot_signs = nullptr, uint32_t const* rot_mask = nullptr) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const dim2 = int(size<2>(operand_layout));
  int const dim3 = int(size<3>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  size_t const groups = size_t(dim0) * blocks * dim2 * dim3;
  int64_t const op_s0 = int64_t(get<0>(operand_layout.stride()));
  int64_t const op_s1 = int64_t(get<1>(operand_layout.stride()));
  int64_t const op_s2 = int64_t(get<2>(operand_layout.stride()));
  int64_t const sc_s0 = int64_t(get<0>(scale_layout.stride()));
  int64_t const sc_s1 = int64_t(get<1>(scale_layout.stride()));
  int64_t const sc_s2 = int64_t(get<2>(scale_layout.stride()));

  constexpr int kWorkGroupSize = 256;
  size_t const rounded =
      ((2 * groups + kWorkGroupSize - 1) / kWorkGroupSize) * kWorkGroupSize;
  if constexpr (KImage) {
    using QFunctor =
        QuantizeMxQkCoopFunctor<DstElement, ElementScale, kTransform, false, 1>;
    using KFunctor =
        QuantizeMxQkCoopFunctor<DstElement, ElementScale, kTransform, true>;
    QFunctor image_qf{q_dst, q_src, q_scale, dim0, dim1, dim2, blocks,
                      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
                      q_strides, q_seq_len, groups, head_map};
    image_qf.rot_signs = rot_signs;
    image_qf.rot_mask = rot_mask;
    KFunctor image_kf{k_dst, k_src, k_scale, dim0, dim1, dim2, blocks,
                      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
                      k_strides, k_seq_len, groups, head_map};
    image_kf.rot_signs = rot_signs;
    image_kf.rot_mask = rot_mask;
    deepklox::nd_launch<QuantizeMxQkCoopPairKernel<
        kTransform, DstElement, ElementScale, RegisterImage>>(
        queue, sycl::nd_range<1>(rounded, kWorkGroupSize),
        QuantizeMxQkCoopImagePairFunctor<QFunctor, KFunctor>{
            image_qf, image_kf, groups});
    return;
  }
  using Functor =
      QuantizeMxQkCoopFunctor<DstElement, ElementScale, kTransform>;
  Functor qf{q_dst, q_src, q_scale, dim0, dim1, dim2, blocks,
             op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
             q_strides, q_seq_len, groups, head_map};
  qf.rot_signs = rot_signs;
  qf.rot_mask = rot_mask;
  Functor kf{k_dst, k_src, k_scale, dim0, dim1, dim2, blocks,
             op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
             k_strides, k_seq_len, groups, head_map};
  kf.rot_signs = rot_signs;
  kf.rot_mask = rot_mask;
  deepklox::nd_launch<
      QuantizeMxQkCoopPairKernel<kTransform, DstElement, ElementScale>>(
      queue, sycl::nd_range<1>(rounded, kWorkGroupSize),
      QuantizeMxQkCoopPairFunctor<Functor>{qf, kf, groups});
}

// ---------------------------------------------------------------------------
// V: BF16 -> MXFP4 E2M1 + UE8M0 group scales along the SEQUENCE axis.
//
// The payload is written in the PV BDPAS copy-fragment order that the V3 pure
// FMHA mainloop's block-2D loads consume directly. That order is specific to
// this engine: the Hybrid MXFP4 engine does not use E2M1 for V at all (its V is
// MXFP8 E4M3, quantized by a different kernel), so there is no second consumer
// and no layout parameter to thread.
//
// One workgroup handles one (head, 64-column K tile): the 128x64 BF16 tile
// goes through SLM, scales are computed per (d, k/32) on the source
// coordinates, and the payload pass writes the E2M1 codes for that tile.
//
// Pad-tail sequence columns are never read (the guarded tile fill already
// wrote +0.0 bits), so both the payload and the group scale for a pad column
// are exact zeros / 127 respectively.
// ---------------------------------------------------------------------------
// Image: the tile is stored as the register image of the PV B fragment, which
// the long-KV mainloop reads with four 16-row x 64-byte block loads.
template <class DstElement, class ElementScale, bool Image = false>
struct QuantizeMxCoopVFunctor {
  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  SourceStrides src;      // caller pitches in (d, seq, head) mode order
  int64_t op_s0, op_s1, op_s2;
  int64_t sc_s0, sc_s1, sc_s2;
  int src_seq_len;
  int k_tiles, dim_h;
  // Optional slot -> original-head map (size dim_h = number of SLOTS). When
  // null, slot h reads original head h (standalone). When set (phhybrid
  // packed-main), packed slot h is filled from ORIGINAL head head_map[h]; the
  // prepacked destination stays slot-ordered (dense) in the BDPAS layout.
  int const* head_map = nullptr;
  // Store the panel's keys in the interleaved slot order consumed by the
  // fused BF16-exp P producer (see sage_v3_online_p_p_reorder.hpp). The two P
  // producers (FP32 scores / BF16 scores) expect DIFFERENT orders, so
  // `bf16_scores` selects the BF16-score one. It must match the mainloop
  // instantiation that consumes this V buffer.
  bool interleave_keys = false;
  bool bf16_scores = false;

  int src_head(int slot) const { return head_map ? head_map[slot] : slot; }

  static constexpr int kTileN = 128;
  static constexpr int kTileK = 64;
  static constexpr int kSubgroupSize = 16;
  static constexpr int kWorkgroupSize = 256;
  // SLM strides padded away from kTileN: the payload loop's fragment mapping
  // walks the tile along the SEQUENCE axis across a subgroup (two rows apart
  // per instruction), which at the natural 128-element stride is a 512 B lane
  // pitch -- every lane on the same 4 B SLM bank, serializing each load
  // 16-fold. A row stride of 130 elements (260 B: 65 mod 32 = 1 bank/lane)
  // makes those accesses bank-disjoint, and the scale array pads to 132 bytes
  // so the 132 B scale stride is bank-distinct as well. All indexing goes
  // through the padded strides, so the tile CONTENTS -- and every output
  // byte -- are identical to the unpadded layout.
  static constexpr int kTileStride = kTileN + 2;
  static constexpr int kScaleStride = kTileN + 4;
  static constexpr int kTileElements = kTileN * kTileK;
  static constexpr int kTileStorage = kTileStride * kTileK;
  static constexpr int kScalesPerTile = kTileN * (kTileK / kGroupSize);
  static constexpr int kScaleStorage = kScaleStride * (kTileK / kGroupSize);
  static constexpr int kBytesPerWorkItem = kTileElements / 2 / kWorkgroupSize;
  static_assert(kBytesPerWorkItem == 16);

  int64_t src_offset(int d, int k, int h) const {
    return int64_t(d) * src.s0 + int64_t(k) * src.s1 +
           int64_t(h) * src.s2;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        DEEPKLOX_GRF_PROP(128),
        syclex::work_group_scratch_size(
            kTileStorage * sizeof(uint16_t) +
            kScaleStorage * sizeof(uint8_t))};
  }

  void operator()(sycl::nd_item<1> item) const {
    uint16_t* tile_storage = deepklox::scratch_ptr<uint16_t>();
    uint8_t* scale_storage =
        reinterpret_cast<uint8_t*>(tile_storage + kTileStorage);
    (*this)(item, tile_storage, scale_storage);
  }

  void operator()(sycl::nd_item<1> item,
                  uint16_t* tile_storage,
                  uint8_t* scale_storage) const {
    struct alignas(16) PayloadChunk {
      uint8_t v[16];
    };
    int const local_id = int(item.get_local_linear_id());
    size_t linear_group = item.get_group_linear_id();
    int const k_tile = int(linear_group % k_tiles);
    linear_group /= k_tiles;
    int const h = int(linear_group % dim_h);

    // Tile fill: 8 consecutive head_dim elements per lane (one 16 B load,
    // one 16 B SLM store). head_dim is the unit-pitch source mode in both
    // caller layouts, the tile is D-major with kTileN a multiple of 8, and
    // every head_dim row start is 16 B aligned, so the vector never crosses
    // a sequence row. The pad guard is whole-vector (a tail row's source is
    // never read at all, matching the +0.0-bits fill of the scalar walk).
    struct alignas(16) TileVec {
      uint16_t v[8];
    };
    CUTE_UNROLL
    for (int i = 0; i < kTileElements / (kWorkgroupSize * 8); ++i) {
      int const vec = local_id + i * kWorkgroupSize;  // 8-element group id
      int const n0 = (vec * 8) % kTileN;
      int const k = (vec * 8) / kTileN;
      int const seq = k + k_tile * kTileK;
      TileVec vals{};
      if (seq < src_seq_len) {
        vals = *reinterpret_cast<TileVec const*>(
            src_buffer + src_offset(n0, seq, src_head(h)));
      }
      // Key-interleaved layout (fused BF16-exp P path): key k of the panel
      // occupies slot 2k (k < 32) or 2(k - 32) + 1, matching P bytes that
      // carry keys (q, q + 32). The scale and payload passes work on slots.
      // BF16-score P: row byte b = 4l + p carries keys 16p + 2l + e (e = 0, 1)
      // at slots 2b + e.
      int const slot =
          !interleave_keys ? k
          : bf16_scores    ? (8 * ((k & 15) >> 1) + 2 * (k >> 4) + (k & 1))
                           : (k < 32 ? 2 * k : 2 * (k - 32) + 1);
      *reinterpret_cast<TileVec*>(tile_storage + n0 + slot * kTileStride) = vals;
    }
    sycl::group_barrier(item.get_group());

    if (local_id < kScalesPerTile) {
      int const n = local_id % kTileN;
      int const block_in_tile = local_id / kTileN;
      uint16_t amax_bits = 0;
      CUTE_UNROLL
      for (int k = 0; k < kGroupSize; ++k) {
        uint16_t const bits =
            tile_storage[n + (block_in_tile * kGroupSize + k) * kTileStride];
        amax_bits = sycl::max(amax_bits, uint16_t(bits & 0x7fff));
      }
      int const scale_exponent = e8m0_scale_exponent_from_amax(amax_bits);
      uint8_t const scale_bits = uint8_t(scale_exponent + 127);
      scale_storage[n + block_in_tile * kScaleStride] = scale_bits;
      int const scale_block = k_tile * (kTileK / kGroupSize) + block_in_tile;
      int64_t const scale_offset = int64_t(n) * sc_s0 +
                                   int64_t(scale_block) * sc_s1 +
                                   int64_t(h) * sc_s2;
      scale_buffer[scale_offset] = ElementScale::bitcast(scale_bits);
    }
    sycl::group_barrier(item.get_group());

    if constexpr (Image) {
      // In the register image tile row R, byte column x (the layout below)
      // sits in load a = 2 * (x / 32) + R / 32, 8-byte-wide block
      // b = (x % 32) / 8, block row r = R % 32, at image byte
      // a * 1024 + b * 256 + r * 8 + x % 8. Each thread owns 16 contiguous
      // image bytes (block rows r, r + 1 of one block), still one 128-bit
      // store: byte 4 * nn + p holds the key pair (k0 + 2p, k0 + 2p + 1) of
      // tile element row n0 + nn (same bytes as below, host-checked over the
      // 4096 slots).
      int const xq = local_id & 3;         // 16-byte column of the tile row
      int const j = (local_id >> 2) & 31;  // tile row pair: R = 2j, 2j + 1
      int const hb = local_id >> 7;        // 8-byte half of the column
      int const n0 =
          16 * (xq & 1) + 64 * (xq >> 1) + 32 * (j >> 4) + 4 * (j & 3);
      int const k0 = 8 * ((j >> 2) & 3) + 32 * hb;
      uint32_t rows[8][2];
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        uint16_t const* const row = tile_storage + n0 + (k0 + i) * kTileStride;
        rows[i][0] = *reinterpret_cast<uint32_t const*>(row);
        rows[i][1] = *reinterpret_cast<uint32_t const*>(row + 2);
      }
      uint8_t const* const scales = scale_storage + n0 + hb * kScaleStride;
      int const se[4] = {int(scales[0]) - 127, int(scales[1]) - 127,
                         int(scales[2]) - 127, int(scales[3]) - 127};
      PayloadChunk out{};
      CUTE_UNROLL
      for (int m = 0; m < 16; ++m) {
        int const nn = m >> 2;
        int const shift = 16 * (nn & 1);
        int const i = 2 * (m & 3);
        out.v[m] = quantize_bf16_pair_e2m1_rne(
            uint16_t(rows[i][nn >> 1] >> shift),
            uint16_t(rows[i + 1][nn >> 1] >> shift), se[nn]);
      }
      int const x = 16 * xq + 8 * hb;
      int const reg = (2 * (x >> 5) + (j >> 4)) * 1024 +
                      ((x & 31) >> 3) * 256 + (j & 15) * 16;
      *reinterpret_cast<PayloadChunk*>(
          reinterpret_cast<uint8_t*>(dst_buffer) +
          (int64_t(k_tile) * kTileK * op_s1 + int64_t(h) * op_s2) / 2 + reg) =
          out;
      return;
    }

    // Prepacked payload pass. The BDPAS copy-fragment destination map (the
    // TiledCopyV/TiledMMAPV partition the FMHA mainloop builds its loads
    // from) enumerates bit-exactly to the closed form below -- derived by
    // host-side dump of the live typedef chain over every (work_item, lane,
    // byte) slot of the 128x64 tile and exhaustively re-checked against the
    // dump (0/4096 mismatches; tools live beside this repo checkout). Each
    // thread therefore owns one 16 B chunk of the 4 KiB tile: 16 contiguous
    // destination bytes [16*chunk, 16*chunk+16), written as a single 128-bit
    // store. Byte m reads tile elements (nbase + dn, k) and
    // (nbase + dn, k + 1), k = 8*(b >> 2) + (i & 7) + 32*(i >> 3),
    // i = 2*(m & 3) + 8*(m >> 3), dn = (m >> 2) & 1 -- so a u32 SLM load at
    // the even-aligned column pair (nbase, nbase+1) covers both dn halves,
    // and the group scale is one of four preloaded bytes selected by
    // (dn, m >> 3). Every quantized byte is the identical pair-call over the
    // identical source elements as the fragment-algebra loop it replaces.
    int const chunk = local_id;  // [0, kWorkgroupSize)
    int const q = chunk & 7;
    int const bb = (chunk >> 3) & 15;
    int const nbase = 2 * ((q >> 2) & 1) + 16 * (q & 1) +
                      64 * ((q >> 1) & 1) + 32 * (chunk >> 7) + 4 * (bb & 3);
    int const kbase = 8 * (bb >> 2);
    uint32_t rows[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
      int const k = kbase + (i & 7) + 32 * (i >> 3);
      rows[i] = *reinterpret_cast<uint32_t const*>(
          tile_storage + nbase + k * kTileStride);
    }
    int const se[4] = {
        int(scale_storage[nbase]) - 127,
        int(scale_storage[nbase + 1]) - 127,
        int(scale_storage[nbase + kScaleStride]) - 127,
        int(scale_storage[nbase + kScaleStride + 1]) - 127,
    };
    PayloadChunk out{};
    CUTE_UNROLL
    for (int m = 0; m < 16; ++m) {
      int const dn = (m >> 2) & 1;
      int const shift = 16 * dn;
      int const i = 2 * (m & 3) + 8 * (m >> 3);
      out.v[m] = quantize_bf16_pair_e2m1_rne(
          uint16_t(rows[i] >> shift), uint16_t(rows[i + 1] >> shift),
          se[2 * (m >> 3) + dn]);
    }
    *reinterpret_cast<PayloadChunk*>(
        reinterpret_cast<uint8_t*>(dst_buffer) +
        (int64_t(k_tile) * kTileK * op_s1 + int64_t(h) * op_s2) / 2 +
        16 * chunk) = out;
  }
};

// This launch must not be instantiated on CuTe geometry types: the two query
// tile variants share the same V arithmetic, captures, and 128x64 tile map.
template <class...>
class QuantizeMxCoopVKernel;

template <class DstElement, class ElementScale, bool Image = false>
void launch_v_coop(
    sycl::queue& queue,
    DstElement* dst_buffer,
    bfloat16_t const* src_buffer,
    ElementScale* scale_buffer,
    SourceStrides src,
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    int64_t sc_s0, int64_t sc_s1, int64_t sc_s2,
    int src_seq_len,
    int k_tiles, int dim_h,
    int const* head_map, bool interleave_keys = false,
    bool bf16_scores = false) {
  using Functor = QuantizeMxCoopVFunctor<DstElement, ElementScale, Image>;
  using KernelName = std::conditional_t<
      Image, QuantizeMxCoopVKernel<DstElement, ElementScale, RegisterImage>,
      QuantizeMxCoopVKernel<DstElement, ElementScale>>;
#if defined(__INTEL_SYCL_USE_INTEGRATION_HEADERS) && !defined(__SYCL_DEVICE_ONLY__)
  // An unspecialized KernelInfo silently returns an empty name and zero
  // parameters. Reject that at build time instead of passing it to libsycl.
  static_assert(sycl::detail::KernelInfo<KernelName>::getName()[0] != '\0' &&
                    sycl::detail::KernelInfo<KernelName>::getNumParams() > 0,
                "MXFP4 V kernel is missing SYCL integration metadata");
#endif
  size_t const workgroups = size_t(dim_h) * k_tiles;
  deepklox::nd_launch<KernelName>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(workgroups * Functor::kWorkgroupSize),
                        sycl::range<1>(Functor::kWorkgroupSize)),
      Functor{dst_buffer, src_buffer, scale_buffer, src,
              op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
              src_seq_len, k_tiles, dim_h, head_map, interleave_keys,
              bf16_scores});
}

template <class DstElement, class Layout, class ElementScale,
          class ScaleLayout, bool Image = false>
void quantize_v_from_bf16_device(
    sycl::queue& queue,
    DstElement* dst_buffer,
    bfloat16_t const* src_buffer,
    Layout operand_layout,
    ElementScale* scale_buffer,
    ScaleLayout scale_layout,
    SourceStrides src,
    int src_seq_len,
    int const* head_map = nullptr, bool interleave_keys = false,
    bool bf16_scores = false) {
  using Functor = QuantizeMxCoopVFunctor<DstElement, ElementScale, Image>;
  static_assert(sizeof_bits_v<DstElement> == 4);
  int const dim_h = int(size<2>(operand_layout));
  int const k_tiles = int(size<1>(operand_layout)) / Functor::kTileK;
  int64_t const op_s0 = int64_t(get<0>(operand_layout.stride()));
  int64_t const op_s1 = int64_t(get<1>(operand_layout.stride()));
  int64_t const op_s2 = int64_t(get<2>(operand_layout.stride()));
  int64_t const sc_s0 = int64_t(get<0>(scale_layout.stride()));
  int64_t const sc_s1 = int64_t(get<1>(scale_layout.stride()));
  int64_t const sc_s2 = int64_t(get<2>(scale_layout.stride()));
  launch_v_coop<DstElement, ElementScale, Image>(
      queue, dst_buffer, src_buffer, scale_buffer, src,
      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
      src_seq_len, k_tiles, dim_h, head_map, interleave_keys, bf16_scores);
}

// ---------------------------------------------------------------------------
// Generic MX quantizer: one kernel, both precisions.
//
// `DstElement` selects the payload precision, so MXFP4 (E2M1) and MXFP8 (E4M3)
// share ONE implementation instead of one per engine per precision. The two
// branches differ only in the per-value encoder and in the group shape:
//
//   E2M1 (4-bit)  one value per work-item along the group axis, amax over 32
//                 consecutive elements -> scale_exponent, 8 codes per store.
//   E4M3 (8-bit)  four values per work-item, amax per value (each row carries
//                 its own scale), hardware RNE convert.
//
// This is the fastest of the three E2M1 Q/K implementations that used to exist
// (measured 0.61 ms vs 1.64 ms for the pure-engine one at H40/S8192/D128), and
// it produces byte-identical output for both.
// ---------------------------------------------------------------------------

// Source pitches for the three operand modes of a BF16 quantization input.
// Only the SOURCE (user) tensor is affected: the packed MX code grid and the
// UE8M0 scale grid the consumer reads stay HND-ordered, so a strided source is
// the entire layout-dependent part of a quantization launch. Q/K walk
// mode0 = sequence, mode1 = head_dim; V walks the transposed mode0 = head_dim,
// mode1 = sequence. The 64-bit loads below always cover 4 contiguous head_dim
// elements, so the head_dim pitch must be 1 (validated by the caller) and an
// NHD [B,S,H,D] input therefore only changes the sequence and head pitches.

// E4M3 conversion via the SYCL-native fp8 type: a single hardware instruction
// on Xe3P (RNE, saturates to 448). The scaled value must arrive in native bf16
// so the compiler emits the direct bf16->E4M3 convert without float promotion.
using SyclBf16 = sycl::ext::oneapi::bfloat16;
using SyclFp8E4M3 = sycl::ext::oneapi::experimental::fp8_e4m3;

CUTLASS_DEVICE
uint8_t to_e4m3_hw(SyclBf16 x) {
  return static_cast<uint8_t>(SyclFp8E4M3(x).vals[0]);
}

// KImage (E2M1 only): as in QuantizeMxQkCoopFunctor.
template <class DstElement, class Layout, class ElementScale, class ScaleLayout,
          bool KImage = false>
struct QuantizeMxFunctor {
  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  int dim0, dim1, dim2;
  int blocks, work_dim0;
  int64_t op_s0, op_s1, op_s2;
  int64_t sc_s0, sc_s1, sc_s2;
  float lowp_max;
  // Source addressing: element (mode0, mode1, mode2) of the source BF16 tensor
  // lives at mode0*src.s0 + mode1*src.s1 + mode2*src.s2, where `src` carries
  // the caller's logical pitches (that is how an NHD source is expressed).
  // Rows at or past `src_seq_len` are treated as the literal 0.0f a padding
  // pass would have written: 0x0000 bits with an all-zero group yields code
  // 0x00 and scale 127, so the pad tail is emitted rather than staged.
  SourceStrides src;
  int src_seq_len = 0;
  int const* head_map = nullptr;
  bool k_image = false;

  int src_head(int slot) const { return head_map ? head_map[slot] : slot; }

  int64_t src_offset(int mn, int k, int h) const {
    return mn * src.s0 + k * src.s1 + h * src.s2;
  }

  // The fastest grid axis always carries the row work, so one work-group walks
  // a contiguous run of ONE head's rows. Which axis that is depends on how much
  // of a row a single lane consumes:
  //
  //   E2M1 (4-bit)  id = (row x block flattened, head, -)
  //     A lane reads the whole 64 B group, so 64 lanes of a work-group cover
  //     4 KB of one head's rows -- a fully sequential stream.  This is what
  //     puts the kernel at DRAM bandwidth.
  //
  //   E4M3 (8-bit)  id = (head, row-group, block)
  //     A lane reads only 8 B per k step, so a work-group spanning rows would
  //     issue 64 scattered 8 B accesses.  Here the block rides the slow axis and
  //     the head the fast one.
  //
  // Do NOT move HEAD onto the fastest axis for the 4-bit case: 64 lanes then
  // cover 64 groups from 64 DIFFERENT heads, which on NHD are H*D apart, so
  // the accesses scatter.
  static constexpr bool kFlattenRows = sizeof_bits_v<DstElement> == 4;

  void operator()(sycl::id<3> id) const {
    constexpr int values_per_work_item = sizeof_bits_v<DstElement> == 8 ? 4 : 1;
    int work = 0;
    int h = 0;
    int block = 0;
    if constexpr (kFlattenRows) {
      work = int(id[0]);
      h = int(id[1]);
      if (work >= work_dim0 * blocks) return;
      block = work % blocks;
      work /= blocks;
    } else {
      h = int(id[0]);
      work = int(id[1]);
      block = int(id[2]);
      if (work >= work_dim0) return;
    }
    int const mn_base = work * values_per_work_item;
    int const begin = block * kGroupSize;
    int const end = sycl::min(begin + kGroupSize, dim1);

    if constexpr (sizeof_bits_v<DstElement> == 4) {
      int const mn = mn_base;
      // Read the group ONCE with four 128-bit loads and reuse the registers for
      // both the amax and the payload pass. Reading it twice (or in 64-bit
      // pieces) costs ~30% on the large-sequence shapes, which are DRAM bound.
      // head_dim is the unit-pitch mode, so the 32-element group is 64
      // contiguous bytes and every group start is 16 B aligned.
      struct alignas(16) SourceWords {
        uint64_t w[2];
      };
      uint64_t sources[kGroupSize / 4];
      uint16_t amax_bits = 0;
      if (mn < src_seq_len) {
        auto const* const group = reinterpret_cast<SourceWords const*>(
            src_buffer + src_offset(mn, begin, src_head(h)));
        CUTE_UNROLL
        for (int vec = 0; vec < kGroupSize / 8; ++vec) {
          SourceWords const loaded = group[vec];
          CUTE_UNROLL
          for (int half = 0; half < 2; ++half) {
            uint64_t const source = loaded.w[half];
            sources[vec * 2 + half] = source;
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
              uint16_t const magnitude = uint16_t(source >> (i * 16)) & 0x7fff;
              amax_bits = sycl::max(amax_bits, magnitude);
            }
          }
        }
      } else {
        // Pad row: +0.0 bits, which encodes to code 0 with scale 127.
        CUTE_UNROLL
        for (int w = 0; w < kGroupSize / 4; ++w) sources[w] = uint64_t(0);
      }

      int scale_exponent = 0;
      if (amax_bits != 0) {
        int source_exponent = int(amax_bits >> 7);
        int mantissa = int(amax_bits & 0x7f);
        if (source_exponent == 0) {
          int const leading_bit = 31 - sycl::clz(uint32_t(mantissa));
          source_exponent = leading_bit - 133;
          mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
        } else {
          source_exponent -= 127;
        }
        // UOS (Qmax = 7.25 = 4 * 1.8125): mantissa > 104 (= 128 * 0.8125)
        scale_exponent = source_exponent - 2 + int(mantissa > 104);
        scale_exponent = sycl::clamp(scale_exponent, -127, 127);
      }
      scale_buffer[mn * sc_s0 + block * sc_s1 + h * sc_s2] =
          ElementScale::bitcast(uint8_t(scale_exponent + 127));

      // Encode with the hardware BF16->E2M1 pair convert, then write the whole
      // 32-element group as ONE 16 B store. The scalar per-element threshold
      // form costs roughly twice as much at large S, where this kernel is
      // DRAM bound and the store count matters as much as the traffic.
      struct alignas(16) PackedWords {
        uint32_t v[kGroupSize / 8];
      };
      PackedWords out{};
      CUTE_UNROLL
      for (int w = 0; w < kGroupSize / 8; ++w) {
        uint64_t const lo = sources[w * 2];
        uint64_t const hi = sources[w * 2 + 1];
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
          out.v[w] |= uint32_t(quantize_bf16_pair_e2m1_rne(
                          uint16_t(lo >> (i * 32)),
                          uint16_t(lo >> (i * 32 + 16)), scale_exponent))
                      << (i * 8);
          out.v[w] |= uint32_t(quantize_bf16_pair_e2m1_rne(
                          uint16_t(hi >> (i * 32)),
                          uint16_t(hi >> (i * 32 + 16)), scale_exponent))
                      << ((i + 2) * 8);
        }
      }
      int64_t const offset = mn * op_s0 + begin * op_s1 + h * op_s2;
      if constexpr (KImage) {
        if (k_image) {
          uint8_t* const group = reinterpret_cast<uint8_t*>(dst_buffer) +
                                 ((mn & ~15) * op_s0 + h * op_s2) / 2 +
                                 (mn & 15) * 4;
          CUTE_UNROLL
          for (int w = 0; w < kGroupSize / 8; ++w) {
            *reinterpret_cast<uint32_t*>(
                group + (block * 4 + w) * (op_s0 / 2)) = out.v[w];
          }
          return;
        }
      }
      *reinterpret_cast<PackedWords*>(
          reinterpret_cast<uint8_t*>(dst_buffer) + offset / 2) = out;
    } else {
      int const mn = mn_base;
      float amax[values_per_work_item] = {};
      for (int k = begin; k < end; ++k) {
        uint64_t source = 0;
        // Tail boundary is per SEQUENCE (mode1) for the V transposed layout.
        if (k < src_seq_len) {
          source = *reinterpret_cast<uint64_t const*>(
              src_buffer + src_offset(mn, k, src_head(h)));
        }
        CUTE_UNROLL
        for (int i = 0; i < values_per_work_item; ++i) {
          bfloat16_t const value =
              bfloat16_t::bitcast(uint16_t(source >> (i * 16)));
          amax[i] = sycl::fmax(amax[i], sycl::fabs(float(value)));
        }
      }

      int scale_exponent[values_per_work_item];
      // 2^(-scale_exponent) in bf16 bits, exact for a power of two (the
      // denormal edge uses the mantissa form).
      SyclBf16 inv[values_per_work_item];
      CUTE_UNROLL
      for (int i = 0; i < values_per_work_item; ++i) {
        float const scale_value = amax[i] > 0.0f ? amax[i] / lowp_max : 1.0f;
        ElementScale const mx_scale(scale_value);
        scale_buffer[(mn + i) * sc_s0 + block * sc_s1 + h * sc_s2] = mx_scale;
        scale_exponent[i] = int(mx_scale.storage) - 127;
        // 2^(-scale_exponent) as a BF16 power of two. The UE8M0 exponent is
        // an 8-bit biased value, so e = -scale_exponent lies in [-128, 127];
        // a finite BF16 amax keeps it near -120, but the branches below are
        // written so no exponent can shift by a negative amount.
        // Normals use the biased exponent field, the subnormal form
        // 2^e = mantissa * 2^-133 needs a non-negative (e + 133), and
        // anything below that underflows to zero -- the value the E4M3
        // convert then sees.
        int const e = -scale_exponent[i];
        uint16_t inv_bits;
        if (e >= -126) {
          inv_bits = uint16_t(uint16_t(127 + e) << 7);
        } else if (e >= -133) {
          inv_bits = uint16_t(1u << (e + 133));
        } else {
          inv_bits = uint16_t(0);
        }
        inv[i] = sycl::bit_cast<SyclBf16>(inv_bits);
      }

      auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_buffer);
      for (int k = begin; k < end; ++k) {
        int64_t const offset = mn * op_s0 + k * op_s1 + h * op_s2;
        uint64_t source = 0;
        if (k < src_seq_len) {
          source = *reinterpret_cast<uint64_t const*>(
              src_buffer + src_offset(mn, k, src_head(h)));
        }
        uint32_t packed = 0;
        CUTE_UNROLL
        for (int i = 0; i < values_per_work_item; ++i) {
          SyclBf16 const value =
              sycl::bit_cast<SyclBf16>(uint16_t(source >> (i * 16)));
          packed |= uint32_t(to_e4m3_hw(value * inv[i])) << (i * 8);
        }
        *reinterpret_cast<uint32_t*>(dst_bytes + offset) = packed;
      }
    }
  }

  // nd_range entry: the tile axis is rounded up to whole work-groups, so lanes
  // past this operand's extent are dropped inside operator().
  void operator()(sycl::nd_item<3> item) const {
    (*this)(sycl::id<3>(item.get_global_id()));
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
  }
};

// Two operands in one launch: ids below `heads` are Q, above are K.
// Q and K in ONE launch even when their padded extents differ.
//
// x selects the operand ([0,heads) is Q, [heads,2*heads) is K); the caller
// sizes y to the LONGER of the two and each operand drops the rows it does not
// have. Launching twice instead measures ~55% slower end to end at
// H40/S29696>Skv30080, because the second launch pays full ramp-up for what is
// half the work of the first.
template <class Functor>
struct QuantizeMxPairFunctor {
  Functor q, k;
  int heads;
  // Which grid axis carries the [0,2*heads) operand-and-head slot: y for the
  // flattened E2M1 mapping (head on the slow axis, rows on the fast one) and x
  // for the E4M3 mapping (head on the fast axis).
  bool head_on_y;

  void operator()(sycl::id<3> id) const {
    size_t const slot = head_on_y ? size_t(id[1]) : size_t(id[0]);
    bool const is_k = slot >= size_t(heads);
    size_t const head = slot - (is_k ? size_t(heads) : 0);
    sycl::id<3> const mapped = head_on_y ? sycl::id<3>(id[0], head, id[2])
                                        : sycl::id<3>(head, id[1], id[2]);
    Functor const& self = is_k ? k : q;
    if (mapped[0] < size_t(self.work_dim0 * self.blocks)) self(mapped);
  }

  void operator()(sycl::nd_item<3> item) const {
    (*this)(sycl::id<3>(item.get_global_id()));
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
  }
};

// The precision is part of the kernel name, so E2M1 and E4M3 (and each head
// dim, which the engines instantiate separately) never collide.
template <class...>
class QuantizeMxKernel;
template <class...>
class QuantizeMxPairKernel;

// One quantizer launch. The grid and the destination/scale STRIDES always
// describe the PADDED operand layouts, so the consumer never sees the caller's
// layout; only the SOURCE reads are layout aware, through `src` = the caller's
// LOGICAL pitches plus `src_seq_len` = the logical sequence. Passing `src`
// explicitly (rather than reusing the operand strides) is what makes NHD
// zero-copy: an NHD source has the same head_dim pitch of 1 but different
// sequence/head pitches.
template <class DstElement, class Layout, class ElementScale, class ScaleLayout>
void quantize_mx_from_bf16_device(sycl::queue& queue, DstElement* dst_buffer,
                                  bfloat16_t const* src_buffer,
                                  Layout operand_layout,
                                  ElementScale* scale_buffer,
                                  ScaleLayout scale_layout, SourceStrides src,
                                  int src_seq_len = 0,
                                  int const* head_map = nullptr) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const dim2 = int(size<2>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  constexpr int values_per_work_item = sizeof_bits_v<DstElement> == 8 ? 4 : 1;
  int const work_dim0 = cute::ceil_div(dim0, values_per_work_item);
  float const lowp_max =
      float(cutlass::platform::numeric_limits<DstElement>::max());
  int64_t const op_s0 = int64_t(get<0>(operand_layout.stride()));
  int64_t const op_s1 = int64_t(get<1>(operand_layout.stride()));
  int64_t const op_s2 = int64_t(get<2>(operand_layout.stride()));
  int64_t const sc_s0 = int64_t(get<0>(scale_layout.stride()));
  int64_t const sc_s1 = int64_t(get<1>(scale_layout.stride()));
  int64_t const sc_s2 = int64_t(get<2>(scale_layout.stride()));
  QuantizeMxFunctor<DstElement, Layout, ElementScale, ScaleLayout> func{
      dst_buffer, src_buffer, scale_buffer, dim0,   dim1, dim2, blocks,
      work_dim0,  op_s0,       op_s1,       op_s2,  sc_s0, sc_s1, sc_s2,
      lowp_max,   src,         src_seq_len, head_map};
  // Grid shape mirrors the functor's id mapping (see QuantizeMxFunctor).
  bool const flatten_rows = sizeof_bits_v<DstElement> == 4;
  sycl::range<3> const grid =
      flatten_rows
          ? sycl::range<3>(size_t((int64_t(work_dim0) * blocks + 63) / 64 * 64),
                           size_t(dim2), 1)
          : sycl::range<3>(size_t(dim2), size_t((work_dim0 + 63) / 64 * 64),
                           size_t(blocks));
  sycl::range<3> const local = flatten_rows ? sycl::range<3>(64, 1, 1)
                                            : sycl::range<3>(1, 64, 1);
  deepklox::nd_launch<QuantizeMxKernel<DstElement, Layout, ElementScale,
                                       ScaleLayout>>(
      queue, grid, local, func);
}

// Two operands (Q and K) in one launch. Each operand owns its PADDED layout,
// its scale layout and its source pitches, so unequal Sq/Skv is a single launch
// rather than two -- two launches measured ~55% slower at H40/Sq29696>Skv30080.
// Only the head axis is shared.
template <bool KImage = false, class DstElement, class Layout,
          class ElementScale, class ScaleLayout>
void quantize_mx_pair_from_bf16_device(
    sycl::queue& queue, DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src, Layout q_layout,
    Layout k_layout, ElementScale* q_scale, ElementScale* k_scale,
    ScaleLayout q_scale_layout, ScaleLayout k_scale_layout,
    SourceStrides q_strides, SourceStrides k_strides, int q_seq_len,
    int k_seq_len, int const* head_map = nullptr) {
  int const blocks = cute::ceil_div(int(size<1>(q_layout)), kGroupSize);
  int const heads = int(size<2>(q_layout));
  using Functor =
      QuantizeMxFunctor<DstElement, Layout, ElementScale, ScaleLayout, KImage>;
  float const lowp_max =
      float(cutlass::platform::numeric_limits<DstElement>::max());
  auto make_functor = [&](DstElement* dst, bfloat16_t const* src,
                          ElementScale* scale, Layout layout,
                          ScaleLayout scale_layout, SourceStrides strides,
                          int src_seq_len) {
    constexpr int values_per_work_item = sizeof_bits_v<DstElement> == 8 ? 4 : 1;
    int const dim0 = int(size<0>(layout));
    return Functor{dst,
                   src,
                   scale,
                   dim0,
                   int(size<1>(layout)),
                   int(size<2>(layout)),
                   blocks,
                   cute::ceil_div(dim0, values_per_work_item),
                   int64_t(get<0>(layout.stride())),
                   int64_t(get<1>(layout.stride())),
                   int64_t(get<2>(layout.stride())),
                   int64_t(get<0>(scale_layout.stride())),
                   int64_t(get<1>(scale_layout.stride())),
                   int64_t(get<2>(scale_layout.stride())),
                   lowp_max,
                   strides,
                   src_seq_len,
                   head_map};
  };
  Functor const q_func = make_functor(q_dst, q_src, q_scale, q_layout,
                                      q_scale_layout, q_strides, q_seq_len);
  Functor k_func = make_functor(k_dst, k_src, k_scale, k_layout,
                                k_scale_layout, k_strides, k_seq_len);
  k_func.k_image = KImage;
  int const work_rows = int(sycl::max(q_func.work_dim0, k_func.work_dim0));
  // Same axis choice as the single launch, with the head axis widened to 2*heads
  // so Q occupies [0,heads) and K [heads,2*heads) of that one axis.
  bool const flatten_rows = sizeof_bits_v<DstElement> == 4;
  QuantizeMxPairFunctor<Functor> func{q_func, k_func, heads, flatten_rows};
  sycl::range<3> const grid =
      flatten_rows
          ? sycl::range<3>(size_t((int64_t(work_rows) * blocks + 63) / 64 * 64),
                           size_t(heads * 2), 1)
          : sycl::range<3>(size_t(heads * 2),
                           size_t((work_rows + 63) / 64 * 64), size_t(blocks));
  sycl::range<3> const local = flatten_rows ? sycl::range<3>(64, 1, 1)
                                            : sycl::range<3>(1, 64, 1);
  using KernelName = std::conditional_t<
      KImage,
      QuantizeMxPairKernel<DstElement, Layout, ElementScale, ScaleLayout,
                           RegisterImage>,
      QuantizeMxPairKernel<DstElement, Layout, ElementScale, ScaleLayout>>;
  deepklox::nd_launch<KernelName>(queue, grid, local, func);
}


}  // namespace deepklox::sageattn::mxquant

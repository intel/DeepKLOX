/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// kpool (key-pooling) common device primitives for the GLM-5.3-Flash sparse
// indexer.
//
// Three Triton kernels in
// vllm/models/glm5next/nvidia/ops/kpool_compress.py share the same numerical
// core: a 7-stage Hadamard-128 rotation in fp32, followed by per-vector absmax
// quantization to float8_e4m3fn with a power-of-two ("ue8m0") scale. That core
// lives here so the three ports cannot drift apart.
//
// The contract is bit-exactness against the Triton reference, so every step
// below mirrors a specific line of it:
//
//   * butterflies in fp32, never bf16;
//   * the 1/sqrt(128) factor as a single multiply by the literal
//     0.08838834764831845f, which is exact in fp32;
//   * the `.to(tl.bfloat16).to(tl.float32)` round-trips reproduced verbatim --
//     they are what makes the fused kernel agree with the unfused torch path,
//     not incidental;
//   * absmax clamped to 1e-4 before the scale, matching
//     `tl.maximum(tl.max(tl.abs(x)), 1e-4)`;
//   * `tl.exp2(tl.ceil(tl.log2(absmax / 448)))` computed by exponent
//     manipulation, which is exact rather than merely close.

#pragma once

#include <ATen/ATen.h>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <initializer_list>

#include "../utils.h"

namespace deepklox {
namespace kpool {

using bf16 = sycl::ext::oneapi::bfloat16;

// The GLM-5.3-Flash indexer head dimension is fixed at 128 (INDEX_HEAD_DIM),
// which is what lets one 16-lane sub-group own a whole rotation vector.
static constexpr int HEAD_DIM = 128;
static constexpr int SG_SIZE = 16;
static constexpr int ELEMS_PER_LANE = HEAD_DIM / SG_SIZE; // 8

// 1 / sqrt(128). Exact in fp32; matches the Triton literal.
static constexpr float INV_SQRT_128 = 0.08838834764831845f;
static constexpr float FP8_MAX = 448.0f;
static constexpr float INV_FP8_MAX = 1.0f / FP8_MAX;
static constexpr float ABSMAX_FLOOR = 1e-4f;

// Bytes moved by one lane's vector load/store of ELEMS_PER_LANE bf16 elements.
static constexpr int64_t BF16_VEC_BYTES = static_cast<int64_t>(ELEMS_PER_LANE) * 2;

// ---------------------------------------------------------------------------
// Host-side argument validation shared by the kpool entry points.
//
// The kernels dereference raw data pointers, so a tensor on the host or on a
// different XPU than the launch queue would fault on the device (or silently
// read garbage) instead of raising. Every tensor argument is checked here.
// ---------------------------------------------------------------------------

inline bool is_aligned(const at::Tensor &t, int64_t bytes) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}

inline void check_same_xpu(const char *op, const at::Tensor &ref,
                           std::initializer_list<const at::Tensor *> tensors) {
  TORCH_CHECK(ref.is_xpu(), op, ": tensors must be on XPU");
  for (const at::Tensor *t : tensors) {
    TORCH_CHECK(t->device() == ref.device(), op, ": all tensors must be on ",
                ref.device(), ", got one on ", t->device());
  }
}

// True when every row of a [..., 128] bf16 tensor can be read or written as
// SG_SIZE aligned ELEMS_PER_LANE-wide vectors: unit-stride head dimension,
// ELEMS_PER_LANE-aligned outer strides and a vector-aligned base pointer.
// Outer strides are otherwise free, so slices of wider projections need no
// copy.
inline bool rows_vector_ready(const at::Tensor &t) {
  if (t.stride(-1) != 1)
    return false;
  for (int64_t d = 0; d + 1 < t.dim(); ++d) {
    if (t.stride(d) % ELEMS_PER_LANE != 0)
      return false;
  }
  return is_aligned(t, BF16_VEC_BYTES);
}

// The paged indexer cache: [num_blocks, block_size, 128 + 4] uint8. A page is
// addressed as a flat run of block_size*128 fp8 bytes followed by block_size
// fp32 scales, so it must be internally contiguous; only the block stride is
// read from the tensor (it may be a view into a larger allocation). Vector
// stores of ELEMS_PER_LANE fp8 bytes and fp32 scale stores need every page
// base to be ELEMS_PER_LANE-byte aligned.
inline void check_kv_cache(const char *op, const at::Tensor &kv_cache,
                           bool require_nonempty = true) {
  TORCH_CHECK(kv_cache.scalar_type() == at::kByte, op,
              ": kv_cache must be uint8");
  TORCH_CHECK(kv_cache.dim() == 3 && kv_cache.size(2) == HEAD_DIM + 4, op,
              ": kv_cache must be [num_blocks, block_size, 132]");
  TORCH_CHECK(!require_nonempty ||
                  (kv_cache.size(0) > 0 && kv_cache.size(1) > 0),
              op,
              ": kv_cache must have at least one block and one slot per block");
  TORCH_CHECK(kv_cache.stride(2) == 1 && kv_cache.stride(1) == HEAD_DIM + 4, op,
              ": kv_cache pages must be contiguous");
  TORCH_CHECK(kv_cache.stride(0) % ELEMS_PER_LANE == 0 &&
                  is_aligned(kv_cache, ELEMS_PER_LANE),
              op, ": kv_cache pages must be ", ELEMS_PER_LANE, "-byte aligned");
}

// The bf16 tail ring: [num_blocks, 2, pool_size, 128] (K half, score half).
// vLLM binds a per-layer view whose blocks are strided by the model's whole
// block-interleaved KV page (e.g. stride(0) = 38016 elements for a 1024-element
// tail page), so blocks and halves are addressed through stride(0) and
// stride(1). Only a contiguous head dimension and vector alignment are needed.
inline void check_tail_cache(const char *op, const at::Tensor &tail,
                             int64_t pool_size) {
  TORCH_CHECK(tail.scalar_type() == at::kBFloat16, op,
              ": tail_kv_cache must be bfloat16");
  TORCH_CHECK(tail.dim() == 4 && tail.size(1) == 2 &&
                  tail.size(2) == pool_size && tail.size(3) == HEAD_DIM,
              op, ": tail_kv_cache must be [num_blocks, 2, pool_size, 128]");
  TORCH_CHECK(tail.stride(3) == 1 && tail.stride(2) == HEAD_DIM, op,
              ": tail_kv_cache must have a contiguous head dimension");
  TORCH_CHECK(tail.stride(0) % ELEMS_PER_LANE == 0 &&
                  tail.stride(1) % ELEMS_PER_LANE == 0 &&
                  is_aligned(tail, BF16_VEC_BYTES),
              op, ": tail_kv_cache blocks and halves must be ", ELEMS_PER_LANE,
              "-element aligned");
}

inline void check_index_dtype(const char *op, const at::Tensor &t,
                              const char *name) {
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, op,
              ": ", name, " must be int32 or int64");
}

inline void check_xe3p(const char *op, const at::Tensor &ref) {
  TORCH_CHECK(is_xe3p_arch(ref.device().index()), op,
              ": requires an Xe3P (CRI) device");
}

inline void check_ape(const char *op, const at::Tensor &ape,
                      int64_t pool_size) {
  TORCH_CHECK(pool_size > 0, op, ": pool_size must be positive");
  TORCH_CHECK(ape.dim() == 2 && ape.size(0) == pool_size &&
                  ape.size(1) == HEAD_DIM,
              op, ": ape must be [pool_size, 128]");
  TORCH_CHECK(ape.scalar_type() == at::kFloat, op, ": ape must be float32");
}

// Vectorized load/store helper (same shape as mhc::aligned_vec).
template <typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vec {
  scalar_t val[vec_size];
  scalar_t &operator[](int i) { return val[i]; }
  scalar_t const &operator[](int i) const { return val[i]; }
};

// Round-trip through bf16, reproducing Triton's `.to(tl.bfloat16).to(
// tl.float32)`. SYCL's bfloat16 conversion is round-to-nearest-even, as is
// Triton's, so this is bit-identical and not an approximation.
inline float bf16_round(float x) {
  return static_cast<float>(static_cast<bf16>(x));
}

// exp2(ceil(log2(max(amax, 1e-4) / 448))) by exponent manipulation.
//
// For a positive float r, ceil(log2(r)) is the exponent of r when r is an exact
// power of two and exponent+1 otherwise -- which is precisely "clear the
// mantissa, bumping the exponent when any mantissa bit is set". Doing it in the
// bit domain avoids the double rounding a literal log2/ceil/exp2 chain would
// introduce near a binade boundary.
//
// Returns the scale; `inv_scale` receives its exact reciprocal (also a power of
// two), so `x * inv_scale` equals `x / scale` bit-for-bit.
inline float pow2_scale(float amax, float &inv_scale) {
  float ratio = sycl::fmax(amax, ABSMAX_FLOOR) * INV_FP8_MAX;
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &ratio, 4);
  if (bits & 0x7FFFFFu)
    bits = (bits + 0x800000u) & 0xFF800000u;
  // Guard the subnormal/zero corner so the reciprocal below stays finite.
  if ((bits & 0x7F800000u) == 0u)
    bits = 0x00800000u;
  float scale = 0.0f;
  __builtin_memcpy(&scale, &bits, 4);
  uint32_t inv_bits = (254u - ((bits >> 23) & 0xFFu)) << 23;
  __builtin_memcpy(&inv_scale, &inv_bits, 4);
  return scale;
}

// float -> float8_e4m3fn with round-to-nearest-even.
//
// Triton's store to a float8_e4m3fn pointer rounds to nearest even, so this
// does too. (The nearby `fp8_cvt` in vllm-xpu-kernels rounds half away from
// zero, which differs from Triton on exact ties -- not reused here for that
// reason.) Callers clamp to [-448, 448] first, as the Triton kernels do, so
// infinities and NaN cannot reach this function and overflow saturates to the
// largest finite e4m3fn value (0x7E) rather than producing the 0x7F NaN code.
//
// Written branchlessly: this runs once per output element, so at prefill width
// (131072 rows x 128) it is 16.8M conversions, and the normal/subnormal branch
// costs more in divergence than both paths cost to evaluate.
inline uint8_t fp8_e4m3fn_rne(float x) {
  uint32_t b = 0;
  __builtin_memcpy(&b, &x, 4);
  const uint32_t sign = (b >> 31) << 7;
  b &= 0x7FFFFFFFu;

  const int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
  const uint32_t mant = b & 0x7FFFFFu;

  // Normal range: keep 3 mantissa bits (drop 20), round to nearest even. A
  // carry out of bit 23 bumps the exponent and clears the mantissa.
  uint32_t mn = mant + 0x7FFFFu + ((mant >> 20) & 1u);
  const int en = e + static_cast<int>(mn >> 23);
  mn &= 0x7FFFFFu;
  uint32_t res_n = (static_cast<uint32_t>(en + 7) << 3) | (mn >> 20);
  const uint32_t sat = static_cast<uint32_t>(
      -static_cast<int32_t>(en > 8 || (en == 8 && (mn >> 20) > 6u)));
  res_n = (res_n & ~sat) | (0x7Eu & sat);

  // Subnormal range: restore the implicit leading 1 and shift down to the
  // fixed 2^-9 grid. A carry out lands on 0x08, the smallest normal, which is
  // the correct next value up. The shift is clamped so the expression stays
  // defined even on the normal path, whose result is discarded below.
  int shift = 20 + (-6 - e);
  shift = shift < 1 ? 1 : (shift > 25 ? 25 : shift);
  const uint32_t m = mant | 0x800000u;
  const uint32_t lsb = (m >> shift) & 1u;
  const uint32_t res_s = (m + ((1u << (shift - 1)) - 1u + lsb)) >> shift;

  const uint32_t is_sub = static_cast<uint32_t>(-static_cast<int32_t>(e < -6));
  uint32_t res = (res_n & ~is_sub) | (res_s & is_sub);
  // Zero (and -0) must encode as +-0 rather than fall out of the maths above.
  res &= static_cast<uint32_t>(-static_cast<int32_t>(b != 0u));
  return static_cast<uint8_t>(sign | res);
}

// Device helpers below operate on one lane's slice of a 128-wide vector: `v`
// points to the ELEMS_PER_LANE (= 8) floats this lane holds, a private array
// that stays in registers once the helpers are inlined and unrolled.

// One FWHT butterfly stage confined to a single lane's 8 registers.
//
// The Triton stage rewrites, for every g and s,
//     (x[i], x[i + S]) = (x[i] + x[i + S], x[i] - x[i + S]),  i = g*2S + s.
// For S in {1, 2, 4} both partners share a lane (2S divides ELEMS_PER_LANE=8
// and a lane owns an aligned run of 8), so no communication is needed.
template <int STRIDE> inline void fwht_stage_local(float *v) {
#pragma unroll
  for (int i = 0; i < ELEMS_PER_LANE; ++i) {
    // Only act on the low element of each pair.
    if ((i & STRIDE) == 0) {
      const float a = v[i];
      const float b = v[i + STRIDE];
      v[i] = a + b;
      v[i + STRIDE] = a - b;
    }
  }
}

// One FWHT butterfly stage that crosses lanes.
//
// For S in {8, 16, 32, 64} the two partners sit at the same offset within two
// lanes whose ids differ in exactly one bit (S / 8), so the exchange is a
// single sub-group shuffle_xor. The lane holding the *low* index keeps a + b;
// its partner keeps a - b.
template <int MASK, typename SubGroup>
inline void fwht_stage_shuffle(float *v, const SubGroup &sg, int lane) {
  const bool high = (lane & MASK) != 0;
#pragma unroll
  for (int i = 0; i < ELEMS_PER_LANE; ++i) {
    const float partner = sycl::permute_group_by_xor(sg, v[i], MASK);
    v[i] = high ? (partner - v[i]) : (v[i] + partner);
  }
}

// Hadamard-128 rotation of one 128-wide vector spread across a 16-lane
// sub-group, followed by the exact 1/sqrt(128) scaling. Mirrors
// `_hadamard128` / the seven `_fwht_stage` calls in the Triton source.
template <typename SubGroup>
inline void hadamard128(float *v, const SubGroup &sg, int lane) {
  fwht_stage_local<1>(v);
  fwht_stage_local<2>(v);
  fwht_stage_local<4>(v);
  fwht_stage_shuffle<1>(v, sg, lane);
  fwht_stage_shuffle<2>(v, sg, lane);
  fwht_stage_shuffle<4>(v, sg, lane);
  fwht_stage_shuffle<8>(v, sg, lane);
#pragma unroll
  for (int i = 0; i < ELEMS_PER_LANE; ++i)
    v[i] *= INV_SQRT_128;
}

// Absmax of a 128-wide vector spread across the sub-group.
//
// max is associative and exact in floating point, so the reduction order does
// not affect the result and this matches Triton's tree reduction bit-for-bit.
template <typename SubGroup>
inline float sg_absmax(const float *v, const SubGroup &sg) {
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < ELEMS_PER_LANE; ++i)
    m = sycl::fmax(m, sycl::fabs(v[i]));
  return sycl::reduce_over_group(sg, m, sycl::maximum<float>());
}

// Shared tail of all three rotate+quantize kernels: bf16 round-trip, Hadamard,
// bf16 round-trip, absmax, pow2 scale, clamp, e4m3fn encode.
//
// `v` (ELEMS_PER_LANE floats) is consumed in place; the ELEMS_PER_LANE encoded
// bytes land in `q_out` and the scale is returned. `pre_round` selects whether
// the *input* gets the bf16 round-trip: the pooled-K kernels do it (they
// average in fp32 first), while the Q-side FWHT kernel loads bf16 directly and
// must not round twice.
template <typename SubGroup>
inline float rotate_and_quantize(float *v, uint8_t *q_out, const SubGroup &sg,
                                 int lane, bool round_scale, bool pre_round) {
  if (pre_round) {
#pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; ++i)
      v[i] = bf16_round(v[i]);
  }

  hadamard128(v, sg, lane);

#pragma unroll
  for (int i = 0; i < ELEMS_PER_LANE; ++i)
    v[i] = bf16_round(v[i]);

  const float absmax = sycl::fmax(sg_absmax(v, sg), ABSMAX_FLOOR);
  float inv_scale = 0.0f;
  float scale = 0.0f;
  if (round_scale) {
    scale = pow2_scale(absmax, inv_scale);
  } else {
    scale = absmax * INV_FP8_MAX;
  }

#pragma unroll
  for (int i = 0; i < ELEMS_PER_LANE; ++i) {
    // With a power-of-two scale the reciprocal multiply is exact, so this
    // matches Triton's `x / scale` bit-for-bit; otherwise divide directly.
    const float q = round_scale ? (v[i] * inv_scale) : (v[i] / scale);
    q_out[i] = fp8_e4m3fn_rne(sycl::fmin(sycl::fmax(q, -FP8_MAX), FP8_MAX));
  }
  return scale;
}

} // namespace kpool
} // namespace deepklox

/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// KDA recurrent decode for speculative decoding (MTP verify).
//
// Matches vLLM fused_recurrent_kda with IS_SPEC_DECODING: for sequence n the
// initial state is read from slot state_indices[n, num_accepted[n] - 1], the
// tokens [cu[n], cu[n+1]) run the gated delta rule with an fp32 state carried
// in registers, and the state after token t is stored (cast to the pool dtype)
// to slot state_indices[n, t - cu[n]].

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdlib>
#include <cstring>

#include "../register_policy.h"
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include <cute/util/compat.hpp>

#include "cutlass/device_kernel.h"
#include "kda_decode_common.h"
#include "kda_interface.h"
#include "kda_sg_reduce.hpp"
#include "kda_state_load.h"
#include "utils.h"

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kMtpGenericWgSize = 256;

struct KdaMtpParams {
  const bf16* q;
  const bf16* k;
  const bf16* v;
  const bf16* g;
  const void* beta;
  const float* a_log;
  const float* dt_bias;
  void* state;
  bf16* out;
  float* work;                  // generic path: fp32 [N, H, D, D]
  const int32_t* cu_seqlens;    // nullptr: uniform_len tokens per sequence
  const int32_t* indices;       // [N, indices_cols], row stride indices_stride
  const int32_t* num_accepted;  // nullptr: read column 0
  int64_t q_stride;             // token strides in elements
  int64_t k_stride;
  int64_t v_stride;
  int64_t g_stride;
  int64_t beta_stride;
  int64_t out_stride;
  int64_t state_stride;         // pool-slot stride in elements
  int64_t indices_stride;
  int64_t total_tokens;
  int indices_cols;
  int seqs;
  int heads;
  int head_dim;
  int uniform_len;
  int64_t state_rows;
  int64_t null_block_id;
  bool has_null_block;
  bool has_lower_bound;
  // Bounded gate with |lower_bound| <= kMtpBase2MaxLowerBound.
  bool lower_bound_base2;
  bool use_qk_l2norm;
  float lower_bound;
  float scale;
};

inline bool kda_mtp_slot_valid(const KdaMtpParams& p, int64_t slot) {
  return slot >= 0 && slot < p.state_rows &&
      !(p.has_null_block && slot == p.null_block_id);
}

// Token range [bos, eos) of sequence n and the slot of its last accepted state.
inline void kda_mtp_sequence(const KdaMtpParams& p, int n, int64_t& bos,
                             int64_t& eos, int64_t& read_slot) {
  if (p.cu_seqlens != nullptr) {
    bos = p.cu_seqlens[n];
    eos = p.cu_seqlens[n + 1];
  } else {
    bos = static_cast<int64_t>(n) * p.uniform_len;
    eos = bos + p.uniform_len;
  }
  bos = bos < 0 ? 0 : (bos > p.total_tokens ? p.total_tokens : bos);
  eos = eos < bos ? bos : (eos > p.total_tokens ? p.total_tokens : eos);
  const int accepted = p.num_accepted != nullptr ? p.num_accepted[n] : 1;
  read_slot = -1;
  if (accepted >= 1 && accepted <= p.indices_cols) {
    read_slot = p.indices[static_cast<int64_t>(n) * p.indices_stride + accepted - 1];
  }
}

// Row of state_indices for sequence n.
inline const int32_t* kda_mtp_slot_row(const KdaMtpParams& p, int n) {
  return p.indices + static_cast<int64_t>(n) * p.indices_stride;
}

// Destination slot for the state after draft step `step`, or -1 to skip the store.
inline int64_t kda_mtp_write_slot(const KdaMtpParams& p, const int32_t* slot_row,
                                  int64_t step) {
  if (step >= p.indices_cols) {
    return -1;
  }
  const int64_t slot = slot_row[step];
  return kda_mtp_slot_valid(p, slot) ? slot : -1;
}

constexpr float kMtpLog2e = 1.44269504f;
// exp(A_log) * log2(e) stays below the fp32 maximum up to A_log ~ 88.35.
constexpr float kMtpBase2MaxALog = 88.0f;
// Bound on |lower_bound| for the base-2 gate. lower_bound * log2(e) stays
// finite, and where recip(1 + exp2(a * x)) is below the smallest normal fp32,
// lower_bound times it is below 2^-62, so flushing it to zero is harmless.
constexpr double kMtpBase2MaxLowerBound = 0x1p64;

// With Fast and a bounded gate, the gate runs in base 2 with a reciprocal
// instead of a divide, unless -exp(A_log) * log2(e) or lower_bound * log2(e)
// would overflow. Uniform per head.
template <bool Fast>
inline bool kda_mtp_gate_base2(const KdaMtpParams& p, float a_log) {
  return Fast && p.lower_bound_base2 && a_log <= kMtpBase2MaxALog;
}

// Gate coefficient: -exp(a_log) * log2(e) on the base-2 path, else exp(a_log).
inline float kda_mtp_gate_coef(bool base2, float a_log) {
  const float a = sycl::native::exp(a_log);
  return base2 ? -a * kMtpLog2e : a;
}

// kda_decode_decay, with a from kda_mtp_gate_coef(base2, a_log).
inline float kda_mtp_gate_decay(const KdaMtpParams& p, bool base2, float a,
                                float x) {
  if (base2) {
    return sycl::native::exp2(
        p.lower_bound * kMtpLog2e *
        sycl::native::recip(1.0f + sycl::native::exp2(a * x)));
  }
  return kda_decode_decay(a, x, p.has_lower_bound, p.lower_bound);
}

template <typename BetaT>
inline float kda_mtp_beta(const KdaMtpParams& p, int64_t t, int h) {
  const float raw = static_cast<float>(
      static_cast<const BetaT*>(p.beta)[t * p.beta_stride + h]);
  return 1.0f / (1.0f + sycl::native::exp(-raw));
}

// ---------------------------------------------------------------------------
// Generic path: one 256-wide work-group per (sequence, head), any D <= 256.
// Thread v owns state row v in an fp32 global work buffer.
// ---------------------------------------------------------------------------

template <typename StateT, typename BetaT>
class KdaMtpGenericKernel {
 public:
  using Params = KdaMtpParams;
  static constexpr int kWgSize = kMtpGenericWgSize;

  // SLM: scaled q, scaled k, and the per-key decay of the current token.
  static size_t smem_size(const Params& p) {
    return 3 * static_cast<size_t>(p.head_dim) * sizeof(float);
  }

  CUTLASS_DEVICE void operator()(const Params& p, char* smem) const {
    const auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid = static_cast<int>(item.get_local_linear_id());
    const int group = static_cast<int>(item.get_group_linear_id());
    const int n = group / p.heads;
    const int h_idx = group - n * p.heads;
    const int dim = p.head_dim;
    const int64_t head_vec = static_cast<int64_t>(h_idx) * dim;
    const int64_t matrix = static_cast<int64_t>(dim) * dim;

    int64_t bos = 0;
    int64_t eos = 0;
    int64_t read_slot = 0;
    kda_mtp_sequence(p, n, bos, eos, read_slot);
    if (bos >= eos) {
      return;
    }
    if (!kda_mtp_slot_valid(p, read_slot)) {
      if (tid < dim) {
        for (int64_t t = bos; t < eos; ++t) {
          p.out[t * p.out_stride + head_vec + tid] = bf16(0.0f);
        }
      }
      return;
    }

    StateT* const state = static_cast<StateT*>(p.state);
    float* const row = p.work +
        (static_cast<int64_t>(group) * dim + (tid < dim ? tid : 0)) * dim;
    if (tid < dim) {
      const StateT* src = state + read_slot * p.state_stride +
          h_idx * matrix + static_cast<int64_t>(tid) * dim;
      for (int kk = 0; kk < dim; ++kk) {
        row[kk] = static_cast<float>(src[kk]);
      }
    }

    float* q_l = reinterpret_cast<float*>(smem);
    float* k_l = q_l + dim;
    float* gamma_l = k_l + dim;
    const float a = sycl::exp(p.a_log[h_idx]);
    const int32_t* const slot_row = kda_mtp_slot_row(p, n);

    for (int64_t t = bos; t < eos; ++t) {
      float qv = 0.0f;
      float kv = 0.0f;
      if (tid < dim) {
        qv = static_cast<float>(p.q[t * p.q_stride + head_vec + tid]);
        kv = static_cast<float>(p.k[t * p.k_stride + head_vec + tid]);
        const float x = static_cast<float>(p.g[t * p.g_stride + head_vec + tid]) +
            p.dt_bias[head_vec + tid];
        gamma_l[tid] = kda_decode_decay(a, x, p.has_lower_bound, p.lower_bound);
      }
      float q1[1] = {qv};
      float k1[1] = {kv};
      if (p.use_qk_l2norm) {
        kda_l2norm_qk(q1, k1, p.scale,
                      [&](float& q_sq, float& k_sq) {
                        q_sq = sycl::reduce_over_group(
                            item.get_group(), q_sq, sycl::plus<float>());
                        k_sq = sycl::reduce_over_group(
                            item.get_group(), k_sq, sycl::plus<float>());
                      });
      } else {
        q1[0] *= p.scale;
      }
      if (tid < dim) {
        q_l[tid] = q1[0];
        k_l[tid] = k1[0];
      }
      sycl::group_barrier(item.get_group());

      if (tid < dim) {
        float v_hat = 0.0f;
        for (int kk = 0; kk < dim; ++kk) {
          const float s = row[kk] * gamma_l[kk];
          row[kk] = s;
          v_hat = sycl::fma(s, k_l[kk], v_hat);
        }
        const float beta = kda_mtp_beta<BetaT>(p, t, h_idx);
        const float delta = beta *
            (static_cast<float>(p.v[t * p.v_stride + head_vec + tid]) - v_hat);
        float o = 0.0f;
        for (int kk = 0; kk < dim; ++kk) {
          const float s = sycl::fma(k_l[kk], delta, row[kk]);
          row[kk] = s;
          o = sycl::fma(s, q_l[kk], o);
        }
        p.out[t * p.out_stride + head_vec + tid] = static_cast<bf16>(o);
        const int64_t dst_slot = kda_mtp_write_slot(p, slot_row, t - bos);
        if (dst_slot >= 0) {
          StateT* dst = state + dst_slot * p.state_stride + h_idx * matrix +
              static_cast<int64_t>(tid) * dim;
          for (int kk = 0; kk < dim; ++kk) {
            dst[kk] = static_cast<StateT>(row[kk]);
          }
        }
      }
      sycl::group_barrier(item.get_group());
    }
  }
};

template <typename StateT, typename BetaT>
void launch_kda_mtp_generic(sycl::queue& queue, const KdaMtpParams& p) {
  using Kernel = KdaMtpGenericKernel<StateT, BetaT>;
  const auto grid = compat::dim3(static_cast<unsigned>(p.seqs) * p.heads, 1, 1);
  const auto block = compat::dim3(Kernel::kWgSize, 1, 1);
  compat::experimental::launch_properties launch_props{
      syclex::work_group_scratch_size(Kernel::smem_size(p))};
  compat::experimental::launch_policy policy{grid, block, launch_props};
  compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(
      policy, queue, p);
}

// ---------------------------------------------------------------------------
// Fast path (D == 128): lane-k layout. Each sub-group owns RowsPerSg state
// rows; lane L holds keys [8L, 8L + 8) of every owned row in registers for the
// whole draft window, so the state is read once and written once per token.
// Tokens run in chunks of kMtpChunk: phase A stages the chunk's normalized
// q/k, decay, v, k.q and beta in SLM (one barrier), phase B runs the
// recurrence without barriers. Fewer rows per sub-group means more sub-groups
// per head: better latency hiding when seqs * heads is small.
// ---------------------------------------------------------------------------

constexpr int kMtpHeadDim = 128;
constexpr int kMtpSgSize = 16;
constexpr int kMtpLaneElems = kMtpHeadDim / kMtpSgSize;
constexpr int kMtpGrfSize = 128;
constexpr int kMtpChunk = 8;  // tokens per phase A; an MTP window fits in one

using bf16x8 = sycl::vec<bf16, kMtpLaneElems>;

inline void kda_mtp_load8(const bf16* src, float (&dst)[kMtpLaneElems]) {
  const bf16x8 in = *reinterpret_cast<const bf16x8*>(src);
  #pragma unroll
  for (int e = 0; e < kMtpLaneElems; ++e) {
    dst[e] = static_cast<float>(in[e]);
  }
}

inline void kda_mtp_load8(const float* src, float (&dst)[kMtpLaneElems]) {
  const sycl::float4 lo = *reinterpret_cast<const sycl::float4*>(src);
  const sycl::float4 hi = *reinterpret_cast<const sycl::float4*>(src + 4);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    dst[e] = lo[e];
    dst[e + 4] = hi[e];
  }
}

#if defined(__SYCL_DEVICE_ONLY__)
template <KdaStateStore Store>
inline void kda_mtp_store8(bf16* dst, const float (&src)[kMtpLaneElems]) {
  // Converting into a bf16 vector and reinterpreting it is faster on CRI MTP
  // than packing the halves with shift/or.
  bf16x8 tmp;
  #pragma unroll
  for (int e = 0; e < kMtpLaneElems; ++e) {
    tmp[e] = bf16(src[e]);
  }
  kda_store_state_words<Store, kMtpLaneElems / 2>(
      reinterpret_cast<uintptr_t>(dst),
      sycl::bit_cast<kda_state_u32v<kMtpLaneElems / 2>>(tmp));
}

template <KdaStateStore Store>
inline void kda_mtp_store8(float* dst, const float (&src)[kMtpLaneElems]) {
  kda_state_u32v<kMtpLaneElems> data;
  #pragma unroll
  for (int e = 0; e < kMtpLaneElems; ++e) {
    data[e] = sycl::bit_cast<uint32_t>(src[e]);
  }
  kda_store_state_words<Store, kMtpLaneElems>(
      reinterpret_cast<uintptr_t>(dst), data);
}
#else
// Host pass only: the kernel body is never executed on the host.
template <KdaStateStore Store>
inline void kda_mtp_store8(bf16*, const float (&)[kMtpLaneElems]) {}
template <KdaStateStore Store>
inline void kda_mtp_store8(float*, const float (&)[kMtpLaneElems]) {}
#endif

// Normalized and scaled q / k and their dot product for one token in the
// lane-k layout.
template <typename Sg>
inline float kda_mtp_normalize(const Sg& sg, int lane, const KdaMtpParams& p,
                               float (&q)[kMtpLaneElems],
                               float (&k)[kMtpLaneElems]) {
  if (p.use_qk_l2norm) {
    kda_l2norm_qk(q, k, p.scale, [&](float& q_sq, float& k_sq) {
      kda_reduce::qk_norm_sums<kMtpSgSize>(sg, lane, q_sq, k_sq);
    });
  } else {
    #pragma unroll
    for (int e = 0; e < kMtpLaneElems; ++e) {
      q[e] *= p.scale;
    }
  }
  // k.q from the normalized, scaled vectors: a raw dot rescaled afterwards
  // can underflow (nearly orthogonal inputs) or overflow (large scale).
  float kq = 0.0f;
  #pragma unroll
  for (int e = 0; e < kMtpLaneElems; ++e) {
    kq = sycl::fma(k[e], q[e], kq);
  }
  return sycl::reduce_over_group(sg, kq, sycl::plus<float>());
}

// Internal store policy for KdaMtpFastKernel.
//   kUcUc: .uc.uc for all tokens
//   kUcWb: .uc.wb for all tokens
//   kStUc: .st.uc for all tokens
//   kMixed: .st.uc for intermediate tokens, .uc.wb for the final token
enum class MtpStorePolicy { kUcUc, kUcWb, kStUc, kMixed };

template <typename T>
inline void kda_mtp_load_state_a32u(const T* base_ptr, uint32_t byte_off,
                                    float (&dst)[kMtpLaneElems]) {
  constexpr int kWords = 2 * sizeof(T);
  kda_state_u32v<kWords> data;
#if defined(__SYCL_DEVICE_ONLY__)
  const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
  asm volatile("{\nlsc_load.ugm.st.uc (M1, 16) %0:d32x%3 flat(%1)[%2]:a32u \n}\n"
               : "=rw"(data)
               : "rw.u"(base), "rw"(byte_off), "P"(kWords)
               : "memory");
#else
  std::memcpy(&data, reinterpret_cast<const char*>(base_ptr) + byte_off,
              kMtpLaneElems * sizeof(T));
#endif
  kda_unpack_state8<T>(data, dst);
}

#if defined(__SYCL_DEVICE_ONLY__)
template <KdaStateStore Store, int N>
inline void kda_mtp_store_words_a32u(uintptr_t base, uint32_t byte_off,
                                     const kda_state_u32v<N>& data) {
#define KDA_MTP_STORE_A32_ASM(CC)                                             \
  asm volatile("{\nlsc_store.ugm" CC                                          \
               " (M1, 16) flat(%1)[%2]:a32u %0:d32x%3 \n}\n" ::"rw"(data),    \
               "rw.u"(base), "rw"(byte_off), "P"(N)                           \
               : "memory")
  if constexpr (Store == KdaStateStore::kUcUc) {
    KDA_MTP_STORE_A32_ASM(".uc.uc");
  } else if constexpr (Store == KdaStateStore::kStUc) {
    KDA_MTP_STORE_A32_ASM(".st.uc");
  } else {
    KDA_MTP_STORE_A32_ASM(".uc.wb");
  }
#undef KDA_MTP_STORE_A32_ASM
}

template <KdaStateStore Store>
inline void kda_mtp_store8_a32u(bf16* base_ptr, uint32_t byte_off,
                                const float (&src)[kMtpLaneElems]) {
  bf16x8 tmp;
  #pragma unroll
  for (int e = 0; e < kMtpLaneElems; ++e) {
    tmp[e] = bf16(src[e]);
  }
  kda_mtp_store_words_a32u<Store, kMtpLaneElems / 2>(
      reinterpret_cast<uintptr_t>(base_ptr), byte_off,
      sycl::bit_cast<kda_state_u32v<kMtpLaneElems / 2>>(tmp));
}

template <KdaStateStore Store>
inline void kda_mtp_store8_a32u(float* base_ptr, uint32_t byte_off,
                                const float (&src)[kMtpLaneElems]) {
  kda_state_u32v<kMtpLaneElems> data;
  #pragma unroll
  for (int e = 0; e < kMtpLaneElems; ++e) {
    data[e] = sycl::bit_cast<uint32_t>(src[e]);
  }
  kda_mtp_store_words_a32u<Store, kMtpLaneElems>(
      reinterpret_cast<uintptr_t>(base_ptr), byte_off, data);
}
#else
template <KdaStateStore Store>
inline void kda_mtp_store8_a32u(bf16*, uint32_t, const float (&)[kMtpLaneElems]) {}
template <KdaStateStore Store>
inline void kda_mtp_store8_a32u(float*, uint32_t, const float (&)[kMtpLaneElems]) {}
#endif

template <MtpStorePolicy Policy, bool UseA32u, typename StateT>
inline void kda_mtp_store_step(StateT* base_ptr, uint32_t byte_off,
                               StateT* lane_ptr,
                               const float (&src)[kMtpLaneElems],
                               bool is_last) {
  auto emit = [&](auto store_tag) {
    constexpr KdaStateStore kStore = decltype(store_tag)::value;
    if constexpr (UseA32u) {
      kda_mtp_store8_a32u<kStore>(base_ptr, byte_off, src);
    } else {
      kda_mtp_store8<kStore>(lane_ptr, src);
    }
  };
  if constexpr (Policy == MtpStorePolicy::kUcUc) {
    emit(std::integral_constant<KdaStateStore, KdaStateStore::kUcUc>{});
  } else if constexpr (Policy == MtpStorePolicy::kUcWb) {
    emit(std::integral_constant<KdaStateStore, KdaStateStore::kUcWb>{});
  } else if constexpr (Policy == MtpStorePolicy::kStUc) {
    emit(std::integral_constant<KdaStateStore, KdaStateStore::kStUc>{});
  } else {
    if (is_last) {
      emit(std::integral_constant<KdaStateStore, KdaStateStore::kUcWb>{});
    } else {
      emit(std::integral_constant<KdaStateStore, KdaStateStore::kStUc>{});
    }
  }
}

template <typename StateT, typename BetaT, int RowsPerSg, int SgPerWg,
          MtpStorePolicy Store, bool Transposed>
class KdaMtpFastKernel {
 public:
  using Params = KdaMtpParams;
  static_assert(!Transposed || RowsPerSg >= 4,
                "the transposed reduction needs >= 4 rows per sub-group");
  static constexpr int kRowsPerSg = RowsPerSg;
  static constexpr int kRowsPerWg = RowsPerSg * SgPerWg;
  static constexpr int kWgPerHead = kMtpHeadDim / kRowsPerWg;
  static constexpr int kWgSize = kMtpSgSize * SgPerWg;
  static_assert(kMtpHeadDim % kRowsPerWg == 0, "rows must tile the head");
  static_assert(kRowsPerSg <= kMtpSgSize, "one output lane per row");

  // Per-chunk token data shared by the work-group (phase A -> phase B).
  struct SharedTokens {
    float q[kMtpChunk][kMtpHeadDim];      // l2-normalized and scaled
    float k[kMtpChunk][kMtpHeadDim];      // l2-normalized
    float gamma[kMtpChunk][kMtpHeadDim];  // per-key decay
    float v[kMtpChunk][kRowsPerWg];       // this work-group's rows
    float kq[kMtpChunk];                  // k.q of the normalized vectors
    float beta[kMtpChunk];
  };
  static constexpr size_t kSmemBytes = sizeof(SharedTokens);

  CUTLASS_DEVICE void operator()(const Params& p, char* smem) const {
    const auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const auto sg = item.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    // compat::dim3(x, y, z) maps to the SYCL range (z, y, x), so the launch's
    // dim3(heads * kWgPerHead, seqs, 1) gives get_group(1) = sequence and
    // get_group(2) = head tile: no runtime division by heads.
    const int n = static_cast<int>(item.get_group(1));
    const int head_tile = static_cast<int>(item.get_group(2));
    const int h_idx = head_tile / kWgPerHead;
    const int row_tile = head_tile - h_idx * kWgPerHead;
    const int v0 = row_tile * kRowsPerWg + sg_id * kRowsPerSg;
    const int key0 = lane * kMtpLaneElems;
    const int64_t head_vec = static_cast<int64_t>(h_idx) * kMtpHeadDim;

    int64_t bos = 0;
    int64_t eos = 0;
    int64_t read_slot = 0;
    kda_mtp_sequence(p, n, bos, eos, read_slot);
    if (bos >= eos) {
      return;
    }
    if (!kda_mtp_slot_valid(p, read_slot)) {
      if (lane < kRowsPerSg) {
        for (int64_t t = bos; t < eos; ++t) {
          p.out[t * p.out_stride + head_vec + v0 + lane] = bf16(0.0f);
        }
      }
      return;
    }

    StateT* const state = static_cast<StateT*>(p.state);
    constexpr bool kUseA32u = kRowsPerSg >= 4;
    const int64_t row_base_offset = (head_vec + v0) * kMtpHeadDim;
    const int64_t row_offset = row_base_offset + key0;
    const uint32_t lane_byte_off =
        static_cast<uint32_t>(key0) * static_cast<uint32_t>(sizeof(StateT));
    constexpr uint32_t kRowByteStride =
        static_cast<uint32_t>(kMtpHeadDim * sizeof(StateT));

    // The state load is issued first so phase A hides its latency.
    float s[kRowsPerSg][kMtpLaneElems];
    {
      if constexpr (kUseA32u) {
        const StateT* src_base = state + read_slot * p.state_stride + row_base_offset;
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          kda_mtp_load_state_a32u(src_base, lane_byte_off + i * kRowByteStride, s[i]);
        }
      } else {
        const StateT* src = state + read_slot * p.state_stride + row_offset;
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          kda_load_state8(src + i * kMtpHeadDim, s[i]);
        }
      }
    }
    float dt[kMtpLaneElems];
    kda_mtp_load8(p.dt_bias + head_vec + key0, dt);
    constexpr bool kFastDecay = true;
    const float a_log = p.a_log[h_idx];
    const bool gate_base2 = kda_mtp_gate_base2<kFastDecay>(p, a_log);
    const float a = kda_mtp_gate_coef(gate_base2, a_log);
    const int32_t* const slot_row = kda_mtp_slot_row(p, n);
    const int tid = static_cast<int>(item.get_local_linear_id());
    const int wg_row0 = row_tile * kRowsPerWg;

    SharedTokens& sm = *reinterpret_cast<SharedTokens*>(smem);

    // Phase A for one token: normalized / scaled q and k, per-key decay and
    // k.q, all in the lane-k layout of phase B.
    const auto prep = [&](int64_t t, float (&q)[kMtpLaneElems],
                          float (&k)[kMtpLaneElems],
                          float (&gamma)[kMtpLaneElems], float& kq) {
      float g[kMtpLaneElems];
      kda_mtp_load8(p.q + t * p.q_stride + head_vec + key0, q);
      kda_mtp_load8(p.k + t * p.k_stride + head_vec + key0, k);
      kda_mtp_load8(p.g + t * p.g_stride + head_vec + key0, g);
      kq = kda_mtp_normalize(sg, lane, p, q, k);
      #pragma unroll
      for (int e = 0; e < kMtpLaneElems; ++e) {
        gamma[e] = kda_mtp_gate_decay(p, gate_base2, a, g[e] + dt[e]);
      }
    };
    // Phase A of token c of the chunk into the SLM.
    const auto prep_shared = [&](int64_t t, int c) {
      float q[kMtpLaneElems];
      float k[kMtpLaneElems];
      float gamma[kMtpLaneElems];
      float kq = 0.0f;
      prep(t, q, k, gamma, kq);
      #pragma unroll
      for (int e = 0; e < kMtpLaneElems; ++e) {
        sm.q[c][key0 + e] = q[e];
        sm.k[c][key0 + e] = k[e];
        sm.gamma[c][key0 + e] = gamma[e];
      }
      if (lane == 0) {
        sm.kq[c] = kq;
        sm.beta[c] = kda_mtp_beta<BetaT>(p, t, h_idx);
      }
    };
    const auto fill_v = [&](int64_t chunk_bos, int c_begin, int chunk_len) {
      for (int idx = tid + c_begin * kRowsPerWg; idx < chunk_len * kRowsPerWg;
           idx += kWgSize) {
        const int c = idx / kRowsPerWg;
        const int r = idx - c * kRowsPerWg;
        sm.v[c][r] = static_cast<float>(
            p.v[(chunk_bos + c) * p.v_stride + head_vec + wg_row0 + r]);
      }
    };

    // One recurrence step: decay, delta-rule update of this sub-group's rows,
    // state store and output. vrow(i) returns v of row i.
    const auto step = [&](int64_t t, const float (&q)[kMtpLaneElems],
                          const float (&k)[kMtpLaneElems],
                          const float (&gamma)[kMtpLaneElems], auto scal,
                          auto vrow, auto pipelined) {
      // CRI MTP sweep: one transposed reduction of the 2 * RowsPerSg dot
      // products (lane l gets part[l / kSpan]) is faster with 4 rows per
      // sub-group and <= 2 tokens per sequence; it is slower at B = 1 with
      // 2 rows (2x16) and with longer drafts (see launch_kda_mtp_fast).
      constexpr int kParts = 2 * kRowsPerSg;
      constexpr int kSpan = kMtpSgSize / kParts;
      const int64_t dst_slot = kda_mtp_write_slot(p, slot_row, t - bos);
      StateT* const dst = dst_slot >= 0
          ? state + dst_slot * p.state_stride + row_base_offset
          : nullptr;
      bf16* const out_base = p.out + t * p.out_stride + head_vec + v0;
      if constexpr (decltype(pipelined)::value && !Transposed) {
        // Row-pipelined (first token): each row's reduction, update and
        // store are issued before the next row's dot products, so the first
        // state store leaves as early as possible.
        const sycl::float2 kb = scal();
        const float kq = kb[0];
        const float beta = kb[1];
        float out_value = 0.0f;
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          float vh = 0.0f;
          float yy = 0.0f;
          #pragma unroll
          for (int e = 0; e < kMtpLaneElems; ++e) {
            s[i][e] *= gamma[e];
            vh = sycl::fma(s[i][e], k[e], vh);
            yy = sycl::fma(s[i][e], q[e], yy);
          }
          vh = sycl::reduce_over_group(sg, vh, sycl::plus<float>());
          yy = sycl::reduce_over_group(sg, yy, sycl::plus<float>());
          const float delta = beta * (vrow(i) - vh);
          out_value = lane == i ? sycl::fma(delta, kq, yy) : out_value;
          #pragma unroll
          for (int e = 0; e < kMtpLaneElems; ++e) {
            s[i][e] = sycl::fma(k[e], delta, s[i][e]);
          }
          if (dst_slot >= 0) {
            kda_mtp_store_step<Store, kUseA32u>(
                dst, lane_byte_off + i * kRowByteStride,
                dst + key0 + i * kMtpHeadDim, s[i], t + 1 == eos);
          }
        }
        if (lane < kRowsPerSg) {
          out_base[lane] = static_cast<bf16>(out_value);
        }
        return;
      }
      float v_hat[kRowsPerSg];
      float y[kRowsPerSg];
      #pragma unroll
      for (int i = 0; i < kRowsPerSg; ++i) {
        float vh = 0.0f;
        float yy = 0.0f;
        #pragma unroll
        for (int e = 0; e < kMtpLaneElems; ++e) {
          s[i][e] *= gamma[e];
          vh = sycl::fma(s[i][e], k[e], vh);
          yy = sycl::fma(s[i][e], q[e], yy);
        }
        v_hat[i] = vh;
        y[i] = yy;
      }
      // Transposed: lane l holds the sum of part l / kSpan, where parts
      // are v_hat[0..R) then y[0..R). Otherwise every lane holds all sums.
      float sum = 0.0f;
      int part_id = 0;
      if constexpr (Transposed) {
        float part[kParts];
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          part[i] = v_hat[i];
          part[kRowsPerSg + i] = y[i];
        }
        sum = kda_reduce::sg_transpose_sum<kParts, kMtpSgSize / 2>(
            sg, lane, part);
        part_id = lane / kSpan;
      } else {
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          v_hat[i] = sycl::reduce_over_group(sg, v_hat[i], sycl::plus<float>());
          y[i] = sycl::reduce_over_group(sg, y[i], sycl::plus<float>());
        }
      }

      const sycl::float2 kb = scal();
      const float kq = kb[0];
      const float beta = kb[1];
      float out_value = 0.0f;
      #pragma unroll
      for (int i = 0; i < kRowsPerSg; ++i) {
        const float vh =
            Transposed ? sycl::select_from_group(sg, sum, static_cast<size_t>(i * kSpan)) : v_hat[i];
        // o = q.(S + k delta) = S.q + delta (k.q)
        const float delta = beta * (vrow(i) - vh);
        if constexpr (Transposed) {
          out_value = part_id == kRowsPerSg + i ? sycl::fma(delta, kq, sum)
                                                : out_value;
        } else {
          out_value = lane == i ? sycl::fma(delta, kq, y[i]) : out_value;
        }
        #pragma unroll
        for (int e = 0; e < kMtpLaneElems; ++e) {
          s[i][e] = sycl::fma(k[e], delta, s[i][e]);
        }
        if (dst_slot >= 0) {
          kda_mtp_store_step<Store, kUseA32u>(
              dst, lane_byte_off + i * kRowByteStride,
              dst + key0 + i * kMtpHeadDim, s[i], t + 1 == eos);
        }
      }
      if constexpr (Transposed) {
        // The R outputs live in lanes (R + i) * kSpan. Gather them to lane 0
        // and write them as R / 2 dwords: one coalesced store instead of a
        // strided R-lane scatter that was serialized with the state stores.
        static_assert(kRowsPerSg % 2 == 0, "packed out store needs even R");
        uint32_t packed[kRowsPerSg / 2];
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; i += 2) {
          const float a =
              sycl::select_from_group(sg, out_value, static_cast<size_t>((kRowsPerSg + i) * kSpan));
          const float b = sycl::select_from_group(
              sg, out_value, static_cast<size_t>((kRowsPerSg + i + 1) * kSpan));
          packed[i / 2] =
              static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(a))) |
              (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(b))) << 16);
        }
        if (lane == 0) {
          #pragma unroll
          for (int i = 0; i < kRowsPerSg / 2; ++i) {
            reinterpret_cast<uint32_t*>(out_base)[i] = packed[i];
          }
        }
      } else if (lane < kRowsPerSg) {
        out_base[lane] = static_cast<bf16>(out_value);
      }
    };
    // Phase B step of token c from the SLM.
    const auto step_shared = [&](int64_t t, int c) {
      float q[kMtpLaneElems];
      float k[kMtpLaneElems];
      float gamma[kMtpLaneElems];
      kda_mtp_load8(&sm.q[c][key0], q);
      kda_mtp_load8(&sm.k[c][key0], k);
      kda_mtp_load8(&sm.gamma[c][key0], gamma);
      step(t, q, k, gamma,
           [&]() { return sycl::float2{sm.kq[c], sm.beta[c]}; },
           [&](int i) { return sm.v[c][sg_id * kRowsPerSg + i]; },
           std::false_type{});
    };

    // 2x16 (B <= 2 at H16) is slower with the private token 0: 16
    // sub-groups each redo its phase A, and the 2-row chain is short. It
    // keeps the plain chunk loop (the lambda form alone costs it ~5 %).
    constexpr bool kPrivateTok0 = kRowsPerSg >= 4;
    if constexpr (!kPrivateTok0) {
    for (int64_t chunk_bos = bos; chunk_bos < eos; chunk_bos += kMtpChunk) {
      const int chunk_len = static_cast<int>(
          eos - chunk_bos < kMtpChunk ? eos - chunk_bos : kMtpChunk);
      if (chunk_bos != bos) {
        // Phase B of the previous chunk must be done reading the SLM.
        sycl::group_barrier(item.get_group());
      }

      // Phase A, as in flashinfer's grouped kernel: prepare every token of the
      // chunk once per work-group, so phase B has no global input loads, no
      // gate math, and no l2norm reductions on its serial chain. Sub-group c
      // prepares token c with the same lane-k layout as phase B.
      for (int c = sg_id; c < chunk_len; c += SgPerWg) {
        const int64_t t = chunk_bos + c;
        float q[kMtpLaneElems];
        float k[kMtpLaneElems];
        float g[kMtpLaneElems];
        kda_mtp_load8(p.q + t * p.q_stride + head_vec + key0, q);
        kda_mtp_load8(p.k + t * p.k_stride + head_vec + key0, k);
        kda_mtp_load8(p.g + t * p.g_stride + head_vec + key0, g);
        const float kq = kda_mtp_normalize(sg, lane, p, q, k);
        #pragma unroll
        for (int e = 0; e < kMtpLaneElems; ++e) {
          sm.q[c][key0 + e] = q[e];
          sm.k[c][key0 + e] = k[e];
          sm.gamma[c][key0 + e] =
              kda_mtp_gate_decay(p, gate_base2, a, g[e] + dt[e]);
        }
        if (lane == 0) {
          sm.kq[c] = kq;
          sm.beta[c] = kda_mtp_beta<BetaT>(p, t, h_idx);
        }
      }
      for (int idx = tid; idx < chunk_len * kRowsPerWg; idx += kWgSize) {
        const int c = idx / kRowsPerWg;
        const int r = idx - c * kRowsPerWg;
        sm.v[c][r] = static_cast<float>(
            p.v[(chunk_bos + c) * p.v_stride + head_vec + wg_row0 + r]);
      }
      sycl::group_barrier(item.get_group());

      // Phase B: barrier-free recurrence over the chunk.
      for (int c = 0; c < chunk_len; ++c) {
        const int64_t t = chunk_bos + c;
        float q[kMtpLaneElems];
        float k[kMtpLaneElems];
        float gamma[kMtpLaneElems];
        kda_mtp_load8(&sm.q[c][key0], q);
        kda_mtp_load8(&sm.k[c][key0], k);
        kda_mtp_load8(&sm.gamma[c][key0], gamma);

        // CRI MTP sweep: one transposed reduction of the 2 * RowsPerSg dot
        // products (lane l gets part[l / kSpan]) is faster with 4 rows per
        // sub-group and <= 2 tokens per sequence; it is slower at B = 1 with
        // 2 rows (2x16) and with longer drafts (see launch_kda_mtp_fast).
        constexpr int kParts = 2 * kRowsPerSg;
        constexpr int kSpan = kMtpSgSize / kParts;
        float v_hat[kRowsPerSg];
        float y[kRowsPerSg];
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          float vh = 0.0f;
          float yy = 0.0f;
          #pragma unroll
          for (int e = 0; e < kMtpLaneElems; ++e) {
            s[i][e] *= gamma[e];
            vh = sycl::fma(s[i][e], k[e], vh);
            yy = sycl::fma(s[i][e], q[e], yy);
          }
          v_hat[i] = vh;
          y[i] = yy;
        }
        // Transposed: lane l holds the sum of part l / kSpan, where parts
        // are v_hat[0..R) then y[0..R). Otherwise every lane holds all sums.
        float sum = 0.0f;
        int part_id = 0;
        if constexpr (Transposed) {
          float part[kParts];
          #pragma unroll
          for (int i = 0; i < kRowsPerSg; ++i) {
            part[i] = v_hat[i];
            part[kRowsPerSg + i] = y[i];
          }
          sum = kda_reduce::sg_transpose_sum<kParts, kMtpSgSize / 2>(
              sg, lane, part);
          part_id = lane / kSpan;
        } else {
          #pragma unroll
          for (int i = 0; i < kRowsPerSg; ++i) {
            v_hat[i] = sycl::reduce_over_group(sg, v_hat[i], sycl::plus<float>());
            y[i] = sycl::reduce_over_group(sg, y[i], sycl::plus<float>());
          }
        }

        const float kq = sm.kq[c];
        const float beta = sm.beta[c];
        const int64_t dst_slot = kda_mtp_write_slot(p, slot_row, t - bos);
        StateT* const dst = dst_slot >= 0
            ? state + dst_slot * p.state_stride + row_base_offset
            : nullptr;
        float out_value = 0.0f;
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          const float vh = Transposed
                               ? sycl::select_from_group(sg, sum, static_cast<size_t>(i * kSpan))
                               : v_hat[i];
          // o = q.(S + k delta) = S.q + delta (k.q)
          const float delta = beta * (sm.v[c][sg_id * kRowsPerSg + i] - vh);
          if constexpr (Transposed) {
            out_value = part_id == kRowsPerSg + i ? sycl::fma(delta, kq, sum)
                                                  : out_value;
          } else {
            out_value = lane == i ? sycl::fma(delta, kq, y[i]) : out_value;
          }
          #pragma unroll
          for (int e = 0; e < kMtpLaneElems; ++e) {
            s[i][e] = sycl::fma(k[e], delta, s[i][e]);
          }
          if (dst_slot >= 0) {
            kda_mtp_store_step<Store, kUseA32u>(
                dst, lane_byte_off + i * kRowByteStride,
                dst + key0 + i * kMtpHeadDim, s[i], t + 1 == eos);
          }
        }
        bf16* const out_base = p.out + t * p.out_stride + head_vec + v0;
        if constexpr (Transposed) {
          // The R outputs live in lanes (R + i) * kSpan. Gather them to lane 0
          // and write them as R / 2 dwords: one coalesced store instead of a
          // strided R-lane scatter that was serialized with the state stores.
          static_assert(kRowsPerSg % 2 == 0, "packed out store needs even R");
          uint32_t packed[kRowsPerSg / 2];
          #pragma unroll
          for (int i = 0; i < kRowsPerSg; i += 2) {
            const float a =
                sycl::select_from_group(sg, out_value, static_cast<size_t>((kRowsPerSg + i) * kSpan));
            const float b = sycl::select_from_group(
                sg, out_value, static_cast<size_t>((kRowsPerSg + i + 1) * kSpan));
            packed[i / 2] =
                static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(a))) |
                (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(b))) << 16);
          }
          if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < kRowsPerSg / 2; ++i) {
              reinterpret_cast<uint32_t*>(out_base)[i] = packed[i];
            }
          }
        } else if (lane < kRowsPerSg) {
          out_base[lane] = static_cast<bf16>(out_value);
        }
      }
    }
      return;
    }
    for (int64_t chunk_bos = bos; chunk_bos < eos; chunk_bos += kMtpChunk) {
      const int chunk_len = static_cast<int>(
          eos - chunk_bos < kMtpChunk ? eos - chunk_bos : kMtpChunk);
      if (chunk_bos == bos) {
        // First chunk: every sub-group prepares token 0 for itself (one
        // l2norm and 8 decays per lane, ~0.3 us) and runs it straight away,
        // so the first state stores do not wait for the work-group barrier
        // behind the whole chunk's phase A. CRI timestamps had the first
        // store at 6.1 us of a 10.6 us B4 kernel, 1.6 us of it phase A.
        float q0[kMtpLaneElems];
        float k0[kMtpLaneElems];
        float gamma0[kMtpLaneElems];
        float kq0 = 0.0f;
        // beta and v first, so their loads overlap the l2norm in prep.
        const float beta0 = kda_mtp_beta<BetaT>(p, bos, h_idx);
        float vrow0[kRowsPerSg];
        #pragma unroll
        for (int i = 0; i < kRowsPerSg; ++i) {
          vrow0[i] = static_cast<float>(
              p.v[bos * p.v_stride + head_vec + v0 + i]);
        }
        prep(bos, q0, k0, gamma0, kq0);
        step(bos, q0, k0, gamma0,
             [&]() { return sycl::float2{kq0, beta0}; },
             [&](int i) { return vrow0[i]; }, std::true_type{});
        if (chunk_len == 1) continue;
        // Phase A of tokens 1.. of the chunk into the SLM.
        for (int c = sg_id; c < chunk_len; c += SgPerWg) {
          if (c != 0) prep_shared(chunk_bos + c, c);
        }
        fill_v(chunk_bos, 1, chunk_len);
        sycl::group_barrier(item.get_group());
        for (int c = 1; c < chunk_len; ++c) {
          step_shared(chunk_bos + c, c);
        }
      } else {
        if (chunk_bos != bos) {
          // Phase B of the previous chunk must be done reading the SLM.
          sycl::group_barrier(item.get_group());
        }
        // Phase A, as in flashinfer's grouped kernel: prepare every token of
        // the chunk once per work-group, so phase B has no global input
        // loads, no gate math, and no l2norm reductions on its serial chain.
        // Sub-group c prepares token c with the same lane-k layout as phase B.
        for (int c = sg_id; c < chunk_len; c += SgPerWg) {
          prep_shared(chunk_bos + c, c);
        }
        fill_v(chunk_bos, 0, chunk_len);
        sycl::group_barrier(item.get_group());
        // Phase B: barrier-free recurrence over the chunk.
        for (int c = 0; c < chunk_len; ++c) {
          step_shared(chunk_bos + c, c);
        }
      }
    }
  }
};

template <typename StateT, typename BetaT, int RowsPerSg, int SgPerWg,
          MtpStorePolicy Store, bool Transposed>
void launch_kda_mtp_fast_impl(sycl::queue& queue, const KdaMtpParams& p) {
  using Kernel = KdaMtpFastKernel<StateT, BetaT, RowsPerSg, SgPerWg, Store,
                                  Transposed>;
  // The kernel reads the head tile as int, and SYCL caps the global range
  // at INT_MAX work-items.
  TORCH_CHECK(int64_t{p.seqs} * p.heads * Kernel::kWgPerHead *
                      Kernel::kWgSize <=
                  std::numeric_limits<int32_t>::max(),
              "kda_mtp: N * H * ", Kernel::kWgPerHead * Kernel::kWgSize,
              " work-items must fit in int32, got N = ", p.seqs, ", H = ",
              p.heads);
  // dim3 is (x, y, z) = SYCL dims (2, 1, 0): the kernel reads the head tile
  // from get_group(2) and the sequence from get_group(1).
  const auto grid = compat::dim3(
      static_cast<unsigned>(p.heads) * Kernel::kWgPerHead,
      static_cast<unsigned>(p.seqs), 1);
  const auto block = compat::dim3(Kernel::kWgSize, 1, 1);
  compat::experimental::launch_properties launch_props{
      syclex::work_group_scratch_size(Kernel::kSmemBytes)};
  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<kMtpSgSize>, DEEPKLOX_GRF_PROP(kMtpGrfSize)};
  compat::experimental::launch_policy policy{grid, block, launch_props, kernel_props};
  compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(
      policy, queue, p);
}

// The transposed reduction pays off at <= 2 tokens per sequence, and with 4
// rows per sub-group also at <= 4 tokens when there are few (seq, head) pairs.
// Both bounds are on the average length (total_tokens / seqs): the per-sequence
// lengths are on the device, so a ragged batch may route a longer sequence,
// including its continuation chunks, to the transposed path.
// Its store writes packed bf16 pairs as dwords, so out rows must be 4-byte
// aligned.
template <typename StateT, typename BetaT, int RowsPerSg, int SgPerWg,
          MtpStorePolicy Store>
void launch_kda_mtp_fast(sycl::queue& queue, const KdaMtpParams& p) {
  if constexpr (RowsPerSg >= 4) {
    const bool out_dword_aligned =
        reinterpret_cast<uintptr_t>(p.out) % 4 == 0 && p.out_stride % 2 == 0;
    const bool few_pairs = int64_t{p.seqs} * p.heads <= 512 &&
                           p.total_tokens <= int64_t{4} * p.seqs;
    if (out_dword_aligned &&
        (p.total_tokens <= int64_t{2} * p.seqs || few_pairs)) {
      launch_kda_mtp_fast_impl<StateT, BetaT, RowsPerSg, SgPerWg, Store, true>(
          queue, p);
      return;
    }
  }
  launch_kda_mtp_fast_impl<StateT, BetaT, RowsPerSg, SgPerWg, Store, false>(
      queue, p);
}

// Fast-kernel layouts (RowsPerSg x SgPerWg).
enum class KdaMtpLayout { k4x8, k2x16, k4x4, k4x16 };

// DEEPKLOX_KDA_MTP_LAYOUT=4x8|2x16|4x4|4x16 overrides (tuning only).
template <typename StateT>
KdaMtpLayout kda_mtp_select_layout(const KdaMtpParams& p) {
  if (const char* env = std::getenv("DEEPKLOX_KDA_MTP_LAYOUT")) {
    if (std::strcmp(env, "4x8") == 0) return KdaMtpLayout::k4x8;
    if (std::strcmp(env, "2x16") == 0) return KdaMtpLayout::k2x16;
    if (std::strcmp(env, "4x4") == 0) return KdaMtpLayout::k4x4;
    if (std::strcmp(env, "4x16") == 0) return KdaMtpLayout::k4x16;
    TORCH_CHECK(env[0] == '\0',
                "kda_mtp: DEEPKLOX_KDA_MTP_LAYOUT must be 4x8, 2x16, 4x4 or 4x16, "
                "got ",
                env);
  }
  const int64_t pairs = int64_t{p.seqs} * p.heads;
  if (p.total_tokens > int64_t{4} * p.seqs) {
    return pairs <= 32 ? KdaMtpLayout::k2x16 : KdaMtpLayout::k4x8;
  }
  if constexpr (std::is_same_v<StateT, float>) {
    if (pairs <= 32) return KdaMtpLayout::k2x16;
    if (pairs <= 64) return KdaMtpLayout::k4x16;
    if (pairs <= 128 && p.total_tokens > int64_t{2} * p.seqs) {
      return KdaMtpLayout::k4x16;
    }
    return KdaMtpLayout::k2x16;
  }
  if (pairs <= 32) return KdaMtpLayout::k2x16;
  return KdaMtpLayout::k4x4;
}

// State write threshold for caching all written slots in L2 (.uc.wb) and
// final-state threshold for caching only the last token's state in L2.
constexpr int64_t kMtpWbMaxStateWriteBytes = int64_t{16} << 20;
constexpr int64_t kMtpMixedMaxFinalStateBytes = int64_t{16} << 20;

template <typename StateT>
MtpStorePolicy kda_mtp_select_state_store(const KdaMtpParams& p) {
  if (const char* env = std::getenv("DEEPKLOX_KDA_MTP_STORE")) {
    if (std::strcmp(env, "ucuc") == 0) return MtpStorePolicy::kUcUc;
    if (std::strcmp(env, "ucwb") == 0) return MtpStorePolicy::kUcWb;
    if (std::strcmp(env, "stuc") == 0) return MtpStorePolicy::kStUc;
    if (std::strcmp(env, "mixed") == 0) return MtpStorePolicy::kMixed;
    TORCH_CHECK(env[0] == '\0',
                "kda_mtp: DEEPKLOX_KDA_MTP_STORE must be ucuc, ucwb, stuc or mixed, got ",
                env);
  }
  if constexpr (std::is_same_v<StateT, bf16>) {
    return MtpStorePolicy::kStUc;
  }
  const int64_t state_slot_bytes =
      int64_t{kMtpHeadDim} * kMtpHeadDim * static_cast<int64_t>(sizeof(StateT));
  const int64_t state_write_bytes = p.total_tokens * p.heads * state_slot_bytes;
  if (state_write_bytes <= kMtpWbMaxStateWriteBytes) {
    return MtpStorePolicy::kUcWb;
  }
  const int64_t final_state_bytes =
      int64_t{p.seqs} * p.heads * state_slot_bytes;
  if (final_state_bytes <= kMtpMixedMaxFinalStateBytes) {
    return MtpStorePolicy::kMixed;
  }
  return MtpStorePolicy::kStUc;
}

template <typename StateT, typename BetaT, MtpStorePolicy Store>
void launch_kda_mtp_fast_layout(sycl::queue& queue, const KdaMtpParams& p) {
  switch (kda_mtp_select_layout<StateT>(p)) {
    case KdaMtpLayout::k4x8:
      launch_kda_mtp_fast<StateT, BetaT, 4, 8, Store>(queue, p);
      break;
    case KdaMtpLayout::k2x16:
      launch_kda_mtp_fast<StateT, BetaT, 2, 16, Store>(queue, p);
      break;
    case KdaMtpLayout::k4x4:
      launch_kda_mtp_fast<StateT, BetaT, 4, 4, Store>(queue, p);
      break;
    case KdaMtpLayout::k4x16:
      launch_kda_mtp_fast<StateT, BetaT, 4, 16, Store>(queue, p);
      break;
  }
}

// Calls launch(StateT{}, BetaT{}) with the runtime state and beta dtypes.
template <typename Launch>
void kda_mtp_dispatch_dtypes(bool state_bf16, bool beta_bf16, Launch&& launch) {
  if (state_bf16) {
    if (beta_bf16) {
      launch(bf16{}, bf16{});
    } else {
      launch(bf16{}, float{});
    }
  } else {
    if (beta_bf16) {
      launch(float{}, bf16{});
    } else {
      launch(float{}, float{});
    }
  }
}

bool kda_mtp_env_on(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

struct TokenLayout {
  int64_t batch;   // leading batch dim (1 for packed [total, ...] inputs)
  int64_t len;     // tokens per batch entry
  int64_t stride;  // element stride between consecutive tokens
};

// x is [total, H(, D)] or [B, T, H(, D)]; inner dims must be contiguous and
// consecutive tokens a single stride apart.
TokenLayout kda_mtp_token_layout(const at::Tensor& x, int inner_dims,
                                 const char* name) {
  TORCH_CHECK(x.is_xpu(), "kda_mtp: ", name, " must be on XPU");
  TORCH_CHECK(x.dim() == inner_dims + 1 || x.dim() == inner_dims + 2,
              "kda_mtp: ", name, " must have ", inner_dims + 1, " or ",
              inner_dims + 2, " dimensions, got ", x.dim());
  TORCH_CHECK(x.size(-1) <= 1 || x.stride(-1) == 1,
              "kda_mtp: ", name, " last dimension must be contiguous");
  if (inner_dims == 2) {
    TORCH_CHECK(x.size(-2) <= 1 || x.stride(-2) == x.size(-1),
                "kda_mtp: ", name, " [H, D] dimensions must be contiguous");
  }
  const int token_dim = static_cast<int>(x.dim() - inner_dims - 1);
  TokenLayout layout{1, x.size(token_dim), x.stride(token_dim)};
  if (token_dim == 1) {
    layout.batch = x.size(0);
    TORCH_CHECK(layout.batch <= 1 || layout.len == 0 ||
                    x.stride(0) == layout.len * layout.stride,
                "kda_mtp: ", name,
                " [B, T] dimensions must share a single token stride");
  }
  return layout;
}

at::Tensor kda_mtp_int32(const at::Tensor& x, const at::Tensor& q, const char* name) {
  TORCH_CHECK(x.is_xpu() && x.device() == q.device(),
              "kda_mtp: ", name, " must be on the same XPU device as q");
  TORCH_CHECK(x.scalar_type() == at::kInt || x.scalar_type() == at::kLong,
              "kda_mtp: ", name, " must be int32 or int64");
  return FLASH_NAMESPACE::kda_index_to_int32(x);
}

bool kda_mtp_aligned(const void* ptr, int64_t stride_elems, int64_t elem_size) {
  return reinterpret_cast<uintptr_t>(ptr) % 16 == 0 &&
      (stride_elems * elem_size) % 16 == 0;
}

}  // namespace

at::Tensor kda_mtp(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& state,
    const at::Tensor& state_indices,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& num_accepted_tokens,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<double>& lower_bound,
    const c10::optional<double>& scale,
    bool use_qk_l2norm,
    const c10::optional<int64_t>& null_block_id,
    const c10::optional<at::Tensor>& out) {
  // The arch check and the current stream below must refer to q's device.
  const c10::DeviceGuard device_guard(q.device());
  const auto device = q.device();
  TORCH_CHECK(is_xe3p_arch(device.index()),
              "kda_mtp: requires an Xe3P (CRI) device");
  kda_check_lower_bound(lower_bound, "kda_mtp");
  for (const auto* tensor : {&q, &k, &v, &g}) {
    TORCH_CHECK(tensor->scalar_type() == at::kBFloat16,
                "kda_mtp: q, k, v, and g must be bfloat16");
    TORCH_CHECK(tensor->sizes() == q.sizes(),
                "kda_mtp: q, k, v, and g must have identical shapes");
    TORCH_CHECK(tensor->device() == device,
                "kda_mtp: all tensors must be on the same XPU device");
  }
  const TokenLayout q_layout = kda_mtp_token_layout(q, 2, "q");
  const TokenLayout k_layout = kda_mtp_token_layout(k, 2, "k");
  const TokenLayout v_layout = kda_mtp_token_layout(v, 2, "v");
  const TokenLayout g_layout = kda_mtp_token_layout(g, 2, "g");
  const int64_t heads = q.size(-2);
  const int64_t head_dim = q.size(-1);
  TORCH_CHECK(head_dim > 0 && head_dim <= kMtpGenericWgSize,
              "kda_mtp: head_dim must be in [1, 256], got ", head_dim);
  TORCH_CHECK(heads > 0, "kda_mtp: heads must be > 0, got ", heads);
  const bool four_d = q.dim() == 4;

  TORCH_CHECK(beta.device() == device,
              "kda_mtp: all tensors must be on the same XPU device");
  TORCH_CHECK(beta.scalar_type() == at::kBFloat16 || beta.scalar_type() == at::kFloat,
              "kda_mtp: beta must be bfloat16 or float32");
  const TokenLayout beta_layout = kda_mtp_token_layout(beta, 1, "beta");
  TORCH_CHECK(beta.sizes() == q.sizes().slice(0, q.dim() - 1),
              "kda_mtp: beta must match q without the last dimension");

  TORCH_CHECK(state.device() == device,
              "kda_mtp: all tensors must be on the same XPU device");
  TORCH_CHECK(state.scalar_type() == at::kFloat || state.scalar_type() == at::kBFloat16,
              "kda_mtp: state must be float32 or bfloat16");
  TORCH_CHECK(state.dim() == 4 && state.size(1) == heads &&
                  state.size(2) == head_dim && state.size(3) == head_dim,
              "kda_mtp: state must have shape [pool, H, D, D]");
  TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == head_dim &&
                  state.stride(1) == head_dim * head_dim,
              "kda_mtp: state [H, D, D] dimensions must be contiguous");

  TORCH_CHECK(A_log.device() == device && dt_bias.device() == device,
              "kda_mtp: all tensors must be on the same XPU device");
  TORCH_CHECK(A_log.scalar_type() == at::kFloat && dt_bias.scalar_type() == at::kFloat,
              "kda_mtp: A_log and dt_bias must be float32");
  TORCH_CHECK(A_log.is_contiguous() && A_log.numel() == heads,
              "kda_mtp: A_log must be contiguous with H elements");
  TORCH_CHECK(dt_bias.is_contiguous() && dt_bias.numel() == heads * head_dim,
              "kda_mtp: dt_bias must be contiguous with H * D elements");

  // Sequences: packed varlen with cu_seqlens, otherwise uniform length T.
  int64_t seqs = 0;
  int64_t uniform_len = 0;
  at::Tensor cu;
  if (cu_seqlens.has_value()) {
    TORCH_CHECK(!four_d || q.size(0) == 1,
                "kda_mtp: 4D inputs with cu_seqlens need batch size 1");
    cu = kda_mtp_int32(*cu_seqlens, q, "cu_seqlens").contiguous();
    TORCH_CHECK(cu.dim() == 1 && cu.numel() >= 1,
                "kda_mtp: cu_seqlens must be 1D with N + 1 entries");
    seqs = cu.numel() - 1;
  } else if (four_d) {
    seqs = q.size(0);
    uniform_len = q.size(1);
  } else {
    seqs = q.size(0);
    uniform_len = 1;
  }
  const int64_t total_tokens = q_layout.batch * q_layout.len;

  at::Tensor indices = kda_mtp_int32(state_indices, q, "state_indices");
  if (indices.dim() == 1) {
    indices = indices.unsqueeze(1);
  }
  TORCH_CHECK(indices.dim() == 2,
              "kda_mtp: state_indices must have shape [N, num_spec + 1]");
  if (indices.size(1) > 1 && indices.stride(1) != 1) {
    indices = indices.contiguous();
  }
  TORCH_CHECK(indices.size(0) >= seqs,
              "kda_mtp: state_indices has ", indices.size(0),
              " rows but there are ", seqs, " sequences");
  TORCH_CHECK(indices.size(1) >= 1, "kda_mtp: state_indices needs >= 1 column");

  at::Tensor accepted;
  if (num_accepted_tokens.has_value()) {
    accepted = kda_mtp_int32(*num_accepted_tokens, q, "num_accepted_tokens").contiguous();
    TORCH_CHECK(accepted.dim() == 1 && accepted.numel() >= seqs,
                "kda_mtp: num_accepted_tokens must be 1D with >= N entries");
  }

  at::Tensor output;
  TokenLayout out_layout{1, 0, 0};
  if (out.has_value()) {
    output = *out;
    TORCH_CHECK(output.device() == device && output.scalar_type() == at::kBFloat16,
                "kda_mtp: out must be a bfloat16 XPU tensor");
    TORCH_CHECK(output.sizes() == v.sizes(),
                "kda_mtp: out must have the same shape as v");
    out_layout = kda_mtp_token_layout(output, 2, "out");
  } else {
    output = at::empty(v.sizes(), v.options());
    out_layout = kda_mtp_token_layout(output, 2, "out");
  }
  if (seqs == 0 || total_tokens == 0) {
    return output;
  }
  // The generic kernel's work-group id is the int (sequence, head) pair.
  TORCH_CHECK(seqs * heads <= std::numeric_limits<int32_t>::max(),
              "kda_mtp: N * H must fit in int32, got ", seqs, " * ", heads);

  const bool state_bf16 = state.scalar_type() == at::kBFloat16;
  const bool beta_bf16 = beta.scalar_type() == at::kBFloat16;

  KdaMtpParams p{};
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.k = reinterpret_cast<const bf16*>(k.data_ptr());
  p.v = reinterpret_cast<const bf16*>(v.data_ptr());
  p.g = reinterpret_cast<const bf16*>(g.data_ptr());
  p.beta = beta.data_ptr();
  p.a_log = A_log.data_ptr<float>();
  p.dt_bias = dt_bias.data_ptr<float>();
  p.state = state.data_ptr();
  p.out = reinterpret_cast<bf16*>(output.data_ptr());
  p.cu_seqlens = cu.defined() ? cu.data_ptr<int32_t>() : nullptr;
  p.indices = indices.data_ptr<int32_t>();
  p.num_accepted = accepted.defined() ? accepted.data_ptr<int32_t>() : nullptr;
  p.q_stride = q_layout.stride;
  p.k_stride = k_layout.stride;
  p.v_stride = v_layout.stride;
  p.g_stride = g_layout.stride;
  p.beta_stride = beta_layout.stride;
  p.out_stride = out_layout.stride;
  p.state_stride = state.stride(0);
  p.indices_stride = indices.stride(0);
  p.total_tokens = total_tokens;
  p.indices_cols = static_cast<int>(indices.size(1));
  p.seqs = static_cast<int>(seqs);
  p.heads = static_cast<int>(heads);
  p.head_dim = static_cast<int>(head_dim);
  p.uniform_len = static_cast<int>(uniform_len);
  p.state_rows = state.size(0);
  p.null_block_id = null_block_id.value_or(-1);
  p.has_null_block = null_block_id.has_value();
  p.has_lower_bound = lower_bound.has_value();
  p.use_qk_l2norm = use_qk_l2norm;
  p.lower_bound = static_cast<float>(lower_bound.value_or(0.0));
  p.lower_bound_base2 = lower_bound.has_value() &&
      std::abs(*lower_bound) <= kMtpBase2MaxLowerBound;
  p.scale = static_cast<float>(
      scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));

  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  const bool fast = head_dim == kMtpHeadDim &&
      !kda_mtp_env_on("DEEPKLOX_KDA_MTP_FORCE_GENERIC") &&
      kda_mtp_aligned(p.q, p.q_stride, 2) &&
      kda_mtp_aligned(p.k, p.k_stride, 2) &&
      kda_mtp_aligned(p.g, p.g_stride, 2) &&
      kda_mtp_aligned(p.dt_bias, 0, 4) &&
      kda_mtp_aligned(p.state, p.state_stride, state.element_size());

  at::Tensor work;
  if (!fast) {
    // SYCL caps the global range at INT_MAX work-items.
    TORCH_CHECK(seqs * heads * kMtpGenericWgSize <=
                    std::numeric_limits<int32_t>::max(),
                "kda_mtp: N * H * ", kMtpGenericWgSize,
                " work-items must fit in int32, got N = ", seqs, ", H = ",
                heads);
    work = at::empty({seqs, heads, head_dim, head_dim},
                     q.options().dtype(at::kFloat));
    p.work = work.data_ptr<float>();
  }
  kda_mtp_dispatch_dtypes(state_bf16, beta_bf16, [&](auto state_tag, auto beta_tag) {
    using StateT = decltype(state_tag);
    using BetaT = decltype(beta_tag);
    if (fast) {
      switch (kda_mtp_select_state_store<StateT>(p)) {
        case MtpStorePolicy::kUcUc:
          launch_kda_mtp_fast_layout<StateT, BetaT, MtpStorePolicy::kUcUc>(queue, p);
          break;
        case MtpStorePolicy::kUcWb:
          launch_kda_mtp_fast_layout<StateT, BetaT, MtpStorePolicy::kUcWb>(queue, p);
          break;
        case MtpStorePolicy::kStUc:
          launch_kda_mtp_fast_layout<StateT, BetaT, MtpStorePolicy::kStUc>(queue, p);
          break;
        case MtpStorePolicy::kMixed:
          launch_kda_mtp_fast_layout<StateT, BetaT, MtpStorePolicy::kMixed>(queue, p);
          break;
      }
      return;
    }
    launch_kda_mtp_generic<StateT, BetaT>(queue, p);
  });
  return output;
}

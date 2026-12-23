/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Single-pass streaming recurrent KDA prefill kernel for D == 128 on Xe3P.
// Each sub-group holds RowsPerSg state rows in fp32 registers across the whole
// sequence, reading initial state once and writing final state once.

#include "kda_short_prefill.h"

#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "kda_decode_common.h"
#include "kda_sg_reduce.hpp"
#include "kda_state_load.h"

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kHeadDim = 128;
constexpr int kSgSize = 16;
constexpr int kLaneElems = kHeadDim / kSgSize;
constexpr int kChunk = 8;

constexpr float kLog2e = 1.44269504f;
constexpr float kBase2MaxALog = 88.0f;
constexpr double kBase2MaxLowerBound = 0x1p64;

using bf16x8 = sycl::vec<bf16, kLaneElems>;
using floatx8 = sycl::vec<float, kLaneElems>;

inline void load8(const bf16* src, float (&dst)[kLaneElems]) {
  const bf16x8 in = *reinterpret_cast<const bf16x8*>(src);
  #pragma unroll
  for (int e = 0; e < kLaneElems; ++e) {
    dst[e] = static_cast<float>(in[e]);
  }
}

inline void load8(const float* src, float (&dst)[kLaneElems]) {
  const auto* p = reinterpret_cast<const sycl::float4*>(src);
  const sycl::float4 lo = p[0];
  const sycl::float4 hi = p[1];
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    dst[e] = lo[e];
    dst[4 + e] = hi[e];
  }
}

inline void store8(float* dst, const float (&src)[kLaneElems]) {
  floatx8 out;
  #pragma unroll
  for (int e = 0; e < kLaneElems; ++e) {
    out[e] = src[e];
  }
  *reinterpret_cast<floatx8*>(dst) = out;
}

template <typename T, bool UseA32>
inline void load_state8(const T* head_base, uint32_t lane_byte_off,
                        float (&dst)[kLaneElems]) {
  constexpr int kWords = 2 * sizeof(T);
  kda_state_u32v<kWords> data;
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (UseA32) {
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(head_base);
    asm volatile(
        "{\nlsc_load.ugm.st.uc (M1, 16) %0:d32x%3 flat(%1)[%2]:a32u \n}\n"
        : "=rw"(data)
        : "rw.u"(base_addr), "rw"(lane_byte_off), "P"(kWords)
        : "memory");
  } else {
    const uintptr_t addr =
        reinterpret_cast<uintptr_t>(head_base) + lane_byte_off;
    asm volatile("{\nlsc_load.ugm.st.uc (M1, 16) %0:d32x%2 flat[%1]:a64 \n}\n"
                 : "=rw"(data)
                 : "rw"(addr), "P"(kWords)
                 : "memory");
  }
#else
  std::memcpy(&data,
              reinterpret_cast<const char*>(head_base) + lane_byte_off,
              kLaneElems * sizeof(T));
#endif
  kda_unpack_state8<T>(data, dst);
}

#if defined(__SYCL_DEVICE_ONLY__)
template <KdaStateStore Store, bool UseA32, int N>
inline void store_state_words(uintptr_t head_base, uint32_t lane_byte_off,
                              const kda_state_u32v<N>& data) {
  if constexpr (UseA32) {
    if constexpr (Store == KdaStateStore::kStUc) {
      asm volatile(
          "{\nlsc_store.ugm.st.uc (M1, 16) flat(%1)[%2]:a32u %0:d32x%3 \n}\n"
          ::"rw"(data), "rw.u"(head_base), "rw"(lane_byte_off), "P"(N)
          : "memory");
    } else {
      asm volatile(
          "{\nlsc_store.ugm.uc.wb (M1, 16) flat(%1)[%2]:a32u %0:d32x%3 \n}\n"
          ::"rw"(data), "rw.u"(head_base), "rw"(lane_byte_off), "P"(N)
          : "memory");
    }
  } else {
    kda_store_state_words<Store, N>(head_base + lane_byte_off, data);
  }
}

template <KdaStateStore Store, bool UseA32>
inline void store_state8(bf16* head_base, uint32_t lane_byte_off,
                         const float (&src)[kLaneElems]) {
  bf16x8 tmp;
  #pragma unroll
  for (int e = 0; e < kLaneElems; ++e) {
    tmp[e] = bf16(src[e]);
  }
  store_state_words<Store, UseA32, kLaneElems / 2>(
      reinterpret_cast<uintptr_t>(head_base), lane_byte_off,
      sycl::bit_cast<kda_state_u32v<kLaneElems / 2>>(tmp));
}

template <KdaStateStore Store, bool UseA32>
inline void store_state8(float* head_base, uint32_t lane_byte_off,
                         const float (&src)[kLaneElems]) {
  kda_state_u32v<kLaneElems> data;
  #pragma unroll
  for (int e = 0; e < kLaneElems; ++e) {
    data[e] = sycl::bit_cast<uint32_t>(src[e]);
  }
  store_state_words<Store, UseA32, kLaneElems>(
      reinterpret_cast<uintptr_t>(head_base), lane_byte_off, data);
}
#else
template <KdaStateStore Store, bool UseA32>
inline void store_state8(bf16*, uint32_t, const float (&)[kLaneElems]) {}
template <KdaStateStore Store, bool UseA32>
inline void store_state8(float*, uint32_t, const float (&)[kLaneElems]) {}
#endif

template <typename StateT, typename BetaT, int RowsPerSg, int SgPerWg,
          KdaStateStore Store, bool Transposed, bool UseA32>
struct KdaShortPrefillKernel {
  static_assert(!Transposed || RowsPerSg >= 4,
                "transposed reduction needs >= 4 rows per sub-group");
  static constexpr int kRowsPerSg = RowsPerSg;
  static constexpr int kRowsPerWg = RowsPerSg * SgPerWg;
  static constexpr int kWgPerHead = kHeadDim / kRowsPerWg;
  static constexpr int kWgSize = kSgSize * SgPerWg;
  static_assert(kHeadDim % kRowsPerWg == 0, "rows must tile head_dim");
  static_assert(kRowsPerSg <= kSgSize, "one output lane per row");

  struct SharedTokens {
    float q[kChunk][kHeadDim];
    float k[kChunk][kHeadDim];
    float gamma[kChunk][kHeadDim];
    float v[kChunk][kRowsPerWg];
    float beta[kChunk];
  };
  static constexpr size_t kSmemBytes = sizeof(SharedTokens);

  const bf16* q_ptr;
  const bf16* k_ptr;
  const bf16* v_ptr;
  const bf16* g_ptr;
  const BetaT* beta_ptr;
  const float* a_log_ptr;
  const float* dt_bias_ptr;
  const StateT* src_state_ptr;
  StateT* dst_state_ptr;
  bf16* out_ptr;
  const int32_t* cu_ptr;
  const int32_t* indices_ptr;
  int64_t src_state_stride;
  int64_t dst_state_stride;
  int64_t state_rows;
  int64_t total_tokens;
  int seqs;
  int heads;
  float lower_bound;
  float scale;
  bool has_lower_bound;
  bool lower_bound_base2;
  bool use_qk_l2norm;
  bool pool_mode;
  bool has_initial_state;

  auto get(syclex::properties_tag) const {
    return syclex::properties{
        syclex::sub_group_size<kSgSize>,
        DEEPKLOX_GRF_PROP(128),
        syclex::work_group_scratch_size(kSmemBytes)};
  }

  void operator()(sycl::nd_item<2> item) const {
    const auto sg = item.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int tid = static_cast<int>(item.get_local_linear_id());
    const int n = static_cast<int>(item.get_group(0));
    const int head_tile = static_cast<int>(item.get_group(1));
    const int h_idx = head_tile / kWgPerHead;
    const int row_tile = head_tile - h_idx * kWgPerHead;
    const int wg_row0 = row_tile * kRowsPerWg;
    const int v0 = wg_row0 + sg_id * kRowsPerSg;
    const int key0 = lane * kLaneElems;
    const int64_t head_vec = static_cast<int64_t>(h_idx) * kHeadDim;
    const int64_t token_stride = static_cast<int64_t>(heads) * kHeadDim;
    const int64_t matrix = static_cast<int64_t>(kHeadDim) * kHeadDim;

    int64_t bos = cu_ptr[n];
    int64_t eos = cu_ptr[n + 1];
    bos = bos < 0 ? 0 : (bos > total_tokens ? total_tokens : bos);
    eos = eos < bos ? bos : (eos > total_tokens ? total_tokens : eos);

    if (n == seqs - 1 && eos < total_tokens && lane < kRowsPerSg) {
      for (int64_t t = eos; t < total_tokens; ++t) {
        out_ptr[t * token_stride + head_vec + v0 + lane] = bf16(0.0f);
      }
    }

    const int64_t slot = pool_mode ? static_cast<int64_t>(indices_ptr[n])
                                   : static_cast<int64_t>(n);
    if (pool_mode && (slot < 0 || slot >= state_rows)) {
      if (lane < kRowsPerSg) {
        for (int64_t t = bos; t < eos; ++t) {
          out_ptr[t * token_stride + head_vec + v0 + lane] = bf16(0.0f);
        }
      }
      return;
    }

    if (pool_mode && bos >= eos) {
      return;
    }

    const uint32_t row_byte_stride =
        static_cast<uint32_t>(kHeadDim * sizeof(StateT));
    const uint32_t base_byte_off =
        static_cast<uint32_t>((v0 * kHeadDim + key0) * sizeof(StateT));

    // Issue initial state loads first so Phase A hides memory latency.
    float s[kRowsPerSg][kLaneElems];
    if (has_initial_state) {
      const StateT* const src_head =
          src_state_ptr + slot * src_state_stride + h_idx * matrix;
      #pragma unroll
      for (int i = 0; i < kRowsPerSg; ++i) {
        load_state8<StateT, UseA32>(
            src_head, base_byte_off + static_cast<uint32_t>(i) * row_byte_stride,
            s[i]);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < kRowsPerSg; ++i) {
        #pragma unroll
        for (int e = 0; e < kLaneElems; ++e) {
          s[i][e] = 0.0f;
        }
      }
    }

    if (bos < eos) {
      float dt[kLaneElems];
      load8(dt_bias_ptr + head_vec + key0, dt);
      const float a_log = a_log_ptr[h_idx];
      const bool gate_base2 = lower_bound_base2 && a_log <= kBase2MaxALog;
      const float a_exp = sycl::native::exp(a_log);
      const float a = gate_base2 ? -a_exp * kLog2e : a_exp;

      SharedTokens& sm = *deepklox::scratch_ptr<SharedTokens>();

      for (int64_t chunk_bos = bos; chunk_bos < eos; chunk_bos += kChunk) {
        const int chunk_len = static_cast<int>(
            eos - chunk_bos < kChunk ? eos - chunk_bos : kChunk);
        if (chunk_bos > bos) {
          sycl::group_barrier(item.get_group());
        }

        // Phase A: work-group cooperatively prepares chunk tokens into SLM.
        for (int c = sg_id; c < chunk_len; c += SgPerWg) {
          const int64_t t = chunk_bos + c;
          const int64_t vec_off = t * token_stride + head_vec + key0;
          float q[kLaneElems];
          float k[kLaneElems];
          float g[kLaneElems];
          load8(q_ptr + vec_off, q);
          load8(k_ptr + vec_off, k);
          load8(g_ptr + vec_off, g);
          if (use_qk_l2norm) {
            kda_l2norm_qk(q, k, scale, [&](float& q_sq, float& k_sq) {
              kda_reduce::qk_norm_sums<kSgSize>(sg, lane, q_sq, k_sq);
            });
          } else {
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) {
              q[e] *= scale;
            }
          }
          float gamma_tmp[kLaneElems];
          #pragma unroll
          for (int e = 0; e < kLaneElems; ++e) {
            const float x = g[e] + dt[e];
            if (gate_base2) {
              gamma_tmp[e] = sycl::native::exp2(
                  lower_bound * kLog2e *
                  sycl::native::recip(1.0f + sycl::native::exp2(a * x)));
            } else if (has_lower_bound) {
              gamma_tmp[e] = kda_decode_decay(a, x, true, lower_bound);
            } else {
              // Use log1p so negative tails amplified by large exp(A_log) stay accurate.
              const float sp = sycl::fmax(x, 0.0f) +
                               sycl::log1p(sycl::exp(-sycl::fabs(x)));
              gamma_tmp[e] = sycl::exp(-a * sp);
            }
          }
          store8(&sm.q[c][key0], q);
          store8(&sm.k[c][key0], k);
          store8(&sm.gamma[c][key0], gamma_tmp);
          if (lane == 0) {
            const float raw = static_cast<float>(
                beta_ptr[t * static_cast<int64_t>(heads) + h_idx]);
            sm.beta[c] = 1.0f / (1.0f + sycl::native::exp(-raw));
          }
        }
        for (int idx = tid; idx < chunk_len * kRowsPerWg; idx += kWgSize) {
          const int c = idx / kRowsPerWg;
          const int r = idx - c * kRowsPerWg;
          sm.v[c][r] = static_cast<float>(
              v_ptr[(chunk_bos + c) * token_stride + head_vec + wg_row0 + r]);
        }
        sycl::group_barrier(item.get_group());

        // Phase B: barrier-free recurrence in registers over the chunk.
        for (int c = 0; c < chunk_len; ++c) {
          const int64_t t = chunk_bos + c;
          float q[kLaneElems];
          float k[kLaneElems];
          float gamma[kLaneElems];
          load8(&sm.q[c][key0], q);
          load8(&sm.k[c][key0], k);
          load8(&sm.gamma[c][key0], gamma);

          constexpr int kSpan = kSgSize / kRowsPerSg;
          float v_hat[kRowsPerSg];
          #pragma unroll
          for (int i = 0; i < kRowsPerSg; ++i) {
            float vh = 0.0f;
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) {
              s[i][e] *= gamma[e];
              vh = sycl::fma(s[i][e], k[e], vh);
            }
            v_hat[i] = vh;
          }

          float vh_sum = 0.0f;
          if constexpr (Transposed) {
            vh_sum = kda_reduce::sg_transpose_sum<kRowsPerSg, kSgSize / 2>(
                sg, lane, v_hat);
          } else {
            #pragma unroll
            for (int i = 0; i < kRowsPerSg; ++i) {
              v_hat[i] =
                  sycl::reduce_over_group(sg, v_hat[i], sycl::plus<float>());
            }
          }

          const float beta = sm.beta[c];
          using v_vec_t = sycl::vec<float, kRowsPerSg>;
          const v_vec_t v_rows = *reinterpret_cast<const v_vec_t*>(
              &sm.v[c][sg_id * kRowsPerSg]);
          float y_out[kRowsPerSg];
          #pragma unroll
          for (int i = 0; i < kRowsPerSg; ++i) {
            const float vh = Transposed
                ? sycl::select_from_group(
                      sg, vh_sum, static_cast<size_t>(i * kSpan))
                : v_hat[i];
            const float delta = beta * (v_rows[i] - vh);
            float yy = 0.0f;
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) {
              s[i][e] = sycl::fma(k[e], delta, s[i][e]);
              yy = sycl::fma(s[i][e], q[e], yy);
            }
            y_out[i] = yy;
          }

          float out_value = 0.0f;
          if constexpr (Transposed) {
            out_value = kda_reduce::sg_transpose_sum<kRowsPerSg, kSgSize / 2>(
                sg, lane, y_out);
          } else {
            #pragma unroll
            for (int i = 0; i < kRowsPerSg; ++i) {
              const float row_out =
                  sycl::reduce_over_group(sg, y_out[i], sycl::plus<float>());
              out_value = lane == i ? row_out : out_value;
            }
          }

          bf16* const out_base = out_ptr + t * token_stride + head_vec + v0;
          if constexpr (Transposed) {
            static_assert(kRowsPerSg % 2 == 0,
                          "packed out store needs even RowsPerSg");
            uint32_t packed[kRowsPerSg / 2];
            #pragma unroll
            for (int i = 0; i < kRowsPerSg; i += 2) {
              const float a_out = sycl::select_from_group(
                  sg, out_value, static_cast<size_t>(i * kSpan));
              const float b_out = sycl::select_from_group(
                  sg, out_value, static_cast<size_t>((i + 1) * kSpan));
              packed[i / 2] =
                  static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(a_out))) |
                  (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(b_out)))
                   << 16);
            }
            if (lane == 0) {
              if constexpr (kRowsPerSg == 4) {
                const uint64_t packed64 =
                    static_cast<uint64_t>(packed[0]) |
                    (static_cast<uint64_t>(packed[1]) << 32);
                *reinterpret_cast<uint64_t*>(out_base) = packed64;
              } else {
                #pragma unroll
                for (int i = 0; i < kRowsPerSg / 2; ++i) {
                  reinterpret_cast<uint32_t*>(out_base)[i] = packed[i];
                }
              }
            }
          } else if (lane < kRowsPerSg) {
            out_base[lane] = static_cast<bf16>(out_value);
          }
        }
      }
    }

    // Write final state once per (sequence, head).
    StateT* const dst_head =
        dst_state_ptr + slot * dst_state_stride + h_idx * matrix;
    #pragma unroll
    for (int i = 0; i < kRowsPerSg; ++i) {
      store_state8<Store, UseA32>(
          dst_head, base_byte_off + static_cast<uint32_t>(i) * row_byte_stride,
          s[i]);
    }
  }
};

template <typename StateT, typename BetaT, int RowsPerSg, int SgPerWg,
          KdaStateStore Store, bool Transposed, bool UseA32>
void launch_kernel(
    sycl::queue& queue,
    const bf16* q_ptr, const bf16* k_ptr, const bf16* v_ptr, const bf16* g_ptr,
    const BetaT* beta_ptr, const float* a_log_ptr, const float* dt_bias_ptr,
    const StateT* src_state_ptr, StateT* dst_state_ptr, bf16* out_ptr,
    const int32_t* cu_ptr, const int32_t* indices_ptr,
    int64_t src_state_stride, int64_t dst_state_stride, int64_t state_rows,
    int64_t total_tokens, int seqs, int heads,
    float lower_bound, float scale, bool has_lower_bound,
    bool lower_bound_base2, bool use_qk_l2norm, bool pool_mode,
    bool has_initial_state) {
  using Kernel = KdaShortPrefillKernel<StateT, BetaT, RowsPerSg, SgPerWg,
                                       Store, Transposed, UseA32>;
  const sycl::range<2> local(1, Kernel::kWgSize);
  const sycl::range<2> global(
      static_cast<size_t>(seqs),
      static_cast<size_t>(heads) * Kernel::kWgPerHead * Kernel::kWgSize);
  deepklox::nd_launch<Kernel>(
      queue, global, local,
      Kernel{q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, a_log_ptr, dt_bias_ptr,
             src_state_ptr, dst_state_ptr, out_ptr, cu_ptr, indices_ptr,
             src_state_stride, dst_state_stride, state_rows, total_tokens,
             seqs, heads, lower_bound, scale, has_lower_bound,
             lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state});
}

template <typename StateT, typename BetaT>
void dispatch_layout_and_policy(
    sycl::queue& queue,
    const bf16* q_ptr, const bf16* k_ptr, const bf16* v_ptr, const bf16* g_ptr,
    const BetaT* beta_ptr, const float* a_log_ptr, const float* dt_bias_ptr,
    const StateT* src_state_ptr, StateT* dst_state_ptr, bf16* out_ptr,
    const int32_t* cu_ptr, const int32_t* indices_ptr,
    int64_t src_state_stride, int64_t dst_state_stride, int64_t state_rows,
    int64_t total_tokens, int seqs, int heads,
    float lower_bound, float scale, bool has_lower_bound,
    bool lower_bound_base2, bool use_qk_l2norm, bool pool_mode,
    bool has_initial_state) {
  // Keep final state in L2/LLC when unique state fits within half of the 32 MiB
  // LLC; otherwise stream out via .st.uc.
  const int64_t state_bytes = static_cast<int64_t>(seqs) * heads *
      kHeadDim * kHeadDim * static_cast<int64_t>(sizeof(StateT));
  constexpr int64_t kLlcUniqueBytes = 16LL << 20;
  const bool use_wb = state_bytes <= kLlcUniqueBytes;
  // Very short sequences (avg <= 3 tokens) benefit from 2x16 higher sub-group
  // parallelism; longer ones benefit from 4x8 lower SLM traffic and transposed
  // reductions.
  const bool use_2x16 = total_tokens <= static_cast<int64_t>(seqs) * 3;

  if (use_2x16) {
    if (use_wb) {
      launch_kernel<StateT, BetaT, 2, 16, KdaStateStore::kUcWb, false, false>(
          queue, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, a_log_ptr, dt_bias_ptr,
          src_state_ptr, dst_state_ptr, out_ptr, cu_ptr, indices_ptr,
          src_state_stride, dst_state_stride, state_rows, total_tokens,
          seqs, heads, lower_bound, scale, has_lower_bound,
          lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state);
    } else {
      launch_kernel<StateT, BetaT, 2, 16, KdaStateStore::kStUc, false, false>(
          queue, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, a_log_ptr, dt_bias_ptr,
          src_state_ptr, dst_state_ptr, out_ptr, cu_ptr, indices_ptr,
          src_state_stride, dst_state_stride, state_rows, total_tokens,
          seqs, heads, lower_bound, scale, has_lower_bound,
          lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state);
    }
  } else {
    if (use_wb) {
      launch_kernel<StateT, BetaT, 4, 8, KdaStateStore::kUcWb, true, true>(
          queue, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, a_log_ptr, dt_bias_ptr,
          src_state_ptr, dst_state_ptr, out_ptr, cu_ptr, indices_ptr,
          src_state_stride, dst_state_stride, state_rows, total_tokens,
          seqs, heads, lower_bound, scale, has_lower_bound,
          lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state);
    } else {
      launch_kernel<StateT, BetaT, 4, 8, KdaStateStore::kStUc, true, true>(
          queue, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, a_log_ptr, dt_bias_ptr,
          src_state_ptr, dst_state_ptr, out_ptr, cu_ptr, indices_ptr,
          src_state_stride, dst_state_stride, state_rows, total_tokens,
          seqs, heads, lower_bound, scale, has_lower_bound,
          lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state);
    }
  }
}

template <typename StateT>
void dispatch_beta_type(
    sycl::queue& queue,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta, const at::Tensor& cu_seqlens,
    const at::Tensor& A_log, const at::Tensor& dt_bias,
    const StateT* src_state_ptr, StateT* dst_state_ptr, at::Tensor& output,
    const at::Tensor& state_indices, int64_t src_state_stride,
    int64_t dst_state_stride, int64_t state_rows, int64_t total_tokens,
    int seqs, int heads, float lower_bound, float scale, bool has_lower_bound,
    bool lower_bound_base2, bool use_qk_l2norm, bool pool_mode,
    bool has_initial_state) {
  const auto* q_ptr = reinterpret_cast<const bf16*>(q.data_ptr());
  const auto* k_ptr = reinterpret_cast<const bf16*>(k.data_ptr());
  const auto* v_ptr = reinterpret_cast<const bf16*>(v.data_ptr());
  const auto* g_ptr = reinterpret_cast<const bf16*>(g.data_ptr());
  const auto* a_log_ptr = A_log.data_ptr<float>();
  const auto* dt_bias_ptr = dt_bias.data_ptr<float>();
  auto* out_ptr = reinterpret_cast<bf16*>(output.data_ptr());
  const auto* cu_ptr = cu_seqlens.data_ptr<int32_t>();
  const auto* idx_ptr = pool_mode ? state_indices.data_ptr<int32_t>() : nullptr;

  if (beta.scalar_type() == at::kBFloat16) {
    dispatch_layout_and_policy<StateT, bf16>(
        queue, q_ptr, k_ptr, v_ptr, g_ptr,
        reinterpret_cast<const bf16*>(beta.data_ptr()), a_log_ptr, dt_bias_ptr,
        src_state_ptr, dst_state_ptr, out_ptr, cu_ptr, idx_ptr,
        src_state_stride, dst_state_stride, state_rows, total_tokens,
        seqs, heads, lower_bound, scale, has_lower_bound,
        lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state);
  } else {
    dispatch_layout_and_policy<StateT, float>(
        queue, q_ptr, k_ptr, v_ptr, g_ptr, beta.data_ptr<float>(),
        a_log_ptr, dt_bias_ptr, src_state_ptr, dst_state_ptr, out_ptr,
        cu_ptr, idx_ptr, src_state_stride, dst_state_stride, state_rows,
        total_tokens, seqs, heads, lower_bound, scale, has_lower_bound,
        lower_bound_base2, use_qk_l2norm, pool_mode, has_initial_state);
  }
}

inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace

namespace FLASH_NAMESPACE {

bool kda_short_prefill_aligned(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& dt_bias,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& final_state,
    const std::optional<at::Tensor>& out) {
  if (!is_aligned_16(q.data_ptr()) || !is_aligned_16(k.data_ptr()) ||
      !is_aligned_16(v.data_ptr()) || !is_aligned_16(g.data_ptr()) ||
      !is_aligned_16(dt_bias.data_ptr())) {
    return false;
  }
  if (out.has_value() &&
      (reinterpret_cast<uintptr_t>(out->data_ptr()) & 7u) != 0u) {
    return false;
  }
  const int64_t elem_size = final_state.element_size();
  if (!is_aligned_16(final_state.data_ptr()) ||
      ((final_state.stride(0) * elem_size) & 15) != 0) {
    return false;
  }
  if (initial_state.has_value()) {
    if (!is_aligned_16(initial_state->data_ptr()) ||
        ((initial_state->stride(0) * elem_size) & 15) != 0) {
      return false;
    }
  }
  return true;
}

at::Tensor kda_short_prefill_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    std::optional<float> lower_bound,
    float scale,
    bool use_qk_l2norm,
    bool pool_mode,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& state_indices,
    at::Tensor& final_state,
    const std::optional<at::Tensor>& out) {
  const c10::DeviceGuard device_guard(q.device());
  at::Tensor output = out.has_value() ? *out : at::empty_like(q);
  const int seqs = static_cast<int>(cu_seqlens.numel() - 1);
  const int heads = static_cast<int>(q.size(1));
  const int64_t total_tokens = q.size(0);
  if (seqs == 0) {
    return output;
  }

  const bool has_initial_state = initial_state.has_value();
  const bool has_lower_bound = lower_bound.has_value();
  const float lb_val = has_lower_bound ? *lower_bound : 0.0f;
  const bool lb_base2 = has_lower_bound &&
      std::abs(static_cast<double>(lb_val)) <= kBase2MaxLowerBound;
  const int64_t src_stride =
      has_initial_state ? initial_state->stride(0) : 0;
  const int64_t dst_stride = final_state.stride(0);
  const int64_t state_rows = final_state.size(0);

  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  if (final_state.scalar_type() == at::kFloat) {
    const float* src_ptr =
        has_initial_state ? initial_state->data_ptr<float>() : nullptr;
    dispatch_beta_type<float>(
        queue, q, k, v, g, beta, cu_seqlens, A_log, dt_bias, src_ptr,
        final_state.data_ptr<float>(), output, state_indices, src_stride,
        dst_stride, state_rows, total_tokens, seqs, heads, lb_val, scale,
        has_lower_bound, lb_base2, use_qk_l2norm, pool_mode, has_initial_state);
  } else {
    const bf16* src_ptr = has_initial_state
        ? reinterpret_cast<const bf16*>(initial_state->data_ptr())
        : nullptr;
    dispatch_beta_type<bf16>(
        queue, q, k, v, g, beta, cu_seqlens, A_log, dt_bias, src_ptr,
        reinterpret_cast<bf16*>(final_state.data_ptr()), output, state_indices,
        src_stride, dst_stride, state_rows, total_tokens, seqs, heads, lb_val,
        scale, has_lower_bound, lb_base2, use_qk_l2norm, pool_mode,
        has_initial_state);
  }
  return output;
}

}  // namespace FLASH_NAMESPACE

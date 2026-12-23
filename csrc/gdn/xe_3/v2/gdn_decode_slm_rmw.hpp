/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

/*! \file
 *  \brief Fused-recurrent GDN decode kernel for Xe3P (T = 1, K = 128, V % 32 ==
 * 0).
 *
 *  192 GRF streaming in-place RMW with a 4-SG cooperative SLM prolog (1.6 KiB)
 *  and a single coalesced SG0 epilog store. State reads are issued before the
 *  prolog barrier to overlap memory latency with Q/K/gate/V loading.
 */

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>

#include "cutlass/bfloat16.h"
#include "gdn/kernels/xe35_device_info.hpp"
#include "gdn/xe_3/v2/gdn_gate_math.hpp"
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::gdn::detail::recurrent {

static constexpr int kDecodeSlmHeadKDim = 128;
static constexpr int kDecodeSlmSGSize = 16;
static constexpr int kDecodeSlmKBucket =
    kDecodeSlmHeadKDim / kDecodeSlmSGSize; // 8
/* The working set (state bytes of the call) up to which the state loads and
 * stores keep their lines in L2: half the device's L2. */
static constexpr int64_t kDecodeSlmWarmL2Divisor = 2;
/* Fewest total v heads (batch x v heads) per Xe-core for this kernel to take a
 * call. */
static constexpr int64_t kDecodeSlmMinHeadsPerXeCore = 4;

template <typename Params, typename StateT, typename GatePolicy, int SGsPerWG,
          int RowsPerSG, cute::XeLoadCachePolicy RdPolicy,
          cute::XeStoreCachePolicy WrPolicy>
struct GdnDecodeSlmRmwKernel {
  static constexpr int kBV = SGsPerWG * RowsPerSG;
  static constexpr int kWorkgroupSize = SGsPerWG * kDecodeSlmSGSize;
  static constexpr bool kStateBf16 =
      std::is_same_v<StateT, cutlass::bfloat16_t>;

  static_assert(SGsPerWG >= 4 && SGsPerWG <= 16);
  static_assert(RowsPerSG == 2 || RowsPerSG == 4);
  static_assert(kBV == 32);

  // 1,600 B SLM layout (64 B aligned sections):
  //   [0..512)    : float slm_q[128]
  //   [512..1024) : float slm_k[128]
  //   [1024..1088): float slm_meta[2] (expG, beta)
  //   [1088..1216): float slm_v[32]
  //   [1280..1344): uint16_t slm_o[32] (bf16 raw bits)
  static constexpr size_t kSlmBytes = 1600;

  using Bf16 = cutlass::bfloat16_t;

  Params p;

  // maximum_registers<192> requires DPC++ 2026.4; older toolchains take 128.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
  static constexpr int kGrf = 192;
#else
  static constexpr int kGrf = 128;
#endif

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kDecodeSlmSGSize>,
                              DEEPKLOX_GRF_PROP(kGrf),
                              syclex::work_group_scratch_size(kSlmBytes)};
  }

  void operator()(sycl::nd_item<3> item) const {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace cute;
    auto sg = item.get_sub_group();
    const int batch_idx = static_cast<int>(item.get_group(0));
    const int vh = static_cast<int>(item.get_group(1));
    const int v_split = static_cast<int>(item.get_group(2));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    const int num_v_heads = p.num_v_heads;
    const int head_v_dim = p.head_v_dim;
    const int kh = vh / (num_v_heads / p.num_k_heads);
    const int v_group_start = v_split * kBV;
    const int v_start = v_group_start + sg_id * RowsPerSG;

    const int init_slot = p.cache_indices[batch_idx];
    const int64_t out_group_off =
        (static_cast<int64_t>(batch_idx) * num_v_heads + vh) * head_v_dim +
        v_group_start;

    // Inactive slot (-1): zero OUT, touch zero state, exit before any barrier.
    if (init_slot < 0) {
      if (sg_id == 0) {
        using OutZeroStore =
            XE_STORE<uint32_t, uint32_t, XeStoreCachePolicy::kUC_WB_WB>;
        const uint32_t zero = 0u;
        auto *out_u32 =
            reinterpret_cast<uint32_t *>(p.core_attn_out + out_group_off);
        OutZeroStore::copy(zero, out_u32[lane]);
      }
      return;
    }

    // ---- 1. Issue early state reads BEFORE cooperative SLM prolog ----
    const int64_t head_state_size =
        static_cast<int64_t>(head_v_dim) * kDecodeSlmHeadKDim;
    const StateT *const S_base =
        p.ssm_state + static_cast<int64_t>(init_slot) * p.ssm_state_stride_0 +
        static_cast<int64_t>(vh) * head_state_size +
        static_cast<int64_t>(v_start) * kDecodeSlmHeadKDim;
    const StateT *const S_load =
        p.ssm_state_in == nullptr
            ? S_base
            : p.ssm_state_in +
                  static_cast<int64_t>(init_slot) * p.ssm_state_in_stride_0 +
                  static_cast<int64_t>(vh) * head_state_size +
                  static_cast<int64_t>(v_start) * kDecodeSlmHeadKDim;

    using Vec4U32 = intel::vector_t<uint32_t, 4>;
    using Vec8F32 = intel::vector_t<float, 8>;
    using RawSlice = std::conditional_t<kStateBf16, Vec4U32, Vec8F32>;
    using StateLoad = XE_LOAD<RawSlice, RawSlice, RdPolicy>;
    using StateStore = XE_STORE<RawSlice, RawSlice, WrPolicy>;

    RawSlice s_raw[RowsPerSG];
    CUTE_UNROLL
    for (int r = 0; r < RowsPerSG; ++r) {
      const StateT *row_ptr = S_load +
                              static_cast<int64_t>(r) * kDecodeSlmHeadKDim +
                              lane * kDecodeSlmKBucket;
      StateLoad::copy(*reinterpret_cast<const RawSlice *>(row_ptr), s_raw[r]);
    }

    // ---- 2. Cooperative 4-SG SLM prolog ----
    auto *slm_bytes = deepklox::scratch_ptr<uint8_t>();
    auto *slm_q = reinterpret_cast<float *>(slm_bytes + 0);
    auto *slm_k = reinterpret_cast<float *>(slm_bytes + 512);
    auto *slm_meta = reinterpret_cast<float *>(slm_bytes + 1024);
    auto *slm_v = reinterpret_cast<float *>(slm_bytes + 1088);
    auto *slm_o = reinterpret_cast<uint16_t *>(slm_bytes + 1280);

    using QkSlice = Vec4U32; // 8 bf16 per lane

    auto sg_reduce_sum16 = [&](float x) {
      return gate_math::sg16_reduce_sum(sg, x);
    };

    if (sg_id == 0) {
      const int64_t q_off =
          (static_cast<int64_t>(batch_idx) * p.num_k_heads + kh) *
              kDecodeSlmHeadKDim +
          lane * kDecodeSlmKBucket;
      const QkSlice q_raw = *reinterpret_cast<const QkSlice *>(p.q + q_off);
      Vec8F32 q_f;
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        const uint32_t pair = q_raw[i];
        q_f[2 * i + 0] = sycl::bit_cast<float>((pair & 0xFFFFu) << 16);
        q_f[2 * i + 1] = sycl::bit_cast<float>(pair & 0xFFFF0000u);
      }
      float mult = (p.q_scale == 0.0f)
                       ? sycl::rsqrt(static_cast<float>(kDecodeSlmHeadKDim))
                       : p.q_scale;
      if (p.use_qk_l2norm) {
        float sum_sq = 0.0f;
        CUTE_UNROLL
        for (int c = 0; c < 8; ++c)
          sum_sq = sycl::fma(q_f[c], q_f[c], sum_sq);
        mult *= gate_math::inv_l2norm(sg_reduce_sum16(sum_sq));
      }
      CUTE_UNROLL
      for (int c = 0; c < 8; ++c)
        q_f[c] *= mult;
      *reinterpret_cast<Vec8F32 *>(slm_q + lane * 8) = q_f;
    } else if (sg_id == 1) {
      const int64_t k_off =
          (static_cast<int64_t>(batch_idx) * p.num_k_heads + kh) *
              kDecodeSlmHeadKDim +
          lane * kDecodeSlmKBucket;
      const QkSlice k_raw = *reinterpret_cast<const QkSlice *>(p.k + k_off);
      Vec8F32 k_f;
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        const uint32_t pair = k_raw[i];
        k_f[2 * i + 0] = sycl::bit_cast<float>((pair & 0xFFFFu) << 16);
        k_f[2 * i + 1] = sycl::bit_cast<float>(pair & 0xFFFF0000u);
      }
      if (p.use_qk_l2norm) {
        float sum_sq = 0.0f;
        CUTE_UNROLL
        for (int c = 0; c < 8; ++c)
          sum_sq = sycl::fma(k_f[c], k_f[c], sum_sq);
        const float inv_n = gate_math::inv_l2norm(sg_reduce_sum16(sum_sq));
        CUTE_UNROLL
        for (int c = 0; c < 8; ++c)
          k_f[c] *= inv_n;
      }
      *reinterpret_cast<Vec8F32 *>(slm_k + lane * 8) = k_f;
    } else if (sg_id == 2) {
      if (lane == 0) {
        const int64_t g_idx =
            GatePolicy::kTokenMajorGates
                ? static_cast<int64_t>(batch_idx) * num_v_heads + vh
                : static_cast<int64_t>(vh) * p.total_seqlen + batch_idx;
        float exp_g, beta_val;
        if constexpr (GatePolicy::kPrecomputed) {
          exp_g = sycl::fmax(static_cast<float>(p.a[g_idx]), 1e-30f);
          beta_val = static_cast<float>(p.b[g_idx]);
        } else {
          const float a_val = static_cast<float>(p.a[g_idx]);
          const float b_val = static_cast<float>(p.b[g_idx]);
          const float a_neg = gate_math::decay_rate(p.A_log[vh]);
          const float dt_b = static_cast<float>(p.dt_bias[vh]);
          const float x = a_val + dt_b;
          const float sp = gate_math::act_softplus(x);
          exp_g = sycl::native::exp2((sp * a_neg) * 1.44269504088896340736f);
          const float z =
              sycl::native::exp2(-sycl::fabs(b_val) * 1.44269504088896340736f);
          const float r = sycl::native::recip(1.0f + z);
          beta_val = (b_val >= 0.0f) ? r : (z * r);
        }
        slm_meta[0] = exp_g;
        slm_meta[1] = beta_val;
      }
    } else if (sg_id == 3) {
      const int64_t v_off =
          (static_cast<int64_t>(batch_idx) * num_v_heads + vh) * head_v_dim +
          v_group_start + 2 * lane;
      const uint32_t v_pair = *reinterpret_cast<const uint32_t *>(p.v + v_off);
      slm_v[2 * lane + 0] = sycl::bit_cast<float>((v_pair & 0xFFFFu) << 16);
      slm_v[2 * lane + 1] = sycl::bit_cast<float>(v_pair & 0xFFFF0000u);
    }

    // Local-space-only barrier: fences SLM without stalling early global state
    // reads!
    item.barrier(sycl::access::fence_space::local_space);

    // ---- 3. Load Q, K, (expG, beta), V from SLM ----
    const Vec8F32 q_reg = *reinterpret_cast<const Vec8F32 *>(slm_q + lane * 8);
    const Vec8F32 k_reg = *reinterpret_cast<const Vec8F32 *>(slm_k + lane * 8);
    const float exp_g = slm_meta[0];
    const float beta_val = slm_meta[1];

    float v_reg[RowsPerSG];
    CUTE_UNROLL
    for (int r = 0; r < RowsPerSG; ++r)
      v_reg[r] = slm_v[sg_id * RowsPerSG + r];

    // Resolve output state pointer (in-place or separate out_cache_indices).
    StateT *out_state_base = const_cast<StateT *>(S_base);
    if (p.out_cache_indices != nullptr) {
      const int out_slot = p.out_cache_indices[batch_idx];
      out_state_base =
          out_slot < 0
              ? nullptr
              : p.ssm_state +
                    static_cast<int64_t>(out_slot) * p.ssm_state_stride_0 +
                    static_cast<int64_t>(vh) * head_state_size +
                    static_cast<int64_t>(v_start) * kDecodeSlmHeadKDim;
    }

    // ---- 4. Pipelined 2-Row In-Place RMW Loop ----
    float o_reg[RowsPerSG];
    constexpr int kPairs = RowsPerSG / 2;
    CUTE_UNROLL
    for (int pr = 0; pr < kPairs; ++pr) {
      Vec8F32 s0, s1;
      if constexpr (kStateBf16) {
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          const uint32_t p0 = s_raw[2 * pr + 0][i];
          const uint32_t p1 = s_raw[2 * pr + 1][i];
          s0[2 * i + 0] = sycl::bit_cast<float>((p0 & 0xFFFFu) << 16);
          s0[2 * i + 1] = sycl::bit_cast<float>(p0 & 0xFFFF0000u);
          s1[2 * i + 0] = sycl::bit_cast<float>((p1 & 0xFFFFu) << 16);
          s1[2 * i + 1] = sycl::bit_cast<float>(p1 & 0xFFFF0000u);
        }
      } else {
        s0 = s_raw[2 * pr + 0];
        s1 = s_raw[2 * pr + 1];
      }

      float kv0 = 0.0f, kv1 = 0.0f;
      CUTE_UNROLL
      for (int c = 0; c < 8; ++c) {
        kv0 = sycl::fma(s0[c], k_reg[c], kv0);
        kv1 = sycl::fma(s1[c], k_reg[c], kv1);
      }
      kv0 = sg_reduce_sum16(kv0);
      kv1 = sg_reduce_sum16(kv1);

      const float delta0 = beta_val * (v_reg[2 * pr + 0] - exp_g * kv0);
      const float delta1 = beta_val * (v_reg[2 * pr + 1] - exp_g * kv1);

      float o0 = 0.0f, o1 = 0.0f;
      CUTE_UNROLL
      for (int c = 0; c < 8; ++c) {
        s0[c] = sycl::fma(k_reg[c], delta0, s0[c] * exp_g);
        s1[c] = sycl::fma(k_reg[c], delta1, s1[c] * exp_g);
        o0 = sycl::fma(s0[c], q_reg[c], o0);
        o1 = sycl::fma(s1[c], q_reg[c], o1);
      }
      o_reg[2 * pr + 0] = sg_reduce_sum16(o0);
      o_reg[2 * pr + 1] = sg_reduce_sum16(o1);

      if (out_state_base != nullptr) {
        StateT *dst0 = out_state_base +
                       static_cast<int64_t>(2 * pr + 0) * kDecodeSlmHeadKDim +
                       lane * kDecodeSlmKBucket;
        StateT *dst1 = out_state_base +
                       static_cast<int64_t>(2 * pr + 1) * kDecodeSlmHeadKDim +
                       lane * kDecodeSlmKBucket;
        if constexpr (kStateBf16) {
          Vec4U32 w0, w1;
          CUTE_UNROLL
          for (int i = 0; i < 4; ++i) {
            const uint32_t lo0 = sycl::bit_cast<uint16_t>(Bf16(s0[2 * i + 0]));
            const uint32_t hi0 = sycl::bit_cast<uint16_t>(Bf16(s0[2 * i + 1]));
            w0[i] = lo0 | (hi0 << 16);
            const uint32_t lo1 = sycl::bit_cast<uint16_t>(Bf16(s1[2 * i + 0]));
            const uint32_t hi1 = sycl::bit_cast<uint16_t>(Bf16(s1[2 * i + 1]));
            w1[i] = lo1 | (hi1 << 16);
          }
          StateStore::copy(w0, *reinterpret_cast<Vec4U32 *>(dst0));
          StateStore::copy(w1, *reinterpret_cast<Vec4U32 *>(dst1));
        } else {
          StateStore::copy(s0, *reinterpret_cast<Vec8F32 *>(dst0));
          StateStore::copy(s1, *reinterpret_cast<Vec8F32 *>(dst1));
        }
      }
    }

    if (lane == 0) {
      CUTE_UNROLL
      for (int r = 0; r < RowsPerSG; ++r) {
        slm_o[sg_id * RowsPerSG + r] = sycl::bit_cast<uint16_t>(Bf16(o_reg[r]));
      }
    }

    // ---- 5. Epilog: local-space-only barrier (does NOT drain global state
    // stores!) ----
    item.barrier(sycl::access::fence_space::local_space);

    if (sg_id == 0) {
      const uint32_t pair = static_cast<uint32_t>(slm_o[2 * lane + 0]) |
                            (static_cast<uint32_t>(slm_o[2 * lane + 1]) << 16);
      using OutStore =
          XE_STORE<uint32_t, uint32_t, XeStoreCachePolicy::kUC_WB_WB>;
      auto *out_u32 =
          reinterpret_cast<uint32_t *>(p.core_attn_out + out_group_off);
      OutStore::copy(pair, out_u32[lane]);
    }
#endif
  }
};

template <typename StateT, typename GatePolicy, int SGsPerWG, int RowsPerSG,
          cute::XeLoadCachePolicy RdPolicy, cute::XeStoreCachePolicy WrPolicy,
          typename Params>
void launch_gdn_decode_slm_rmw(sycl::queue &queue, Params const &p,
                               int batch_size) {
  using Kernel = GdnDecodeSlmRmwKernel<Params, StateT, GatePolicy, SGsPerWG,
                                       RowsPerSG, RdPolicy, WrPolicy>;
  const int num_v_splits = p.head_v_dim / Kernel::kBV;
  sycl::range<3> local(1, 1, Kernel::kWorkgroupSize);
  sycl::range<3> global(static_cast<size_t>(batch_size),
                        static_cast<size_t>(p.num_v_heads),
                        static_cast<size_t>(num_v_splits));
  deepklox::nd_launch(queue, global * local, local, Kernel{p});
}

template <typename StateT, typename GatePolicy, typename Params>
bool try_launch_gdn_decode_slm_rmw(sycl::queue &queue, Params const &p,
                                   int batch_size) {
  if (p.has_initial_state != nullptr || p.head_k_dim != kDecodeSlmHeadKDim ||
      p.head_v_dim % 32 != 0) {
    return false;
  }
  const sycl::device device = queue.get_device();
  const int64_t xe_cores = deepklox::gdn::detail::xe_core_count_of(device);
  const int64_t l2_bytes = deepklox::gdn::detail::l2_bytes_of(device);
  if (xe_cores <= 0 || l2_bytes <= 0 ||
      static_cast<int64_t>(batch_size) * p.num_v_heads <
          kDecodeSlmMinHeadsPerXeCore * xe_cores) {
    return false;
  }
  auto ptr_aligned = [](const void *ptr, size_t align) {
    return ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % align == 0;
  };
  const bool state_64b =
      ptr_aligned(p.ssm_state, 64) && ptr_aligned(p.ssm_state_in, 64) &&
      (static_cast<size_t>(p.ssm_state_stride_0) * sizeof(StateT)) % 64 == 0 &&
      (p.ssm_state_in == nullptr ||
       (static_cast<size_t>(p.ssm_state_in_stride_0) * sizeof(StateT)) % 64 ==
           0);
  const bool io_aligned = ptr_aligned(p.q, 16) && ptr_aligned(p.k, 16) &&
                          ptr_aligned(p.v, 4) &&
                          ptr_aligned(p.core_attn_out, 4);
  if (!state_64b || !io_aligned) {
    return false;
  }

  const int64_t ws_bytes = static_cast<int64_t>(batch_size) * p.num_v_heads *
                           p.head_v_dim * kDecodeSlmHeadKDim *
                           static_cast<int64_t>(sizeof(StateT));
  const bool warm_l2 = ws_bytes <= l2_bytes / kDecodeSlmWarmL2Divisor;

  constexpr int kSGs = std::is_same_v<StateT, cutlass::bfloat16_t> ? 8 : 16;
  constexpr int kRows = std::is_same_v<StateT, cutlass::bfloat16_t> ? 4 : 2;

  if (warm_l2) {
    launch_gdn_decode_slm_rmw<StateT, GatePolicy, kSGs, kRows,
                              cute::XeLoadCachePolicy::kST_CA_UC,
                              cute::XeStoreCachePolicy::kUC_WB_WB>(queue, p,
                                                                   batch_size);
  } else {
    launch_gdn_decode_slm_rmw<StateT, GatePolicy, kSGs, kRows,
                              cute::XeLoadCachePolicy::kST_UC_UC,
                              cute::XeStoreCachePolicy::kST_UC_UC>(queue, p,
                                                                   batch_size);
  }
  return true;
}

} // namespace deepklox::gdn::detail::recurrent

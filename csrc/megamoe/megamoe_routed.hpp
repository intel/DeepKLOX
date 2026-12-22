/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE routed expert tasks.
#pragma once

#include "megamoe_dense.hpp"

namespace megamoe {

// Routed groups from the token masks: one group per active expert with its
// first kGroupRows tokens and one more for the rest of an expert with more,
// the groups of several rows first (longest tasks first, so that the last
// round holds the short ones). Every
// work-group builds the same table in SLM once all tokens are in the masks;
// MXFP8 with caller ids builds the masks from the ids itself, without waiting
// for the routing work-groups (each task waits for its own tokens' x).
template <class T>
inline int load_groups(const Args &a, const Sync &q, Slm<T> &slm,
                       const sycl::nd_item<1> &it) {
  const int tid = int(it.get_local_linear_id());
  const int P = a.M * a.topk;
  if (a.M == 1)
    return is_pad_token<T>(a, 0) ? 0 : P;
  auto sg = it.get_sub_group();
  const int sg_id = int(sg.get_group_linear_id());
  const int lane = int(sg.get_local_linear_id());
  const bool local = T::kRoutedMx8 && a.ids;
  // MXFP8: the token masks in the dense scratch (unused until the tasks).
  int *lmask = reinterpret_cast<int *>(&slm.rd[0][0][0]);
  if (local) {
    for (int e = tid; e < kMaxExperts; e += T::kThreads)
      lmask[e] = 0;
    sycl::group_barrier(it.get_group());
    if (tid < P && a.ids[tid] >= 0 && !is_pad_token<T>(a, tid / a.topk))
      sycl::atomic_ref<int, sycl::memory_order::relaxed,
                       sycl::memory_scope::work_group,
                       sycl::access::address_space::local_space>(
          lmask[a.ids[tid]])
          .fetch_or(1 << (tid / a.topk));
    if constexpr (kSharedPair<T>)
      if (tid == 0)
        for (int t = 0; t < a.M; ++t)
          lmask[a.n_local] |=
              (!is_pad_token<T>(a, t) && shared_mine(a, t)) ? 1 << t : 0;
    sycl::group_barrier(it.get_group());
  } else {
    if (tid == 0)
      wait_at_least(q.rt_done, a.M);
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  }
  auto mask_of = [&](int e) -> int {
    if (local)
      return lmask[e];
    else
      return dev_atomic(q.mask[e]).load(sycl::memory_order::relaxed);
  };
  auto weight_of = [&](int e, int t) -> float {
    if (local) {
      if (kSharedPair<T> && e == a.n_local)
        return 1.0f;
      float w = 0.0f;
      for (int k = 0; k < a.topk; ++k)
        if (a.ids[t * a.topk + k] == e)
          w = a.wts[t * a.topk + k] * a.routed_scaling_factor;
      return w;
    } else {
      return q.wt[e * kMaxRows + t];
    }
  };
  // Experts kPer tid .. kPer tid + kPer - 1.
  constexpr int kPer = kMaxExperts / T::kThreads;
  static_assert(kPer * T::kThreads == kMaxExperts);
  // Counts in 10-bit fields: experts of several rows, of one row, and with
  // more than kGroupRows (each below 1024: M * top-k <= 256 pairs).
  auto kinds = [](int n) {
    return int(n > 1) | (int(n == 1) << 10) | (int(n > kGroupRows) << 20);
  };
  int m[kPer], c[kPer], v = 0;
#pragma unroll
  for (int h = 0; h < kPer; ++h) {
    m[h] = mask_of(kPer * tid + h);
    c[h] = sycl::popcount(m[h]);
    v += kinds(c[h]);
  }
  const int pre = sycl::exclusive_scan_over_group(sg, v, sycl::plus<int>());
  if (lane == kSG - 1)
    slm.sg_tot[sg_id] = pre + v;
  sycl::group_barrier(it.get_group());
  int below = 0, all = 0;
#pragma unroll
  for (int j = 0; j < T::kSubgroups / kSG; ++j) {
    const int s = kSG * j + lane, n = slm.sg_tot[s];
    all += n;
    below += s < sg_id ? n : 0;
  }
  below = sycl::reduce_over_group(sg, below, sycl::plus<int>());
  all = sycl::reduce_over_group(sg, all, sycl::plus<int>());
  // Groups: several rows, the rest of the experts with more, one row.
  const int n_multi = all & 0x3ff, n_one = (all >> 10) & 0x3ff,
            n_over = all >> 20;
  int idx = below + pre;
#pragma unroll
  for (int h = 0; h < kPer; ++h) {
    const int e = kPer * tid + h;
    if (c[h] > 0) {
      const int ga =
          c[h] > 1 ? idx & 0x3ff : n_multi + n_over + ((idx >> 10) & 0x3ff);
      const int gb = n_multi + (idx >> 20);
      int n = 0;
      for (int r = m[h]; r; r &= r - 1, ++n) {
        const int t = sycl::ctz(r), g = n < kGroupRows ? ga : gb;
        slm.grp_tok[g][n % kGroupRows] = t;
        slm.grp_w[g][n % kGroupRows] = weight_of(e, t);
      }
      // Rows past the group's tokens are read too and ignored.
      for (; n < (c[h] > kGroupRows ? 2 : 1) * kGroupRows; ++n) {
        const int g = n < kGroupRows ? ga : gb;
        slm.grp_tok[g][n % kGroupRows] = 0;
        slm.grp_w[g][n % kGroupRows] = 0.f;
      }
      slm.grp_e[ga] = e;
      slm.grp_n[ga] = sycl::min(c[h], kGroupRows);
      if (c[h] > kGroupRows) {
        slm.grp_e[gb] = e;
        slm.grp_n[gb] = c[h] - kGroupRows;
      }
    }
    idx += kinds(c[h]);
  }
  const int n_groups = n_multi + n_over + n_one;
  if (tid == 0)
    slm.n_act = n_groups;
  // The routed loop's first barrier publishes the table.
  return n_groups;
}

// Routed task: units 2 task and 2 task + 1 (group unit / S, slice unit % S),
// one on each half of the sub-groups; the group's tokens are the rows of the
// A operand.
template <class T, bool One = T::kOneUnit>
inline void routed_task(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                        int task, int units) {
  namespace mx = megamoe::mxfp4;
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  const int S = a.I / T::kSlice;
  // One token: look at the routing work-group's flag early, use it later.
  int zeroed = 1;
  if constexpr (kXReady<T>)
    if (a.M == 1 && tid == 0 && !(slm.ready_mask & 1))
      zeroed = dev_atomic(sync_of<T>(a.sync).ready[0]).load();
  const int uA = One ? task : 2 * task;
  const int uB = One ? task : sycl::min(2 * task + 1, units - 1);
  const bool validB = !One && 2 * task + 1 < units;
  const int gA = uA / S, cA = uA % S, gB = uB / S, cB = uB % S;
  const int half = sg_id / T::kHalfSG, hs = sg_id % T::kHalfSG;
  if constexpr (T::kRoutedMx8) {
    // Caller ids: the task's tokens' x is quantized by their routing
    // work-groups; wait for the tokens not yet seen ready.
    if (a.ids) {
      uint32_t toks = 1u;
      if (a.M > 1) {
        toks = 0u;
        for (int h = 0; h < (One ? 1 : 2); ++h) {
          const int g = h ? gB : gA;
          for (int r = 0; r < slm.grp_n[g]; ++r)
            toks |= 1u << slm.grp_tok[g][r];
        }
      }
      const uint32_t need = toks & ~uint32_t(slm.ready_mask);
      if (need) {
        if (tid == 0)
          for (uint32_t m = need; m; m &= m - 1)
            wait_at_least(sync_of<T>(a.sync).ready + sycl::ctz(m), 1);
        sycl::group_barrier(it.get_group());
        sycl::atomic_fence(sycl::memory_order::acquire,
                           sycl::memory_scope::device);
        if (tid == 0)
          slm.ready_mask |= int(need);
      }
    }
  }

  constexpr int groups = T::kSliceBlocks / T::kBL13;
  constexpr int kparts = T::kHalfSG / groups;
  // K parts of gate_up: one unit a task splits K over both halves.
  constexpr int kp = One ? 2 * kparts : kparts;
  {
    const int g = half ? gB : gA, c = half ? cB : cA;
    const bool one = a.M == 1;
    const int e = one ? slm.pe[half] : slm.grp_e[g], n = one ? 1 : slm.grp_n[g];
    constexpr int hb = T::kSliceBlocks / 2;
    const int gi = hs % groups, ks = hs / groups;
    const int kk = One ? half * kparts + ks : ks;
    const int cb0 = gi * T::kBL13;
    const int col_block =
        cb0 < hb ? c * hb + cb0 : a.I / kSG + c * hb + (cb0 - hb);
    const int n_blocks = 2 * a.I / kSG;
    const uint32_t *w;
    const uint8_t *s_col;
    if constexpr (T::kSharedApart) {
      // The shared expert's tensors are apart from the tables.
      const bool sh = e == a.n_local;
      w = sh ? reinterpret_cast<const uint32_t *>(slm.ap.sh[0])
             : a.w13 + int64_t(e) * (2 * a.I) * (a.k13 / kPerDword<T>);
      s_col = (sh ? reinterpret_cast<const uint8_t *>(slm.ap.sh[1])
                  : a.s13 + int64_t(e) * a.s13_e) +
              int64_t(col_block * kSG + lane) * a.s13_n;
    } else {
      w = a.w13 + int64_t(e) * (2 * a.I) * (a.k13 / kPerDword<T>);
      s_col = a.s13 + int64_t(e) * a.s13_e +
              int64_t(col_block * kSG + lane) * a.s13_n;
    }
    f32x8 d[T::kBL13];
#pragma unroll
    for (int b = 0; b < T::kBL13; ++b)
      d[b] = 0.0f;
    if constexpr (T::kW16) {
      // The grouped GEMM's B image: [K / 32][N / 16][2][8][16] dwords.
      const uint32_t *w16 = a.w13 + int64_t(e) * (2 * a.I) * (a.k13 / 2);
      const int nkg = a.H / 32;
      const int kg0 = kk * nkg / kp, kg1 = (kk + 1) * nkg / kp;
      // A dword i of this lane: row 2 i + lane / 8.
      const uint32_t *xr[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = 2 * i + lane / 8, t = one ? 0 : slm.grp_tok[g][r];
        xr[i] = r < n ? reinterpret_cast<const uint32_t *>(a.x) +
                            int64_t(t) * (a.H / 2)
                      : nullptr;
      }
      for (int kg = kg0; kg < kg1; ++kg) {
        u32x8 bt[2];
        load_tiles<2>(w16 + (int64_t(kg) * n_blocks + col_block) * 256, bt);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          u32x4 av = 0u;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (2 * i >= n)
              break;
            av[i] = xr[i] ? xr[i][kg * 16 + j * 8 + lane % 8] : 0u;
          }
          dpas16<T::kFp16>(d[0], av, bt[j]);
        }
      }
    } else {
      // K atoms: 64 e2m1 (two scale groups) or 32 e4m3 (one).
      constexpr bool mx8 = T::kRoutedMx8;
      const int nkb = a.H / (8 * kPerDword<T>);
      // B tiles first in each step, so their load overlaps the A loads.
      auto mma = [&](int kb, const auto &bt, const u32x4 &av, const u8x4 &sa) {
#pragma unroll
        for (int b = 0; b < T::kBL13; ++b) {
          const uint8_t *sc = s_col + int64_t(b) * kSG * a.s13_n;
          u8x4 sb = 127;
          sb[0] = sc[int64_t(2 * kb) * a.s13_g];
          sb[2] = sc[int64_t(2 * kb + 1) * a.s13_g];
          bdpas(d[b], av, bt[b], sa, sb);
        }
      };
      // The MMAs of this K part; a_of(kb, av, sa) reads K atom kb of A and its
      // scales.
      auto k_loop = [&](auto &&a_of) {
        if constexpr (mx8) {
          // The grouped GEMM's fp8 image: [K / 64][N / 16][2][8][16] dwords,
          // both K atoms of a column block in one load. N-dense scales (as
          // XpuFusedMoe keeps them): a K atom's scales of the sub-group's
          // column blocks are one block read. A group's A and scales are read
          // before its MMAs.
          const int nkg = nkb / 2;
          const int kg0 = kk * nkg / kp, kg1 = (kk + 1) * nkg / kp;
          const uint8_t *s_row = s_col - lane * a.s13_n;
          const bool dense = a.s13_n == 1 && a.s13_g % 16 == 0 &&
                             reinterpret_cast<uintptr_t>(s_row) % 16 == 0;
          const global_bytes s_glb = to_global(s_row);
          auto steps = [&](auto dn) {
            for (int kg = kg0; kg < kg1; ++kg) {
              u32x8 bg[T::kBL13][2];
#pragma unroll
              for (int b = 0; b < T::kBL13; ++b)
                load_tiles<2>(
                    w + (int64_t(kg) * n_blocks + col_block + b) * 256, bg[b]);
              uint8_t sv[2][T::kBL13];
              u32x4 av[2];
              u8x4 sa[2];
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int kb = 2 * kg + j;
                if constexpr (decltype(dn)::value) {
                  const auto v =
                      block_bytes<T::kBL13>(s_glb + int64_t(kb) * a.s13_g);
#pragma unroll
                  for (int b = 0; b < T::kBL13; ++b)
                    sv[j][b] = v[b];
                } else {
#pragma unroll
                  for (int b = 0; b < T::kBL13; ++b)
                    sv[j][b] = s_col[int64_t(b) * kSG * a.s13_n +
                                     int64_t(kb) * a.s13_g];
                }
                av[j] = 0u;
                sa[j] = 127;
                a_of(kb, av[j], sa[j]);
              }
#pragma unroll
              for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int b = 0; b < T::kBL13; ++b) {
                  u8x4 sb = 127;
                  sb[0] = sv[j][b];
                  bdpas_hf8(d[b], av[j], bg[b][j], sa[j], sb);
                }
            }
          };
          dense ? steps(std::true_type{}) : steps(std::false_type{});
        } else if constexpr (T::kPairOut) {
          const int nkg = (nkb + 1) / 2;
          const int kg0 = kk * nkg / kp, kg1 = (kk + 1) * nkg / kp;
          for (int kg = kg0; kg < kg1; ++kg) {
            u32x8 bg[2 * T::kBL13];
            const int kb0 = 2 * kg;
            if (T::kPairHidden != 0 || kb0 + 1 < nkb)
              load_plain_tiles<T::kBL13, 2>(w, a.k13, kb0, col_block, bg);
            else
              load_plain_tiles<T::kBL13>(w, a.k13, kb0, col_block, bg);
            u32x4 av[2];
            u8x4 sa[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              if (T::kPairHidden == 0 && kb0 + j >= nkb)
                break;
              av[j] = 0u;
              sa[j] = 127;
              a_of(kb0 + j, av[j], sa[j]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              if (T::kPairHidden == 0 && kb0 + j >= nkb)
                break;
              mma(kb0 + j, bg + j * T::kBL13, av[j], sa[j]);
            }
          }
        } else {
          const int kb0 = kk * nkb / kp, kb1 = (kk + 1) * nkb / kp;
          for (int kb = kb0; kb < kb1; ++kb) {
            u32x8 bt[T::kBL13];
            load_tiles<T::kBL13>(w + (int64_t(kb) * n_blocks + col_block) * 128,
                                 bt);
            u32x4 av = 0u;
            u8x4 sa = 127;
            a_of(kb, av, sa);
            mma(kb, bt, av, sa);
          }
        }
      };
      // A scales of K atom kb from a row's e8m0 scales.
      auto a_scales = [&](u8x4 &sa, const uint8_t *xs, int kb) {
        if constexpr (mx8) {
          sa[0] = xs[kb];
        } else {
          sa[0] = xs[2 * kb];
          sa[2] = xs[2 * kb + 1];
        }
      };
      if (n == 1) {
        // One row: lanes 0 .. 7 hold it, its scales are uniform.
        const int t = one ? 0 : slm.grp_tok[g][0];
        const uint32_t *xq = xq_of<T>(a, t);
        const uint8_t *xs = xs_of<T>(a, t);
        k_loop([&](int kb, u32x4 &av, u8x4 &sa) {
          av[0] = lane < 8 ? xq[kb * 8 + lane] : 0u;
          a_scales(sa, xs, kb);
        });
      } else {
        // A dword i of this lane: row 2 i + lane / 8; lane r < 8 holds row r's
        // scales.
        const uint32_t *xr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 2 * i + lane / 8, t = slm.grp_tok[g][r];
          xr[i] = r < n ? xq_of<T>(a, t) : nullptr;
        }
        const int t0 = slm.grp_tok[g][lane & 7];
        const uint8_t *xs = lane < n ? xs_of<T>(a, t0) : nullptr;
        k_loop([&](int kb, u32x4 &av, u8x4 &sa) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (2 * i >= n)
              break;
            av[i] = xr[i] ? xr[i][kb * 8 + lane % 8] : 0u;
          }
          if (xs)
            a_scales(sa, xs, kb);
        });
      }
    }
#pragma unroll
    for (int r = 0; r < kGroupRows; ++r) {
      if (r >= n)
        break;
#pragma unroll
      for (int b = 0; b < T::kBL13; ++b)
        slm.gu[half * kparts + ks][r][cb0 + b][lane] = d[b][r];
    }
  }
  if constexpr (T::kSharedApart && !T::kW16) {
    // The down phase reads the experts' weight and scale addresses from SLM:
    // selecting them there, in the loop, slows the loop.
    if (tid == 0) {
      const bool one = a.M == 1;
      const int eA = one ? slm.pe[0] : slm.grp_e[gA];
      const int eB = one ? slm.pe[1] : slm.grp_e[gB];
      const bool shA = eA == a.n_local, shB = eB == a.n_local;
      slm.ap.dn[0] =
          shA ? slm.ap.sh[2]
              : reinterpret_cast<uint64_t>(a.w2 + int64_t(eA) * a.H *
                                                      (a.k2 / kPerDword<T>));
      slm.ap.dn[1] =
          shB ? slm.ap.sh[2]
              : reinterpret_cast<uint64_t>(a.w2 + int64_t(eB) * a.H *
                                                      (a.k2 / kPerDword<T>));
      slm.ap.dn[2] =
          shA ? slm.ap.sh[3]
              : reinterpret_cast<uint64_t>(a.s2 + int64_t(eA) * a.s2_e);
      slm.ap.dn[3] =
          shB ? slm.ap.sh[3]
              : reinterpret_cast<uint64_t>(a.s2 + int64_t(eB) * a.s2_e);
    }
  }
  sycl::group_barrier(it.get_group());
  // The packed shared expert takes Args::shared_limit.
  float limA = a.swiglu_limit, limB = a.swiglu_limit;
  if constexpr (T::kSharedApart && T::kSwigluClamp) {
    const bool one = a.M == 1;
    if ((one ? slm.pe[0] : slm.grp_e[gA]) == a.n_local)
      limA = a.shared_limit;
    if ((one ? slm.pe[1] : slm.grp_e[gB]) == a.n_local)
      limB = a.shared_limit;
  }
  const auto activate = [&](int h, int col, float g, float u) {
    const float limit = h ? limB : limA;
    if constexpr (T::kBiasedRouted) {
      const int e = a.M == 1 ? slm.pe[h] : slm.grp_e[h ? gB : gA];
      const int c = (h ? cB : cA) * T::kSlice + col;
      // GEMM1 bias follows the reduction across K parts.
      const float *bias = a.bias13 + int64_t(e) * 2 * a.I;
      g += bias[c];
      u += bias[a.I + c];
      if (a.is_per_expert) {
        const float gate = sycl::fmin(float(bf16(g)), limit);
        const float up = sycl::clamp(float(bf16(u)), -limit, limit);
        const float sigmoid = 1.0f / (1.0f + sycl::exp(-1.702f * gate));
        return float(bf16(gate * sigmoid * (up + 1.0f)));
      }
    }
    return silu_mul<T::kSwigluClamp,
                    std::conditional_t<T::kFp16, sycl::half, bf16>,
                    !T::kPairOut>(g, u, limit);
  };
  if constexpr (T::kThreads == 2 * kGroupRows * T::kSlice) {
    {
      const int h = tid / (kGroupRows * T::kSlice);
      const int r = tid / T::kSlice % kGroupRows, col = tid % T::kSlice;
      const int nr = One && h ? 0 : (a.M == 1 ? 1 : slm.grp_n[h ? gB : gA]);
      float g = 0.0f, u = 0.0f;
      if (r < nr) {
#pragma unroll
        for (int k = 0; k < (One ? 2 * kparts : kparts); ++k) {
          g += slm.gu[h * kparts + k][r][col / kSG][col % kSG];
          u += slm.gu[h * kparts + k][r][T::kSliceBlocks / 2 + col / kSG]
                     [col % kSG];
        }
      }
      slm.act[h][r][col] = r < nr ? activate(h, col, g, u) : 0.0f;
    }
  } else {
    for (int i = tid; i < 2 * kGroupRows * T::kSlice; i += T::kThreads) {
      const int h = i / (kGroupRows * T::kSlice);
      const int r = i / T::kSlice % kGroupRows, col = i % T::kSlice;
      const int nr = One && h ? 0 : (a.M == 1 ? 1 : slm.grp_n[h ? gB : gA]);
      float g = 0.0f, u = 0.0f;
      if (r < nr) {
#pragma unroll
        for (int k = 0; k < (One ? 2 * kparts : kparts); ++k) {
          g += slm.gu[h * kparts + k][r][col / kSG][col % kSG];
          u += slm.gu[h * kparts + k][r][T::kSliceBlocks / 2 + col / kSG]
                     [col % kSG];
        }
      }
      slm.act[h][r][col] = r < nr ? activate(h, col, g, u) : 0.0f;
    }
  }
  sycl::group_barrier(it.get_group());
  if constexpr (T::kRoutedMx8) {
    // MXFP8: the 2 x kGroupRows activation rows of the units.
    quant_rows_mx8<T::kSubgroups>(
        it, 2 * kGroupRows, T::kSlice,
        [&](int r, int c) {
          sycl::vec<float, 8> o;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            o[j] = slm.act[r / kGroupRows][r % kGroupRows][c + j];
          return o;
        },
        reinterpret_cast<uint8_t *>(&slm.act_q[0][0][0]), T::kSlice,
        &slm.act_s[0][0][0], T::kSlice / kMxBlock);
  } else if constexpr (!T::kW16) {
    if (tid < 2 * kGroupRows * (T::kSlice / 8)) {
      const int h = tid / (kGroupRows * (T::kSlice / 8));
      const int r = tid / (T::kSlice / 8) % kGroupRows,
                l = tid % (T::kSlice / 8);
      const int gq = l / 4;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i)
        amax = sycl::max(amax, sycl::fabs(slm.act[h][r][gq * 32 + i]));
      float inv;
      const float y_s = mx::pow2_scale<T::kPairOut>(amax, 1e-10f, inv);
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        v[i] = slm.act[h][r][l * 8 + i];
      slm.act_q[h][r][l] = mx::pack8(v, inv);
      if (l % 4 == 0)
        slm.act_s[h][r][gq] = e8m0_of(y_s);
    }
  }
  if constexpr (kXReady<T>) {
    // One token: its y row is zeroed by the routing work-group, not awaited
    // before the weights are read.
    if (a.M == 1 && tid == 0 && !(slm.ready_mask & 1)) {
      if (!zeroed)
        wait_at_least(sync_of<T>(a.sync).ready, 1);
      slm.ready_mask = 1;
    }
  }
  sycl::group_barrier(it.get_group());
  if constexpr (kXReady<T>)
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

  if constexpr (T::kW16) {
    const bool one = a.M == 1;
    const int eA = one ? slm.pe[0] : slm.grp_e[gA];
    const int eB = one ? slm.pe[1] : slm.grp_e[gB];
    const int nA = one ? 1 : slm.grp_n[gA];
    const int nB = validB ? (one ? 1 : slm.grp_n[gB]) : 0;
    using i8v = sycl::vec<int, kGroupRows>;
    using f8v = sycl::vec<float, kGroupRows>;
    const i8v tokA = *reinterpret_cast<const i8v *>(slm.grp_tok[gA]);
    const i8v tokB = *reinterpret_cast<const i8v *>(slm.grp_tok[gB]);
    const f8v wtA = *reinterpret_cast<const f8v *>(slm.grp_w[gA]);
    const f8v wtB = *reinterpret_cast<const f8v *>(slm.grp_w[gB]);
    const int n_blocks = a.H / kSG;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (One && u)
        break;
      const uint32_t *wu = a.w2 + int64_t(u ? eB : eA) * a.H * (a.k2 / 2);
      const int cu = u ? cB : cA, nu = u ? nB : nA;
      // A: the unit's activations as 16-bit pairs, one per K atom.
      constexpr int kAtoms = T::kSlice / kSG;
      u32x4 av[kAtoms];
#pragma unroll
      for (int k = 0; k < kAtoms; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 2 * i + lane / 8, c = k * kSG + 2 * (lane % 8);
          av[k][i] = pack16<T::kFp16>(slm.act[u][r][c], slm.act[u][r][c + 1]);
        }
      float *row0 = a.y + int64_t(one ? 0 : (u ? tokB[0] : tokA[0])) * a.H;
      const float w0 = one ? slm.pw[u] : (u ? wtB[0] : wtA[0]);
      for (int j = ((sg_id - u * n_blocks) % T::kSubgroups + T::kSubgroups) %
                   T::kSubgroups;
           j < n_blocks; j += T::kSubgroups) {
        u32x8 bt[kAtoms];
        if constexpr (kAtoms == 1) {
          // One K atom of the unit: half of a prepacked K group.
          load_tiles<1>(
              wu + ((int64_t(cu / 2) * n_blocks + j) * 2 + cu % 2) * 128, bt);
        } else {
#pragma unroll
          for (int kg = 0; kg < kAtoms / 2; ++kg)
            load_tiles<2>(wu + (int64_t(kAtoms / 2 * cu + kg) * n_blocks + j) *
                                   256,
                          bt + 2 * kg);
        }
        f32x8 dd = 0.0f;
#pragma unroll
        for (int k = 0; k < kAtoms; ++k)
          dpas16<T::kFp16>(dd, av[k], bt[k]);
        const int col = j * kSG + lane;
        if (nu == 1) {
          atomic_add(row0[col], w0 * dd[0]);
          continue;
        }
#pragma unroll
        for (int r = 0; r < kGroupRows; ++r) {
          if (r >= nu)
            break;
          atomic_add(a.y[int64_t(u ? tokB[r] : tokA[r]) * a.H + col],
                     (u ? wtB[r] : wtA[r]) * dd[r]);
        }
      }
    }
  } else {
    // K atoms of a unit's slice: one of 64 e2m1, or kSlice / 32 of e4m3.
    constexpr bool mx8 = T::kRoutedMx8;
    constexpr int kDA = T::kSlice / (mx8 ? 32 : 64);
    u32x4 avA[kDA], avB[kDA];
    u8x4 saA[kDA], saB[kDA];
#pragma unroll
    for (int k = 0; k < kDA; ++k) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        avA[k][i] = slm.act_q[0][2 * i + lane / 8][k * 8 + lane % 8];
        avB[k][i] = slm.act_q[1][2 * i + lane / 8][k * 8 + lane % 8];
      }
      saA[k] = 127;
      saB[k] = 127;
      if constexpr (mx8) {
        saA[k][0] = slm.act_s[0][lane & 7][k];
        saB[k][0] = slm.act_s[1][lane & 7][k];
      } else {
        saA[k][0] = slm.act_s[0][lane & 7][2 * k];
        saA[k][2] = slm.act_s[0][lane & 7][2 * k + 1];
        saB[k][0] = slm.act_s[1][lane & 7][2 * k];
        saB[k][2] = slm.act_s[1][lane & 7][2 * k + 1];
      }
    }
    const bool one = a.M == 1;
    const int eA = one ? slm.pe[0] : slm.grp_e[gA];
    const int eB = one ? slm.pe[1] : slm.grp_e[gB];
    const int nA = one ? 1 : slm.grp_n[gA];
    const int nB = validB ? (one ? 1 : slm.grp_n[gB]) : 0;
    using i8v = sycl::vec<int, kGroupRows>;
    using f8v = sycl::vec<float, kGroupRows>;
    const i8v tokA = *reinterpret_cast<const i8v *>(slm.grp_tok[gA]);
    const i8v tokB = *reinterpret_cast<const i8v *>(slm.grp_tok[gB]);
    const f8v wtA = *reinterpret_cast<const f8v *>(slm.grp_w[gA]);
    const f8v wtB = *reinterpret_cast<const f8v *>(slm.grp_w[gB]);
    const int n_blocks = a.H / kSG;
    const uint32_t *wa, *wb;
    const uint8_t *sA, *sB;
    if constexpr (T::kSharedApart) {
      wa = reinterpret_cast<const uint32_t *>(slm.ap.dn[0]);
      wb = reinterpret_cast<const uint32_t *>(slm.ap.dn[1]);
      sA = reinterpret_cast<const uint8_t *>(slm.ap.dn[2]);
      sB = reinterpret_cast<const uint8_t *>(slm.ap.dn[3]);
    } else {
      wa = a.w2 + int64_t(eA) * a.H * (a.k2 / kPerDword<T>);
      wb = a.w2 + int64_t(eB) * a.H * (a.k2 / kPerDword<T>);
      sA = a.s2 + int64_t(eA) * a.s2_e;
      sB = a.s2 + int64_t(eB) * a.s2_e;
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (One && u)
        break;
      const uint32_t *wu = u ? wb : wa;
      const uint8_t *su = u ? sB : sA;
      const int cu = u ? cB : cA, nu = u ? nB : nA;
      // One unit a task takes the first row from SLM, not from the row
      // vectors (miscompiled there).
      const int g0 = u ? gB : gA;
      float *row0 = a.y + int64_t(one ? 0
                                      : (One ? slm.grp_tok[g0][0]
                                             : (u ? tokB[0] : tokA[0]))) *
                              a.H;
      const float w0 =
          one ? slm.pw[u] : (One ? slm.grp_w[g0][0] : (u ? wtB[0] : wtA[0]));
      if constexpr (T::kPairOut)
        row0 = a.y + (int64_t(one ? 0
                                  : (One ? slm.grp_tok[g0][0]
                                         : (u ? tokB[0] : tokA[0]))) *
                          a.topk +
                      int(w0)) *
                         a.H;
      const int jobs = n_blocks / T::kBL2;
      for (int j = ((sg_id - u * jobs) % T::kSubgroups + T::kSubgroups) %
                   T::kSubgroups;
           j < jobs; j += T::kSubgroups) {
        u32x8 bt[kDA][T::kBL2];
        if constexpr (mx8) {
          // The grouped GEMM's fp8 image: the slice is one K group of
          // [K / 64][N / 16][2][8][16] dwords, a column block's two K atoms in
          // a row.
          static_assert(kDA == 2);
          const uint32_t *wg = wu + int64_t(cu) * n_blocks * 256;
#pragma unroll
          for (int b = 0; b < T::kBL2; ++b) {
            if (j + T::kSubgroups < jobs)
              prefetch_tiles2(wg +
                              int64_t((j + T::kSubgroups) * T::kBL2 + b) * 256);
            u32x8 bg[2];
            load_tiles<2>(wg + int64_t(j * T::kBL2 + b) * 256, bg);
            bt[0][b] = bg[0];
            bt[1][b] = bg[1];
          }
        } else if constexpr (!T::kPairSerialDown) {
#pragma unroll
          for (int k = 0; k < kDA; ++k) {
            const int64_t ka = int64_t(cu) * kDA + k;
            if constexpr (!T::kPairOut)
              if (j + T::kSubgroups < jobs)
                prefetch_tiles2(
                    wu + (ka * n_blocks + (j + T::kSubgroups) * T::kBL2) * 128);
            if constexpr (T::kPairOut)
              load_plain_tiles<T::kBL2>(wu, a.k2, ka, j * T::kBL2, bt[k]);
            else
              load_tiles<T::kBL2>(wu + (ka * n_blocks + j * T::kBL2) * 128,
                                  bt[k]);
          }
        }
#pragma unroll
        for (int b = 0; b < T::kBL2; ++b) {
          const int col = (j * T::kBL2 + b) * kSG + lane;
          const uint8_t *sc = su + int64_t(col) * a.s2_n;
          f32x8 d = 0.0f;
          if constexpr (T::kPairSerialDown) {
            static_assert(T::kPairOut && !mx8 && kDA % 2 == 0);
#pragma unroll
            for (int kg = 0; kg < kDA / 2; ++kg) {
              u32x8 pair_b[2];
              const int ka = cu * kDA + 2 * kg;
              load_plain_tiles<1, 2>(wu, a.k2, ka, j * T::kBL2 + b, pair_b);
#pragma unroll
              for (int sub = 0; sub < 2; ++sub) {
                const int k = 2 * kg + sub;
                u8x4 sb = 127;
                sb[0] = sc[(int64_t(2 * cu) * kDA + 2 * k) * a.s2_g];
                sb[2] = sc[(int64_t(2 * cu) * kDA + 2 * k + 1) * a.s2_g];
                bdpas(d, u ? avB[k] : avA[k], pair_b[sub], u ? saB[k] : saA[k],
                      sb);
              }
            }
          } else {
#pragma unroll
            for (int k = 0; k < kDA; ++k) {
              u8x4 sb = 127;
              if constexpr (mx8) {
                sb[0] = sc[(int64_t(cu) * kDA + k) * a.s2_g];
                bdpas_hf8(d, u ? avB[k] : avA[k], bt[k][b], u ? saB[k] : saA[k],
                          sb);
              } else {
                sb[0] = sc[(int64_t(2 * cu) * kDA + 2 * k) * a.s2_g];
                sb[2] = sc[(int64_t(2 * cu) * kDA + 2 * k + 1) * a.s2_g];
                bdpas(d, u ? avB[k] : avA[k], bt[k][b], u ? saB[k] : saA[k],
                      sb);
              }
            }
          }
          if constexpr (T::kBiasedRouted) {
            // Slice zero adds the bias once before mixture weighting.
            if (cu == 0)
              d += a.bias2[int64_t(u ? eB : eA) * a.H + col];
          }
          if (nu == 1) {
            if constexpr (T::kPairOut)
              atomic_add(row0[col], d[0]);
            else
              atomic_add(row0[col], w0 * d[0]);
            continue;
          }
#pragma unroll
          for (int r = 0; r < kGroupRows; ++r) {
            if (r >= nu)
              break;
            // Keep vector indexing in the unrolled store for scalarization.
            if constexpr (T::kPairOut) {
              atomic_add(a.y[(int64_t(u ? tokB[r] : tokA[r]) * a.topk +
                              int(u ? wtB[r] : wtA[r])) *
                                 a.H +
                             col],
                         d[r]);
            } else {
              atomic_add(a.y[int64_t(u ? tokB[r] : tokA[r]) * a.H + col],
                         (u ? wtB[r] : wtA[r]) * d[r]);
            }
          }
        }
      }
    }
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
}

// Re-zeroes the claim and phase counters and the expert masks of this call.
template <class T>
inline void reset_counters(const Args &a, const Sync &q, Slm<T> &slm,
                           const sycl::nd_item<1> &it) {
  const sycl::sub_group sg = it.get_sub_group();
  if (sg.get_group_linear_id() != 0)
    return;
  const int lane = int(sg.get_local_linear_id());
  // The active experts are in the group table in SLM, an expert with more than
  // kGroupRows tokens twice.
  const int na = a.M > 1 ? slm.n_act : 0;
  for (int j = lane; j < na; j += kSG)
    dev_atomic(q.mask[slm.grp_e[j]]).store(0, sycl::memory_order::relaxed);
  if (lane == 0)
    *q.claim = *q.router_claim = *q.router_done = *q.sh13_done = *q.sh2_claim =
        *q.rt_done = 0;
}

// Routed tasks; threads 0 .. 2 kGroupRows publish done[] of the previous
// task's tokens, thread 0 claims the next task.
template <class T>
inline void routed_loop(const Args &a, const Sync &q, Slm<T> &slm,
                        const sycl::nd_item<1> &it) {
  const int tid = int(it.get_local_linear_id());
  const int n_groups = load_groups(a, q, slm, it);
  const int S = a.I / T::kSlice;
  // One token with caller ids: only its local pairs are tasks (sub-group 0
  // counts them before the first claim, the loop's barrier publishes them).
  int units = n_groups * S;
  int n_tasks = T::kOneUnit ? units : (units + 1) / 2;
  // Tail split: tasks [0, n_main) are two units, the rest one unit each.
  int n_main = n_tasks;
  if constexpr (T::kTailSplit) {
    const int G = int(it.get_group_range(0));
    const int r = n_tasks % G;
    if (a.M > 1 && r != 0 && 2 * r <= G) {
      n_main = n_tasks - r;
      n_tasks = units - n_main;
    }
  }
  const int per_token =
      pairs_of<T>(a) * (a.I / T::kSlice) + (a.sh13 ? a.H / T::kSh2Cols : 0);
  int prev = -1;
  for (;;) {
    if (a.M == 1) {
      const bool pad0 = is_pad_token<T>(a, 0);
      // One token: thread 0 claims, waits for the token and loads the pairs.
      if (pad0 && prev < 0 && tid == 0)
        slm.n_lp = 0;
      if (!pad0 && prev < 0 && a.ids && tid < kSG) {
        // Sub-group 0: one id a lane.
        const int lane = tid;
        const uint32_t mask = sycl::reduce_over_group(
            it.get_sub_group(),
            (lane < a.topk && a.ids[lane] >= 0) ||
                    (kSharedPair<T> && lane == a.topk && shared_mine(a, 0))
                ? 1u << lane
                : 0u,
            sycl::bit_or<uint32_t>());
        const int n = sycl::popcount(mask);
        units = n * S;
        n_tasks = T::kOneUnit ? units : (units + 1) / 2;
        if (lane == 0) {
          slm.lp_mask = mask;
          slm.n_lp = n;
        }
      }
      if (tid == 0) {
        const int nt = dev_atomic(*q.claim).fetch_add(1);
        if constexpr (kRouterEP<T>) {
          // The local picks are known once the token is routed. Every
          // work-group reads them once; the last reader clears them (not the
          // token's completion: a late work-group would miss them).
          if (!pad0 && prev < 0) {
            wait_at_least(q.picks, 1, kRoutePollTicks);
            const int v = dev_atomic(*q.picks).fetch_add(1 << 16);
            if ((v >> 16) + 1 == int(it.get_group_range(0)))
              dev_atomic(*q.picks).store(0);
            slm.n_lp = (v & 0xffff) - 1;
            units = slm.n_lp * S;
            n_tasks = T::kOneUnit ? units : (units + 1) / 2;
            // No local pick: the first claim writes the zero row, once the
            // token's routing is complete.
            if (units == 0 && nt == 0)
              wait_at_least(q.ready, 1);
          }
        }
        const int cnt =
            prev < 0 ? 0 : (T::kOneUnit ? 1 : 1 + (2 * prev + 1 < units));
        // No local pick: the first claim writes the zero row.
        const bool none =
            !pad0 && kRouterEP<T> && prev < 0 && units == 0 && nt == 0;
        const bool fin = none || (cnt && dev_atomic(q.done[0]).fetch_add(cnt) ==
                                             per_token - cnt);
        slm.task = nt;
        slm.fin[0] = 0;
        slm.fin_mask = fin ? 1u : 0u;
        if (nt < n_tasks) {
          // MXFP8 x is awaited in the task, after its weights are requested.
          if ((kXReady<T> || T::kRoutedMx8) && a.ids) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int k = nth_bit(
                  slm.lp_mask,
                  sycl::min(T::kOneUnit ? nt : 2 * nt + h, units - 1) / S);
              const bool sh = kSharedPair<T> && k == a.topk;
              slm.pe[h] = sh ? a.n_local : a.ids[k];
              slm.pw[h] = sh ? 1.0f : a.wts[k] * a.routed_scaling_factor;
            }
          } else {
            if (!(slm.ready_mask & 1)) {
              wait_at_least(q.ready, 1);
              slm.ready_mask = 1;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int u = sycl::min(T::kOneUnit ? nt : 2 * nt + h, units - 1);
              const int k = a.ids ? nth_bit(slm.lp_mask, u / S) : u / S;
              slm.pe[h] = dev_atomic(q.pair_e[k]).load();
              slm.pw[h] = q.pair_w[k];
            }
          }
        }
      }
    } else {
      if (tid == 0)
        slm.task = dev_atomic(*q.claim).fetch_add(1);
      if (tid < 2 * kGroupRows) {
        // Whole sub-group 0.
        const bool ptail = T::kTailSplit && prev >= n_main;
        const int u = ptail
                          ? 2 * n_main + (prev - n_main)
                          : (T::kOneUnit ? prev : 2 * prev + tid / kGroupRows);
        const int j = tid % kGroupRows;
        const int gc = sycl::max(sycl::min(u, units - 1), 0) / S;
        const int n = slm.grp_n[gc], t = slm.grp_tok[gc][j];
        const bool fin = prev >= 0 && u < units && j < n &&
                         !((T::kOneUnit || ptail) && tid >= kGroupRows) &&
                         dev_atomic(q.done[t]).fetch_add(1) == per_token - 1;
        const uint32_t mask = sycl::reduce_over_group(
            it.get_sub_group(), fin ? 1u << tid : 0u, sycl::bit_or<uint32_t>());
        slm.fin[tid] = t;
        if (tid == 0)
          slm.fin_mask = mask;
      }
    }
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    if (a.M == 1 && (a.ids || kRouterEP<T>) && prev < 0) {
      units = slm.n_lp * S;
      n_tasks = T::kOneUnit ? units : (units + 1) / 2;
    }
    for (uint32_t m = slm.fin_mask; m; m &= m - 1) {
      const int t = slm.fin[sycl::ctz(m)];
      for (int n = tid; n < output_cols<T>(a); n += T::kThreads) {
        const int64_t off = int64_t(t) * output_cols<T>(a) + n;
        store_out<T>(a, off, a.y[off]);
        if constexpr (T::kPairOut)
          a.y[off] = 0.0f;
      }
      if (tid == 0)
        reset_token(q, t);
    }
    const int nt = slm.task;
    // Every work-group ends with one claim past the tasks; the last of those
    // comes after every other use of the shared counters.
    if (nt == n_tasks + int(it.get_group_range(0)) - 1)
      reset_counters(a, q, slm, it);
    if (nt >= n_tasks)
      break;
    if constexpr (T::kTailSplit) {
      if (nt >= n_main)
        routed_task<T, true>(a, slm, it, 2 * n_main + (nt - n_main), units);
      else
        routed_task<T, false>(a, slm, it, nt, units);
    } else {
      routed_task(a, slm, it, nt, units);
    }
    prev = nt;
  }
  sycl::group_barrier(it.get_group());
}

} // namespace megamoe

/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE persistent kernel.
#pragma once

#include "megamoe_dense.hpp"
#include "megamoe_routed.hpp"
#include "megamoe_router.hpp"
#include "megamoe_shared.hpp"

namespace megamoe_small {

template <class T>
inline int claim(Slm<T> &slm, const sycl::nd_item<1> &it, int *counter) {
  if (it.get_local_linear_id() == 0)
    slm.task = dev_atomic(*counter).fetch_add(1);
  sycl::group_barrier(it.get_group());
  const int t = slm.task;
  sycl::group_barrier(it.get_group());
  return t;
}

// Inlined so Args / Slm stay non-generic pointers.
template <class T>
__attribute__((always_inline)) inline void
fused_kernel(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it) {
  const Sync q = sync_of<T>(a.sync);
  const int wg = int(it.get_group_linear_id());
  if (it.get_local_linear_id() == 0) {
    slm.ready_mask = 0;
    if constexpr (T::kSharedMx8)
      slm.x8.ready = 0;
  }
  const int n_router =
      !T::kSharedMx8 && a.router_w ? T::kExperts / kSG / T::kDenseBlk : 0;
  const int n_sh13 = a.sh13 ? 2 * a.Is / kSG / T::kDenseBlk : 0;
  if (wg >= a.M && n_router + n_sh13 > 0) {
    for (int t; (t = claim(slm, it, q.router_claim)) < n_router + n_sh13;) {
      const bool r = t < n_router;
      dense_task(a, slm, it, r ? a.router_w : a.sh13,
                 r ? T::kExperts : 2 * a.Is,
                 r ? router_partials<T>(a) : shared_gu<T>(a),
                 r ? t : t - n_router, !r);
      if (it.get_local_linear_id() == 0)
        dev_atomic(r ? *q.router_done : *q.sh13_done).fetch_add(1);
    }
  }
  if (wg < a.M)
    route_token(a, q, slm, it, wg);
  const int n_sh2 = a.sh13 && wg >= a.sh2_from ? a.H / T::kSh2Cols : 0;
  // Prefetch the shared down weight.
  if (a.sh13) {
    const int g =
        wg * kSubgroups + int(it.get_sub_group().get_group_linear_id());
    const int n_sg = int(it.get_group_range(0)) * kSubgroups;
    // Row bytes and rows of the stored down weight; tiles are 64 bytes wide.
    const int bytes = T::kSharedMx8 ? a.Is : 2 * ((a.sh2_kn & 1) ? a.H : a.Is);
    const int h = !T::kSharedMx8 && (a.sh2_kn & 1) ? a.Is : a.H;
    const int wx = bytes / 64, n2 = ((h + kSG - 1) / kSG) * wx;
    for (int i = g; i < n2; i += n_sg)
      prefetch_tile(a.sh2, bytes, h, (i % wx) * 16, (i / wx) * kSG);
  }
  if (n_sh2 > 0)
    for (int t; (t = claim(slm, it, q.sh2_claim)) < n_sh2;)
      shared2_task(a, q, slm, it, t);
  routed_loop(a, q, slm, it);
  // The last work-group re-zeroes the counters.
  if (it.get_local_linear_id() == 0 &&
      dev_atomic(*q.exited).fetch_add(1) == int(it.get_group_range(0)) - 1) {
    *q.claim = 0;
    for (int i = 0; i < a.M; ++i)
      q.ready[i] = q.done[i] = 0;
    *q.exited = *q.router_claim = *q.router_done = *q.sh13_done = *q.sh2_claim =
        0;
  }
}

} // namespace megamoe_small

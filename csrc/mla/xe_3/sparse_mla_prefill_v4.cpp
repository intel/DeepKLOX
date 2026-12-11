/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "sparse_mla_prefill_v4.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "sparse_mla_prefill_v4.hpp"

namespace FLASH_NAMESPACE {

namespace {

inline int ceil_div(int a, int b) { return a > 0 ? (a + b - 1) / b : 0; }

} // namespace

bool sparse_mla_prefill_v4_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

bool sparse_mla_prefill_v4_supports(const XPUSparseAttnFwdParams &p) {
  using namespace sparse_mla_v4;
  if (!p.kv_v41 || p.kv_fp8 || !p.fused_prefill || p.fused_persistent)
    return false;
  if (p.h_q != kHeads || p.h_kv != 1 || p.d_qk != kD || p.d_v != kD)
    return false;
  // The kernel scales the -inf bias of invalid keys with the logits.
  if (!(p.sm_scale_div_log2 > 0.0f))
    return false;
  if (p.s_q <= 0 || p.s_kv <= 0 || p.topk < 0 || p.extra_topk < 0 ||
      p.topk + p.extra_topk == 0)
    return false;
  if (p.length_rows < 1 || p.s_q % p.length_rows)
    return false;
  if (p.stride_q_h_q != kD || p.stride_q_s_q != kHeads * kD)
    return false;
  if (!p.q || !p.kv || !p.indices || !p.out || !p.lse || !p.max_logits)
    return false;
  // Q is loaded with 2D block messages from a 64-byte aligned surface base.
  if (reinterpret_cast<uintptr_t>(p.q) % 64 != 0)
    return false;
  if (p.page_block_size != kPage || p.stride_kv_block <= 0)
    return false;
  if (p.stride_indices_s_q < std::max(p.topk, 1))
    return false;
  if (p.extra_topk > 0) {
    if (!p.extra_kv || !p.extra_indices || p.extra_kv_mxfp4 ||
        p.extra_page_block_size != kPage || p.extra_s_kv <= 0 ||
        p.stride_extra_kv_block <= 0)
      return false;
    if (p.stride_extra_indices_s_q < p.extra_topk ||
        p.stride_extra_indices_s_q > 0x7FFFFFFF)
      return false;
  }
  // Few tokens with long key lists stay on the generic kernels: they split a
  // token's keys over the idle Xe cores, this kernel only over two teams.
  const int tiles = ceil_div(p.topk, kTile) + ceil_div(p.extra_topk, kTile);
  const int cores = p.num_sm > 0 ? p.num_sm : 32;
  if (4 * p.s_q < 3 * cores && tiles > 4 * std::max(p.s_q - 1, 1))
    return false;
  return true;
}

void sparse_mla_prefill_v4_launch(const XPUSparseAttnFwdParams &p) {
  using namespace sparse_mla_v4;
  Params P{};
  P.q = reinterpret_cast<const uint16_t *>(p.q);
  P.kv = reinterpret_cast<const uint8_t *>(p.kv);
  P.indices = p.indices;
  P.topk_length = p.topk_length;
  P.attn_sink = p.attn_sink;
  P.out = reinterpret_cast<uint16_t *>(p.out);
  P.lse = p.lse;
  P.max_logits = p.max_logits;
  P.s_q = uint32_t(p.s_q);
  P.s_kv = uint32_t(p.s_kv);
  P.topk = uint32_t(p.topk);
  P.stride_indices = uint32_t(p.stride_indices_s_q);
  P.stride_kv_block = uint64_t(p.stride_kv_block);
  P.length_rows = uint32_t(p.length_rows);
  P.sm_scale_div_log2 = p.sm_scale_div_log2;
  if (p.extra_topk > 0) {
    P.extra_kv = p.extra_kv;
    P.extra_indices = p.extra_indices;
    P.extra_topk_length = p.extra_topk_length;
    P.extra_s_kv = uint32_t(p.extra_s_kv);
    P.extra_topk = uint32_t(p.extra_topk);
    P.stride_extra_indices = uint32_t(p.stride_extra_indices_s_q);
    P.stride_extra_kv_block = uint64_t(p.stride_extra_kv_block);
  }
  static const bool allow_teams = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4_TEAMS");
    return env == nullptr || env[0] != '0';
  }();
  const uint32_t cores = uint32_t(p.num_sm > 0 ? p.num_sm : 32);
  const uint32_t tiles =
      uint32_t(ceil_div(p.topk, kTile) + ceil_div(p.extra_topk, kTile));
  const Plan pl = plan(P.s_q, tiles, cores);
  // The two-team work-group needs more SLM than the one-team one.
  const bool teams =
      pl.teams && allow_teams &&
      p.queue.get_device().get_info<sycl::info::device::local_mem_size>() >=
          Layout<true>::scratch_bytes;
  P.groups = teams ? pl.groups : std::min(P.s_q, 2 * cores);
  launch(p.queue, P, teams);
}

} // namespace FLASH_NAMESPACE

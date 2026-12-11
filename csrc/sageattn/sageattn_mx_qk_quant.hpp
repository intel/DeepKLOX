/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <vector>

// ===========================================================================
// Host-side declaration of the shared MXFP4 Q/K quantizer.
//
// The DEVICE kernel already lives in one place (sageattn_mx_quant.hpp); this is
// the single HOST entry around it -- validation, packed payload / scale-grid
// allocation, layout construction, and the one-vs-two launch decision for
// unequal Sq/Skv. Every MX engine that consumes MXFP4 Q/K shares it, so the
// binding exists whenever any of them is built rather than only for the engine
// whose source file happened to hold the helper.
//
// V is NOT here: pure prepacks V into the PV BDPAS copy-fragment order while
// Hybrid stores V as MXFP8 E4M3, so those two genuinely differ.
//
// Implementation: sageattn_mx_qk_quant.cpp, compiled under
// DEEPKLOX_ENABLED_SAGE_MX_QUANT (see setup.py).
// ===========================================================================

namespace FLASH_NAMESPACE {

// Quantizes the Q/K pair together and returns
// {q_payload, q_scale, k_payload, k_scale} as flat uint8 tensors padded on the
// 64-row grid, in the packed order the MXFMHA consumers read.
//
// Q and K are atomic: the rotated (hmt) cooperative pair entry walks ONE flat
// group count, and even the plain path launches both operands in a single
// kernel. Splitting them would cost a second launch for half the work
// (measured ~3.8% end to end), so the caller always supplies both.
//
// `head_map` maps a packed head slot to the ORIGINAL source head it reads. It
// is non-null only on the hybrid path that pads the head count (speculative
// decoding), where the produced buffer covers `heads` slots while the sources
// may hold more; the extent check against the operands is skipped in that case
// because `heads` no longer equals the tensor's own head count.
//
// `kv_src_seq_len` (>=0) makes the K quantizer treat rows at or past that length
// like the zero pad tail, so masked K/V rows never feed a block scale. -1 means
// "all Skv rows are valid", the pure-engine behaviour.
std::vector<at::Tensor> sageattn_mx_qk_quantize(
    const at::Tensor& q, const at::Tensor& k, bool nhd, int64_t batch,
    int64_t heads, int64_t seq_q, int64_t seq_kv, int64_t head_dim, bool hmt,
    int const* head_map = nullptr, int64_t kv_src_seq_len = -1);

// Quantizes ONE V tensor to MXFP8 (E4M3 payload + UE8M0 group-32 scales) and
// returns {payload, scale}.
//
// Why V is shared too, even though the two engines *store* V differently: this
// entry produces exactly the buffer Hybrid reads -- verified byte-identical to
// the V that the fused `sageattn_v3_hybrid_quantize` returns, for every shape,
// layout and head_dim tested. Pure's V is a different format (MXFP4 prepacked
// into the PV BDPAS fragment order) and keeps its own entry in the v3_pure TU.
//
// `pad_to` is not optional: Hybrid's block-2D V loads address 64-aligned rows,
// so a Skv that is not a multiple of 64 must be padded and fully written.
//
// NOT the same bytes as `sageattn_mxfp8_quantize(kind=2)`: that entry packs V
// with a different intra-row operand order (they diverge inside the first
// group-32 block), so `fmt="mxfp8"` must keep using V2's own entry. Only the
// scale grid is interchangeable; the payload is not.
//
// Deliberately NOT carrying rotation or smooth_v: Hybrid never rotates V (it
// transforms Q/K only) and never subtracts a V mean.
//
// `kv_src_seq_len` (>=0) makes rows at or past that length read as the zero pad
// tail, so masked K/V rows never feed a block scale; -1 means every row is
// valid. `head_map` has the same meaning as in the Q/K entry.
std::vector<at::Tensor> sageattn_mx_v_quantize(
    const at::Tensor& v, bool nhd, int64_t batch, int64_t heads,
    int64_t seq_len, int64_t head_dim, int64_t pad_to = 64,
    int const* head_map = nullptr, int64_t kv_src_seq_len = -1);

}  // namespace FLASH_NAMESPACE

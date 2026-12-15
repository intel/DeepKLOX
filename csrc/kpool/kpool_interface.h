/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// kpool (key-pooling) interface declarations for deepklox.
//
// SYCL ports of the GLM-5.3-Flash sparse-indexer kernels that live in
// vllm/models/glm5next/nvidia/ops/kpool_compress.py as Triton. The indexer
// cache stores POOLS (one entry per `pool_size` consecutive tokens) rather
// than individual tokens; these kernels build, quantize, cache and expand
// those pools.
//
// Implemented in kpool_fwht_quant.cpp, kpool_compress_write.cpp,
// kpool_seed_tail.cpp, kpool_decode_update.cpp and kpool_expand_tail.cpp.
//
// Two layout notes that apply throughout:
//
//   * The indexer K cache is `[num_blocks, block_size, head_dim + 4]` uint8.
//     Within a page the first `block_size * head_dim` bytes are fp8 values and
//     the remaining `block_size * 4` bytes are one fp32 scale per slot. A flat
//     slot `loc` addresses page `loc / block_size`, offset `loc % block_size`.
//   * `pool_size` is a runtime argument, not a template parameter. These
//     kernels are launch-overhead bound at GLM decode shapes, so a runtime
//     trip count costs nothing measurable while keeping build time low and
//     avoiding an unsupported-`pool_size` cliff.

#pragma once

#include <ATen/ATen.h>
#include <tuple>

// Fused Hadamard-128 rotation + per-row absmax float8_e4m3fn quantization.
//   q: [rows, 128] bf16, contiguous -- one indexer head vector per row.
// Returns {q_fp8 [rows, 128] float8_e4m3fn, q_scale [rows, 1] fp32}.
std::tuple<at::Tensor, at::Tensor> kpool_fwht_quant_fp8(const at::Tensor &q);

// Compress `pool_size` tokens into one fp8 K vector and write it at `loc`.
//
// Per pool: a per-dimension softmax over the pool's slots weighted by
// `slot_score + ape`, applied to `slot_k`; then Hadamard-128, then per-vector
// absmax fp8 quantization.
//
//   kv_cache:   [num_blocks, block_size, head_dim + 4] uint8 (written in place)
//   slot_k:     [n_pools, pool_size, head_dim] bf16
//   slot_score: [n_pools, pool_size, head_dim] bf16
//   ape:        [pool_size, head_dim] fp32 -- per-slot position bias
//   loc:        [n_pools] int64 -- flat physical slot per pool
//   write_mask: optional [n_pools] bool -- pools to skip
//
// Returns {compressed_k [n_pools, head_dim] float8_e4m3fn,
//          compressed_scale [n_pools] fp32} when `return_compressed`, and a
// pair of undefined tensors otherwise.
std::tuple<at::Tensor, at::Tensor> kpool_compress_and_write_cache(
    const at::Tensor &kv_cache, const at::Tensor &slot_k,
    const at::Tensor &slot_score, const at::Tensor &ape, const at::Tensor &loc,
    int64_t pool_size, const c10::optional<at::Tensor> &write_mask,
    bool round_scale, bool return_compressed, bool write_cache);

// Prefill form of `kpool_compress_and_write_cache` that builds the pools
// itself from flat per-token inputs, so the caller needs no window gather.
//
// Token r is a pool-completion candidate whose pool is tokens
// [r - pool_size + 1, r]. It is compressed and written at `slot_mapping[r]`
// iff `slot_mapping[r] >= 0` and `r >= pool_size - 1` (the pool starts inside
// the batch). Numerically identical to gathering those windows and calling
// the pooled entry point with the equivalent `write_mask`.
//
//   kv_cache:     [num_blocks, block_size, head_dim + 4] uint8 (in place)
//   key:          [n, head_dim] bf16; rows may be strided
//   gate_score:   [n, head_dim] bf16; rows may be strided
//   ape:          [pool_size, head_dim] fp32
//   slot_mapping: [n] int32 or int64, pool-granular (-1 for non-completions)
void kpool_compress_prefill_and_write_cache(
    const at::Tensor &kv_cache, const at::Tensor &key,
    const at::Tensor &gate_score, const at::Tensor &ape,
    const at::Tensor &slot_mapping, int64_t pool_size, bool round_scale);

// Seed each request's incomplete trailing pool into its paged tail during
// prefill.
//
// Token i belongs to its request's last `kpool` tokens iff the token `kpool`
// ahead lands in a different tail block (or is past the batch, slot < 0).
// Destination is `tail[block, {0:K, 1:score}, tslot % kpool, :]`.
//
//   tail_kv_cache: [num_blocks, 2, kpool, head_dim] bf16 (written in place)
//   key:           [n_tokens, head_dim] bf16
//   gate_score:    [n_tokens, head_dim] bf16
//   tslot:         [n_tokens] int32 -- block * kpool + pos % kpool, or < 0
void kpool_seed_tail_cache(const at::Tensor &tail_kv_cache,
                           const at::Tensor &key, const at::Tensor &gate_score,
                           const at::Tensor &tslot, int64_t kpool);

// Batched decode-step kpool update.
//
// One work-group per request, iterating that request's `next_n` tokens in
// position order. Each token stashes its K and gate score into the request's
// tail ring; a token that completes a pool (`pos % pool_size == pool_size - 1`)
// first reads the ring, compresses the pool and writes it to `kv_cache`. The
// intra-request order matters: a completion at token t reads ring slots that
// earlier tokens of the same request stashed during this same launch.
//
//   kv_cache:          [num_blocks, block_size, head_dim + 4] uint8 (in place)
//   tail_kv_cache:     [num_blocks, 2, pool_size, head_dim] bf16 (in place)
//   tail_slot_mapping: [num_requests, next_n] int32
//   key:               [num_requests, next_n, head_dim] bf16
//   slot_score:        [num_requests, next_n, head_dim] bf16
//   ape:               [pool_size, head_dim] fp32
//   slot_mapping:      [num_requests, next_n] int32 (pool-granular)
//   positions:         [num_requests, next_n] int32 (token-granular)
void kpool_decode_update_and_write_cache(
    const at::Tensor &kv_cache, const at::Tensor &tail_kv_cache,
    const at::Tensor &tail_slot_mapping, const at::Tensor &key,
    const at::Tensor &slot_score, const at::Tensor &ape,
    const at::Tensor &slot_mapping, const at::Tensor &positions,
    int64_t pool_size, bool round_scale);

// Expand selected pool ids to token indices and append the trailing
// incomplete pool ("always select tail").
//
//   pool_ids: [rows, n_groups] int64 -- selected pools, -1 for unfilled slots
//   seq_lens: [rows] int32 -- token-granular sequence length
//
// Returns [rows, n_groups * pool_size + pool_size - 1] int32, with -1 in
// unfilled positions.
at::Tensor kpool_expand_pools_and_append_tail(const at::Tensor &pool_ids,
                                              const at::Tensor &seq_lens,
                                              int64_t pool_size);

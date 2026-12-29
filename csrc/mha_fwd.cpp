/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "deepklox_mha_config.h"

#include <torch/types.h>
#include <ATen/xpu/XPUContext.h>

#include "namespace_config.h"
#include "flash_common_xpu.hpp"
#include "utils.h"

namespace FLASH_NAMESPACE {

#ifdef DEEPKLOX_ENABLED_KERNELS_MLA_DECODE
void dense_mla_decode_interface(
    sycl::queue& queue,
    const at::Tensor& q_rope,      // [seq_q, heads, head_size_qk] if is_varlen is true
    const at::Tensor& q_nope, // [seq_q, heads, head_size_qk] if is_varlen is true
    const at::Tensor& k_pe_cache,  // [num_block, block_size, heads, head_size_qk]
    const at::Tensor& kv_c_cache, // [num_block, block_size, heads, head_size_v]
    at::Tensor& out, // [seq_q, heads, head_size_v] if is_varlen is true
    std::optional<at::Tensor> out_accum,  // [batch, num_kv_splits, num_head_q, seq_q, head_size] if non-varlen
    std::optional<at::Tensor> exp_sums_accum,    // [batch, num_head_q, seq_q, num_kv_splits]
    std::optional<at::Tensor> max_logits_accum,  // [batch, num_head_q, seq_q, num_kv_splits]
    at::Tensor& softmax_lse,
    const at::Tensor& block_table,
    std::optional<at::Tensor> cu_seqlens_q,
    std::optional<at::Tensor> cu_seqlens_k, // [b+1]
    std::optional<at::Tensor> seqlens_k, // [b]
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<at::Tensor> k_scale,
    std::optional<at::Tensor> v_scale,
    std::optional<double> sm_scale,
    std::optional<at::Tensor> sm_sink_,
    int window_size_left,
    int window_size_right,
    bool is_varlen_q,
    bool is_varlen_k,
    bool is_paged,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int num_kv_splits);
#endif

// Defined in csrc/mha/xe_3/mha_decode_interface.cpp
#ifdef DEEPKLOX_ENABLED_KERNELS_MHA_DECODE
void mha_xe3_decode_interface(
  sycl::queue& queue,
  const at::Tensor& q,
  const at::Tensor& k_cache,
  const at::Tensor& v_cache,
  at::Tensor& out,
  std::optional<at::Tensor> out_accum,
  std::optional<at::Tensor> exp_sums_accum,
  std::optional<at::Tensor> max_logits_accum,
  at::Tensor& softmax_lse,
  const at::Tensor& block_table,
  std::optional<at::Tensor> cu_seqlens_q,
  std::optional<at::Tensor> cu_seqlens_k,
  std::optional<at::Tensor> seqlens_k,
  int max_seqlen_q,
  int max_seqlen_k,
  std::optional<at::Tensor> q_scale,
  std::optional<at::Tensor> k_scale,
  std::optional<at::Tensor> v_scale,
  std::optional<double> sm_scale,
  std::optional<at::Tensor> sm_sink_,
  int window_size_left,
  int window_size_right,
  bool is_varlen_q,
  bool is_varlen_k,
  bool is_paged,
  bool is_causal,
  bool is_local,
  bool is_sink,
  int num_kv_splits,
  bool pd_mixed = false);
#endif

// Defined in csrc/mha/xe_3/mha_prefill_interface.cpp
#ifdef DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL
void mha_xe3_prefill_interface(
  sycl::queue& queue,
  const at::Tensor& q,
  const at::Tensor& k_cache,
  const at::Tensor& v_cache,
  at::Tensor& out,
  at::Tensor& softmax_lse,
  const at::Tensor& block_table,
  std::optional<at::Tensor> cu_seqlens_q,
  std::optional<at::Tensor> cu_seqlens_k,
  std::optional<at::Tensor> seqlens_k,
  int max_seqlen_q,
  int max_seqlen_k,
  std::optional<at::Tensor> q_scale,
  std::optional<at::Tensor> k_scale,
  std::optional<at::Tensor> v_scale,
  std::optional<double> sm_scale,
  std::optional<at::Tensor> sm_sink_,
  int window_size_left,
  int window_size_right,
  bool is_varlen_q,
  bool is_varlen_k,
  bool is_paged,
  bool is_causal,
  bool is_local,
  bool is_sink,
  int num_kv_splits,
  bool fast_exp,
  bool pd_mixed = false);
#endif

// Defined in csrc/mha/xe_3/mha_pd_mixed_interface.cpp
#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) && defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL)
void mha_xe3_pd_mixed_interface(
  sycl::queue& queue,
  const at::Tensor& q,
  const at::Tensor& k_cache,
  const at::Tensor& v_cache,
  at::Tensor& out,
  at::Tensor& softmax_lse,
  const at::Tensor& block_table,
  const at::Tensor& cu_seqlens_q,
  std::optional<at::Tensor> cu_seqlens_k,
  std::optional<at::Tensor> seqlens_k,
  int max_seqlen_q,
  int max_seqlen_k,
  std::optional<at::Tensor> q_scale,
  std::optional<at::Tensor> k_scale,
  std::optional<at::Tensor> v_scale,
  std::optional<double> sm_scale,
  std::optional<at::Tensor> sm_sink_,
  int window_size_left,
  int window_size_right,
  bool is_causal,
  bool is_local,
  bool is_sink,
  bool fast_exp);
#endif

// Major considerations to decide num_splits
//  1: XeCore Occupancy (more splits → better)
//  2: HBM Bandwidth & L2 Cache Reuse (more splits → mixed)
//  3: ReduceSplitK Overhead (more splits → worse)
//
inline int num_splits_heuristic(
    const sycl::queue& queue,
    const int& batch_size,
    const int& num_heads_q,
    const int& num_heads_kv,
    const int& max_seqlen_k,
    const int& block_size) {
  auto device = queue.get_device();
  int num_xe_cores =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();

  // Page128 currently uses the KV64 policy and processes two sub-tiles.
  const int kv_tile =
      block_size == 16 ? 16 : (block_size == 32 ? 32 : 64);
  const int sg_per_wg = kv_tile / 16;
  constexpr int policy_split_cap = 64;

  int kv_tiles = (max_seqlen_k + kv_tile - 1) / kv_tile;

  // Too few tiles for splitting to be meaningful.
  if (kv_tiles < 2) return 1;

  // Effective number of WG slots on the GPU.  Each Xe core hosts up to
  // (4 / sg_per_wg) decode WGs concurrently (4 SGs per Xe core at sg_size=16;
  // smaller kv_tile policies use fewer SGs per WG and therefore
  // pack more WGs per core).
  int num_wg_slots = num_xe_cores * 4 / sg_per_wg;

  int base_wgs = batch_size * num_heads_kv;

  // Saturation guard: if the FMHA already saturates WG slots and the sequence
  // is not long enough for splitting to deliver bandwidth gains, splitting
  // only adds ReduceSplitK overhead.
  if (base_wgs >= num_wg_slots && kv_tiles < 64) return 1;

  // --- Determine upper bound on candidate splits ---
  auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };

  // (a) Each split must process at least 2 KV tiles to amortize per-split
  //     overhead (barrier, epilogue, SLM reduction).
  int max_from_tiles = std::max(1, kv_tiles / 2);

  // (b) ReduceSplitK cost cap: reduction output volume scales with
  //     batch_size * num_heads_q * num_kv_splits.  Cap so ReduceSplitK
  //     does not dwarf the FMHA compute.
  int red_work = std::max(1, batch_size * num_heads_q);
  int max_from_reduction = std::max(2, 128 * num_xe_cores / red_work);

  // (c) Hard cap + policy-dependent cap.
  int max_splits = std::min({max_from_tiles, max_from_reduction,
                             32, policy_split_cap});
  if (max_splits <= 1) return 1;

  // A split count is "eligible" only if it actually changes the number of
  // tiles each split processes.  E.g. for 64 tiles, splits=11 and splits=12
  // both yield ceil(64/s)=6 tiles/split — same work distribution, so 12 is
  // redundant.
  auto is_eligible = [&](int s) {
    return s == 1 || ceildiv(kv_tiles, s) != ceildiv(kv_tiles, s - 1);
  };

  // Wave efficiency = n_waves / ceil(n_waves), where
  //   n_waves = (base_wgs * splits) / num_xe_cores.
  //
  // This single metric elegantly captures the balance:
  //  1) XeCore occupancy: n_waves < 1 means GPU is under-filled, eff < 1.
  //  2) Tail-wave waste: fractional last wave idles some XeCores, eff < 1.
  //  3) Perfect multiples of WG slots give eff = 1.0.
  //
  // The two-pass strategy — find the best efficiency, then pick the
  // *smallest* split within 85% of that best — directly optimizes the
  // tradeoff:
  //  - "Good efficiency" ensures we fill XeCores well and avoid tail-wave
  //    idle slots
  //  - "Smallest split" means fewer KV-cache slices, preserving more
  //    per-WG L2/LSC temporal locality and keeping the DPAS-to-overhead
  //    ratio high
  //  - "Smallest split" also directly minimizes ReduceSplitK work

  // Pass 1: find the best achievable wave efficiency across candidates.
  float best_eff = 0.f;
  for (int s = 1; s <= max_splits; s++) {
    if (!is_eligible(s)) continue;
    float n_waves =
        static_cast<float>(base_wgs * s) / static_cast<float>(num_xe_cores);
    float eff = n_waves / std::ceil(std::max(n_waves, 1e-6f));
    if (eff > best_eff) best_eff = eff;
  }

  // Pass 2: pick the smallest eligible split achieving >= 85% of best.
  // The 85% threshold allows slightly imperfect wave fill if it means
  // significantly fewer splits (e.g. 3 splits at 92% vs 5 splits at 100%),
  // trading a small occupancy loss for better cache reuse and less
  // reduction overhead.
  for (int s = 1; s <= max_splits; s++) {
    if (!is_eligible(s)) continue;
    float n_waves =
        static_cast<float>(base_wgs * s) / static_cast<float>(num_xe_cores);
    float eff = n_waves / std::ceil(std::max(n_waves, 1e-6f));
    if (eff >= 0.85f * best_eff) {
      return s;
    }
  }

  return 1;
}

// FA3 interface
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>,
           std::optional<at::Tensor>>
fwd_fa3(at::Tensor q,   // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
        at::Tensor k,  // (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size, h_k, d) if there is page_table.
        at::Tensor v,  // (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages, page_size, h_k, dv) if there is page_table.
        std::optional<at::Tensor> k_new_,  // (b, s_k_new, h_k, d) or (total_k_new, h_k, d) if there is cu_seqlens_k_new
        std::optional<at::Tensor> v_new_,  // (b, s_k_new, h_k, dv) or (total_k_new, h_k, dv) if there is cu_seqlens_k_new
        std::optional<at::Tensor> q_v_,  // (b, s_q, h, dv) or (total_q_new, h, dv) if there is cu_seqlens_q
        std::optional<at::Tensor> out_,  // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
        std::optional<at::Tensor> cu_seqlens_q_,  // b+1
        std::optional<at::Tensor> cu_seqlens_k_,  // b+1
        std::optional<at::Tensor> cu_seqlens_k_new_,  // b+1
        std::optional<at::Tensor> seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
        std::optional<at::Tensor> seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
        std::optional<int64_t> max_seqlen_q_,
        // TODO: check if we need max_seqlen_k
        std::optional<int64_t> max_seqlen_k_,
        std::optional<at::Tensor> page_table_, // (b_k, max_num_pages_per_seq)
        std::optional<at::Tensor> kv_batch_idx_, // b. indices to index into the KV cache
        std::optional<at::Tensor> leftpad_k_, // b
        std::optional<at::Tensor> rotary_cos_, // seqlen_ro x (rotary_dim / 2)
        std::optional<at::Tensor> rotary_sin_, // seqlen_ro x (rotary_dim / 2)
        std::optional<at::Tensor> seqlens_rotary_, // b
        std::optional<at::Tensor> q_descale_,
        std::optional<at::Tensor> k_descale_,
        std::optional<at::Tensor> v_descale_,
        std::optional<double> softmax_scale_,
        std::optional<at::Tensor> softmax_sink_, // added from FA2 interface
        bool is_causal,
        int64_t window_size_left,
        int64_t window_size_right,
        int64_t attention_chunk,
        double softcap,
        bool is_rotary_interleaved,   // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
        std::optional<at::Tensor> scheduler_metadata_,  // (b + 1)
        int64_t num_splits,
        std::optional<bool> pack_gqa_,
        int64_t sm_margin,
        bool fast_exp
) {
//   std::cout << "fwd_fa3 is called" << std::endl;
  auto q_type = q.scalar_type();
  auto k_type = k.scalar_type();
  bool const is_fp4 = q_type == at::ScalarType::Float4_e2m1fn_x2;
  bool const is_fp8 = q_type == at::ScalarType::Float8_e4m3fn ||
                      q_type == at::ScalarType::Float8_e5m2;
  TORCH_CHECK(
      q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16 ||
      q_type == at::ScalarType::Float8_e4m3fn || q_type == at::ScalarType::Float8_e5m2 ||
      is_fp4,
      "XPU only supports fp16, bf16, fp8 (e4m3/e5m2) and fp4 (e2m1) query types");

  if (is_fp4) {
    TORCH_CHECK(k_type == q_type && v.scalar_type() == at::ScalarType::BFloat16,
                "fp4 (e2m1) attention takes fp4 key and bfloat16 value");
  } else {
    TORCH_CHECK(
        v.scalar_type() == k_type, "key and value must have the same dtype");
  }
  if (!is_fp4 && k_type != at::ScalarType::Float8_e5m2 &&
      k_type != at::ScalarType::Float8_e4m3fn) {
    if (q_type != at::ScalarType::Float8_e4m3fn &&
        q_type != at::ScalarType::Float8_e5m2) {
      TORCH_CHECK(
          k.scalar_type() == q_type, "query and key must have the same dtype");
      TORCH_CHECK(
          v.scalar_type() == q_type, "query and value must have the same dtype");
    }
  }

  TORCH_CHECK(!k_new_.has_value() || !cu_seqlens_k_new_.has_value(), "k_new_ is not supported yet");
  TORCH_CHECK(k_new_.has_value() == v_new_.has_value(),
              "k_new_ and v_new_ should be both present or both absent");

  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);

  TORCH_CHECK(
      q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
  TORCH_CHECK(
      k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
  TORCH_CHECK(
      v.stride(-1) == 1, "Input tensor must have contiguous last dimension");

  at::Tensor page_table;
  bool is_paged = page_table_.has_value();
  if (is_paged) {
    page_table = *page_table_;
    CHECK_DEVICE(page_table);
    TORCH_CHECK(
        page_table.dtype() == torch::kInt32,
        "page_table must have dtype torch.int32");
    TORCH_CHECK(
        page_table.stride(-1) == 1,
        "page_table must have contiguous last dimension");
  }

  CHECK_OPTIONAL_DEVICE(cu_seqlens_q_);
  CHECK_OPTIONAL_CONTIGUOUS(cu_seqlens_q_);
  CHECK_OPTIONAL_DTYPE(cu_seqlens_q_, torch::kInt32);

  CHECK_OPTIONAL_DEVICE(cu_seqlens_k_);
  CHECK_OPTIONAL_CONTIGUOUS(cu_seqlens_k_);
  CHECK_OPTIONAL_DTYPE(cu_seqlens_k_, torch::kInt32);

  // Kernels read the descales from device memory.
  CHECK_OPTIONAL_DEVICE(q_descale_);
  CHECK_OPTIONAL_DEVICE(k_descale_);
  CHECK_OPTIONAL_DEVICE(v_descale_);
  auto on_query_device = [&q](const std::optional<at::Tensor>& scale) {
    return !scale || scale->device() == q.device();
  };
  TORCH_CHECK(on_query_device(q_descale_) && on_query_device(k_descale_) && on_query_device(v_descale_),
              "MHA descales must be on the query device");
  CHECK_OPTIONAL_DEVICE(out_);

  auto& queue = at::xpu::getCurrentXPUStream().queue();

  at::Tensor out;
  if (out_.has_value()) {
    out = *out_;
  }

  // TODO: consider to distinguish is_varlen_q and is_var_len_k
  bool is_varlen_q = cu_seqlens_q_.has_value() || seqused_q_.has_value();
  bool is_varlen_k = cu_seqlens_k_.has_value() || seqused_k_.has_value() || leftpad_k_.has_value();
  bool is_local = (window_size_left != -1) || (window_size_right != -1);
  bool is_sink = softmax_sink_.has_value();

  int page_size = is_paged ? k.size(1) : 0;
  int max_num_pages_per_seq = is_paged ? page_table.size(1) : 0;

  int max_seqlen_q = !is_varlen_q ? q.size(1) : max_seqlen_q_.value();
  int max_seqlen_k = !is_varlen_k ? (!is_paged ? k.size(1) : (max_seqlen_k_.has_value() ? max_seqlen_k_.value() : page_size * max_num_pages_per_seq))
                                  : max_seqlen_k_.value();

  at::Tensor softmax_lse;
  {
    // Normalize -1 (unbounded) to max_seqlen_k for kernel masking logic
    // In decode phase the window_size_right doesn't have effect
    int eff_window_left = window_size_left == -1
        ? max_seqlen_k
        : static_cast<int>(window_size_left);
    int eff_window_right = window_size_right == -1
        ? max_seqlen_k
        : static_cast<int>(window_size_right);
    int effective_seqlen_k =
        is_local ? std::min(max_seqlen_k, eff_window_left + 1) : max_seqlen_k;

    int num_query_tokens = is_varlen_q ? q.size(0) : q.size(1);
    int batch_size = is_varlen_q ? static_cast<int>(cu_seqlens_q_->size(0)) - 1 : q.size(0);
    int num_heads_q = is_varlen_q ? q.size(1) : q.size(2);
    int v_head_dim = v.size(-1);
    int num_heads_kv = is_paged ? k.size(2) : (is_varlen_k ? k.size(1) : k.size(2));
    int block_size = is_paged ? k.size(1) : 0;

    auto opt_q = q.options().device(q.device());

    // Output shape uses V's head_dim (may differ from Q/K for MLA)
    if (!out_.has_value()) {
      // Packed fp4 has no output form; fp4 attention writes bf16 like its V.
      auto const opt_o = (is_fp4 || is_fp8) ? opt_q.dtype(at::kBFloat16) : opt_q;
      out = is_varlen_q ? torch::empty({num_query_tokens, num_heads_q, v_head_dim}, opt_o)
                     : torch::empty({batch_size, num_query_tokens, num_heads_q, v_head_dim}, opt_o);
    }
    auto opt_out = out.options().device(out.device());

    std::optional<at::Tensor> out_accum, exp_sums_accum, max_logits_accum;

    // hdim72 has no decode kernels, so every query length runs prefill.
    bool const prefill_only = q.size(-1) == 72;
    // Varlen decode reads paged KV only; packed contiguous varlen K/V runs prefill.
    bool const runs_prefill = max_seqlen_q > 1 || prefill_only ||
        (!is_paged && (is_varlen_q || is_varlen_k));
    // Paged varlen Q with query lengths above 1 may mix prefill and decode requests. Without both
    // kernel groups such calls keep the plain prefill route.
#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) && defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL)
    bool const pd_mixed = max_seqlen_q > 1 && !prefill_only && is_paged &&
        cu_seqlens_q_.has_value();
#else
    bool const pd_mixed = false;
#endif
    int num_kv_splits = 1;
    if (runs_prefill) {
      if (is_fp8 && k_type == q_type) {
        TORCH_CHECK(q_descale_ && k_descale_ && v_descale_,
                    "XE3 MHA prefill full-FP8 requires q_descale, k_descale and v_descale");
      }
      TORCH_CHECK(num_splits <= 1,
                  "MHA/GQA prefill currently does not support num_splits > 1");
    } else {
      num_kv_splits = num_splits > 0 ? num_splits : num_splits_heuristic(queue, batch_size, num_heads_q, num_heads_kv, effective_seqlen_k, block_size);
    }

    if (num_kv_splits > 1) {
        out_accum = is_varlen_q ? at::empty({num_query_tokens, num_heads_q * num_kv_splits, v_head_dim}, opt_out)
               : at::empty({batch_size, num_query_tokens, num_heads_q * num_kv_splits, v_head_dim}, opt_out);

        max_logits_accum = is_varlen_q ? at::empty({num_query_tokens, num_heads_q, num_kv_splits}, opt_q.dtype(at::kFloat))
                        : at::empty({batch_size, num_query_tokens, num_heads_q, num_kv_splits}, opt_q.dtype(at::kFloat));

        exp_sums_accum = is_varlen_q ? at::empty({num_query_tokens, num_heads_q, num_kv_splits}, opt_q.dtype(at::kFloat))
                        : at::empty({batch_size, num_query_tokens, num_heads_q, num_kv_splits}, opt_q.dtype(at::kFloat));
    }

    softmax_lse = is_varlen_q ? at::empty({num_query_tokens, num_heads_q}, opt_q.dtype(at::kFloat))
                     : at::empty({batch_size, num_query_tokens, num_heads_q}, opt_q.dtype(at::kFloat));

    bool is_shared_kv = (k.storage().data_ptr() == v.storage().data_ptr());
    bool is_mla = (v_head_dim > 256) && is_shared_kv && q_v_.has_value();
    // For MLA:
    //  - q is q_rope part which has hdim 64
    //  - q_v_ is q_nope part which has dim 512
    //  - k and v share same buffer, but k is latent cache for rope part
    //    which has hdim 64 while v is latent cache for nope which has hdim 512.
    //    So k and v have different stride at last dim.
    if (is_mla) {
#ifdef DEEPKLOX_ENABLED_KERNELS_MLA_DECODE
        TORCH_CHECK(max_seqlen_q == 1, "Dense MLA prefill is not implemented in fwd_fa3");
        TORCH_CHECK(!is_local, "MLA not compatible with local attention");
        TORCH_CHECK(!is_sink, "MLA not compatible with softmax sink");
        TORCH_CHECK(q.storage().data_ptr() == q_v_.value().storage().data_ptr(), "q and q_rope should share the same buffer for MLA");

        dense_mla_decode_interface(
            queue,
            q,
            q_v_.value(),
            k,
            v,
            out,
            out_accum,
            exp_sums_accum,
            max_logits_accum,
            softmax_lse,
            page_table,
            cu_seqlens_q_,
            cu_seqlens_k_,
            seqused_k_,
            max_seqlen_q,
            max_seqlen_k,
            k_descale_,
            v_descale_,
            softmax_scale_,
            softmax_sink_,
            window_size_left,
            window_size_right,
            is_varlen_q,
            is_varlen_k,
            is_paged,
            /*is_casual*/false,
            is_local,
            is_sink,
            num_kv_splits);
#else
            TORCH_CHECK(false, "MLA decode kernel was not built. Rebuild with DEEPKLOX_ENABLED_KERNELS=mla_decode or all.");
#endif
#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) && defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL)
    } else if (pd_mixed) {
      if (is_xe3p_arch()) {
        mha_xe3_pd_mixed_interface(
            queue,
            q,
            k,
            v,
            out,
            softmax_lse,
            page_table,
            *cu_seqlens_q_,
            cu_seqlens_k_,
            seqused_k_,
            max_seqlen_q,
            max_seqlen_k,
            q_descale_,
            k_descale_,
            v_descale_,
            softmax_scale_,
            softmax_sink_,
            window_size_left,
            window_size_right,
            is_causal,
            is_local,
            is_sink,
            fast_exp);
      } else {
        TORCH_CHECK(false, "Mixed MHA prefill/decode batches need an XE3P (CRI) device.");
      }
#endif
    } else if (runs_prefill) {
#ifdef DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL
      if (is_xe3p_arch()) {
        mha_xe3_prefill_interface(
            queue,
            q,
            k,
            v,
            out,
            softmax_lse,
            page_table,
            cu_seqlens_q_,
            cu_seqlens_k_,
            seqused_k_,
            max_seqlen_q,
            max_seqlen_k,
            q_descale_,
            k_descale_,
            v_descale_,
            softmax_scale_,
            softmax_sink_,
            window_size_left,
            window_size_right,
            is_varlen_q,
            is_varlen_k,
            is_paged,
            is_causal,
            is_local,
            is_sink,
            num_kv_splits,
            fast_exp);
      } else
#endif
      {
        TORCH_CHECK(false, "MHA prefill needs an XE3P (CRI) device and a build with DEEPKLOX_ENABLED_KERNELS including mha_prefill.");
      }
    } else {
#ifdef DEEPKLOX_ENABLED_KERNELS_MHA_DECODE
      if (is_xe3p_arch()) {
        mha_xe3_decode_interface(
            queue,
            q,
            k,
            v,
            out,
            out_accum,
            exp_sums_accum,
            max_logits_accum,
            softmax_lse,
            page_table,
            cu_seqlens_q_,
            cu_seqlens_k_,
            seqused_k_,
            max_seqlen_q,
            max_seqlen_k,
            q_descale_,
            k_descale_,
            v_descale_,
            softmax_scale_,
            softmax_sink_,
            window_size_left,
            window_size_right,
            is_varlen_q,
            is_varlen_k,
            is_paged,
            /*is_causal*/false,
            is_local,
            is_sink,
            num_kv_splits);
      } else
#endif
      {
        TORCH_CHECK(false, "MHA decode needs an XE3P (CRI) device and a build with DEEPKLOX_ENABLED_KERNELS including mha_decode.");
      }
    }
  }

  // placeholder for separate mha_combine kernel, for XPU it's not needed.
  return {out, softmax_lse, std::nullopt, std::nullopt};
}

} // namespace FLASH_NAMESPACE

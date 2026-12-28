/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "deepklox_bindings_config.h"

#include "namespace_config.h"

#include <torch/extension.h>
#include "flash_common_xpu.hpp"

#include <optional>
#include <string>
#include <vector>
#include <tuple>

// Shared device-architecture helpers (get_device_architecture /
// is_xe3p_arch) used by the kernel interfaces, and bound below in every build.
#include "utils.h"

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
#include "sageattn/v2/sageattn_v2_fwd.h"
#endif
#if defined(DEEPKLOX_ENABLED_BSA_Q64)
namespace FLASH_NAMESPACE {
void bsa64_attn_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    double sparsity,
    int64_t head_chunk_size,
    bool optimize_runs,
    bool route_optimized,
    bool validate_metadata,
    int64_t route_block_size);
void bsa64_attn_fwd_scaled(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    double sparsity,
    int64_t exp_q,
    int64_t exp_k,
    int64_t exp_v,
    int64_t head_chunk_size,
    bool optimize_runs,
    bool route_optimized,
    bool validate_metadata,
    int64_t route_block_size);
void bsa64_metadata_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& indices,
    const at::Tensor& counts,
    at::Tensor& o,
    bool nhd,
    int64_t head_chunk_size,
    int64_t route_block_size);
std::vector<at::Tensor> bsa64_routing(
    const at::Tensor& q,
    const at::Tensor& k,
    bool nhd,
    double sparsity,
    bool route_optimized,
    int64_t route_block_size);
std::vector<at::Tensor> bsa64_prepare(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    bool nhd, double sparsity, bool route_optimized,
    int64_t route_block_size);
void bsa64_attn_prepared(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& counts,
    const at::Tensor& indices, at::Tensor& o, bool nhd, int64_t seq_len_kv,
    double scale_q, double scale_k, double scale_v,
    int64_t route_block_size);
std::vector<at::Tensor> bsa64_prepare_sage_qrow_k16(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd,
    int64_t compute_block_size, const std::optional<at::Tensor>& tile_dest);
at::Tensor bsa64_encode_runs(
    const at::Tensor& counts, const at::Tensor& indices);
at::Tensor bsa64_short_tiles_remap(
    const at::Tensor& counts, const at::Tensor& indices,
    const at::Tensor& inverse, int64_t full_tiles);
bool bsa64_short_tiles_last(int64_t seq_len_qo, int64_t seq_len_kv,
                            int64_t max_blocks);
void bsa64_attn_prepared_sage(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& q_scale,
    const at::Tensor& k_scale, const at::Tensor& v_scale,
    const at::Tensor& counts, const at::Tensor& indices, at::Tensor& o,
    bool nhd, int64_t seq_len_kv, bool optimize_runs,
    bool validate_metadata, int64_t route_block_size,
    int64_t compute_block_size,
    const std::optional<at::Tensor>& encoded_runs = std::nullopt,
    const std::optional<at::Tensor>& tile_valid = std::nullopt);
}  // namespace FLASH_NAMESPACE
#endif  // DEEPKLOX_ENABLED_BSA_Q64

#if defined(DEEPKLOX_ENABLED_BSA_BF16)
namespace FLASH_NAMESPACE {
void bsa_bf16_attn_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    double sparsity,
    int64_t head_chunk_size,
    bool validate_metadata,
    int64_t route_block_size);
void bsa_bf16_metadata_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& indices,
    const at::Tensor& counts,
    at::Tensor& o,
    bool nhd,
    int64_t head_chunk_size,
    int64_t route_block_size,
    const std::optional<at::Tensor>& tile_valid = std::nullopt);
std::vector<at::Tensor> bsa_bf16_routing(
    const at::Tensor& q,
    const at::Tensor& k,
    bool nhd,
    double sparsity,
    int64_t route_block_size);
}  // namespace FLASH_NAMESPACE
#endif  // DEEPKLOX_ENABLED_BSA_BF16

#if defined(DEEPKLOX_ENABLED_SPARGE)
namespace FLASH_NAMESPACE {
std::vector<at::Tensor> sparge_pool_sim(
    const at::Tensor& x,
    bool nhd,
    int64_t block_size,
    const at::Tensor& mean,
    bool with_sim);
}  // namespace FLASH_NAMESPACE
#endif  // DEEPKLOX_ENABLED_SPARGE

#if defined(DEEPKLOX_ENABLED_BLOCK_SPARSE_FA)
namespace FLASH_NAMESPACE {
std::vector<int64_t> mha_xe3_prefill_block_shape(int64_t head_dim,
                                                 bool is_causal);
void mha_xe3_prefill_block_sparse_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    at::Tensor& softmax_lse,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    const at::Tensor& index,
    const at::Tensor& count,
    int64_t k_block_size,
    double sm_scale,
    bool is_causal);
}  // namespace FLASH_NAMESPACE
#endif  // DEEPKLOX_ENABLED_BLOCK_SPARSE_FA

#ifdef DEEPKLOX_ENABLED_KERNELS_GDN
#include "gdn/gdn_interface.h"
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_MOE_GEMM) && defined(XPU_ENABLED_XE3P)
#include "grouped_gemm/grouped_gemm_interface.h"
#include "grouped_gemm/xe_3/grouped_gemm_xe3.h"  // moe_xe3::moe_memory_config (test hook)
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_NORM
#include "norm/grouped_gemma_rmsnorm.h"
torch::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        const torch::Tensor&, const torch::Tensor&, torch::Tensor&,
        const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
        int64_t, double, int64_t, bool, bool, bool, bool);
namespace FLASH_NAMESPACE {
void add_rms_norm_dynamic_quant_forward(
        const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
        at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, double);
std::vector<torch::Tensor> fused_add_layer_norm_quant(
        torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
        const torch::Tensor&, const torch::Tensor&, double);
std::vector<at::Tensor> add_rms_norm_mxfp4_quant(
        const at::Tensor&, const c10::optional<at::Tensor>&,
        const at::Tensor&, double, bool);
std::vector<torch::Tensor> fused_norm_rope_quant(
        torch::Tensor, const torch::Tensor&, const torch::Tensor&,
        const torch::Tensor&, double, const c10::optional<torch::Tensor>&,
      const std::string&, bool, const c10::optional<std::string>&, int64_t,
      const c10::optional<int64_t>&);
at::Tensor head_rms_norm_forward(
        at::Tensor, const at::Tensor&, int64_t, int64_t, double);
std::tuple<at::Tensor, at::Tensor> head_rms_norm_dynamic_quant_forward(
        const at::Tensor&, const at::Tensor&, const at::Tensor&, double,
        at::ScalarType);
at::Tensor qk_rms_norm_forward(
        at::Tensor, const at::Tensor&, const at::Tensor&,
        int64_t, int64_t, int64_t, int64_t, double);
} // namespace FLASH_NAMESPACE
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MHC
#include "mhc/mhc_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KDA
#include "kda/kda_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_IHC
#include "ihc/ihc_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ACTIVATION
#include "activation/activation.h"
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D)
#include "causal_conv1d/causal_conv1d_interface.h"
#endif
#if defined(DEEPKLOX_ENABLED_KERNELS_CONV3D)
#include "conv3d/conv3d_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_QSA
#include "qsa/qsa.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_HC
#include "hc/hc_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_PLE
#include "ple/ple_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KPOOL
#include "kpool/kpool_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SAGEATTN
namespace FLASH_NAMESPACE {
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V1)
std::vector<at::Tensor> sageattn_v1_quantize(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool smooth_k,
    bool nhd);

void sageattn_v1_attend(
    const at::Tensor& q_data,
    const at::Tensor& q_scale,
    const at::Tensor& k_data,
    const at::Tensor& k_scale,
    const at::Tensor& v_data,
    const at::Tensor& v_scale,
    at::Tensor& o,
    int layout_code,
    bool is_causal,
    float softmax_scale,
    int64_t seq_q,
    int64_t seq_kv,
    at::Tensor lse);

void sageattn_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    int layout_code,
    bool is_causal,
    float softmax_scale,
    bool smooth_k,
    at::Tensor lse);

void sageattn_varlen_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    bool is_causal,
    float softmax_scale,
    bool smooth_k);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V1

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
void sageattn_v2_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    int layout_code,
    bool is_causal,
    float softmax_scale,
    bool smooth_v,
    int64_t precision,
    at::Tensor lse,
    at::Tensor qk_rotation_signs,
    at::Tensor qk_rotation_mask,
    bool bf16_scores);

// Per-tensor MXFP8 quantizer. kind: 0 = Q, 1 = K, 2 = V, 3 = Q and K fused.
// Returns {payload, scale, v_mean} for one operand (v_mean empty for Q/K), or
// {q_payload, q_scale, k_payload, k_scale} for kind 3. This format serves all
// three operands of the V2 MXFP8 engine and the V operand of the V3 Hybrid
// engine (whose Q/K are MXFP4). Q and K may be rotated; V never is, and only V
// consumes `smooth_v`.
std::vector<at::Tensor> sageattn_mxfp8_quantize(
    const at::Tensor& x,
    int64_t kind,
    bool nhd,
    int64_t batch,
    int64_t heads,
    int64_t seq_len,
    int64_t head_dim,
    bool rotate,
    const at::Tensor& qk_rotation_signs,
    const at::Tensor& qk_rotation_mask,
    bool smooth_v,
    int64_t pad_to,
    const std::optional<at::Tensor>& partner,
    int64_t partner_heads,
    int64_t partner_seq_len,
    bool interleave_keys);
// V2 MXFP8 attention over per-tensor-quantized operands: the six buffers come
// from three quantize calls, plus the V mean the quantizer produced.
void sageattn_v2_mxfp8_attend_fwd(
    const at::Tensor& q_data,
    const at::Tensor& q_scale,
    const at::Tensor& k_data,
    const at::Tensor& k_scale,
    const at::Tensor& v_data,
    const at::Tensor& v_scale,
    const at::Tensor& v_mean,
    at::Tensor& o,
    int64_t layout_code,
    int64_t heads_kv,
    int64_t kv_seq_len,
    bool is_causal,
    float softmax_scale,
    bool smooth_v,
    bool bf16_scores,
    at::Tensor lse);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V2

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
void sageattn_v3_hybrid_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    const at::Tensor& lse,
    int64_t valid_kv_len,
    bool hmt);
std::vector<at::Tensor> sageattn_v3_hybrid_quantize_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool nhd,
    bool hmt);
void sageattn_v3_hybrid_prequant_accumulate_fwd(
    const at::Tensor& q_quant,
    const at::Tensor& q_scale,
    const at::Tensor& k_quant,
    const at::Tensor& k_scale,
    const at::Tensor& v_quant,
    const at::Tensor& v_scale,
    at::Tensor& acc,
    at::Tensor& acc_lse,
    bool first,
    bool nhd,
    const at::Tensor& out,
    int64_t kv_seq_len);
std::vector<int64_t> sageattn_v3_hybrid_block_shape(int64_t head_dim);
void sageattn_v3_hybrid_block_sparse_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    const at::Tensor& lse,
    const at::Tensor& index,
    const at::Tensor& count,
    int64_t k_block_size,
    bool hmt);
// Compute half of the quant/compute split; see sageattn_v3_pure_attend_fwd.
void sageattn_v3_hybrid_attend_fwd(
    const at::Tensor& q_quant,
    const at::Tensor& q_scale,
    const at::Tensor& k_quant,
    const at::Tensor& k_scale,
    const at::Tensor& v_quant,
    const at::Tensor& v_scale,
    at::Tensor& out,
    bool nhd,
    const at::Tensor& lse,
    int64_t kv_seq_len);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
void sageattn_v3_pure_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    const at::Tensor& lse,
    bool hmt,
    bool bf16_scores);
std::vector<at::Tensor> sageattn_v3_pure_quantize_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool nhd,
    bool hmt,
    bool bf16_scores);
void sageattn_v3_pure_prequant_accumulate_fwd(
    const at::Tensor& q_quant,
    const at::Tensor& q_scale,
    const at::Tensor& k_quant,
    const at::Tensor& k_scale,
    const at::Tensor& v_quant,
    const at::Tensor& v_scale,
    at::Tensor& acc,
    at::Tensor& acc_lse,
    bool first,
    bool nhd,
    const at::Tensor& out,
    int64_t kv_seq_len,
    bool bf16_scores);
std::vector<int64_t> sageattn_v3_pure_block_shape(int64_t head_dim);
void sageattn_v3_pure_block_sparse_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& o,
    bool nhd,
    const at::Tensor& lse,
    const at::Tensor& index,
    const at::Tensor& count,
    int64_t k_block_size,
    bool bf16_scores = false);
// Per-tensor MXFP4 quantizer, symmetric with `sageattn_mxfp8_quantize` above:
// V ONLY. Q and K come from `sageattn_mx_qk_quantize` above, which is shared
// with V3 Hybrid because both consume identical MXFP4 Q/K bytes.
std::vector<at::Tensor> sageattn_mxfp4_quantize(
    const at::Tensor& x,
    int64_t kind,
    bool nhd,
    int64_t batch,
    int64_t heads,
    int64_t seq_len,
    int64_t head_dim,
    int64_t transform,
    const std::optional<at::Tensor>& partner,
    int64_t partner_seq_len,
    bool interleave_keys);
// Compute half of the quant/compute split; see
// sageattn_v3_pure_attend_fwd's definition for why the merge entry above is not
// reused.
void sageattn_v3_pure_attend_fwd(
    const at::Tensor& q_quant,
    const at::Tensor& q_scale,
    const at::Tensor& k_quant,
    const at::Tensor& k_scale,
    const at::Tensor& v_quant,
    const at::Tensor& v_scale,
    at::Tensor& out,
    bool nhd,
    const at::Tensor& lse,
    int64_t kv_seq_len,
    bool bf16_scores = false);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V3

// Q/K and V halves shared by every MX engine (see sageattn_mx_qk_quant.cpp).
//
// Declared under the AGGREGATE macro, deliberately OUTSIDE the V3-pure block
// above: selection is by format, not by which engine happens to be compiled, so
// the bindings must exist whenever any MX engine can consume the bytes. Nesting
// these inside `DEEPKLOX_ENABLED_SAGEATTN_V3` compiled the registrations but not
// the declarations in a Hybrid-only or V2-only build (`SAGEATTN_V3_PURE=0`),
// which then failed on an undeclared function.
#if defined(DEEPKLOX_ENABLED_SAGE_MX_QUANT)
std::vector<at::Tensor> sageattn_mx_qk_quantize(
    const at::Tensor& q,
    const at::Tensor& k,
    bool nhd,
    int64_t batch,
    int64_t heads,
    int64_t seq_q,
    int64_t seq_kv,
    int64_t head_dim,
    bool hmt,
    int const* head_map,
    int64_t kv_src_seq_len);
std::vector<at::Tensor> sageattn_mx_v_quantize(
    const at::Tensor& v,
    bool nhd,
    int64_t batch,
    int64_t heads,
    int64_t seq_len,
    int64_t head_dim,
    int64_t pad_to,
    int const* head_map,
    int64_t kv_src_seq_len);
#endif  // DEEPKLOX_ENABLED_SAGE_MX_QUANT

#if defined(DEEPKLOX_ENABLED_SAGEATTN_PHYBRID)
at::Tensor sageattn_phhybrid_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, bool nhd,
    int64_t outlier_heads, const std::string &main_head_method,
    double dynamic_ratio, int64_t dynamic_kmin, int64_t dynamic_kmax,
    const std::string &fp8_scale_mode, std::optional<bool> hmt,
    const std::string &outlier_mode,
    const std::string &fallback_backend,
    const std::string &fallback_qk_rotation, bool fallback_smooth_v,
    std::optional<at::Tensor> fallback_rotation_signs,
    std::optional<at::Tensor> fallback_rotation_mask,
    bool bf16_scores);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_PHYBRID


} // namespace FLASH_NAMESPACE
#endif

namespace FLASH_NAMESPACE {

// Below are FA2 interface

std::vector<at::Tensor>
mha_fwd(at::Tensor &q,                            // batch_size x seqlen_q x num_heads x round_multiple(head_size, 8)
        const at::Tensor &k,                      // batch_size x seqlen_k x num_heads_k x round_multiple(head_size, 8)
        const at::Tensor &v,                      // batch_size x seqlen_k x num_heads_k x round_multiple(head_size, 8)
        std::optional<at::Tensor> &out_,          // batch_size x seqlen_q x num_heads x round_multiple(head_size, 8)
        std::optional<at::Tensor> &alibi_slopes_, // num_heads or batch_size x num_heads
        const float p_dropout,
        const float softmax_scale,
        bool is_causal,
        int window_size_left,
        int window_size_right,
        const float softcap,
        const bool return_softmax,
        std::optional<at::Generator> gen_);

std::vector<at::Tensor>
mha_varlen_fwd(at::Tensor &q,                               // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
               const at::Tensor &k,                         // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
               const at::Tensor &v,                         // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
               std::optional<at::Tensor> &out_,             // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
               const at::Tensor &cu_seqlens_q,              // b+1
               const at::Tensor &cu_seqlens_k,              // b+1
               std::optional<at::Tensor> &seqused_k,        // b. If given, only this many elements of each batch element's keys are used.
               std::optional<const at::Tensor> &leftpad_k_, // batch_size
               std::optional<at::Tensor> &block_table_,     // batch_size x max_num_blocks_per_seq
               std::optional<at::Tensor> &alibi_slopes_,    // num_heads or b x num_heads
               int max_seqlen_q,
               const int max_seqlen_k,
               const float p_dropout,
               const float softmax_scale,
               const bool zero_tensors,
               bool is_causal,
               int window_size_left,
               int window_size_right,
               const float softcap,
               const bool return_softmax,
               std::optional<at::Generator> gen_);

std::vector<at::Tensor>
mha_fwd_kvcache(at::Tensor &q,                                     // batch_size x seqlen_q x num_heads x head_size
                const at::Tensor &kcache,                          // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
                const at::Tensor &vcache,                          // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
                std::optional<const at::Tensor> &k_,               // batch_size x seqlen_knew x num_heads_k x head_size
                std::optional<const at::Tensor> &v_,               // batch_size x seqlen_knew x num_heads_k x head_size
                std::optional<const at::Tensor> &seqlens_k_,       // batch_size
                std::optional<const at::Tensor> &rotary_cos_,      // seqlen_ro x (rotary_dim / 2)
                std::optional<const at::Tensor> &rotary_sin_,      // seqlen_ro x (rotary_dim / 2)
                std::optional<const at::Tensor> &cache_batch_idx_, // indices to index into the KV cache
                std::optional<const at::Tensor> &leftpad_k_,       // batch_size
                std::optional<at::Tensor> &block_table_,           // batch_size x max_num_blocks_per_seq
                std::optional<at::Tensor> &alibi_slopes_,          // num_heads or batch_size x num_heads
                std::optional<at::Tensor> &out_,                   // batch_size x seqlen_q x num_heads x head_size
                const float softmax_scale,
                bool is_causal,
                int window_size_left,
                int window_size_right,
                const float softcap,
                bool is_rotary_interleaved, // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
                int num_splits);


// Below are FA3 interface

#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) || defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL) || defined(DEEPKLOX_ENABLED_KERNELS_MLA_DECODE)
// b: batch_size
// b_k: batch_size_k
// s_q: seqlen_q
// s_k: seqlen_k
// s_k_new: seqlen_k_new
// h: num_heads
// h_k: num_heads_k
// d: head_size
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
        std::optional<at::Tensor> q_descale_,  // (b, h_k), not (b, h)
        std::optional<at::Tensor> k_descale_,  // (b, h_k)
        std::optional<at::Tensor> v_descale_,  // (b, h_k)
        std::optional<double> softmax_scale_,
        // added from FA2 interface
        std::optional<at::Tensor> softmax_sink_,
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
        bool fast_exp = false
);
#endif


// Below are for FlashMLA interfaces
#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL
std::vector<at::Tensor> flash_mla_sparse_attn_prefill_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
        const std::optional<at::Tensor> &out,
        bool return_softmax_lse,
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    const std::optional<at::Tensor> &lse = std::nullopt);

std::vector<at::Tensor> flash_mla_window_prefill_interface(
    const at::Tensor &q, const at::Tensor &kv_cache,
    const at::Tensor &block_table, const at::Tensor &cu_seqlens_q,
    const at::Tensor &seq_lens, int64_t window, double sm_scale,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &out);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE
std::tuple<at::Tensor, std::optional<at::Tensor>>
flash_mla_sparse_attn_decode_interface(
    const at::Tensor &q,   // [b, s_q, h_q, d_qk]
    const at::Tensor &kv,   // [num_blocks, page_block_size, h_k, d_qk]
    const at::Tensor &indices,    // [b, s_q, topk]
        const std::optional<at::Tensor> &topk_length,   // [b]
    const std::optional<at::Tensor> &attn_sink, // [h_q]
    const std::optional<at::Tensor> &out, // [b, s_q, h_q, d_v]
    std::optional<at::Tensor> &tile_scheduler_metadata,   // num_sm_parts x (DecodingSchedMetaSize/4)
        std::optional<at::Tensor> &scheduler_num_splits,      // batch_size + 1
        const std::optional<int64_t> &num_splits,             // explicit uniform split count
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    int d_v,
    float sm_scale,
    bool return_softmax_lse,
    const std::optional<at::Tensor> &lse = std::nullopt
);
#endif

static std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
flash_mla_dense_attn_decode_interface(
    at::Tensor &q,                               // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor &kcache,                    // num_blocks x page_block_size x num_heads_k x head_size (when is_fp8 is False) or num_blocks x num_heads_k x (page_block_size*656) (when is_fp8 is True)
    const int head_size_v,
    const at::Tensor &seqlens_k,                 // batch_size
    const at::Tensor &block_table,               // batch_size x max_num_blocks_per_seq
    const float softmax_scale,
    bool is_causal,
    std::optional<at::Tensor> &tile_scheduler_metadata,   // num_sm_parts x (DecodingSchedMetaSize/4)
    std::optional<at::Tensor> &num_splits                 // batch_size + 1
);

// Below are for Sparse indexer attn interfaces (similar as DeepGemm)

#ifdef DEEPKLOX_ENABLED_KERNELS_MQA_LOGITS
at::Tensor fp8_fp4_mqa_logits(
        const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
        const std::tuple<at::Tensor, at::Tensor> &kv,
        const at::Tensor &weights,
        const at::Tensor &cu_seqlen_ks,
        const at::Tensor &cu_seqlen_ke,
        bool clean_logits,
        int64_t max_seqlen_k,
        at::ScalarType logits_dtype);

at::Tensor get_paged_mqa_logits_metadata(
        const at::Tensor &context_lens,
        int64_t block_kv,
        int64_t num_sms,
        const c10::optional<at::Tensor> &indices);

at::Tensor fp8_fp4_paged_mqa_logits(
        const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
        const at::Tensor &kv_cache,
        const at::Tensor &weights,
        const at::Tensor &context_lens,
        const at::Tensor &block_tables,
        const at::Tensor &schedule_metadata,
        int64_t max_model_len,
        bool clean_logits,
        at::ScalarType logits_dtype,
        const c10::optional<at::Tensor> &indices);

at::Tensor fp8_mqa_logits(
        const at::Tensor &q,
        const at::Tensor &kv,
        const at::Tensor &kv_scales,
        const at::Tensor &weights,
        const at::Tensor &cu_seqlen_ks,
        const at::Tensor &cu_seqlen_ke);

at::Tensor fp8_paged_mqa_logits(
        const at::Tensor &q_fp8,
        const at::Tensor &kv_cache_fp8,
        const at::Tensor &weights,
        const at::Tensor &context_lens,
        const at::Tensor &block_tables,
        const c10::optional<at::Tensor> &schedule_metadata,
        int64_t max_model_len);

at::Tensor get_sparse_mqa_logits_metadata(
        const at::Tensor &cu_seqlen_ks,
        const at::Tensor &cu_seqlen_ke,
        int64_t num_kv_tokens,
        const at::Tensor &sparse_kv_block_indices,
        at::ScalarType qk_dtype,
        int64_t sparse_block_kv,
        bool use_unaligned_ks);

at::Tensor fp8_fp4_sparse_mqa_logits(
        const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
        const std::tuple<at::Tensor, at::Tensor> &kv,
        const at::Tensor &weights,
        const at::Tensor &metadata,
        int64_t num_max_sparse_blocks,
        int64_t sparse_block_kv,
        bool use_unaligned_ks);

at::Tensor get_paged_sparse_mqa_logits_metadata(
        const at::Tensor &context_lens,
        const at::Tensor &block_table,
        const at::Tensor &indices,
        int64_t page_kv,
        const at::Tensor &sparse_kv_block_indices,
        at::ScalarType qk_dtype,
        int64_t sparse_block_kv);

at::Tensor fp8_fp4_paged_sparse_mqa_logits(
        const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
        const at::Tensor &fused_kv_cache,
        const at::Tensor &weights,
        const at::Tensor &metadata,
        int64_t num_max_sparse_blocks,
        int64_t sparse_block_kv);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MHC
// MHC (Manifold-Constrained Hyper-Connections) kernels for DeepSeek V4
static std::tuple<at::Tensor, at::Tensor, at::Tensor>
flash_mhc_pre_interface(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps,
    const c10::optional<at::Tensor>& fn_split) {
    return ::mhc_pre(residual, fn, hc_scale, hc_base,
                     rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                     hc_post_mult_value, sinkhorn_repeat,
                     norm_weight, norm_eps, fn_split);
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
flash_mhc_pre_delayed_interface(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& pre_mix,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps) {
    return ::mhc_pre_delayed(residual, fn, hc_scale, hc_base,
                             rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                             hc_post_mult_value, sinkhorn_repeat,
                             pre_mix, norm_weight, norm_eps);
}

static std::tuple<at::Tensor, at::Tensor>
flash_mhc_pre_gemm_interface(
        const at::Tensor& residual,
        const at::Tensor& fn,
        int64_t n_splits,
        const c10::optional<at::Tensor>& c,
        const c10::optional<at::Tensor>& sqrsum,
        const std::string& algo) {
        return ::mhc_pre_gemm(residual, fn, n_splits, c, sqrsum, algo);
}

static at::Tensor
flash_mhc_post_interface(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix) {
    return ::mhc_post(x, residual, post_layer_mix, comb_res_mix);
}

static void
flash_hc_head_fused_interface(
    const at::Tensor& hs_flat,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    at::Tensor& out,
    double rms_eps,
    double hc_eps) {
    ::hc_head_fused(hs_flat, fn, hc_scale, hc_base, out, rms_eps, hc_eps);
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
flash_mhc_fused_post_pre_interface(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps,
    const c10::optional<at::Tensor>& fn_split) {
    return ::mhc_fused_post_pre(x, residual, post_layer_mix, comb_res_mix,
                                fn, hc_scale, hc_base,
                                rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                                hc_post_mult_value, sinkhorn_repeat,
                                norm_weight, norm_eps, fn_split);
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
flash_mhc_fused_post_pre_delayed_interface(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& pre_mix,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps) {
    return ::mhc_fused_post_pre_delayed(x, residual, post_layer_mix, comb_res_mix,
                                        fn, hc_scale, hc_base,
                                        rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                                        hc_post_mult_value, sinkhorn_repeat,
                                        pre_mix, norm_weight, norm_eps);
}
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_IHC
// iHC (identity Hyper-Connections) kernels for Hy4
static std::tuple<at::Tensor, at::Tensor>
flash_ihc_pre_interface(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps,
    double magnitude,
    const c10::optional<at::Tensor>& rms_weight,
    double post_rms_eps) {
    return ::ihc_pre(x, w, hc_scale, hc_base,
                     rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps);
}

static at::Tensor
flash_ihc_post_interface(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& H_post) {
    return ::ihc_post(x, residual, H_post);
}

static at::Tensor
flash_ihc_head_interface(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps) {
    return ::ihc_head(x, w, hc_scale, hc_base, rms_eps, hc_eps);
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor>
flash_ihc_fused_post_pre_interface(
    const at::Tensor& xa,
    const at::Tensor& residual,
    const at::Tensor& H_post_in,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps,
    double magnitude,
    const c10::optional<at::Tensor>& rms_weight,
    double post_rms_eps) {
    return ::ihc_fused_post_pre(xa, residual, H_post_in, w, hc_scale, hc_base,
                                rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps);
}
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KPOOL
// kpool (key-pooling) sparse-indexer kernels for GLM-5.3-Flash.
static std::tuple<at::Tensor, at::Tensor>
flash_kpool_fwht_quant_fp8_interface(const at::Tensor& q) {
    return ::kpool_fwht_quant_fp8(q);
}

static std::tuple<at::Tensor, at::Tensor>
flash_kpool_compress_and_write_cache_interface(
    const at::Tensor& kv_cache,
    const at::Tensor& slot_k,
    const at::Tensor& slot_score,
    const at::Tensor& ape,
    const at::Tensor& loc,
    int64_t pool_size,
    const c10::optional<at::Tensor>& write_mask,
    bool round_scale,
    bool return_compressed,
    bool write_cache) {
    return ::kpool_compress_and_write_cache(
        kv_cache, slot_k, slot_score, ape, loc, pool_size,
        write_mask, round_scale, return_compressed, write_cache);
}

static void
flash_kpool_compress_prefill_and_write_cache_interface(
    const at::Tensor& kv_cache,
    const at::Tensor& key,
    const at::Tensor& gate_score,
    const at::Tensor& ape,
    const at::Tensor& slot_mapping,
    int64_t pool_size,
    bool round_scale) {
    ::kpool_compress_prefill_and_write_cache(
        kv_cache, key, gate_score, ape, slot_mapping, pool_size, round_scale);
}

static void
flash_kpool_seed_tail_cache_interface(
    const at::Tensor& tail_kv_cache,
    const at::Tensor& key,
    const at::Tensor& gate_score,
    const at::Tensor& tslot,
    int64_t kpool) {
    ::kpool_seed_tail_cache(tail_kv_cache, key, gate_score, tslot, kpool);
}

static void
flash_kpool_decode_update_interface(
    const at::Tensor& kv_cache,
    const at::Tensor& tail_kv_cache,
    const at::Tensor& tail_slot_mapping,
    const at::Tensor& key,
    const at::Tensor& slot_score,
    const at::Tensor& ape,
    const at::Tensor& slot_mapping,
    const at::Tensor& positions,
    int64_t pool_size,
    bool round_scale) {
    ::kpool_decode_update_and_write_cache(
        kv_cache, tail_kv_cache, tail_slot_mapping, key, slot_score, ape,
        slot_mapping, positions, pool_size, round_scale);
}

static at::Tensor
flash_kpool_expand_pools_and_append_tail_interface(
    const at::Tensor& pool_ids,
    const at::Tensor& seq_lens,
    int64_t pool_size) {
    return ::kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size);
}
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GATED_MLA_GEMM
at::Tensor gated_mla_gemm(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& atten_out);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ROUTER_GEMM
at::Tensor router_gemm_bf16x2(
    at::Tensor A,
    at::Tensor B_high,
    at::Tensor B_low,
    double scale);
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_MOE)
void moe_softmax_topk(
        torch::Tensor& topk_weights,
        torch::Tensor& topk_indices,
        torch::Tensor& gating_output,
        int SoftmaxFunc,
        const bool renormalize,
        const c10::optional<at::Tensor>& bias);

void megamoe_decode(const torch::Tensor &x, const torch::Tensor &logits,
                    const torch::Tensor &w13, const torch::Tensor &w13_scale,
                    const torch::Tensor &w2, const torch::Tensor &w2_scale,
                    torch::Tensor &out, torch::Tensor &act, torch::Tensor &y,
                    torch::Tensor &sync, bool renormalize,
                    double routed_scaling_factor, int64_t workers,
                    const std::optional<at::Tensor> &router_w,
                    const std::optional<at::Tensor> &shared_w13,
                    const std::optional<at::Tensor> &shared_w2,
                    const std::optional<at::Tensor> &shared_gate,
                    const std::optional<at::Tensor> &topk_ids,
                    const std::optional<at::Tensor> &topk_weights,
                    const std::optional<at::Tensor> &x_scale,
                    const std::optional<double> &swiglu_limit,
                    const std::optional<at::Tensor> &shared_w13_scale,
                    const std::optional<at::Tensor> &shared_w2_scale,
                    const std::optional<at::Tensor> &router_bias,
                    int64_t expert_start,
                    const std::optional<at::Tensor> &router_x,
                    int64_t shared_mod, int64_t shared_rem,
                    const std::optional<at::Tensor> &shared_expert,
                    int64_t router_scoring, bool clamp_shared,
                    const std::optional<at::Tensor> &is_padding,
                    const std::optional<at::Tensor> &bias13,
                    const std::optional<at::Tensor> &bias2, bool is_per_expert);

std::vector<std::tuple<std::string, int64_t, int64_t, int64_t, int64_t>>
megamoe_kernel_check();
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_ACTIVATION)
void scale_dynamic_quant_forward(
        const at::Tensor& input,
        const at::Tensor& smooth_scale,
        at::Tensor& out,
        at::Tensor& per_token_scale);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
void moe_scatter_dynamic_quant(
        const torch::Tensor& selected_experts,
        const torch::Tensor& moe_weights,
        torch::Tensor& token_to_scatter_offset,
        torch::Tensor& experts_token_count,
        torch::Tensor& experts_token_start,
        const torch::Tensor& hidden_states,
        const torch::Tensor& experts_smooth_scale,
        torch::Tensor& scatter_tokens,
        torch::Tensor& scatter_per_token_scale,
        torch::Tensor& scatter_tokens_offset,
        torch::Tensor& compact_slot_workspace,
        torch::Tensor& compact_counter_workspace,
        int64_t shared_experts_num);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
int64_t moe_permute_workspace_size(int64_t max_routes, int64_t num_local_experts);
void moe_permute(
        const at::Tensor& hidden_states,
        const at::Tensor& topk_ids,
        const c10::optional<at::Tensor>& expert_map,
        const c10::optional<at::Tensor>& a_scale,
        int64_t num_experts,
        int64_t num_local_experts,
        at::Tensor& permuted_hidden_states,
        const c10::optional<at::Tensor>& permuted_a_scale,
        at::Tensor& m_counts,
        at::Tensor& inv_permuted_idx,
        at::Tensor& permuted_idx,
        at::Tensor& workspace,
        const c10::optional<at::Tensor>& expert_scale_desc);
void moe_a_scale_desc(
        const at::Tensor& m_counts,
        int64_t total_rows,
        int64_t scale_k,
        int64_t scale_bytes,
        at::Tensor& expert_scale_desc);
void moe_pack_a_scales(
        const at::Tensor& a_scale,
        const at::Tensor& m_counts,
        at::Tensor& out,
        at::Tensor& expert_scale_desc);
void moe_unpermute(
        const at::Tensor& permuted_hidden_states,
        const at::Tensor& topk_weights,
        const at::Tensor& inv_permuted_idx,
        at::Tensor& output,
        bool accumulate);
#endif  // DEEPKLOX_ENABLED_KERNELS_MOE

} // namespace FLASH_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
        m.doc() = "Kernel Library";
        // Architecture probes for the Python interfaces, in every build. They are
        // the same helpers the C++ dispatch calls, so a Python-side backend check
        // cannot disagree with where the call actually goes.
        m.def("is_xe3p",
              [](at::DeviceIndex device_index) -> bool { return is_xe3p_arch(device_index); },
              pybind11::arg("device_index") = -1,
              "True if the current (or given) device is an Xe3P/CRI part");
#ifdef DEEPKLOX_ENABLED_KERNELS_NORM
          m.def("grouped_gemma_rmsnorm", &grouped_gemma_rmsnorm,
                "Grouped Gemma RMSNorm");
          m.def("add_rms_norm_dynamic_quant_forward",
                  &FLASH_NAMESPACE::add_rms_norm_dynamic_quant_forward);
          m.def("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
                  &fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
                  pybind11::arg("q_in"), pybind11::arg("kv"),
                  pybind11::arg("k_cache"), pybind11::arg("slot_mapping"),
                  pybind11::arg("position_ids"),
                  pybind11::arg("cos_sin_cache"),
                  pybind11::arg("q_head_padded"), pybind11::arg("eps"),
                  pybind11::arg("cache_block_size"),
                  pybind11::arg("apply_q_norm") = true,
                  pybind11::arg("kv_mxfp8") = false,
                  pybind11::arg("apply_q_rope") = true,
                  pybind11::arg("is_q_interleaved") = false);
          m.def("fused_add_layer_norm_quant",
                  &FLASH_NAMESPACE::fused_add_layer_norm_quant,
                  pybind11::arg("x"), pybind11::arg("y"),
                  pybind11::arg("gate"), pybind11::arg("weight"),
                  pybind11::arg("bias"), pybind11::arg("eps") = 1e-6);
          m.def("add_rms_norm_mxfp4_quant",
                  &FLASH_NAMESPACE::add_rms_norm_mxfp4_quant,
                  pybind11::arg("x"), pybind11::arg("residual"),
                  pybind11::arg("weight"), pybind11::arg("eps"),
                  pybind11::arg("return_normed") = false);
          m.def("fused_norm_rope_quant",
                  &FLASH_NAMESPACE::fused_norm_rope_quant,
                  pybind11::arg("qkv"), pybind11::arg("q_weight"),
                  pybind11::arg("k_weight"), pybind11::arg("cos_sin"),
                  pybind11::arg("epsilon"),
                  pybind11::arg("positions") = c10::nullopt,
                  pybind11::arg("ring_precision") = "mxfp4",
                  pybind11::arg("smooth_v") = false,
                  pybind11::arg("qk_rotation") = "none",
                  pybind11::arg("rotation_seed") = 42,
                  pybind11::arg("valid_kv_len") = c10::nullopt);
          m.def("head_rms_norm_forward", &FLASH_NAMESPACE::head_rms_norm_forward);
          m.def("head_rms_norm_dynamic_quant_forward",
                  &FLASH_NAMESPACE::head_rms_norm_dynamic_quant_forward,
                  pybind11::arg("token_data"), pybind11::arg("norm_weight"),
                  pybind11::arg("smooth_scale"), pybind11::arg("eps"),
                  pybind11::arg("out_dtype") = at::ScalarType::Char);
          m.def("qk_rms_norm_forward", &FLASH_NAMESPACE::qk_rms_norm_forward);
#endif
#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) || defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL) || defined(DEEPKLOX_ENABLED_KERNELS_MLA_DECODE)
        m.def("fwd",
              [](at::Tensor q,
                 at::Tensor k,
                 at::Tensor v,
                 std::optional<at::Tensor> k_new_,
                 std::optional<at::Tensor> v_new_,
                 std::optional<at::Tensor> q_v_,
                 std::optional<at::Tensor> out_,
                 std::optional<at::Tensor> cu_seqlens_q_,
                 std::optional<at::Tensor> cu_seqlens_k_,
                 std::optional<at::Tensor> cu_seqlens_k_new_,
                 std::optional<at::Tensor> seqused_q_,
                 std::optional<at::Tensor> seqused_k_,
                 std::optional<int64_t> max_seqlen_q_,
                 std::optional<int64_t> max_seqlen_k_,
                 std::optional<at::Tensor> page_table_,
                 std::optional<at::Tensor> kv_batch_idx_,
                 std::optional<at::Tensor> leftpad_k_,
                 std::optional<at::Tensor> rotary_cos_,
                 std::optional<at::Tensor> rotary_sin_,
                 std::optional<at::Tensor> seqlens_rotary_,
                 std::optional<at::Tensor> q_descale_,
                 std::optional<at::Tensor> k_descale_,
                 std::optional<at::Tensor> v_descale_,
                 std::optional<double> softmax_scale_,
                 std::optional<at::Tensor> softmax_sink_,
                 bool is_causal,
                 int64_t window_size_left,
                 int64_t window_size_right,
                 int64_t attention_chunk,
                 double softcap,
                 bool is_rotary_interleaved,
                 std::optional<at::Tensor> scheduler_metadata_,
                 int64_t num_splits,
                 std::optional<bool> pack_gqa_,
                 int64_t sm_margin,
                 bool fast_exp) {
                return FLASH_NAMESPACE::fwd_fa3(
                    std::move(q),
                    std::move(k),
                    std::move(v),
                    k_new_,
                    v_new_,
                    q_v_,
                    out_,
                    cu_seqlens_q_,
                    cu_seqlens_k_,
                    cu_seqlens_k_new_,
                    seqused_q_,
                    seqused_k_,
                    max_seqlen_q_,
                    max_seqlen_k_,
                    page_table_,
                    kv_batch_idx_,
                    leftpad_k_,
                    rotary_cos_,
                    rotary_sin_,
                    seqlens_rotary_,
                    q_descale_,
                    k_descale_,
                    v_descale_,
                    softmax_scale_,
                    softmax_sink_,
                    is_causal,
                    window_size_left,
                    window_size_right,
                    attention_chunk,
                    softcap,
                    is_rotary_interleaved,
                    scheduler_metadata_,
                    num_splits,
                    pack_gqa_,
                    sm_margin,
                    fast_exp);
              },
              py::arg("q"),
              py::arg("k"),
              py::arg("v"),
              py::arg("k_new_"),
              py::arg("v_new_"),
              py::arg("q_v_"),
              py::arg("out_"),
              py::arg("cu_seqlens_q_"),
              py::arg("cu_seqlens_k_"),
              py::arg("cu_seqlens_k_new_"),
              py::arg("seqused_q_"),
              py::arg("seqused_k_"),
              py::arg("max_seqlen_q_"),
              py::arg("max_seqlen_k_"),
              py::arg("page_table_"),
              py::arg("kv_batch_idx_"),
              py::arg("leftpad_k_"),
              py::arg("rotary_cos_"),
              py::arg("rotary_sin_"),
              py::arg("seqlens_rotary_"),
              py::arg("q_descale_"),
              py::arg("k_descale_"),
              py::arg("v_descale_"),
              py::arg("softmax_scale_"),
              py::arg("softmax_sink_"),
              py::arg("is_causal"),
              py::arg("window_size_left"),
              py::arg("window_size_right"),
              py::arg("attention_chunk"),
              py::arg("softcap"),
              py::arg("is_rotary_interleaved"),
              py::arg("scheduler_metadata_"),
              py::arg("num_splits"),
              py::arg("pack_gqa_"),
              py::arg("sm_margin"),
              py::arg("fast_exp") = false);
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL
        m.def("sparse_prefill_fwd", &FLASH_NAMESPACE::flash_mla_sparse_attn_prefill_interface, "Sparse attention prefill interface",
              py::arg("q"), py::arg("kv"), py::arg("indices"), py::arg("sm_scale"), py::arg("d_v"),
              py::arg("attn_sink") = py::none(), py::arg("topk_length") = py::none(), py::arg("out") = py::none(),
              py::arg("return_softmax_lse") = false,
              py::arg("extra_kv") = py::none(), py::arg("extra_indices") = py::none(), py::arg("extra_topk_length") = py::none(),
              py::arg("lse") = py::none());
        m.def("mla_window_prefill_fwd",
              &FLASH_NAMESPACE::flash_mla_window_prefill_interface,
              "Sliding-window MLA prefill over a paged fp8_ds_mla cache");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE
        m.def("sparse_decode_fwd", &FLASH_NAMESPACE::flash_mla_sparse_attn_decode_interface, "Sparse attention decode interface",
              py::arg("q"), py::arg("kv"), py::arg("indices"), py::arg("topk_length"),
              py::arg("attn_sink"), py::arg("out"), py::arg("tile_scheduler_metadata"),
              py::arg("scheduler_num_splits"), py::arg("num_splits"),
              py::arg("extra_kv"), py::arg("extra_indices"), py::arg("extra_topk_length"),
              py::arg("head_dim_v"), py::arg("softmax_scale"), py::arg("return_softmax_lse"),
              py::arg("lse") = py::none());
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_MQA_LOGITS
        m.def("fp8_fp4_mqa_logits", &FLASH_NAMESPACE::fp8_fp4_mqa_logits, "FP8/FP4 MQA logits");
        m.def("get_paged_mqa_logits_metadata", &FLASH_NAMESPACE::get_paged_mqa_logits_metadata, "Paged MQA logits metadata (stage-1 placeholder)");
        m.def("fp8_fp4_paged_mqa_logits", &FLASH_NAMESPACE::fp8_fp4_paged_mqa_logits, "FP8/FP4 paged MQA logits");
        m.def("fp8_mqa_logits", &FLASH_NAMESPACE::fp8_mqa_logits, "FP8 MQA logits");
        m.def("fp8_paged_mqa_logits", &FLASH_NAMESPACE::fp8_paged_mqa_logits, "FP8 paged MQA logits");
        m.def("get_sparse_mqa_logits_metadata", &FLASH_NAMESPACE::get_sparse_mqa_logits_metadata, "Sparse MQA logits metadata");
        m.def("fp8_fp4_sparse_mqa_logits", &FLASH_NAMESPACE::fp8_fp4_sparse_mqa_logits, "MXFP8/MXFP4 sparse MQA logits");
        m.def("get_paged_sparse_mqa_logits_metadata", &FLASH_NAMESPACE::get_paged_sparse_mqa_logits_metadata, "Paged sparse MQA logits metadata");
        m.def("fp8_fp4_paged_sparse_mqa_logits", &FLASH_NAMESPACE::fp8_fp4_paged_sparse_mqa_logits, "MXFP8/MXFP4 paged sparse MQA logits");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_MHC
        m.def("mhc_pre", &FLASH_NAMESPACE::flash_mhc_pre_interface,
              "MHC pre-processing kernel");
        m.def("mhc_pre_delayed", &FLASH_NAMESPACE::flash_mhc_pre_delayed_interface,
              "MHC pre-processing kernel for delayed mHC (DeepSeek V4.1)");
        m.def("mhc_pre_gemm", &FLASH_NAMESPACE::flash_mhc_pre_gemm_interface,
                  "MHC pre GEMM and sqrsum kernel");
        m.def("mhc_post", &FLASH_NAMESPACE::flash_mhc_post_interface, "MHC post-processing kernel");
        m.def("hc_head_fused", &FLASH_NAMESPACE::flash_hc_head_fused_interface, "HC head fused kernel");
        m.def("mhc_prepare_fn", &::mhc_prepare_fn,
              "Split fn into the BF16 hi/lo operand for mhc_pre fn_split");
        m.def("mhc_fused_post_pre",
              &FLASH_NAMESPACE::flash_mhc_fused_post_pre_interface,
              "MHC fused post+pre kernel");
        m.def("mhc_fused_post_pre_delayed",
              &FLASH_NAMESPACE::flash_mhc_fused_post_pre_delayed_interface,
              "MHC fused post+pre kernel for delayed mHC (DeepSeek V4.1)");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_IHC
        m.def("ihc_pre", &FLASH_NAMESPACE::flash_ihc_pre_interface, "iHC pre-processing kernel");
        m.def("ihc_post", &FLASH_NAMESPACE::flash_ihc_post_interface, "iHC post-processing kernel");
        m.def("ihc_head", &FLASH_NAMESPACE::flash_ihc_head_interface, "iHC head kernel");
        m.def("ihc_fused_post_pre", &FLASH_NAMESPACE::flash_ihc_fused_post_pre_interface, "iHC fused post+pre kernel");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_KDA
        m.def("kda_prefill", &::kda_prefill, "KDA packed prefill",
              py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"),
              py::arg("beta"), py::arg("cu_seqlens"), py::arg("A_log"),
              py::arg("dt_bias"), py::arg("lower_bound"), py::arg("scale"),
              py::arg("initial_state"), py::arg("state_indices"),
              py::arg("use_qk_l2norm"), py::arg("out") = py::none(),
              py::arg("checkpoint_state") = py::none(),
              py::arg("checkpoint_cu_starts") = py::none(),
              py::arg("checkpoint_indices") = py::none(),
              py::arg("checkpoint_every_n_tokens") = 0);
#ifdef DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D
        // The checkpoint arguments are optional, so 14-argument calls from
        // before they existed keep working.
        m.def("kda_prefill_with_conv", &::kda_prefill_with_conv,
              "KDA short conv + prefill over a fused qkv projection",
              py::arg("qkv"), py::arg("g"), py::arg("beta"),
              py::arg("cu_seqlens"), py::arg("A_log"), py::arg("dt_bias"),
              py::arg("conv_weight_tap_major"), py::arg("conv_state"),
              py::arg("has_initial_state"), py::arg("initial_state"),
              py::arg("state_indices"), py::arg("lower_bound"),
              py::arg("v_conv_weight_tap_major"), py::arg("out"),
              py::arg("checkpoint_state") = py::none(),
              py::arg("checkpoint_cu_starts") = py::none(),
              py::arg("checkpoint_indices") = py::none(),
              py::arg("checkpoint_every_n_tokens") = 0);
#endif
        m.def("kda_mask_state_indices", &::kda_mask_state_indices,
              "KDA slot indices bounded to a pool (-1 outside)");
        m.def("kda_flashkda_built", &FLASH_NAMESPACE::flash_kda_built,
              "Whether this build contains the FlashKDA kernels");
        m.def("kda_decode", &::kda_decode, "KDA single-token decode");
        m.def("kda_mtp", &::kda_mtp,
              "KDA speculative-decoding (MTP verify) recurrent step");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_HC
        m.def("hc_silu", &hc_silu, "HyperConnection SiLU");
        m.def(
            "hc_gate_mix",
            &hc_gate_mix,
            "HyperConnection gate mix");
        m.def(
            "hc_combine",
            &hc_combine,
            "HyperConnection combine");
        m.def(
            "hc_combine_norm",
            &hc_combine_norm,
            "HyperConnection combine and grouped norm");
        m.def(
            "hc_up_gate_mix",
            &hc_up_gate_mix,
            "HyperConnection up projection, sigmoid gate and stream mix");
        m.def("hc_combine_down", &hc_combine_down,
              "HyperConnection prefill combine, rstd and per-stream down GEMM");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_PLE
        m.def(
            "ple_gate",
            &ple_gate,
            "PLE gate");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_QSA
        m.def("qsa_prepare_xpu", &FLASH_NAMESPACE::qsa_prepare_xpu,
              "Fused Qwen3.8 QSA prepare kernel");
        m.def("qsa_mqa_paged_fp8", &FLASH_NAMESPACE::qsa_mqa_paged_fp8,
              "Xe3P QSA indexer scoring over a paged FP8 cache",
              pybind11::arg("q"), pybind11::arg("k_cache"),
              pybind11::arg("page_table"),
              pybind11::arg("query_start_loc"),
              pybind11::arg("visible_blocks"),
              pybind11::arg("max_query_len"),
              pybind11::arg("num_columns") = std::nullopt,
              pybind11::arg("score_scale") = std::nullopt);
        m.def("qsa_sparse_paged_attention",
              &FLASH_NAMESPACE::qsa_sparse_paged_attention,
              "QSA sparse paged attention, Xe3P only (prefill bf16 / prefill "
              "fp8 / split-KV decode + merge)",
              py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
              py::arg("logical_indices"), py::arg("block_table"),
              py::arg("token_to_req"), py::arg("sm_scale") = std::nullopt,
              py::arg("out") = std::nullopt, py::arg("k_scale") = std::nullopt,
              py::arg("v_scale") = std::nullopt,
              py::arg("q_scale") = std::nullopt,
              py::arg("output_gate") = std::nullopt,
              py::arg("round_before_gate") = false);
        // Marks builds whose qsa_sparse_paged_attention takes
        // round_before_gate.
        m.attr("qsa_sparse_paged_attention_rounds_before_gate") = true;
        m.def("qsa_sparse_paged_attention_blocks",
              &FLASH_NAMESPACE::qsa_sparse_paged_attention_blocks,
              "QSA sparse paged attention over selected compression blocks, "
              "expanded in the index read (Xe3P only)",
              py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
              py::arg("selected_blocks"), py::arg("query_positions"),
              py::arg("seq_lens"), py::arg("slot_mapping"),
              py::arg("compress_ratio"), py::arg("block_table"),
              py::arg("token_to_req"), py::arg("sm_scale") = std::nullopt,
              py::arg("out") = std::nullopt, py::arg("k_scale") = std::nullopt,
              py::arg("v_scale") = std::nullopt,
              py::arg("output_gate") = std::nullopt,
              py::arg("round_before_gate") = false,
              py::arg("blocks_ascending") = false);
        m.def("qsa_mqa_paged", &FLASH_NAMESPACE::qsa_mqa_paged,
              "QSA indexer scoring over a paged compressed-key cache",
              py::arg("q"), py::arg("k_cache"), py::arg("page_table"),
              py::arg("token_to_req"), py::arg("visible_blocks"),
              py::arg("num_columns") = std::nullopt,
              py::arg("score_scale") = std::nullopt);
        // Distinguishes this signature from builds where the kernel derived
        // visible_blocks itself and returned it alongside the logits.
        m.attr("qsa_mqa_paged_takes_visible") = true;
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_KPOOL
        m.def("kpool_fwht_quant_fp8", &FLASH_NAMESPACE::flash_kpool_fwht_quant_fp8_interface, "kpool Hadamard-128 + FP8 quant");
        m.def("kpool_compress_and_write_cache", &FLASH_NAMESPACE::flash_kpool_compress_and_write_cache_interface, "kpool pool compress + cache write");
        m.def("kpool_compress_prefill_and_write_cache", &FLASH_NAMESPACE::flash_kpool_compress_prefill_and_write_cache_interface, "kpool prefill window compress + cache write");
        m.def("kpool_seed_tail_cache", &FLASH_NAMESPACE::flash_kpool_seed_tail_cache_interface, "kpool prefill tail seeding");
        m.def("kpool_decode_update_and_write_cache", &FLASH_NAMESPACE::flash_kpool_decode_update_interface, "kpool batched decode update");
        m.def("kpool_expand_pools_and_append_tail", &FLASH_NAMESPACE::flash_kpool_expand_pools_and_append_tail_interface, "kpool index expansion + tail append");
#endif
#if defined(DEEPKLOX_ENABLED_KERNELS_MOE_GEMM) && defined(XPU_ENABLED_XE3P)
        // mid_tiling / memory_config are deepklox.moe_probe.MidTiling / MemoryConfig int
        // values, not the runner's own deepklox::moe::MoeOptions: moe_gemm
        // (grouped_gemm_xe3.cpp) is the one place that maps them onto it, so no internal
        // probing knob is exposed to Python.
        m.def("moe_gemm", &FLASH_NAMESPACE::moe_gemm, "MoE GEMM", py::arg("A"), py::arg("B"),
              py::arg("a_scale"), py::arg("b_scale"), py::arg("bias"), py::arg("output"),
              py::arg("m_counts"), py::arg("N"), py::arg("K"), py::arg("num_experts"),
              py::arg("uniform_m"), py::arg("mid_tiling"), py::arg("memory_config"),
              py::arg("activation") = 0, py::arg("num_tokens") = -1, py::arg("decode") = -1,
              py::arg("out_scale") = py::none(), py::arg("out_scale_desc") = py::none(),
              py::arg("out_scale_rule") = 0);
        // The kernel's own device B prepack (deepklox::moe::prepack_b,
        // introduced as sycl-tla #1405), used by
        // deepklox.prepack_moe_weights_xe3 for XPU weights.
        m.def("moe_prepack_b", &FLASH_NAMESPACE::moe_prepack_b,
              "Xe3 MoE GEMM: pack expert weights [E, N, K] into the kernel's B image",
              py::arg("b"), py::arg("e4m3_activations") = false,
              py::arg("int8_activations") = false, py::arg("gate_up") = false);
        m.def("_moe_memory_config", &FLASH_NAMESPACE::moe_xe3::moe_memory_config,
              "Test hook: the memory configuration (moe_probe.MemoryConfig) moe_gemm detected for a device",
              py::arg("device_index"));
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_GATED_MLA_GEMM
        m.def("gated_mla_gemm", &FLASH_NAMESPACE::gated_mla_gemm, "Gated MLA GEMM (y = atten_out * sigmoid(x @ weight^T))");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_ROUTER_GEMM
        m.def("router_gemm_bf16x2", &FLASH_NAMESPACE::router_gemm_bf16x2,
              "FP32-precision GEMM emulated with BF16 high/low weight split");
#endif
#if defined(DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D)
        m.def("causal_conv1d_prepare_weight",
              &FLASH_NAMESPACE::causal_conv1d_prepare_weight,
              "Causal conv1d weight [dim, W] -> tap-major [W, dim] bf16 (Xe3P/CRI)",
              pybind11::arg("weight"), pybind11::arg("weight_tap_major"));
        m.def("causal_conv1d_varlen_fwd",
              &FLASH_NAMESPACE::causal_conv1d_varlen_fwd,
              "Varlen causal conv1d + SiLU over segmented token-major input (Xe3P/CRI)",
              pybind11::arg("x"), pybind11::arg("out"), pybind11::arg("weight_tap_major"),
              pybind11::arg("bias"), pybind11::arg("conv_states"),
              pybind11::arg("query_start_loc"), pybind11::arg("cache_indices"),
              pybind11::arg("has_initial_state"), pybind11::arg("num_tokens"),
              pybind11::arg("silu"), pybind11::arg("pad_slot_id"));
        m.def("causal_conv1d_varlen_update",
              &FLASH_NAMESPACE::causal_conv1d_varlen_update,
              "Single-token causal conv1d + SiLU decode step, state rolled in place (Xe3P/CRI)",
              pybind11::arg("x"), pybind11::arg("out"), pybind11::arg("weight_tap_major"),
              pybind11::arg("bias"), pybind11::arg("conv_state"),
              pybind11::arg("conv_state_indices"), pybind11::arg("silu"),
              pybind11::arg("pad_slot_id"));
#endif
#if defined(DEEPKLOX_ENABLED_KERNELS_CONV3D)
        m.def("conv3d_cl_fwd", &FLASH_NAMESPACE::conv3d_cl_fwd,
              "BF16 conv3d, channels-last, stride 1, spatial padding 0 or 1, 3x3 spatial, kd 1 or 3 (Xe3P/CRI)",
              pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"), pybind11::arg("out"),
              pybind11::arg("kd"), pybind11::arg("padding"), pybind11::arg("x_prev"), pybind11::arg("zero_frames"),
              pybind11::arg("residual"));
        m.def("conv3d_cf_fwd", &FLASH_NAMESPACE::conv3d_cf_fwd,
              "BF16 conv3d, channels-first, stride 1, spatial padding 0 or 1, 3x3 spatial, kd 1 or 3 (Xe3P/CRI)",
              pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"), pybind11::arg("out"),
              pybind11::arg("kd"), pybind11::arg("padding"), pybind11::arg("x_prev"), pybind11::arg("zero_frames"));
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_ACTIVATION
        m.def("swiglu_dynamic_quant", &FLASH_NAMESPACE::swiglu_dynamic_quant,
              "Fused SwiGLU + smooth scale + per-token dynamic quantization",
              pybind11::arg("tokens"), pybind11::arg("smooth_scale"),
              pybind11::arg("expert_ids"), pybind11::arg("quant_tokens"),
              pybind11::arg("per_token_scale"),
              pybind11::arg("expert_scale_desc") = pybind11::none(),
              pybind11::arg("group_size") = 0);
        m.def("scale_dynamic_quant_forward",
              &FLASH_NAMESPACE::scale_dynamic_quant_forward,
              "Scale dynamic quantization (Xe3P/CRI)");
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
        m.def("moe_scatter_dynamic_quant",
              &FLASH_NAMESPACE::moe_scatter_dynamic_quant,
              "MoE scatter dynamic quantization");
        m.def("moe_permute", &FLASH_NAMESPACE::moe_permute,
              "Group routed tokens by expert for moe_gemm (Xe3P)");
        m.def("moe_unpermute", &FLASH_NAMESPACE::moe_unpermute,
              "Restore token order with fused top-K weighting and reduction (Xe3P)");
        m.def("moe_a_scale_desc", &FLASH_NAMESPACE::moe_a_scale_desc,
              "Per-expert row and padded A-scale block starts for moe_gemm (Xe3P)");
        m.def("moe_pack_a_scales", &FLASH_NAMESPACE::moe_pack_a_scales,
              "Pack expert-grouped A scales into moe_gemm's padded surface on the device (Xe3P)");
        m.def("moe_permute_workspace_size", &FLASH_NAMESPACE::moe_permute_workspace_size,
              "int32 elements of moe_permute workspace for (max_routes, num_local_experts)");
        m.def("moe_softmax_topk", &FLASH_NAMESPACE::moe_softmax_topk,
              "Fused MoE softmax and top-k selection (Xe3P/CRI)");
        m.def("megamoe_decode", &FLASH_NAMESPACE::megamoe_decode,
              "MegaMOE: MoE block decode (router, top-k, routed and shared "
              "experts) in one kernel (Xe3P/CRI)",
              pybind11::arg("x"), pybind11::arg("logits"), pybind11::arg("w13"),
              pybind11::arg("w13_scale"), pybind11::arg("w2"),
              pybind11::arg("w2_scale"), pybind11::arg("out"),
              pybind11::arg("act"), pybind11::arg("y"), pybind11::arg("sync"),
              pybind11::arg("renormalize"),
              pybind11::arg("routed_scaling_factor"), pybind11::arg("workers"),
              pybind11::arg("router_w") = pybind11::none(),
              pybind11::arg("shared_w13") = pybind11::none(),
              pybind11::arg("shared_w2") = pybind11::none(),
              pybind11::arg("shared_gate") = pybind11::none(),
              pybind11::arg("topk_ids") = pybind11::none(),
              pybind11::arg("topk_weights") = pybind11::none(),
              pybind11::arg("x_scale") = pybind11::none(),
              pybind11::arg("swiglu_limit") = pybind11::none(),
              pybind11::arg("shared_w13_scale") = pybind11::none(),
              pybind11::arg("shared_w2_scale") = pybind11::none(),
              pybind11::arg("router_bias") = pybind11::none(),
              pybind11::arg("expert_start") = 0,
              pybind11::arg("router_x") = pybind11::none(),
              pybind11::arg("shared_mod") = 0, pybind11::arg("shared_rem") = 0,
              pybind11::arg("shared_expert") = pybind11::none(),
              pybind11::arg("router_scoring") = -1,
              pybind11::arg("clamp_shared") = true,
              pybind11::arg("is_padding") = pybind11::none(),
              pybind11::arg("bias13") = pybind11::none(),
              pybind11::arg("bias2") = pybind11::none(),
              pybind11::arg("is_per_expert") = false);
        // The former name, kept for callers that have not moved yet.
        m.attr("megamoe_decode_mxfp4") = m.attr("megamoe_decode");
        m.def("megamoe_kernel_check", &FLASH_NAMESPACE::megamoe_kernel_check,
              "MegaMOE: (name, spill bytes, largest work-group, work-group size, fixed GRF) of every kernel instance");
#endif  // DEEPKLOX_ENABLED_KERNELS_MOE
#if defined(DEEPKLOX_ENABLED_BSA_Q64)
        m.def("bsa64_attn", &FLASH_NAMESPACE::bsa64_attn_fwd,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("nhd") = false,
              pybind11::arg("sparsity") = 0.0,
              pybind11::arg("head_chunk_size") = 0,
              pybind11::arg("optimize_runs") = false,
              pybind11::arg("route_optimized") = true,
              pybind11::arg("validate_metadata") = true,
              pybind11::arg("route_block_size") = 64,
              "BSA64 attempt-37 Q64-token block-sparse FP8 E4M3 FMHA forward (CRI), fed by the hybrid "
              "block router. sparsity is the fraction of 64-token K route "
              "blocks to drop, in [0,1). optimize_runs encodes CPU two-run "
              "metadata; route_optimized selects the radix router over the "
              "ATen top-k fallback; validate_metadata checks router output.");
        m.def("bsa64_attn_scaled", &FLASH_NAMESPACE::bsa64_attn_fwd_scaled,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("nhd"),
              pybind11::arg("sparsity"), pybind11::arg("exp_q"),
              pybind11::arg("exp_k"), pybind11::arg("exp_v"),
              pybind11::arg("head_chunk_size") = 0,
              pybind11::arg("optimize_runs") = false,
              pybind11::arg("route_optimized") = true,
              pybind11::arg("validate_metadata") = true,
              pybind11::arg("route_block_size") = 64,
              "Internal BSA64 forward with caller-supplied shared FP8 scale exponents.");
        m.def("bsa64_metadata_fwd", &FLASH_NAMESPACE::bsa64_metadata_fwd,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("indices"), pybind11::arg("counts"),
              pybind11::arg("o"), pybind11::arg("nhd") = false,
              pybind11::arg("head_chunk_size") = 0,
              pybind11::arg("route_block_size") = 64,
              "BSA64 forward with caller-supplied per-query-block metadata.");
        m.def("bsa64_routing", &FLASH_NAMESPACE::bsa64_routing,
              pybind11::arg("q"), pybind11::arg("k"),
              pybind11::arg("nhd") = false, pybind11::arg("sparsity") = 0.0,
              pybind11::arg("route_optimized") = true,
              pybind11::arg("route_block_size") = 64,
              "BSA router only: returns [counts, indices] int32 metadata (debug/tests)");
        m.def("bsa64_prepare", &FLASH_NAMESPACE::bsa64_prepare,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("nhd") = false,
              pybind11::arg("sparsity") = 0.0,
              pybind11::arg("route_optimized") = true,
              pybind11::arg("route_block_size") = 64,
              "Prepare packed uint8 E4M3 Q/K/V, counts, indices, and scalar descales.");
        m.def("bsa64_attn_prepared", &FLASH_NAMESPACE::bsa64_attn_prepared,
              pybind11::arg("q_quant"), pybind11::arg("k_quant"),
              pybind11::arg("v_quant"), pybind11::arg("counts"),
              pybind11::arg("indices"), pybind11::arg("o"),
              pybind11::arg("nhd"), pybind11::arg("seq_len_kv"),
              pybind11::arg("scale_q"), pybind11::arg("scale_k"),
              pybind11::arg("scale_v"),
              pybind11::arg("route_block_size") = 64,
              "Run BSA64 on caller-prepared operands and sparse metadata.");
        m.def("bsa64_prepare_sage_qrow_k16",
              &FLASH_NAMESPACE::bsa64_prepare_sage_qrow_k16,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("nhd") = false,
              pybind11::arg("compute_block_size") = 64,
              pybind11::arg("tile_dest") = pybind11::none(),
              "Quantize BF16 HND/NHD Q/K/V to the Sage Q-row/centered-K16/V-channel representation.");
        m.def("bsa64_encode_runs", &FLASH_NAMESPACE::bsa64_encode_runs,
              pybind11::arg("counts"), pybind11::arg("indices"),
              "Encode sparse rows as compact runs for the FP8 BSA traversal.");
        m.def("bsa64_short_tiles_remap",
              &FLASH_NAMESPACE::bsa64_short_tiles_remap,
              pybind11::arg("counts"), pybind11::arg("indices"),
              pybind11::arg("inverse"), pybind11::arg("full_tiles"),
              "Remap FP8 BSA index rows for short-tiles-last K/V order.");
        m.def("bsa64_short_tiles_last",
              &FLASH_NAMESPACE::bsa64_short_tiles_last,
              pybind11::arg("seq_len_qo"), pybind11::arg("seq_len_kv"),
              pybind11::arg("max_blocks"),
              "Whether FP8 BSA sorts block_sizes short tiles last here.");
        m.def("bsa64_attn_prepared_sage",
              &FLASH_NAMESPACE::bsa64_attn_prepared_sage,
              pybind11::arg("q_quant"), pybind11::arg("k_quant"),
              pybind11::arg("v_quant"), pybind11::arg("q_scale"),
              pybind11::arg("k_scale"), pybind11::arg("v_scale"),
              pybind11::arg("counts"), pybind11::arg("indices"),
              pybind11::arg("o"), pybind11::arg("nhd"),
              pybind11::arg("seq_len_kv"),
              pybind11::arg("optimize_runs") = false,
              pybind11::arg("validate_metadata") = false,
              pybind11::arg("route_block_size") = 64,
              pybind11::arg("compute_block_size") = 0,
              pybind11::arg("encoded_runs") = std::nullopt,
              pybind11::arg("tile_valid") = std::nullopt,
              "Run BSA64 with Sage Q-row, centered-K16, and V-channel descales.");
#endif  // DEEPKLOX_ENABLED_BSA_Q64
#if defined(DEEPKLOX_ENABLED_BSA_BF16)
        m.def("bsa_bf16_attn", &FLASH_NAMESPACE::bsa_bf16_attn_fwd,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("nhd") = false,
              pybind11::arg("sparsity") = 0.0,
              pybind11::arg("head_chunk_size") = 0,
              pybind11::arg("validate_metadata") = true,
              pybind11::arg("route_block_size") = 128,
              "BF16-native block-sparse (attempt-37 Q128 family) FMHA forward (CRI), fed by the hybrid "
              "block router. sparsity is the fraction of 128-token K route "
              "blocks to drop, in [0,1). validate_metadata checks the router "
              "output before the kernel walk.");
        m.def("bsa_bf16_metadata_fwd",
              &FLASH_NAMESPACE::bsa_bf16_metadata_fwd,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("indices"), pybind11::arg("counts"),
              pybind11::arg("o"), pybind11::arg("nhd") = false,
              pybind11::arg("head_chunk_size") = 0,
              pybind11::arg("route_block_size") = 128,
              pybind11::arg("tile_valid") = std::nullopt,
              "BF16 BSA forward with caller-supplied per-query-block metadata.");
        m.def("bsa_bf16_routing", &FLASH_NAMESPACE::bsa_bf16_routing,
              pybind11::arg("q"), pybind11::arg("k"),
              pybind11::arg("nhd") = false, pybind11::arg("sparsity") = 0.0,
              pybind11::arg("route_block_size") = 128,
              "BSA router only: returns [counts, indices] int32 metadata (debug/tests)");
#endif  // DEEPKLOX_ENABLED_BSA_BF16
#if defined(DEEPKLOX_ENABLED_SPARGE)
        m.def("sparge_pool_sim", &FLASH_NAMESPACE::sparge_pool_sim,
              pybind11::arg("x"), pybind11::arg("nhd"),
              pybind11::arg("block_size"), pybind11::arg("mean"),
              pybind11::arg("with_sim") = true,
              "Sparge router: per-block mean pooling + block self-similarity");
#endif  // DEEPKLOX_ENABLED_SPARGE
#if defined(DEEPKLOX_ENABLED_BLOCK_SPARSE_FA)
        m.def("mha_xe3_prefill_block_shape",
              &FLASH_NAMESPACE::mha_xe3_prefill_block_shape,
              pybind11::arg("head_dim"), pybind11::arg("is_causal"),
              "XE3 prefill (BLK_Q, BLK_K) work-group tile for block-sparse metadata");
        m.def("mha_xe3_prefill_block_sparse",
              &FLASH_NAMESPACE::mha_xe3_prefill_block_sparse_fwd,
              "XE3 varlen MHA prefill over block-sparse K metadata (CRI)");
#endif  // DEEPKLOX_ENABLED_BLOCK_SPARSE_FA
#ifdef DEEPKLOX_ENABLED_KERNELS_SAGEATTN
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V1)
        m.def("sageattn", &FLASH_NAMESPACE::sageattn_fwd,
              "SageAttention V1 forward (INT8 QK + MXFP8 PV)");
        m.def("sageattn_varlen", &FLASH_NAMESPACE::sageattn_varlen_fwd,
              "SageAttention V1 varlen forward");
        m.def("sageattn_v1_quantize", &FLASH_NAMESPACE::sageattn_v1_quantize,
              "Quantize V1 Q/K to INT8 (per-64-token scales) and V to MXFP8 "
              "(E4M3 + UE8M0 group-32). Returns "
              "{q_data, q_scale, k_data, k_scale, v_data, v_scale} (CRI). "
              "nhd=true reads Q/K/V as [B, S, H, D] in place instead of packed "
              "[B, H, S, D]; the payloads are packed HND either way.",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("smooth_k") = true, pybind11::arg("nhd") = false);
        m.def("sageattn_v1_attend", &FLASH_NAMESPACE::sageattn_v1_attend,
              "SageAttention V1 attention over INT8/MXFP8 operands (CRI)",
              pybind11::arg("q_data"), pybind11::arg("q_scale"),
              pybind11::arg("k_data"), pybind11::arg("k_scale"),
              pybind11::arg("v_data"), pybind11::arg("v_scale"),
              pybind11::arg("o"), pybind11::arg("layout_code"),
              pybind11::arg("is_causal"), pybind11::arg("softmax_scale"),
              pybind11::arg("seq_q"), pybind11::arg("seq_kv"),
              pybind11::arg("lse"));
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V1
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
        m.def("sageattn_v2",
              [](const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                 at::Tensor& o, int layout_code, bool is_causal,
                 float softmax_scale, bool smooth_v, int64_t precision,
                 at::Tensor lse, at::Tensor qk_rotation_signs,
                 at::Tensor qk_rotation_mask, bool bf16_scores) {
                FLASH_NAMESPACE::sageattn_v2_fwd(
                    q, k, v, o, layout_code, is_causal, softmax_scale,
                    smooth_v, precision, lse, qk_rotation_signs,
                    qk_rotation_mask, bf16_scores);
              },
              "SageAttention V2 forward (FP8 / MXFP8, optional V smooth, fused rh128 Q/K rotation). "
              "For rh128, qk_rotation_signs contains 128 float32 +/-1 values. "
              "If supplied, qk_rotation_mask must encode the same signs: bit j of "
              "int32 word w is set iff sign 32*w+j is -1. Mismatched pairs are unsupported.",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("layout_code"),
              pybind11::arg("is_causal"), pybind11::arg("softmax_scale"),
              pybind11::arg("smooth_v"), pybind11::arg("precision"),
              pybind11::arg("lse"), pybind11::arg("qk_rotation_signs"),
              pybind11::arg("qk_rotation_mask") = at::Tensor(),
              pybind11::arg("bf16_scores") = false);
        // kind 3 fuses Q and K into one launch; `partner` carries K.
        m.def("sageattn_mxfp8_quantize",
              [](const at::Tensor& x, int64_t kind, bool nhd, int64_t batch,
                 int64_t heads, int64_t seq_len, int64_t head_dim, bool rotate,
                 const at::Tensor& qk_rotation_signs,
                 const at::Tensor& qk_rotation_mask, bool smooth_v,
                 int64_t pad_to, const std::optional<at::Tensor>& partner,
                 int64_t partner_heads, int64_t partner_seq_len,
                 bool interleave_keys) {
                return FLASH_NAMESPACE::sageattn_mxfp8_quantize(
                    x, kind, nhd, batch, heads, seq_len, head_dim, rotate,
                    qk_rotation_signs, qk_rotation_mask, smooth_v, pad_to,
                    partner, partner_heads, partner_seq_len, interleave_keys);
              },
              "MXFP8 (E4M3 + UE8M0 group-32) quantization. kind 0/1/2: ONE "
              "operand, returns {payload, scale, v_mean}. kind 3: Q+K in one "
              "launch, returns {q_payload, q_scale, k_payload, k_scale} (CRI). "
              "Rotated Q/K requires 128 float32 +/-1 signs and a matching 4-word "
              "int32 mask: bit j of word w is set iff sign 32*w+j is -1. "
              "Mismatched pairs are unsupported.",
              pybind11::arg("x"), pybind11::arg("kind"), pybind11::arg("nhd"),
              pybind11::arg("batch"), pybind11::arg("heads"),
              pybind11::arg("seq_len"), pybind11::arg("head_dim"),
              pybind11::arg("rotate") = false,
              pybind11::arg("qk_rotation_signs") = at::Tensor(),
              pybind11::arg("qk_rotation_mask") = at::Tensor(),
              pybind11::arg("smooth_v") = false,
              pybind11::arg("pad_to") = 1,
              pybind11::arg("partner") = pybind11::none(),
              pybind11::arg("partner_heads") = 0,
              pybind11::arg("partner_seq_len") = 0,
              pybind11::arg("interleave_keys") = false);
        // Compute half of the split: attention over the six quantized buffers.
        m.def("sageattn_v2_mxfp8_attend",
              [](const at::Tensor& q_data, const at::Tensor& q_scale,
                 const at::Tensor& k_data, const at::Tensor& k_scale,
                 const at::Tensor& v_data, const at::Tensor& v_scale,
                 const at::Tensor& v_mean, at::Tensor& o, int64_t layout_code,
                 int64_t heads_kv, int64_t kv_seq_len, bool is_causal,
                 float softmax_scale, bool smooth_v, bool bf16_scores,
                 at::Tensor lse) {
                FLASH_NAMESPACE::sageattn_v2_mxfp8_attend_fwd(
                    q_data, q_scale, k_data, k_scale, v_data, v_scale, v_mean,
                    o, layout_code, heads_kv, kv_seq_len, is_causal,
                    softmax_scale, smooth_v, bf16_scores, lse);
              },
              "SageAttention V2 MXFP8 attention over per-tensor-quantized "
              "operands; no quantizer, no FP32 staging (CRI)",
              pybind11::arg("q_data"), pybind11::arg("q_scale"),
              pybind11::arg("k_data"), pybind11::arg("k_scale"),
              pybind11::arg("v_data"), pybind11::arg("v_scale"),
              pybind11::arg("v_mean"), pybind11::arg("o"),
              pybind11::arg("layout_code"), pybind11::arg("heads_kv"),
              pybind11::arg("kv_seq_len"), pybind11::arg("is_causal"),
              pybind11::arg("softmax_scale"), pybind11::arg("smooth_v"),
              pybind11::arg("bf16_scores") = false,
              pybind11::arg("lse") = at::Tensor());
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V2
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
        // valid_kv_len defaults to -1 (= full S), so the 6-argument call
        // keeps working; 1 <= valid_kv_len <= S masks K/V columns >= it.
        m.def("sageattn_v3_hybrid", &FLASH_NAMESPACE::sageattn_v3_hybrid_fwd,
              "SageAttention V3 Hybrid (MXFP4 Q/K + MXFP8 E4M3 P/V) forward (CRI)",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("nhd"), pybind11::arg("lse"),
              pybind11::arg("valid_kv_len") = -1,
              pybind11::arg("hmt") = false);
        m.def("sageattn_v3_hybrid_quantize", &FLASH_NAMESPACE::sageattn_v3_hybrid_quantize_fwd,
              "SageAttention V3 Hybrid MX quantization only; returns the six prepared buffers (CRI)",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("nhd"), pybind11::arg("hmt") = false);
        m.def("sageattn_v3_hybrid_prequant_accumulate",
              &FLASH_NAMESPACE::sageattn_v3_hybrid_prequant_accumulate_fwd,
              "SageAttention V3 Hybrid ring block on prequantized operands, merged into a "
              "running FP32 output + log2 LSE in the epilogue (CRI)",
              pybind11::arg("q_quant"), pybind11::arg("q_scale"),
              pybind11::arg("k_quant"), pybind11::arg("k_scale"),
              pybind11::arg("v_quant"), pybind11::arg("v_scale"),
              pybind11::arg("acc"), pybind11::arg("acc_lse"),
              pybind11::arg("first"), pybind11::arg("nhd"),
              pybind11::arg("out"), pybind11::arg("kv_seq_len") = -1);
        m.def("sageattn_v3_hybrid_block_shape",
              &FLASH_NAMESPACE::sageattn_v3_hybrid_block_shape,
              "SageAttention V3 Hybrid (BLK_Q, BLK_K) work-group tile for a head dim");
        m.def("sageattn_v3_hybrid_block_sparse",
              &FLASH_NAMESPACE::sageattn_v3_hybrid_block_sparse_fwd,
              "SageAttention V3 Hybrid forward over block-sparse K metadata (CRI)");
        m.def("sageattn_v3_hybrid_attend",
              &FLASH_NAMESPACE::sageattn_v3_hybrid_attend_fwd,
              "SageAttention V3 Hybrid attention over prequantized operands, "
              "BF16 output, no quantization (CRI)",
              pybind11::arg("q_quant"), pybind11::arg("q_scale"),
              pybind11::arg("k_quant"), pybind11::arg("k_scale"),
              pybind11::arg("v_quant"), pybind11::arg("v_scale"),
              pybind11::arg("out"), pybind11::arg("nhd"),
              pybind11::arg("lse") = at::Tensor(),
              pybind11::arg("kv_seq_len") = -1);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
        m.def("sageattn_v3", &FLASH_NAMESPACE::sageattn_v3_pure_fwd,
              "SageAttention V3 pure-MXFP4 (MXFP4 QK + MXFP4 PV) forward (CRI)",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("nhd"), pybind11::arg("lse"),
              pybind11::arg("hmt") = false,
              pybind11::arg("bf16_scores") = false);
        m.def("sageattn_v3_quantize", &FLASH_NAMESPACE::sageattn_v3_pure_quantize_fwd,
              "SageAttention V3 pure-MXFP4 quantization only; returns the six prepared buffers (CRI)",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("nhd"), pybind11::arg("hmt") = false,
              pybind11::arg("bf16_scores") = false);
        m.def("sageattn_v3_prequant_accumulate",
              &FLASH_NAMESPACE::sageattn_v3_pure_prequant_accumulate_fwd,
              "SageAttention V3 pure-MXFP4 ring block on prequantized operands, merged into a "
              "running FP32 output + log2 LSE in the epilogue (CRI)",
              pybind11::arg("q_quant"), pybind11::arg("q_scale"),
              pybind11::arg("k_quant"), pybind11::arg("k_scale"),
              pybind11::arg("v_quant"), pybind11::arg("v_scale"),
              pybind11::arg("acc"), pybind11::arg("acc_lse"),
              pybind11::arg("first"), pybind11::arg("nhd"),
              pybind11::arg("out"), pybind11::arg("kv_seq_len") = -1,
              pybind11::arg("bf16_scores") = false);
        m.def("sageattn_v3_block_shape",
              &FLASH_NAMESPACE::sageattn_v3_pure_block_shape,
              "SageAttention V3 pure-MXFP4 block-sparse (BLK_Q, BLK_K) work-group tile");
        m.def("sageattn_v3_block_sparse",
              &FLASH_NAMESPACE::sageattn_v3_pure_block_sparse_fwd,
              "SageAttention V3 pure-MXFP4 forward over block-sparse K metadata (CRI)",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("o"), pybind11::arg("nhd"),
              pybind11::arg("lse"), pybind11::arg("index"),
              pybind11::arg("count"), pybind11::arg("k_block_size"),
              pybind11::arg("bf16_scores") = false);
        // Per-tensor MXFP4, mirroring the MXFP8 entry. kind 0/1 returns
        // {q_payload, q_scale, k_payload, k_scale} (Q and K are quantized in
        // one launch, so both are required via `partner`); kind 2 returns
        // {v_payload, v_scale} in pure's prepacked PV BDPAS fragment order.
        m.def("sageattn_mxfp4_quantize",
              &FLASH_NAMESPACE::sageattn_mxfp4_quantize,
              "MXFP4 (E2M1 + UE8M0 group-32) quantization of one operand. "
              "kind 0/1: Q+K in one launch, returns "
              "{q_payload, q_scale, k_payload, k_scale}. kind 2: V, returns "
              "{payload, scale} (CRI)",
              pybind11::arg("x"), pybind11::arg("kind"), pybind11::arg("nhd"),
              pybind11::arg("batch"), pybind11::arg("heads"),
              pybind11::arg("seq_len"), pybind11::arg("head_dim"),
              pybind11::arg("transform") = 0,
              pybind11::arg("partner") = pybind11::none(),
              pybind11::arg("partner_seq_len") = 0,
              pybind11::arg("interleave_keys") = true);
        // Compute half of the split: attention over the six quantized buffers,
        // writing the caller's BF16 tensor directly (same body as the fused
        // sageattn_v3, so a split call costs what a fused call costs).
        m.def("sageattn_v3_attend",
              &FLASH_NAMESPACE::sageattn_v3_pure_attend_fwd,
              "SageAttention V3 pure-MXFP4 attention over prequantized operands, "
              "BF16 output, no quantization (CRI)",
              pybind11::arg("q_quant"), pybind11::arg("q_scale"),
              pybind11::arg("k_quant"), pybind11::arg("k_scale"),
              pybind11::arg("v_quant"), pybind11::arg("v_scale"),
              pybind11::arg("out"), pybind11::arg("nhd"),
              pybind11::arg("lse") = at::Tensor(),
              pybind11::arg("kv_seq_len") = -1,
              pybind11::arg("bf16_scores") = false);
#endif  // DEEPKLOX_ENABLED_SAGEATTN_V3

#if defined(DEEPKLOX_ENABLED_SAGE_MX_QUANT)
        // MXFP4 Q/K, shared by every MX engine. Registered under the aggregate
        // macro so a Hybrid-only build exposes the same entry a pure-MXFP4
        // build does: the format is what the caller selects on, not the engine
        // that happens to be compiled. `head_map` is a raw pointer that only
        // the in-tree hybrid callers use, so the bound form passes nullptr --
        // wrapping in a lambda rather than omitting the argument keeps the
        // remaining argument positions aligned.
        m.def("sageattn_mx_qk_quantize",
              [](const at::Tensor& q, const at::Tensor& k, bool nhd,
                 int64_t batch, int64_t heads, int64_t seq_q, int64_t seq_kv,
                 int64_t head_dim, bool hmt, int64_t kv_src_seq_len) {
                return FLASH_NAMESPACE::sageattn_mx_qk_quantize(
                    q, k, nhd, batch, heads, seq_q, seq_kv, head_dim, hmt,
                    nullptr, kv_src_seq_len);
              },
              "MXFP4 (E2M1 + UE8M0 group-32) quantization of a Q/K pair in one "
              "launch. Returns {q_payload, q_scale, k_payload, k_scale} (CRI)",
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("nhd"),
              pybind11::arg("batch"), pybind11::arg("heads"),
              pybind11::arg("seq_q"), pybind11::arg("seq_kv"),
              pybind11::arg("head_dim"), pybind11::arg("hmt") = false,
              pybind11::arg("kv_src_seq_len") = -1);
        // MXFP8 V, shared for the same reason and under the same macro: it is
        // Hybrid's V format, and byte-identical to V2's kind=2 output at
        // pad_to=64 with smooth_v off. Pure's V is a different format and
        // keeps its own entry. `head_map` is in-tree only, so nullptr here.
        m.def("sageattn_mx_v_quantize",
              [](const at::Tensor& v, bool nhd, int64_t batch, int64_t heads,
                 int64_t seq_len, int64_t head_dim, int64_t pad_to,
                 int64_t kv_src_seq_len) {
                return FLASH_NAMESPACE::sageattn_mx_v_quantize(
                    v, nhd, batch, heads, seq_len, head_dim, pad_to, nullptr,
                    kv_src_seq_len);
              },
              "MXFP8 (E4M3 + UE8M0 group-32) quantization of V. Returns "
              "{payload, scale}, padded to pad_to rows (CRI)",
              pybind11::arg("v"), pybind11::arg("nhd"),
              pybind11::arg("batch"), pybind11::arg("heads"),
              pybind11::arg("seq_len"), pybind11::arg("head_dim"),
              pybind11::arg("pad_to") = 64,
              pybind11::arg("kv_src_seq_len") = -1);
#endif  // DEEPKLOX_ENABLED_SAGE_MX_QUANT

#if defined(DEEPKLOX_ENABLED_SAGEATTN_PHYBRID)
        m.def("sageattn_phhybrid", &FLASH_NAMESPACE::sageattn_phhybrid_fwd,
              pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
              pybind11::arg("nhd") = false, pybind11::arg("outlier_heads") = 1,
              pybind11::arg("main_head_method") = "fp8",
              pybind11::arg("dynamic_ratio") = -1.0,
              pybind11::arg("dynamic_kmin") = 0,
              pybind11::arg("dynamic_kmax") = 0,
              pybind11::arg("fp8_scale_mode") = "per_head",
              pybind11::arg("hmt") = pybind11::none(),
              pybind11::arg("outlier_mode") = "k",
              pybind11::kw_only(),
              pybind11::arg("fallback_backend") = "bf16",
              pybind11::arg("fallback_qk_rotation") = "rh128",
              pybind11::arg("fallback_smooth_v") = true,
              pybind11::arg("fallback_rotation_signs") = pybind11::none(),
              pybind11::arg("fallback_rotation_mask") = pybind11::none(),
              pybind11::arg("bf16_scores") = false,
              "Per-head BF16/MXFP8-outlier hybrid attention (CRI)");
#endif  // DEEPKLOX_ENABLED_SAGEATTN_PHYBRID
#endif
#ifdef DEEPKLOX_ENABLED_KERNELS_GDN
        m.def("chunk_gated_delta_rule",
                &FLASH_NAMESPACE::chunk_gated_delta_rule,
                "Chunked Gated Delta Rule prefill forward");
        m.def("gated_delta_rule_decode",
                &FLASH_NAMESPACE::gated_delta_rule_decode,
                "Gated Delta Rule decode forward (V-major state [B, HV, V, K])");
        m.def("gated_delta_rule_decode_with_conv",
                &FLASH_NAMESPACE::gated_delta_rule_decode_with_conv,
                "Decode causal conv1d and Gated Delta Rule decode in one call (Xe3p)");
        m.def("gated_delta_rule_mtp",
                &FLASH_NAMESPACE::gated_delta_rule_mtp,
                "Gated Delta Rule MTP decode forward (T > 1, speculative decoding)");
        m.def("gated_delta_rule_verify",
              &FLASH_NAMESPACE::gated_delta_rule_verify,
              "Gated Delta Rule speculative verify with a replay log (Xe3p)");
        m.def("gated_delta_rule_verify_state_size",
              &FLASH_NAMESPACE::gated_delta_rule_verify_state_size,
              "Float32 storage elements per verification entry of "
              "gated_delta_rule_verify (Xe3p)");
        m.def("fused_gdn_gating",
                &FLASH_NAMESPACE::fused_gdn_gating,
                "Fused GDN gate preprocessing for prefill");
        m.def("causal_conv1d_fn",
                &FLASH_NAMESPACE::causal_conv1d_fn,
                "Fused causal conv1d prefill with QKVAB split and optional L2 norm");
        m.def("chunk_gated_delta_rule_with_conv",
                &FLASH_NAMESPACE::chunk_gated_delta_rule_with_conv,
                "Causal conv1d prefill and chunked Gated Delta Rule in one call (Xe3p)");
        m.def("causal_conv1d_update",
                &FLASH_NAMESPACE::causal_conv1d_update,
                "Fused causal conv1d decode/MTP update with QKVAB split and optional L2 norm");
#endif
}

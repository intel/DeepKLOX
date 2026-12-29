// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "deepklox_bindings_config.h"
#include "flash_common_xpu.hpp"
#include "namespace_config.h"
#include "utils.h"

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
#include "sageattn/v2/sageattn_v2_fwd.h"
#endif

#if defined(DEEPKLOX_ENABLED_BSA_Q64)
namespace FLASH_NAMESPACE {
void bsa64_attn_fwd(const at::Tensor &q, const at::Tensor &k,
                    const at::Tensor &v, at::Tensor &o, bool nhd,
                    double sparsity, int64_t head_chunk_size,
                    bool optimize_runs, bool route_optimized,
                    bool validate_metadata, int64_t route_block_size);
void bsa64_attn_fwd_scaled(const at::Tensor &q, const at::Tensor &k,
                           const at::Tensor &v, at::Tensor &o, bool nhd,
                           double sparsity, int64_t exp_q, int64_t exp_k,
                           int64_t exp_v, int64_t head_chunk_size,
                           bool optimize_runs, bool route_optimized,
                           bool validate_metadata, int64_t route_block_size);
void bsa64_metadata_fwd(const at::Tensor &q, const at::Tensor &k,
                        const at::Tensor &v, const at::Tensor &indices,
                        const at::Tensor &counts, at::Tensor &o, bool nhd,
                        int64_t head_chunk_size, int64_t route_block_size);
std::vector<at::Tensor> bsa64_routing(const at::Tensor &q, const at::Tensor &k,
                                      bool nhd, double sparsity,
                                      bool route_optimized,
                                      int64_t route_block_size);
std::vector<at::Tensor> bsa64_prepare(const at::Tensor &q, const at::Tensor &k,
                                      const at::Tensor &v, bool nhd,
                                      double sparsity, bool route_optimized,
                                      int64_t route_block_size);
void bsa64_attn_prepared(const at::Tensor &q_quant, const at::Tensor &k_quant,
                         const at::Tensor &v_quant, const at::Tensor &counts,
                         const at::Tensor &indices, at::Tensor &o, bool nhd,
                         int64_t seq_len_kv, double scale_q, double scale_k,
                         double scale_v, int64_t route_block_size);
std::vector<at::Tensor> bsa64_prepare_sage_qrow_k16(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, bool nhd,
    int64_t compute_block_size, const std::optional<at::Tensor> &tile_dest);
at::Tensor bsa64_encode_runs(const at::Tensor &counts,
                             const at::Tensor &indices);
at::Tensor bsa64_short_tiles_remap(const at::Tensor &counts,
                                   const at::Tensor &indices,
                                   const at::Tensor &inverse,
                                   int64_t full_tiles);
bool bsa64_short_tiles_last(int64_t seq_len_qo, int64_t seq_len_kv,
                            int64_t max_blocks);
void bsa64_attn_prepared_sage(
    const at::Tensor &q_quant, const at::Tensor &k_quant,
    const at::Tensor &v_quant, const at::Tensor &q_scale,
    const at::Tensor &k_scale, const at::Tensor &v_scale,
    const at::Tensor &counts, const at::Tensor &indices, at::Tensor &o,
    bool nhd, int64_t seq_len_kv, bool optimize_runs, bool validate_metadata,
    int64_t route_block_size, int64_t compute_block_size,
    const std::optional<at::Tensor> &encoded_runs,
    const std::optional<at::Tensor> &tile_valid);
} // namespace FLASH_NAMESPACE
#endif

#if defined(DEEPKLOX_ENABLED_BSA_BF16)
namespace FLASH_NAMESPACE {
void bsa_bf16_attn_fwd(const at::Tensor &q, const at::Tensor &k,
                       const at::Tensor &v, at::Tensor &o, bool nhd,
                       double sparsity, int64_t head_chunk_size,
                       bool validate_metadata, int64_t route_block_size);
void bsa_bf16_metadata_fwd(const at::Tensor &q, const at::Tensor &k,
                           const at::Tensor &v, const at::Tensor &indices,
                           const at::Tensor &counts, at::Tensor &o, bool nhd,
                           int64_t head_chunk_size, int64_t route_block_size,
                           const std::optional<at::Tensor> &tile_valid);
std::vector<at::Tensor> bsa_bf16_routing(const at::Tensor &q,
                                         const at::Tensor &k, bool nhd,
                                         double sparsity,
                                         int64_t route_block_size);
} // namespace FLASH_NAMESPACE
#endif

#if defined(DEEPKLOX_ENABLED_SPARGE)
namespace FLASH_NAMESPACE {
std::vector<at::Tensor> sparge_pool_sim(const at::Tensor &x, bool nhd,
                                        int64_t block_size,
                                        const at::Tensor &mean, bool with_sim);
} // namespace FLASH_NAMESPACE
#endif

#if defined(DEEPKLOX_ENABLED_BLOCK_SPARSE_FA)
namespace FLASH_NAMESPACE {
std::vector<int64_t> mha_xe3_prefill_block_shape(int64_t head_dim,
                                                 bool is_causal);
void mha_xe3_prefill_block_sparse_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &out, at::Tensor &softmax_lse, const at::Tensor &cu_seqlens_q,
    const at::Tensor &cu_seqlens_k, int64_t max_seqlen_q, int64_t max_seqlen_k,
    const at::Tensor &index, const at::Tensor &count, int64_t k_block_size,
    double sm_scale, bool is_causal);
} // namespace FLASH_NAMESPACE
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GDN
#include "gdn/gdn_interface.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE_GEMM
#include "grouped_gemm/grouped_gemm_interface.h"
#include "grouped_gemm/xe_3/grouped_gemm_xe3.h"
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_NORM
#include "norm/grouped_gemma_rmsnorm.h"
torch::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    const torch::Tensor &, const torch::Tensor &, torch::Tensor &,
    const torch::Tensor &, const torch::Tensor &, const torch::Tensor &,
    int64_t, double, int64_t, bool, bool, bool, bool);
namespace FLASH_NAMESPACE {
void add_rms_norm_dynamic_quant_forward(const at::Tensor &, const at::Tensor &,
                                        const at::Tensor &, const at::Tensor &,
                                        at::Tensor &, at::Tensor &,
                                        at::Tensor &, at::Tensor &, double);
std::vector<torch::Tensor>
fused_add_layer_norm_quant(torch::Tensor &, const torch::Tensor &,
                           const torch::Tensor &, const torch::Tensor &,
                           const torch::Tensor &, double);
std::vector<at::Tensor>
add_rms_norm_mxfp4_quant(const at::Tensor &, const c10::optional<at::Tensor> &,
                         const at::Tensor &, double, bool);
std::vector<torch::Tensor>
fused_norm_rope_quant(torch::Tensor, const torch::Tensor &,
                      const torch::Tensor &, const torch::Tensor &, double,
                      const c10::optional<torch::Tensor> &, const std::string &,
                      bool, const c10::optional<std::string> &, int64_t,
                      const c10::optional<int64_t> &);
at::Tensor head_rms_norm_forward(at::Tensor, const at::Tensor &, int64_t,
                                 int64_t, double);
std::tuple<at::Tensor, at::Tensor>
head_rms_norm_dynamic_quant_forward(const at::Tensor &, const at::Tensor &,
                                    const at::Tensor &, double, at::ScalarType);
at::Tensor qk_rms_norm_forward(at::Tensor, const at::Tensor &,
                               const at::Tensor &, int64_t, int64_t, int64_t,
                               int64_t, double);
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
std::vector<at::Tensor> sageattn_v1_quantize(const at::Tensor &q,
                                             const at::Tensor &k,
                                             const at::Tensor &v, bool smooth_k,
                                             bool nhd);
void sageattn_v1_attend(const at::Tensor &q_data, const at::Tensor &q_scale,
                        const at::Tensor &k_data, const at::Tensor &k_scale,
                        const at::Tensor &v_data, const at::Tensor &v_scale,
                        at::Tensor &o, int layout_code, bool is_causal,
                        float softmax_scale, int64_t seq_q, int64_t seq_kv,
                        at::Tensor lse);
void sageattn_fwd(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                  at::Tensor &o, int layout_code, bool is_causal,
                  float softmax_scale, bool smooth_k, at::Tensor lse);
void sageattn_varlen_fwd(const at::Tensor &q, const at::Tensor &k,
                         const at::Tensor &v, at::Tensor &o,
                         const at::Tensor &cu_seqlens_q,
                         const at::Tensor &cu_seqlens_k, int max_seqlen_q,
                         int max_seqlen_k, bool is_causal, float softmax_scale,
                         bool smooth_k);
#endif

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
void sageattn_v2_fwd(const at::Tensor &q, const at::Tensor &k,
                     const at::Tensor &v, at::Tensor &o, int layout_code,
                     bool is_causal, float softmax_scale, bool smooth_v,
                     int64_t precision, at::Tensor lse,
                     at::Tensor qk_rotation_signs, at::Tensor qk_rotation_mask,
                     bool bf16_scores);
std::vector<at::Tensor> sageattn_mxfp8_quantize(
    const at::Tensor &x, int64_t kind, bool nhd, int64_t batch, int64_t heads,
    int64_t seq_len, int64_t head_dim, bool rotate,
    const at::Tensor &qk_rotation_signs, const at::Tensor &qk_rotation_mask,
    bool smooth_v, int64_t pad_to, const std::optional<at::Tensor> &partner,
    int64_t partner_heads, int64_t partner_seq_len, bool interleave_keys);
void sageattn_v2_mxfp8_attend_fwd(
    const at::Tensor &q_data, const at::Tensor &q_scale,
    const at::Tensor &k_data, const at::Tensor &k_scale,
    const at::Tensor &v_data, const at::Tensor &v_scale,
    const at::Tensor &v_mean, at::Tensor &o, int64_t layout_code,
    int64_t heads_kv, int64_t kv_seq_len, bool is_causal, float softmax_scale,
    bool smooth_v, bool bf16_scores, at::Tensor lse);
#endif

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
void sageattn_v3_hybrid_fwd(const at::Tensor &q, const at::Tensor &k,
                            const at::Tensor &v, at::Tensor &o, bool nhd,
                            const at::Tensor &lse, int64_t valid_kv_len,
                            bool hmt);
std::vector<at::Tensor> sageattn_v3_hybrid_quantize_fwd(const at::Tensor &q,
                                                        const at::Tensor &k,
                                                        const at::Tensor &v,
                                                        bool nhd, bool hmt);
void sageattn_v3_hybrid_prequant_accumulate_fwd(
    const at::Tensor &q_quant, const at::Tensor &q_scale,
    const at::Tensor &k_quant, const at::Tensor &k_scale,
    const at::Tensor &v_quant, const at::Tensor &v_scale, at::Tensor &acc,
    at::Tensor &acc_lse, bool first, bool nhd, const at::Tensor &out,
    int64_t kv_seq_len);
std::vector<int64_t> sageattn_v3_hybrid_block_shape(int64_t head_dim);
void sageattn_v3_hybrid_block_sparse_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &o, bool nhd, const at::Tensor &lse, const at::Tensor &index,
    const at::Tensor &count, int64_t k_block_size, bool hmt);
void sageattn_v3_hybrid_attend_fwd(
    const at::Tensor &q_quant, const at::Tensor &q_scale,
    const at::Tensor &k_quant, const at::Tensor &k_scale,
    const at::Tensor &v_quant, const at::Tensor &v_scale, at::Tensor &out,
    bool nhd, const at::Tensor &lse, int64_t kv_seq_len);
#endif

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
void sageattn_v3_pure_fwd(const at::Tensor &q, const at::Tensor &k,
                          const at::Tensor &v, at::Tensor &o, bool nhd,
                          const at::Tensor &lse, bool hmt, bool bf16_scores);
std::vector<at::Tensor> sageattn_v3_pure_quantize_fwd(const at::Tensor &q,
                                                      const at::Tensor &k,
                                                      const at::Tensor &v,
                                                      bool nhd, bool hmt,
                                                      bool bf16_scores);
void sageattn_v3_pure_prequant_accumulate_fwd(
    const at::Tensor &q_quant, const at::Tensor &q_scale,
    const at::Tensor &k_quant, const at::Tensor &k_scale,
    const at::Tensor &v_quant, const at::Tensor &v_scale, at::Tensor &acc,
    at::Tensor &acc_lse, bool first, bool nhd, const at::Tensor &out,
    int64_t kv_seq_len, bool bf16_scores);
std::vector<int64_t> sageattn_v3_pure_block_shape(int64_t head_dim);
void sageattn_v3_pure_block_sparse_fwd(const at::Tensor &q, const at::Tensor &k,
                                       const at::Tensor &v, at::Tensor &o,
                                       bool nhd, const at::Tensor &lse,
                                       const at::Tensor &index,
                                       const at::Tensor &count,
                                       int64_t k_block_size, bool bf16_scores);
std::vector<at::Tensor>
sageattn_mxfp4_quantize(const at::Tensor &x, int64_t kind, bool nhd,
                        int64_t batch, int64_t heads, int64_t seq_len,
                        int64_t head_dim, int64_t transform,
                        const std::optional<at::Tensor> &partner,
                        int64_t partner_seq_len, bool interleave_keys);
void sageattn_v3_pure_attend_fwd(
    const at::Tensor &q_quant, const at::Tensor &q_scale,
    const at::Tensor &k_quant, const at::Tensor &k_scale,
    const at::Tensor &v_quant, const at::Tensor &v_scale, at::Tensor &out,
    bool nhd, const at::Tensor &lse, int64_t kv_seq_len, bool bf16_scores);
#endif

#if defined(DEEPKLOX_ENABLED_SAGE_MX_QUANT)
std::vector<at::Tensor>
sageattn_mx_qk_quantize(const at::Tensor &q, const at::Tensor &k, bool nhd,
                        int64_t batch, int64_t heads, int64_t seq_q,
                        int64_t seq_kv, int64_t head_dim, bool hmt,
                        int const *head_map, int64_t kv_src_seq_len);
std::vector<at::Tensor> sageattn_mx_v_quantize(const at::Tensor &v, bool nhd,
                                               int64_t batch, int64_t heads,
                                               int64_t seq_len,
                                               int64_t head_dim, int64_t pad_to,
                                               int const *head_map,
                                               int64_t kv_src_seq_len);
#endif

#if defined(DEEPKLOX_ENABLED_SAGEATTN_PHYBRID)
at::Tensor sageattn_phhybrid_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, bool nhd,
    int64_t outlier_heads, const std::string &main_head_method,
    double dynamic_ratio, int64_t dynamic_kmin, int64_t dynamic_kmax,
    const std::string &fp8_scale_mode, std::optional<bool> hmt,
    const std::string &outlier_mode, const std::string &fallback_backend,
    const std::string &fallback_qk_rotation, bool fallback_smooth_v,
    std::optional<at::Tensor> fallback_rotation_signs,
    std::optional<at::Tensor> fallback_rotation_mask, bool bf16_scores);
#endif
} // namespace FLASH_NAMESPACE
#endif

namespace FLASH_NAMESPACE {

#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) ||                            \
    defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL) ||                           \
    defined(DEEPKLOX_ENABLED_KERNELS_MLA_DECODE)
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>,
           std::optional<at::Tensor>>
fwd_fa3(
    at::Tensor q, at::Tensor k, at::Tensor v, std::optional<at::Tensor> k_new_,
    std::optional<at::Tensor> v_new_, std::optional<at::Tensor> q_v_,
    std::optional<at::Tensor> out_, std::optional<at::Tensor> cu_seqlens_q_,
    std::optional<at::Tensor> cu_seqlens_k_,
    std::optional<at::Tensor> cu_seqlens_k_new_,
    std::optional<at::Tensor> seqused_q_, std::optional<at::Tensor> seqused_k_,
    std::optional<int64_t> max_seqlen_q_, std::optional<int64_t> max_seqlen_k_,
    std::optional<at::Tensor> page_table_,
    std::optional<at::Tensor> kv_batch_idx_,
    std::optional<at::Tensor> leftpad_k_, std::optional<at::Tensor> rotary_cos_,
    std::optional<at::Tensor> rotary_sin_,
    std::optional<at::Tensor> seqlens_rotary_,
    std::optional<at::Tensor> q_descale_, std::optional<at::Tensor> k_descale_,
    std::optional<at::Tensor> v_descale_, std::optional<double> softmax_scale_,
    std::optional<at::Tensor> softmax_sink_, bool is_causal,
    int64_t window_size_left, int64_t window_size_right,
    int64_t attention_chunk, double softcap, bool is_rotary_interleaved,
    std::optional<at::Tensor> scheduler_metadata_, int64_t num_splits,
    std::optional<bool> pack_gqa_, int64_t sm_margin, bool fast_exp);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL
std::vector<at::Tensor> flash_mla_sparse_attn_prefill_interface(
    const at::Tensor &q, const at::Tensor &kv, const at::Tensor &indices,
    float sm_scale, int d_v, const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
    const std::optional<at::Tensor> &out, bool return_softmax_lse,
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    const std::optional<at::Tensor> &lse);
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
    const at::Tensor &q, const at::Tensor &kv, const at::Tensor &indices,
    const std::optional<at::Tensor> &topk_length,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &out,
    std::optional<at::Tensor> &tile_scheduler_metadata,
    std::optional<at::Tensor> &scheduler_num_splits,
    const std::optional<int64_t> &num_splits,
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length, int d_v, float sm_scale,
    bool return_softmax_lse, const std::optional<at::Tensor> &lse);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MQA_LOGITS
at::Tensor
fp8_fp4_mqa_logits(const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
                   const std::tuple<at::Tensor, at::Tensor> &kv,
                   const at::Tensor &weights, const at::Tensor &cu_seqlen_ks,
                   const at::Tensor &cu_seqlen_ke, bool clean_logits,
                   int64_t max_seqlen_k, at::ScalarType logits_dtype);
at::Tensor
get_paged_mqa_logits_metadata(const at::Tensor &context_lens, int64_t block_kv,
                              int64_t num_sms,
                              const c10::optional<at::Tensor> &indices);
at::Tensor fp8_fp4_paged_mqa_logits(
    const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
    const at::Tensor &kv_cache, const at::Tensor &weights,
    const at::Tensor &context_lens, const at::Tensor &block_tables,
    const at::Tensor &schedule_metadata, int64_t max_model_len,
    bool clean_logits, at::ScalarType logits_dtype,
    const c10::optional<at::Tensor> &indices);
at::Tensor fp8_mqa_logits(const at::Tensor &q, const at::Tensor &kv,
                          const at::Tensor &kv_scales,
                          const at::Tensor &weights,
                          const at::Tensor &cu_seqlen_ks,
                          const at::Tensor &cu_seqlen_ke);
at::Tensor
fp8_paged_mqa_logits(const at::Tensor &q_fp8, const at::Tensor &kv_cache_fp8,
                     const at::Tensor &weights, const at::Tensor &context_lens,
                     const at::Tensor &block_tables,
                     const c10::optional<at::Tensor> &schedule_metadata,
                     int64_t max_model_len);
at::Tensor get_sparse_mqa_logits_metadata(
    const at::Tensor &cu_seqlen_ks, const at::Tensor &cu_seqlen_ke,
    int64_t num_kv_tokens, const at::Tensor &sparse_kv_block_indices,
    at::ScalarType qk_dtype, int64_t sparse_block_kv, bool use_unaligned_ks);
at::Tensor fp8_fp4_sparse_mqa_logits(
    const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
    const std::tuple<at::Tensor, at::Tensor> &kv, const at::Tensor &weights,
    const at::Tensor &metadata, int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv, bool use_unaligned_ks);
at::Tensor get_paged_sparse_mqa_logits_metadata(
    const at::Tensor &context_lens, const at::Tensor &block_table,
    const at::Tensor &indices, int64_t page_kv,
    const at::Tensor &sparse_kv_block_indices, at::ScalarType qk_dtype,
    int64_t sparse_block_kv);
at::Tensor fp8_fp4_paged_sparse_mqa_logits(
    const std::tuple<at::Tensor, c10::optional<at::Tensor>> &q,
    const at::Tensor &fused_kv_cache, const at::Tensor &weights,
    const at::Tensor &metadata, int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GATED_MLA_GEMM
at::Tensor gated_mla_gemm(const at::Tensor &x, const at::Tensor &weight,
                          const at::Tensor &atten_out);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ROUTER_GEMM
at::Tensor router_gemm_bf16x2(at::Tensor A, at::Tensor B_high, at::Tensor B_low,
                              double scale);
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_ACTIVATION)
void scale_dynamic_quant_forward(const at::Tensor &input,
                                 const at::Tensor &smooth_scale,
                                 at::Tensor &out, at::Tensor &per_token_scale);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
void moe_softmax_topk(torch::Tensor &topk_weights, torch::Tensor &topk_indices,
                      torch::Tensor &gating_output, int SoftmaxFunc,
                      const bool renormalize,
                      const c10::optional<at::Tensor> &bias);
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
void moe_scatter_dynamic_quant(
    const torch::Tensor &selected_experts, const torch::Tensor &moe_weights,
    torch::Tensor &token_to_scatter_offset, torch::Tensor &experts_token_count,
    torch::Tensor &experts_token_start, const torch::Tensor &hidden_states,
    const torch::Tensor &experts_smooth_scale, torch::Tensor &scatter_tokens,
    torch::Tensor &scatter_per_token_scale,
    torch::Tensor &scatter_tokens_offset, torch::Tensor &compact_slot_workspace,
    torch::Tensor &compact_counter_workspace, int64_t shared_experts_num);
int64_t moe_permute_workspace_size(int64_t max_routes,
                                   int64_t num_local_experts);
void moe_permute(const at::Tensor &hidden_states, const at::Tensor &topk_ids,
                 const c10::optional<at::Tensor> &expert_map,
                 const c10::optional<at::Tensor> &a_scale, int64_t num_experts,
                 int64_t num_local_experts, at::Tensor &permuted_hidden_states,
                 const c10::optional<at::Tensor> &permuted_a_scale,
                 at::Tensor &m_counts, at::Tensor &inv_permuted_idx,
                 at::Tensor &permuted_idx, at::Tensor &workspace,
                 const c10::optional<at::Tensor> &expert_scale_desc);
void moe_a_scale_desc(const at::Tensor &m_counts, int64_t total_rows,
                      int64_t scale_k, int64_t scale_bytes,
                      at::Tensor &expert_scale_desc);
void moe_pack_a_scales(const at::Tensor &a_scale, const at::Tensor &m_counts,
                       at::Tensor &out, at::Tensor &expert_scale_desc);
void moe_unpermute(const at::Tensor &permuted_hidden_states,
                   const at::Tensor &topk_weights,
                   const at::Tensor &inv_permuted_idx, at::Tensor &output,
                   bool accumulate);
#endif

} // namespace FLASH_NAMESPACE

TORCH_LIBRARY(deepklox, m) {
  m.def("is_xe3p(int device_index=-1) -> bool");

#ifdef DEEPKLOX_ENABLED_KERNELS_NORM
  m.def("grouped_gemma_rmsnorm(Tensor input, Tensor weight, float epsilon, int "
        "num_groups) -> Tensor");
  m.def("add_rms_norm_dynamic_quant_forward(Tensor input, Tensor residual, "
        "Tensor weight, Tensor smooth_scale, Tensor(a!) out, Tensor(b!) "
        "per_token_scale, Tensor(c!) residual_out, Tensor(d!) normed_out, "
        "float eps) -> ()");
  m.def("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(Tensor q_in, Tensor "
        "kv, Tensor(a!) k_cache, Tensor slot_mapping, Tensor position_ids, "
        "Tensor cos_sin_cache, int q_head_padded, float eps, int "
        "cache_block_size, bool apply_q_norm=True, bool kv_mxfp8=False, bool "
        "apply_q_rope=True, bool is_q_interleaved=False) -> Tensor");
  m.def(
      "fused_add_layer_norm_quant(Tensor(a!) x, Tensor y, Tensor gate, Tensor "
      "weight, Tensor bias, float eps=1e-6) -> (Tensor, Tensor, Tensor(a!))");
  m.def("add_rms_norm_mxfp4_quant(Tensor x, Tensor(a!)? residual, Tensor "
        "weight, float eps, bool return_normed=False) -> Tensor?[]");
  m.def("fused_norm_rope_quant(Tensor qkv, Tensor q_weight, Tensor k_weight, "
        "Tensor cos_sin, float epsilon, Tensor? positions=None, str "
        "ring_precision=\"mxfp4\", bool smooth_v=False, str? "
        "qk_rotation=\"none\", int rotation_seed=42, int? valid_kv_len=None) "
        "-> Tensor[]");
  // The Python wrapper returns x. Keep the mutable dispatcher op output-free.
  m.def("head_rms_norm_forward(Tensor(a!) x, Tensor gamma, int "
        "norm_head_start, int norm_head_num, float eps) -> ()");
  m.def("head_rms_norm_dynamic_quant_forward(Tensor token_data, Tensor "
        "norm_weight, Tensor smooth_scale, float eps, ScalarType? "
        "out_dtype=None) -> (Tensor, Tensor)");
  m.def("qk_rms_norm_forward(Tensor(a!) x, Tensor q_weight, Tensor k_weight, "
        "int q_head_num, int kv_head_num, int qk_head_dim, int v_head_dim, "
        "float eps) -> Tensor(a!)");
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) ||                            \
    defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL) ||                           \
    defined(DEEPKLOX_ENABLED_KERNELS_MLA_DECODE)
  m.def("fwd(Tensor q, Tensor k, Tensor v, Tensor? k_new_, Tensor? "
        "v_new_, Tensor? q_v_, Tensor(c!)? out_, Tensor? cu_seqlens_q_, "
        "Tensor? cu_seqlens_k_, Tensor? cu_seqlens_k_new_, Tensor? seqused_q_, "
        "Tensor? seqused_k_, int? max_seqlen_q_, int? max_seqlen_k_, Tensor? "
        "page_table_, Tensor? kv_batch_idx_, Tensor? leftpad_k_, Tensor? "
        "rotary_cos_, Tensor? rotary_sin_, Tensor? seqlens_rotary_, Tensor? "
        "q_descale_, Tensor? k_descale_, Tensor? v_descale_, float? "
        "softmax_scale_, Tensor? softmax_sink_, bool is_causal, int "
        "window_size_left, int window_size_right, int attention_chunk, float "
        "softcap, bool is_rotary_interleaved, Tensor? scheduler_metadata_, int "
        "num_splits, bool? pack_gqa_, int sm_margin, bool fast_exp=False) -> "
        "(Tensor(c!), Tensor, Tensor?, Tensor?)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL
  m.def("sparse_prefill_fwd(Tensor q, Tensor kv, Tensor indices, float "
        "sm_scale, int d_v, Tensor? attn_sink=None, Tensor? topk_length=None, "
        "Tensor(a!)? out=None, bool return_softmax_lse=False, Tensor? "
        "extra_kv=None, Tensor? extra_indices=None, Tensor? "
        "extra_topk_length=None, Tensor(a!)? lse=None) -> Tensor(a!)[]");
  m.def("mla_window_prefill_fwd(Tensor q, Tensor kv_cache, Tensor block_table, "
        "Tensor cu_seqlens_q, Tensor seq_lens, int window, float sm_scale, "
        "Tensor? attn_sink, Tensor(a!)? out) -> Tensor(a!)[]");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE
  m.def(
      "sparse_decode_fwd(Tensor q, Tensor kv, Tensor indices, Tensor? "
      "topk_length, Tensor? attn_sink, Tensor(a!)? out, Tensor? "
      "tile_scheduler_metadata, Tensor? scheduler_num_splits, int? num_splits, "
      "Tensor? extra_kv, Tensor? extra_indices, Tensor? extra_topk_length, int "
      "head_dim_v, float softmax_scale, bool return_softmax_lse, Tensor(b!)? "
      "lse=None) -> (Tensor(a!), Tensor(b!)?)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MQA_LOGITS
  m.def("fp8_fp4_mqa_logits(Tensor q_data, Tensor? q_scale, Tensor kv_data, "
        "Tensor kv_scale, Tensor weights, Tensor cu_seqlen_ks, Tensor "
        "cu_seqlen_ke, bool clean_logits, int max_seqlen_k, ScalarType "
        "logits_dtype) -> Tensor");
  m.def("get_paged_mqa_logits_metadata(Tensor context_lens, int block_kv, int "
        "num_sms, Tensor? indices) -> Tensor");
  m.def("fp8_fp4_paged_mqa_logits(Tensor q_data, Tensor? q_scale, Tensor "
        "kv_cache, Tensor weights, Tensor context_lens, Tensor block_tables, "
        "Tensor schedule_metadata, int max_model_len, bool clean_logits, "
        "ScalarType logits_dtype, Tensor? indices) -> Tensor");
  m.def("fp8_mqa_logits(Tensor q, Tensor kv, Tensor kv_scales, Tensor weights, "
        "Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> Tensor");
  m.def("fp8_paged_mqa_logits(Tensor q_fp8, Tensor kv_cache_fp8, Tensor "
        "weights, Tensor context_lens, Tensor block_tables, Tensor? "
        "schedule_metadata, int max_model_len) -> Tensor");
  m.def("get_sparse_mqa_logits_metadata(Tensor cu_seqlen_ks, Tensor "
        "cu_seqlen_ke, int num_kv_tokens, Tensor sparse_kv_block_indices, "
        "ScalarType qk_dtype, int sparse_block_kv, bool use_unaligned_ks) -> "
        "Tensor");
  m.def("fp8_fp4_sparse_mqa_logits(Tensor q_data, Tensor? q_scale, Tensor "
        "kv_data, Tensor kv_scale, Tensor weights, Tensor metadata, int "
        "num_max_sparse_blocks, int sparse_block_kv, bool use_unaligned_ks) -> "
        "Tensor");
  m.def("get_paged_sparse_mqa_logits_metadata(Tensor context_lens, Tensor "
        "block_table, Tensor indices, int page_kv, Tensor "
        "sparse_kv_block_indices, ScalarType qk_dtype, int sparse_block_kv) -> "
        "Tensor");
  m.def("fp8_fp4_paged_sparse_mqa_logits(Tensor q_data, Tensor? q_scale, "
        "Tensor fused_kv_cache, Tensor weights, Tensor metadata, int "
        "num_max_sparse_blocks, int sparse_block_kv) -> Tensor");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MHC
  m.def("mhc_pre(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base, "
        "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float "
        "hc_post_mult_value, int sinkhorn_repeat, Tensor? norm_weight, float "
        "norm_eps, Tensor? fn_split) -> (Tensor, Tensor, Tensor)");
  m.def(
      "mhc_pre_delayed(Tensor residual, Tensor fn, Tensor hc_scale, Tensor "
      "hc_base, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float "
      "hc_post_mult_value, int sinkhorn_repeat, Tensor? pre_mix, Tensor? "
      "norm_weight, float norm_eps) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("mhc_pre_gemm(Tensor residual, Tensor fn, int n_splits, Tensor(a!)? c, "
        "Tensor(b!)? sqrsum, str algo) -> (Tensor(a!), Tensor(b!))");
  m.def("mhc_post(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor "
        "comb_res_mix) -> Tensor");
  m.def("hc_head_fused(Tensor hs_flat, Tensor fn, Tensor hc_scale, Tensor "
        "hc_base, Tensor(a!) out, float rms_eps, float hc_eps) -> ()");
  m.def("mhc_prepare_fn(Tensor fn) -> Tensor");
  m.def("mhc_fused_post_pre(Tensor x, Tensor residual, Tensor post_layer_mix, "
        "Tensor comb_res_mix, Tensor fn, Tensor hc_scale, Tensor hc_base, "
        "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float "
        "hc_post_mult_value, int sinkhorn_repeat, Tensor? norm_weight, float "
        "norm_eps, Tensor? fn_split) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("mhc_fused_post_pre_delayed(Tensor x, Tensor residual, Tensor "
        "post_layer_mix, Tensor comb_res_mix, Tensor fn, Tensor hc_scale, "
        "Tensor hc_base, float rms_eps, float hc_pre_eps, float "
        "hc_sinkhorn_eps, float hc_post_mult_value, int sinkhorn_repeat, "
        "Tensor? pre_mix, Tensor? norm_weight, float norm_eps) -> (Tensor, "
        "Tensor, Tensor, Tensor, Tensor)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_IHC
  m.def("ihc_pre(Tensor x, Tensor w, Tensor hc_scale, Tensor hc_base, float "
        "rms_eps, float hc_eps, float magnitude, Tensor? rms_weight, float "
        "post_rms_eps) -> (Tensor, Tensor)");
  m.def("ihc_post(Tensor x, Tensor residual, Tensor H_post) -> Tensor");
  m.def("ihc_head(Tensor x, Tensor w, Tensor hc_scale, Tensor hc_base, float "
        "rms_eps, float hc_eps) -> Tensor");
  m.def("ihc_fused_post_pre(Tensor xa, Tensor residual, Tensor H_post_in, "
        "Tensor w, Tensor hc_scale, Tensor hc_base, float rms_eps, float "
        "hc_eps, float magnitude, Tensor? rms_weight, float post_rms_eps) -> "
        "(Tensor, Tensor, Tensor)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KDA
  m.def(
      "kda_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor "
      "cu_seqlens, Tensor A_log, Tensor dt_bias, float? lower_bound, float? "
      "scale, Tensor(a!)? initial_state, Tensor? state_indices, bool "
      "use_qk_l2norm, Tensor(b!)? out=None, Tensor(c!)? checkpoint_state=None, "
      "Tensor? checkpoint_cu_starts=None, Tensor? checkpoint_indices=None, int "
      "checkpoint_every_n_tokens=0) -> (Tensor(b!), Tensor(a!))");
#ifdef DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D
  m.def(
      "kda_prefill_with_conv(Tensor qkv, Tensor g, Tensor beta, Tensor "
      "cu_seqlens, Tensor A_log, Tensor dt_bias, Tensor conv_weight_tap_major, "
      "Tensor(a!) conv_state, Tensor? has_initial_state, Tensor(b!) "
      "initial_state, Tensor state_indices, float lower_bound, Tensor? "
      "v_conv_weight_tap_major, Tensor(c!)? out, Tensor(d!)? "
      "checkpoint_state=None, Tensor? checkpoint_cu_starts=None, Tensor? "
      "checkpoint_indices=None, int checkpoint_every_n_tokens=0) -> "
      "Tensor(c!)");
#endif
  m.def(
      "kda_mask_state_indices(Tensor state_indices, int num_slots) -> Tensor");
  m.def("kda_flashkda_built() -> bool");
  m.def("kda_decode(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
        "Tensor(a!) state, Tensor state_indices, Tensor A_log, Tensor dt_bias, "
        "float? lower_bound, float? scale, bool use_qk_l2norm, Tensor(b!)? "
        "out) -> Tensor(b!)");
  m.def("kda_mtp(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
        "Tensor(a!) state, Tensor state_indices, Tensor? cu_seqlens, Tensor? "
        "num_accepted_tokens, Tensor A_log, Tensor dt_bias, float? "
        "lower_bound, float? scale, bool use_qk_l2norm, int? null_block_id, "
        "Tensor(b!)? out) -> Tensor(b!)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_HC
  m.def("hc_silu(Tensor input, int hc_count) -> Tensor");
  m.def("hc_gate_mix(Tensor input, Tensor gate, int hc_count) -> Tensor");
  m.def("hc_combine(Tensor residual, Tensor block_output, Tensor? injection, "
        "int hc_count) -> Tensor");
  m.def("hc_combine_norm(Tensor residual, Tensor block_output, Tensor? "
        "injection, Tensor weight, float epsilon, int hc_count) -> (Tensor, "
        "Tensor)");
  m.def("hc_up_gate_mix(Tensor lora, Tensor up_weight, Tensor combined, Tensor "
        "rstd, Tensor norm_weight, int hc_count) -> Tensor");
  m.def("hc_combine_down(Tensor residual, Tensor block_output, Tensor? "
        "injection, Tensor weight_t, float epsilon, int hc_count, Tensor? "
        "block_output2, int k_split, int row_groups) -> (Tensor, Tensor, "
        "Tensor)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_PLE
  m.def("ple_gate(Tensor key, Tensor value, Tensor hidden, Tensor norm_key, "
        "Tensor norm_query, Tensor norm_conv, float epsilon) -> (Tensor, "
        "Tensor)");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_QSA
  m.def("qsa_prepare_xpu(Tensor a0, Tensor a1, Tensor a2, Tensor a3, Tensor "
        "a4, Tensor a5, float a6, Tensor(a!) a7, Tensor(b!) a8, Tensor a9, "
        "Tensor a10, Tensor a11, Tensor a12, Tensor(c!) a13, Tensor a14, "
        "Tensor a15, int a16, int[]? a17, int? a18, Tensor a19, Tensor a20, "
        "Tensor a21, float a22, Tensor(d!) a23, Tensor a24, float a25, float "
        "a26) -> Tensor[]");
  m.def("qsa_mqa_paged_fp8(Tensor q, Tensor k_cache, Tensor page_table, Tensor "
        "query_start_loc, Tensor visible_blocks, int max_query_len, int? "
        "num_columns=None, float? score_scale=None) -> Tensor");
  m.def("qsa_sparse_paged_attention(Tensor q, Tensor k_cache, Tensor v_cache, "
        "Tensor logical_indices, Tensor block_table, Tensor token_to_req, "
        "float? sm_scale=None, Tensor(a!)? out=None, float? k_scale=None, "
        "float? v_scale=None, float? q_scale=None, Tensor? output_gate=None, "
        "bool round_before_gate=False) -> Tensor(a!)");
  m.def(
      "qsa_sparse_paged_attention_blocks(Tensor q, Tensor k_cache, Tensor "
      "v_cache, Tensor selected_blocks, Tensor query_positions, Tensor "
      "seq_lens, Tensor slot_mapping, int compress_ratio, Tensor block_table, "
      "Tensor token_to_req, float? sm_scale=None, Tensor(a!)? out=None, float? "
      "k_scale=None, float? v_scale=None, Tensor? output_gate=None, bool "
      "round_before_gate=False, bool blocks_ascending=False) -> Tensor(a!)");
  m.def("qsa_mqa_paged(Tensor q, Tensor k_cache, Tensor page_table, Tensor "
        "token_to_req, Tensor visible_blocks, int? num_columns=None, float? "
        "score_scale=None) -> Tensor");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KPOOL
  m.def("kpool_fwht_quant_fp8(Tensor q) -> (Tensor, Tensor)");
  m.def("kpool_compress_and_write_cache(Tensor(a!) kv_cache, Tensor slot_k, "
        "Tensor slot_score, Tensor ape, Tensor loc, int pool_size, Tensor? "
        "write_mask, bool round_scale, bool return_compressed, bool "
        "write_cache) -> (Tensor?, Tensor?)");
  m.def("kpool_compress_prefill_and_write_cache(Tensor(a!) kv_cache, Tensor "
        "key, Tensor gate_score, Tensor ape, Tensor slot_mapping, int "
        "pool_size, bool round_scale) -> ()");
  m.def("kpool_seed_tail_cache(Tensor(a!) tail_kv_cache, Tensor key, Tensor "
        "gate_score, Tensor tslot, int kpool) -> ()");
  m.def("kpool_decode_update_and_write_cache(Tensor(a!) kv_cache, Tensor(b!) "
        "tail_kv_cache, Tensor tail_slot_mapping, Tensor key, Tensor "
        "slot_score, Tensor ape, Tensor slot_mapping, Tensor positions, int "
        "pool_size, bool round_scale) -> ()");
  m.def("kpool_expand_pools_and_append_tail(Tensor pool_ids, Tensor seq_lens, "
        "int pool_size) -> Tensor");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE_GEMM
  m.def("moe_gemm(Tensor A, Tensor B, Tensor? a_scale, Tensor? b_scale, "
        "Tensor? bias, Tensor(a!) output, Tensor m_counts, int N, int K, int "
        "num_experts, int uniform_m, int mid_tiling, int memory_config, int "
        "activation=0, int num_tokens=-1, int decode=-1, Tensor(b!)? "
        "out_scale=None, Tensor? out_scale_desc=None, int out_scale_rule=0) "
        "-> Tensor(a!)");
  m.def("moe_prepack_b(Tensor b, bool e4m3_activations=False, bool "
        "int8_activations=False, bool gate_up=False) -> Tensor");
  m.def("_moe_memory_config(int device_index) -> int");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GATED_MLA_GEMM
  m.def("gated_mla_gemm(Tensor x, Tensor weight, Tensor atten_out) -> Tensor");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ROUTER_GEMM
  m.def("router_gemm_bf16x2(Tensor A, Tensor B_high, Tensor B_low, float "
        "scale) -> Tensor");
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D)
  m.def("causal_conv1d_prepare_weight(Tensor weight, Tensor(a!) "
        "weight_tap_major) -> ()");
  m.def("causal_conv1d_varlen_fwd(Tensor[] x, Tensor(a!)[] out, Tensor "
        "weight_tap_major, Tensor? bias, Tensor(b!)? conv_states, Tensor "
        "query_start_loc, Tensor? cache_indices, Tensor? has_initial_state, "
        "int num_tokens, bool silu, int pad_slot_id) -> ()");
  m.def("causal_conv1d_varlen_update(Tensor[] x, Tensor(a!)[] out, Tensor "
        "weight_tap_major, Tensor? bias, Tensor(b!) conv_state, Tensor? "
        "conv_state_indices, bool silu, int pad_slot_id) -> ()");
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_CONV3D)
  m.def(
      "conv3d_cl_fwd(Tensor x, Tensor w, Tensor? bias, Tensor(a!) out, int kd, "
      "int padding, Tensor? x_prev, int zero_frames, Tensor? residual) -> ()");
  m.def("conv3d_cf_fwd(Tensor x, Tensor w, Tensor? bias, Tensor(a!) out, int "
        "kd, int padding, Tensor? x_prev, int zero_frames) -> ()");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ACTIVATION
  m.def("swiglu_dynamic_quant(Tensor tokens, Tensor smooth_scale, Tensor? "
        "expert_ids, Tensor(a!) quant_tokens, Tensor(b!) per_token_scale, "
        "Tensor? expert_scale_desc=None, int group_size=0) -> ()");
  m.def("scale_dynamic_quant_forward(Tensor input, Tensor smooth_scale, "
        "Tensor(a!) out, Tensor(b!) per_token_scale) -> ()");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
  m.def("moe_scatter_dynamic_quant(Tensor selected_experts, Tensor "
        "moe_weights, Tensor(a!) token_to_scatter_offset, Tensor(b!) "
        "experts_token_count, Tensor(c!) experts_token_start, Tensor "
        "hidden_states, Tensor experts_smooth_scale, Tensor(d!) "
        "scatter_tokens, Tensor(e!) scatter_per_token_scale, Tensor(f!) "
        "scatter_tokens_offset, Tensor(g!) compact_slot_workspace, Tensor(h!) "
        "compact_counter_workspace, int shared_experts_num) -> ()");
  m.def(
      "moe_permute(Tensor hidden_states, Tensor topk_ids, Tensor? expert_map, "
      "Tensor? a_scale, int num_experts, int num_local_experts, Tensor(a!) "
      "permuted_hidden_states, Tensor(f!)? permuted_a_scale, Tensor(b!) "
      "m_counts, Tensor(c!) inv_permuted_idx, Tensor(d!) permuted_idx, "
      "Tensor(e!) workspace, Tensor(g!)? expert_scale_desc) -> ()");
  m.def("moe_unpermute(Tensor permuted_hidden_states, Tensor topk_weights, "
        "Tensor inv_permuted_idx, Tensor(a!) output, bool accumulate) -> ()");
  m.def("moe_a_scale_desc(Tensor m_counts, int total_rows, int scale_k, int "
        "scale_bytes, Tensor(a!) expert_scale_desc) -> ()");
  m.def("moe_pack_a_scales(Tensor a_scale, Tensor m_counts, Tensor(a!) out, "
        "Tensor(b!) expert_scale_desc) -> ()");
  m.def("moe_permute_workspace_size(int max_routes, int num_local_experts) -> "
        "int");
  m.def("moe_softmax_topk(Tensor(a!) topk_weights, Tensor(b!) topk_indices, "
        "Tensor gating_output, int softmax_func, bool renormalize, Tensor? "
        "bias) -> ()");
  m.def(
      "megamoe_decode(Tensor x, Tensor(e!) logits, Tensor w13, Tensor "
      "w13_scale, Tensor w2, Tensor w2_scale, Tensor(a!) out, Tensor(b!) act, "
      "Tensor(c!) y, Tensor(d!) sync, bool renormalize, float "
      "routed_scaling_factor, int workers, Tensor? router_w=None, Tensor? "
      "shared_w13=None, Tensor? shared_w2=None, Tensor? shared_gate=None, "
      "Tensor? topk_ids=None, Tensor? topk_weights=None, Tensor? x_scale=None, "
      "float? swiglu_limit=None, Tensor? shared_w13_scale=None, Tensor? "
      "shared_w2_scale=None, Tensor? router_bias=None, int expert_start=0, "
      "Tensor? router_x=None, int shared_mod=0, int shared_rem=0, Tensor? "
      "shared_expert=None, int router_scoring=-1, bool clamp_shared=True, "
      "Tensor? is_padding=None, Tensor? bias13=None, Tensor? bias2=None, bool "
      "is_per_expert=False) -> ()");
  m.def("megamoe_kernel_check() -> (str[], int[], int[], int[], int[])");
#endif

#if defined(DEEPKLOX_ENABLED_BSA_Q64)
  m.def("bsa64_attn(Tensor q, Tensor k, Tensor v, Tensor(a!) o, bool "
        "nhd=False, float sparsity=0.0, int head_chunk_size=0, bool "
        "optimize_runs=False, bool route_optimized=True, bool "
        "validate_metadata=True, int route_block_size=64) -> ()");
  m.def(
      "bsa64_attn_scaled(Tensor q, Tensor k, Tensor v, Tensor(a!) o, bool nhd, "
      "float sparsity, int exp_q, int exp_k, int exp_v, int head_chunk_size=0, "
      "bool optimize_runs=False, bool route_optimized=True, bool "
      "validate_metadata=True, int route_block_size=64) -> ()");
  m.def("bsa64_metadata_fwd(Tensor q, Tensor k, Tensor v, Tensor indices, "
        "Tensor counts, Tensor(a!) o, bool nhd=False, int head_chunk_size=0, "
        "int route_block_size=64) -> ()");
  m.def("bsa64_routing(Tensor q, Tensor k, bool nhd=False, float sparsity=0.0, "
        "bool route_optimized=True, int route_block_size=64) -> Tensor[]");
  m.def("bsa64_prepare(Tensor q, Tensor k, Tensor v, bool nhd=False, float "
        "sparsity=0.0, bool route_optimized=True, int route_block_size=64) -> "
        "Tensor[]");
  m.def("bsa64_attn_prepared(Tensor q_quant, Tensor k_quant, Tensor v_quant, "
        "Tensor counts, Tensor indices, Tensor(a!) o, bool nhd, int "
        "seq_len_kv, float scale_q, float scale_k, float scale_v, int "
        "route_block_size=64) -> ()");
  m.def("bsa64_prepare_sage_qrow_k16(Tensor q, Tensor k, Tensor v, bool "
        "nhd=False, int compute_block_size=64, Tensor? tile_dest=None) -> "
        "Tensor[]");
  m.def("bsa64_encode_runs(Tensor counts, Tensor indices) -> Tensor");
  m.def("bsa64_short_tiles_remap(Tensor counts, Tensor indices, Tensor "
        "inverse, int full_tiles) -> Tensor");
  m.def("bsa64_short_tiles_last(int seq_len_qo, int seq_len_kv, int "
        "max_blocks) -> bool");
  m.def("bsa64_attn_prepared_sage(Tensor q_quant, Tensor k_quant, Tensor "
        "v_quant, Tensor q_scale, Tensor k_scale, Tensor v_scale, Tensor "
        "counts, Tensor indices, Tensor(a!) o, bool nhd, int seq_len_kv, bool "
        "optimize_runs=False, bool validate_metadata=False, int "
        "route_block_size=64, int compute_block_size=0, Tensor? "
        "encoded_runs=None, Tensor? tile_valid=None) -> ()");
#endif

#if defined(DEEPKLOX_ENABLED_BSA_BF16)
  m.def("bsa_bf16_attn(Tensor q, Tensor k, Tensor v, Tensor(a!) o, bool "
        "nhd=False, float sparsity=0.0, int head_chunk_size=0, bool "
        "validate_metadata=True, int route_block_size=128) -> ()");
  m.def("bsa_bf16_metadata_fwd(Tensor q, Tensor k, Tensor v, Tensor indices, "
        "Tensor counts, Tensor(a!) o, bool nhd=False, int head_chunk_size=0, "
        "int route_block_size=128, Tensor? tile_valid=None) -> ()");
  m.def("bsa_bf16_routing(Tensor q, Tensor k, bool nhd=False, float "
        "sparsity=0.0, int route_block_size=128) -> Tensor[]");
#endif

#if defined(DEEPKLOX_ENABLED_SPARGE)
  m.def("sparge_pool_sim(Tensor x, bool nhd, int block_size, Tensor mean, bool "
        "with_sim=True) -> Tensor[]");
#endif

#if defined(DEEPKLOX_ENABLED_BLOCK_SPARSE_FA)
  m.def("mha_xe3_prefill_block_shape(int head_dim, bool is_causal) -> int[]");
  m.def(
      "mha_xe3_prefill_block_sparse(Tensor q, Tensor k, Tensor v, Tensor(a!) "
      "out, Tensor(b!) softmax_lse, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
      "int max_seqlen_q, int max_seqlen_k, Tensor index, Tensor count, int "
      "k_block_size, float sm_scale, bool is_causal) -> ()");
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SAGEATTN
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V1)
  m.def("sageattn(Tensor q, Tensor k, Tensor v, Tensor(a!) o, int layout_code, "
        "bool is_causal, float softmax_scale, bool smooth_k, Tensor(b!) lse) "
        "-> ()");
  m.def(
      "sageattn_varlen(Tensor q, Tensor k, Tensor v, Tensor(a!) o, Tensor "
      "cu_seqlens_q, Tensor cu_seqlens_k, int max_seqlen_q, int max_seqlen_k, "
      "bool is_causal, float softmax_scale, bool smooth_k) -> ()");
  m.def("sageattn_v1_quantize(Tensor q, Tensor k, Tensor v, bool "
        "smooth_k=True, bool nhd=False) -> Tensor[]");
  m.def("sageattn_v1_attend(Tensor q_data, Tensor q_scale, Tensor k_data, "
        "Tensor k_scale, Tensor v_data, Tensor v_scale, Tensor(a!) o, int "
        "layout_code, bool is_causal, float softmax_scale, int seq_q, int "
        "seq_kv, Tensor(b!) lse) -> ()");
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
  m.def("sageattn_v2(Tensor q, Tensor k, Tensor v, Tensor(a!) o, int "
        "layout_code, bool is_causal, float softmax_scale, bool smooth_v, int "
        "precision, Tensor(b!) lse, Tensor qk_rotation_signs, Tensor? "
        "qk_rotation_mask=None, bool bf16_scores=False) -> ()");
  m.def("sageattn_mxfp8_quantize(Tensor x, int kind, bool nhd, int batch, int "
        "heads, int seq_len, int head_dim, bool rotate=False, Tensor? "
        "qk_rotation_signs=None, Tensor? qk_rotation_mask=None, bool "
        "smooth_v=False, int pad_to=1, Tensor? partner=None, int "
        "partner_heads=0, int partner_seq_len=0, bool interleave_keys=False) "
        "-> Tensor[]");
  m.def("sageattn_v2_mxfp8_attend(Tensor q_data, Tensor q_scale, Tensor "
        "k_data, Tensor k_scale, Tensor v_data, Tensor v_scale, Tensor v_mean, "
        "Tensor(a!) o, int layout_code, int heads_kv, int kv_seq_len, bool "
        "is_causal, float softmax_scale, bool smooth_v, bool "
        "bf16_scores=False, Tensor(b!)? lse=None) -> ()");
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
  m.def("sageattn_v3_hybrid(Tensor q, Tensor k, Tensor v, Tensor(a!) o, bool "
        "nhd, Tensor(b!) lse, int valid_kv_len=-1, bool hmt=False) -> ()");
  m.def("sageattn_v3_hybrid_quantize(Tensor q, Tensor k, Tensor v, bool nhd, "
        "bool hmt=False) -> Tensor[]");
  m.def("sageattn_v3_hybrid_prequant_accumulate(Tensor q_quant, Tensor "
        "q_scale, Tensor k_quant, Tensor k_scale, Tensor v_quant, Tensor "
        "v_scale, Tensor(a!) acc, Tensor(b!) acc_lse, bool first, bool nhd, "
        "Tensor(c!) out, int kv_seq_len=-1) -> ()");
  m.def("sageattn_v3_hybrid_block_shape(int head_dim) -> int[]");
  m.def("sageattn_v3_hybrid_block_sparse(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) o, bool nhd, Tensor(b!) lse, Tensor index, Tensor count, "
        "int k_block_size, bool hmt) -> ()");
  m.def("sageattn_v3_hybrid_attend(Tensor q_quant, Tensor q_scale, Tensor "
        "k_quant, Tensor k_scale, Tensor v_quant, Tensor v_scale, Tensor(a!) "
        "out, bool nhd, Tensor(b!)? lse=None, int kv_seq_len=-1) -> ()");
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
  m.def("sageattn_v3(Tensor q, Tensor k, Tensor v, Tensor(a!) o, bool nhd, "
        "Tensor(b!) lse, bool hmt=False, bool bf16_scores=False) -> ()");
  m.def("sageattn_v3_quantize(Tensor q, Tensor k, Tensor v, bool nhd, bool "
        "hmt=False, bool bf16_scores=False) -> Tensor[]");
  m.def("sageattn_v3_prequant_accumulate(Tensor q_quant, Tensor q_scale, "
        "Tensor k_quant, Tensor k_scale, Tensor v_quant, Tensor v_scale, "
        "Tensor(a!) acc, Tensor(b!) acc_lse, bool first, bool nhd, Tensor(c!) "
        "out, int kv_seq_len=-1, bool bf16_scores=False) -> ()");
  m.def("sageattn_v3_block_shape(int head_dim) -> int[]");
  m.def("sageattn_v3_block_sparse(Tensor q, Tensor k, Tensor v, Tensor(a!) o, "
        "bool nhd, Tensor(b!) lse, Tensor index, Tensor count, int "
        "k_block_size, bool bf16_scores=False) -> ()");
  m.def("sageattn_mxfp4_quantize(Tensor x, int kind, bool nhd, int batch, int "
        "heads, int seq_len, int head_dim, int transform=0, Tensor? "
        "partner=None, int partner_seq_len=0, bool interleave_keys=True) -> "
        "Tensor[]");
  m.def("sageattn_v3_attend(Tensor q_quant, Tensor q_scale, Tensor k_quant, "
        "Tensor k_scale, Tensor v_quant, Tensor v_scale, Tensor(a!) out, bool "
        "nhd, Tensor(b!)? lse=None, int kv_seq_len=-1, bool bf16_scores=False) "
        "-> ()");
#endif
#if defined(DEEPKLOX_ENABLED_SAGE_MX_QUANT)
  m.def("sageattn_mx_qk_quantize(Tensor q, Tensor k, bool nhd, int batch, int "
        "heads, int seq_q, int seq_kv, int head_dim, bool hmt=False, int "
        "kv_src_seq_len=-1) -> Tensor[]");
  m.def("sageattn_mx_v_quantize(Tensor v, bool nhd, int batch, int heads, int "
        "seq_len, int head_dim, int pad_to=64, int kv_src_seq_len=-1) -> "
        "Tensor[]");
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_PHYBRID)
  m.def(
      "sageattn_phhybrid(Tensor q, Tensor k, Tensor v, bool nhd=False, int "
      "outlier_heads=1, str main_head_method=\"fp8\", float "
      "dynamic_ratio=-1.0, int dynamic_kmin=0, int dynamic_kmax=0, str "
      "fp8_scale_mode=\"per_head\", bool? hmt=None, str outlier_mode=\"k\", *, "
      "str fallback_backend=\"bf16\", str fallback_qk_rotation=\"rh128\", bool "
      "fallback_smooth_v=True, Tensor? fallback_rotation_signs=None, Tensor? "
      "fallback_rotation_mask=None, bool bf16_scores=False) -> Tensor");
#endif
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GDN
  m.def(
      "chunk_gated_delta_rule(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens, "
      "Tensor? g_or_a, Tensor? beta_or_b, Tensor(a!)? initial_state, Tensor? "
      "initial_state_indices, Tensor(b!)? out_, Tensor(b!)? output_state_, "
      "Tensor(d!)? state_checkpoints_, Tensor? checkpoint_cu_starts_, float "
      "scale, bool output_final_state, int checkpoint_every_n_tokens, bool "
      "use_qk_l2norm_in_kernel, bool use_fused_gdn_gating, Tensor? A_log, "
      "Tensor? dt_bias, float softplus_beta, float softplus_threshold, bool "
      "use_fused_gated_rmsnorm, Tensor? output_gate, Tensor? norm_weight, "
      "float norm_eps, str norm_activation, Tensor? cu_seqlens_cpu, str "
      "launch_mode) -> Tensor(b!)[]");
  m.def(
      "gated_delta_rule_decode(Tensor q, Tensor k, Tensor v, Tensor(a!)? "
      "state, Tensor? A_log, Tensor a, Tensor? dt_bias, Tensor b, Tensor(a!)? "
      "out_, Tensor(a!)? initial_state, Tensor? initial_state_indices, Tensor? "
      "output_state_indices, float scale, bool use_qk_l2norm, bool "
      "use_fused_gated_rmsnorm, Tensor? output_gate, Tensor? norm_weight, "
      "float norm_eps, str norm_activation) -> Tensor(a!)[]");
  m.def(
      "gated_delta_rule_decode_with_conv(Tensor x, Tensor weight, Tensor? "
      "bias, str activation, Tensor(a!) conv_state, Tensor A_log, Tensor a, "
      "Tensor dt_bias, Tensor b, Tensor(b!) initial_state, Tensor "
      "cache_indices, "
      "Tensor(c!)? out_, int num_k_heads, int num_v_heads, int head_k_dim, "
      "int head_v_dim, float scale, Tensor? weight_tap_major) -> Tensor(c!)[]");
  m.def("gated_delta_rule_mtp(Tensor q, Tensor k, Tensor v, Tensor(a!) "
        "initial_state, Tensor initial_state_indices, Tensor? A_log, Tensor a, "
        "Tensor? dt_bias, Tensor b, Tensor(a!)? out_, Tensor(c!)? "
        "intermediate_states_buffer, Tensor? ssm_state_indices, Tensor? "
        "output_state_indices, Tensor? cu_seqlens, float scale, bool "
        "use_qk_l2norm, bool disable_state_update, bool "
        "use_fused_gated_rmsnorm, Tensor? output_gate, Tensor? norm_weight, "
        "float norm_eps, str norm_activation) -> Tensor(a!)[]");
  m.def("gated_delta_rule_verify(Tensor q, Tensor k, Tensor v, Tensor(a!) "
        "state, Tensor state_slots, Tensor? A_log, Tensor a, Tensor? dt_bias, "
        "Tensor b, Tensor(b!)? out_, Tensor(c!)? verify_state, Tensor? "
        "log_slots, Tensor? num_replay, Tensor? cu_seqlens, float scale, bool "
        "use_qk_l2norm) -> Tensor(b!)");
  m.def("gated_delta_rule_verify_state_size(int num_v_heads, int head_v_dim) "
        "-> int");
  m.def("fused_gdn_gating(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, "
        "float softplus_beta, float softplus_threshold) -> Tensor[]");
  m.def("causal_conv1d_fn(Tensor x, Tensor weight, Tensor? bias, str "
        "activation, Tensor(a!)? conv_states, Tensor? cache_indices, Tensor? "
        "has_initial_state, Tensor query_start_loc, bool apply_qkv_split, int "
        "num_q_heads, int num_k_heads, int num_v_heads, int head_q_dim, int "
        "head_k_dim, int head_v_dim, bool apply_l2norm, float l2norm_eps, "
        "Tensor? query_start_loc_cpu, Tensor? weight_tap_major) -> Tensor[]");
  m.def("chunk_gated_delta_rule_with_conv(Tensor x, Tensor weight, Tensor? "
        "bias, str activation, Tensor(a!) conv_states, Tensor? cache_indices, "
        "Tensor? has_initial_state, Tensor query_start_loc, Tensor mixed_ba, "
        "Tensor A_log, Tensor dt_bias, Tensor(b!)? initial_state, Tensor(c!)? "
        "out_, Tensor(c!)? output_state_, int num_k_heads, int num_v_heads, "
        "int head_k_dim, int head_v_dim, float scale, float softplus_beta, "
        "float softplus_threshold, bool conv_in_chunk_kernels, bool round_v, "
        "Tensor? query_start_loc_cpu, Tensor? weight_tap_major, str "
        "launch_mode) -> Tensor(c!)[]");
  m.def("causal_conv1d_update(Tensor x, Tensor(a!) conv_state, Tensor weight, "
        "Tensor? bias, str activation, Tensor? conv_state_indices, Tensor? "
        "num_accepted_tokens, Tensor? query_start_loc, bool apply_qkv_split, "
        "int num_q_heads, int num_k_heads, int num_v_heads, int head_q_dim, "
        "int head_k_dim, int head_v_dim, bool apply_l2norm, float l2norm_eps, "
        "Tensor? weight_tap_major) -> Tensor[]");
#endif
}

namespace {
// The schema only has int64; reject values the kernel argument cannot hold.
template <typename T> T checked_narrow(int64_t value, const char *name) {
  TORCH_CHECK(value >= std::numeric_limits<T>::min() &&
                  value <= std::numeric_limits<T>::max(),
              name, " is out of range: ", value);
  return static_cast<T>(value);
}
} // namespace

TORCH_LIBRARY_IMPL(deepklox, CompositeExplicitAutograd, m) {
  m.impl("is_xe3p", [](int64_t device_index) -> bool {
    return is_xe3p_arch(
        checked_narrow<at::DeviceIndex>(device_index, "device_index"));
  });

#ifdef DEEPKLOX_ENABLED_KERNELS_KDA
  m.impl("kda_flashkda_built", &FLASH_NAMESPACE::flash_kda_built);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE_GEMM
  m.impl("_moe_memory_config", &FLASH_NAMESPACE::moe_xe3::moe_memory_config);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
  m.impl("moe_permute_workspace_size",
         &FLASH_NAMESPACE::moe_permute_workspace_size);
  m.impl("megamoe_kernel_check", []() {
    auto rows = FLASH_NAMESPACE::megamoe_kernel_check();
    std::vector<std::string> names;
    std::vector<int64_t> spills, max_wgs, wg_sizes, fixed_grfs;
    names.reserve(rows.size());
    spills.reserve(rows.size());
    max_wgs.reserve(rows.size());
    wg_sizes.reserve(rows.size());
    fixed_grfs.reserve(rows.size());
    for (auto &r : rows) {
      names.push_back(std::move(std::get<0>(r)));
      spills.push_back(std::get<1>(r));
      max_wgs.push_back(std::get<2>(r));
      wg_sizes.push_back(std::get<3>(r));
      fixed_grfs.push_back(std::get<4>(r));
    }
    return std::make_tuple(std::move(names), std::move(spills),
                           std::move(max_wgs), std::move(wg_sizes),
                           std::move(fixed_grfs));
  });
#endif

#if defined(DEEPKLOX_ENABLED_BSA_Q64)
  m.impl("bsa64_short_tiles_last", &FLASH_NAMESPACE::bsa64_short_tiles_last);
#endif

#if defined(DEEPKLOX_ENABLED_BLOCK_SPARSE_FA)
  m.impl("mha_xe3_prefill_block_shape",
         &FLASH_NAMESPACE::mha_xe3_prefill_block_shape);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SAGEATTN
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
  m.impl("sageattn_v3_hybrid_block_shape",
         &FLASH_NAMESPACE::sageattn_v3_hybrid_block_shape);
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
  m.impl("sageattn_v3_block_shape",
         &FLASH_NAMESPACE::sageattn_v3_pure_block_shape);
#endif
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GDN
  m.impl("gated_delta_rule_verify_state_size",
         &FLASH_NAMESPACE::gated_delta_rule_verify_state_size);
#endif
}

TORCH_LIBRARY_IMPL(deepklox, XPU, m) {
#ifdef DEEPKLOX_ENABLED_KERNELS_NORM
  m.impl("grouped_gemma_rmsnorm", &::grouped_gemma_rmsnorm);
  m.impl("add_rms_norm_dynamic_quant_forward",
         [](const at::Tensor &input, const at::Tensor &residual,
            const at::Tensor &weight, const at::Tensor &smooth_scale,
            at::Tensor &out, at::Tensor &per_token_scale,
            at::Tensor &residual_out, at::Tensor &normed_out, double eps) {
           FLASH_NAMESPACE::add_rms_norm_dynamic_quant_forward(
               input, residual, weight, smooth_scale, out, per_token_scale,
               residual_out, normed_out, eps);
         });
  m.impl("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
         [](const at::Tensor &q_in, const at::Tensor &kv, at::Tensor &k_cache,
            const at::Tensor &slot_mapping, const at::Tensor &position_ids,
            const at::Tensor &cos_sin_cache, int64_t q_head_padded, double eps,
            int64_t cache_block_size, bool apply_q_norm, bool kv_mxfp8,
            bool apply_q_rope, bool is_q_interleaved) {
           return ::fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
               q_in, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
               q_head_padded, eps, cache_block_size, apply_q_norm, kv_mxfp8,
               apply_q_rope, is_q_interleaved);
         });
  m.impl("fused_add_layer_norm_quant",
         [](at::Tensor &x, const at::Tensor &y, const at::Tensor &gate,
            const at::Tensor &weight, const at::Tensor &bias, double eps) {
           auto res = FLASH_NAMESPACE::fused_add_layer_norm_quant(
               x, y, gate, weight, bias, eps);
           return std::make_tuple(std::move(res[0]), std::move(res[1]),
                                  std::move(res[2]));
         });
  m.impl("add_rms_norm_mxfp4_quant",
         [](const at::Tensor &x, const std::optional<at::Tensor> &residual,
            const at::Tensor &weight, double eps, bool return_normed) {
           auto out = FLASH_NAMESPACE::add_rms_norm_mxfp4_quant(
               x, residual, weight, eps, return_normed);
           std::vector<std::optional<at::Tensor>> result(out.begin(),
                                                         out.end());
           if (!return_normed)
             result[2] = std::nullopt;
           return result;
         });
  m.impl("fused_norm_rope_quant",
         [](const at::Tensor &qkv, const at::Tensor &q_weight,
            const at::Tensor &k_weight, const at::Tensor &cos_sin,
            double epsilon, const std::optional<at::Tensor> &positions,
            const std::string &ring_precision, bool smooth_v,
            const std::optional<std::string> &qk_rotation,
            int64_t rotation_seed, const std::optional<int64_t> &valid_kv_len) {
           return FLASH_NAMESPACE::fused_norm_rope_quant(
               qkv, q_weight, k_weight, cos_sin, epsilon, positions,
               ring_precision, smooth_v, qk_rotation, rotation_seed,
               valid_kv_len);
         });
  m.impl("head_rms_norm_forward", [](at::Tensor &x, const at::Tensor &gamma,
                                     int64_t start, int64_t count, double eps) {
    FLASH_NAMESPACE::head_rms_norm_forward(x, gamma, start, count, eps);
  });
  m.impl("head_rms_norm_dynamic_quant_forward",
         [](const at::Tensor &token_data, const at::Tensor &norm_weight,
            const at::Tensor &smooth_scale, double eps,
            const std::optional<at::ScalarType> &out_dtype) {
           return FLASH_NAMESPACE::head_rms_norm_dynamic_quant_forward(
               token_data, norm_weight, smooth_scale, eps,
               out_dtype.value_or(at::ScalarType::Char));
         });
  m.impl("qk_rms_norm_forward",
         [](const at::Tensor &x, const at::Tensor &q_weight,
            const at::Tensor &k_weight, int64_t q_head_num, int64_t kv_head_num,
            int64_t qk_head_dim, int64_t v_head_dim, double eps) {
           return FLASH_NAMESPACE::qk_rms_norm_forward(
               x, q_weight, k_weight, q_head_num, kv_head_num, qk_head_dim,
               v_head_dim, eps);
         });
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_MHA_DECODE) ||                            \
    defined(DEEPKLOX_ENABLED_KERNELS_MHA_PREFILL) ||                           \
    defined(DEEPKLOX_ENABLED_KERNELS_MLA_DECODE)
  m.impl("fwd", &FLASH_NAMESPACE::fwd_fa3);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL
  m.impl("sparse_prefill_fwd",
         [](const at::Tensor &q, const at::Tensor &kv,
            const at::Tensor &indices, double sm_scale, int64_t d_v,
            const std::optional<at::Tensor> &attn_sink,
            const std::optional<at::Tensor> &topk_length,
            const std::optional<at::Tensor> &out, bool return_softmax_lse,
            const std::optional<at::Tensor> &extra_kv,
            const std::optional<at::Tensor> &extra_indices,
            const std::optional<at::Tensor> &extra_topk_length,
            const std::optional<at::Tensor> &lse) {
           return FLASH_NAMESPACE::flash_mla_sparse_attn_prefill_interface(
               q, kv, indices, static_cast<float>(sm_scale),
               checked_narrow<int>(d_v, "d_v"), attn_sink, topk_length, out,
               return_softmax_lse, extra_kv, extra_indices, extra_topk_length,
               lse);
         });
  m.impl("mla_window_prefill_fwd",
         &FLASH_NAMESPACE::flash_mla_window_prefill_interface);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE
  m.impl("sparse_decode_fwd",
         [](const at::Tensor &q, const at::Tensor &kv,
            const at::Tensor &indices,
            const std::optional<at::Tensor> &topk_length,
            const std::optional<at::Tensor> &attn_sink,
            const std::optional<at::Tensor> &out,
            const std::optional<at::Tensor> &tile_scheduler_metadata,
            const std::optional<at::Tensor> &scheduler_num_splits,
            const std::optional<int64_t> &num_splits,
            const std::optional<at::Tensor> &extra_kv,
            const std::optional<at::Tensor> &extra_indices,
            const std::optional<at::Tensor> &extra_topk_length,
            int64_t head_dim_v, double softmax_scale, bool return_softmax_lse,
            const std::optional<at::Tensor> &lse) {
           auto sched_meta = tile_scheduler_metadata;
           auto sched_splits = scheduler_num_splits;
           return FLASH_NAMESPACE::flash_mla_sparse_attn_decode_interface(
               q, kv, indices, topk_length, attn_sink, out, sched_meta,
               sched_splits, num_splits, extra_kv, extra_indices,
               extra_topk_length, checked_narrow<int>(head_dim_v, "head_dim_v"),
               static_cast<float>(softmax_scale), return_softmax_lse, lse);
         });
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MQA_LOGITS
  m.impl("fp8_fp4_mqa_logits",
         [](const at::Tensor &q_data, const std::optional<at::Tensor> &q_scale,
            const at::Tensor &kv_data, const at::Tensor &kv_scale,
            const at::Tensor &weights, const at::Tensor &cu_seqlen_ks,
            const at::Tensor &cu_seqlen_ke, bool clean_logits,
            int64_t max_seqlen_k, at::ScalarType logits_dtype) {
           return FLASH_NAMESPACE::fp8_fp4_mqa_logits(
               std::make_tuple(q_data, q_scale),
               std::make_tuple(kv_data, kv_scale), weights, cu_seqlen_ks,
               cu_seqlen_ke, clean_logits, max_seqlen_k, logits_dtype);
         });
  m.impl("get_paged_mqa_logits_metadata",
         &FLASH_NAMESPACE::get_paged_mqa_logits_metadata);
  m.impl("fp8_fp4_paged_mqa_logits",
         [](const at::Tensor &q_data, const std::optional<at::Tensor> &q_scale,
            const at::Tensor &kv_cache, const at::Tensor &weights,
            const at::Tensor &context_lens, const at::Tensor &block_tables,
            const at::Tensor &schedule_metadata, int64_t max_model_len,
            bool clean_logits, at::ScalarType logits_dtype,
            const std::optional<at::Tensor> &indices) {
           return FLASH_NAMESPACE::fp8_fp4_paged_mqa_logits(
               std::make_tuple(q_data, q_scale), kv_cache, weights,
               context_lens, block_tables, schedule_metadata, max_model_len,
               clean_logits, logits_dtype, indices);
         });
  m.impl("fp8_mqa_logits", &FLASH_NAMESPACE::fp8_mqa_logits);
  m.impl("fp8_paged_mqa_logits", &FLASH_NAMESPACE::fp8_paged_mqa_logits);
  m.impl("get_sparse_mqa_logits_metadata",
         &FLASH_NAMESPACE::get_sparse_mqa_logits_metadata);
  m.impl("fp8_fp4_sparse_mqa_logits",
         [](const at::Tensor &q_data, const std::optional<at::Tensor> &q_scale,
            const at::Tensor &kv_data, const at::Tensor &kv_scale,
            const at::Tensor &weights, const at::Tensor &metadata,
            int64_t num_max_sparse_blocks, int64_t sparse_block_kv,
            bool use_unaligned_ks) {
           return FLASH_NAMESPACE::fp8_fp4_sparse_mqa_logits(
               std::make_tuple(q_data, q_scale),
               std::make_tuple(kv_data, kv_scale), weights, metadata,
               num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks);
         });
  m.impl("get_paged_sparse_mqa_logits_metadata",
         &FLASH_NAMESPACE::get_paged_sparse_mqa_logits_metadata);
  m.impl("fp8_fp4_paged_sparse_mqa_logits",
         [](const at::Tensor &q_data, const std::optional<at::Tensor> &q_scale,
            const at::Tensor &fused_kv_cache, const at::Tensor &weights,
            const at::Tensor &metadata, int64_t num_max_sparse_blocks,
            int64_t sparse_block_kv) {
           return FLASH_NAMESPACE::fp8_fp4_paged_sparse_mqa_logits(
               std::make_tuple(q_data, q_scale), fused_kv_cache, weights,
               metadata, num_max_sparse_blocks, sparse_block_kv);
         });
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MHC
  m.impl("mhc_pre", &::mhc_pre);
  m.impl("mhc_pre_delayed", &::mhc_pre_delayed);
  m.impl("mhc_pre_gemm", &::mhc_pre_gemm);
  m.impl("mhc_post", &::mhc_post);
  m.impl("hc_head_fused", &::hc_head_fused);
  m.impl("mhc_prepare_fn", &::mhc_prepare_fn);
  m.impl("mhc_fused_post_pre", &::mhc_fused_post_pre);
  m.impl("mhc_fused_post_pre_delayed", &::mhc_fused_post_pre_delayed);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_IHC
  m.impl("ihc_pre", &::ihc_pre);
  m.impl("ihc_post", &::ihc_post);
  m.impl("ihc_head", &::ihc_head);
  m.impl("ihc_fused_post_pre", &::ihc_fused_post_pre);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KDA
  m.impl("kda_prefill", &::kda_prefill);
#ifdef DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D
  m.impl("kda_prefill_with_conv", &::kda_prefill_with_conv);
#endif
  m.impl("kda_mask_state_indices", &::kda_mask_state_indices);
  m.impl("kda_decode", &::kda_decode);
  m.impl("kda_mtp", &::kda_mtp);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_HC
  m.impl("hc_silu", &::hc_silu);
  m.impl("hc_gate_mix", &::hc_gate_mix);
  m.impl("hc_combine", &::hc_combine);
  m.impl("hc_combine_norm", &::hc_combine_norm);
  m.impl("hc_up_gate_mix", &::hc_up_gate_mix);
  m.impl("hc_combine_down", &::hc_combine_down);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_PLE
  m.impl("ple_gate", &::ple_gate);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_QSA
  m.impl("qsa_prepare_xpu",
         [](const at::Tensor &a0, const at::Tensor &a1, const at::Tensor &a2,
            const at::Tensor &a3, const at::Tensor &a4, const at::Tensor &a5,
            double a6, at::Tensor a7, at::Tensor a8, const at::Tensor &a9,
            const at::Tensor &a10, const at::Tensor &a11, const at::Tensor &a12,
            at::Tensor a13, const at::Tensor &a14, const at::Tensor &a15,
            int64_t a16, const std::optional<at::IntArrayRef> &a17,
            const std::optional<int64_t> &a18, const at::Tensor &a19,
            const at::Tensor &a20, const at::Tensor &a21, double a22,
            at::Tensor a23, const at::Tensor &a24, double a25, double a26) {
           std::optional<std::vector<int64_t>> a17_vec;
           if (a17.has_value()) {
             a17_vec.emplace(a17->begin(), a17->end());
           }
           return FLASH_NAMESPACE::qsa_prepare_xpu(
               a0, a1, a2, a3, a4, a5, a6, std::move(a7), std::move(a8), a9,
               a10, a11, a12, std::move(a13), a14, a15, a16, a17_vec, a18, a19,
               a20, a21, a22, std::move(a23), a24, a25, a26);
         });
  m.impl("qsa_mqa_paged_fp8", &FLASH_NAMESPACE::qsa_mqa_paged_fp8);
  m.impl("qsa_sparse_paged_attention",
         &FLASH_NAMESPACE::qsa_sparse_paged_attention);
  m.impl("qsa_sparse_paged_attention_blocks",
         &FLASH_NAMESPACE::qsa_sparse_paged_attention_blocks);
  m.impl("qsa_mqa_paged", &FLASH_NAMESPACE::qsa_mqa_paged);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_KPOOL
  m.impl("kpool_fwht_quant_fp8", &::kpool_fwht_quant_fp8);
  m.impl(
      "kpool_compress_and_write_cache",
      [](const at::Tensor &kv_cache, const at::Tensor &slot_k,
         const at::Tensor &slot_score, const at::Tensor &ape,
         const at::Tensor &loc, int64_t pool_size,
         const std::optional<at::Tensor> &write_mask, bool round_scale,
         bool return_compressed, bool write_cache) {
        auto [k, scale] = ::kpool_compress_and_write_cache(
            kv_cache, slot_k, slot_score, ape, loc, pool_size, write_mask,
            round_scale, return_compressed, write_cache);
        std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> result;
        if (return_compressed)
          result = {k, scale};
        return result;
      });
  m.impl("kpool_compress_prefill_and_write_cache",
         [](at::Tensor &kv_cache, const at::Tensor &key,
            const at::Tensor &gate_score, const at::Tensor &ape,
            const at::Tensor &slot_mapping, int64_t pool_size,
            bool round_scale) {
           ::kpool_compress_prefill_and_write_cache(kv_cache, key, gate_score,
                                                    ape, slot_mapping,
                                                    pool_size, round_scale);
         });
  m.impl("kpool_seed_tail_cache", [](at::Tensor &tail_kv_cache,
                                     const at::Tensor &key,
                                     const at::Tensor &gate_score,
                                     const at::Tensor &tslot, int64_t kpool) {
    ::kpool_seed_tail_cache(tail_kv_cache, key, gate_score, tslot, kpool);
  });
  m.impl("kpool_decode_update_and_write_cache",
         [](at::Tensor &kv_cache, at::Tensor &tail_kv_cache,
            const at::Tensor &tail_slot_mapping, const at::Tensor &key,
            const at::Tensor &slot_score, const at::Tensor &ape,
            const at::Tensor &slot_mapping, const at::Tensor &positions,
            int64_t pool_size, bool round_scale) {
           ::kpool_decode_update_and_write_cache(
               kv_cache, tail_kv_cache, tail_slot_mapping, key, slot_score, ape,
               slot_mapping, positions, pool_size, round_scale);
         });
  m.impl("kpool_expand_pools_and_append_tail",
         &::kpool_expand_pools_and_append_tail);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE_GEMM
  m.impl("moe_gemm", &FLASH_NAMESPACE::moe_gemm);
  m.impl("moe_prepack_b", &FLASH_NAMESPACE::moe_prepack_b);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GATED_MLA_GEMM
  m.impl("gated_mla_gemm", &FLASH_NAMESPACE::gated_mla_gemm);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ROUTER_GEMM
  m.impl("router_gemm_bf16x2", &FLASH_NAMESPACE::router_gemm_bf16x2);
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D)
  m.impl("causal_conv1d_prepare_weight",
         &FLASH_NAMESPACE::causal_conv1d_prepare_weight);
  m.impl("causal_conv1d_varlen_fwd",
         [](at::TensorList x, at::TensorList out,
            const at::Tensor &weight_tap_major,
            const std::optional<at::Tensor> &bias,
            const std::optional<at::Tensor> &conv_states,
            const at::Tensor &query_start_loc,
            const std::optional<at::Tensor> &cache_indices,
            const std::optional<at::Tensor> &has_initial_state,
            int64_t num_tokens, bool silu, int64_t pad_slot_id) {
           std::vector<at::Tensor> x_vec(x.begin(), x.end());
           std::vector<at::Tensor> out_vec(out.begin(), out.end());
           FLASH_NAMESPACE::causal_conv1d_varlen_fwd(
               x_vec, out_vec, weight_tap_major, bias, conv_states,
               query_start_loc, cache_indices, has_initial_state, num_tokens,
               silu, pad_slot_id);
         });
  m.impl("causal_conv1d_varlen_update",
         [](at::TensorList x, at::TensorList out,
            const at::Tensor &weight_tap_major,
            const std::optional<at::Tensor> &bias, at::Tensor &conv_state,
            const std::optional<at::Tensor> &conv_state_indices, bool silu,
            int64_t pad_slot_id) {
           std::vector<at::Tensor> x_vec(x.begin(), x.end());
           std::vector<at::Tensor> out_vec(out.begin(), out.end());
           FLASH_NAMESPACE::causal_conv1d_varlen_update(
               x_vec, out_vec, weight_tap_major, bias, conv_state,
               conv_state_indices, silu, pad_slot_id);
         });
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_CONV3D)
  m.impl("conv3d_cl_fwd", &FLASH_NAMESPACE::conv3d_cl_fwd);
  m.impl("conv3d_cf_fwd", &FLASH_NAMESPACE::conv3d_cf_fwd);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_ACTIVATION
  m.impl("swiglu_dynamic_quant", &FLASH_NAMESPACE::swiglu_dynamic_quant);
  m.impl("scale_dynamic_quant_forward",
         &FLASH_NAMESPACE::scale_dynamic_quant_forward);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_MOE
  m.impl("moe_scatter_dynamic_quant",
         &FLASH_NAMESPACE::moe_scatter_dynamic_quant);
  m.impl("moe_permute", &FLASH_NAMESPACE::moe_permute);
  m.impl("moe_unpermute", &FLASH_NAMESPACE::moe_unpermute);
  m.impl("moe_a_scale_desc", &FLASH_NAMESPACE::moe_a_scale_desc);
  m.impl("moe_pack_a_scales", &FLASH_NAMESPACE::moe_pack_a_scales);
  m.impl("moe_softmax_topk",
         [](at::Tensor &topk_weights, at::Tensor &topk_indices,
            at::Tensor &gating_output, int64_t softmax_func, bool renormalize,
            const std::optional<at::Tensor> &bias) {
           FLASH_NAMESPACE::moe_softmax_topk(
               topk_weights, topk_indices, gating_output,
               checked_narrow<int>(softmax_func, "softmax_func"), renormalize,
               bias);
         });
  m.impl("megamoe_decode", &FLASH_NAMESPACE::megamoe_decode);
#endif

#if defined(DEEPKLOX_ENABLED_BSA_Q64)
  m.impl("bsa64_attn", &FLASH_NAMESPACE::bsa64_attn_fwd);
  m.impl("bsa64_attn_scaled", &FLASH_NAMESPACE::bsa64_attn_fwd_scaled);
  m.impl("bsa64_metadata_fwd", &FLASH_NAMESPACE::bsa64_metadata_fwd);
  m.impl("bsa64_routing", &FLASH_NAMESPACE::bsa64_routing);
  m.impl("bsa64_prepare", &FLASH_NAMESPACE::bsa64_prepare);
  m.impl("bsa64_attn_prepared", &FLASH_NAMESPACE::bsa64_attn_prepared);
  m.impl("bsa64_prepare_sage_qrow_k16",
         &FLASH_NAMESPACE::bsa64_prepare_sage_qrow_k16);
  m.impl("bsa64_encode_runs", &FLASH_NAMESPACE::bsa64_encode_runs);
  m.impl("bsa64_short_tiles_remap", &FLASH_NAMESPACE::bsa64_short_tiles_remap);
  m.impl("bsa64_attn_prepared_sage",
         &FLASH_NAMESPACE::bsa64_attn_prepared_sage);
#endif

#if defined(DEEPKLOX_ENABLED_BSA_BF16)
  m.impl("bsa_bf16_attn", &FLASH_NAMESPACE::bsa_bf16_attn_fwd);
  m.impl("bsa_bf16_metadata_fwd", &FLASH_NAMESPACE::bsa_bf16_metadata_fwd);
  m.impl("bsa_bf16_routing", &FLASH_NAMESPACE::bsa_bf16_routing);
#endif

#if defined(DEEPKLOX_ENABLED_SPARGE)
  m.impl("sparge_pool_sim", &FLASH_NAMESPACE::sparge_pool_sim);
#endif

#if defined(DEEPKLOX_ENABLED_BLOCK_SPARSE_FA)
  m.impl("mha_xe3_prefill_block_sparse",
         &FLASH_NAMESPACE::mha_xe3_prefill_block_sparse_fwd);
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SAGEATTN
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V1)
  m.impl("sageattn", [](const at::Tensor &q, const at::Tensor &k,
                        const at::Tensor &v, at::Tensor &o, int64_t layout_code,
                        bool is_causal, double softmax_scale, bool smooth_k,
                        at::Tensor lse) {
    FLASH_NAMESPACE::sageattn_fwd(
        q, k, v, o, checked_narrow<int>(layout_code, "layout"), is_causal,
        static_cast<float>(softmax_scale), smooth_k, std::move(lse));
  });
  m.impl("sageattn_varlen",
         [](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
            at::Tensor &o, const at::Tensor &cu_seqlens_q,
            const at::Tensor &cu_seqlens_k, int64_t max_seqlen_q,
            int64_t max_seqlen_k, bool is_causal, double softmax_scale,
            bool smooth_k) {
           FLASH_NAMESPACE::sageattn_varlen_fwd(
               q, k, v, o, cu_seqlens_q, cu_seqlens_k,
               checked_narrow<int>(max_seqlen_q, "max_seqlen_q"),
               checked_narrow<int>(max_seqlen_k, "max_seqlen_k"), is_causal,
               static_cast<float>(softmax_scale), smooth_k);
         });
  m.impl("sageattn_v1_quantize", &FLASH_NAMESPACE::sageattn_v1_quantize);
  m.impl("sageattn_v1_attend",
         [](const at::Tensor &q_data, const at::Tensor &q_scale,
            const at::Tensor &k_data, const at::Tensor &k_scale,
            const at::Tensor &v_data, const at::Tensor &v_scale, at::Tensor &o,
            int64_t layout_code, bool is_causal, double softmax_scale,
            int64_t seq_q, int64_t seq_kv, at::Tensor lse) {
           FLASH_NAMESPACE::sageattn_v1_attend(
               q_data, q_scale, k_data, k_scale, v_data, v_scale, o,
               checked_narrow<int>(layout_code, "layout"), is_causal,
               static_cast<float>(softmax_scale), seq_q, seq_kv,
               std::move(lse));
         });
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
  m.impl("sageattn_v2",
         [](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
            at::Tensor &o, int64_t layout_code, bool is_causal,
            double softmax_scale, bool smooth_v, int64_t precision,
            at::Tensor lse, at::Tensor qk_rotation_signs,
            const std::optional<at::Tensor> &qk_rotation_mask,
            bool bf16_scores) {
           FLASH_NAMESPACE::sageattn_v2_fwd(
               q, k, v, o, checked_narrow<int>(layout_code, "layout"),
               is_causal, static_cast<float>(softmax_scale), smooth_v,
               precision, std::move(lse), std::move(qk_rotation_signs),
               qk_rotation_mask.value_or(at::Tensor()), bf16_scores);
         });
  m.impl("sageattn_mxfp8_quantize",
         [](const at::Tensor &x, int64_t kind, bool nhd, int64_t batch,
            int64_t heads, int64_t seq_len, int64_t head_dim, bool rotate,
            const std::optional<at::Tensor> &qk_rotation_signs,
            const std::optional<at::Tensor> &qk_rotation_mask, bool smooth_v,
            int64_t pad_to, const std::optional<at::Tensor> &partner,
            int64_t partner_heads, int64_t partner_seq_len,
            bool interleave_keys) {
           return FLASH_NAMESPACE::sageattn_mxfp8_quantize(
               x, kind, nhd, batch, heads, seq_len, head_dim, rotate,
               qk_rotation_signs.value_or(at::Tensor()),
               qk_rotation_mask.value_or(at::Tensor()), smooth_v, pad_to,
               partner, partner_heads, partner_seq_len, interleave_keys);
         });
  m.impl("sageattn_v2_mxfp8_attend",
         [](const at::Tensor &q_data, const at::Tensor &q_scale,
            const at::Tensor &k_data, const at::Tensor &k_scale,
            const at::Tensor &v_data, const at::Tensor &v_scale,
            const at::Tensor &v_mean, at::Tensor &o, int64_t layout_code,
            int64_t heads_kv, int64_t kv_seq_len, bool is_causal,
            double softmax_scale, bool smooth_v, bool bf16_scores,
            const std::optional<at::Tensor> &lse) {
           FLASH_NAMESPACE::sageattn_v2_mxfp8_attend_fwd(
               q_data, q_scale, k_data, k_scale, v_data, v_scale, v_mean, o,
               layout_code, heads_kv, kv_seq_len, is_causal,
               static_cast<float>(softmax_scale), smooth_v, bf16_scores,
               lse.value_or(at::Tensor()));
         });
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
  m.impl("sageattn_v3_hybrid", &FLASH_NAMESPACE::sageattn_v3_hybrid_fwd);
  m.impl("sageattn_v3_hybrid_quantize",
         &FLASH_NAMESPACE::sageattn_v3_hybrid_quantize_fwd);
  m.impl("sageattn_v3_hybrid_prequant_accumulate",
         &FLASH_NAMESPACE::sageattn_v3_hybrid_prequant_accumulate_fwd);
  m.impl("sageattn_v3_hybrid_block_sparse",
         &FLASH_NAMESPACE::sageattn_v3_hybrid_block_sparse_fwd);
  m.impl("sageattn_v3_hybrid_attend",
         [](const at::Tensor &q_quant, const at::Tensor &q_scale,
            const at::Tensor &k_quant, const at::Tensor &k_scale,
            const at::Tensor &v_quant, const at::Tensor &v_scale,
            at::Tensor &out, bool nhd, const std::optional<at::Tensor> &lse,
            int64_t kv_seq_len) {
           FLASH_NAMESPACE::sageattn_v3_hybrid_attend_fwd(
               q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, out, nhd,
               lse.value_or(at::Tensor()), kv_seq_len);
         });
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
  m.impl("sageattn_v3", &FLASH_NAMESPACE::sageattn_v3_pure_fwd);
  m.impl("sageattn_v3_quantize",
         &FLASH_NAMESPACE::sageattn_v3_pure_quantize_fwd);
  m.impl("sageattn_v3_prequant_accumulate",
         &FLASH_NAMESPACE::sageattn_v3_pure_prequant_accumulate_fwd);
  m.impl("sageattn_v3_block_sparse",
         &FLASH_NAMESPACE::sageattn_v3_pure_block_sparse_fwd);
  m.impl("sageattn_mxfp4_quantize", &FLASH_NAMESPACE::sageattn_mxfp4_quantize);
  m.impl("sageattn_v3_attend",
         [](const at::Tensor &q_quant, const at::Tensor &q_scale,
            const at::Tensor &k_quant, const at::Tensor &k_scale,
            const at::Tensor &v_quant, const at::Tensor &v_scale,
            at::Tensor &out, bool nhd, const std::optional<at::Tensor> &lse,
            int64_t kv_seq_len, bool bf16_scores) {
           FLASH_NAMESPACE::sageattn_v3_pure_attend_fwd(
               q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, out, nhd,
               lse.value_or(at::Tensor()), kv_seq_len, bf16_scores);
         });
#endif
#if defined(DEEPKLOX_ENABLED_SAGE_MX_QUANT)
  m.impl("sageattn_mx_qk_quantize",
         [](const at::Tensor &q, const at::Tensor &k, bool nhd, int64_t batch,
            int64_t heads, int64_t seq_q, int64_t seq_kv, int64_t head_dim,
            bool hmt, int64_t kv_src_seq_len) {
           return FLASH_NAMESPACE::sageattn_mx_qk_quantize(
               q, k, nhd, batch, heads, seq_q, seq_kv, head_dim, hmt, nullptr,
               kv_src_seq_len);
         });
  m.impl("sageattn_mx_v_quantize", [](const at::Tensor &v, bool nhd,
                                      int64_t batch, int64_t heads,
                                      int64_t seq_len, int64_t head_dim,
                                      int64_t pad_to, int64_t kv_src_seq_len) {
    return FLASH_NAMESPACE::sageattn_mx_v_quantize(v, nhd, batch, heads,
                                                   seq_len, head_dim, pad_to,
                                                   nullptr, kv_src_seq_len);
  });
#endif
#if defined(DEEPKLOX_ENABLED_SAGEATTN_PHYBRID)
  m.impl("sageattn_phhybrid", &FLASH_NAMESPACE::sageattn_phhybrid_fwd);
#endif
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_GDN
  m.impl("chunk_gated_delta_rule",
         [](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
            const at::Tensor &cu_seqlens,
            const std::optional<at::Tensor> &g_or_a,
            const std::optional<at::Tensor> &beta_or_b,
            const std::optional<at::Tensor> &initial_state,
            const std::optional<at::Tensor> &initial_state_indices,
            const std::optional<at::Tensor> &out_,
            const std::optional<at::Tensor> &output_state_,
            const std::optional<at::Tensor> &state_checkpoints_,
            const std::optional<at::Tensor> &checkpoint_cu_starts_,
            double scale, bool output_final_state,
            int64_t checkpoint_every_n_tokens, bool use_qk_l2norm_in_kernel,
            bool use_fused_gdn_gating, const std::optional<at::Tensor> &A_log,
            const std::optional<at::Tensor> &dt_bias, double softplus_beta,
            double softplus_threshold, bool use_fused_gated_rmsnorm,
            const std::optional<at::Tensor> &output_gate,
            const std::optional<at::Tensor> &norm_weight, double norm_eps,
            const std::string &norm_activation,
            const std::optional<at::Tensor> &cu_seqlens_cpu,
            const std::string &launch_mode) {
           at::Tensor q_mut = q;
           auto g_or_a_mut = g_or_a;
           auto beta_or_b_mut = beta_or_b;
           auto init_state_mut = initial_state;
           auto init_idx_mut = initial_state_indices;
           auto out_mut = out_;
           auto out_state_mut = output_state_;
           auto ckpt_mut = state_checkpoints_;
           auto ckpt_starts_mut = checkpoint_cu_starts_;
           auto a_log_mut = A_log;
           auto dt_bias_mut = dt_bias;
           auto out_gate_mut = output_gate;
           auto norm_w_mut = norm_weight;
           return FLASH_NAMESPACE::chunk_gated_delta_rule(
               q_mut, k, v, cu_seqlens, g_or_a_mut, beta_or_b_mut,
               init_state_mut, init_idx_mut, out_mut, out_state_mut, ckpt_mut,
               ckpt_starts_mut, static_cast<float>(scale), output_final_state,
               checked_narrow<int>(checkpoint_every_n_tokens,
                                   "checkpoint_every_n_tokens"),
               use_qk_l2norm_in_kernel, use_fused_gdn_gating, a_log_mut,
               dt_bias_mut, static_cast<float>(softplus_beta),
               static_cast<float>(softplus_threshold), use_fused_gated_rmsnorm,
               out_gate_mut, norm_w_mut, norm_eps, norm_activation,
               cu_seqlens_cpu, launch_mode);
         });
  m.impl("gated_delta_rule_decode",
         [](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
            const std::optional<at::Tensor> &state,
            const std::optional<at::Tensor> &A_log, const at::Tensor &a,
            const std::optional<at::Tensor> &dt_bias, const at::Tensor &b,
            const std::optional<at::Tensor> &out_,
            const std::optional<at::Tensor> &initial_state,
            const std::optional<at::Tensor> &initial_state_indices,
            const std::optional<at::Tensor> &output_state_indices, double scale,
            bool use_qk_l2norm, bool use_fused_gated_rmsnorm,
            const std::optional<at::Tensor> &output_gate,
            const std::optional<at::Tensor> &norm_weight, double norm_eps,
            const std::string &norm_activation) {
           at::Tensor q_mut = q;
           auto state_mut = state;
           auto a_log_mut = A_log;
           auto dt_bias_mut = dt_bias;
           auto out_mut = out_;
           auto init_state_mut = initial_state;
           auto init_idx_mut = initial_state_indices;
           auto out_idx_mut = output_state_indices;
           auto out_gate_mut = output_gate;
           auto norm_w_mut = norm_weight;
           return FLASH_NAMESPACE::gated_delta_rule_decode(
               q_mut, k, v, state_mut, a_log_mut, a, dt_bias_mut, b, out_mut,
               init_state_mut, init_idx_mut, out_idx_mut,
               static_cast<float>(scale), use_qk_l2norm,
               use_fused_gated_rmsnorm, out_gate_mut, norm_w_mut, norm_eps,
               norm_activation);
         });
  m.impl("gated_delta_rule_decode_with_conv",
         &FLASH_NAMESPACE::gated_delta_rule_decode_with_conv);
  m.impl("gated_delta_rule_mtp",
         [](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
            const at::Tensor &initial_state,
            const at::Tensor &initial_state_indices,
            const std::optional<at::Tensor> &A_log, const at::Tensor &a,
            const std::optional<at::Tensor> &dt_bias, const at::Tensor &b,
            const std::optional<at::Tensor> &out_,
            const std::optional<at::Tensor> &intermediate_states_buffer,
            const std::optional<at::Tensor> &ssm_state_indices,
            const std::optional<at::Tensor> &output_state_indices,
            const std::optional<at::Tensor> &cu_seqlens, double scale,
            bool use_qk_l2norm, bool disable_state_update,
            bool use_fused_gated_rmsnorm,
            const std::optional<at::Tensor> &output_gate,
            const std::optional<at::Tensor> &norm_weight, double norm_eps,
            const std::string &norm_activation) {
           at::Tensor q_mut = q;
           at::Tensor init_state_mut = initial_state;
           auto a_log_mut = A_log;
           auto dt_bias_mut = dt_bias;
           auto out_mut = out_;
           auto inter_mut = intermediate_states_buffer;
           auto ssm_idx_mut = ssm_state_indices;
           auto out_idx_mut = output_state_indices;
           auto cu_mut = cu_seqlens;
           auto out_gate_mut = output_gate;
           auto norm_w_mut = norm_weight;
           return FLASH_NAMESPACE::gated_delta_rule_mtp(
               q_mut, k, v, init_state_mut, initial_state_indices, a_log_mut, a,
               dt_bias_mut, b, out_mut, inter_mut, ssm_idx_mut, out_idx_mut,
               cu_mut, static_cast<float>(scale), use_qk_l2norm,
               disable_state_update, use_fused_gated_rmsnorm, out_gate_mut,
               norm_w_mut, norm_eps, norm_activation);
         });
  m.impl("gated_delta_rule_verify",
         [](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
            const at::Tensor &state, const at::Tensor &state_slots,
            const std::optional<at::Tensor> &A_log, const at::Tensor &a,
            const std::optional<at::Tensor> &dt_bias, const at::Tensor &b,
            const std::optional<at::Tensor> &out_,
            const std::optional<at::Tensor> &verify_state,
            const std::optional<at::Tensor> &log_slots,
            const std::optional<at::Tensor> &num_replay,
            const std::optional<at::Tensor> &cu_seqlens, double scale,
            bool use_qk_l2norm) {
           at::Tensor state_mut = state;
           auto out_mut = out_;
           return FLASH_NAMESPACE::gated_delta_rule_verify(
               q, k, v, state_mut, state_slots, A_log, a, dt_bias, b, out_mut,
               verify_state, log_slots, num_replay, cu_seqlens, scale,
               use_qk_l2norm);
         });
  m.impl("fused_gdn_gating",
         [](const at::Tensor &A_log, const at::Tensor &a, const at::Tensor &b,
            const at::Tensor &dt_bias, double softplus_beta,
            double softplus_threshold) {
           return FLASH_NAMESPACE::fused_gdn_gating(
               A_log, a, b, dt_bias, static_cast<float>(softplus_beta),
               static_cast<float>(softplus_threshold));
         });
  m.impl("causal_conv1d_fn", &FLASH_NAMESPACE::causal_conv1d_fn);
  m.impl("chunk_gated_delta_rule_with_conv",
         [](const at::Tensor &x, const at::Tensor &weight,
            const std::optional<at::Tensor> &bias,
            const std::string &activation, const at::Tensor &conv_states,
            const std::optional<at::Tensor> &cache_indices,
            const std::optional<at::Tensor> &has_initial_state,
            const at::Tensor &query_start_loc, const at::Tensor &mixed_ba,
            const at::Tensor &A_log, const at::Tensor &dt_bias,
            const std::optional<at::Tensor> &initial_state,
            const std::optional<at::Tensor> &out_,
            const std::optional<at::Tensor> &output_state_, int64_t num_k_heads,
            int64_t num_v_heads, int64_t head_k_dim, int64_t head_v_dim,
            double scale, double softplus_beta, double softplus_threshold,
            bool conv_in_chunk_kernels, bool round_v,
            const std::optional<at::Tensor> &query_start_loc_cpu,
            const std::optional<at::Tensor> &weight_tap_major,
            const std::string &launch_mode) {
           at::Tensor conv_states_mut = conv_states;
           return FLASH_NAMESPACE::chunk_gated_delta_rule_with_conv(
               x, weight, bias, activation, conv_states_mut, cache_indices,
               has_initial_state, query_start_loc, mixed_ba, A_log, dt_bias,
               initial_state, out_, output_state_, num_k_heads, num_v_heads,
               head_k_dim, head_v_dim, scale, softplus_beta, softplus_threshold,
               conv_in_chunk_kernels, round_v, query_start_loc_cpu,
               weight_tap_major, launch_mode);
         });
  m.impl("causal_conv1d_update",
         [](const at::Tensor &x, const at::Tensor &conv_state,
            const at::Tensor &weight, const std::optional<at::Tensor> &bias,
            const std::string &activation,
            const std::optional<at::Tensor> &conv_state_indices,
            const std::optional<at::Tensor> &num_accepted_tokens,
            const std::optional<at::Tensor> &query_start_loc,
            bool apply_qkv_split, int64_t num_q_heads, int64_t num_k_heads,
            int64_t num_v_heads, int64_t head_q_dim, int64_t head_k_dim,
            int64_t head_v_dim, bool apply_l2norm, double l2norm_eps,
            const std::optional<at::Tensor> &weight_tap_major) {
           at::Tensor conv_state_mut = conv_state;
           return FLASH_NAMESPACE::causal_conv1d_update(
               x, conv_state_mut, weight, bias, activation, conv_state_indices,
               num_accepted_tokens, query_start_loc, apply_qkv_split,
               num_q_heads, num_k_heads, num_v_heads, head_q_dim, head_k_dim,
               head_v_dim, apply_l2norm, l2norm_eps, weight_tap_major);
         });
#endif
}

// The kernels have no backward: skip autograd so that outputs carry no grad_fn.
// Must stay after every TORCH_LIBRARY m.def.
TORCH_LIBRARY_IMPL(deepklox, Autograd, m) {
  const std::string prefix = "deepklox::";
  for (const auto &op : c10::Dispatcher::singleton().getAllOpNames()) {
    if (op.name.rfind(prefix, 0) == 0) {
      m.impl(op.name.substr(prefix.size()).c_str(),
             torch::CppFunction::makeFallthrough());
    }
  }
}

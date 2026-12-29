# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
__version__ = "0.1.0"

# Load PyTorch's shared libraries before importing the native extension.
import torch as _torch

from . import _C
from .flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache
from .flash_mla_interface import (
    flash_mla_sparse_fwd,
    flash_mla_window_prefill,
    flash_mla_with_kvcache,
)
from .gated_mla_gemm_interface import gated_mla_gemm
from .ihc_interface import ihc_fused_post_pre, ihc_head, ihc_post, ihc_pre
from .mhc_interface import (
    hc_head_fused,
    mhc_fused_post_pre,
    mhc_fused_post_pre_delayed,
    mhc_post,
    mhc_pre,
    mhc_prepare_fn,
    mhc_pre_delayed,
)
from .kda_interface import kda_prefill_with_conv, kda_decode, kda_mtp, kda_prefill
from .kpool_interface import (
    kpool_compress_and_write_cache,
    kpool_compress_prefill_and_write_cache,
    kpool_decode_update_and_write_cache,
    kpool_expand_pools_and_append_tail,
    kpool_fwht_quant_fp8,
    kpool_seed_tail_cache,
)
from .moe_gemm_interface import moe_gemm
from .moe_weights import prepack_moe_weights_xe3
from .moe_layout import (
    LAYOUT_REGISTRY_VERSION,
    LayoutPair,
    LayoutTag,
    TaggedTensor,
    TileGeometry,
    choose_layout,
    convert_weight_scale_layout,
    describe_layout,
    layout_geometry,
    layout_shape,
    query_supported_layouts,
    standard_layout,
)
from .moe_scatter_dynamic_quant_interface import moe_scatter_dynamic_quant
from .moe_permute_interface import (
    MoEPermuteWorkspace,
    moe_a_scale_desc,
    moe_pack_a_scales,
    moe_permute,
    moe_unpermute,
)
from .moe_softmax_topk_interface import moe_softmax_topk
from .megamoe_interface import MAX_TOKENS as MEGAMOE_MAX_TOKENS
from .megamoe_interface import W16_MAX_TOKENS as MEGAMOE_W16_MAX_TOKENS
from .megamoe_interface import (
    MegaMOEWorkspace,
    check_router_bias,
    megamoe_decode,
    megamoe_decode_mxfp4,
    megamoe_kernel_check,
    megamoe_pack_shared_expert,
    megamoe_supported,
    megamoe_workspace,
)
from .scale_dynamic_quant_interface import scale_dynamic_quant_forward
from .qsa_interface import qsa_prepare_xpu, qsa_mqa_paged_fp8
from .norm_interface import (
    grouped_gemma_rmsnorm,
    add_rms_norm_dynamic_quant_forward,
    add_rms_norm_mxfp4_quant,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_norm_rope_quant,
    fused_add_layer_norm_quant,
    head_rms_norm_dynamic_quant_forward,
    head_rms_norm_forward,
    qk_rms_norm_forward,
)
from .mqa_logits_interface import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    fp8_mqa_logits,
    fp8_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    get_sparse_mqa_logits_metadata,
    fp8_fp4_sparse_mqa_logits,
    get_paged_sparse_mqa_logits_metadata,
    fp8_fp4_paged_sparse_mqa_logits,
)

from .hc_interface import (
    hc_combine,
    hc_combine_down,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix,
)
from .ple_interface import ple_gate

# The QSA kernels (csrc/qsa) own the public QSA names, matching the upstream
# Triton wrappers that vLLM calls; qsa_sparse_paged_attention takes bf16 or
# float8_e4m3fn KV caches.
from .qsa_interface import (
    qsa_mqa_paged,
    qsa_sparse_paged_attention,
    qsa_sparse_paged_attention_blocks,
)

from .sageattn_interface import (
    sageattn,
    sageattn_attention,
    sageattn_format_info,
    sageattn_formats,
    sageattn_quantize,
    sageattn_quantized,
    sageattn_v3,
    sageattn_v3_hybrid,
    sageattn_v3_hybrid_prequant_accumulate,
    sageattn_v3_hybrid_quantize,
    sageattn_v3_prequant_accumulate,
    sageattn_v3_quantize,
    sageattn_varlen,
)
from .phhybrid_interface import sageattn_phhybrid

from .bsa_interface import (
    BSA,
    bsa_attention,
)

from .sparge_interface import (
    block_sparse_attn,
    sparge_attn,
    sparge_route,
)

from .moe_gemm_interface import (
    moe_gemm,
)

from .gated_mla_gemm_interface import (
    gated_mla_gemm,
)

from .router_gemm_interface import (
    router_gemm_bf16x2,
    split_fp32_to_bf16x2,
)

from .activation_interface import (
    swiglu_dynamic_quant,
)

from .mhc_interface import (
    mhc_pre,
    mhc_pre_delayed,
    mhc_pre_gemm,
    mhc_post,
    hc_head_fused,
    mhc_fused_post_pre,
    mhc_fused_post_pre_delayed,
)

from .ihc_interface import (
    ihc_pre,
    ihc_post,
    ihc_head,
    ihc_fused_post_pre,
)

from .conv3d_interface import (
    conv3d_cf,
    conv3d_cf_prepare_weight,
    conv3d_cf_supported,
    conv3d_cl,
    conv3d_cl_prepare_weight,
    conv3d_cl_supported,
)
from .causal_conv1d_interface import (
    causal_conv1d_prepare_weight,
    causal_conv1d_varlen,
    causal_conv1d_varlen_update,
    kda_causal_conv1d,
)

from .gdn_interface import (
    GDN_PREFILL_CHECKPOINT_ALIGNMENT,
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_with_conv,
    fused_gdn_gating,
    gated_delta_rule_decode,
    gated_delta_rule_decode_with_conv,
    gated_delta_rule_mtp,
    gated_delta_rule_prepare_verify_tensor,
    gated_delta_rule_verify,
    gated_delta_rule_verify_state_size,
    prepack_causal_conv1d_weight,
)

__all__ = [
    "fused_norm_rope_quant",
    "fused_add_layer_norm_quant",
    "add_rms_norm_dynamic_quant_forward",
    "add_rms_norm_mxfp4_quant",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "head_rms_norm_dynamic_quant_forward",
    "head_rms_norm_forward",
    "qk_rms_norm_forward",
    "qsa_prepare_xpu",
    "qsa_mqa_paged_fp8",
    "conv3d_cf",
    "conv3d_cf_prepare_weight",
    "conv3d_cf_supported",
    "conv3d_cl",
    "conv3d_cl_prepare_weight",
    "conv3d_cl_supported",
    "causal_conv1d_prepare_weight",
    "causal_conv1d_varlen",
    "causal_conv1d_varlen_update",
    "kda_causal_conv1d",
    "GDN_PREFILL_CHECKPOINT_ALIGNMENT",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_with_conv",
    "fused_gdn_gating",
    "gated_delta_rule_decode",
    "gated_delta_rule_decode_with_conv",
    "gated_delta_rule_mtp",
    "gated_delta_rule_prepare_verify_tensor",
    "gated_delta_rule_verify",
    "gated_delta_rule_verify_state_size",
    "prepack_causal_conv1d_weight",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "flash_mla_sparse_fwd",
    "flash_mla_window_prefill",
    "flash_mla_with_kvcache",
    "fp8_fp4_mqa_logits",
    "fp8_fp4_paged_mqa_logits",
    "get_paged_mqa_logits_metadata",
    "get_sparse_mqa_logits_metadata",
    "fp8_fp4_sparse_mqa_logits",
    "get_paged_sparse_mqa_logits_metadata",
    "fp8_fp4_paged_sparse_mqa_logits",
    "fp8_mqa_logits",
    "fp8_paged_mqa_logits",
    "qsa_mqa_paged",
    "qsa_sparse_paged_attention",
    "qsa_sparse_paged_attention_blocks",
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_down",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "hc_up_gate_mix",
    "ple_gate",
    "moe_gemm",
    "LAYOUT_REGISTRY_VERSION",
    "LayoutPair",
    "LayoutTag",
    "TaggedTensor",
    "TileGeometry",
    "choose_layout",
    "convert_weight_scale_layout",
    "describe_layout",
    "layout_geometry",
    "layout_shape",
    "query_supported_layouts",
    "standard_layout",
    "prepack_moe_weights_xe3",
    "moe_scatter_dynamic_quant",
    "MoEPermuteWorkspace",
    "moe_a_scale_desc",
    "moe_pack_a_scales",
    "moe_permute",
    "moe_unpermute",
    "moe_softmax_topk",
    "megamoe_decode",
    "megamoe_decode_mxfp4",
    "megamoe_pack_shared_expert",
    "megamoe_supported",
    "check_router_bias",
    "megamoe_kernel_check",
    "megamoe_workspace",
    "MegaMOEWorkspace",
    "MEGAMOE_MAX_TOKENS",
    "MEGAMOE_W16_MAX_TOKENS",
    "scale_dynamic_quant_forward",
    "gated_mla_gemm",
    "router_gemm_bf16x2",
    "split_fp32_to_bf16x2",
    "swiglu_dynamic_quant",
    "sageattn",
    "sageattn_v3",
    "sageattn_phhybrid",
    "sageattn_v3_hybrid",
    "sageattn_v3_hybrid_prequant_accumulate",
    "sageattn_v3_hybrid_quantize",
    "sageattn_v3_prequant_accumulate",
    "sageattn_v3_quantize",
    "sageattn_varlen",
    # quant / compute split
    "sageattn_quantized",
    "sageattn_quantize",
    "sageattn_attention",
    "sageattn_formats",
    "sageattn_format_info",
    "bsa_attention",
    "BSA",
    "block_sparse_attn",
    "sparge_attn",
    "sparge_route",
    "mhc_pre",
    "mhc_prepare_fn",
    "mhc_pre_delayed",
    "mhc_pre_gemm",
    "mhc_post",
    "hc_head_fused",
    "mhc_fused_post_pre",
    "mhc_fused_post_pre_delayed",
    "ihc_pre",
    "ihc_post",
    "ihc_head",
    "ihc_fused_post_pre",
    "kda_prefill_with_conv",
    "kda_prefill",
    "kda_decode",
    "kda_mtp",
    "kpool_fwht_quant_fp8",
    "kpool_compress_and_write_cache",
    "kpool_compress_prefill_and_write_cache",
    "kpool_seed_tail_cache",
    "kpool_decode_update_and_write_cache",
    "kpool_expand_pools_and_append_tail",
]

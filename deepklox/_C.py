# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Native operator loader and backward-compatible ``deepklox._C`` shim.

All DeepKLOX native operators are registered with the PyTorch dispatcher via
``TORCH_LIBRARY(deepklox, ...)`` in ``libdeepklox_ops.so`` without linking
against ``libpython`` or ``libtorch_python``.
"""

from pathlib import Path
import warnings

import torch

_OPS_LIB = Path(__file__).with_name("libdeepklox_ops.so")
if not _OPS_LIB.is_file():
    raise ImportError(f"DeepKLOX native library not found: {_OPS_LIB}")

torch.ops.load_library(str(_OPS_LIB))


def _head_rms_norm_forward(x, gamma, norm_head_start, norm_head_num, eps):
    from . import norm_interface

    return norm_interface.head_rms_norm_forward(
        x, gamma, norm_head_start, norm_head_num, eps
    )


def _fp8_fp4_mqa_logits(
    q,
    kv,
    weights,
    cu_seqlen_ks,
    cu_seqlen_ke,
    clean_logits,
    max_seqlen_k,
    logits_dtype,
):
    q_data, q_scale = q
    kv_data, kv_scale = kv
    return torch.ops.deepklox.fp8_fp4_mqa_logits(
        q_data,
        q_scale,
        kv_data,
        kv_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits,
        max_seqlen_k,
        logits_dtype,
    )


def _fp8_fp4_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits,
    logits_dtype,
    indices,
):
    q_data, q_scale = q
    return torch.ops.deepklox.fp8_fp4_paged_mqa_logits(
        q_data,
        q_scale,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits,
        logits_dtype,
        indices,
    )


def _fp8_fp4_sparse_mqa_logits(
    q,
    kv,
    weights,
    metadata,
    num_max_sparse_blocks,
    sparse_block_kv,
    use_unaligned_ks,
):
    q_data, q_scale = q
    kv_data, kv_scale = kv
    return torch.ops.deepklox.fp8_fp4_sparse_mqa_logits(
        q_data,
        q_scale,
        kv_data,
        kv_scale,
        weights,
        metadata,
        num_max_sparse_blocks,
        sparse_block_kv,
        use_unaligned_ks,
    )


def _fp8_fp4_paged_sparse_mqa_logits(
    q,
    fused_kv_cache,
    weights,
    metadata,
    num_max_sparse_blocks,
    sparse_block_kv,
):
    q_data, q_scale = q
    return torch.ops.deepklox.fp8_fp4_paged_sparse_mqa_logits(
        q_data,
        q_scale,
        fused_kv_cache,
        weights,
        metadata,
        num_max_sparse_blocks,
        sparse_block_kv,
    )


def _fused_add_layer_norm_quant(*args, **kwargs):
    return list(torch.ops.deepklox.fused_add_layer_norm_quant(*args, **kwargs))


def _megamoe_kernel_check():
    names, spills, max_wgs, wg_sizes, fixed_grfs = (
        torch.ops.deepklox.megamoe_kernel_check()
    )
    return list(zip(names, spills, max_wgs, wg_sizes, fixed_grfs))


_CUSTOM_SHIMS = {
    "fused_add_layer_norm_quant": _fused_add_layer_norm_quant,
    "head_rms_norm_forward": _head_rms_norm_forward,
    "fp8_fp4_mqa_logits": _fp8_fp4_mqa_logits,
    "fp8_fp4_paged_mqa_logits": _fp8_fp4_paged_mqa_logits,
    "fp8_fp4_sparse_mqa_logits": _fp8_fp4_sparse_mqa_logits,
    "fp8_fp4_paged_sparse_mqa_logits": _fp8_fp4_paged_sparse_mqa_logits,
    "megamoe_kernel_check": _megamoe_kernel_check,
}


def _registered_op_names():
    return frozenset(
        schema.name.split("::", 1)[1]
        for schema in torch._C._jit_get_all_schemas()
        if schema.name.startswith("deepklox::")
    )


def _build_legacy_attrs(registered):
    attrs = {}
    if "qsa_sparse_paged_attention" in registered:
        attrs["qsa_sparse_paged_attention_rounds_before_gate"] = True
    if "qsa_mqa_paged" in registered:
        attrs["qsa_mqa_paged_takes_visible"] = True
    if "megamoe_decode" in registered:
        attrs["megamoe_decode_mxfp4"] = getattr(torch.ops.deepklox, "megamoe_decode")
    return attrs


_REGISTERED_OPS = _registered_op_names()
_LEGACY_ATTRS = _build_legacy_attrs(_REGISTERED_OPS)


def __getattr__(name):
    if name in _REGISTERED_OPS:
        warnings.warn(
            f"deepklox._C.{name} is deprecated; use torch.ops.deepklox.{name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _CUSTOM_SHIMS.get(name, getattr(torch.ops.deepklox, name))
    if name in _LEGACY_ATTRS:
        warnings.warn(
            f"deepklox._C.{name} is deprecated; use the public deepklox API or "
            f"torch.ops.deepklox instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _LEGACY_ATTRS[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _REGISTERED_OPS | set(_LEGACY_ATTRS))

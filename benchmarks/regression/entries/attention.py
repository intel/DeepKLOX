# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Attention: MHA prefill, MLA (sparse prefill / sparse decode / dense decode), MQA logits.

CI build scope (ci/ci_env.sh) covers every smoke shape except mla_decode, which
is not in DEEPKLOX_ENABLED_KERNELS there: build it with
DEEPKLOX_ENABLED_KERNELS=...,mla_decode (docs/advanced_build_options.md).
"""

from ..entry import Entry

_MHA = "benchmarks.benchmark_flash_mha_prefill"
_MHA_FP8 = "benchmarks.benchmark_flash_mha_prefill_fp8"
_MLA = "benchmarks.benchmark_flash_mla"
_MQA = "benchmarks.benchmark_mqa_logits"
_SPARSE_MQA = "benchmarks.benchmark_sparse_mqa_logits"

_SEQS = ["1024", "2048", "4096", "8192", "16384", "32768"]
# Local (Hq, Hkv) per TP rank at D=128: Qwen3-class TP4, Hy3-class TP2, 64/8 at TP1.
_MHA_HEADS = [("16", "1"), ("32", "4"), ("64", "8")]
_MHA_CUSTOM = ["--model", "custom", "--batch-size", "1", "--head-dim", "128"]
_FP8_QUANT = ["--q-quant-type", "per_token_per_head", "--kv-quant-type", "per_tensor"]
_MHA_D256 = [
    "--model",
    "custom",
    "--batch-size",
    "8",
    "--seq-lens",
    "128",
    "--num-attention-heads",
    "64",
    "--num-key-value-heads",
    "4",
    "--head-dim",
    "256",
    "--page-size",
    "256",
]

# DeepSeek V3.2 (d_qk 576, d_v 512, topk 2048) and V4 (d_qk 512).
_V32 = ["--d-qk", "576", "--d-v", "512", "--topk", "2048"]
# DeepSeek V4.1 flash TP4 prefill of one 32K request: SWA window 128 on the
# MXFP8 cache plus CSA top-k 512 on the MXFP4 compressed cache, causal indices.
# Layers 2-19 compress by 2, layers 20-39 by 1.
_TPA_V41 = ["--kv-format", "v41", "--is-prefill", "--bs", "1", "--s-kv", "32768",
            "--topk", "128", "--extra-topk", "512", "--extra-kv-format", "mxfp4",
            "--sparse-indices", "causal"]
# vLLM today: both caches dequantized into one BF16 workspace for
# flash_mla_sparse_fwd, indices = compressed top-k then the SWA window.
_TPA_BF16 = ["--target", "flash_mla_sparse_fwd", "--sparse-indices", "causal",
             "--s-kv", "32768", "--d-qk", "512", "--d-v", "512", "--topk", "128",
             "--extra-topk", "512"]
_TPA_RATIOS = ["2", "1"]
# Token-parallel: the last of 4 ranks, 8K queries x 64 heads. Head-parallel:
# all 32K queries x 16 heads.
_TPA_SQ_HQ = [("8192", "64"), ("32768", "16")]
# GLM-5.3-Flash: kv_lora_rank 512, no RoPE; its fp8 cache is the V32_NO_ROPE_RAW layout.
_RAW512 = ["--d-qk", "512", "--d-v", "512", "--topk", "2048"]
# Partial lengths (topk_length < topk, 0 < extra_topk_length < extra_topk) for
# topk 128 + extra 512 shapes.
_PARTIAL_LENS = ["--custom-topk-length", "100", "--custom-extra-topk-length", "256"]

ENTRIES = [
    Entry(
        name="mha_prefill.bf16",
        group="mha_prefill",
        module=_MHA,
        tiers={
            "smoke": [["--model", "hy3-tp2"]],  # 3 cases: S 1K/4K/8K, Hq32/Hkv4
            "full": [[]] + [
                [*_MHA_CUSTOM, "--seq-lens", *_SEQS,
                 "--num-attention-heads", hq, "--num-key-value-heads", hkv]
                for hq, hkv in _MHA_HEADS
            ],
        },
    ),
    Entry(
        name="mha_prefill.fp8",
        group="mha_prefill",
        module=_MHA_FP8,
        tiers={
            "smoke": [["--model", "hy3-fp8-tp2"]],  # 3 cases
            "full": [[]] + [
                [*_MHA_CUSTOM, *_FP8_QUANT, "--seq-lens", *_SEQS,
                 "--num-attention-heads", hq, "--num-key-value-heads", hkv]
                for hq, hkv in _MHA_HEADS
            ] + [
                [*_MHA_CUSTOM, "--q-quant-type", "per_tensor",
                 "--kv-quant-type", "per_tensor", "--seq-lens", *_SEQS,
                 "--num-attention-heads", "32", "--num-key-value-heads", "4"],
            ],
        },
        unsupported_on={"xe3p": "MHA prefill per-token FP32 Q scales are unsupported"},
    ),
    Entry(
        name="mha_prefill.d256_bf16",
        group="mha_prefill",
        module=_MHA,
        tiers={
            "smoke": [[*_MHA_D256, causal] for causal in ("--causal", "--no-causal")]
        },
    ),
    Entry(
        name="mha_prefill.d256_fp8",
        group="mha_prefill",
        module=_MHA_FP8,
        tiers={
            "smoke": [
                [
                    *_MHA_D256,
                    causal,
                    "--q-quant-type",
                    "per_tensor",
                    "--kv-quant-type",
                    "per_tensor",
                    "--q-dtype",
                    dtype,
                    "--kv-dtype",
                    dtype,
                ]
                for dtype in ("float8_e4m3fn", "float8_e5m2")
                for causal in ("--causal", "--no-causal")
            ],
        },
    ),
    Entry(
        name="sparse_mla_prefill.fwd",
        group="sparse_mla_prefill",
        module=_MLA,
        tiers={
            "smoke": [
                # V4 flash TP4 (script defaults): 1 case.
                ["--target", "flash_mla_sparse_fwd"],
                # V3.2 TP2, bf16 KV and fp8 KV (is_prefill via flash_mla_with_kvcache): 2 cases.
                ["--target", "flash_mla_sparse_fwd", *_V32, "--h-q", "64",
                 "--prefill-kv", "both"],
                # GLM-5.3-Flash TP4: fp8 V32_NO_ROPE_RAW KV (512 B/token, d_qk 512) via
                # is_prefill: 1 case.
                ["--target", "flash_mla_sparse_fwd", *_RAW512, "--h-q", "16",
                 "--prefill-kv", "fp8"],
                # GLM-5.3-Flash P1 (1024-row prefill chunk of a 32K request) on
                # is_prefill over kpool rows 2051 wide, 256-token pages: 1 case.
                ["--case-set", "glm5.3-flash", "--case", "P1", "--entry", "prefill"],
            ],
            "full": [
                ["--s-q", "1024", "4096", "8192", "--s-kv", "8192",
                 "--h-q", "16", "64", "128", "--topk", "512"],
                [*_V32, "--s-q", "1024", "4096", "8192", "--s-kv", "8192", "32768",
                 "--h-q", "16", "64", "128", "--prefill-kv", "both"],
                [*_RAW512, "--s-q", "1024", "4096", "8192", "--s-kv", "8192", "32768",
                 "--h-q", "16", "64", "--prefill-kv", "fp8"],
                # GLM-5.3-Flash prefill chunks P1-P4 on is_prefill (4 runs).
                ["--case-set", "glm5.3-flash", "--case", "P1", "P2", "P3", "P4",
                 "--entry", "prefill"],
            ],
        },
    ),
    Entry(
        name="sparse_mla_prefill.tpa",
        group="sparse_mla_prefill",
        module=_MLA,
        tiers={
            "smoke": [
                # Token-parallel, ratio 2 and 1, V4.1 cache and BF16 workspace;
                # 1 case each.
                ["--target", "flash_mla_with_kvcache", *_TPA_V41, "--seq-q", "8192",
                 "--h-q", "64", "--compress-ratio", r]
                for r in _TPA_RATIOS
            ] + [
                [*_TPA_BF16, "--s-q", "8192", "--h-q", "64", "--compress-ratio", r]
                for r in _TPA_RATIOS
            ] + [
                # V4.1 cache, ratio 2, with partial lengths: 1 case.
                ["--target", "flash_mla_with_kvcache", *_TPA_V41, "--seq-q", "8192",
                 "--h-q", "64", "--compress-ratio", "2", *_PARTIAL_LENS],
            ],
            "full": [
                ["--target", "flash_mla_with_kvcache", *_TPA_V41, "--seq-q", sq,
                 "--h-q", hq, "--compress-ratio", r]
                for sq, hq in _TPA_SQ_HQ
                for r in _TPA_RATIOS
            ] + [
                [*_TPA_BF16, "--s-q", sq, "--h-q", hq, "--compress-ratio", r]
                for sq, hq in _TPA_SQ_HQ
                for r in _TPA_RATIOS
            ] + [
                ["--target", "flash_mla_with_kvcache", *_TPA_V41, "--seq-q", sq,
                 "--h-q", hq, "--compress-ratio", r, *_PARTIAL_LENS]
                for sq, hq in _TPA_SQ_HQ
                for r in _TPA_RATIOS
            ],
        },
    ),
    Entry(
        name="sparse_mla_decode.fp8",
        group="sparse_mla_decode",
        module=_MLA,
        tiers={
            "smoke": [
                # V4 flash CSA (script defaults): b16, topk 128 + extra 512; 1 case.
                ["--target", "flash_mla_with_kvcache"],
                # V3.2 TP2: topk 2048, no extra; 1 case.
                ["--target", "flash_mla_with_kvcache", "--kv-format", "v32",
                 *_V32, "--extra-topk", "0", "--h-q", "64", "--bs", "16"],
                # V4.1 flash CSA, b16, topk 128 + extra 512: 1 case.
                ["--target", "flash_mla_with_kvcache", "--kv-format", "v41"],
                # V4 and V4.1 (MXFP4 extra cache) with partial lengths: 1 case each.
                ["--target", "flash_mla_with_kvcache", *_PARTIAL_LENS],
                ["--target", "flash_mla_with_kvcache", "--kv-format", "v41",
                 "--extra-kv-format", "mxfp4", *_PARTIAL_LENS],
                # V32_NO_ROPE_RAW with a second cache of the same 512-byte rows,
                # b16, topk 128 + extra 512: 1 case. is_prefill takes an extra
                # cache only with V4.1, so this is the decode entry only.
                ["--target", "flash_mla_with_kvcache",
                 "--kv-format", "v32_no_rope_raw"],
                # GLM-5.3-Flash on V32_NO_ROPE_RAW, decode entry only (this group's
                # build has no sparse_prefill_fwd): D4 (64 requests at an 8K context,
                # TP4) and P1 (1024-row prefill chunk); kpool rows 2051 wide, 256-token
                # pages: 2 cases. P1-P4 on is_prefill live in sparse_mla_prefill.fwd.
                ["--case-set", "glm5.3-flash", "--case", "D4", "P1", "--entry", "decode"],
            ],
            "full": [
                ["--target", "flash_mla_with_kvcache", "--bs", "1", "4", "16", "64", "128",
                 "--s-kv", "4096", "16384", "65536", "--h-q", "16", "64", "128",
                 "--topk", "128", "--extra-topk", "512", "1024"],
                ["--target", "flash_mla_with_kvcache", "--kv-format", "v41",
                 "--bs", "1", "16", "64", "--s-kv", "4096", "65536",
                 "--h-q", "16", "64", "--topk", "128", "--extra-topk", "512"],
            ] + [
                # V4 and V4.1 (MXFP4 extra cache) with partial lengths: 12 cases each.
                ["--target", "flash_mla_with_kvcache", "--kv-format", fmt, *extra_fmt,
                 "--bs", "1", "16", "64", "--s-kv", "4096", "65536",
                 "--h-q", "16", "64", "--topk", "128", "--extra-topk", "512",
                 *_PARTIAL_LENS]
                for fmt, extra_fmt in (("v4", []), ("v41", ["--extra-kv-format", "mxfp4"]))
            ] + [
                # V32_NO_ROPE_RAW with an extra cache, whole and partial
                # lengths: 12 cases each.
                ["--target", "flash_mla_with_kvcache",
                 "--kv-format", "v32_no_rope_raw",
                 "--bs", "1", "16", "64", "--s-kv", "4096", "65536",
                 "--h-q", "16", "64", "--topk", "128", "--extra-topk", "512",
                 *lens]
                for lens in ([], _PARTIAL_LENS)
            ] + [
                ["--target", "flash_mla_with_kvcache", "--kv-format", "v32", *_V32,
                 "--extra-topk", "0", "--bs", "1", "4", "16", "64", "128",
                 "--s-kv", "4096", "16384", "65536", "--h-q", "16", "64", "128"],
                # The whole GLM-5.3-Flash deployment case set on the decode entry (16 runs).
                ["--case-set", "glm5.3-flash", "--entry", "decode"],
            ],
        },
    ),
    Entry(
        name="mla_decode.dense",
        group="mla_decode",
        module=_MLA,
        tiers={
            "smoke": [
                # Dense MLA (d_qk 576): TP1 heads at 8K, then B16 Hq64 at 4K; 1 case each.
                ["--dense-decode"],
                ["--dense-decode", "--bs", "16", "--s-kv", "4096", "--h-q", "64"],
            ],
            "full": [
                ["--dense-decode", "--bs", "1", "4", "16", "64",
                 "--s-kv", "1024", "2048", "4096", "8192", "16384", "--h-q", hq]
                for hq in ("22", "32", "64", "128")
            ],
        },
    ),
    Entry(
        name="mqa_logits.indexer",
        group="mqa_logits",
        module=_MQA,
        tiers={
            "smoke": [
                # DeepSeek V3.2 indexer prefill, 64 heads; 1 case.
                ["non-paged", "--kernel", "fp8", "--seq-len", "4096",
                 "--seq-len-kv", "8192", "--num-heads", "64"],
                # DeepSeek V3.2 decode, MTP-2; 1 case.
                ["paged", "--kernel", "fp8", "--batch-size", "16", "--next-n", "2",
                 "--context-len", "8192", "--heads", "64", "--max-model-len", "8192"],
                # GLM-5.3 indexer decode, 32 heads, 100K context; 1 case.
                ["paged", "--kernel", "fp8", "--batch-size", "64", "--next-n", "1",
                 "--context-len", "102400", "--heads", "32", "--max-model-len", "102400"],
            ],
            "full": [
                ["non-paged", "--kernel", "fp8"],
                ["non-paged", "--kernel", "fp4"],
                ["paged", "--kernel", "fp8", "--block-layout", "shuffled", "contiguous"],
                ["paged", "--kernel", "fp4", "--block-layout", "shuffled", "contiguous"],
            ],
        },
    ),
    Entry(
        name="mqa_logits.sparse",
        group="mqa_logits",
        module=_SPARSE_MQA,
        tiers={
            "smoke": [
                # Sparse paged decode, 128 requests x 32K context, S=2048, sbk 16; 2 cases.
                ["paged", "--kernel", "fp4", "fp8", "--sbk", "16", "--requests", "128",
                 "--q-per-request", "1"],
            ],
            "full": [["contiguous"], ["paged"]],
        },
    ),
]

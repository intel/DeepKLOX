# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional
import torch



def _moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: Optional[torch.Tensor],
    b_scale: Optional[torch.Tensor],
    *,
    m_counts: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    uniform_m: Optional[int] = None,
    num_tokens: Optional[int] = None,
    decode: Optional[bool] = None,
    # deepklox.moe_probe.MidTiling / MemoryConfig int values; 0 is each
    # enum's AUTO, the production default (deepklox.moe_probe._moe_gemm_probe
    # is the only caller that passes anything else).
    mid_tiling: int = 0,
    memory_config: int = 0,
    # 0 = none, 1 = silu(gate) * up (moe_gemm activation="silu"): out is n // 2 wide, b is the
    # fused gate/up [gate | up] weight (n = 2 * intermediate).
    activation: int = 0,
    out_scale: Optional[torch.Tensor] = None,
    out_scale_desc: Optional[torch.Tensor] = None,
    out_scale_rule: str = "ceil",
) -> torch.Tensor:
    """Shared body of moe_gemm and moe_probe._moe_gemm_probe:
    out[rows of expert e] = a[rows of e] @ b[e].T (+ bias[e]), or (activation=1) the
    fused gate/up activation of that GEMM, dispatched with the given tile-selection
    overrides (see deepklox.moe_probe.MidTiling / MemoryConfig)."""
    if not hasattr(torch.ops.deepklox, "moe_gemm"):
        raise RuntimeError(
            "moe_gemm is not built; it needs an Xe3P (CRI) build with "
            "DEEPKLOX_ENABLED_KERNELS including moe_gemm")
    if m_counts.dim() != 1 or m_counts.dtype != torch.int32:
        raise ValueError(
            f"m_counts must be 1D int32 [num_experts], got {m_counts.dim()}D "
            f"{m_counts.dtype}"
        )
    if uniform_m is not None and uniform_m < 0:
        raise ValueError(f"uniform_m must be >= 0, got {uniform_m}")
    m_groups = m_counts
    num_experts = m_counts.shape[0]

    if b.dim() != 3:
        raise ValueError(f"b must be 3D, got {b.dim()}D")
    # 4-bit e2m1 operands (the xe3 mxfp4 path) arrive packed two-per-byte as
    # uint8, so the stored inner extent is K/2; recover the logical K. Every
    # other dtype stores one element per K.
    if a.dtype == torch.uint8:
        k = a.shape[1] * 2
    else:
        k = a.shape[1]
    n = b.shape[1]
    # The gate/up GEMM's B is n wide (gate and up weights, interleaved); its D is the
    # activation applied column-pair-wise, n // 2 wide.
    out_n = n // 2 if activation else n

    if out_scale is not None:
        # MX quantized gate/up output in a's format: e4m3 bytes, or e2m1 packed two per byte.
        if a.dtype == torch.uint8:
            out_n //= 2
        if out_dtype is not None and out_dtype != a.dtype:
            raise ValueError(
                f"with out_scale the output is in a's format ({a.dtype}); got out_dtype {out_dtype}"
            )
        out_dtype = a.dtype
    elif out_dtype is None:
        # fp8 / packed 4-bit / int8 activations (the xe3 scaled paths) return
        # bf16; every other path keeps the activation dtype.
        if a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.uint8, torch.int8):
            out_dtype = torch.bfloat16
        else:
            out_dtype = a.dtype

    if out is None:
        out = torch.empty(a.shape[0], out_n, device=a.device, dtype=out_dtype)

    torch.ops.deepklox.moe_gemm(
        a, b, a_scale, b_scale, bias, out, m_groups,
        n, k, num_experts, -1 if uniform_m is None else uniform_m,
        mid_tiling, memory_config, activation,
        -1 if num_tokens is None else num_tokens,
        -1 if decode is None else int(decode),
        out_scale, out_scale_desc, _scale_rule_code(out_scale_rule),
    )

    return out


def moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: Optional[torch.Tensor] = None,
    b_scale: Optional[torch.Tensor] = None,
    *,
    m_counts: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    uniform_m: Optional[int] = None,
    num_tokens: Optional[int] = None,
    decode: Optional[bool] = None,
    activation: Optional[str] = None,
    out_scale: Optional[torch.Tensor] = None,
    out_scale_desc: Optional[torch.Tensor] = None,
    out_scale_rule: str = "ceil",
) -> torch.Tensor:
    """MoE grouped GEMM on Xe3 (CRI): out[rows of expert e] = a[rows of e] @ b[e].T
    (+ bias[e]), or with activation="silu" the fused gate/up GEMM
    out[m, j] = silu(gate[m, j]) * up[m, j] (see activation below).

    This is the production entry point: it always runs with the kernel's
    default tile selection. To probe the internal tile-selection knobs
    (force_mid, force_no_mid, memory_config), use deepklox.moe_probe._moe_gemm_probe.

    Supported (a, b) dtype pairs, each its own kernel path:
      * bf16, bf16: no scales (a_scale/b_scale must be None).
      * float8_e4m3fn, float8_e4m3fn: scaled fp8, one of four scalings,
        selected by a_scale's dtype/rank (see a_scale below): per-tensor
        (E8M0 or float32), 128x128 block, or MX (32-wide) block.
      * uint8, uint8: mxfp4 (e2m1 4-bit, packed two per byte). MX (32-wide)
        block scales.
      * float8_e4m3fn, uint8: W4A8 (e2m1 4-bit b dequantized to e4m3 in
        registers). MX (32-wide) block scales.
      * int8, uint8: INT4 x INT8 (s4 4-bit b dequantized to int8 in
        registers). One scale per token for a, one per expert and output
        channel for b.

    Args:
      a: Activations, 2D [total_m, k] (bf16, float8_e4m3fn, int8) or
        [total_m, k // 2] uint8 for a 4-bit-weight path (mxfp4: e2m1 a too,
        packed two per byte, low nibble = low k); rows are every expert's
        tokens concatenated in expert order, as m_counts lays them out. k (or
        2 * a.shape[1] for packed a) must be a multiple of 16.
      b: Expert weights, [num_experts, n, k] (or [num_experts, n, k // 2] for
        a 4-bit path), already permuted by deepklox.prepack_moe_weights_xe3
        -- the kernel reads each expert's weight as the DPAS B register
        image, not the natural layout; an unpacked b is not detected and
        silently gives wrong results. For W4A8 pack with
        activation_dtype=torch.float8_e4m3fn, for INT4 x INT8 with
        activation_dtype=torch.int8 (mxfp4 needs neither); packing with the
        wrong activation_dtype is also wrong but undetected. prepack pads k
        to whole DPAS atom groups with zeros, so b's stored k may exceed a's
        k; it must be contiguous (a transposed view is rejected, since
        transposing it would silently copy and launch on un-prepacked data).
        n * out.element_size() must be a multiple of 64 bytes (n % 32 == 0
        for a bf16 out): pad n.
      a_scale: None for bf16, required for every other path: the packed
        scale surface from deepklox.moe_scales.pack_moe_scales_xe3, except
        for the float32 per-tensor scale. For fp8 x fp8 its dtype and rank
        pick the scaling: a one-element float32 tensor is the raw per-tensor
        scale (b_scale then float32 [num_experts], one per expert; out =
        a_scale * b_scale[e] * (a @ b[e].T) in fp32, then bias), any other
        float32 the 128x128 block scale, taken unpacked: contiguous
        [total_m, ceil(k/128)], with b_scale contiguous float32
        [num_experts, ceil(n/128), ceil(k/128)] (pack_moe_scales_xe3 returns
        them as is); 1D float8_e8m0fnu (packed with
        is_tensor=True) the tensor scale, 2D float8_e8m0fnu the MX
        (32-wide) block scale. mxfp4 and W4A8 take float8_e8m0fnu MX block
        scales. INT4 x INT8 takes float32 or float16, one value per token,
        packed with is_tensor=False, group_k=XE3_INT4_INT8_GROUP_K,
        group_n=1.
      b_scale: Required whenever a_scale is, packed the same way and of the
        same dtype (for INT4 x INT8: one value per expert and output
        channel; for the float32 per-tensor scale: raw, [num_experts]).
      m_counts: int32 1D [num_experts] tensor on a's device, the per-expert
        token count a's rows are grouped by (in expert order). The kernel
        reads the counts on the device and touches only the rows they
        cover; nothing sums them on the host. So a may have more rows than
        the counts cover (moe_permute's buffer for every route while some
        routes are dropped: expert_map, invalid ids), and the rows past them
        in a and out are neither read nor written. With a packed a_scale,
        pass a surface sized for a.shape[0] rows (moe_permute's is).
        Caller contract, not checked: every count >= 0 and the counts cover
        at most a.shape[0] rows, else the kernel reads past a and the scale
        surface and writes past out. Debug only: DEEPKLOX_MOE_VALIDATE=1
        copies the counts to the host (a stream sync) and checks this and
        uniform_m.
      bias: Optional float32, bfloat16 or float16 [num_experts, n]
        per-expert bias, contiguous, on a's device, with sglang's
        fused_experts semantics: out[rows of e] = round(fp32 a @ b[e].T +
        bias[e]), the bias widened to fp32 (exactly) and added to the fp32
        accumulator before the one rounding to bf16. A bf16 / fp16 bias
        equals the same values in fp32.
      out: Optional pre-allocated output tensor, contiguous bf16
        [total_m, n] on a's device (the kernels write bf16 regardless of
        a's dtype), starting on a 64-byte boundary (a fresh allocation
        does); allocated with that shape/dtype when None.
      out_dtype: Optional dtype for the newly allocated `out` when out is
        None; must be torch.bfloat16 if given (any other value is rejected
        once passed to the kernel). Ignored when out is given.
      uniform_m: Optional per-expert token count; pass it only when EVERY
        expert has exactly that many tokens, to enable the single-kind
        uniform-M greedy kernels (uniform_m * num_experts must equal
        a.shape[0]). None (the default) means dynamic, possibly unequal
        per-expert counts, read from m_counts on the device only.
      num_tokens: None (the default) or an int >= 0: the number of tokens
        routed into a (T of moe_permute's [T, topk] topk_ids). Speed only:
        no expert holds more than num_tokens rows, which lets a small batch
        use the decode plan when a.shape[0] (T * topk) alone would not. -1
        is the same as None; a value below -1 raises RuntimeError.
      decode: None (the default) or a bool, a speed hint, e.g. from the
        caller's scheduler: True prefers the decode plan, False the prefill
        one; None picks from num_tokens and a.shape[0]. Any of these gives
        correct results; anything int() maps outside {0, 1} raises
        RuntimeError. num_tokens and decode apply to dynamic M only and pick the
        decode plan; the decode kernel is chosen from a.shape[0], except with
        at least 128 experts and k <= 1024 (k <= 384 for mxfp8 and fp8
        128x128 block scales), where num_tokens <= 128 or decode=True also
        picks it.
        For mxfp8 with n = 7168, k = 2048 the decode plan is slower than the
        default; leave both hints unset there.
      activation: None (the default) for the plain GEMM, or "silu" for the
        fused gate/up GEMM: b is w13 = [gate | up] ([num_experts, n, k],
        n = 2 * intermediate_size, n % 64 == 0) packed by
        deepklox.prepack_moe_weights_xe3(gate_up=True)
        (gate and up rows interleaved per 16-row block, the layout the
        activation epilogue reads); b_scale is packed by pack_moe_scales_xe3
        with gate_up=True; out is bf16 [total_m, n // 2]. Every dtype pair
        above except fp8 128x128 block scales and fp32 tensor scales; no bias.
      out_scale: Optional, activation="silu" with MX scales only (mxfp8, mxfp4,
        W4A8): quantize the output for gemm2 instead of writing bf16. The
        silu(gate) * up value is rounded to bf16, then MX quantized per 32
        columns in a's format: float8_e4m3fn [total_m, n // 2] for an e4m3 a,
        uint8 [total_m, n // 4] packed e2m1 (low nibble the even column) for
        mxfp4. Its e8m0 scales are written into out_scale, gemm2's padded
        A-scale surface (float8_e8m0fnu [1, moe_scales.scale_a_max_elems]
        for scale_k n // 64), padding rows and block tails zeroed.
        Needs n // 2 % 32 == 0. out, when given, has that dtype and shape;
        an e4m3 out starts on a 2-byte boundary (any fresh allocation does).
      out_scale_desc: Required with out_scale: int32 [2, E + 1], where each
        expert's rows and scale block start, built on the device from
        m_counts by moe_a_scale_desc(m_counts, a.shape[0], n // 64,
        torch.float8_e8m0fnu) (or moe_permute's expert_scale_desc for the
        same geometry). Not checked against m_counts (that would sync the
        stream).
      out_scale_rule: The MXFP4 out_scale exponent per 32 values of |max|
        amax: "ceil" (default) ceil(log2(amax / 6)); "ocp" (the OCP MX rule)
        floor(log2(amax)) - 2, values above 6 times the scale saturating.
        "ocp" needs an mxfp4 out_scale.

    Returns:
      The output tensor (`out`, or a newly allocated contiguous bf16
      [total_m, n] tensor on a's device; [total_m, n // 2] with activation).
    """
    return _moe_gemm(
        a, b, a_scale, b_scale,
        m_counts=m_counts, bias=bias,
        out=out, out_dtype=out_dtype, uniform_m=uniform_m,
        num_tokens=num_tokens, decode=decode,
        activation=_activation_code(activation),
        out_scale=out_scale, out_scale_desc=out_scale_desc,
        out_scale_rule=out_scale_rule,
    )


def _activation_code(activation: Optional[str]) -> int:
    if activation is None:
        return 0
    if activation == "silu":
        return 1
    raise ValueError(f'activation must be None or "silu", got {activation!r}')



_SCALE_RULES = {"ceil": 0, "ocp": 1}


def _scale_rule_code(rule: str) -> int:
    if rule not in _SCALE_RULES:
        raise ValueError(f'out_scale_rule must be "ceil" or "ocp", got {rule!r}')
    return _SCALE_RULES[rule]

# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MegaMOE: one MXFP4 or MXFP8 MoE block's decode (M <= 16 tokens) in a single persistent kernel."""

from dataclasses import dataclass
from typing import Optional

import torch

MAX_TOKENS = 16
W16_MAX_TOKENS = 4  # BF16 / FP16 routed experts
EXPERTS = 512  # in-kernel top-k
MAX_EXPERTS = 1024
# Counters and pairs, then the expert table: masks and weights of MAX_EXPERTS.
SYNC_LEN = 4096 + 16 + MAX_EXPERTS * (1 + MAX_TOKENS)
TOPK = 10  # in-kernel top-k
MAX_TOPK = 16  # caller-given top-k
SHARED_DOWN_COLS = 256  # shared down task width; H must be a multiple
MX8_MAX_HIDDEN = 6144  # MXFP8 shared expert: x is quantized into SLM


def megamoe_supported(
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    *,
    num_tokens: int = 1,
    router: bool = False,
    router_scoring: str = "softmax",
    shared: Optional[str] = None,
    shared_intermediate: int = 0,
    swiglu_limit: Optional[float] = None,
    quantized_x: bool = False,
    device: Optional[torch.device] = None,
    routed: str = "mxfp4",
) -> tuple[bool, str]:
    """Whether ``megamoe_decode`` takes this MoE block configuration; ``(ok, reason)``.

    Covers the configuration-level checks of the kernel; tensor layouts and dtypes are checked by the
    call itself.

    Args:
        num_experts, top_k, hidden, intermediate: routed experts, per rank (the shared expert is a buffer of its own).
        num_tokens: tokens of the call (decode batch).
        router: True for the in-kernel router, False for caller-given ``topk_ids`` / ``topk_weights``.
        router_scoring: "softmax" ((512, top-10) or (256, top-8), renormalized), "sigmoid" (GLM-5.x: sigmoid
            + bias, 256 experts, top-8, renormalized), or "sqrtsoftplus" (DSv4 / DSv4.1:
            sqrt(softplus(logit)) + bias, 256 or 384 experts, top-6, unbiased scores renormalized).
        shared: None, "bf16" (no gate), "bf16_gated" (sigmoid gate), "mxfp8" (W8A8, no gate: the
            256-expert softmax router supports it only ungated, shared_gate is rejected) or
            "mxfp4" (W4A4, no gate, same shape and quantization as the routed experts, in a buffer of its own:
            sigmoid router and MXFP4 x only, see ``megamoe_pack_shared_expert``).
        shared_intermediate: shared expert intermediate size, per rank.
        swiglu_limit: SwiGLU clamp limit, None or 0 for none.
        quantized_x: x passed as MXFP4 with ``x_scale``.
        device: XPU device, the current one if None.
        routed: routed expert type, "mxfp4" (W4A4), "mxfp8" (W8A8: bf16 x; caller-given top-k with no
            shared expert, an "mxfp8" one, or an "mxfp8_packed" one: the MXFP8 shared expert of the routed
            size in a buffer of its own from ``megamoe_pack_shared_expert``, run as one more routed expert,
            top_k <= 15 and num_experts <= 1023; or the sigmoid router with no shared expert or an
            "mxfp8_packed" one), or "bf16" (BF16 routed experts, num_tokens 1..W16_MAX_TOKENS, bf16 x,
            caller-given top-k or the 512-expert top-10 softmax router, at most a BF16 shared expert).
    """
    if not hasattr(torch.ops.deepklox, "megamoe_decode"):
        return False, "this DeepKLOX build has no MegaMOE"
    if not torch.xpu.is_available():
        return False, "no XPU device"
    args = () if device is None or device.index is None else (device.index,)
    if not (hasattr(torch.ops.deepklox, "is_xe3p") and torch.ops.deepklox.is_xe3p(*args)):
        return False, "MegaMOE needs Xe3P (CRI)"
    if not 1 <= num_tokens <= MAX_TOKENS:
        return False, f"num_tokens must be 1..{MAX_TOKENS}"
    if routed == "bf16":
        if not 1 <= num_tokens <= W16_MAX_TOKENS:
            return False, f"BF16 routed experts take num_tokens 1..{W16_MAX_TOKENS}"
        if router_scoring not in (None, "softmax", "sigmoid", "sqrtsoftplus"):
            return False, f"unknown router_scoring {router_scoring!r}"
        if not router and router_scoring not in (None, "softmax"):
            return (
                False,
                "caller-given top-k takes no router_scoring other than softmax",
            )
        if hidden <= 0 or hidden % 64 or intermediate % 32 or intermediate <= 0:
            return (
                False,
                "BF16 routed experts need positive hidden and intermediate, "
                "hidden a multiple of 64 and intermediate a multiple of 32",
            )
        bf16_softmax512 = (
            router
            and router_scoring == "softmax"
            and (num_experts, top_k) == (EXPERTS, TOPK)
        )
        if (
            (router and not bf16_softmax512)
            or quantized_x
            or shared not in (None, "bf16", "bf16_gated")
        ):
            return (
                False,
                "BF16 routed experts take bf16 x, caller-given top-k or the "
                "512-expert top-10 softmax router, and at most a BF16 shared expert",
            )
        if not 1 <= top_k <= MAX_TOPK:
            return False, f"caller-given top_k must be 1..{MAX_TOPK}"
        if not 1 <= num_experts <= MAX_EXPERTS:
            return False, f"num_experts must be 1..{MAX_EXPERTS}"
        if swiglu_limit is not None and not swiglu_limit >= 0:
            return False, "swiglu_limit must be non-negative"
        if shared is None:
            return True, ""
        if hidden % SHARED_DOWN_COLS:
            return (
                False,
                f"hidden must be a multiple of {SHARED_DOWN_COLS} with a shared expert",
            )
        if shared_intermediate % 32 or shared_intermediate <= 0:
            return (
                False,
                "a BF16 shared expert needs shared_intermediate a multiple of 32",
            )
        return True, ""
    if hidden % 64 or intermediate % 64:
        return False, "hidden and intermediate must be multiples of 64"
    if routed not in ("mxfp4", "mxfp8"):
        return False, f"unknown routed expert type {routed!r}"
    sigmoid = router and router_scoring == "sigmoid"
    sqrtsp = router and router_scoring == "sqrtsoftplus"
    if routed == "mxfp8" and (
        (router and not sigmoid)
        or quantized_x
        or shared not in (None, "mxfp8", "mxfp8_packed")
        or (router and shared == "mxfp8")
    ):
        return (
            False,
            "MXFP8 routed experts take bf16 x, and caller-given top-k with no shared expert or an "
            "MXFP8 one, or the sigmoid router with no shared expert or a packed MXFP8 one",
        )
    if shared == "mxfp8_packed":
        if routed != "mxfp8":
            return False, "a packed MXFP8 shared expert takes MXFP8 routed experts"
        if shared_intermediate != intermediate:
            return (
                False,
                "a packed MXFP8 shared expert has the routed intermediate size",
            )
        if sigmoid:
            if not 1 <= num_experts <= 256 or top_k != 8:
                return False, "the sigmoid router takes 1..256 experts a rank and top-8"
        elif not 1 <= top_k <= MAX_TOPK - 1 or num_experts > MAX_EXPERTS - 1:
            return (
                False,
                "a packed shared expert takes top_k <= 15 and at most 1023 experts",
            )
        if swiglu_limit is not None and not swiglu_limit >= 0:
            return False, "swiglu_limit must be non-negative"
        return True, ""
    if sigmoid:
        # Per rank: with expert parallelism a rank holds a part of the 256 experts.
        if not 1 <= num_experts <= 256 or top_k != 8:
            return False, "the sigmoid router takes 1..256 experts a rank and top-8"
    elif sqrtsp:
        if num_experts not in (256, 384) or top_k != 6:
            return (
                False,
                "the sqrtsoftplus router takes 256 or 384 experts and top-6",
            )
    elif router_scoring != "softmax":
        return False, f"unknown router_scoring {router_scoring!r}"
    elif router:
        if (num_experts, top_k) not in ((EXPERTS, TOPK), (256, 8)):
            return (
                False,
                f"the in-kernel softmax router takes ({EXPERTS}, {TOPK}) or (256, 8)",
            )
    elif not 1 <= top_k <= MAX_TOPK:
        return False, f"caller-given top_k must be 1..{MAX_TOPK}"
    if num_experts > MAX_EXPERTS:
        return False, f"at most {MAX_EXPERTS} experts"
    if swiglu_limit is not None and not swiglu_limit >= 0:
        return False, "swiglu_limit must be non-negative"
    clamp = bool(swiglu_limit)
    if quantized_x and (
        (router and not sigmoid) or shared not in (None, "mxfp4") or clamp
    ):
        return (
            False,
            "MXFP4 x takes caller-given top-k, or the sigmoid router with at most "
            "a MXFP4 shared expert, and no swiglu_limit",
        )
    if shared is None:
        return True, ""
    if shared not in ("bf16", "bf16_gated", "mxfp8", "mxfp4"):
        return False, f"unknown shared expert type {shared!r}"
    if sigmoid and shared != "mxfp4":
        return False, "the sigmoid router takes at most a MXFP4 shared expert"
    if sqrtsp and shared != "mxfp8":
        return False, "the sqrtsoftplus router takes at most an MXFP8 shared expert"
    if shared == "mxfp4":
        if not (router and router_scoring == "sigmoid" and quantized_x):
            return False, "a MXFP4 shared expert takes the sigmoid router and MXFP4 x"
        if shared_intermediate != intermediate:
            return False, "a MXFP4 shared expert has the routed intermediate size"
        return True, ""
    if hidden % SHARED_DOWN_COLS:
        return (
            False,
            f"hidden must be a multiple of {SHARED_DOWN_COLS} with a shared expert",
        )
    if shared == "mxfp8":
        if router and not (
            sqrtsp or (router_scoring == "softmax" and num_experts == 256)
        ):
            return (
                False,
                "an MXFP8 shared expert takes caller-given top-k, the sqrtsoftplus router, or the 256-expert softmax router",
            )
        if shared_intermediate % 64 or shared_intermediate <= 0:
            return (
                False,
                "an MXFP8 shared expert needs shared_intermediate a multiple of 64",
            )
        if hidden > MX8_MAX_HIDDEN:
            return False, f"an MXFP8 shared expert takes hidden <= {MX8_MAX_HIDDEN}"
    elif shared_intermediate % 32 or shared_intermediate <= 0:
        return False, "a BF16 shared expert needs shared_intermediate a multiple of 32"
    return True, ""


_UNUSED_LOGITS = {}


def _unused_logits(device) -> torch.Tensor:
    """The logits argument the sigmoid router does not use."""
    key = torch.device(device)
    if key not in _UNUSED_LOGITS:
        _UNUSED_LOGITS[key] = torch.empty(1, 1, dtype=torch.bfloat16, device=key)
    return _UNUSED_LOGITS[key]


def _scale_bytes(scale: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Scales [N, G] of one expert as bytes in the layout of the routed scales ``like`` [E, N, G]."""
    if like.stride(2) == 1 and like.stride(1) == like.shape[2]:
        return scale.contiguous().view(-1)
    if like.stride(1) == 1 and like.stride(2) == like.shape[1]:
        return scale.t().contiguous().view(-1)  # K-major, as XpuFusedMoe stores them
    raise ValueError(f"unsupported routed scale strides {tuple(like.stride())}")


def _grouped_gemm_b_image(w: torch.Tensor) -> torch.Tensor:
    """e4m3 [N, K] (K % 64 == 0) as the Xe3 grouped GEMM's prepacked [K, N]: dwords [K / 64][N / 16][2][8][16]."""
    n, k = w.shape
    return (
        w.t()
        .contiguous()
        .view(torch.uint8)
        .view(k // 64, 2, 8, 4, n // 16, 16)
        .permute(0, 4, 1, 2, 5, 3)
        .contiguous()
        .view(k, n)
        .view(w.dtype)
    )


def megamoe_pack_shared_expert(
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    """The MXFP4 or MXFP8 shared expert as the one buffer ``megamoe_decode`` takes (``shared_expert``).

    Call it once when the weights are loaded. MXFP4: ``gate_up`` [2I, H / 2] and ``down`` [H, I / 2] are packed
    e2m1 (uint8); MXFP8: e4m3 ``gate_up`` [2I, H] and ``down`` [H, I] (gate rows then up rows), as the
    checkpoint stores them, with e8m0 scales ``gate_up_scale`` [2I, H / 32] and ``down_scale`` [H, I / 32];
    ``w13_scale`` [E, 2I, H / 32] and ``w2_scale`` [E, H, I / 32] are the routed experts' scales, whose layout
    (row- or K-major) the shared scales take. The weights are prepacked like the routed ones (MXFP8: the
    grouped GEMM's image, as XpuFusedMoe prepacks them). The result is
    one small uint8 buffer (the size of one routed expert), 64-byte aligned.
    """
    from .moe_weights import prepack_moe_weights_xe3

    if gate_up.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(
            f"shared expert weights must be uint8 (e2m1) or float8_e4m3fn, got {gate_up.dtype}"
        )
    two_i, k = gate_up.shape
    h = down.shape[0]
    per_byte = 2 if gate_up.dtype == torch.uint8 else 1  # e2m1 packs two a byte
    if (
        gate_up.dtype != down.dtype
        or w13_scale.shape[1:] != (two_i, k * per_byte // 32)
        or w2_scale.shape[1:] != (h, down.shape[1] * per_byte // 32)
    ):
        raise ValueError("shared and routed experts must have the same shapes")
    pack = (
        _grouped_gemm_b_image
        if per_byte == 1
        else lambda w: prepack_moe_weights_xe3(w.contiguous()[None])
    )
    parts = [
        pack(gate_up).view(torch.uint8).view(-1),
        _scale_bytes(gate_up_scale.view(torch.uint8), w13_scale.view(torch.uint8)),
        pack(down).view(torch.uint8).view(-1),
        _scale_bytes(down_scale.view(torch.uint8), w2_scale.view(torch.uint8)),
    ]
    buf = torch.cat(parts)
    # torch allocations are 512-byte aligned; the parts are multiples of 64 bytes.
    return buf


def check_router_bias(router_bias: torch.Tensor) -> None:
    """Raises ValueError when a sigmoid-router bias is outside the range the kernel's selection key holds.

    The selection key holds ``sigmoid(logit) + bias - bias[0]`` in [-4, 11) and saturates outside it, which
    silently routes wrong; this check leaves a margin of 1 on both sides. The kernel cannot check it cheaply:
    call it once when the weights are loaded. The level of the bias does not matter, only its distance to
    ``bias[0]``.
    """
    bias = router_bias.float().flatten()
    d = bias - bias[0]
    lo, hi = d.min().item(), d.max().item()
    if not (lo >= -3.0 and hi <= 10.0):
        raise ValueError(
            f"router_bias - router_bias[0] spans [{lo:.3g}, {hi:.3g}]; the sigmoid router takes [-3, 10]"
        )


def megamoe_kernel_check() -> list:
    """Compiled facts of every MegaMOE kernel instance, with ok = no register spill and the
    expected register file: the largest work-group is 512 work-items in the 256-GRF mode and
    1024 up to 192 GRF (a fixed 256 must give 512, the compiler's pick must stay at or under
    192 so 1024-item work-groups fit)."""
    rows = []
    for name, spill, max_wg, threads, grf in zip(*torch.ops.deepklox.megamoe_kernel_check()):
        ok = (
            spill == 0
            and max_wg >= threads
            and (max_wg == 512 if grf == 256 else max_wg >= 1024)
        )
        rows.append(
            dict(name=name, spill=spill, max_wg=max_wg, threads=threads, grf=grf, ok=ok)
        )
    return rows


@dataclass
class MegaMOEWorkspace:
    act: torch.Tensor
    y: torch.Tensor
    sync: torch.Tensor


def megamoe_workspace(
    device, hidden: int, shared_intermediate: int = 0, *, pair_topk: int = 0
) -> MegaMOEWorkspace:
    """Workspaces reused across calls/layers; ``pair_topk`` reserves per-slot FP32 rows for ``pair_out``."""
    if not 0 <= pair_topk <= MAX_TOPK:
        raise ValueError(f"pair_topk must be in 0..{MAX_TOPK}")
    # Quantized x rows sized for MXFP8 (MXFP4 uses half of them).
    act_bytes = (
        MAX_TOKENS * (hidden + hidden // 32)
        + (hidden // 256) * MAX_TOKENS * shared_intermediate * 2
    )
    return MegaMOEWorkspace(
        act=torch.empty((act_bytes + 1) // 2, dtype=torch.bfloat16, device=device),
        y=torch.zeros(
            MAX_TOKENS
            * (max(2, pair_topk) * hidden + EXPERTS + 2 * shared_intermediate),
            dtype=torch.float32,
            device=device,
        ),
        sync=torch.zeros(SYNC_LEN, dtype=torch.int32, device=device),
    )


def megamoe_decode(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    workspace: MegaMOEWorkspace,
    router_weight: Optional[torch.Tensor] = None,
    shared_gate_up: Optional[torch.Tensor] = None,
    shared_down: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    logits: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    out: Optional[torch.Tensor] = None,
    x_scale: Optional[torch.Tensor] = None,
    swiglu_limit: Optional[float] = None,
    shared_gate_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    router_bias: Optional[torch.Tensor] = None,
    expert_start: int = 0,
    router_x: Optional[torch.Tensor] = None,
    shared_mod: int = 0,
    shared_rem: int = 0,
    shared_expert: Optional[torch.Tensor] = None,
    router_scoring: Optional[str] = None,
    clamp_shared: bool = True,
    pair_out: Optional[torch.Tensor] = None,
    is_padding: Optional[torch.Tensor] = None,
    bias13: Optional[torch.Tensor] = None,
    bias2: Optional[torch.Tensor] = None,
    is_per_expert: bool = False,
) -> torch.Tensor:
    """MoE block for x [M, H] bf16, M <= 16. Returns [M, H] bf16.

    With x_scale, x is already MXFP4: packed e2m1 [M, H / 2] (uint8) and e8m0 x_scale [M, H / 32], as
    per-token-group MXFP4 quantization writes them; this takes topk_ids / topk_weights, or the sigmoid router
    with ``router_x``.

    Routing, one of:
      * router_weight [512, H] or [256, H] bf16: router GEMM + softmax top-10 (512) or top-8 (256),
        renormalized, in the kernel; the bf16 logits are written to ``logits`` [M, E] if given
        (the 256-expert router with an MXFP8 shared expert rejects caller-supplied ``logits``;
        pass ``logits=None``);
      * logits [M, 512] or [M, 256] bf16 without router_weight: top-10 (512) or top-8 (256) of these;
      * topk_ids [M, k] int32 + topk_weights [M, k] fp32 (k <= 16, any number of experts);
        the weights are scaled by ``routed_scaling_factor`` as in the other modes. Ids must be distinct within
        a token and below the expert count; an id < 0 (another rank's expert) adds nothing.
    Sigmoid router (GLM-5.x): router_weight [256, H] bf16 and router_bias [256] fp32 (the
    e_score_correction_bias; its level does not matter, its distance to bias[0] must stay within
    [-3, 10]: ``check_router_bias`` tests that once at load time), 256 routed experts, top-8 of
    sigmoid(x . router^T) + bias; the weights are the unbiased sigmoid of the picks, renormalized and scaled
    by routed_scaling_factor. Nothing of the routing is returned. With x_scale (x already MXFP4) the router reads the BF16 x in ``router_x`` [M, H] and the
    experts read x. With expert parallelism w13 / w2 hold this rank's experts, which are the
    global experts [expert_start, expert_start + E): the picks of other ranks add nothing here.
    Routed: w13 / w2 from ``prepack_moe_weights_xe3`` of [E, 2I, H / 2] / [E, H, I / 2]; scales [E, 2I, H / 32] / [E, H, I / 32].
    MXFP8 routed experts (W8A8): e4m3 w13 [E, H, 2I] / w2 [E, I, H] as XpuFusedMoe prepacks them for the Xe3
    grouped GEMM (``prepack_xe3_grouped_gemm_weight``, 2 K atoms a group; gate columns then up columns),
    H and I multiples of 64, e8m0 scales [E, 2I, H / 32] / [E, H, I / 32]
    (any strides, e.g. K-major); x is bf16 and x and the activation are MXFP8-quantized in the kernel
    (per 32-group e8m0 scale 2^ceil(log2(amax / 448)), e4m3 RNE). Takes topk_ids / topk_weights with no shared
    expert or an MXFP8 one, or the sigmoid router (router_weight + router_bias) with no shared expert or a
    packed one.
    BF16 / FP16 routed experts: w13 [E, K, 2I] / w2 [E, K, H] as XpuFusedMoe prepacks them for the Xe3 grouped GEMM
    (``prepack_xe3_grouped_gemm_weight``), x in the same type, scales None, M <= 4; FP16 takes given top-k and no
    shared expert.
    Shared expert (optional): shared_gate_up [2 Is, H] and shared_down [H, Is] (row- or column-major), bf16;
    output += g * shared_down(SiLU(gate) * up), g = sigmoid(x . shared_gate) with shared_gate [H] bf16, else 1.
    swiglu_limit (None or 0: off): gate = min(gate, limit), up = clamp(up, -limit, limit) before SiLU(gate) * up,
    in the routed and (unless clamp_shared is False) the shared expert.
    MXFP8 shared expert (W8A8, as vLLM's MXFP8 linear): e4m3 shared_gate_up [2 Is, H] / shared_down [H, Is]
    with e8m0 shared_gate_up_scale [2 Is, H / 32] / shared_down_scale [H, Is / 32] (row-major or K-major);
    x and the activation are MXFP8-quantized in the kernel. Takes topk_ids / topk_weights, the sqrtsoftplus
    router, or the 256-expert softmax router with router_weight; the 256-expert softmax router supports it
    only ungated (shared_gate is rejected).
    Packed MXFP8 shared expert (MXFP8 routed experts with topk_ids or the sigmoid router): ``shared_expert`` from
    ``megamoe_pack_shared_expert`` of its e4m3 gate_up / down, run as one more routed expert (weight 1, not
    scaled by routed_scaling_factor, swiglu_limit applies unless clamp_shared is False) on the tokens
    t % shared_mod == shared_rem (shared_mod = 1: every token); faster than the MXFP8 shared_gate_up /
    shared_down form.
    MXFP4 shared expert (sigmoid router; same shape, dtype and quantization as the routed experts): one buffer
    of its own, ``shared_expert``, built once at load time by ``megamoe_pack_shared_expert``; w13 / w2 hold the
    rank's E routed experts only. It adds g = 1 (not scaled by routed_scaling_factor) to the tokens t with
    t % shared_mod == shared_rem and nothing to the others: with expert parallelism shared_mod = EP size and
    shared_rem = rank give each token one owner rank. shared_mod = 0: none; shared_mod = 1: every token. With
    one token (M = 1) rank 0 always owns it; rotate shared_rem between calls to spread that load. This takes
    MXFP4 x (x_scale and router_x), no swiglu_limit, and shared_mod > 0 exactly with shared_expert.

    ``pair_out`` selects unweighted Muse expert rows: bf16 [M, topk, H], returned as given.
    This mode takes caller top-k, bf16 x and plain checkpoint uint8 MXFP4 w13 [E, 2I, H/2] /
    w2 [E, H, I/2], gate then up; e8m0 scales [E, 2I, H/32] / [E, H, I/32] may be strided.
    Weight bases must be 64-byte aligned and x 16-byte aligned.
    x and the bf16-rounded SwiGLU output use OCP group-32 MXFP4 (scale
    2^(floor(log2(max(amax, 1e-10)))-2)); GEMM1 rounds to bf16 before SwiGLU, which rounds once.
    FP32 partials are summed before rounding each output row once to bf16. Mixture weights and
    routed_scaling_factor are ignored; negative ids write zero rows. Other ids must be distinct per
    token and below E. Use ``megamoe_workspace(..., pair_topk=topk)``. No router, shared expert,
    out, swiglu_limit or x_scale is accepted. Expert TP callers must all-reduce the rows before
    post-expert normalization; finalize, normalization and communication belong to the caller.

    Per-expert GEMM bias: contiguous fp32 bias13 [E, 2I] (gate then up) and bias2 [E, H],
    added before the activation and mixture weighting, respectively. Supply both with MXFP4
    routed experts, bf16 x, caller-given top-k, and no shared expert or pair_out.
    With is_per_expert=True, both biases are required and the GPT-OSS activation uses
    gate * sigmoid(1.702 * gate) * (up + 1) with the gate/up clamp above.
    The default swiglu_limit in this mode is 7.0.
    """
    m = x.shape[0]
    if router_weight is not None and router_weight.dim() != 2:
        raise ValueError("router_weight must be bf16 [experts, hidden]")
    if pair_out is not None:
        if pair_out.dim() != 3:
            raise ValueError("pair_out must be bf16 [M, topk, H]")
        if (
            out is not None
            or logits is not None
            or router_weight is not None
            or router_bias is not None
            or router_x is not None
            or router_scoring is not None
            or any(
                t is not None
                for t in (
                    shared_gate_up,
                    shared_down,
                    shared_gate,
                    shared_gate_up_scale,
                    shared_down_scale,
                    shared_expert,
                )
            )
            or shared_mod != 0
            or expert_start != 0
            or swiglu_limit is not None
            or x_scale is not None
            or is_padding is not None
            or bias13 is not None
            or bias2 is not None
            or is_per_expert
        ):
            raise ValueError(
                "pair_out takes given top-k and no router, shared expert, out, swiglu_limit, x_scale, "
                "is_padding or expert bias"
            )
        out = pair_out
    elif out is not None and out.dim() != 2:
        raise ValueError("out must be [M, H]; use pair_out for expert rows")
    w16 = w13.dtype in (torch.bfloat16, torch.float16)
    if w16:
        # BF16 / FP16 routed experts carry no scales.
        w13_scale = w2_scale = torch.empty(1, 1, 1, dtype=torch.uint8, device=x.device)
    if out is None:
        h = w2.shape[2] if w16 or w13.dtype == torch.float8_e4m3fn else w2.shape[1]
        out = torch.empty(
            m, h, dtype=x.dtype if w16 else torch.bfloat16, device=x.device
        )
    scoring_id = -1
    if router_scoring is not None:
        scoring_map = {"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2}
        if router_scoring not in scoring_map:
            raise ValueError(f"unknown router_scoring {router_scoring!r}")
        scoring_id = scoring_map[router_scoring]
    if router_bias is not None:
        if router_weight is None or topk_ids is not None:
            raise ValueError("router_bias needs router_weight and no topk_ids")
        if logits is None:
            logits = _unused_logits(x.device)
    softmax256_mx8 = (
        router_bias is None
        and router_scoring in (None, "softmax")
        and router_weight is not None
        and router_weight.dim() == 2
        and router_weight.shape[0] == 256
        and shared_gate_up is not None
        and shared_gate_up.element_size() == 1
    )
    if logits is not None and softmax256_mx8:
        raise ValueError(
            "the 256-expert softmax router with an MXFP8 shared expert does not "
            "write caller-supplied logits; pass logits=None"
        )
    if logits is None:
        if router_weight is None and topk_ids is None:
            raise ValueError("pass router_weight, logits, or topk_ids / topk_weights")
        if softmax256_mx8:
            # The kernel reads the shared scales from the logits union slot;
            # an empty bf16 tensor keeps the C++ validation and allocation
            # cost minimal.
            logits = torch.empty(0, dtype=torch.bfloat16, device=x.device)
        else:
            n_logits = (
                router_weight.shape[0]
                if router_weight is not None and router_weight.dim() == 2
                else EXPERTS
            )
            logits = torch.empty(m, n_logits, dtype=torch.bfloat16, device=x.device)
    torch.ops.deepklox.megamoe_decode(
        x,
        logits,
        w13,
        w13_scale,
        w2,
        w2_scale,
        out,
        workspace.act,
        workspace.y,
        workspace.sync,
        True,
        routed_scaling_factor,
        0,
        router_weight,
        shared_gate_up,
        shared_down,
        shared_gate,
        topk_ids,
        topk_weights,
        x_scale,
        swiglu_limit,
        shared_gate_up_scale,
        shared_down_scale,
        router_bias,
        expert_start,
        router_x,
        shared_mod,
        shared_rem,
        shared_expert,
        scoring_id,
        clamp_shared,
        is_padding,
        bias13,
        bias2,
        is_per_expert,
    )
    return out


# The former name of ``megamoe_decode``, kept for callers that have not moved yet.
megamoe_decode_mxfp4 = megamoe_decode

---
applyTo: "csrc/**"
description: "Keep tensor strides and global offsets int64 so they never overflow int32. Applied when generating, optimizing or reviewing kernels, host launchers and params structs."
---

# Stride / offset overflow (mandatory)

Global offsets are `index * stride` in elements of the pointer type and wrap
at 2^31 - 1. Example: in #551, paged FP4 MQA logits stored `kv_stride0` as
`int32_t`; `physical_block * kv_stride0` wrapped past block ~11214 at a
191488 B page stride and hung the GPU.

- **SO-1** Strides, sizes and `numel()` stay `int64_t` end to end.
- **SO-2** Widen to int64 before the multiply.
- **SO-3** Treat outer indices (block ids, `cu_seqlens`, slots) as unbounded.
- **SO-4** Narrow to int32 only with a proven bound and an int64 check.
- **SO-5** Narrow hardware fields need an int64 host guard or a rebase.
- **SO-6** A stride fix ships with a test crossing 2^31 elements.

When reviewing, trace `t.stride()` → launcher local → params field → kernel
expression; any 32-bit hop is a finding. Report as
`[SO-n] path:line — what can overflow and when — fix`.

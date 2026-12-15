---
applyTo: "csrc/**,deepklox/**"
description: "DeepKLOX op coding rules and SYCL-TLA usage rules. Applied when generating, optimizing or reviewing kernels, host launchers and Python op wrappers."
---

# Op coding rules (mandatory)

An op (host launcher + kernel) must be a pure function of its inputs:
stateless, self-contained, XPUGraph compatible. Apply these rules to every
new or changed line, when writing, optimizing, and reviewing.

Keep the rule IDs here in sync with `AGENTS.md`.

- **OP-1** No host-device sync; the host never reads device tensor data.
- **OP-2** XPUGraph compatible: grid and kernel choice from host-known info;
  current queue; side queues from the torch pool, joined by events.
- **OP-3** SYCL-TLA API layer: CuTe encouraged, Collective allowed, Kernel
  API discouraged (justify), Device API disallowed.
- **OP-4** Plain layout unless the interface declares a blocked one; weights
  only via a prepack API.
- **OP-5** All global memory through the torch allocator; no raw device
  allocation.
- **OP-6** No device tensors or device pointers kept across calls.
- **OP-7** Respect the user's input data types (no silent precision
  reduction): dtype-driven kernel choice, no silent
  downcast or common-dtype cast, FP8 scales required (never default 1.0), output
  dtype follows the query, FP32 accumulation.
- **TLA-1** Only sycl-tla public `include/` headers; no kernel code from
  sycl-tla `applications/` or `examples/`.

A speedup never justifies a violation; if one seems necessary, ask.

## Reviewing

- Report confirmed findings as `[RULE-ID] path:line — problem — fix`.
  Violations on changed lines block the change; Kernel API use without a
  reason needs justification; pre-existing violations in touched files are
  non-blocking notes.

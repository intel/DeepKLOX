# QSA 40-row decode optimization

BF16 decode has a separate reciprocal-page-division specialization for 40 rows,
12 query heads and one KV head, D256, eight local partitions and one global
split. Non-power-of-two pages use exact CUTLASS `FastDivmod` constants computed
on the host, then unsigned `sycl::mul_hi` and a shift on the device.

For 10 requests × 4 query tokens, 32K context and page1664, paired op_bench
event medians improved by 0.70% / 0.80% on physical GPU0 / GPU1:
0.106015 → 0.105273 ms and 0.106397 → 0.105549 ms. This is a small operator
gain. It is not an end-to-end model decoding speedup.

This specialization preserves the existing six-head subgroups, SIMD16 DPAS,
512-GRF setting, fused sparse gather/attention, and local SLM reduction. It does
not materialize a gathered KV workspace or launch a merge. Its profiler name
is `qsa_decode_kernel_t<12, 8, true>`.

Other batches, head groups, local/global split configurations and prefill use
the original division kernel (`FastDiv=false`). Power-of-two pages retain the
original shift/mask path. This restriction follows a measured regression of
the unrestricted reciprocal implementation at 128 rows; the optimization is
deliberately confined to the requested workload.

The host reads `k_cache.size(1)` and other tensor metadata and performs pure
integer arithmetic. It does not read GPU tensor contents, call `.item()`,
copy device data, or synchronize the device. Graph capture records the kernel
arguments; replay bypasses host setup. Changing the page size or tensor shape
requires the usual graph recapture.

Page sizes must fit positive int32. Negative tokens, out-of-range token IDs,
invalid requests, and invalid page-table entries keep the original masking
behavior. Tests include int32 extremes, page boundaries, empty selections,
local/global splits, strided layouts and the legacy BF16-query/FP8-KV path.

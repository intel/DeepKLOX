# QSA attention at TP8

Qwen's attention configuration has24 query heads,2 KV heads and head dimension256.
At TP8 each rank owns3 query heads and one replicated KV head. Four ranks share
each global KV head. DeepKloX consumes the rank-local query and cache tensors;
the model adapter supplies the correct replicated KV head.

BF16-query attention supports exact query/KV head ratios3,6 and12 for both BF16
and legacy FP8-e4m3 KV caches. Full-FP8 Q/K/V already supports ratio3 through the
PR244 implementation. Include3 in `DEEPKLOX_QSA_HEAD_GROUP_NUMS` when building;
the default `all` includes it.

The BF16 and legacy FP8-KV paths use a three-head `XE_DPAS_TT<3>` chunk at ratio3.
Ratios6 and12 retain their existing six-head chunks. BF16 decode supports the
same local partitions1/2/4/8 and global split-KV merge as the other ratios. The
merge already masks its final four-head block, including a three-head output.
Legacy FP8-KV continues to use its register-widening prefill kernel for all row
counts. Query type, cache scales, masking, output dtype and API are unchanged.

The prior exact-divmod optimization remains restricted to its measured ratio12
40-row case. TP8 uses the original division/shift addressing. No ratio12
performance gain is assumed to transfer to ratio3.

`tests/test_qsa_tp8.py` independently computes reference attention on CPU in
FP32 from stored BF16 queries or dequantized FP8 KV values. It covers3Q/1KV and
ratio3 with multiple KV heads, power-of-two and non-power-of-two pages, local
and global splits, empty partitions, invalid request/token/page IDs, masked NaN
cache slots, strided tensors, output sentinels, custom scales, zero rows, the
actual40-row32K case and changed-input graph capture/replay.

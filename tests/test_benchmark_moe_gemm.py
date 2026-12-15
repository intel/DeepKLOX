# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""benchmarks/benchmark_moe_gemm.py's statistics, in isolation.

median() and summarize() are pure Python with no torch/deepklox import at
module level, so this loads the script directly (it is not an installed
package) and runs with no GPU and no XPU build -- plain `pytest
tests/test_benchmark_moe_gemm.py`.

Guards the even-iteration-count regression (median() picked the upper-middle
sample instead of averaging the two middle ones) and the
trimmed-mean-vs-median mismatch (the reported KPI must be a median, the same
statistic summarize()'s third element uses, not its trimmed mean).
"""

import importlib.util
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_moe_gemm",
    Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_moe_gemm.py",
)
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)


def _without_count_fingerprint(name):
    """Strip the trailing ``_c<crc32>`` a routed row's name() carries, so
    tests can check the router/shared-expert parts without caring about the
    exact count-vector fingerprint."""
    return re.sub(r"_c[0-9a-f]{8}$", "", name)


class TestMedian:
    def test_odd_count_is_the_middle_sample(self):
        assert bm.median([3.0, 1.0, 2.0]) == 2.0

    def test_even_count_averages_the_two_middle_samples(self):
        # This is the regression: sorted()[n // 2] alone would return 3.0 (the
        # upper-middle element), not the correct average of 2.0 and 3.0.
        assert bm.median([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)

    def test_single_sample(self):
        assert bm.median([5.0]) == 5.0

    def test_unsorted_input_is_sorted_first(self):
        assert bm.median([4.0, 1.0, 3.0, 2.0]) == pytest.approx(2.5)

    @pytest.mark.parametrize("n", [2, 4, 10, 100])
    def test_even_count_matches_a_naive_full_sort_average(self, n):
        values = [float(n - i) for i in range(n)]  # n, n-1, ..., 1
        ordered = sorted(values)
        expected = (ordered[n // 2 - 1] + ordered[n // 2]) / 2
        assert bm.median(values) == pytest.approx(expected)


class TestSummarize:
    def test_median_matches_the_standalone_median_function(self):
        # summarize()'s third element must be defined by median(), not a
        # second, independently-maintained formula.
        values = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0]
        _, _, med = bm.summarize(values)
        assert med == bm.median(values)

    def test_trimmed_mean_drops_best_and_worst(self):
        # Drops exactly the sorted min and max, leaving n - 2 samples -- not
        # "the two middle ones": with 5 samples that is 3 remaining, not 2.
        trimmed_mean, best, _ = bm.summarize([100.0, 1.0, 2.0, 3.0, 500.0])
        assert best == 1.0
        assert trimmed_mean == pytest.approx((2.0 + 3.0 + 100.0) / 3)

    def test_two_or_fewer_samples_are_not_trimmed(self):
        trimmed_mean, best, med = bm.summarize([4.0, 2.0])
        assert trimmed_mean == pytest.approx(3.0)
        assert best == 2.0
        assert med == pytest.approx(3.0)

    def test_trimmed_mean_and_median_can_legitimately_differ(self):
        # The reported KPI must use median(), not summarize()[0]: on a skewed
        # sample the two statistics disagree.
        skewed = [100.0] * 48 + [101.0] * 2 + [500.0]
        trimmed_mean, _, med = bm.summarize(skewed)
        assert trimmed_mean != med


def _make(dtype, **params):
    return bm.make_case(dict(dtype=dtype, **params))


def _case(dtype, **params):
    return bm.make_case(dict(dtype=dtype, m=64, num_experts=2, **params), iterations=1)


class TestCaseSets:
    @pytest.mark.parametrize("name", list(bm.moe_gemm_cases.CASE_SETS))
    def test_every_case_set_builds(self, name):
        cases, errors = bm.load_case_set(name)
        assert errors == []
        assert cases and all(c.spec is not None for c in cases)

    @pytest.mark.parametrize(
        "split, iterations",
        [
            (dict(m=255 * 8, num_experts=8), 100),
            (dict(m=256 * 8, num_experts=8), 20),
            (dict(m=255, num_experts=8, topk=8, ep_size=2), 100),
            (dict(m=256, num_experts=8, topk=8, ep_size=2), 20),
        ],
    )
    def test_perf_iterations_switch_at_256_rows_per_expert(self, split, iterations):
        case = bm.moe_gemm_cases._perf("bf16", "bm", n=128, k=128, **split)
        assert case["iterations"] == iterations

    def test_dtype_drops_the_other_dtypes_cases_and_errors(self, monkeypatch):
        bad = dict(dtype="bf16", m=64, num_experts=4, topk=8, router="fused_topk")
        good = dict(dtype="mxfp4", m=64, num_experts=4)
        monkeypatch.setitem(bm.moe_gemm_cases.CASE_SETS, "_test", [bad, good])
        cases, errors = bm.load_case_set("_test", dtype="mxfp4_moe")
        assert errors == [] and [(c.dtype, c.line) for c in cases] == [("mxfp4", 2)]

    def test_m_per_expert_allows_ep_size_above_the_default_expert_count(self):
        case = _make("bf16", m_per_expert=[8] * 16, ep_size=16)
        assert case.counts == [8] * 16

    def test_unknown_key_is_an_error(self):
        with pytest.raises(ValueError, match="unknown case keys: hidden_size"):
            _make("bf16", hidden_size=4096)

    def test_load_skips_the_bad_case_and_still_builds_the_next(self, monkeypatch):
        bad = dict(
            dtype="bf16",
            m=4096,
            num_experts=8,
            router="grouped_topk",
            num_expert_group=0,
        )
        good = dict(dtype="bf16", m=4096, num_experts=8)
        monkeypatch.setitem(bm.moe_gemm_cases.CASE_SETS, "_test", [bad, good])
        cases, errors = bm.load_case_set("_test")
        assert len(cases) == 1 and cases[0].line == 2
        assert len(errors) == 1
        assert errors[0][0] == 1  # the 1-based position of the bad case
        assert "num_expert_group=0" in errors[0][1]


class TestCacheMode:
    @pytest.mark.parametrize(
        "flags, cache",
        [
            ([], "clean"),
            (["--cache=dirty"], "dirty"),
            (["--cache=hot"], "hot"),
            (["--hot-cache"], "hot"),
        ],
    )
    def test_main_passes_the_cache_mode_to_run_case(self, monkeypatch, flags, cache):
        seen = []
        monkeypatch.setattr(bm, "_setup_runtime", lambda parser: (None,) * 4)
        monkeypatch.setattr(
            bm, "run_case", lambda case, args, *runtime: seen.append(args.cache) or []
        )
        monkeypatch.setattr(
            sys, "argv", ["benchmark_moe_gemm.py", "--case-set", "smoke", *flags]
        )
        bm.main()
        assert seen and set(seen) == {cache}

    def test_case_set_with_dtype_runs_only_that_dtype(self, monkeypatch, capsys):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_moe_gemm.py",
                "--case-set",
                "smoke",
                "--dtype=mxfp4",
                "--dry-run",
            ],
        )
        bm.main()
        rows = [line for line in capsys.readouterr().out.splitlines()[1:] if line]
        assert rows and all(row.split(",")[2] == "mxfp4_moe" for row in rows)

    def test_dtype_with_no_case_is_an_error(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv", ["benchmark_moe_gemm.py", "--case-set", "smoke", "--dtype=fp8"]
        )
        with pytest.raises(SystemExit, match="no case with dtype fp8"):
            bm.main()

    @pytest.mark.parametrize(
        "cache, sweeps", [("clean", ["clean"]), ("dirty", ["dirty"]), ("hot", [])]
    )
    def test_flush_sweeps_l2_in_the_cache_mode(self, monkeypatch, cache, sweeps):
        calls = []
        utils = types.ModuleType("benchmarks.utils")
        utils.flush_l2_cache = lambda mode: calls.append(mode)
        monkeypatch.setitem(sys.modules, "benchmarks.utils", utils)
        bm.l2_flush(cache)()
        assert calls == sweeps


class TestCaseRules:
    """unsupported_reason's shape and scale-dtype rules."""

    def test_int4_int8_builds_with_one_k_group(self):
        case = _case("int4_int8", n=512, k=2880)
        assert case.skip == "" and case.spec.name == "int4_int8"
        assert bm._scale_k(case) == 1

    @pytest.mark.parametrize(
        "dtype",
        [
            "bf16",
            "fp8_tensor",
            "mxfp8_e4m3",
            "mxfp4",
            "mxfp4_mxfp8",
            "fp8_block",
            "int4_int8",
        ],
    )
    @pytest.mark.parametrize("k", [80, 160, 288])
    def test_k_tails_run(self, dtype, k):
        assert _case(dtype, n=512, k=k).skip == ""

    def test_k_not_a_multiple_of_16_is_skipped(self):
        assert "K divisible by 16" in _case("bf16", n=512, k=72).skip

    def test_fp16_scales_only_for_int4_int8(self):
        case = _case("int4_int8", n=512, k=512, scale_dtype="fp16")
        assert case.skip == "" and bm._scale_bytes(case) == 2
        assert (
            "scale_dtype=fp16" in _case("mxfp4", n=512, k=512, scale_dtype="fp16").skip
        )
        assert (
            "scale_dtype=bf16"
            in _case("int4_int8", n=512, k=512, scale_dtype="bf16").skip
        )


class TestGateUp:
    """gate_up=True: one case, a fused and an unfused row over the same shape."""

    def test_case_set_gives_fused_then_unfused(self):
        cases, errors = bm.load_case_set("gate_up_sanity")
        assert errors == [] and len(cases) == 2 * len(bm.moe_gemm_cases.GATE_UP_SANITY)
        for fused, unfused in zip(cases[::2], cases[1::2]):
            assert (fused.gate_up, unfused.gate_up) == ("fused", "unfused")
            assert fused.counts == unfused.counts and fused.skip == unfused.skip == ""
            assert fused.name().endswith("_gate_up")
            assert unfused.name().endswith("_gate_up_unfused")

    def test_name_is_the_plain_name_plus_gate_up(self):
        plain = _case("mxfp8_e4m3", n=512, k=256)
        fused = _case("mxfp8_e4m3", n=512, k=256, gate_up=True)
        assert plain.gate_up == "" and plain.name() + "_gate_up" == fused.name()

    def test_output_is_half_n_in_the_byte_model(self):
        plain = _case("bf16", n=512, k=256)
        gate_up = _case("bf16", n=512, k=256, gate_up=True)
        half_d_mb = plain.total_m * 256 * bm.OUTPUT_BYTES * 1e-6
        assert bm.traffic_mb(plain) - bm.traffic_mb(gate_up) == pytest.approx(half_d_mb)
        assert bm.flop(plain) == bm.flop(gate_up)

    @pytest.mark.parametrize(
        "dtype, params, reason",
        [
            ("fp8_block", dict(n=512, k=256), "fp8_block"),
            ("bf16", dict(n=512, k=256, bias=True), "no bias"),
            ("bf16", dict(n=480, k=256), "N divisible by 64"),
        ],
    )
    def test_rejected(self, dtype, params, reason):
        assert reason in _case(dtype, gate_up=True, **params).skip

    def test_ci_sets_hold_every_gate_up_dtype(self):
        for name in ("regression_smoke_gate_up", "regression_full_gate_up"):
            cases, errors = bm.load_case_set(name)
            assert errors == [] and all(c.skip == "" for c in cases)
            assert {c.spec.name for c in cases} == set(bm.moe_gemm_cases.GATE_UP_DTYPES)

    def test_fused_is_unsupported_on_a_build_without_the_op(self):
        cases, _ = bm.load_case_set("regression_smoke_gate_up", dtype="bf16")
        def old_moe_gemm(a, b, a_scale=None, b_scale=None, *, m_counts, uniform_m=None):
            pass

        def new_moe_gemm(a, b, a_scale=None, b_scale=None, *, m_counts, activation=None):
            pass

        def old_prepack(b, activation_dtype=None):
            pass

        def new_prepack(b, activation_dtype=None, gate_up=False):
            pass

        def build(moe_gemm, prepack):
            return type("Deepklox", (), {"moe_gemm": staticmethod(moe_gemm),
                                         "prepack_moe_weights_xe3": staticmethod(prepack)})()

        for old_build in (build(old_moe_gemm, old_prepack), build(new_moe_gemm, old_prepack)):
            cases, _ = bm.load_case_set("regression_smoke_gate_up", dtype="bf16")
            bm.skip_unbuilt_ops(cases, old_build)
            assert "activation" in cases[0].skip and cases[1].skip == ""
        cases, _ = bm.load_case_set("regression_smoke_gate_up", dtype="bf16")
        new_build = build(new_moe_gemm, new_prepack)
        bm.skip_unbuilt_ops(cases, new_build)
        assert all(c.skip == "" for c in cases)


class TestUniformRouterUnchanged:
    """Cases with no router keep the plain even split and name."""

    def test_counts_and_name_are_untouched(self):
        case = _make("bf16", m=4096, num_experts=8, topk=1)
        assert case.router == "uniform"
        assert case.counts == [512] * 8
        assert case.name() == "bf16_moe/MoEGEMM/t4096_tpg4096_e8x2880x2880_uniform"

    def test_explicit_m_per_expert_is_still_the_plain_list(self):
        case = _make("bf16", m_per_expert=[10, 20, 30])
        assert case.router == "uniform"
        assert case.counts == [10, 20, 30]
        assert case.name() == "bf16_moe/MoEGEMM/t4096_tpg60_e3x2880x2880_dynamic_m"


class TestFusedTopk:
    def test_counts_sum_to_tokens_times_topk(self):
        case = _make("bf16", m=4096, num_experts=32, topk=4, router="fused_topk")
        assert sum(case.counts) == 4096 * 4
        assert len(case.counts) == 32

    def test_every_tokens_k_ids_are_distinct(self):
        ids = bm.route_expert_ids("fused_topk", 500, 64, 8, 1, 1, "softmax", False, 1)
        assert all(len(set(row.tolist())) == 8 for row in ids)

    def test_name_carries_the_router_suffix(self):
        case = _make("bf16", m=4096, num_experts=8, topk=1, router="fused_topk")
        assert _without_count_fingerprint(case.name()).endswith("_fused_topk")


class TestGroupedTopk:
    def test_ids_fall_within_the_kept_groups(self):
        # 16 experts, 4 groups of 4; keep 2 groups -> every token's ids must
        # land in at most 2 distinct groups.
        ids = bm.route_expert_ids("grouped_topk", 200, 16, 2, 4, 2, "softmax", False, 1)
        for row in ids:
            groups = {int(expert_id) // 4 for expert_id in row}
            assert len(groups) <= 2

    def test_no_bias_uses_the_group_max(self):
        # group0 = [9, 0] (max 9, top-2 sum 9); group1 = [5, 5] (max 5, top-2
        # sum 10): the two group-scoring rules disagree on which group wins.
        scores = np.array([[9.0, 0.0, 5.0, 5.0]], dtype=np.float32)
        kept = bm._grouped_topk_ids(scores, 1, 2, 1, use_top2_sum=False)
        assert kept[0, 0] in (0, 1)

    def test_bias_present_uses_the_top_2_sum(self):
        scores = np.array([[9.0, 0.0, 5.0, 5.0]], dtype=np.float32)
        kept = bm._grouped_topk_ids(scores, 1, 2, 1, use_top2_sum=True)
        assert kept[0, 0] in (2, 3)

    def test_counts_sum_to_tokens_times_topk(self):
        case = _make(
            "bf16",
            m=4096,
            num_experts=256,
            topk=8,
            router="grouped_topk",
            scoring_func="sigmoid",
            num_expert_group=8,
            topk_group=4,
            e_score_correction_bias=True,
        )
        assert sum(case.counts) == 4096 * 8
        assert len(case.counts) == 256


_FUSED = dict(m=4096, num_experts=32, topk=4, router="fused_topk")


class TestDeterminism:
    def _case(self, seed=None):
        return _make("bf16", **_FUSED, router_seed=seed)

    def test_same_case_gives_the_same_counts_every_time(self):
        assert self._case().counts == self._case().counts

    def test_different_seed_gives_different_counts(self):
        assert self._case(1).counts != self._case(2).counts

    def test_default_seed_is_derived_from_the_workload_only(self):
        assert self._case().router_seed == bm._default_router_seed(
            tokens=4096,
            n=2880,
            k=2880,
            global_experts=32,
            topk=4,
            ep_size=1,
            router="fused_topk",
            scoring_func="softmax",
            num_expert_group=1,
            topk_group=1,
            e_score_correction_bias=False,
            num_fused_shared_experts=0,
        )

    def test_default_seed_ignores_dtype_bm_name_iterations_and_verify(self):
        first = _make("bf16", **_FUSED)
        second = _make(
            "fp8_block", **_FUSED, bm_name="Other", iterations=9, verify="device"
        )
        assert first.router_seed == second.router_seed
        assert first.counts == second.counts
        first_fingerprint = re.search(r"_c[0-9a-f]{8}$", first.name()).group()
        second_fingerprint = re.search(r"_c[0-9a-f]{8}$", second.name()).group()
        assert first_fingerprint == second_fingerprint

    def test_default_seed_changes_with_n(self):
        assert (
            _make("bf16", **_FUSED).router_seed
            != _make("bf16", **_FUSED, n=1440).router_seed
        )

    def test_default_seed_changes_with_topk(self):
        first = _make("bf16", **_FUSED)
        second = _make("bf16", **(_FUSED | dict(topk=2)))
        assert first.router_seed != second.router_seed

    def test_default_seed_changes_with_a_router_knob(self):
        grouped = dict(m=4096, num_experts=32, topk=4, router="grouped_topk")
        first = _make("bf16", **grouped, num_expert_group=4, topk_group=2)
        second = _make("bf16", **grouped, num_expert_group=8, topk_group=4)
        assert first.router_seed != second.router_seed


class TestNameCountFingerprint:
    """A routed case's name() must not collide with another routed case of
    the same shape whose routing knobs give different counts (they would
    otherwise be recorded, and averaged, under the same name)."""

    def test_different_router_seed_with_different_counts_gives_different_names(self):
        first = _make("bf16", **_FUSED, router_seed=1)
        second = _make("bf16", **_FUSED, router_seed=2)
        assert first.counts != second.counts  # the premise: the knob changed the counts
        assert first.name() != second.name()

    def test_same_case_built_twice_gives_the_same_name(self):
        assert (
            _make("bf16", **_FUSED, router_seed=1).name()
            == _make("bf16", **_FUSED, router_seed=1).name()
        )


class TestEpSizeSlice:
    def test_local_expert_count_is_global_over_ep_size(self):
        case = _make("bf16", **_FUSED, ep_size=4)
        assert len(case.counts) == 32 // 4


class TestRoutingSimulationStrategies:
    def test_uniform_random_ids_are_distinct_per_token(self):
        ids = bm.route_expert_ids(
            "uniform_random", 300, 32, 4, 1, 1, "softmax", False, 1
        )
        assert all(len(set(row.tolist())) == 4 for row in ids)

    def test_normal_routing_sums_to_tokens_times_topk(self):
        case = _make(
            "bf16",
            m=4096,
            num_experts=32,
            topk=4,
            routing_simulation_strategy="normal_routing",
        )
        assert sum(case.counts) == 4096 * 4

    def test_strategy_overrides_router(self):
        case = _make(
            "bf16",
            m=4096,
            num_experts=32,
            topk=4,
            router="grouped_topk",
            routing_simulation_strategy="uniform_random",
        )
        assert case.router == "uniform_random"
        assert _without_count_fingerprint(case.name()).endswith("_uniform_random")


class TestSharedExpert:
    def test_appends_tokens_over_ep_size(self):
        case = _make(
            "bf16", m=4096, num_experts=8, ep_size=2, num_fused_shared_experts=1
        )
        assert case.counts[-1] == 4096 // 2
        assert len(case.counts) == 8 // 2 + 1  # ep_size divides the uniform split too
        assert case.name().endswith("_shared1")

    def test_works_with_a_router(self):
        case = _make(
            "bf16",
            m=4096,
            num_experts=8,
            topk=2,
            router="fused_topk",
            num_fused_shared_experts=2,
        )
        assert case.counts[-2:] == [4096, 4096]
        assert _without_count_fingerprint(case.name()).endswith("_fused_topk_shared2")


class TestCliDefaultAndCaseOverride:
    _PLAIN = dict(dtype="bf16", m=4096, num_experts=8, topk=1)

    def test_cli_default_applies_when_the_case_has_none(self):
        case = bm.make_case(self._PLAIN, default_router="fused_topk")
        assert case.router == "fused_topk"

    def test_case_router_wins_over_the_cli_default(self):
        case = bm.make_case(
            self._PLAIN | dict(router="grouped_topk"), default_router="fused_topk"
        )
        assert case.router == "grouped_topk"

    def test_cli_default_does_not_apply_to_an_explicit_m_list(self):
        case = bm.make_case(
            dict(dtype="bf16", m_per_expert=[10, 20, 30]), default_router="fused_topk"
        )
        assert case.router == "uniform"
        assert case.counts == [10, 20, 30]

    def test_cli_strategy_default_overrides_cli_router_default(self):
        case = bm.make_case(
            self._PLAIN, default_router="fused_topk", default_strategy="normal_routing"
        )
        assert case.router == "normal_routing"


class TestRouterErrors:
    def test_router_with_m_per_expert_is_an_error(self):
        with pytest.raises(ValueError):
            _make("bf16", m_per_expert=[10, 20], router="fused_topk")

    def test_strategy_with_m_per_expert_is_an_error(self):
        with pytest.raises(ValueError):
            _make(
                "bf16",
                m_per_expert=[10, 20],
                routing_simulation_strategy="uniform_random",
            )

    def test_unknown_router_name_is_an_error(self):
        with pytest.raises(ValueError):
            _make("bf16", router="nope")

    def test_topk_exceeding_experts_is_an_error(self):
        with pytest.raises(ValueError):
            _make("bf16", m=64, num_experts=4, topk=8, router="fused_topk")

    def test_num_expert_group_zero_is_an_error(self):
        with pytest.raises(ValueError):
            _make(
                "bf16",
                m=4096,
                num_experts=8,
                topk=1,
                router="grouped_topk",
                num_expert_group=0,
            )

    def test_topk_group_zero_is_an_error(self):
        with pytest.raises(ValueError):
            _make(
                "bf16",
                m=4096,
                num_experts=8,
                topk=1,
                router="grouped_topk",
                num_expert_group=2,
                topk_group=0,
            )


class TestSmallBatch:
    def test_32_tokens_8_way_256_experts_has_zero_count_experts(self):
        case = _make("bf16", m=32, num_experts=256, topk=8, router="fused_topk")
        assert len(case.counts) == 256
        assert sum(case.counts) == 32 * 8
        assert any(c == 0 for c in case.counts)


class TestRoutePerformance:
    def test_131072_tokens_512_experts_builds_quickly(self):
        start = time.perf_counter()
        case = _make("bf16", m=131072, num_experts=512, topk=8, router="fused_topk")
        elapsed = time.perf_counter() - start
        assert sum(case.counts) == 131072 * 8
        assert elapsed < 5.0  # generous CI margin

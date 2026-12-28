/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Prepares and launches one MoE grouped-GEMM kernel: prepare_kernel<Config> takes
           Config's kernel (select_flavor's choice), builds its arguments and divmods, and packs them into a
           MoePreparedKernel (moe_api.hpp); launch_prepared<Config> submits it. Both go
           through visit_kernel, the single source of truth for which compile-time kernel a
           GreedyKernel's runtime choices map to; launch_prepared takes that kernel's
           epilogue-bias twin when PreparedKernel::bias is set (the divmods do not depend on it).
           Kernel lambdas sit in function templates, not generic lambdas, because GCC's
           host-compiler capture (-fsycl-host-compiler=g++) differs from the device
           compiler's and trips SYCL's kernel-lambda size check. */

#pragma once

#include <cute/tensor.hpp>
#include <cute/arch/copy_xe_2d.hpp>   // XeStoreCachePolicy
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include "register_policy.h"  // DEEPKLOX_GRF_PROP

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp"                  // MoeSetup, MoePreparedKernel
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"         // GreedyArguments
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"   // the kernel types of a Config
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select.hpp" // GreedyKernel

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_rules.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/kernel/xe_moe_gemm_greedy.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/kernel/xe_moe_gemm_decode.hpp"

namespace deepklox::moe {

// Unique sycl kernel name. Trailing Config is required: A/B/D + layouts + TileShape aren't
// unique alone (e.g. fp8-tensor and mxfp8-e4m3 share them but differ in scaling). KindTag
// distinguishes the GreedyKind variants a single Config instantiates. BigKPrefetchTag
// further splits the mxfp4 BigK Tiny/All kernels into their two prefetch-distance variants
// (0 and 2); every other kernel uses only one value, so it costs them no extra kernel.
template <typename, typename, typename, typename, typename, typename, typename,
          typename = void, typename = void>
class GemmCuteName;
// Kernel-name tag of the dynamic-M kernel built with the tile handout (launch_kernel_kind
// WorkStealing), so it gets a name apart from the grid-stride one of the same kind.
template <deepklox::moe::kernel::GreedyKind KKind>
class GreedyWorkStealingKind;
// Kernel-name tag of an epilogue-bias kernel, so it gets a name apart from the no-bias one of
// the same kind.
template <class KindTag>
class GreedyBiasKind;
// Kernel-name tag of a gate/up kernel, per Activation, so it gets a name apart from the plain
// kernel and from the other activation's kernel of the same Config (different store and arguments).
template <class KindTag, class Activation>
class GreedyGateUpKind;

// D-store cache policy override for the greedy epilogue, every dtype. Policy name is the
// block2d message's .L1.L2.L3 cache-control fields. D is written once and never read
// again, so it skips L2 (would otherwise evict the A/B lines the next K-iteration
// re-reads). L1 stays write-back since the store is narrower than a cacheline. CRI has no
// L3, so the third field is inert (kWB_UC_WB is the same policy on this part).
//
// cute::C<XeStoreCachePolicy> in the GmemTiledCopyD slot overrides the cache policy alone:
// get_block_2d_copy_D forwards it to make_block_2d_copy_D<policy>, store geometry unchanged.
template <typename ElementA>
using GreedyDStoreOverride = cute::C<cute::XeStoreCachePolicy::kWB_UC_UC>;

// mxfp8 and mxfp4 non-gate/up kernels: tiny-expert tiles store D with the default cache policy.
template <class Config, bool kGateUp, typename ElementA>
using GreedyDStoreFor =
    std::conditional_t<(kHasMxfp8StoreVariants<Config> || kHasMxfp4Variants<Config>) && !kGateUp,
                       deepklox::moe::kernel::MoeTinyExpertDefaultStore<GreedyDStoreOverride<ElementA>>,
                       GreedyDStoreOverride<ElementA>>;

// On CRI this L2-bypassing store corrupts the unwritten bytes of a partly written 64-byte
// line, so no two workgroups' D tiles may share a line: every tile's N extent is whole lines.
// moe_gemm checks the same for output rows (grouped_gemm.cpp).
inline constexpr int64_t kMoeOutputLineBytes = 64;
// Threads of the greedy kernels one Xe core holds (32 subgroups of 16).
inline constexpr size_t kMoeCoreThreads = 512;

// The one kernel-properties list every greedy and decode launch submits with: Xe3p's sub-group
// size, the grf_size<512> register split (deepklox builds this kernel only for Xe3p; moe_launch.hpp's
// GRF size is tuned for it alone), and scratch_words int32_t's of work-group scratch memory for
// the decode plan / tile-claim scratch (a local_accessor would cost the command-group handler
// queue.parallel_for otherwise skips -- DPC++'s direct kernel submission -- which is most of the
// host launch cost).
inline auto moe_kernel_properties(size_t scratch_words) {
  namespace syclex = sycl::ext::oneapi::experimental;
  static_assert(MOE_XE35, "moe_launch.hpp's GRF size is tuned for Xe3p (MOE_XE35) only");
  return syclex::properties{syclex::sub_group_size<cute::intel::_SGSize::value>, DEEPKLOX_GRF_PROP(512),
                            syclex::work_group_scratch_size(scratch_words * sizeof(int32_t))};
}

// What prepare_kernel builds and MoePreparedKernel::storage holds for Config: the launch
// arguments, the kernel select_kernel picked, and that kernel's divmods (computed through
// the same visit_kernel dispatch launch_prepared uses, so they always match the kernel
// that actually runs). Trivially copyable and small enough to fit MoePreparedKernel::storage.
// bias is the optional epilogue bias [num_experts, N], row-major (MoeBias: fp32, bf16 or
// fp16): D = A B + bias in fp32, as sglang's fused_experts bias. Only the bias kernels capture
// it (GreedyBiasKernelArguments), so the other kernels' captures keep their layout.
template <class Config>
struct PreparedKernel {
  GreedyArguments<Config> args;
  GreedyKernel kernel;
  deepklox::moe::kernel::GreedyDivmods divmods;
  deepklox::moe::kernel::MoeBias bias{};   // device [num_experts, N]; null data: no bias
  deepklox::moe::kernel::MoeGateUpQuantArgs quant{};   // MoeSiluMxQuantActivation: the quantized D
};

namespace detail {

// What the kernel lambda captures: the arguments, then the kernel's choices, at fixed
// offsets (GreedyArguments fills 80 bytes, so is_dynamic_m starts right after it).
// Changing this layout can move the codegen of kernels that never read the moved fields.
template <class Config>
struct GreedyKernelArguments : GreedyArguments<Config> {
  bool is_dynamic_m = false;   // not read by the kernel
  bool use_decode_plan = false;
  int16_t mid_max_m = 0;       // GreedyKernel::mid_max_m
  int sm_count = 0;
  MemoryConfig memory_config = MemoryConfig::kLarge;   // not read by the kernel
  deepklox::moe::kernel::GreedyDivmods divmods{};
  int32_t store_spins = 0;   // greedy_store_spins
  int32_t a_rows = 0;        // GreedySchedule::a_rows
  int32_t mix_hot_rows = 0;  // GreedySchedule::mix_hot_rows
};

// The work-stealing kernel's capture: GreedyKernelArguments plus its tile handout. Only that
// kernel captures it, so every other kernel's capture keeps its layout.
template <class Config>
struct GreedyWorkStealingKernelArguments : GreedyKernelArguments<Config> {
  deepklox::moe::kernel::GreedySchedule schedule;
};

// A bias kernel's capture: its no-bias capture (Base) plus the bias, last. Only the bias
// kernels capture it.
template <class Base>
struct GreedyBiasKernelArguments : Base {
  deepklox::moe::kernel::MoeBias bias{};
};

// A quantized-output gate/up kernel's capture: its no-bias capture plus the quantized output, last.
template <class Base>
struct GreedyQuantOutKernelArguments : Base {
  deepklox::moe::kernel::MoeGateUpQuantArgs quant{};
};

template <class Args>
inline deepklox::moe::kernel::MoeGateUpQuantArgs greedy_quant_of(Args const &) { return {}; }
template <class Base>
inline deepklox::moe::kernel::MoeGateUpQuantArgs greedy_quant_of(GreedyQuantOutKernelArguments<Base> const &args) {
  return args.quant;
}

template <class Args>
inline deepklox::moe::kernel::MoeBias greedy_bias_of(Args const &) { return {}; }
template <class Base>
inline deepklox::moe::kernel::MoeBias greedy_bias_of(GreedyBiasKernelArguments<Base> const &args) {
  return args.bias;
}

template <class Config>
inline deepklox::moe::kernel::GreedySchedule greedy_schedule_of(GreedyKernelArguments<Config> const &args) {
  deepklox::moe::kernel::GreedySchedule schedule;
  schedule.store_spins = args.store_spins;
  schedule.a_rows = args.a_rows;
  schedule.mix_hot_rows = args.mix_hot_rows;
  return schedule;
}
template <class Config>
inline deepklox::moe::kernel::GreedySchedule
greedy_schedule_of(GreedyWorkStealingKernelArguments<Config> const &args) {
  deepklox::moe::kernel::GreedySchedule schedule = args.schedule;
  schedule.store_spins = args.store_spins;
  schedule.a_rows = args.a_rows;
  schedule.mix_hot_rows = args.mix_hot_rows;
  return schedule;
}

// Delay after each D store. On the mxfp4 small-K kernel at uniform M, small memory: every
// workgroup does equal work, so D stores land in lockstep and collide in HBM. A short spin
// spreads them. Dynamic M (the All kind) and every other kernel: 0.
inline constexpr int32_t kStoreSpins = 5;
template <class Config, deepklox::moe::kernel::GreedyKind KKind>
int32_t greedy_store_spins(MemoryConfig memory_config) {
  constexpr bool kMxFp4SmallK = Config::small_k && cute::is_same_v<typename Config::Element, cutlass::float_e2m1_t>;
  return kMxFp4SmallK && KKind != deepklox::moe::kernel::GreedyKind::All && memory_config == MemoryConfig::kSmall ? kStoreSpins : 0;
}

// The kernel's FastDivmods, built on the host from the kernel's own grid.
template <deepklox::moe::kernel::GreedyKind KKind, class Tiles, class Config>
deepklox::moe::kernel::GreedyDivmods greedy_divmods(GreedyArguments<Config> const &a, int32_t mid_max_m) {
  const GreedyGridFor<KKind, Tiles, Config> grid(a.num_experts, a.N, a.K, mid_max_m);
  const int32_t tiles_per_expert = static_cast<int32_t>(grid.expert_tiles(a.uniform_m).tiles());
  return {cutlass::FastDivmod(grid.normal_n_tiles), cutlass::FastDivmod(grid.mid_n_tiles),
          cutlass::FastDivmod(grid.tiny_n_tiles),
          cutlass::FastDivmod(grid.divisor_of(tiles_per_expert))};
}

// One compile-time (expert kind, BigK prefetch distance, tile handout) kernel of Config,
// submitted to queue; for the mxfp4 kinds, kernel.kloop_barrier and kernel.store_policy
// name the k-loop barrier and D store policy variant (for the mxfp8 kinds, the D store
// policy variant). BigKPrefetchDistance only reaches the scaled kernel. The kernel strides
// B by weights_k, B's K as stored (deepklox::moe::kernel::stored_b_k: K, or the padded K of
// a K tail). WorkStealing (All only) is a kernel of its own, so a grid-stride launch runs
// without it. prepared.args already carries the fp16-scales pointer swap (prepare_kernel did
// it once, instead of launch repeating it). kBias adds prepared.bias in the epilogue: a
// kernel of its own, at store policy 0 only, which a bias kernel runs as MoeDeferStoreOff
// (D stored after the epilogue). Each queue.parallel_for compiles only where
// kernel_compiled<Config> (moe_kernel_flavor_select.hpp) says so.
// Activation: MoeNoActivation, or the gate/up GEMM's (no bias).
template <class Config, deepklox::moe::kernel::GreedyKind KKind, int32_t BigKPrefetchDistance, bool WorkStealing,
          bool kBias, class TinyTiles = Config, class Activation = deepklox::moe::kernel::MoeNoActivation>
void launch_kernel_kind(sycl::queue &queue, PreparedKernel<Config> const &prepared) {
  GreedyArguments<Config> const &args = prepared.args;
  GreedyKernel const &kernel = prepared.kernel;
  using ElementA = typename Config::Element;
  using ElementB = WeightFor<Config>;
  using ElementD = typename Config::ElementOutput;
  using LayoutA = typename Config::LayoutA;
  using LayoutB = typename Config::LayoutB;
  using LayoutD = typename Config::LayoutD;
  using LargeBucketTile = typename Config::LargeBucketTile;
  using Tiles = GreedyTilesFor<Config, TinyTiles>;
  static_assert(Tiles::every_bucket_n_multiple_of(kMoeOutputLineBytes / sizeof(ElementD)),
                "a D tile's N times sizeof(ElementD) must be a multiple of kMoeOutputLineBytes: "
                "pad the tile's N up to the next multiple (32 elements for bf16)");
  constexpr bool kBlockFp8 = Config::scale_kind == ScaleKind::BlockFp8;
  // Whether this is Config's small-M ladder's Tiny kernel: kernel_compiled's `ladder`.
  constexpr bool kLadder = !cute::is_same_v<TinyTiles, Config>;
  constexpr bool kGateUp = deepklox::moe::kernel::kMoeGateUp<Activation>;
  constexpr bool kQuantOut = deepklox::moe::kernel::kMoeQuantOut<Activation>;
  // kernel_compiled's `bias`: a bias or gate/up kernel, compiled at store policy 0 only.
  constexpr bool kPolicyZeroTwin = kBias || kGateUp;

  // The kernel lambdas capture this one struct, so the launch sets one kernel
  // argument instead of one per field. The plan is only built by the all-buckets
  // (dynamic-M) kernel; every other kind reserves no SLM for it.
  static_assert(!WorkStealing || KKind == deepklox::moe::kernel::GreedyKind::All, "the tile handout is dynamic-M only");
  using NoBiasKernelArguments = std::conditional_t<WorkStealing, GreedyWorkStealingKernelArguments<Config>,
                                                   GreedyKernelArguments<Config>>;
  std::conditional_t<kBias, GreedyBiasKernelArguments<NoBiasKernelArguments>,
                     std::conditional_t<kQuantOut, GreedyQuantOutKernelArguments<NoBiasKernelArguments>,
                                        NoBiasKernelArguments>>
      kernel_args{};
  static_cast<GreedyArguments<Config> &>(kernel_args) = args;
  if constexpr (kBias) {
    kernel_args.bias = prepared.bias;
  }
  kernel_args.is_dynamic_m = KKind == deepklox::moe::kernel::GreedyKind::All;
  kernel_args.mid_max_m = static_cast<int16_t>(kernel.mid_max_m);
  kernel_args.use_decode_plan = KKind == deepklox::moe::kernel::GreedyKind::All && kernel.use_decode_plan;
  kernel_args.sm_count = kernel.device.sm_count;
  kernel_args.memory_config = kernel.device.memory_config;
  kernel_args.divmods = prepared.divmods;
  kernel_args.store_spins = greedy_store_spins<Config, KKind>(kernel_args.memory_config);
  kernel_args.a_rows = kernel.schedule.a_rows;
  kernel_args.mix_hot_rows = kernel_args.use_decode_plan ? kernel.schedule.mix_hot_rows : 0;
  const bool fp16_scales = args.scales_a_fp16 != nullptr;
  if constexpr (WorkStealing) {
    kernel_args.schedule = kernel.schedule;
  }
  if constexpr (kQuantOut) {
    kernel_args.quant = prepared.quant;
  }
  const int32_t plan_words = deepklox::moe::kernel::greedy_scratch_words(
      kernel_args.num_experts, kernel_args.use_decode_plan, kernel_args.mix_hot_rows > 0, WorkStealing);
  const size_t scratch_words = kQuantOut && Tiles::kQuantStageWords > 0
                                   ? deepklox::moe::kernel::greedy_quant_stage_offset(plan_words) + Tiles::kQuantStageWords
                                   : plan_words;

  // A core holds 512 threads of these kernels: half-width tiles (256 threads) run two workgroups a core.
  const size_t threads_per_workgroup = Tiles::kThreads;
  static_assert(kMoeCoreThreads % Tiles::kThreads == 0, "a core holds a whole number of workgroups");
  constexpr size_t kWorkgroupsPerCore = kMoeCoreThreads / Tiles::kThreads;
  sycl::range<3> local_range  = {1, 1, threads_per_workgroup};
  sycl::range<3> group_range  = {1, 1, static_cast<size_t>(kernel.device.sm_count) * kWorkgroupsPerCore};
  sycl::range<3> global_range = {local_range[0] * group_range[0],
                                 local_range[1] * group_range[1],
                                 local_range[2] * group_range[2]};

  namespace syclex = sycl::ext::oneapi::experimental;
  const auto kernel_props = moe_kernel_properties(scratch_words);

  // Kernel names carry TinyTiles: Config itself, or its small-M ladder (a type of its own),
  // so a ladder's Tiny kernel never shares a name with Config's.
  using NoBiasKindTag = std::conditional_t<WorkStealing, GreedyWorkStealingKind<KKind>,
                                           std::integral_constant<deepklox::moe::kernel::GreedyKind, KKind>>;
  using BiasKindTag = std::conditional_t<kBias, GreedyBiasKind<NoBiasKindTag>, NoBiasKindTag>;
  using KindTag = std::conditional_t<kGateUp, GreedyGateUpKind<BiasKindTag, Activation>, BiasKindTag>;
  const int32_t weights_k = deepklox::moe::kernel::stored_b_k<ElementB>(args.K);
  if constexpr (!kIsScaled<Config>) {
    if constexpr (kernel_compiled<Config>(KKind, kLadder, BigKPrefetchDistance, WorkStealing,
                                          /*kloop_barrier=*/true, /*store_policy=*/0, kPolicyZeroTwin)) {
      queue.parallel_for<
          GemmCuteName<ElementA, ElementA, ElementD, LayoutA, LayoutB, LargeBucketTile, TinyTiles,
                       KindTag>>(
          sycl::nd_range<3>(global_range, local_range), kernel_props, [=](auto) {
            deepklox::moe::kernel::MoEGEMMGreedy<KKind, Config::no_mid, kGreedyTallMidMFor<Config>, WorkStealing, kBias, deepklox::moe::kernel::MoePlainMainloop<>, MoeDeferStoreOff,
                               void, void, GreedyDStoreFor<Config, kGateUp, ElementA>,
                               LayoutA, LayoutB, LayoutD, Tiles, Activation>(
                kernel_args.activations, kernel_args.weights, kernel_args.scales_a,
                kernel_args.scales_b, kernel_args.outputs, kernel_args.expert_rows,
                kernel_args.num_experts, kernel_args.N, kernel_args.K, weights_k,
                /*GroupN=*/0, /*GroupK=*/0, kernel_args.uniform_m, kernel_args.mid_max_m,
                kernel_args.use_decode_plan,
                static_cast<int32_t *>(syclex::get_work_group_scratch_memory()),
                kernel_args.divmods, greedy_schedule_of(kernel_args), /*fp16_scales=*/false,
                greedy_bias_of(kernel_args), greedy_quant_of(kernel_args));
          });
    }
  } else {
    using DistanceTag = std::integral_constant<int32_t, BigKPrefetchDistance>;
    using Mainloop = deepklox::moe::kernel::MoeScaledMainloop<Config::group_n, Config::group_k, kBlockFp8,
                                            BigKPrefetchDistance>;
    // The default kernel stays first and unchanged. mxfp4 Normal also has a kernel without
    // the k-loop barrier, and mxfp4 Normal (with the barrier), Tiny and Mid and mxfp8 Normal,
    // Tiny and Mid have a kernel per other D store policy of MxStorePolicies. A bias kernel, or
    // a gate/up (Activation) kernel, runs store policy 0 as MoeDeferStoreOff: it stores D after
    // its epilogue, with no shared (deferred) accumulator across tiles -- the same reason the
    // bias kernel needs it (moe_mainloop.hpp's gate/up static_assert).
    using Store0 = std::conditional_t<kBias || kGateUp, MoeDeferStoreOff, DeferStoreFor<Config>>;
    if (kernel.kloop_barrier && kernel.store_policy == 0) {
      if constexpr (kernel_compiled<Config>(KKind, kLadder, BigKPrefetchDistance, WorkStealing,
                                            /*kloop_barrier=*/true, /*store_policy=*/0, kPolicyZeroTwin)) {
        queue.parallel_for<
            GemmCuteName<ElementA, ElementB, ElementD, LayoutA, LayoutB, LargeBucketTile, TinyTiles,
                         KindTag, DistanceTag>>(
            sycl::nd_range<3>(global_range, local_range), kernel_props, [=](auto) {
              deepklox::moe::kernel::MoEGEMMGreedy<KKind, Config::no_mid, kGreedyTallMidMFor<Config>, WorkStealing, kBias, Mainloop, Store0,
                                 void, void, GreedyDStoreFor<Config, kGateUp, ElementA>,
                                 LayoutA, LayoutB, LayoutD, Tiles, Activation>(
                  kernel_args.activations, kernel_args.weights, kernel_args.scales_a,
                  kernel_args.scales_b, kernel_args.outputs, kernel_args.expert_rows,
                  kernel_args.num_experts, kernel_args.N, kernel_args.K, weights_k,
                  Config::group_n, Config::group_k, kernel_args.uniform_m,
                  kernel_args.mid_max_m, kernel_args.use_decode_plan,
                  static_cast<int32_t *>(syclex::get_work_group_scratch_memory()),
                  kernel_args.divmods, greedy_schedule_of(kernel_args), fp16_scales,
                  greedy_bias_of(kernel_args), greedy_quant_of(kernel_args));
            });
      }
      return;  // exactly one of this function's kernel variants runs per call
    }
    if (kernel.kloop_barrier) {
      // Every policy but 0 is in place (TilePolicy::kInPlace), which gate/up never runs
      // (its host selection keeps store_policy 0, moe_kernel_flavor_select.hpp); skip
      // instantiating them for a gate/up Activation instead of tripping the static_assert.
      cute::for_each(cute::make_seq<kMxStorePolicies>{}, [&](auto i) {
        constexpr int kStore = decltype(i)::value;
        if constexpr (kStore != 0 && !kGateUp &&
                      kernel_compiled<Config>(KKind, kLadder, BigKPrefetchDistance,
                                              WorkStealing, /*kloop_barrier=*/true, kStore, kBias)) {
          static_assert(cute::is_same_v<std::tuple_element_t<0, MxStorePolicies>,
                                        DeferStoreFor<Config>>,
                        "store 0 is the default launch's policy");
          using Policy = std::tuple_element_t<kStore, MxStorePolicies>;
          if (kernel.store_policy == kStore) {
            queue.parallel_for<
                GemmCuteName<ElementA, ElementB, ElementD, LayoutA, LayoutB, LargeBucketTile,
                             TinyTiles, std::pair<KindTag, Policy>, DistanceTag>>(
                sycl::nd_range<3>(global_range, local_range), kernel_props, [=](auto) {
                  deepklox::moe::kernel::MoEGEMMGreedy<KKind, Config::no_mid, kGreedyTallMidMFor<Config>, WorkStealing, kBias, Mainloop, Policy,
                                     void, void, GreedyDStoreFor<Config, kGateUp, ElementA>,
                                     LayoutA, LayoutB, LayoutD, Tiles>(
                      kernel_args.activations, kernel_args.weights, kernel_args.scales_a,
                      kernel_args.scales_b, kernel_args.outputs, kernel_args.expert_rows,
                      kernel_args.num_experts, kernel_args.N, kernel_args.K, weights_k,
                      Config::group_n, Config::group_k, kernel_args.uniform_m,
                      kernel_args.mid_max_m, kernel_args.use_decode_plan,
                      static_cast<int32_t *>(syclex::get_work_group_scratch_memory()),
                      kernel_args.divmods, greedy_schedule_of(kernel_args), fp16_scales,
                      greedy_bias_of(kernel_args), greedy_quant_of(kernel_args));
                });
          }
        }
      });
      return;  // exactly one of the above lambda calls ran, by kernel.store_policy
    }
    // The same tiles without the k-loop barrier (mxfp4 Normal, fp8 block Normal and All; kernel_compiled rejects
    // every other kind/Config, so the `if constexpr` below is false for them and this
    // queue.parallel_for compiles no kernel).
    if constexpr (kernel_compiled<Config>(KKind, kLadder, BigKPrefetchDistance, WorkStealing,
                                          /*kloop_barrier=*/false, /*store_policy=*/0, kPolicyZeroTwin)) {
      using NoKloopBarrierTiles = GreedyTilesFor<Config, TinyTiles, deepklox::moe::kernel::MoeNoKloopBarrier>;
      queue.parallel_for<
          GemmCuteName<ElementA, ElementB, ElementD, LayoutA, LayoutB, LargeBucketTile, TinyTiles,
                       deepklox::moe::kernel::MoeNoKloopBarrier<KindTag>, DistanceTag>>(
          sycl::nd_range<3>(global_range, local_range), kernel_props, [=](auto) {
            deepklox::moe::kernel::MoEGEMMGreedy<KKind, Config::no_mid, kGreedyTallMidMFor<Config>, WorkStealing, kBias, Mainloop, Store0,
                               void, void, GreedyDStoreFor<Config, kGateUp, ElementA>,
                               LayoutA, LayoutB, LayoutD, NoKloopBarrierTiles, Activation>(
                kernel_args.activations, kernel_args.weights, kernel_args.scales_a,
                kernel_args.scales_b, kernel_args.outputs, kernel_args.expert_rows,
                kernel_args.num_experts, kernel_args.N, kernel_args.K, weights_k,
                Config::group_n, Config::group_k, kernel_args.uniform_m,
                kernel_args.mid_max_m, kernel_args.use_decode_plan,
                static_cast<int32_t *>(syclex::get_work_group_scratch_memory()),
                kernel_args.divmods, greedy_schedule_of(kernel_args), fp16_scales,
                greedy_bias_of(kernel_args), greedy_quant_of(kernel_args));
          });
    }
    return;  // prepare_kernel rejects any GreedyKernel kernel_compiled would reject here
  }
}

// One compile-time (kind, prefetch distance, work-stealing, tiny-tile) choice, passed to
// Visit as a value so visit_kernel stays C++17 (no template lambdas: the repo builds with
// -Werror=c++20-extensions under C++17).
template <deepklox::moe::kernel::GreedyKind KKind, int32_t PrefetchDistance, bool WorkStealing, class TinyTiles>
struct KernelChoice {
  static constexpr deepklox::moe::kernel::GreedyKind kKind = KKind;
  static constexpr int32_t kPrefetchDistance = PrefetchDistance;
  static constexpr bool kWorkStealing = WorkStealing;
  using Tiny = TinyTiles;
};

// Dispatches to Config's one compile-time kernel that matches kernel's runtime choices, by
// calling visit(KernelChoice<KKind, PrefetchDistance, WorkStealing, TinyTiles>{}). prepare_kernel
// (for the divmods) and launch_prepared (the launch) both go through this, so they never pick
// different kernels for the same GreedyKernel. The work-stealing variant runs when
// kernel.schedule is dynamic with a tile counter. A choice no kernel matches throws; prepare_kernel
// rejects those first (kernel_compiled).
template <class Config, class Visit>
decltype(auto) visit_kernel(GreedyKernel const &kernel, Visit &&visit) {
  using deepklox::moe::kernel::GreedyKind;
  const bool steals_tiles =
      kernel.schedule.work_stealing && kernel.schedule.tile_counter != nullptr;
  const int32_t pf = kernel.prefetch_distance;
  const bool ladder = kernel.small_m_ladder;
  switch (kernel.kind) {
  case GreedyKind::All:
    if (pf == 2 && !ladder) {
      return steals_tiles ? visit(KernelChoice<GreedyKind::All, 2, true, Config>{})
                          : visit(KernelChoice<GreedyKind::All, 2, false, Config>{});
    }
    if constexpr (kHasBigKTinyTile<Config>) {
      if (pf == 0 && !ladder) {
        return steals_tiles ? visit(KernelChoice<GreedyKind::All, 0, true, Config>{})
                            : visit(KernelChoice<GreedyKind::All, 0, false, Config>{});
      }
    }
    break;
  case GreedyKind::Tiny:
    if (pf == 2 && !ladder) {
      return visit(KernelChoice<GreedyKind::Tiny, 2, false, Config>{});
    }
    if constexpr (kHasSmallMemoryLadder<Config>) {
      if (pf == 2 && ladder) {
        return visit(KernelChoice<GreedyKind::Tiny, 2, false, typename Config::SmallMemoryLadder>{});
      }
    }
    if constexpr (kHasBigKTinyTile<Config>) {
      if (pf == 0 && !ladder) {
        return visit(KernelChoice<GreedyKind::Tiny, 0, false, Config>{});
      }
    }
    break;
  case GreedyKind::Mid:
    // A flavor without a Mid kind (NarrowNConfig) never instantiates the Mid-kind kernel.
    if constexpr (!Config::no_mid) {
      if (pf == 2 && !ladder) {
        return visit(KernelChoice<GreedyKind::Mid, 2, false, Config>{});
      }
    }
    break;
  case GreedyKind::Normal:
    if (pf == 2 && !ladder) {
      return visit(KernelChoice<GreedyKind::Normal, 2, false, Config>{});
    }
    break;
  }
  throw std::logic_error("visit_kernel: no compiled kernel for this choice");
}

} // namespace detail


// Reads the PreparedKernel<Config> packed into prepared.storage and submits the exact
// compile-time kernel visit_kernel maps kernel.kind (and its runtime choices) to -- the
// same dispatch prepare_kernel used to compute the divmods it is carrying -- as its bias
// kernel when payload.bias is set.
// Gate/up has no bias kernel (grouped_gemm.cpp refuses a bias with activation 1).
template <class Config, class Activation = deepklox::moe::kernel::MoeNoActivation>
void launch_prepared(sycl::queue &queue, MoePreparedKernel const &prepared) {
  PreparedKernel<Config> payload;
  std::memcpy(&payload, prepared.storage, sizeof(payload));
  detail::visit_kernel<Config>(
      payload.kernel, [&](auto choice) {
        using Choice = decltype(choice);
        if constexpr (!deepklox::moe::kernel::kMoeGateUp<Activation>) {
          if (payload.bias.data != nullptr) {
            detail::launch_kernel_kind<Config, Choice::kKind, Choice::kPrefetchDistance,
                                       Choice::kWorkStealing, true, typename Choice::Tiny,
                                       Activation>(queue, payload);
            return;
          }
        }
        detail::launch_kernel_kind<Config, Choice::kKind, Choice::kPrefetchDistance,
                                   Choice::kWorkStealing, false, typename Choice::Tiny,
                                   Activation>(queue, payload);
      });
}

// The tensor mapping's quantized gate/up output (VendorTensorMapping::quant_out*).
template <class TensorMapping>
deepklox::moe::kernel::MoeGateUpQuantArgs moe_gate_up_quant_args(TensorMapping const &tm) {
  return {reinterpret_cast<uint8_t *>(tm.quant_out), reinterpret_cast<uint8_t *>(tm.quant_out_scale),
          tm.quant_out_scale_desc, tm.quant_out_scale_ocp};
}

// Prepares Config's kernel for this problem (select_flavor's choice): greedy_arguments
// builds its launch arguments, and the fp16-scales check and pointer swap (INT4 x INT8
// only) runs once here rather than on every launch. Divmods are computed for the same
// (KKind, TinyTiles) kernel launch_prepared will dispatch to. A mapping with a bias
// (VendorTensorMapping::bias) gets the bias kernel. Packs everything into *prepared and
// points its launch at launch_prepared<Config>. Returns false with *error set on failure.
// Tiny tiles read a full tile of A rows (GreedySchedule::a_rows): bf16 / fp16 at K >= 2048
// under 128 rows an expert; mxfp4 at K <= 768 under 128 rows an expert and at any K from 128
// rows an expert. 0 elsewhere.
template <class Config>
int32_t greedy_full_tile_a_rows(int num_experts, int K, MoeRowStats const &rows) {
  using Element = typename Config::Element;
  constexpr bool kPlain = Config::scale_kind == ScaleKind::Plain;
  constexpr bool kMxfp4 = cute::is_same_v<Element, cutlass::float_e2m1_t>;
  if (rows.total_rows == kPlanUnknownRows) {
    return 0;
  }
  const int64_t decode_max = int64_t(num_experts) * kDecodeMaxRows;
  if (kMxfp4 && rows.total_rows >= decode_max) {
    return rows.total_rows;
  }
  if (rows.total_rows > decode_max) {
    return 0;
  }
  const bool takes = (kPlain && K >= 2048) || (kMxfp4 && K <= 768);
  return takes ? rows.total_rows : 0;
}

template <class Config, class Activation = deepklox::moe::kernel::MoeNoActivation>
bool prepare_kernel(MoeSetup const &setup, const void *vendor_tm, MoeRowStats const &rows,
                    GreedyKernel const &kernel, MoePreparedKernel *out, std::string *error) {
  auto const &tm = *static_cast<VendorTensorMappingFor<Config> const *>(vendor_tm);
  try {
    PreparedKernel<Config> payload;
    payload.bias = tm.bias;
    const bool bias = payload.bias.data != nullptr;
    payload.kernel = kernel;
    payload.args = greedy_arguments<Config>(tm, rows.uniform_m);
    payload.kernel.schedule.a_rows = greedy_full_tile_a_rows<Config>(tm.num_experts, tm.K, rows);
    if constexpr (deepklox::moe::kernel::kMoeQuantOut<Activation>) {
      payload.quant = moe_gate_up_quant_args(tm);
    }
    if (deepklox::moe::kernel::kMoeQuantOut<Activation> != (tm.quant_out != nullptr)) {
      throw std::invalid_argument("a quantized output runs exactly the gate/up_quant kernels");
    }
    if (payload.kernel.schedule.work_stealing) {
      payload.kernel.schedule.tile_counter = setup.tile_counter;
    }
    if (!kernel_compiled<Config>(payload.kernel, bias)) {
      throw std::logic_error("select_kernel picked a kernel this flavor does not compile");
    }

    using ElementA = typename Config::Element;
    constexpr bool kInteger = std::is_integral_v<cutlass::platform::remove_cv_t<ElementA>>;
    const bool fp16_scales = payload.args.scales_a_fp16 != nullptr;
    if (fp16_scales != (payload.args.scales_b_fp16 != nullptr) || (fp16_scales && !kInteger)) {
      throw std::invalid_argument("fp16 scales: INT4 x INT8 only, scales_a_fp16 and scales_b_fp16 both");
    }
    if (fp16_scales) {   // the kernel's scale pointers at the fp16 surfaces (MoeScaleSource)
      payload.args.scales_a = reinterpret_cast<ScaleStoreFor<Config> const *>(payload.args.scales_a_fp16);
      payload.args.scales_b = reinterpret_cast<ScaleStoreFor<Config> const *>(payload.args.scales_b_fp16);
    }

    detail::visit_kernel<Config>(
        payload.kernel, [&](auto choice) {
          using Choice = decltype(choice);
          using Tiles = GreedyTilesFor<Config, typename Choice::Tiny>;
          payload.divmods =
              detail::greedy_divmods<Choice::kKind, Tiles>(payload.args, payload.kernel.mid_max_m);
        });

    static_assert(sizeof(PreparedKernel<Config>) <= kMoePreparedKernelBytes,
                  "PreparedKernel<Config> must fit in MoePreparedKernel::storage");
    static_assert(std::is_trivially_copyable_v<PreparedKernel<Config>>,
                  "PreparedKernel<Config> is memcpy'd into MoePreparedKernel::storage");
    std::memcpy(out->storage, &payload, sizeof(payload));
    out->launch = &launch_prepared<Config, Activation>;
    return true;
  } catch (std::exception const &e) {
    if (error) {
      *error = e.what();
    }
    return false;
  }
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// DECODE LAUNCH. Prepares and launches the MoE decode kernel (xe_moe_gemm_decode.hpp):
// prepare_decode_kernel<Config> asks moe_decode_choice (DECODE GATE, moe_kernel_flavor_select.hpp)
// for a launch and packs it into a MoePreparedKernel, or declines and the flavor path runs the
// problem; launch_prepared_decode<Config> submits the compiled kernel the choice names.
///////////////////////////////////////////////////////////////////////////////////////////////////

template <class Config>
constexpr MoeDecodeTraits decode_traits_for() {
  using ElementA = cutlass::platform::remove_cv_t<typename Config::Element>;
  using ElementB = cutlass::platform::remove_cv_t<WeightFor<Config>>;
  constexpr ScaleKind sk = Config::scale_kind;
  constexpr DecodeDtype dtype =
      sk == ScaleKind::Block && cute::is_same_v<ElementA, cutlass::float_e2m1_t> ? DecodeDtype::kMxfp4
      : sk == ScaleKind::Block && cute::is_same_v<ElementA, cutlass::float_e4m3_t> &&
              cute::is_same_v<ElementB, cutlass::float_e4m3_t>
          ? DecodeDtype::kMxfp8
      : sk == ScaleKind::BlockFp8 && !std::is_integral_v<ElementA> ? DecodeDtype::kFp8Block
      : sk == ScaleKind::Tensor                                     ? DecodeDtype::kTensor
                                                                    : DecodeDtype::kOther;
  return MoeDecodeTraits{dtype, int(cute::get<2>(typename Config::TinyExpertLargeBucketTile{})),
                         int(cute::sizeof_bits_v<ElementB>), sk == ScaleKind::Block, sk != ScaleKind::BlockFp8};
}

// The decode tiles of width N: 8 / 16 / 32 / 64 / 128 rows, one subgroup in M, Config's tiny tile
// K; KGroups subgroup groups of N / 16 subgroups each, splitting the K loop. Activation
// MoeSiluMxQuantActivation: row tiles 8 / 32, the tile staged in SLM for the quantized store.
template <class Config, int N, int KGroups = 1, class Activation = kernel::MoeNoActivation>
struct DecodeTilesFor {
  static constexpr bool kQuantOut = kernel::kMoeQuantOut<Activation>;
  static constexpr int kN = N;
  static constexpr int kKGroups = KGroups;
  static constexpr int kThreads = N * KGroups;   // N / 16 subgroups of 16 a group
  // SLM floats of the other groups' sums at the 16-row tile.
  static constexpr int kPartialWords = (KGroups - 1) * 16 * N;
  static constexpr int kRowStep = kQuantOut ? 32 : kernel::kDecodeMaxRowTile;   // the largest row tile
  static constexpr int kStageWords = kQuantOut ? kRowStep * N : 0;
  static_assert(!kQuantOut || KGroups == 1, "the quantized output runs without the K split");
  using SubgroupLayout = Layout<Shape<_1, cute::Int<N / 16>, _1>, Stride<cute::Int<N / 16>, _1, _0>>;
  using TileK = decltype(cute::get<2>(typename Config::TinyExpertLargeBucketTile{}));
  template <int M>
  using MmaOf = GreedyMma<Config, Shape<cute::Int<M>, cute::Int<N>, TileK>, SubgroupLayout>;
  using Mma8 = MmaOf<8>;
  using Mma16 = MmaOf<16>;
  using Mma32 = MmaOf<32>;
  using Mma64 = MmaOf<64>;
  using Mma128 = MmaOf<kernel::kDecodeMaxRowTile>;
  using ScaleMma = MmaOf<kRowStep>;
  static constexpr int kChunkRows = 0;
  static constexpr int kMaxRows = 0;
};

// The chunked short-K tiles: N wide, kMoeDecodeChunkSubgroups subgroups of N / kMoeDecodeChunkSubgroups
// columns, 8 / 16 / 32 rows.
template <class Config, int N>
struct DecodeChunkTilesFor {
  static constexpr int kN = N;
  static constexpr int kThreads = kMoeDecodeChunkSubgroups * 16;
  static constexpr int kChunkRows = kMoeDecodeChunkRows;
  static constexpr int kMaxRows = kMoeDecodeChunkRows;
  static constexpr int kKGroups = 1;
  static constexpr int kPartialWords = 0;
  static constexpr int kStageWords = 0;
  using SubgroupLayout = Layout<Shape<_1, cute::Int<kMoeDecodeChunkSubgroups>, _1>,
                                Stride<cute::Int<kMoeDecodeChunkSubgroups>, _1, _0>>;
  using TileK = decltype(cute::get<2>(typename Config::TinyExpertLargeBucketTile{}));
  template <int M>
  using MmaOf = GreedyMma<Config, Shape<cute::Int<M>, cute::Int<N>, TileK>, SubgroupLayout>;
  using Mma8 = MmaOf<8>;
  using Mma16 = MmaOf<16>;
  using Mma32 = MmaOf<kMoeDecodeChunkRows>;
  using ScaleMma = Mma32;
};

// The 512-wide short-K tiles: kMoeDecodeWideSubgroups subgroups across N, 8 / 16 / 32 rows.
template <class Config>
struct DecodeWideTilesFor {
  static constexpr int kN = kMoeDecodeWideN;
  static constexpr int kThreads = kMoeDecodeWideSubgroups * 16;
  static constexpr int kChunkRows = 0;
  static constexpr int kMaxRows = kMoeDecodeWideMaxRows;
  static constexpr int kKGroups = 1;
  static constexpr int kPartialWords = 0;
  static constexpr int kStageWords = 0;
  using SubgroupLayout = Layout<Shape<_1, cute::Int<kMoeDecodeWideSubgroups>, _1>,
                                Stride<cute::Int<kMoeDecodeWideSubgroups>, _1, _0>>;
  using TileK = decltype(cute::get<2>(typename Config::TinyExpertLargeBucketTile{}));
  template <int M>
  using MmaOf = GreedyMma<Config, Shape<cute::Int<M>, cute::Int<kN>, TileK>, SubgroupLayout>;
  using Mma8 = MmaOf<8>;
  using Mma16 = MmaOf<16>;
  using Mma32 = MmaOf<kMoeDecodeWideMaxRows>;
  using ScaleMma = Mma32;
};

// Whether Config compiles the decode kernel of this (N, Direct, Prefetch, KGroups): the launches
// moe_decode_choice can return for Config's traits.
template <class Config>
constexpr bool decode_compiled(int n, bool direct, int prefetch, bool chunked, bool wide, int k_groups) {
  constexpr MoeDecodeTraits t = decode_traits_for<Config>();
  constexpr DecodeRule r = t.rule();
  if (chunked) {
    return t.is(DecodeDtype::kMxfp8) && n == kMoeDecodeN && direct && prefetch == kMoeDecodePrefetch;
  }
  if (wide) {
    return t.is(DecodeDtype::kMxfp4) && n == kMoeDecodeWideN && !direct && prefetch == kMoeDecodePrefetch;
  }
  if (k_groups != 1) {
    return k_groups == kMxfp4KSplitGroups && t.is(DecodeDtype::kMxfp4) && n == kMoeDecodeNarrowN &&
           prefetch == kMoeDecodePrefetch;
  }
  if (direct) {
    return prefetch == kMoeDecodePrefetch &&
           (n == kMoeDecodeN || r.narrow_max_rows_320 > 0 || r.narrow_max_rows_384 > 0 || r.narrow_tail_max_rows > 0);
  }
  return (n == kMoeDecodeN && prefetch == kMoeDecodePrefetch) ||
         (n == kMoeDecodeNarrowN && prefetch == kMoeDecodeNarrowPrefetch) ||
         (n == kMoeDecodeN && prefetch == kMoeDecodeWidePrefetch && t.mx_wide());
}

template <class Config>
struct PreparedDecode {
  GreedyArguments<Config> args;
  MoeDecodeChoice choice;
  kernel::MoeBias bias{};   // device [num_experts, N]; set data: the bias kernel
  int32_t *tile_counter = nullptr;   // MoeSetup's, read when choice.steal
  kernel::MoeGateUpQuantArgs quant{};   // the gate/up_quant decode kernel's output
};

template <class Config, int N, bool Direct, int Prefetch, bool Chunked, bool Wide, int KGroups, bool kBias,
          class Activation>
class MoeDecodeKernelName;

namespace detail {

template <class Config, class Activation, int N, bool Direct, int Prefetch, bool Chunked, bool Wide, int KGroups,
          bool kBias>
void launch_decode_kernel(sycl::queue &queue, PreparedDecode<Config> const &prepared) {
  using ElementA = typename Config::Element;
  using ElementB = WeightFor<Config>;
  using Tiles = cute::conditional_t<Chunked, DecodeChunkTilesFor<Config, N>,
                                    cute::conditional_t<Wide, DecodeWideTilesFor<Config>,
                                                        DecodeTilesFor<Config, N, KGroups, Activation>>>;
  using Mainloop = cute::conditional_t<Config::scale_kind == ScaleKind::Plain,
                                       kernel::MoePlainMainloop<Prefetch>,
                                       kernel::MoeScaledMainloop<Config::group_n, Config::group_k,
                                                                 Config::scale_kind == ScaleKind::BlockFp8,
                                                                 Prefetch, Prefetch>>;
  const GreedyArguments<Config> args = prepared.args;
  const kernel::MoeBias bias = prepared.bias;
  const kernel::MoeGateUpQuantArgs quant = prepared.quant;
  const int32_t weights_k = kernel::stored_b_k<ElementB>(args.K);
  const int32_t ahead_words =
      (Direct ? 0 : kernel::greedy_decode_plan_words(args.num_experts) + kernel::kGreedyClaimWords) + Tiles::kPartialWords;
  const size_t scratch_words = Tiles::kStageWords > 0 ? kernel::decode_stage_offset(ahead_words) + Tiles::kStageWords
                                                      : std::max<int32_t>(ahead_words, 1);
  int32_t *const tile_counter = prepared.choice.steal ? prepared.tile_counter : nullptr;
  namespace syclex = sycl::ext::oneapi::experimental;
  const auto kernel_props = moe_kernel_properties(scratch_words);
  const sycl::range<3> local_range{1, 1, size_t(Tiles::kThreads)};
  const sycl::range<3> global_range{1, 1, size_t(prepared.choice.grid) * Tiles::kThreads};
  queue.parallel_for<MoeDecodeKernelName<Config, N, Direct, Prefetch, Chunked, Wide, KGroups, kBias, Activation>>(
      sycl::nd_range<3>(global_range, local_range), kernel_props, [=](auto) {
        kernel::MoEGEMMDecode<Direct, kBias, Mainloop, void, void, GreedyDStoreOverride<ElementA>,
                              typename Config::LayoutA, typename Config::LayoutB, typename Config::LayoutD, Tiles,
                              Activation>(
            args.activations, args.weights, args.scales_a, args.scales_b, args.outputs, args.expert_rows,
            args.num_experts, args.N, args.K, weights_k, Config::group_n, Config::group_k, bias,
            static_cast<int32_t *>(syclex::get_work_group_scratch_memory()), tile_counter, quant);
      });
}

template <int N, bool Direct, int Prefetch, bool Chunked = false, bool Wide = false, int KGroups = 1>
struct DecodeVariant {};

// Every (N, Direct, Prefetch, KGroups) a decode kernel can take; decode_compiled filters them. The
// (kMoeDecodeN, false, kMoeDecodeWidePrefetch) variant is mxfp8 / mxfp4 only (decode_compiled's t.mx_wide
// check), the K-split ones mxfp4 only.
using DecodeVariants = std::tuple<
    DecodeVariant<kMoeDecodeN, false, kMoeDecodePrefetch>,
    DecodeVariant<kMoeDecodeNarrowN, false, kMoeDecodeNarrowPrefetch>,
    DecodeVariant<kMoeDecodeN, false, kMoeDecodeWidePrefetch>,
    DecodeVariant<kMoeDecodeN, true, kMoeDecodePrefetch>,
    DecodeVariant<kMoeDecodeNarrowN, true, kMoeDecodePrefetch>,
    DecodeVariant<kMoeDecodeN, true, kMoeDecodePrefetch, true>,
    DecodeVariant<kMoeDecodeWideN, false, kMoeDecodePrefetch, false, true>,
    DecodeVariant<kMoeDecodeNarrowN, false, kMoeDecodePrefetch, false, false, kMxfp4KSplitGroups>,
    DecodeVariant<kMoeDecodeNarrowN, true, kMoeDecodePrefetch, false, false, kMxfp4KSplitGroups>>;

} // namespace detail

template <class Config, class Activation>
void launch_prepared_decode(sycl::queue &queue, MoePreparedKernel const &prepared) {
  PreparedDecode<Config> payload;
  std::memcpy(&payload, prepared.storage, sizeof(payload));
  MoeDecodeChoice const &c = payload.choice;
  const bool launched = std::apply(
      [&](auto... variant) {
        auto try_one = [&]<int N, bool Direct, int Prefetch, bool Chunked, bool Wide, int KGroups>(
                           detail::DecodeVariant<N, Direct, Prefetch, Chunked, Wide, KGroups>) {
          // The quantized output runs the plain tiles only (moe_decode_choice's plain_tiles).
          if constexpr (decode_compiled<Config>(N, Direct, Prefetch, Chunked, Wide, KGroups) &&
                        (!kernel::kMoeQuantOut<Activation> || (!Chunked && !Wide && KGroups == 1))) {
            if (c.n == N && c.direct == Direct && c.prefetch == Prefetch && c.chunked == Chunked && c.wide == Wide &&
                c.k_groups == KGroups) {
              if constexpr (KGroups == 1 && !kernel::kMoeGateUp<Activation>) {
                if (payload.bias.data != nullptr) {
                  detail::launch_decode_kernel<Config, Activation, N, Direct, Prefetch, Chunked, Wide, KGroups, true>(
                      queue, payload);
                  return true;
                }
              }
              detail::launch_decode_kernel<Config, Activation, N, Direct, Prefetch, Chunked, Wide, KGroups, false>(
                  queue, payload);
              return true;
            }
          }
          return false;
        };
        return (try_one(variant) || ...);
      },
      detail::DecodeVariants{});
  if (!launched) {
    throw std::logic_error("moe_decode_choice picked a decode kernel this dtype does not compile");
  }
}

// Prepares the decode kernel when moe_decode_choice takes the problem; false (no error) leaves it
// to the flavor path: an unknown row total, fp16 scales, or a shape the decode kernel does
// not run. The gate needs the row total (A's rows) and max_rows; the kernel reads per-expert counts on the device.
// Assumes a model's expert count (at most a few hundred): a planned grid's SLM plan, 16 bytes an
// expert, then fits every device, so no SLM check here.
template <class Config, class Activation = kernel::MoeNoActivation>
bool prepare_decode_kernel(MoeSetup const &setup, const void *vendor_tm, MoeRowStats const &rows, MoeDevice device,
                           MoePreparedKernel *out) {
  auto const &tm = *static_cast<VendorTensorMappingFor<Config> const *>(vendor_tm);
  constexpr bool kQuantOut = kernel::kMoeQuantOut<Activation>;
  if (tm.fp16_scales || rows.total_rows == kPlanUnknownRows || kQuantOut != (tm.quant_out != nullptr) ||
      (kQuantOut && tm.bias.data != nullptr)) {
    return false;
  }
  const std::optional<MoeDecodeChoice> choice = moe_decode_choice(
      decode_traits_for<Config>(), tm.num_experts, rows.total_rows, !rows.is_dynamic_m, tm.N, tm.K, device.sm_count, device.llc_bytes,
      device.device_class == DeviceClass::kVariant1, tm.bias.data != nullptr,
      rows.max_rows == kPlanUnknownRows ? -1 : int64_t(rows.max_rows), kQuantOut);
  if (!choice) {
    return false;
  }
  PreparedDecode<Config> payload{greedy_arguments<Config>(tm, rows.uniform_m), *choice, tm.bias, setup.tile_counter};
  if constexpr (kQuantOut) {
    payload.quant = moe_gate_up_quant_args(tm);
  }
  static_assert(sizeof(payload) <= kMoePreparedKernelBytes && std::is_trivially_copyable_v<PreparedDecode<Config>>);
  std::memcpy(out->storage, &payload, sizeof(payload));
  out->launch = &launch_prepared_decode<Config, Activation>;
  return true;
}

} // namespace deepklox::moe

// Registers Config's decode kernel for DTYPE (DECODE REGISTRY, moe_kernel_flavor_select.hpp).
#define CUTLASS_MOE_REGISTER_DECODE(DTYPE, NAME, CONFIG)                                       \
  static const bool moe_registered_decode_##NAME =                                             \
      (deepklox::moe::moe_register_decode(#DTYPE, &deepklox::moe::prepare_decode_kernel<CONFIG>), true);

// Registers Config's gate/up_quant decode kernel for DTYPE's gate/up_quant flavor.
#define CUTLASS_MOE_REGISTER_GATE_UP_QUANT_DECODE(DTYPE, NAME, CONFIG)                         \
  static const bool moe_registered_decode_gate_up_quant_##NAME =                               \
      (deepklox::moe::moe_register_decode(                                                      \
           #DTYPE "_gate_up_quant",                                                             \
           &deepklox::moe::prepare_decode_kernel<CONFIG, deepklox::moe::kernel::MoeSiluMxQuantActivation>), \
       true);

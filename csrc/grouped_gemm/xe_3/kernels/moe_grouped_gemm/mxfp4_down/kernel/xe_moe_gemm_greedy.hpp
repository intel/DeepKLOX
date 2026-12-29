// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Xe3 greedy MoE grouped GEMM kernel.
//
// Code structure mirrors the SYCL-TLA MoE grouped GEMM benchmark:
//
//   runner/greedy_dispatch.hpp    -- launch API shared with the torch wrapper
//   runner/moe_types.hpp          -- dtype configuration, plain type bags
//   runner/greedy_<dtype>.cpp     -- one explicit instantiation per dtype
//   kernel/xe_moe_greedy_plan.hpp -- per-expert M split, buckets, schedulers
//   kernel/xe_moe_gemm_greedy.hpp -- tile policies, tile dispatch, launcher
//   mainloop/xe_moe_mainloop.hpp  -- CuTe mainloops + epilogue
//
// A workgroup is persistent: it builds the tile plan in SLM, then pulls
// (expert, M-slice, N-tile) work items from a scheduler and runs one CuTe GEMM
// per item. The general kernel shares one workgroup shape across all buckets;
// decode shapes get a dedicated launcher with their own tile width.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
#include <c10/util/Exception.h>

#include "../runner/greedy_dispatch.hpp"
#include "../mainloop/xe_moe_mainloop.hpp"
#include "../mainloop/xe_moe_scale_copy.hpp"
#include "../runner/moe_types.hpp"
#include "xe_moe_greedy_plan.hpp"
#include "xe_moe_tile_policy.hpp"

#include "register_policy.h"

namespace deepklox::moe::mxfp4_down {

// Run one (expert slice, N tile) GEMM with CuTe.
//
// All pointers are advanced to the tile's expert and first row here, so the
// mainloop always starts at M row 0 and only the N tile index varies.
// `RotateK` and `k_start` select the K tile the loop starts from (see
// moe_greedy_gemm); the block-FP8 pipeline does not rotate. A positive
// `PrefetchDist` raises how many K tiles the mainloop prefetches ahead to at
// least that, a negative one sets it to exactly -PrefetchDist. `FullA` loads
// the whole A tile at once.
template <
    class Policy,
    GreedyStore Direct,
    bool RotateK = false,
    int PrefetchDist = 0,
    bool FullA = false,
    int BarrierMode = 0,
    bool DeferTile = false,
    class DeferState = MoeNoDefer>
CUTLASS_DEVICE void greedy_tile(
    GreedyKernelArguments const& args,
    greedy::Work const& work,
    bool use_direct,
    int k_start,
    DeferState& defer) {
  using Cfg = typename Policy::Base;
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementOutput = typename Cfg::ElementOutput;
  using ElementBias = typename Cfg::ElementBias;
  using TiledMma = typename Policy::TiledMma;
  constexpr bool MaybeBias = Direct == GreedyStore::Native;
  constexpr bool StoreWB_UC =
      Direct == GreedyStore::Aligned || Direct == GreedyStore::NativeNoBias;
  constexpr bool DefaultBarrier =
      !Cfg::WideTileBarrierFree || Policy::TinyBucket || Policy::TileM < 192;
  constexpr bool Barrier = BarrierMode > 0 ? true
                           : BarrierMode < 0
                               ? (Policy::TinyBucket || Policy::TileM < 192)
                               : DefaultBarrier;

  const int m = work.rows - work.tile.offset;
  const int n = args.n;
  const int k = args.k;
  const int64_t row = work.row_offset + work.tile.offset;
  const int64_t expert = work.expert;

  constexpr int64_t kPackA = cute::sizeof_bits_v<ElementA> == 4 ? 2 : 1;
  constexpr int64_t kPackB = cute::sizeof_bits_v<ElementB> == 4 ? 2 : 1;

  int m_a = m;
  if constexpr (FullA && Policy::TinyBucket) {
    if (m < Policy::TileM)
      m_a = int(std::min<int64_t>(Policy::TileM, args.total_rows - row));
  }
  auto mA_mkl = make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(args.a) + row * k / kPackA),
      make_layout(
          make_shape(m_a, k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideA{}, cute::make_shape(m_a, k, 1))));
  const int b_k = args.b_k;
  auto mB_nkl = make_tensor(
      make_gmem_ptr(
          static_cast<ElementB const*>(args.b) + expert * n * b_k / kPackB),
      make_layout(
          make_shape(n, b_k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideB{}, cute::make_shape(n, b_k, 1))));
  auto mD_mnl = make_tensor(
      make_gmem_ptr(static_cast<ElementOutput*>(args.d) + row * n),
      make_layout(
          make_shape(m, n, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideD{}, cute::make_shape(m, n, 1))));
  auto mC_mnl = make_tensor(
      make_gmem_ptr(
          static_cast<ElementBias const*>(args.bias) +
          (args.bias ? row * n : 0)),
      make_layout(
          make_shape(m, n, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideC{}, cute::make_shape(m, n, 1))));
  auto mA = mA_mkl(_, _, 0);
  auto mB = mB_nkl(_, _, 0);
  auto mD = mD_mnl(_, _, 0);
  auto mC = mC_mnl(_, _, 0);
  const bool has_bias = MaybeBias && args.bias != nullptr;

  if constexpr (Cfg::ScaleKind == MoEScaleKind::MXBlock) {
    using ElementScaleA = typename Cfg::ElementScaleA;
    using ElementScaleB = typename Cfg::ElementScaleB;
    const int64_t scale_k =
        (int64_t(k) + Cfg::ScaleBlock - 1) / Cfg::ScaleBlock;
    const int64_t pitch = greedy::padded_rows(work.rows);
    auto mSA = make_tensor(
        make_gmem_ptr(
            static_cast<ElementScaleA const*>(args.sa) +
            work.scale_offset + work.tile.offset),
        make_layout(
            make_shape(m, int(scale_k), 1),
            make_stride(_1{}, pitch, pitch * scale_k)));
    auto mSB = make_tensor(
        make_gmem_ptr(
            static_cast<ElementScaleB const*>(args.sb) + expert * n * scale_k),
        make_layout(
            make_shape(n, int(scale_k), 1),
            make_stride(_1{}, int64_t(n), int64_t(n) * scale_k)));

    if constexpr (
        Direct != GreedyStore::Native && Direct != GreedyStore::NativeNoBias) {
      if (use_direct &&
          (Direct == GreedyStore::Aligned ||
           ((reinterpret_cast<uintptr_t>(raw_pointer_cast(mSA.data())) & 63) ==
                0 &&
            (reinterpret_cast<uintptr_t>(raw_pointer_cast(mSB.data())) & 63) ==
                0))) {
        moe_greedy_gemm<
            Cfg,
            true,
            false,
            BarrierMode != 0
                ? Barrier
                : (Policy::kDtype != GreedyDtype::MXFP4 || Barrier),
            void,
            void,
            RotateK,
            PrefetchDist,
            StoreWB_UC,
            DeferTile>(
            mA,
            mB,
            mSA,
            mSB,
            mC,
            mD,
            work.n_tile,
            TiledMma{},
            false,
            k_start,
            defer,
            args.stream_d);
        return;
      }
    }
    if constexpr (Direct != GreedyStore::Aligned) {
      // The MXFP4 w2 prefill kernel uses the regular scale copies and the
      // default (cached) store policy.
      constexpr bool W2Legacy = Policy::kDtype == GreedyDtype::MXFP4W2 &&
                                Direct == GreedyStore::NativeNoBias;
      using ScaleCopyA = std::conditional_t<
          Direct == GreedyStore::NativeNoBias && !W2Legacy,
          typename Policy::ScaleCopyAAligned4,
          typename Policy::ScaleCopyA>;
      using ScaleCopyB = std::conditional_t<
          Direct == GreedyStore::NativeNoBias && !W2Legacy,
          void,
          typename Policy::ScaleCopyB>;
      moe_greedy_gemm<
          Cfg,
          false,
          MaybeBias,
          Barrier,
          ScaleCopyA,
          ScaleCopyB,
          RotateK,
          PrefetchDist,
          StoreWB_UC && !W2Legacy,
          DeferTile,
          W2Legacy>(
          mA,
          mB,
          mSA,
          mSB,
          mC,
          mD,
          work.n_tile,
          TiledMma{},
          has_bias,
          k_start,
          defer,
          args.stream_d);
    }
  }
}

template <
    class Policy,
    GreedyStore Direct,
    bool RotateK = false,
    int PrefetchDist = 0,
    bool FullA = false,
    int BarrierMode = 0>
CUTLASS_DEVICE void greedy_tile(
    GreedyKernelArguments const& args,
    greedy::Work const& work,
    bool use_direct = true,
    int k_start = 0) {
  MoeNoDefer no_defer{};
  greedy_tile<Policy, Direct, RotateK, PrefetchDist, FullA, BarrierMode, false>(
      args, work, use_direct, k_start, no_defer);
}

template <
    GreedyDtype Dtype,
    int MidN,
    int NormalNBase,
    int TinyK,
    GreedyStore Direct,
    bool RotateK,
    bool Half = false,
    bool FullA = false,
    bool NarrowTiny = false,
    bool DecodeRotate = false,
    bool Mix = false,
    bool TinyN256 = false,
    int BarrierMode = 0,
    bool DeferStore = true>
class GreedyKernel;

// <Dtype, TileN, TileK, SGM, Store, RotateK, PrefetchDist, UnrolledPlan,
//  PlanIn>
template <GreedyDtype, int, int, int, GreedyStore, bool, int, bool, bool>
struct GreedyKernelDecode;

// <Dtype, TileN, TileK, SGM, Store, RotateK>
template <GreedyDtype, int, int, int, GreedyStore, bool>
struct GreedyKernelDecodeNoPlan;

// <Dtype, TileN, TileK, SGM, Store, RotateK>
template <GreedyDtype, int, int, int, GreedyStore, bool>
struct GreedyKernelDecodeNoPlanReadin;

// <Dtype, TileN, TileK, SGM, Store, RotateK, PrefetchDist>
template <GreedyDtype, int, int, int, GreedyStore, bool, int>
struct GreedyKernelDecodeNoPlanPacked;

// How many workgroups the persistent grid holds: one per XeCore.
inline int greedy_workers(MoeDevice const& device) { return device.sm_count; }

inline int64_t greedy_llc_bytes(MoeDevice const& device) { return device.llc_bytes; }

inline bool greedy_is_sku1(MoeDevice const& device) {
  return device.device_class == DeviceClass::kVariant1;
}

inline MemoryConfig greedy_memory_config(MoeDevice const& device) {
  return device.memory_config;
}

// Weight bytes a decode launch fetches over the active experts.
template <GreedyDtype Dtype>
inline int64_t decode_weight_bytes(GreedyKernelArguments const& args) {
  using Base = typename GreedyTraits<Dtype>::Base;
  constexpr int64_t elem_bits =
      int64_t(cute::sizeof_bits_v<typename Base::ElementB>);
  constexpr int64_t scale_bits =
      Base::ScaleKind == MoEScaleKind::MXBlock ? 8 : 0;
  // Bits per 32 elements, so a 4-bit element with its scale stays exact.
  constexpr int64_t bits_per_32 = elem_bits * 32 + scale_bits;
  const int64_t experts = std::min<int64_t>(args.groups, args.total_rows);
  return experts * int64_t(args.n) * args.k * bits_per_32 / (32 * 8);
}

// How many persistent workgroups the decode grid holds. Never more than there
// are tiles: a surplus workgroup finds no work and still costs the launch.
//
// A 256-thread tile leaves room for two workgroups per XeCore: the second one
// hides latency while the weights fit in the LLC, but congests DRAM once they
// spill. The cap never exceeds one core's worth; a persistent workgroup takes
// a second tile instead.
inline int
greedy_decode_per_core(int64_t llc, int64_t weight_bytes, int threads) {
  return weight_bytes * 4 <= llc * 3 ? std::max(1, 512 / threads) : 1;
}

inline int
greedy_decode_workers(MoeDevice const& device, int64_t tiles, int per_core) {
  const int64_t slots = int64_t(greedy_workers(device)) * per_core;
  return int(std::min<int64_t>(slots, std::max<int64_t>(1, tiles)));
}

// Decode-only launcher. Under the decode row ceiling every expert is
// Kind::Tiny, so this carries the four Tiny buckets and none of the six Normal
// and Mid ones -- which lets the tile shape be chosen for decode instead of
// being shared with the prefill buckets.
//
// SGM is the subgroup split along M; the N split then covers TileN exactly, so
// SGM alone sets the workgroup width and every bucket here shares it. SGM=1 is
// what decode wants: a tile holds a handful of rows, so at SGM=2 half the
// subgroups work on rows that do not exist while still issuing the same B and
// B_scale loads as the half that does.
//
// With RotateK, expert e starts its K loop at tile (e * k_rotate_step) % k_tiles;
// without it every expert starts at 0.
// A nonzero PrefetchDist raises the mainloop's prefetch distance to at least
// that many K tiles.
//
// Shared plan (GreedyArguments::plan_offset): the MXFP4 w13 launch publishes
// its plan from workgroup 0; the MXFP4 w2 launch (PlanIn) reads its records
// from it instead of building them, so none of its workgroups scans the
// counts before its first tile. Each record read from there is a global load
// on its tile's critical path, though, which outweighs the build once the
// workers hold more than kPlanInDirectTiles tiles each: the workgroups then
// copy the records to SLM instead.
constexpr int kPlanInDirectTiles = 20;

// Default-scheduled PlanIn launches with a short K loop (under
// kDecodeDynamicMinKTiles) take the dynamic handout only past this many tiles
// a worker: below it the static stride balances as well and skips a claim per
// tile.
constexpr int kPlanInStaticTiles = 16;

template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK,
    int PrefetchDist = 0,
    bool UnrolledPlan = false,
    bool PlanIn = false>
void launch_decode_tile(
    sycl::queue& stream,
    GreedyArguments host_args,
    int workers,
    int k_tiles,
    int k_rotate_step) {
  if constexpr (is_mxfp4(Dtype) && !PlanIn) {
    if (host_args.plan_offset &&
        (Dtype == GreedyDtype::MXFP4W2 || host_args.plan_ready)) {
      launch_decode_tile<
          Dtype,
          TileN,
          TileK,
          SGM,
          Direct,
          RotateK,
          PrefetchDist,
          UnrolledPlan,
          true>(stream, host_args, workers, k_tiles, k_rotate_step);
      return;
    }
  }
  GreedyKernelArguments args = host_args;
  [[maybe_unused]] const int plan_offset = host_args.plan_offset;
  [[maybe_unused]] const bool pinned = host_args.scheduler_pinned;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  // PlanIn copies at most min(groups, rows) records to SLM, and none when its
  // workers cannot hold more than kPlanInDirectTiles tiles each.
  const int64_t max_active = std::min<int64_t>(args.groups, args.total_rows);
  const size_t shared_bytes = !PlanIn ? greedy::decode_shared_bytes(args.groups)
                              : max_active * ((args.n + TileN - 1) / TileN) >
                                      int64_t(workers) * kPlanInDirectTiles
                                  ? size_t(max_active) * 4 * sizeof(int32_t)
                                  : sizeof(int32_t);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/grf_size) and get(properties_tag) requires a named
    // functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelDecode<
        Dtype,
        TileN,
        TileK,
        SGM,
        Direct,
        RotateK,
        PrefetchDist,
        UnrolledPlan,
        PlanIn>>(
        sycl::nd_range<3>({1, 1, size_t(workers) * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          int* records = reinterpret_cast<int*>(shared);
          if constexpr (PlanIn) {
            // A scheduler on the shared plan and one on its SLM copy, and a
            // Work picked a tile: a pointer to either memory would make every
            // record load a generic one.
            const int* plan = shared_plan(args.counts, plan_offset);
            const int active = plan[4 * args.groups];
            const bool staged =
                int64_t(active) * ((args.n + TileN - 1) / TileN) >
                int64_t(workers) * kPlanInDirectTiles;
            if (staged)
              greedy::stage_decode_plan<T8::Threads>(
                  records, plan, active, item);
            const int worker = int(item.get_group_linear_id());
            const greedy::DecodeScheduler::Active count{active};
            const greedy::DecodeScheduler from_plan(
                plan, count, args.n, TileN, worker, workers);
            const greedy::DecodeScheduler from_slm(
                records, count, args.n, TileN, worker, workers);
            const int64_t tiles =
                int64_t(active) * ((args.n + TileN - 1) / TileN);
            const bool dynamic =
                args.dynamic_scheduler &&
                (pinned || k_tiles >= greedy::kDecodeDynamicMinKTiles ||
                 tiles > int64_t(workers) * kPlanInStaticTiles);
            greedy::TileClaim claim(claim_slots, item);
            for (int64_t linear = from_plan.first_tile();;) {
              const greedy::Work work =
                  staged ? from_slm.work_at(linear) : from_plan.work_at(linear);
              if (!work.valid()) break;
              const int k_start =
                  RotateK ? int(int64_t(work.expert) * k_rotate_step % k_tiles) : 0;
              switch (work.tile.bucket) {
                case greedy::Bucket::Tiny8:
                  greedy_tile<T8, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny32:
                  greedy_tile<T32, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny64:
                  greedy_tile<T64, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                default:
                  greedy_tile<T128, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
              }
              linear = greedy::advance_tile(
                  item, linear, args.tile_counter, workers, dynamic, claim);
            }
            return;
          }
          greedy::build_decode_plan<UnrolledPlan>(
              records, args.counts, args.groups, greedy::ScaleSpan{args.scale_k, args.scale_align}, item);
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            if (plan_offset && item.get_group_linear_id() == 0)
              greedy::publish_decode_plan(
                  shared_plan(args.counts, plan_offset),
                  records,
                  args.groups,
                  item);
          }
          greedy::DecodeScheduler scheduler(
              records,
              args.groups,
              args.n,
              TileN,
              int(item.get_group_linear_id()),
              workers);
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = scheduler.first_tile();;) {
            auto work = scheduler.work_at(linear);
            if (!work.valid()) break;
            // Keep this remainder 64-bit.
            const int k_start =
                RotateK ? int(int64_t(work.expert) * k_rotate_step % k_tiles) : 0;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<T8, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<T32, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<T64, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
              default:
                greedy_tile<T128, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
            }
            linear = greedy::advance_tile(
                item,
                linear,
                args.tile_counter,
                workers,
                args.dynamic_scheduler,
                claim);
          }
        });
#pragma clang diagnostic pop
  });
}

// Max workgroups for an MXFP4 w13 noplan readin launch.
constexpr int64_t kDecodeReadinMaxWgs = 512;

// MXFP4 decode launchers (xe_moe_decode_mxfp4.hpp); true if launched.
template <GreedyDtype Dtype>
bool launch_mxfp4_decode(
    sycl::queue& stream, GreedyArguments const& args, int num_tokens);

// noplan readin: one workgroup per live (expert, N tile), from a ready plan.
template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK>
void launch_decode_noplan_readin(
    sycl::queue& stream, GreedyArguments host_args, int k_tiles, int k_rotate_step) {
  GreedyKernelArguments args = host_args;
  const int plan_offset = host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  const int n_tiles = (args.n + TileN - 1) / TileN;
  const size_t wgs =
      size_t(std::min<int64_t>(args.groups, args.total_rows)) * size_t(n_tiles);
  namespace oneapi = sycl::ext::oneapi::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  stream.submit([&](sycl::handler& handler) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelDecodeNoPlanReadin<
        Dtype,
        TileN,
        TileK,
        SGM,
        Direct,
        RotateK>>(
        sycl::nd_range<3>({1, 1, wgs * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          const int slot = linear / n_tiles;
          const int* plan = shared_plan(args.counts, plan_offset);
          // Both loads issue before either is used.
          const auto record =
              reinterpret_cast<const greedy::PlanRecord*>(plan)[slot];
          const int active = plan[4 * args.groups];
          if (slot >= active) return;
          const int rows = record.rows;
          greedy::Work work{
              record.expert,
              rows,
              linear - slot * n_tiles,
              int64_t(record.row_offset),
              int64_t(record.scale_offset),
              {}};
          const int k_start =
              RotateK ? int(int64_t(record.expert) * k_rotate_step % k_tiles) : 0;
          for (int offset = 0; offset < rows;
               offset += kDecodeMaxRows) {
            work.tile = greedy::row_tile(greedy::Kind::Tiny, rows - offset, 0);
            work.tile.offset = offset;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<T8, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<T32, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<T64, Direct, RotateK>(args, work, true, k_start);
                break;
              default:
                greedy_tile<T128, Direct, RotateK>(args, work, true, k_start);
                break;
            }
          }
        });
#pragma clang diagnostic pop
  });
}

// Plan-free decode launcher: one workgroup per (expert, N tile), the grid
// sized from the expert count because the counts only exist on the device.
// A workgroup reads its own expert's count and exits when it is empty; a live
// one only needs the rows below its expert, which each subgroup sums on its
// own. Nothing is staged in SLM and no workgroup waits on another.
//
// The launch is chosen from the row total alone, so an expert can still hold
// more than the Tiny ceiling. Its workgroup then walks the expert in 128-row
// slices, the same way the general plan offsets a tile inside an expert --
// serially, which is why is_noplan_decode() caps the row total.
//
// Each workgroup runs exactly one (expert, N tile), so there is nothing for a
// dynamic scheduler to hand out: the tile counter is not used and a dynamic
// request gets the same fixed mapping.
//
// With RotateK, expert e starts its K loop at tile (e * k_rotate_step) % k_tiles;
// without it every expert starts at 0.
template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK>
void launch_decode_noplan(
    sycl::queue& stream, GreedyArguments host_args, int k_tiles, int k_rotate_step) {
  GreedyKernelArguments args = host_args;
  // No publish when the plan is ready.
  [[maybe_unused]] const int plan_offset =
      host_args.plan_ready ? 0 : host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  // Both fit an int: at most 512 experts times a few dozen N tiles, which
  // keeps the per-workgroup division below in 32 bits.
  const int n_tiles = (args.n + TileN - 1) / TileN;
  const size_t wgs = size_t(args.groups) * size_t(n_tiles);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  stream.submit([&](sycl::handler& handler) {
  // The positional-properties parallel_for overload is deprecated, but its
  // replacements can't carry these launch properties on a lambda kernel:
  // launch_config rejects compile-time kernel-effect properties
  // (sub_group_size/grf_size) and get(properties_tag) requires a named
  // functor. Suppress locally until these lambdas are refactored into
  // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<
        GreedyKernelDecodeNoPlan<Dtype, TileN, TileK, SGM, Direct, RotateK>>(
        sycl::nd_range<3>({1, 1, wgs * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          // Shared plan (see launch_decode_tile): workgroup 0 builds it
          // straight into device memory, before it may exit. The looped
          // build: the unrolled one is 12 KB of code in every workgroup of
          // this grid, for a pass only one of them makes.
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            if (plan_offset && linear == 0)
              greedy::build_decode_plan<false, false>(
                  shared_plan(args.counts, plan_offset),
                  args.counts,
                  args.groups,
                  greedy::ScaleSpan{args.scale_k, args.scale_align},
                  item);
            if (plan_offset && linear == 0 && item.get_local_linear_id() == 0)
              shared_plan(
                  args.counts, plan_offset)[shared_plan_counter(args.groups)] =
                  0;
          }
          const int expert = linear / n_tiles;
          const int rows = args.counts[expert];
          if (rows == 0) return;
          const auto subgroup = item.get_sub_group();
          const int lane = int(subgroup.get_local_linear_id());
          int below = 0;
          int below_scale = 0;
          const greedy::ScaleSpan span{args.scale_k, args.scale_align};
          // Four counts a load when the array allows it, as in the general
          // kernel's device check; the scalar loop picks up what is left.
          int e = lane;
          if (args.groups % 4 == 0 &&
              reinterpret_cast<std::uintptr_t>(args.counts) % 16 == 0) {
            const auto* counts4 =
                reinterpret_cast<const sycl::vec<int, 4>*>(args.counts);
            for (int v = lane; v < expert / 4; v += 16) {
              const sycl::vec<int, 4> c = counts4[v];
              below += c[0] + c[1] + c[2] + c[3];
              below_scale += int(span(c[0]) + span(c[1]) + span(c[2]) + span(c[3]));
            }
            e = expert / 4 * 4 + lane;
          }
          for (; e < expert; e += 16) {
            const int count = args.counts[e];
            below += count;
            below_scale += int(span(count));
          }
          below = sycl::reduce_over_group(subgroup, below, sycl::plus<int>());
          below_scale =
              sycl::reduce_over_group(subgroup, below_scale, sycl::plus<int>());
          greedy::Work work{
              expert,
              rows,
              linear - expert * n_tiles,
              int64_t(below),
              int64_t(below_scale),
              {}};
          const int k_start =
              RotateK ? int(int64_t(expert) * k_rotate_step % k_tiles) : 0;
          for (int offset = 0; offset < rows;
               offset += kDecodeMaxRows) {
            work.tile = greedy::row_tile(greedy::Kind::Tiny, rows - offset, 0);
            work.tile.offset = offset;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<T8, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<T32, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<T64, Direct, RotateK>(args, work, true, k_start);
                break;
              default:
                greedy_tile<T128, Direct, RotateK>(args, work, true, k_start);
                break;
            }
          }
        });
#pragma clang diagnostic pop
  });
}

// The packed form of the plan-free launch, for grids of few live
// workgroups: workgroup `linear` takes the (linear / n_tiles)-th non-empty
// expert, so the live workgroups are the first ones in the grid and are
// spread over the XeCores in dispatch order, as the planned launch's
// compacted tiles are. Mapped by expert id they sit wherever the counts put
// them, and two can share a core while others idle.
//
// An expert is only split along N, so the slot is the tile index over n_tiles
// and all a workgroup needs is the slot's record. It builds the same
// compacted plan the planned decode launch does, once, and reads the record
// by slot for every tile it takes. The plan costs every workgroup a pass
// over the counts, which the direct launch's single-load exit does not pay,
// so packs_noplan_decode() keeps it to grids of few workgroups for the K loop.
//
// With `workers` > 0 the grid is persistent and the workgroups claim the
// tiles through advance_tile(), so a dynamic request steals them.
//
// With RotateK, expert e starts its K loop at tile (e * k_rotate_step) % k_tiles;
// without it every expert starts at 0.
// PrefetchDist is handed to the mainloop (see moe_greedy_gemm).
template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK,
    int PrefetchDist = 0>
void launch_decode_noplan_packed(
    sycl::queue& stream,
    GreedyArguments host_args,
    int workers,
    int k_tiles,
    int k_rotate_step) {
  GreedyKernelArguments args = host_args;
  // No publish when the plan is ready.
  [[maybe_unused]] const int plan_offset =
      host_args.plan_ready ? 0 : host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  const int n_tiles = (args.n + TileN - 1) / TileN;
  // Each non-empty expert holds at least one row, so there are at most
  // total_rows of them; workgroups past that would only scan and exit.
  const int wgs =
      int(std::min<int64_t>(args.groups, args.total_rows)) * n_tiles;
  const int grid = workers > 0 ? std::min(workers, wgs) : wgs;
  const size_t shared_bytes = greedy::decode_shared_bytes(args.groups);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/grf_size) and get(properties_tag) requires a named
    // functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelDecodeNoPlanPacked<
        Dtype,
        TileN,
        TileK,
        SGM,
        Direct,
        RotateK,
        PrefetchDist>>(
        sycl::nd_range<3>({1, 1, size_t(grid) * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          int* records = reinterpret_cast<int*>(
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get());
          greedy::build_decode_plan<false>(
              records, args.counts, args.groups, greedy::ScaleSpan{args.scale_k, args.scale_align}, item);
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            if (plan_offset && item.get_group_linear_id() == 0)
              greedy::publish_decode_plan(
                  shared_plan(args.counts, plan_offset),
                  records,
                  args.groups,
                  item);
          }
          const int tiles = records[4 * args.groups] * n_tiles;
          const bool dynamic = grid < wgs && args.dynamic_scheduler;
          greedy::TileClaim claim(claim_slots, item);
          for (int linear = int(item.get_group_linear_id()); linear < tiles;
               linear = grid < wgs ? int(greedy::advance_tile(
                                         item,
                                         linear,
                                         args.tile_counter,
                                         grid,
                                         dynamic,
                                         claim))
                                   : wgs) {
            const int slot = linear / n_tiles;
            const auto record =
                reinterpret_cast<const greedy::PlanRecord*>(records)[slot];
            const int rows = record.rows;
            greedy::Work work{
                record.expert,
                rows,
                linear - slot * n_tiles,
                int64_t(record.row_offset),
                int64_t(record.scale_offset),
                {}};
            const int k_start =
                RotateK ? int(int64_t(record.expert) * k_rotate_step % k_tiles) : 0;
            for (int offset = 0; offset < rows;
                 offset += kDecodeMaxRows) {
              work.tile =
                  greedy::row_tile(greedy::Kind::Tiny, rows - offset, 0);
              work.tile.offset = offset;
              switch (work.tile.bucket) {
                case greedy::Bucket::Tiny8:
                  greedy_tile<T8, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny32:
                  greedy_tile<T32, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny64:
                  greedy_tile<T64, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                default:
                  greedy_tile<T128, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
              }
            }
          }
        });
#pragma clang diagnostic pop
  });
}

// The plan-free direct decode launch; a short ragged N tail takes the
// half-width column tile.
template <GreedyDtype Dtype, GreedyStore Direct>
void launch_decode_noplan_direct(
    sycl::queue& stream, GreedyArguments args, int k_tiles) {
  using Traits = GreedyTraits<Dtype>;
  if constexpr (Traits::DecodeNarrowTailMaxRows > 0) {
    const int tail = args.n % Traits::DecodeN;
    if (args.total_rows <= Traits::DecodeNarrowTailMaxRows &&
        args.n > 2 * Traits::DecodeN && tail > 0 &&
        tail <= Traits::DecodeN / 2) {
      launch_decode_noplan<
          Dtype,
          Traits::DecodeN / 2,
          Traits::DecodeK,
          Traits::DecodeSGM,
          Direct,
          false>(stream, args, k_tiles, 0);
      return;
    }
  }
  launch_decode_noplan<
      Dtype,
      Traits::DecodeN,
      Traits::DecodeK,
      Traits::DecodeSGM,
      Direct,
      false>(stream, args, k_tiles, 0);
}

template <GreedyDtype Dtype, GreedyStore Direct>
bool try_launch_decode_tile(sycl::queue& stream, GreedyArguments args) {
  using Traits = GreedyTraits<Dtype>;
  // Same mapping the general launcher applies to its tiny buckets: the helper
  // store is only reachable for large uniform experts, which decode is not.
  constexpr GreedyStore TinyDirect =
      Direct == GreedyStore::Uniform ? GreedyStore::Native : Direct;
  const int k_tiles = (args.k + Traits::DecodeK - 1) / Traits::DecodeK;
  const int noplan_n_tiles = (args.n + Traits::DecodeN - 1) / Traits::DecodeN;
  if constexpr (Dtype == GreedyDtype::MXFP4) {
    constexpr int ReadinN = Traits::DecodeN / 2;
    if (args.plan_ready && std::min<int64_t>(args.groups, args.total_rows) *
                                   ((args.n + ReadinN - 1) / ReadinN) <=
                               kDecodeReadinMaxWgs) {
      if (k_tiles >= Traits::DecodeRotateMinKTiles &&
          decode_weight_bytes<Dtype>(args) > greedy_llc_bytes(args.device)) {
        launch_decode_noplan_readin<
            Dtype,
            ReadinN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            true>(stream, args, k_tiles, Traits::DecodeRotateStride);
      } else {
        launch_decode_noplan_readin<
            Dtype,
            ReadinN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            false>(stream, args, k_tiles, 0);
      }
      return true;
    }
  }
  if (greedy::is_noplan_decode(
          args.total_rows, args.groups, noplan_n_tiles, k_tiles)) {
    const int64_t noplan_weight_bytes = decode_weight_bytes<Dtype>(args);
    const int pack_k_tiles =
        greedy::noplan_pack_k_tiles(args.total_rows, k_tiles, Traits::DecodeK);
    if (!greedy::packs_noplan_decode(
            args.groups, noplan_n_tiles, pack_k_tiles)) {
      launch_decode_noplan_direct<Dtype, TinyDirect>(stream, args, k_tiles);
      return true;
    }
    // Heavy tiles over a spilled LLC run one persistent workgroup a core.
    using Tile = GreedyTilePolicy<
        Dtype,
        8,
        Traits::DecodeN,
        Traits::DecodeK,
        true,
        Traits::DecodeSGM>;
    const int workers = greedy_workers(args.device);
    const int64_t packed_wgs =
        std::min<int64_t>(args.groups, args.total_rows) * noplan_n_tiles;
    const int64_t weight_bytes = noplan_weight_bytes;
    const bool short_heavy_grid =
        packed_wgs >= int64_t(greedy::kNoPlanShortGridMinPerWorker) * workers &&
        packed_wgs <= int64_t(greedy::kNoPlanShortGridPerWorker) * workers &&
        weight_bytes >= greedy::kNoPlanHeavyTileBytes * packed_wgs;
    const bool persistent =
        (short_heavy_grid ||
         (args.dynamic_scheduler && greedy::may_hold_heavy_noplan_expert(
                                        args.total_rows, args.groups))) &&
        greedy_decode_per_core(
            greedy_llc_bytes(args.device), weight_bytes, Tile::Threads) == 1;
    launch_decode_noplan_packed<
        Dtype,
        Traits::DecodeN,
        Traits::DecodeK,
        Traits::DecodeSGM,
        TinyDirect,
        false>(stream, args, persistent ? workers : 0, k_tiles, 0);
    return true;
  }
  if (!greedy::is_decode_shape(args.total_rows)) return false;
  using Tile = GreedyTilePolicy<
      Dtype,
      8,
      Traits::DecodeN,
      Traits::DecodeK,
      true,
      Traits::DecodeSGM>;
  const int64_t n_tiles =
      (int64_t(args.n) + Traits::DecodeN - 1) / Traits::DecodeN;
  const int64_t tiles =
      std::min<int64_t>(args.groups, args.total_rows) * n_tiles;
  const int64_t llc = greedy_llc_bytes(args.device);
  const int64_t weight_bytes = decode_weight_bytes<Dtype>(args);
  const int per_core = greedy_decode_per_core(llc, weight_bytes, Tile::Threads);
  const int workers = greedy_decode_workers(args.device, tiles, per_core);
  // Both guards answer the same question -- is the half-width workgroup worth
  // it -- so both only apply when the XeCore ends up half empty. With two
  // workgroups per core the narrower tile costs nothing and is taken outright.
  if (per_core == 1) {
    if (args.k < Traits::DecodeMinK) return false;
    if (tiles < int64_t(workers) * Traits::DecodeMinTilesPerWorker &&
        weight_bytes < greedy::kNoPlanHeavyTileBytes * tiles)
      return false;
  }
  // A grid with fewer DecodeN tiles than XeCores takes the
  // half-width tile, so the same subgroups spread over twice the cores.
  constexpr int NarrowN = Traits::DecodeN / 2;
  if (tiles < greedy_workers(args.device)) {
    using Narrow = GreedyTilePolicy<
        Dtype,
        8,
        NarrowN,
        Traits::DecodeK,
        true,
        Traits::DecodeSGM>;
    const int64_t narrow_tiles =
        std::min<int64_t>(args.groups, args.total_rows) *
        ((int64_t(args.n) + NarrowN - 1) / NarrowN);
    const int narrow_workers = greedy_decode_workers(
        args.device,
        narrow_tiles,
        greedy_decode_per_core(llc, weight_bytes, Narrow::Threads));
    // With fewer tiles than XeCores every workgroup streams a whole expert
    // slice on its own, so bytes in flight set the pace. The half-width tile
    // prefetches twice as many K tiles ahead to keep the full tile's bytes in
    // flight.
    constexpr int NarrowPrefetch = 4;
    launch_decode_tile<
        Dtype,
        NarrowN,
        Traits::DecodeK,
        Traits::DecodeSGM,
        TinyDirect,
        false,
        NarrowPrefetch>(stream, args, narrow_workers, k_tiles, 0);
    return true;
  }
  launch_decode_tile<
      Dtype,
      Traits::DecodeN,
      Traits::DecodeK,
      Traits::DecodeSGM,
      TinyDirect,
      false>(stream, args, workers, k_tiles, 0);
  return true;
}

// Whether GreedyScheduler::Default hands tiles out dynamically; mirrors the
// decode launch guards of try_launch_decode_tile().
template <GreedyDtype Dtype>
bool greedy_wants_dynamic(
    MoeDevice const& device,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int /*num_tokens*/) {
  using Traits = GreedyTraits<Dtype>;
  // decode_weight_bytes() reads only these four; the zeroed rest faults on
  // misuse rather than reading a stale operand.
  GreedyArguments probe{};
  probe.n = n;
  probe.k = k;
  probe.groups = groups;
  probe.total_rows = total_rows;

  const int k_tiles = (k + Traits::DecodeK - 1) / Traits::DecodeK;
  const int n_tiles = (n + Traits::DecodeN - 1) / Traits::DecodeN;
  using Tile = GreedyTilePolicy<
      Dtype,
      8,
      Traits::DecodeN,
      Traits::DecodeK,
      true,
      Traits::DecodeSGM>;

  if (greedy::is_noplan_decode(total_rows, groups, n_tiles, k_tiles)) {
    // One tile per workgroup, so the counter is never read; asking for it
    // only buys its allocation and memset.
    if (!greedy::packs_noplan_decode(groups, n_tiles, k_tiles)) return false;
    // This launch reads dynamic_scheduler itself to turn the persistent
    // grid on, and that grid is only worth it with the dynamic handout, so
    // answer exactly when it applies and keep `persistent` in agreement.
    const int64_t packed_wgs =
        std::min<int64_t>(groups, total_rows) * n_tiles;
    const int64_t weight_bytes = decode_weight_bytes<Dtype>(probe);
    const int workers = greedy_workers(device);
    const bool short_heavy_grid =
        packed_wgs >=
            int64_t(greedy::kNoPlanShortGridMinPerWorker) * workers &&
        packed_wgs <= int64_t(greedy::kNoPlanShortGridPerWorker) * workers &&
        weight_bytes >= greedy::kNoPlanHeavyTileBytes * packed_wgs;
    return (short_heavy_grid ||
            greedy::may_hold_heavy_noplan_expert(total_rows, groups)) &&
           greedy_decode_per_core(
               greedy_llc_bytes(device), weight_bytes, Tile::Threads) == 1;
  }

  // Decode-sized: the decode tile, or the general plan's Tiny tiles over one
  // short K loop when that declines. Once the grid holds several tiles per
  // XeCore the static stride leaves a tail, since the workgroups do not stream
  // at the same rate. The dynamic claim pays only past the kDecodeDynamic*
  // bounds and with active weights over the LLC.
  if (greedy::is_decode_shape(total_rows)) {
    const int64_t tiles =
        std::min<int64_t>(groups, total_rows) *
        ((int64_t(n) + Traits::DecodeN - 1) / Traits::DecodeN);
    return total_rows >= greedy::kDecodeDynamicMinRows &&
           k >= greedy::kDecodeDynamicMinK &&
           (k + Traits::DecodeK - 1) / Traits::DecodeK >=
               (greedy_is_sku1(device) ? greedy::kDecodeDynamicSku1MinKTiles
                                       : greedy::kDecodeDynamicMinKTiles) &&
           total_rows * k >= greedy::kDecodeDynamicMinRowsK &&
           tiles >= int64_t(greedy::kDecodeDynamicTilesPerWorker) *
                        greedy_workers(device) &&
           decode_weight_bytes<Dtype>(probe) > greedy_llc_bytes(device);
  }

  // Everything else runs the general plan: a prefill-sized grid
  // of uneven tiles, where the handout's one atomic a tile is cheap next to
  // the static stride's tail.
  return true;
}

// The general greedy kernel. With RotateK, expert e starts its K loop at tile
// (e * k_rotate_step) % k_tiles on the general plan, and the decode-schedule
// path is compiled out. NarrowTiny and DecodeRotate change only the
// device-side decode branch: its Tiny tiles at half width with M split over
// two subgroup rows, and K rotated by the same rule.
// MXFP4 wide-N long-K launcher (instantiated in greedy_mxfp4_aligned.cpp).
bool launch_mxfp4_wide(sycl::queue& stream, GreedyArguments args);

template <
    GreedyDtype Dtype,
    int MidN,
    int NormalNBase,
    int TinyK,
    GreedyStore Direct,
    bool RotateK,
    bool Half = false,
    bool FullA = false,
    bool NarrowTiny = false,
    bool DecodeRotate = false,
    bool Mix = false,
    bool TinyN256 = false,
    int BarrierMode = 0,
    bool DeferStore = true>
void launch_greedy_general(
    sycl::queue& stream, GreedyArguments host_args, int k_tiles, int k_rotate_step) {
  static_assert(!NarrowTiny || !Half);
  static_assert(!TinyN256 || (!Half && !NarrowTiny));
  using Traits = GreedyTraits<Dtype>;
  constexpr bool FullASmall =
      FullA && !(Half && MidN > 0 && Traits::HalfMidFullTileAFromTiny64);
  // The mixed order runs as its own kernel; other launches are unchanged.
  if constexpr (!Mix && Half && Traits::Sku1MixMinRows > 0) {
    if (host_args.k >= Traits::Sku1MixMinK &&
        host_args.total_rows >=
            int64_t(host_args.groups) * Traits::Sku1MixMinRowsPerExpert) {
      launch_greedy_general<
          Dtype,
          MidN,
          NormalNBase,
          TinyK,
          Direct,
          RotateK,
          Half,
          FullA,
          NarrowTiny,
          DecodeRotate,
          true,
          TinyN256,
          BarrierMode,
          DeferStore>(stream, host_args, k_tiles, k_rotate_step);
      return;
    }
  }
  // Hot-expert row threshold of the mixed tile order.
  constexpr int MixRows = Mix ? Traits::Sku1MixMinRows : 0;
  GreedyKernelArguments args = host_args;
  [[maybe_unused]] const bool pinned = host_args.scheduler_pinned;
  // No publish when the plan is ready.
  [[maybe_unused]] const int plan_offset =
      host_args.plan_ready ? 0 : host_args.plan_offset;
  [[maybe_unused]] const GreedyDecodeGate decode_gate = host_args.decode_gate;
  constexpr int K = GreedyTraits<Dtype>::TileK;
  static_assert(
      !(RotateK || DecodeRotate) || TinyK == K,
      "k_tiles counts one K tile size");
  // The MXFP4 NativeNoBias (w2 prefill) kernel keeps the plain scheduler (no
  // EqualSplit / uniform mid rows / uniform fast path).
  constexpr bool OptimizeUniform =
      Direct != GreedyStore::Native &&
      !(is_mxfp4(Dtype) && Direct == GreedyStore::NativeNoBias);
  constexpr GreedyStore TinyDirect =
      Direct == GreedyStore::Uniform ? GreedyStore::Native : Direct;
  // MXFP4 prefill kernels compile out the decode-schedule count check.
  constexpr bool CheckDecode =
      !RotateK && !(is_mxfp4(Dtype) && (Direct == GreedyStore::Aligned ||
                                        Direct == GreedyStore::NativeNoBias));
  constexpr bool FixedNarrow320 = !Half && NormalNBase == 320;
  constexpr bool FixedNarrow384 = !Half && NormalNBase == 384;
  constexpr int NormalN = NormalNBase / (Half ? 2 : 1);
  // MidN == 0: no Mid buckets.
  constexpr bool HasMid = MidN > 0;
  constexpr int MidNw = (HasMid ? MidN : NormalNBase) / (Half ? 2 : 1);
  constexpr int TinyN = FixedNarrow320          ? 320
                        : FixedNarrow384        ? 384
                        : (Half || TinyN256)    ? greedy::kTinyN / 2
                                                : greedy::kTinyN;
  constexpr int Prefetch = Half ? -GreedyTraits<Dtype>::HalfPrefetch : 0;
  constexpr int AtomN =
      GreedyTilePolicy<Dtype, 8, greedy::kTinyN, TinyK, true>::AtomN;
  constexpr int TinySGN =
      FixedNarrow320   ? 4
      : FixedNarrow384 ? 8
      : Half           ? (TinyN / AtomN < 16 ? TinyN / AtomN : 16)
                       : (TinyN256 ? 16 : 0);
  constexpr int TinySGM =
      FixedNarrow320   ? 8
      : FixedNarrow384 ? 4
      : Half           ? 16 / TinySGN
                       : (TinyN256 ? 2 : 0);
  constexpr bool SplitTiny =
      Half && GreedyTraits<Dtype>::SplitTinyM && TinySGN % 2 == 0;
  constexpr bool BigKTiny4x8 =
      !Half && !TinyN256 && !FixedNarrow320 && !FixedNarrow384 && TinyK == 256;
  constexpr int TallSGM = FixedNarrow320                         ? 8
                          : (FixedNarrow384 || TinyN256 || BigKTiny4x8) ? 4
                          : SplitTiny                            ? 2 * TinySGM
                                                                 : TinySGM;
  constexpr int TallSGN = FixedNarrow320                         ? 4
                          : (FixedNarrow384 || TinyN256 || BigKTiny4x8) ? 8
                          : SplitTiny                            ? TinySGN / 2
                                                                 : TinySGN;
  constexpr int N32M = FixedNarrow320 ? 64 : 32;
  constexpr int N32SGN =
      FixedNarrow320   ? 4
      : FixedNarrow384 ? 8
      : Half           ? (NormalN / AtomN < 16 ? NormalN / AtomN : 16)
                       : 0;
  constexpr int N32SGM =
      FixedNarrow320   ? 8
      : FixedNarrow384 ? 4
      : Half           ? 16 / N32SGN
                       : 0;
  constexpr int BigSGM = FixedNarrow320 ? 8 : (Half ? 4 : 0);
  constexpr int BigSGN = FixedNarrow320 ? 4 : (Half ? 4 : 0);
  constexpr int T8M = FixedNarrow320                                    ? 64
                      : FixedNarrow384                                  ? 32
                      : TinyN256                                        ? 16
                                                                        : 8;
  constexpr int T32M = FixedNarrow320 ? 64 : 32;
  using T8 = GreedyTilePolicy<
      Dtype,
      T8M,
      TinyN,
      TinyK,
      true,
      TinySGM,
      TinySGN>;
  using T32 = GreedyTilePolicy<
      Dtype,
      T32M,
      TinyN,
      TinyK,
      true,
      TallSGM,
      TallSGN>;
  using T64 = GreedyTilePolicy<Dtype, 64, TinyN, TinyK, true, TallSGM, TallSGN>;
  using T128 =
      GreedyTilePolicy<Dtype, 128, TinyN, TinyK, true, TallSGM, TallSGN>;
  // NarrowTiny: the decode branch's Tiny tiles are half as wide on all 32
  // subgroups (SG_4x8 on 64/128-row buckets, SG_2x16 on 32-row bucket).
  constexpr int DecodeTinyN = NarrowTiny ? greedy::kTinyN / 2 : TinyN;
  constexpr int NarrowSGN = greedy::kTinyN / 2 / AtomN;
  using D32 = std::conditional_t<
      NarrowTiny,
      GreedyTilePolicy<Dtype, 32, DecodeTinyN, TinyK, true, 2, NarrowSGN>,
      T32>;
  using D8 = std::conditional_t<NarrowTiny, D32, T8>;
  using D64 = std::conditional_t<
      NarrowTiny,
      GreedyTilePolicy<Dtype, 64, DecodeTinyN, TinyK, true, 4, NarrowSGN / 2>,
      T64>;
  using D128 = std::conditional_t<
      NarrowTiny,
      GreedyTilePolicy<Dtype, 128, DecodeTinyN, TinyK, true, 4, NarrowSGN / 2>,
      T128>;
  using N32 = GreedyTilePolicy<Dtype, N32M, NormalN, K, true, N32SGM, N32SGN>;
  using N192 = GreedyTilePolicy<Dtype, 192, NormalN, K, false, BigSGM, BigSGN>;
  using N256 = GreedyTilePolicy<Dtype, 256, NormalN, K, false, BigSGM, BigSGN>;
  using M192 = GreedyTilePolicy<Dtype, 192, MidNw, K, false, BigSGM, BigSGN>;
  using M256 = GreedyTilePolicy<Dtype, 256, MidNw, K, false, BigSGM, BigSGN>;
  using M320 = GreedyTilePolicy<Dtype, 320, MidNw, K, false, BigSGM, BigSGN>;
  constexpr int threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads && threads == N32::Threads &&
          threads == N192::Threads && threads == N256::Threads &&
          threads == M192::Threads && threads == M256::Threads &&
          threads == M320::Threads && threads == D32::Threads &&
          threads == D64::Threads && threads == D128::Threads,
      "All buckets of the general greedy kernel share one nd_range");
  greedy::MidWindow window =
      HasMid && args.k >= GreedyTraits<Dtype>::MinK
          ? greedy::MidWindow{128, GreedyTraits<Dtype>::MidMax}
          : greedy::MidWindow{};
  if (HasMid && args.n == 1536 && args.k == 1536) window = {128, 576};
  if constexpr (Half && !GreedyTraits<Dtype>::HalfMid) window = {};
  MoeDevice const& device = host_args.device;
  const int workers = (Half ? 2 : 1) * greedy_workers(device);
  // A uniform launch's tallest Mid expert (0 = no Mid): below the window's top, capped at one
  // 320-row mid tile on 512-wide NORMAL and 256-wide MID tiles.
  struct NoUniformMid {};
  std::conditional_t<OptimizeUniform, int, NoUniformMid> mid_max_box{};
  if constexpr (OptimizeUniform) {
    const bool uniform_mid = HasMid && (!Half || GreedyTraits<Dtype>::HalfMid) && window.max > 129;
    const int max_m = (NormalN == 512 && MidNw == 256) ? std::min(window.max - 1, 320) : window.max - 1;
    mid_max_box = uniform_mid ? max_m : 0;
  }
  // Split the last half wave of a long K loop (see GreedyFamily::SplitTail).
  constexpr bool SplitTail = Half && GreedyTraits<Dtype>::SplitTail;
  const int split_tail =
      SplitTail &&
              (args.k + K - 1) / K >=
                  GreedyTraits<Dtype>::DecodeRotateMinKTiles &&
              args.total_rows >= int64_t(args.groups) * greedy::kTinyMaxRows
          ? workers / 2
          : 0;
  const bool fast_decode = greedy::is_decode_shape(args.total_rows);
  // Past groups * 128 rows some expert must exceed the Tiny ceiling, so the
  // device check below cannot pass and is skipped.
  const bool maybe_decode =
      fast_decode || greedy::may_be_decode(args.total_rows, args.groups);
  // The CuTe epilogue keeps everything in registers, so SLM holds the tile plan
  // and nothing else. Whether the decode schedule applies is only settled on
  // the device, so SLM fits either plan; the decode one is never the smaller.
  const size_t shared_bytes = CheckDecode && maybe_decode
                                  ? greedy::decode_shared_bytes(args.groups)
                                  : greedy::plan_bytes(args.groups, Mix);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/grf_size) and get(properties_tag) requires a named
    // functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernel<
        Dtype,
        MidN,
        NormalNBase,
        TinyK,
        Direct,
        RotateK,
        Half,
        FullA,
        NarrowTiny,
        DecodeRotate,
        Mix,
        TinyN256,
        BarrierMode,
        DeferStore>>(
        sycl::nd_range<3>(
            {1, 1, size_t(workers) * threads}, {1, 1, size_t(threads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          const auto subgroup = item.get_sub_group();
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          // The w2 counter slot of a shared plan is zeroed whichever branch
          // this launch takes.
          if constexpr (
              Dtype == GreedyDtype::MXFP4 && Direct != GreedyStore::Aligned &&
              Direct != GreedyStore::Uniform) {
            if (plan_offset && item.get_group_linear_id() == 0 &&
                item.get_local_linear_id() == 0)
              shared_plan(
                  args.counts, plan_offset)[shared_plan_counter(args.groups)] =
                  0;
          }
          // Decode uses a scheduler that knows every expert is Tiny, so it
          // needs neither the tile prefix nor the search structure the general
          // path builds. What makes it valid is every expert fitting one Tiny
          // row tile, which the packed row total only bounds: past 128 rows
          // routed top-k still leaves every expert under the ceiling up to
          // hundreds of tokens. So check the counts themselves.
          //
          // Every subgroup scans all the counts and reduces on its own. Any
          // workgroup-level step here -- a group reduce, or subgroup partials
          // combined through SLM behind a barrier -- makes IGC move the
          // FP8Block kernel's state to private memory.
          if constexpr (is_mxfp4(Dtype) && !RotateK && !CheckDecode) {
            // Split launch: leave decode-sized counts to the general kernel.
            if (decode_gate == GreedyDecodeGate::Prefill &&
                greedy::largest_count(args.counts, args.groups, subgroup) <=
                    kDecodeMaxRows)
              return;
          }
          if constexpr (CheckDecode) {
            bool decode = fast_decode;
            if (!decode && maybe_decode)
              decode =
                  greedy::largest_count(args.counts, args.groups, subgroup) <=
                  kDecodeMaxRows;
            // Split launch: the prefill kernel ran the tiles.
            if constexpr (is_mxfp4(Dtype)) {
              if (decode_gate == GreedyDecodeGate::Decode && !decode) return;
            }
            if (decode) {
              int* records = reinterpret_cast<int*>(shared);
              greedy::build_decode_plan(
                  records, args.counts, args.groups, greedy::ScaleSpan{args.scale_k, args.scale_align}, item);
              // Shared plan (see launch_decode_tile): every expert fits a
              // Tiny tile whenever it is requested, so this branch runs.
              if constexpr (Dtype == GreedyDtype::MXFP4) {
                if (plan_offset && item.get_group_linear_id() == 0)
                  greedy::publish_decode_plan(
                      shared_plan(args.counts, plan_offset),
                      records,
                      args.groups,
                      item);
              }
              greedy::DecodeScheduler scheduler(
                  records,
                  args.groups,
                  args.n,
                  DecodeTinyN,
                  int(item.get_group_linear_id()),
                  workers);
              greedy::TileClaim claim(claim_slots, item);
              for (int64_t linear = scheduler.first_tile();;) {
                auto work = scheduler.work_at(linear);
                if (!work.valid()) break;
                const int dk =
                    DecodeRotate
                        ? int(int64_t(work.expert) * k_rotate_step % k_tiles)
                        : 0;
                switch (work.tile.bucket) {
                  case greedy::Bucket::Tiny8:
                    greedy_tile<D8, TinyDirect, DecodeRotate, 0, FullASmall>(
                        args, work, true, dk);
                    break;
                  case greedy::Bucket::Tiny32:
                    greedy_tile<D32, TinyDirect, DecodeRotate, 0, FullASmall>(
                        args, work, true, dk);
                    break;
                  case greedy::Bucket::Tiny64:
                    greedy_tile<D64, TinyDirect, DecodeRotate, 0, FullA>(
                        args, work, true, dk);
                    break;
                  default:
                    greedy_tile<D128, TinyDirect, DecodeRotate, 0, FullA>(
                        args, work, true, dk);
                    break;
                }
                linear = greedy::advance_tile(
                    item,
                    linear,
                    args.tile_counter,
                    workers,
                    args.dynamic_scheduler,
                    claim);
              }
              return;
            }
          }
          constexpr bool EqualSplit = OptimizeUniform;
          greedy::PlanStorage plan =
              greedy::plan_storage(shared, args.groups, Mix);
          const int* counts = args.counts;
          if constexpr (!OptimizeUniform) {
            greedy::build_plan<MidNw, NormalN, TinyN, Mix, false>(
                plan, counts, args.groups, args.n, window, greedy::ScaleSpan{args.scale_k, args.scale_align}, item, MixRows);
          }
          const int first = counts[0];
          const bool uniform =
              greedy::is_uniform_counts(counts, args.groups, subgroup);
          bool dynamic = args.dynamic_scheduler;
          if constexpr (OptimizeUniform) {
            dynamic = args.dynamic_scheduler &&
                      (Half || SplitTail || !uniform || pinned);
            if (!uniform) {
              greedy::build_plan<MidNw, NormalN, TinyN, Mix, EqualSplit>(
                  plan, counts, args.groups, args.n, window, greedy::ScaleSpan{args.scale_k, args.scale_align}, item, MixRows);
            }
          }
          int mid_max_arg = 0;
          if constexpr (OptimizeUniform) mid_max_arg = mid_max_box;
          greedy::Scheduler<
              MidNw,
              NormalN,
              OptimizeUniform,
              TinyN,
              Mix,
              SplitTail,
              EqualSplit>
          scheduler(
              plan,
              greedy::ScaleSpan{args.scale_k, args.scale_align},
              counts,
              args.groups,
              args.n,
              window,
              int(item.get_group_linear_id()),
              workers,
              uniform,
              split_tail,
              mid_max_arg,
              !dynamic && !SplitTail,
              args.k,
              !Half);
          const bool use_direct =
              Direct != GreedyStore::Uniform || (uniform && first > 128) ||
              Dtype == GreedyDtype::MXFP4;  // w13: any aligned tile
          constexpr bool DeferN256 =
              !Half && DeferStore &&
              (Direct == GreedyStore::Aligned ||
               Direct == GreedyStore::NativeNoBias) &&
              is_mxfp4(Dtype);
          constexpr int MaxAcc = moe_max_acc_values<
              typename T8::TiledMma,
              typename T32::TiledMma,
              typename T64::TiledMma,
              typename T128::TiledMma,
              typename N32::TiledMma,
              typename N192::TiledMma,
              typename N256::TiledMma,
              typename M192::TiledMma,
              typename M256::TiledMma,
              typename M320::TiledMma>();
          std::conditional_t<DeferN256, MoeDeferredStore<MaxAcc>, MoeNoDefer>
              defer{};
          auto flush_defer = [&]() {
            if constexpr (DeferN256) {
              using Cfg = typename N256::Base;
              moe_flush_deferred_store<
                  true,
                  false,
                  typename Cfg::ElementOutput,
                  typename Cfg::StrideD>(
                  defer,
                  args.n,
                  typename N256::TiledMma{},
                  int(item.get_local_linear_id()));
            }
          };
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = scheduler.first_tile();;) {
            auto work = scheduler.work_at(linear);
            if constexpr (SplitTail) {
              if (work.skipped()) {
                linear = greedy::advance_tile(
                    item, linear, args.tile_counter, workers, dynamic, claim);
                continue;
              }
            }
            if (!work.valid()) break;
            if constexpr (DeferN256) {
              if (work.tile.bucket != greedy::Bucket::Normal256) flush_defer();
            }
            const int k_start =
                RotateK ? int(int64_t(work.expert) * k_rotate_step % k_tiles) : 0;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<
                    T8,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullASmall,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<
                    T32,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullASmall,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<
                    T64,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullA,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Tiny128:
                greedy_tile<
                    T128,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullA,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Normal32:
                greedy_tile<
                    N32,
                    Direct,
                    RotateK,
                    Prefetch,
                    false,
                    BarrierMode,
                    false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Normal192:
                greedy_tile<
                    N192,
                    Direct,
                    RotateK,
                    Prefetch,
                    false,
                    BarrierMode,
                    false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Normal256:
                greedy_tile<
                    N256,
                    Direct,
                    RotateK,
                    Prefetch,
                    false,
                    BarrierMode,
                    DeferN256>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Mid192:
                if constexpr (HasMid)
                  greedy_tile<
                      M192,
                      Direct,
                      RotateK,
                      Prefetch,
                      false,
                      BarrierMode,
                      false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Mid256:
                if constexpr (HasMid)
                  greedy_tile<
                      M256,
                      Direct,
                      RotateK,
                      Prefetch,
                      false,
                      BarrierMode,
                      false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Mid320:
                if constexpr (HasMid)
                  greedy_tile<
                      M320,
                      Direct,
                      RotateK,
                      Prefetch,
                      false,
                      BarrierMode,
                      false>(args, work, use_direct, k_start, defer);
                break;
            }
            linear = greedy::advance_tile(
                item, linear, args.tile_counter, workers, dynamic, claim);
          }
          flush_defer();
        });
#pragma clang diagnostic pop
  });
}

// Pick the normal-expert tile width for this shape and launch the general
// kernel with it.
template <GreedyDtype Dtype, int MidN, int TinyK, GreedyStore Direct, bool Half = false>
void launch_greedy_normal(sycl::queue& stream, GreedyArguments args) {
  launch_greedy_general<
      Dtype,
      MidN,
      GreedyTraits<Dtype>::NormalN,
      TinyK,
      Direct,
      false,
      Half>(stream, args, 0, 0);
}

template <
    GreedyDtype Dtype,
    int MidN,
    int TinyK,
    GreedyStore Direct = GreedyStore::Native>
void launch_greedy_config(
    sycl::queue& stream, GreedyArguments args, int num_tokens) {
  using Traits = GreedyTraits<Dtype>;
  // MXFP4 prefill-only kernels (see launch_greedy).
  constexpr bool Mxfp4Prefill =
      is_mxfp4(Dtype) &&
      (Direct == GreedyStore::Aligned || Direct == GreedyStore::NativeNoBias);
  if constexpr (!Mxfp4Prefill) {
    if (launch_mxfp4_decode<Dtype>(stream, args, num_tokens)) return;
    if (try_launch_decode_tile<Dtype, Direct>(stream, args)) return;
  }
  if constexpr (Traits::ShortKDecodeN > 0 && !Mxfp4Prefill) {
    constexpr GreedyStore TinyDirect =
        Direct == GreedyStore::Uniform ? GreedyStore::Native : Direct;
    const int k_tiles = (args.k + Traits::DecodeK - 1) / Traits::DecodeK;
    if (k_tiles <= greedy::kShortKTiles &&
        args.groups >= Traits::ShortKDecodeMinExperts &&
        (greedy::is_decode_shape(args.total_rows) ||
         (num_tokens > 0 && num_tokens <= kDecodeMaxRows))) {
      using Tile = GreedyTilePolicy<
          Dtype,
          8,
          Traits::ShortKDecodeN,
          Traits::DecodeK,
          true,
          Traits::DecodeSGM>;
      const int64_t tiles = std::min<int64_t>(args.groups, args.total_rows) *
                            ((int64_t(args.n) + Traits::ShortKDecodeN - 1) /
                             Traits::ShortKDecodeN);
      launch_decode_tile<
          Dtype,
          Traits::ShortKDecodeN,
          Traits::DecodeK,
          Traits::DecodeSGM,
          TinyDirect,
          false,
          0,
          true>(
          stream,
          args,
          greedy_decode_workers(args.device, tiles, 512 / int(Tile::Threads)),
          k_tiles,
          0);
      return;
    }
  }
  // MXFP4 prefill kernels run on half-width tiles and drop the Mid buckets
  // below MinK.
  if constexpr (Mxfp4Prefill) {
    if (args.k < Traits::MinK)
      launch_greedy_general<
          Dtype,
          0,
          Traits::PrefillNormalN,
          TinyK,
          Direct,
          false,
          true,
          Traits::PrefillShortKFullTileA>(stream, args, 0, 0);
    else
      launch_greedy_general<
          Dtype,
          Traits::MidN,
          Traits::PrefillNormalN,
          TinyK,
          Direct,
          false,
          true,
          Traits::PrefillFullTileA>(stream, args, 0, 0);
    return;
  }
  // Short MX K runs at half width.
  if ((args.k + Traits::TileK - 1) / Traits::TileK <= greedy::kShortKTiles) {
    launch_greedy_normal<Dtype, Traits::MidN, TinyK, Direct, true>(stream, args);
    return;
  }
  launch_greedy_normal<Dtype, MidN, TinyK, Direct>(stream, args);
}

template <GreedyDtype Dtype>
void launch_greedy(sycl::queue& stream, GreedyArguments args, int num_tokens) {
  constexpr int K = GreedyTraits<Dtype>::TileK;
  // A prefill's 16-bit output past the LLC cannot be read back from it, so
  // its large tiles stream to memory (see moe_greedy_epilogue_wide). Decode
  // keeps the cached store. Rows must start on a 64 B line: the streaming
  // and the cached tiles of one launch then never share a line.
  args.stream_d =
      !greedy::is_decode_shape(args.total_rows) && args.n % 32 == 0 &&
      (reinterpret_cast<uintptr_t>(args.d) & 63) == 0 &&
      args.total_rows * int64_t(args.n) * 2 > greedy_llc_bytes(args.device);
  constexpr int MidN = GreedyTraits<Dtype>::MidN;
  if constexpr (is_mxfp4(Dtype)) {
    if (!args.bias && args.plan_offset == 0 && args.n >= 1536 &&
        args.k >= 1024 && launch_mxfp4_wide(stream, args)) {
      return;
    }
    if (!args.bias && !greedy::is_decode_shape(args.total_rows)) {
      const bool aligned = args.n % 64 == 0 &&
                           (reinterpret_cast<uintptr_t>(args.sa) & 3) == 0 &&
                           (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
      const greedy::MxSplitRule rule = greedy::mx_split_rule(greedy_is_sku1(args.device));
      const bool prefill =
          args.total_rows >= int64_t(args.groups) *
                                 (aligned && args.plan_offset == 0
                                      ? rule.prefill_min_rows
                                      : greedy::kTinyMaxRows);
      const bool split =
          !prefill && aligned && args.plan_offset == 0 &&
          greedy::splits_mx_prefill(rule, args.total_rows, args.groups, num_tokens);
      if (prefill || split) {
        if (!aligned) {
          launch_greedy_config<Dtype, MidN, K, GreedyStore::Native>(
              stream, args, num_tokens);
          return;
        }
        GreedyArguments prefill_args = args;
        if (split) prefill_args.decode_gate = GreedyDecodeGate::Prefill;
        launch_greedy_config<Dtype, MidN, K, GreedyStore::NativeNoBias>(
            stream, prefill_args, num_tokens);
        if (!split) return;
        args.decode_gate = GreedyDecodeGate::Decode;
        launch_greedy_config<Dtype, MidN, K>(stream, args, num_tokens);
        return;
      }
    }
  }
  launch_greedy_config<Dtype, MidN, K>(stream, args, num_tokens);
}

}  // namespace deepklox::moe::mxfp4_down

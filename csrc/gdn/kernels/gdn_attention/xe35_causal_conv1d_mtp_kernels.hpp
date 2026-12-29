/*
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include "causal_conv1d/kernels/causal_conv1d_kernels.hpp"
#include "cute/arch/conv_xe.hpp"
#include "sycl_launch.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace deepklox::gdn {

// Contiguous token-major Q|K|V input with independent split/norm flags.
// State is channel-contiguous; strides count TState elements.
// Q/K normalization is unscaled. Input, state and output storage must be
// disjoint, and active sequences must own distinct state slots.
template <class T, class TState = T> struct GDNConvMTPArguments {
  int batch_size = 0, total_tokens = 0, tokens_per_sequence = 1;
  int num_q_heads = 0, num_k_heads = 0, num_v_heads = 0;
  int head_q_dim = 0, head_k_dim = 0, head_v_dim = 0;
  int width = 4, state_columns = 0, pool_slots = 0;
  int64_t stride_slot = 0, stride_tap = 0;
  const T *x = nullptr;
  const T *weight_tap_major = nullptr;
  const T *bias = nullptr;
  TState *state = nullptr;
  T *y = nullptr;
  T *q = nullptr;
  T *k = nullptr;
  T *v = nullptr;
  const int *query_start_loc = nullptr;
  const int *num_accepted_tokens = nullptr;
  const int *state_indices = nullptr;
  int pad_slot_id = -1;
  bool silu = true, apply_qkv_split = false, apply_l2norm = false;
  float l2norm_eps = 1e-6f;
};

} // namespace deepklox::gdn

namespace deepklox::gdn {
namespace mtp_detail {

// The largest register file a kernel can request on Xe3p: 512 GRF.
constexpr int kLargeGrf = 512;
// The register file of the smaller head widths.
constexpr int kConvMtpGrfSize = 256;
// The occupancy variant packs two sub-groups per work-group with a smaller
// register file, so more sub-groups share each vector engine.
constexpr int kOccupancyGrfSize = 128;
constexpr int kOccupancySubgroups = 2;
// Up to this many sub-groups the default passes keep the vector engines busy
// enough and the occupancy variant only adds latency.
constexpr int64_t kOccupancyMaxShortSubgroups = 1024;
// Sequences longer than four tokens stream more state than the cache holds
// from this many sub-groups on; the eight-row pass then wins by reading the
// window once.
constexpr int64_t kOccupancyMaxLongSubgroups = 8192;

// Transfer aligned rows: 16 channels per FP32 block, 32 per BF16 block.
// BF16 fragments map lane l to channels l and l+16.
template <class E, int Rows, int HeadWidth, bool Store,
          cute::XeLoadCachePolicy LoadPolicy = cute::XeLoadCachePolicy::kDefault,
          cute::XeStoreCachePolicy StorePolicy =
              cute::XeStoreCachePolicy::kDefault>
CUTE_DEVICE void rows(E *base, int height, int dim, int pitch, int row, int col,
                      int lane, E *values) {
  using namespace cute;
  constexpr int PerLane = HeadWidth / 16;
  constexpr int BlockChannels = 64 / sizeof(E);
  constexpr int ValuesPerLane = BlockChannels / 16;
  auto surface =
      make_tensor(make_gmem_ptr(base), make_layout(make_shape(height, dim),
                                                   make_stride(pitch, _1{})));
  for_each(make_seq<HeadWidth / BlockChannels>{}, [&](auto block) {
    const int c = col + int(block) * BlockChannels;
    auto coords = domain_offset(make_coord(row, c),
                                make_identity_tensor(surface.shape()));
    auto tile = local_tile(coords, Shape<Int<Rows>, Int<BlockChannels>>{},
                           make_coord(_0{}, _0{}));
    auto transfer = [&]() {
      if constexpr (Store)
        return make_block_2d_copy(XE_STORE_2D<32, Rows, 16, StorePolicy>{},
                                  surface);
      else
        return make_block_2d_copy(XE_LOAD_2D<32, Rows, 16, 16, LoadPolicy>{},
                                  surface);
    }();
    auto thread = transfer.get_slice(lane);
    auto frag = [&]() {
      if constexpr (Store)
        return thread.partition_sg_fragment_S(tile);
      else
        return thread.partition_sg_fragment_D(tile);
    }();
    using TV = decltype(frag.tv_layout());
    constexpr int N = cosize_v<typename decltype(frag)::layout_type>;
    constexpr std::conditional_t<
        sizeof(E) == 4,
        deepklox::causal_conv1d::detail::FloatTileRows<TV, Rows>,
        cute::detail::Conv1dFragmentMap<TV, N, Rows, ValuesPerLane>>
        map{};
    if constexpr (sizeof(E) == 4) {
      static_assert(map.ok,
                    "FP32 transfer must expose exactly one value per row");
    } else {
      static_assert(map.rows_agree() && map.col_at(0) == 0 &&
                        map.col_at(1) == 16,
                    "BF16 transfer must put lane l on channels l and l+16");
    }
    if constexpr (!Store)
      copy(transfer, thread.partition_S(tile), frag);
    for_each(make_seq<Rows>{}, [&](auto r) {
      for_each(make_seq<ValuesPerLane>{}, [&](auto s) {
        constexpr int idx = map.v_of[int(r) * ValuesPerLane + int(s)];
        const int dst = int(r) * PerLane + int(block) * ValuesPerLane + int(s);
        if constexpr (Store)
          frag(C<idx>{}) = values[dst];
        else
          values[dst] = frag(C<idx>{});
      });
    });
    if constexpr (Store)
      copy(transfer, frag, thread.partition_D(tile));
  });
}

// Load-only rows(): reads through a const base, so call sites need no
// const_cast. The block-2D tensor is built on a mutable pointer for both
// directions; a load never writes through it.
template <class E, int Rows, int HeadWidth,
          cute::XeLoadCachePolicy Policy = cute::XeLoadCachePolicy::kDefault>
CUTE_DEVICE void load_rows(E const *base, int height, int dim, int pitch,
                           int row, int col, int lane, E *values) {
  rows<E, Rows, HeadWidth, false, Policy>(const_cast<E *>(base), height, dim,
                                          pitch, row, col, lane, values);
}

// Block-2D stores carry at most 8 rows; split taller transfers.
template <class E, int Rows, int HeadWidth,
          cute::XeStoreCachePolicy Policy = cute::XeStoreCachePolicy::kDefault>
CUTE_DEVICE void store_rows(E *base, int height, int dim, int pitch, int row,
                            int col, int lane, E *values) {
  constexpr int First = Rows < 8 ? Rows : 8;
  rows<E, First, HeadWidth, true, cute::XeLoadCachePolicy::kDefault, Policy>(
      base, height, dim, pitch, row, col, lane, values);
  if constexpr (Rows > 8)
    store_rows<E, Rows - 8, HeadWidth, Policy>(
        base, height, dim, pitch, row + 8, col, lane,
        values + 8 * (HeadWidth / 16));
}

// Values per lane a pass of Rows tokens keeps live: window, weights, kept
// state rows and results.
template <int W, int HeadWidth, int Rows>
constexpr int kLiveValues = (3 * W + 2 * Rows - 3) * (HeadWidth / 16);

// Passes above 256 live values per lane spill, so those take fewer rows.
template <int W, int HeadWidth, int Rows>
constexpr bool kRowsFit = kLiveValues<W, HeadWidth, Rows> <= 256;

// The occupancy variant runs four-row passes of BF16 state at width 4 and
// head width 64, which fit the smaller register file.
template <class TS, int W, int HeadWidth>
constexpr bool kOccupancyFits = sizeof(TS) == 2 && W == 4 && HeadWidth == 64;

template <class T, class TS, int W, int HeadWidth, bool Split, bool Norm,
          int Rows, bool UniformWidth, int Subgroups>
class Kernel;

// Each pass convolves Rows tokens of one sequence with one row block per
// stream; the block-2D bounds drop rows past the sequence end.
template <class T, class TS, int W, int HeadWidth, bool Split, bool Norm,
          int Rows, bool UniformWidth = false, int Subgroups = 1>
inline void launch(sycl::queue &queue, GDNConvMTPArguments<T, TS> a) {
  constexpr int C = HeadWidth / 16, Taps = W - 1;
  constexpr int Kept = Taps > 1 ? Taps - 1 : 1;
  if constexpr (UniformWidth) {
    a.num_q_heads *= a.head_q_dim / HeadWidth;
    a.num_k_heads *= a.head_k_dim / HeadWidth;
    a.num_v_heads *= a.head_v_dim / HeadWidth;
    a.head_q_dim = a.head_k_dim = a.head_v_dim = HeadWidth;
  }
  const int heads = a.num_q_heads + a.num_k_heads + a.num_v_heads;
  static_assert(Subgroups == 1 ||
                ((Rows == 2 || Rows == 4) && kOccupancyFits<TS, W, HeadWidth>));
  // From 160 live values per lane IGC spills or sits at the edge at 256 GRF.
  // BF16 width-4 64-wide 2/4-row passes fit comfortably in 128 GRF.
  constexpr int Grf =
      (Subgroups > 1 ||
       ((Rows == 2 || Rows == 4) && kOccupancyFits<TS, W, HeadWidth>))
          ? kOccupancyGrfSize
          : kLiveValues<W, HeadWidth, Rows> >= 160 ? kLargeGrf
                                                   : kConvMtpGrfSize;
  const auto props = deepklox::causal_conv1d::detail::make_kernel_props<Grf>();
  // One sub-group per head; the last work-group may carry an idle sub-group.
  const size_t groups = (size_t(heads) + Subgroups - 1) / Subgroups;
  deepklox::nd_launch<
      Kernel<T, TS, W, HeadWidth, Split, Norm, Rows, UniformWidth, Subgroups>>(
      queue,
      sycl::nd_range<2>{{size_t(a.batch_size), groups * Subgroups * 16},
                        {1, size_t(Subgroups) * 16}},
      deepklox::causal_conv1d::detail::KernelWithProps{
          props, [=](sycl::nd_item<2> item) {
            using namespace cute;
            const int b = static_cast<int>(item.get_group(0));
            int head = static_cast<int>(item.get_group(1));
            int lane = static_cast<int>(item.get_local_id(1));
            if constexpr (Subgroups > 1) {
              head = static_cast<int>(item.get_global_id(1)) / 16;
              lane %= 16;
              if (head >= heads)
                return;
            }
            const int qs = a.num_q_heads * a.head_q_dim;
            const int ks = a.num_k_heads * a.head_k_dim;
            const int vs = a.num_v_heads * a.head_v_dim;
            const int dim = qs + ks + vs;
            const bool isq = head < a.num_q_heads;
            const bool isk = !isq && head < a.num_q_heads + a.num_k_heads;
            const int hd = UniformWidth ? HeadWidth
                           : isq        ? a.head_q_dim
                           : isk        ? a.head_k_dim
                                        : a.head_v_dim;
            const int local_head = isq   ? head
                                   : isk ? head - a.num_q_heads
                                         : head - a.num_q_heads - a.num_k_heads;
            const int offset = UniformWidth ? head * HeadWidth
                                            : (isq   ? 0
                                               : isk ? qs
                                                     : qs + ks) +
                                                  local_head * hd;
            // All per-sequence metadata is read before the first early return
            // so the loads are in flight together.
            const int slot = a.state_indices ? a.state_indices[b] : b;
            const int start = a.query_start_loc ? a.query_start_loc[b]
                                                : b * a.tokens_per_sequence;
            const int end = a.query_start_loc ? a.query_start_loc[b + 1]
                                              : start + a.tokens_per_sequence;
            const int accepted =
                a.num_accepted_tokens ? a.num_accepted_tokens[b] : 1;
            if (slot == a.pad_slot_id)
              return;
            const int count = end - start;
            if (count == 0)
              return;
            const int rewind = accepted > 1 ? accepted - 1 : 0;
            auto width_dispatch = [&](auto f) {
              if constexpr (UniformWidth) {
                f(Int<HeadWidth>{});
              } else {
                if (hd == 32)
                  f(Int<32>{});
                if constexpr (HeadWidth >= 64) {
                  if (hd == 64)
                    f(Int<64>{});
                }
                if constexpr (HeadWidth >= 128) {
                  if (hd == 128)
                    f(Int<128>{});
                }
                if constexpr (HeadWidth == 256) {
                  if (hd == 256)
                    f(Int<256>{});
                }
              }
            };
            T *output = Split ? (isq ? a.q : isk ? a.k : a.v) : a.y;
            const int out_dim = Split ? (isq ? qs : isk ? ks : vs) : dim;
            const int out_col = Split ? local_head * hd : offset;
            const bool rows_ok =
                start >= 0 && end >= start && end <= a.total_tokens;
            // A slot outside the pool writes zero output rows and no state.
            if (rows_ok && (slot < 0 || slot >= a.pool_slots)) {
              T zero[C] = {};
              for (int token = 0; token < count; ++token)
                width_dispatch([&](auto w) {
                  rows<T, 1, decltype(w)::value, true>(
                      output, a.total_tokens, out_dim, out_dim, start + token,
                      out_col, lane, zero);
                });
              return;
            }
            // Validate device metadata before accessing input or state.
            if (!rows_ok || slot < 0 || slot >= a.pool_slots || accepted < 1 ||
                rewind > a.state_columns - Taps ||
                count > a.state_columns - Taps + 1) {
              if (head == 0 && lane == 0)
                printf("causal_conv1d_mtp: invalid metadata for sequence %d: "
                       "start=%d end=%d "
                       "total_tokens=%d slot=%d pool_slots=%d accepted=%d "
                       "rewind=%d "
                       "count=%d state_columns=%d taps=%d\n",
                       b, start, end, a.total_tokens, slot, a.pool_slots,
                       accepted, rewind, count, a.state_columns, Taps);
              return;
            }
            TS *state = a.state + int64_t(slot) * a.stride_slot;
            // Overlap first-pass x load with history/weight/bias loads when it
            // stays within the GRF budget (FP32 state at HeadWidth>=128,
            // Rows>=4 is near the 256-GRF ceiling).
            constexpr bool kOverlapFirstX =
                !(sizeof(TS) > 2 && HeadWidth >= 128 && Rows >= 4);
            TS old[Kept * C] = {};
            T weights[W * C] = {}, window[W * C] = {}, bias[C] = {};
            T first_x[kOverlapFirstX ? Rows * C : 1] = {};
            auto load_head = [&](auto width) {
              constexpr int H = decltype(width)::value;
              constexpr int HC = H / 16;
              TS history[Taps * HC];
              T wt[W * HC], bv[HC] = {};
              T xv[kOverlapFirstX ? Rows * HC : 1];
              load_rows<TS, Taps, H, cute::XeLoadCachePolicy::kST_CA_UC>(
                  state, a.state_columns, dim, int(a.stride_tap), rewind,
                  offset, lane, history);
              load_rows<T, W, H>(a.weight_tap_major, W, dim, dim, 0, offset,
                                 lane, wt);
              if (a.bias)
                load_rows<T, 1, H>(a.bias, 1, dim, dim, 0, offset, lane, bv);
              if constexpr (kOverlapFirstX)
                load_rows<T, Rows, H, cute::XeLoadCachePolicy::kST_CA_UC>(
                    a.x, end, dim, dim, start, offset, lane, xv);
              for_each(make_seq<Taps>{}, [&](auto r) {
                for_each(make_seq<HC>{}, [&](auto c) {
                  if constexpr (int(r) > 0)
                    old[(int(r) - 1) * C + int(c)] =
                        history[int(r) * HC + int(c)];
                  window[int(r) * C + int(c)] =
                      T(history[int(r) * HC + int(c)]);
                });
              });
              for_each(make_seq<W>{}, [&](auto r) {
                for_each(make_seq<HC>{}, [&](auto c) {
                  weights[int(r) * C + int(c)] = wt[int(r) * HC + int(c)];
                });
              });
              for_each(make_seq<HC>{},
                       [&](auto c) { bias[int(c)] = bv[int(c)]; });
              if constexpr (kOverlapFirstX) {
                for_each(make_seq<Rows>{}, [&](auto r) {
                  for_each(make_seq<HC>{}, [&](auto c) {
                    first_x[int(r) * C + int(c)] = xv[int(r) * HC + int(c)];
                  });
                });
              }
            };
            width_dispatch(load_head);
            // The new state is old rows 1.. then this sequence's raw x rows.
            const int state_rows = Taps - 1 + count;
            for (int first = 0; first < count; first += Rows) {
              // Window rows, then this pass's x rows (zero past `end`).
              T seq[(Taps + Rows) * C] = {};
              for_each(make_seq<Taps * C>{},
                       [&](auto i) { seq[int(i)] = window[int(i)]; });
              if (kOverlapFirstX && first == 0) {
                if constexpr (kOverlapFirstX) {
                  for_each(make_seq<Rows * C>{}, [&](auto i) {
                    seq[Taps * C + int(i)] = first_x[int(i)];
                  });
                }
              } else {
                width_dispatch([&](auto w) {
                  constexpr int H = decltype(w)::value, HC = H / 16;
                  T xv[Rows * HC];
                  load_rows<T, Rows, H, cute::XeLoadCachePolicy::kST_CA_UC>(
                      a.x, end, dim, dim, start + first, offset, lane, xv);
                  for_each(make_seq<Rows>{}, [&](auto r) {
                    for_each(make_seq<HC>{}, [&](auto c) {
                      seq[(Taps + int(r)) * C + int(c)] =
                          xv[int(r) * HC + int(c)];
                    });
                  });
                });
              }
              // Emit state store ahead of conv+SiLU so the store overlaps with
              // math; input, state, and output storage are disjoint.
              width_dispatch([&](auto w) {
                constexpr int H = decltype(w)::value, HC = H / 16;
                auto raw_x = [&](auto r, auto c) {
                  return TS(float(seq[(Taps + int(r)) * C + int(c)]));
                };
                if (first == 0) {
                  TS sv[(Taps - 1 + Rows) * HC];
                  for_each(make_seq<Taps - 1>{}, [&](auto r) {
                    for_each(make_seq<HC>{}, [&](auto c) {
                      sv[int(r) * HC + int(c)] = old[int(r) * C + int(c)];
                    });
                  });
                  for_each(make_seq<Rows>{}, [&](auto r) {
                    for_each(make_seq<HC>{}, [&](auto c) {
                      sv[(Taps - 1 + int(r)) * HC + int(c)] = raw_x(r, c);
                    });
                  });
                  store_rows<TS, Taps - 1 + Rows, H,
                             cute::XeStoreCachePolicy::kUC_WB_UC>(
                      state, state_rows, dim, int(a.stride_tap), 0, offset,
                      lane, sv);
                } else {
                  TS sv[Rows * HC];
                  for_each(make_seq<Rows>{}, [&](auto r) {
                    for_each(make_seq<HC>{}, [&](auto c) {
                      sv[int(r) * HC + int(c)] = raw_x(r, c);
                    });
                  });
                  store_rows<TS, Rows, H, cute::XeStoreCachePolicy::kUC_WB_UC>(
                      state, state_rows, dim, int(a.stride_tap),
                      Taps - 1 + first, offset, lane, sv);
                }
              });
              float result[Rows * C];
              cute::Xe_Conv1D_Dw<T, float, W, Rows, C>::conv1d_dw(seq, weights,
                                                                  result);
              T out[Rows * C];
              for_each(make_seq<Rows>{}, [&](auto r) {
                float *res = result + int(r) * C;
                float sum = 0;
                for_each(make_seq<C>{}, [&](auto c) {
                  res[int(c)] += float(bias[int(c)]);
                  if (a.silu)
                    res[int(c)] =
                        deepklox::causal_conv1d::detail::silu(res[int(c)]);
                  if constexpr (Norm)
                    if (int(c) * 16 + lane < hd)
                      sum += res[int(c)] * res[int(c)];
                });
                float scale = 1;
                if constexpr (Norm) {
                  if (isq || isk)
                    scale = sycl::rsqrt(
                        sycl::reduce_over_group(item.get_sub_group(), sum,
                                                sycl::plus<float>()) +
                        a.l2norm_eps);
                }
                for_each(make_seq<C>{}, [&](auto c) {
                  out[int(r) * C + int(c)] = T(res[int(c)] * scale);
                });
              });
              width_dispatch([&](auto w) {
                constexpr int H = decltype(w)::value, HC = H / 16;
                T ov[Rows * HC];
                for_each(make_seq<Rows * HC>{}, [&](auto i) {
                  ov[int(i)] = out[int(i) / HC * C + int(i) % HC];
                });
                store_rows<T, Rows, H, cute::XeStoreCachePolicy::kUC_WB_UC>(
                    output, end, out_dim, out_dim, start + first, out_col, lane,
                    ov);
              });
              for_each(make_seq<Taps * C>{}, [&](auto i) {
                window[int(i)] = seq[Rows * C + int(i)];
              });
            }
          }});
}

} // namespace mtp_detail

template <class T, class TS>
inline cutlass::Status causal_conv1d_mtp_launch(sycl::queue &queue,
                                                GDNConvMTPArguments<T, TS> a) {
  using namespace deepklox::causal_conv1d;
  namespace cc_detail = deepklox::causal_conv1d::detail;
  static_assert(sizeof(T) == 2 && kStateTypeSupported<T, TS>);
  // Empty batches need no input/output storage or state updates.
  if (a.batch_size == 0 || (a.total_tokens == 0 && a.query_start_loc))
    return cutlass::Status::kSuccess;
  auto head_ok = [](int d) {
    return d == 32 || d == 64 || d == 128 || d == 256;
  };
  const int64_t dim64 = int64_t(a.num_q_heads) * a.head_q_dim +
                        int64_t(a.num_k_heads) * a.head_k_dim +
                        int64_t(a.num_v_heads) * a.head_v_dim;
  const int64_t max_bytes = cc_detail::kBlock2DMax;
  if (a.batch_size < 0 || a.total_tokens < 0 || a.width < 2 || a.width > 8 ||
      a.num_q_heads <= 0 || a.num_q_heads != a.num_k_heads ||
      a.num_v_heads <= 0 || a.num_v_heads % a.num_k_heads ||
      a.head_q_dim != a.head_k_dim || !head_ok(a.head_q_dim) ||
      !head_ok(a.head_v_dim) || dim64 * sizeof(TS) > max_bytes ||
      a.total_tokens > max_bytes || a.state_columns < a.width - 1 ||
      a.state_columns > max_bytes ||
      (a.pool_slots < a.batch_size && !a.state_indices) ||
      a.stride_tap < dim64 || a.stride_tap * sizeof(TS) > max_bytes ||
      a.stride_tap * sizeof(TS) % 16 || a.stride_slot * sizeof(TS) % 64 ||
      a.stride_slot < int64_t(a.state_columns) * a.stride_tap || !a.x ||
      !cc_detail::aligned64(a.x) || !a.state ||
      !cc_detail::aligned64(a.state) || !a.weight_tap_major ||
      !cc_detail::aligned64(a.weight_tap_major) ||
      (a.bias && !cc_detail::aligned64(a.bias)) ||
      (a.apply_l2norm && (!(a.l2norm_eps > 0) || !std::isfinite(a.l2norm_eps))))
    return cutlass::Status::kErrorInvalidProblem;
  if (a.apply_qkv_split) {
    if (!a.q || !a.k || !a.v || !cc_detail::aligned64(a.q) ||
        !cc_detail::aligned64(a.k) || !cc_detail::aligned64(a.v))
      return cutlass::Status::kErrorInvalidProblem;
  } else if (!a.y || !cc_detail::aligned64(a.y))
    return cutlass::Status::kErrorInvalidProblem;
  if (!a.query_start_loc &&
      (a.tokens_per_sequence < 1 ||
       int64_t(a.batch_size) * a.tokens_per_sequence != a.total_tokens ||
       a.tokens_per_sequence > a.state_columns - a.width + 2))
    return cutlass::Status::kErrorInvalidProblem;
  if (!a.num_accepted_tokens &&
      (a.query_start_loc || a.tokens_per_sequence != 1))
    return cutlass::Status::kErrorInvalidProblem;
  if (a.batch_size == 0)
    return cutlass::Status::kSuccess;
  // The most tokens a sequence can carry; longer ones take several passes.
  // Packed lengths live on the device, so packed input takes the state width
  // as its bound and counts as long in the occupancy gate below whenever the
  // state holds more than four new tokens, however short the sequences are.
  const int most =
      a.query_start_loc ? a.state_columns - a.width + 2 : a.tokens_per_sequence;
  return cc_detail::dispatch_width(a.width, [&](auto w) {
    constexpr int W = decltype(w)::value;
    auto head = [&](auto hw) {
      constexpr int H = decltype(hw)::value;
      auto flags = [&](auto split, auto norm) {
        constexpr bool S = decltype(split)::value, N = decltype(norm)::value;
        auto uniform = [&](auto flag) {
          constexpr bool U = decltype(flag)::value;
          if constexpr (mtp_detail::kOccupancyFits<TS, W, H>) {
            const int64_t heads =
                U ? dim64 / H
                  : int64_t(a.num_q_heads) + a.num_k_heads + a.num_v_heads;
            const int64_t subgroups = a.batch_size * heads;
            if (most > 1 &&
                subgroups > mtp_detail::kOccupancyMaxShortSubgroups &&
                (most <= 4 ||
                 subgroups < mtp_detail::kOccupancyMaxLongSubgroups)) {
              if (most == 2)
                return mtp_detail::launch<T, TS, W, H, S, N, 2, U,
                                          mtp_detail::kOccupancySubgroups>(
                    queue, a);
              return mtp_detail::launch<T, TS, W, H, S, N, 4, U,
                                        mtp_detail::kOccupancySubgroups>(queue,
                                                                         a);
            }
            if (most == 2)
              return mtp_detail::launch<T, TS, W, H, S, N, 2, U>(queue, a);
          }
          if constexpr (mtp_detail::kRowsFit<W, H, 8>)
            if (most > 4)
              return mtp_detail::launch<T, TS, W, H, S, N, 8, U>(queue, a);
          if constexpr (mtp_detail::kRowsFit<W, H, 4>) {
            if (!a.query_start_loc && most == 2)
              return mtp_detail::launch<T, TS, W, H, S, N, 2, U>(queue, a);
            if (most > 1)
              return mtp_detail::launch<T, TS, W, H, S, N, 4, U>(queue, a);
          }
          mtp_detail::launch<T, TS, W, H, S, N, 1, U>(queue, a);
        };
        if constexpr (H == 64 && !N) {
          if (a.head_q_dim >= H && a.head_v_dim >= H)
            uniform(std::true_type{});
          else
            uniform(std::false_type{});
        } else
          uniform(std::false_type{});
      };
      if (a.apply_qkv_split) {
        if (a.apply_l2norm)
          flags(std::true_type{}, std::true_type{});
        else
          flags(std::true_type{}, std::false_type{});
      } else {
        if (a.apply_l2norm)
          flags(std::false_type{}, std::true_type{});
        else
          flags(std::false_type{}, std::false_type{});
      }
    };
    const int largest = std::max(a.head_q_dim, a.head_v_dim);
    if (!a.apply_l2norm && largest == 128 &&
        std::min(a.head_q_dim, a.head_v_dim) >= 64)
      head(cute::Int<64>{});
    else if (largest == 32)
      head(cute::Int<32>{});
    else if (largest == 64)
      head(cute::Int<64>{});
    else if (largest == 128)
      head(cute::Int<128>{});
    else
      head(cute::Int<256>{});
  });
}

} // namespace deepklox::gdn

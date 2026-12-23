/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <type_traits>
#include <sycl/sycl.hpp>
#include <cute/tensor.hpp>
#include <cute/tensor_sg.hpp>
#include <cute/convolution/conv1d.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include "sycl_launch.h"
#include "causal_conv1d/kernels/causal_conv1d.hpp"
#include <algorithm>
#include <cstdint>
#include "register_policy.h"

/*
  The per-block device code shared by every tiled causal conv1d prefill:
         the standalone causal_conv1d_fwd and GDN's stage 0.

  A caller owns the grid, the tile -> sequence mapping, the surfaces and the
  store. Per 32-channel block it calls, in order:

    for_each_block_round  the strided sub-group walk, BlkInFlight blocks issued
                          before any is consumed
    load_conv_block       the block's x window, weights, bias and state loads
    convolve_block        first-tile halo, conv1d_dw, bias and activation, in
                          fp32, in logical (row, channel slot) order

  and per block of a decode step, on fragments the caller has loaded:

    roll_window           win = [state taps, x], and the rolled state win[1..]
    convolve_window       conv1d_dw over win, bias and activation, logical order

  so a caller's channel map (which x / weight / y column a block uses) and its
  epilogue (what is stored, and when) stay its own, and the code between them
  is one definition. The [dim, W] -> tap-major weight prep both callers submit
  is here too, and so are the host helpers every conv1d launcher shares (GDN's
  prefill, decode and MTP launchers included): kernel properties, the block2D
  limits and the runtime -> compile-time width dispatch.
*/

namespace deepklox::causal_conv1d::detail {

constexpr int kSubGroupSize = 16;

/// Channels one lane holds per block: d32 over bf16 carries 2.
constexpr int kChanPerLane = kChanPerBlock / kSubGroupSize;

/// silu(x) = x * sigmoid(x); swish at beta == 1 is the same function.
CUTE_DEVICE float silu(float x) { return x / (1.0f + sycl::native::exp(-x)); }

/// Channel step between adjacent lanes of a block2D fragment, read off the TV
/// layout's lane mode. With a single lane mode (one stride), the layout is
/// `lane * stride + f(value)`, so every value of every row has lane t on channel
/// `lane 0's + t * step`, and two evaluations give `step` exactly; a split lane
/// mode, or one that moves rows, gives 0. The float-state tiles need step 1.
template <class TVLayout>
CUTE_HOST_DEVICE constexpr int lane_channel_step() {
  if constexpr (decltype(cute::rank<0>(TVLayout{}))::value != 1) {
    return 0;
  } else {
    auto tv = cute::group<1, decltype(cute::rank(TVLayout{}))::value>(TVLayout{});
    auto c0 = tv(0, cute::C<0>{});
    auto c1 = tv(1, cute::C<0>{});
    if (int(cute::get<0>(c1)) != int(cute::get<0>(c0))) return 0;
    return int(cute::get<1>(c1)) - int(cute::get<1>(c0));
  }
}

/// A float state block (kTaps rows x 32 channels) as two 16-channel block2D
/// tiles. Activation fragments put lane l on channels l and l + 16, so tile h
/// holds that lane's taps for channel l + 16 h.
template <int kTaps>
struct FloatStateTiles {
  template <class Ptr>
  CUTE_DEVICE static auto make(Ptr ptr, int dim, int stride_tap) {
    using namespace cute;
    return make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(Int<kTaps>{}, dim),
                                                       make_stride(stride_tap, _1{})));
  }
  template <class Tensor>
  CUTE_DEVICE static auto tile(Tensor const& m, int blk, int h) {
    using namespace cute;
    return local_tile(make_identity_tensor(m.shape()), Shape<Int<kTaps>, _16>{},
                      make_coord(_0{}, blk * 2 + h));
  }
};

/// Row map of a float state tile fragment: v_of[r] is the value holding tap r.
/// Coordinates go through as_arithmetic_tuple because a one-row tile's
/// coordinate collapses to a single basis.
template <class TVLayout, int Rows>
struct FloatTileRows {
  int v_of[Rows];
  bool ok = true;
  CUTE_HOST_DEVICE constexpr FloatTileRows() : v_of{} {
    auto tv = cute::group<1, decltype(cute::rank(TVLayout{}))::value>(TVLayout{});
    bool seen[Rows] = {};
    for (int v = 0; v < Rows; ++v) {
      auto c = cute::as_arithmetic_tuple(tv(0, cute::C<0>{} + v));
      int r = 0;
      if constexpr (cute::is_tuple<decltype(c)>::value) r = int(cute::get<0>(c));
      if (r < 0 || r >= Rows || seen[r]) { ok = false; continue; }
      seen[r] = true;
      v_of[r] = v;
    }
  }
};

/// A channel block's frags carry a float state's tiles: (x, w, bias, state,
/// float tiles), as the forward kernel's load_block returns them on a first tile
/// with float history; otherwise (x, w, bias, state).
template <class Frags>
constexpr bool has_float_state_tiles = cute::tuple_size<cute::remove_cvref_t<Frags>>::value == 5;

/// Old tap `Tap` of float state tile `H` from a first tile's frags (the fifth
/// element). A function template, so it is instantiated only where it is used.
template <int kTaps, int H, int Tap, class Frags>
CUTE_DEVICE float float_state_tap(Frags& frags) {
  auto& ft = cute::get<4>(frags);
  using FTV = decltype(cute::get<0>(ft).tv_layout());
  constexpr FloatTileRows<FTV, kTaps> fmap{};
  static_assert(fmap.ok, "float state tile must hold one value per tap");
  return cute::get<H>(ft)(cute::C<fmap.v_of[Tap]>{});
}

/// True when slot s of an activation fragment maps to float tile col_at(s) / 16.
template <class Map>
CUTE_HOST_DEVICE constexpr bool float_tiles_fit(Map const& m, int chan_per_lane) {
  for (int s = 0; s < chan_per_lane; ++s)
    if (m.col_at(s) % 16 != 0 || m.col_at(s) / 16 >= 2) return false;
  return true;
}

/// make_tuple(f(Int<0>{}), ..., f(Int<N-1>{})), evaluated left to right -- the
/// order the in-flight round issues its loads.
template <class F, int... I>
CUTE_DEVICE auto issue_blocks(F&& f, cute::int_sequence<I...>) {
  return cute::tuple<decltype(f(cute::Int<I>{}))...>{f(cute::Int<I>{})...};
}

/// Strided sub-group walk over blocks [first, end), BlkInFlight per round: slot
/// i of round `base` is block base + i * sg_per_wg. Every slot's loads are
/// issued before any is consumed. load(blk) runs for every slot, including
/// slots past `end` (it must issue nothing there); process(blk, i, frags) runs
/// only for blocks below `end`, with i the slot as an Int.
template <int BlkInFlight, class Load, class Process>
CUTE_DEVICE void for_each_block_round(int first, int end, int sg_per_wg,
                                      Load&& load, Process&& process) {
  const int round_stride = BlkInFlight * sg_per_wg;
  for (int base = first; base < end; base += round_stride) {
    auto fr = issue_blocks([&](auto i) { return load(base + int(i) * sg_per_wg); },
                           cute::make_seq<BlkInFlight>{});
    cute::for_each(cute::make_seq<BlkInFlight>{}, [&](auto i) {
      const int blk = base + int(i) * sg_per_wg;
      if (blk < end) process(blk, i, cute::get<int(i)>(fr));
    });
  }
}

/// One channel block's loads, issued with no use of the result. Each copy comes
/// with the block's coordinate tile. Nothing is loaded unless `issue`; bias and
/// state additionally need `load_bias` / `load_state`. Returns the fragments
/// (x, w, bias, state) by value: they are register arrays with static layouts,
/// so every block's tuple has the same type.
template <class CopyX, class GX, class CopyW, class GW, class CopyB, class GB,
          class CopyS, class GS>
CUTE_DEVICE auto load_conv_block(int lane,
                                 CopyX const& copy_x, GX const& gX,
                                 CopyW const& copy_w, GW const& gW,
                                 CopyB const& copy_b, GB const& gB,
                                 CopyS const& copy_s, GS const& gS,
                                 bool issue, bool load_bias, bool load_state) {
  auto thr_x = copy_x.get_slice(lane);
  auto thr_w = copy_w.get_slice(lane);
  auto thr_b = copy_b.get_slice(lane);
  auto thr_s = copy_s.get_slice(lane);
  auto tXrX = thr_x.partition_sg_fragment_D(gX);
  auto tWrW = thr_w.partition_sg_fragment_D(gW);
  auto tBrB = thr_b.partition_sg_fragment_D(gB);
  auto tSrS = thr_s.partition_sg_fragment_D(gS);
  if (issue) {
    copy(copy_x, thr_x.partition_S(gX), tXrX);
    copy(copy_w, thr_w.partition_S(gW), tWrW);
    if (load_bias) copy(copy_b, thr_b.partition_S(gB), tBrB);
    if (load_state) copy(copy_s, thr_s.partition_S(gS), tSrS);
  }
  return cute::make_tuple(tXrX, tWrW, tBrB, tSrS);
}

/// The surface a state tile's block2D descriptor is built on. A state of the
/// activation type reads its slot; a float state never loads through this
/// descriptor (its taps come from load_float_state_tiles), so it is built on a
/// valid T surface, `fallback` (the tap-major weights), that only shapes the
/// fragment. `use_slot` is false where the caller has no state at all.
template <int kTaps, bool StateIsT, class TS, class T>
CUTE_DEVICE auto state_tile_surface(bool use_slot, TS const* state_slot, int stride_tap,
                                    T const* fallback, int dim) {
  using namespace cute;
  T const* base = fallback;
  int pitch = dim;
  if constexpr (StateIsT) {
    if (use_slot) { base = state_slot; pitch = stride_tap; }
  }
  return make_tensor(make_gmem_ptr(base),
                     make_layout(make_shape(Int<kTaps>{}, dim), make_stride(pitch, _1{})));
}

/// Runs `walk(fstate)` once, with the float state's tiles in flight only where
/// a float state is read: `fstate` is a bool_constant, true for the tiles, and
/// a T state never takes it. `use_state` must be uniform over the walk's
/// threads (a work-group in stage 0, a sub-group in the launch-1 prologue), as
/// the loads it selects are block2D messages.
template <bool StateIsT, class Walk>
CUTE_DEVICE void walk_with_state_tiles(bool use_state, Walk&& walk) {
  if constexpr (!StateIsT) {
    if (use_state) { walk(std::true_type{}); return; }
  }
  walk(std::false_type{});
}

/// A float state's taps for one 32-channel block: the two FloatStateTiles
/// fragments, appended to load_conv_block()'s tuple as the fifth element
/// convolve_block reads. Issued with no use of the result, like the other
/// loads, and only when `issue`. `state_slot` is the slot's tap 0 and `blk`
/// the block's index in the state's channel axis. Only a float pool is ever
/// loaded through it; TS is deduced because a caller's generic load lambda
/// resolves this call for its T pool too (the return type is deduced from the
/// body), on a branch that lambda never takes.
template <int kTaps, class TS, class Frags>
CUTE_DEVICE auto load_float_state_tiles(int lane, TS const* state_slot, int dim,
                                        int stride_tap, int blk, bool issue,
                                        Frags const& frags) {
  using namespace cute;
  using FT = FloatStateTiles<kTaps>;
  auto mF = FT::make(state_slot, dim, stride_tap);
  auto copy_f = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mF);
  auto thr_f = copy_f.get_slice(lane);
  auto g0 = FT::tile(mF, blk, 0);
  auto g1 = FT::tile(mF, blk, 1);
  auto f0 = thr_f.partition_sg_fragment_D(g0);
  auto f1 = thr_f.partition_sg_fragment_D(g1);
  if (issue) {
    copy(copy_f, thr_f.partition_S(g0), f0);
    copy(copy_f, thr_f.partition_S(g1), f1);
  }
  return cute::make_tuple(get<0>(frags), get<1>(frags), get<2>(frags), get<3>(frags),
                          cute::make_tuple(f0, f1));
}

/// One channel block: first-tile halo, convolution, bias and activation, into
/// `vals[r * kChanPerLane + s]` for row r and channel slot s of a Tok x 32
/// destination fragment with layout `dst_tv`. Logical order, not the fragment's
/// value order, so an epilogue can square or scale it without knowing the
/// fragment's permutation; Conv1dFragmentMap<DstTV, ...>::v_of maps it back.
/// Bias and activation run in fp32, so a store that converts vals to the
/// activation type rounds once, which is the host oracle's order.
///
/// `frags` is load_conv_block()'s tuple, or that tuple plus a fifth element,
/// the two FloatStateTiles fragments of a float state. StateInTile says the
/// fourth element holds the state (zeroed here unless `use_state`); otherwise
/// the halo comes from the float tiles when present, else zeros.
template <class T, int Tok, int Width, bool StateInTile, class Frags, class DstTV>
CUTE_DEVICE void convolve_block(Frags& frags, DstTV const& dst_tv, bool first_tile,
                                bool use_state, bool has_bias, bool act,
                                float (&vals)[Tok * kChanPerLane]) {
  using namespace cute;

  constexpr int kTok  = Tok;
  constexpr int kRows = kTok + Width - 1;   // halo'd source window
  constexpr int kTaps = Width - 1;
  constexpr int kCPL  = kChanPerLane;
  constexpr int kNumDstV = kTok * kCPL;

  auto& tXrX = get<0>(frags);
  auto& tWrW = get<1>(frags);
  auto& tBrB = get<2>(frags);
  auto& tSrS = get<3>(frags);

  using SrcTV   = decltype(tXrX.tv_layout());
  using BiasTV  = decltype(tBrB.tv_layout());
  using StateTV = decltype(tSrS.tv_layout());
  constexpr int kNumSrcV   = cosize_v<typename remove_cvref_t<decltype(tXrX)>::layout_type>;
  constexpr int kNumStateV = cosize_v<typename remove_cvref_t<decltype(tSrS)>::layout_type>;
  static_assert(kNumSrcV == kRows * kCPL, "src and dst disagree on channels per lane");
  static_assert(kNumStateV == kTaps * kCPL, "state and dst disagree on channels per lane");

  /* Four fragments with four row counts, so four value-index maps. The state
   * fragment must not be indexed through the source fragment's map: it has
   * kTaps rows where src has kRows, so the same (row, slot) pair is a different
   * value index in each. */
  constexpr ::cute::detail::Conv1dFragmentMap<DstTV,   kNumDstV,   kTok,  kCPL> dmap{};
  constexpr ::cute::detail::Conv1dFragmentMap<SrcTV,   kNumSrcV,   kRows, kCPL> smap{};
  constexpr ::cute::detail::Conv1dFragmentMap<BiasTV,  kCPL,       1,     kCPL> bmap{};
  constexpr ::cute::detail::Conv1dFragmentMap<StateTV, kNumStateV, kTaps, kCPL> stmap{};
  static_assert(stmap.rows_agree(), "state rows must present the same channels per row");
  static_assert(::cute::detail::conv1d_slots_agree(dmap, bmap, kCPL),
    "the bias tile's lane->channel map must match dst's, or the bias would be "
    "added to the wrong channel");
  static_assert(::cute::detail::conv1d_slots_agree(smap, stmap, kCPL),
    "the state tile's lane->channel map must match the source window's, or the "
    "halo rows would carry another channel's history");

  /* ---- first-tile halo ----
   * The load put local_pos j in row j; row r must hold local_pos r - kTaps.
   * Slide from the top row down so no source is overwritten before it is
   * read, then fill the bottom kTaps rows from the state (or zeros). Rows
   * kTok..kRows-1 of the load are discarded. */
  if (first_tile) {
    for_each(make_seq<kTok>{}, [&](auto i) {
      constexpr int r = kRows - 1 - int(i);
      for_each(make_seq<kCPL>{}, [&](auto s) {
        tXrX(C<smap.v_of[r * kCPL + int(s)]>{}) =
            tXrX(C<smap.v_of[(r - kTaps) * kCPL + int(s)]>{});
      });
    });
    // State tap j holds local_pos j - kTaps: the same index as window row j.
    if constexpr (StateInTile) {
      if (!use_state) {
        for_each(make_seq<kNumStateV>{}, [&](auto j) { tSrS(C<int(j)>{}) = T(0.0f); });
      }
      for_each(make_seq<kTaps>{}, [&](auto r) {
        for_each(make_seq<kCPL>{}, [&](auto s) {
          tXrX(C<smap.v_of[int(r) * kCPL + int(s)]>{}) =
              tSrS(C<stmap.v_of[int(r) * kCPL + int(s)]>{});
        });
      });
    } else if constexpr (has_float_state_tiles<Frags>) {
      static_assert(smap.rows_agree() && lane_channel_step<SrcTV>() == 1 &&
                    float_tiles_fit(smap, kCPL),
        "float state tiles assume lane l holds channels l and l + 16");
      for_each(make_seq<kTaps>{}, [&](auto r) {
        for_each(make_seq<kCPL>{}, [&](auto s) {
          constexpr int h = smap.col_at(int(s)) / 16;
          tXrX(C<smap.v_of[int(r) * kCPL + int(s)]>{}) =
              static_cast<T>(float_state_tap<kTaps, h, int(r)>(frags));
        });
      });
    } else {
      for_each(make_seq<kTaps * kCPL>{}, [&](auto j) { tXrX(C<smap.v_of[int(j)]>{}) = T(0.0f); });
    }
  }

  /* ---- convolution into an fp32 fragment sharing the destination layout ---- */
  float acc[kNumDstV];
  auto acc_frag = make_tensor(make_rmem_ptr(acc), make_layout(Shape<Int<kNumDstV>>{}));
  auto acc_sg = make_subgroup_tensor(acc_frag, dst_tv);
  conv1d_dw(tXrX, tWrW, acc_sg);

  float bias_v[kCPL] = {};
  if (has_bias) {
    for_each(make_seq<kCPL>{}, [&](auto s) {
      bias_v[int(s)] = static_cast<float>(tBrB(C<bmap.v_of[int(s)]>{}));
    });
  }
  for_each(make_seq<kTok>{}, [&](auto r) {
    for_each(make_seq<kCPL>{}, [&](auto s) {
      constexpr int vv = dmap.v_of[int(r) * kCPL + int(s)];
      vals[int(r) * kCPL + int(s)] = acc[vv] + bias_v[int(s)];
    });
  });
  /* One uniform branch around the whole tile; a per-value test lowers to a
   * branch ladder. */
  if (act) {
    for_each(make_seq<kNumDstV>{}, [&](auto j) { vals[int(j)] = silu(vals[int(j)]); });
  }
}

/// A state element from an activation value.
template <class TState, class T>
CUTE_HOST_DEVICE TState to_state(T v) {
  if constexpr (std::is_same_v<TState, T>) return v;
  else return static_cast<TState>(static_cast<float>(v));
}

/// Rolls one channel of a sequence's conv-state slot forward past the
/// sequence: new tap j is the input at local_pos seq_len - kTaps + j, read from
/// column `x_col` (rows `x_row_elems` apart, the sequence starting at row
/// `seq_start`). When that position is negative (a sequence shorter than
/// kTaps) it is OLD tap seq_len + j, strictly above j, or zero without history;
/// so every tap is read before any is written. `st` is the slot's tap 0 for
/// this channel, taps `stride_tap` apart.
template <int kTaps, class TS, class T>
CUTE_DEVICE void commit_channel_state(TS* st, int stride_tap, T const* x_col, int x_row_elems,
                                      int seq_start, int seq_len, bool has_init) {
  TS next[kTaps];
  CUTE_UNROLL
  for (int j = 0; j < kTaps; ++j) {
    const int pos = seq_len - kTaps + j;
    if (pos >= 0) {
      next[j] = to_state<TS>(x_col[static_cast<size_t>(seq_start + pos) * x_row_elems]);
    } else if (has_init) {
      next[j] = st[static_cast<size_t>(seq_len + j) * stride_tap];
    } else {
      next[j] = TS(0.0f);
    }
  }
  CUTE_UNROLL
  for (int j = 0; j < kTaps; ++j) {
    st[static_cast<size_t>(j) * stride_tap] = next[j];
  }
}

/// Decode step, one block: fills `win` (the weights' W x 32 layout) with
/// [state tap 0 .. tap W-2, x] oldest first, and `roll` (the state tile's
/// layout) with win[1 .. W-1], the state after this token.
template <int Width, class Win, class State, class X, class Roll>
CUTE_DEVICE void roll_window(Win& win, State const& tSrS, X const& tXrX, Roll& roll) {
  using namespace cute;
  constexpr int kW    = Width;
  constexpr int kTaps = kW - 1;
  constexpr int kCPL  = kChanPerLane;

  using WinTV   = decltype(win.tv_layout());
  using XTV     = decltype(tXrX.tv_layout());
  using StateTV = decltype(tSrS.tv_layout());
  using RollTV  = decltype(roll.tv_layout());
  constexpr int kNumWinV   = cosize_v<typename remove_cvref_t<Win>::layout_type>;
  constexpr int kNumStateV = cosize_v<typename remove_cvref_t<State>::layout_type>;
  constexpr int kNumRollV  = cosize_v<typename remove_cvref_t<Roll>::layout_type>;
  static_assert(kNumWinV == kW * kCPL && kNumStateV == kTaps * kCPL &&
                kNumRollV == kTaps * kCPL,
                "window, state and roll fragments disagree on channels per lane");
  constexpr ::cute::detail::Conv1dFragmentMap<WinTV,   kNumWinV,   kW,    kCPL> wmap{};
  constexpr ::cute::detail::Conv1dFragmentMap<XTV,     kCPL,       1,     kCPL> xmap{};
  constexpr ::cute::detail::Conv1dFragmentMap<StateTV, kNumStateV, kTaps, kCPL> stmap{};
  constexpr ::cute::detail::Conv1dFragmentMap<RollTV,  kNumRollV,  kTaps, kCPL> rmap{};
  static_assert(stmap.rows_agree() && rmap.rows_agree(),
    "state rows must present the same channels per row");
  static_assert(::cute::detail::conv1d_slots_agree(wmap, stmap, kCPL) &&
                ::cute::detail::conv1d_slots_agree(wmap, xmap, kCPL) &&
                ::cute::detail::conv1d_slots_agree(wmap, rmap, kCPL),
    "window, state, sample and roll tiles must agree on each lane's channels");

  for_each(make_seq<kTaps>{}, [&](auto r) {
    for_each(make_seq<kCPL>{}, [&](auto s) {
      win(C<wmap.v_of[int(r) * kCPL + int(s)]>{}) = tSrS(C<stmap.v_of[int(r) * kCPL + int(s)]>{});
    });
  });
  for_each(make_seq<kCPL>{}, [&](auto s) {
    win(C<wmap.v_of[kTaps * kCPL + int(s)]>{}) = tXrX(C<xmap.v_of[int(s)]>{});
  });
  for_each(make_seq<kTaps>{}, [&](auto r) {
    for_each(make_seq<kCPL>{}, [&](auto s) {
      roll(C<rmap.v_of[int(r) * kCPL + int(s)]>{}) = win(C<wmap.v_of[(int(r) + 1) * kCPL + int(s)]>{});
    });
  });
}

/// Decode step, one block: conv1d_dw over the filled window, then bias and
/// activation in fp32, into vals[s] for channel slot s of a 1 x 32 destination
/// fragment with layout `dst_tv`. Same accumulation and rounding order as
/// convolve_block, so a token's output does not depend on which path ran it.
/// `load_bias()` runs inside the has_bias branch, just before tBrB is read, so a
/// caller that loads the bias per block shares that one branch.
template <class Win, class Wt, class Bias, class DstTV, class LoadBias>
CUTE_DEVICE void convolve_window(Win const& win, Wt const& tWrW, Bias const& tBrB,
                                 DstTV const& dst_tv, bool has_bias, bool act,
                                 float (&vals)[kChanPerLane], LoadBias&& load_bias) {
  using namespace cute;
  constexpr int kCPL = kChanPerLane;
  using BiasTV = decltype(tBrB.tv_layout());
  constexpr ::cute::detail::Conv1dFragmentMap<DstTV,  kCPL, 1, kCPL> dmap{};
  constexpr ::cute::detail::Conv1dFragmentMap<BiasTV, kCPL, 1, kCPL> bmap{};
  static_assert(::cute::detail::conv1d_slots_agree(dmap, bmap, kCPL),
    "the bias tile's lane->channel map must match dst's");

  float acc[kCPL];
  auto acc_frag = make_tensor(make_rmem_ptr(acc), make_layout(Shape<Int<kCPL>>{}));
  auto acc_sg = make_subgroup_tensor(acc_frag, dst_tv);
  conv1d_dw(win, tWrW, acc_sg);

  float bias_v[kCPL] = {};
  if (has_bias) {
    load_bias();
    for_each(make_seq<kCPL>{}, [&](auto s) {
      bias_v[int(s)] = static_cast<float>(tBrB(C<bmap.v_of[int(s)]>{}));
    });
  }
  for_each(make_seq<kCPL>{}, [&](auto s) {
    float v = acc[dmap.v_of[int(s)]] + bias_v[int(s)];
    if (act) v = silu(v);
    vals[int(s)] = v;
  });
}

/* ---------------------------------------------------------------------------
 * Weight prep: [dim, W] (Tin) -> [W, dim] (T). One item per (tap, channel).
 * ------------------------------------------------------------------------- */
template <class Tin, class T>
CUTE_DEVICE void causal_conv1d_prep_weights_kernel(sycl::nd_item<2> const& item,
                                                   ConvWeightPrepArguments<Tin, T> const& p) {
  const int tap  = static_cast<int>(item.get_global_id(0));
  const int chan = static_cast<int>(item.get_global_id(1));
  if (tap >= p.width || chan >= p.dim) return;
  const Tin w = p.weight[static_cast<size_t>(chan) * p.width + tap];
  T& dst = p.weight_tap_major[static_cast<size_t>(tap) * p.dim + chan];
  if constexpr (std::is_same_v<Tin, T>) dst = w;
  else dst = static_cast<T>(static_cast<float>(w));
}

/* ---------------------------------------------------------------------------
 * Launch helpers (host)
 * ------------------------------------------------------------------------- */

template <int Grf>
inline auto make_kernel_props() {
  namespace syclex = sycl::ext::oneapi::experimental;
  return syclex::properties{syclex::sub_group_size<kSubGroupSize>,
                            DEEPKLOX_GRF_PROP(Grf)};
}

/// A kernel body that carries its launch properties through get(properties_tag),
/// which the non-deprecated parallel_for reads.
template <class Props, class Fn>
struct KernelWithProps {
  Props props;
  Fn fn;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const { return props; }
  template <int D> void operator()(sycl::nd_item<D> item) const { fn(item); }
};
template <class Props, class Fn>
KernelWithProps(Props, Fn) -> KernelWithProps<Props, Fn>;

/// block2D surface limits: 24-bit width / height / pitch in bytes or rows.
constexpr int64_t kBlock2DMax = (int64_t(1) << 24) - 1;

inline bool aligned64(void const* p) {
  return reinterpret_cast<uintptr_t>(p) % 64 == 0;
}

/// Calls f(Int<W>{}) for the runtime width.
template <class F>
inline cutlass::Status dispatch_width(int width, F&& f) {
  switch (width) {
    case 2: f(cute::Int<2>{}); break;
    case 3: f(cute::Int<3>{}); break;
    case 4: f(cute::Int<4>{}); break;
    case 5: f(cute::Int<5>{}); break;
    case 6: f(cute::Int<6>{}); break;
    case 7: f(cute::Int<7>{}); break;
    case 8: f(cute::Int<8>{}); break;
    default: return cutlass::Status::kErrorInvalidProblem;
  }
  return cutlass::Status::kSuccess;
}

}  // namespace deepklox::causal_conv1d::detail

/*
  Device kernels for the standalone causal conv1d + SiLU.

    causal_conv1d_fwd_kernel           packed-varlen prefill, block2D + conv1d_dw,
                                       and the conv_state write-back
    causal_conv1d_update_kernel        single-token decode step, rolls state in place
    causal_conv1d_prep_weights_kernel  [dim, W] -> tap-major [W, dim]

  Packed varlen without chunk padding
  -----------------------------------
  A tile is kPosPerTile (8) output rows of one sequence. Sequence b owns the
  tiles starting at key(b) = query_start_loc[b] / 8 + b. key is monotone and
  key(b+1) - key(b) = floor(qsl[b+1]/8) - floor(qsl[b]/8) + 1 >= ceil(len_b/8),
  so every sequence gets enough tiles. Rows [qsl[batch], total_tokens) belong
  to no sequence; the tiles of a padding sequence b = batch_size, keyed the
  same way, write them as zeros. The grid is total_tokens / 8 + batch_size + 1
  tiles, the last one for that padding. A tile finds its sequence with a
  sub-group search over key(b) (find_tile_sequence: one round of loads when
  at most 16 sequences can own it), then exits if it lies past the sequence's
  end -- which also covers empty sequences.

  A sequence's last tile is usually partial. Its store is clipped by the output
  surface itself: the y surface is built with seq_end rows, so block2D drops
  the rows that would belong to the next sequence in hardware. Source rows past
  seq_end are read (they are real tokens of the next sequence, or zeros past
  total_tokens) but feed only clipped outputs.

  State write-back in the same launch
  -----------------------------------
  Only a sequence's first tile reads its conv_state slot, and each sub-group
  reads its own channel blocks of it. So that sub-group writes the new state for
  those blocks after its convolution has consumed the old one: the read has
  returned before the write is issued, and no other work-group touches the slot.
*/

namespace deepklox::causal_conv1d::detail {

/// Output rows per tile: the block2D store height limit. Also >= kMaxWidth - 1,
/// so only a sequence's first tile ever needs conv_state history.
constexpr int kPosPerTile = 8;
static_assert(kPosPerTile >= kMaxWidth - 1, "only the first tile may need state");

/// log2(kPosPerTile): tiles_of shifts by it.
constexpr int kPosPerTileShift = 3;
static_assert((1 << kPosPerTileShift) == kPosPerTile, "kPosPerTile is a power of two");

/// floor(v / kPosPerTile): an arithmetic shift, monotone in v for any int, so
/// the sequence lookup's keys stay ordered even for a negative offset.
CUTE_HOST_DEVICE constexpr int tiles_of(int v) { return v >> kPosPerTileShift; }

/// The forward variants, picked on the host from total_tokens and batch_size
/// (see causal_conv1d_fwd) and passed to the kernel as a uniform argument.
///   kShortTiles     fewer than kPosPerTile tokens per sequence on average: a
///                   tile with at most kShortTileRows valid rows computes only
///                   those (as 1, 2 or kShortTileRows rows).
///   kLongSequences  at least kLongSeqMinTiles tiles per sequence on average: a
///                   sequence's first tile, the only one that writes the state,
///                   runs its own copy of the block loop, and the other tiles a
///                   loop without the state write.
///   kDefault        neither: every tile runs one loop with the state write.
enum class FwdVariant { kDefault, kShortTiles, kLongSequences };

/// kShortTiles: a tile with at most this many valid rows computes only those;
/// a longer one computes all kPosPerTile.
constexpr int kShortTileRows = kPosPerTile / 2;

/// kLongSequences from this many tiles per sequence on average. The threshold
/// is the measured crossover on CRI: from it up the split is faster, below it
/// even or slower, since in a one-wave grid the first tiles fetch their copy
/// of the loop cold.
constexpr int kLongSeqMinTiles = 64;

/// Sub-groups per work-group, capped by the channel blocks available.
constexpr int kMaxSgPerWg = 8;

/// Channel blocks per sub-group on the default grid. Full tiles issue them
/// together; SmallGrf issues fewer at a time.
constexpr int kBlkInFlight = 4;

/// Up to kSmallGrfMaxWidth<TS>, kShortTiles runs in its own kernel (SmallGrf),
/// which issues fewer blocks per round, so fewer fragments are live at once
/// and it can run with kShortTilesGrfFor registers. ShortGrid instead owns
/// and issues just one block per sub-group. A wider window holds more registers
/// per block and spills more there: from one tap wider the small register file
/// is no longer a win on every short batch, so wider convs run kShortTiles in
/// the default kernel, with its register file and in-flight count.
constexpr int kShortTileBlkInFlight = 2;
constexpr int kShortGridMaxBatch = 16;
constexpr int kShortGridMaxBaseGroups = 256;
constexpr int kShortGridChannelsPerWg = kMaxSgPerWg * kChanPerBlock;
/// A float state adds two tiles per block in flight; from width 4 on they spill
/// in the small register file, so a float state stops one width earlier.
template <class TS>
constexpr int kSmallGrfMaxWidth = std::is_same_v<TS, float> ? 3 : 4;
static_assert(kBlkInFlight % kShortTileBlkInFlight == 0, "a work-group's blocks are whole rounds");

/* ---------------------------------------------------------------------------
 * Small helpers
 * ------------------------------------------------------------------------- */

/// Segment holding channel `chan` and the channel's column inside it. Nested
/// selects rather than a runtime-indexed array, so the list stays in registers.
template <class P>
CUTE_HOST_DEVICE Segment<P> find_segment(SegmentList<P> const& l, int chan, int& col) {
  Segment<P> s = l.seg[0];
  col = chan;
  if (l.count > 1 && col >= s.chan_count) {
    col -= s.chan_count;
    s = l.seg[1];
    if (l.count > 2 && col >= s.chan_count) {
      col -= s.chan_count;
      s = l.seg[2];
    }
  }
  return s;
}

/// find_segment, or segment 0 when the launch guarantees single-buffer x and y
/// (Segmented = false). That removes the lookup from every channel block.
template <bool Segmented, class P>
CUTE_HOST_DEVICE Segment<P> pick_segment(SegmentList<P> const& l, int chan, int& col) {
  if constexpr (Segmented) {
    return find_segment(l, chan, col);
  } else {
    col = chan;
    return l.seg[0];
  }
}

/// A tile's sequence and the per-sequence metadata it needs.
struct TileSequence {
  int b, seq_start, seq_end, slot;
  bool has_init;
};

/// Sequence b's initial-state flag; the sub-group must be converged. The
/// broadcast keeps the default from merging with the array load (private memory).
template <class Args>
CUTE_DEVICE bool initial_state_of(sycl::sub_group const& sg, Args const& p, int b) {
  bool init = sycl::group_broadcast(sg, int(p.has_initial_state_default)) != 0;
  if (p.has_initial_state != nullptr) init = p.has_initial_state[b];
  return init;
}

/// The sequence of `tile`: the largest b with key(b) = qsl[b] / kPosPerTile + b
/// <= tile. Every load is issued by all 16 lanes at once, so the sub-group must
/// be converged.
///
/// With qsl[batch] <= total_tokens, key(b) <= total_tokens / kPosPerTile + b,
/// so the answer lies in [tile - total_tokens / kPosPerTile, tile], clipped to
/// the batch. While that window is wider than a sub-group, each round tests 16
/// evenly spaced candidates in one load (keys are increasing, so the passing
/// lanes are a prefix) and narrows it 16-fold. The last round gives every
/// candidate a lane, which loads its qsl[b], qsl[b + 1], slot and initial-state
/// flag together; the winner's are then broadcast. The window is at most
/// min(total_tokens / kPosPerTile + 1, batch) wide, so below 16 * kPosPerTile
/// tokens, or with at most 16 sequences, the lookup is one round trip before
/// the data loads instead of log2(B) + 2.
///
/// The grid's padding tile, past the last sequence's key window, never calls
/// it.
///
/// A caller whose qsl[batch] exceeds total_tokens can leave no candidate
/// passing. Each round then keeps its first candidate, so the search stays
/// inside the window and the batch, and returns a b with key(b) > tile, which
/// the kernel skips.
///
/// With a qsl that is not non-decreasing the passing lanes need not be a
/// prefix, and the b returned need not be the tile's sequence. The search still
/// stays inside [0, batch) and returns b's own qsl[b], qsl[b + 1], slot and
/// flag; the kernel then checks b's bounds and the tile's rows against them.
template <class Args>
CUTE_DEVICE TileSequence find_tile_sequence(sycl::sub_group const& sg, int lane,
                                            Args const& p, int tile) {
  constexpr int kN = kSubGroupSize;
  int const* qsl = p.query_start_loc;
  auto key = [&](int b) { return tiles_of(qsl[b]) + b; };
  int lo = sycl::max(0, tile - tiles_of(p.total_tokens));
  int hi = sycl::min(tile, p.batch_size - 1);
  while (hi - lo >= kN) {
    const int step = (hi - lo + kN) / kN;  // ceil(len / kN): the lanes span [lo, hi]
    const int c = lo + lane * step;
    const int n = sycl::max(1, sycl::reduce_over_group(
                                   sg, (c <= hi && key(c) <= tile) ? 1 : 0, sycl::plus<int>()));
    hi = sycl::min(hi, lo + n * step - 1);
    lo += (n - 1) * step;
  }
  if (lo == hi) {  // one candidate (a single sequence): no sub-group exchange
    return {lo, qsl[lo], qsl[lo + 1], p.cache_indices ? p.cache_indices[lo] : lo,
            initial_state_of(sg, p, lo)};
  }
  const int c = lo + lane;
  const bool valid = c <= hi;
  const int cb = valid ? c : lo;
  const int start = qsl[cb];
  const int end = qsl[cb + 1];
  const int slot = p.cache_indices ? p.cache_indices[cb] : cb;
  const bool init = initial_state_of(sg, p, cb);
  const int n = sycl::reduce_over_group(
      sg, (valid && tiles_of(start) + c <= tile) ? 1 : 0, sycl::plus<int>());
  const int w = sycl::max(n, 1) - 1;
  return {lo + w, sycl::select_from_group(sg, start, w), sycl::select_from_group(sg, end, w),
          sycl::select_from_group(sg, slot, w), bool(sycl::select_from_group(sg, int(init), w))};
}

CUTE_HOST_DEVICE bool act_is_silu(Activation a) {
  return a == Activation::silu || a == Activation::swish;
}

/* ---------------------------------------------------------------------------
 * Prefill forward
 *
 * The channel group varies fastest in dispatch order: the unbanded launch
 * makes it grid dimension 1 (cgrp = group(1), tile = group(0)), a channel
 * group being up to
 * sg_per_wg * kBlkInFlight blocks and a tile in key space (see file header).
 * With x in several buffers (SegBands) the remap runs per band of channel
 * groups, one band per segment, so the co-resident work-groups stream one
 * buffer at a time.
 * ------------------------------------------------------------------------- */

/// Channel-group bands of a multi-buffer x, built on the host. Band b holds
/// linear ids [l_begin(b), l_begin(b + 1)) and channel groups
/// [cg_base[b], cg_base[b] + nb[b]); l_begin(0) = 0, l_begin(1) = l1,
/// l_begin(2) = l2. Unused bands start at the end of the grid.
struct FwdBands {
  int l1 = 0, l2 = 0;
  int nb[3] = {1, 1, 1};
  int cg_base[3] = {0, 0, 0};
};

/// Elements of the gate copy each work-item converts.
constexpr int kGateCopyPerItem = 8;

/// Work-groups of wg_items work-items the gate copy takes.
template <class T>
inline int64_t gate_copy_groups(GateCopy<T> const& g, int64_t rows, int wg_items) {
  const int64_t per_wg = int64_t(wg_items) * kGateCopyPerItem;
  return (rows * 2 * g.heads + per_wg - 1) / per_wg;
}

/// Outer grid rows appended for the gate copy: whole rows of `inner` work-groups.
template <class T>
inline size_t gate_copy_rows(GateCopy<T> const& g, int64_t rows, int wg_items, size_t inner) {
  const int64_t groups = gate_copy_groups(g, rows, wg_items);
  return static_cast<size_t>((groups + int64_t(inner) - 1) / int64_t(inner));
}

/// Gate-copy work-group `wg`: whole sub-groups read consecutive elements.
template <class T>
CUTE_DEVICE void copy_gates(GateCopy<T> const& g, int64_t rows, int64_t wg, int wg_items,
                            int lid) {
  const int64_t row_len = 2 * int64_t(g.heads);
  const int64_t n = rows * row_len;
  int64_t e = wg * wg_items * kGateCopyPerItem + lid;
  for (int i = 0; i < kGateCopyPerItem && e < n; ++i, e += wg_items) {
    const int64_t t = e / row_len;
    const int64_t c = e - t * row_len;
    const int64_t half = c >= g.heads ? 1 : 0;
    g.dst[(half * rows + t) * g.heads + c - half * g.heads] =
        static_cast<float>(g.src[t * g.row_elems + c]);
  }
}

/// SmallGrf: the kShortTiles kernel compiled for kShortTilesGrfFor registers
/// (widths up to kSmallGrfMaxWidth<TS>); otherwise the kFwdGrf kernel, which runs
/// the variant it is launched with. Gates: work-groups from conv_groups on
/// (whole outer rows) run the gate copy.
template <class T, class TS, int Width, bool YAligned64, bool SegBands, bool SmallGrf, bool Gates,
          bool ShortGrid = false>
CUTE_DEVICE void causal_conv1d_fwd_kernel(sycl::nd_item<2> const& item,
                                          CausalConv1dFwdArguments<T, TS> const& p,
                                          int sg_per_wg, FwdBands const& bands,
                                          FwdVariant variant, GateCopy<T> const& gates,
                                          int64_t conv_groups) {
  using namespace cute;

  constexpr int kW    = Width;
  constexpr int kTok  = kPosPerTile;
  constexpr int kRows = kTok + kW - 1;   // halo'd source window
  constexpr int kCPB  = kChanPerBlock;
  constexpr int kTaps = kW - 1;
  constexpr int kCPL  = kChanPerLane;
  /* A state of the activation type is loaded as one block2D tile; a float
   * state as two 16-channel tiles, rounded when the halo is built. */
  constexpr bool kStateIsT = std::is_same_v<TS, T>;
  static_assert(kRows <= 32, "block2D load height limit is 32 rows");
  /* Only unbanded SmallGrf has a single x surface. ShortGrid may still have
   * separate q/k/v outputs; its stores look up the y segment. */
  constexpr bool kSegmentedLookup = SegBands || !SmallGrf;

  /* Dispatch walks the linear id with group(1) fastest. Taken as (cgrp, tile)
   * directly, co-resident work-groups would share one narrow column strip and
   * concentrate on a few memory channels; with the channel group fastest they
   * cover whole rows. For a multi-buffer x the bands keep them on one buffer
   * at a time. The band table is built on the host, so no integer divide
   * precedes the first load. */
  if constexpr (Gates) {
    const int64_t linear =
        int64_t(item.get_group(0)) * int64_t(item.get_group_range(1)) + int64_t(item.get_group(1));
    if (linear >= conv_groups) {
      copy_gates(gates, p.total_tokens, linear - conv_groups,
                 static_cast<int>(item.get_local_range(1)), static_cast<int>(item.get_local_id(1)));
      return;
    }
  }
  int cgrp = 0, tile = 0;
  if constexpr (SegBands) {
    const int L = static_cast<int>(item.get_group(0) * item.get_group_range(1) + item.get_group(1));
    const int b  = (L >= bands.l1) + (L >= bands.l2);
    const int r  = L - (b == 0 ? 0 : b == 1 ? bands.l1 : bands.l2);
    const int nb = b == 0 ? bands.nb[0] : b == 1 ? bands.nb[1] : bands.nb[2];
    cgrp = (b == 0 ? bands.cg_base[0] : b == 1 ? bands.cg_base[1] : bands.cg_base[2]) + r % nb;
    tile = r / nb;
  } else {
    // Grid is (tiles, channel groups): no runtime divide (see launch_fwd).
    cgrp = static_cast<int>(item.get_group(1));
    tile = static_cast<int>(item.get_group(0));
  }
  const int lid   = static_cast<int>(item.get_local_id(1));
  const int lane  = lid % kSubGroupSize;
  const int sg_id = lid / kSubGroupSize;

  const int blocks_per_wg = sg_per_wg * (ShortGrid ? 1 : kBlkInFlight);
  const int blk_begin = cgrp * blocks_per_wg;
  const int blk_end_all = p.dim / kCPB;
  const int blk_end = blk_begin + blocks_per_wg < blk_end_all ? blk_begin + blocks_per_wg
                                                              : blk_end_all;

  /* ---- the tile's place in the packed varlen layout ---- */
  /* The padding sequence: rows [qsl[batch], total_tokens) no sequence covers
   * are written as zeros. Its key tiles_of(qsl[batch]) + batch_size follows the
   * last sequence's tiles, and the tiles from it to the end of the grid cover
   * its rows; a tile before its key is a spare tile of the last sequence. */
  auto store_padding_rows = [&](int pad_start) {
    const int row0 = pad_start + (tile - (tiles_of(pad_start) + p.batch_size)) * kTok;
    if (row0 < pad_start || row0 >= p.total_tokens) return;
    constexpr auto kYPolicy = YAligned64 ? XeStoreCachePolicy::kUC_UC_UC
                                         : XeStoreCachePolicy::kDefault;
    for (int blk = blk_begin + sg_id; blk < blk_end; blk += sg_per_wg) {
      int ycol;
      const Segment<T> sy = pick_segment<kSegmentedLookup || ShortGrid>(p.y, blk * kCPB, ycol);
      Tensor mY = make_tensor(make_gmem_ptr(sy.ptr),
                              make_layout(make_shape(p.total_tokens, sy.chan_count),
                                          make_stride(sy.row_elems, _1{})));
      Tensor cY = domain_offset(make_coord(row0, 0), make_identity_tensor(mY.shape()));
      auto copy_y = make_block_2d_copy(XE_STORE_2D<32, kTok, 16, kYPolicy>{}, mY);
      auto thr_y = copy_y.get_slice(lane);
      Tensor gY = local_tile(cY, Shape<Int<kTok>, Int<kCPB>>{}, make_coord(_0{}, ycol / kCPB));
      auto tYrY = thr_y.partition_sg_fragment_S(gY);
      clear(tYrY);
      copy(copy_y, tYrY, thr_y.partition_D(gY));
    }
  };
  /* The grid's last tile lies past every sequence's key window (see
   * fwd_groups) and only writes padding rows. */
  if (tile > tiles_of(p.total_tokens) + p.batch_size - 1) {
    const int pad_start = p.query_start_loc[p.batch_size];
    if (pad_start >= 0) store_padding_rows(pad_start);
    return;
  }
  const TileSequence ts = find_tile_sequence(item.get_sub_group(), lane, p, tile);
  /* A sequence with a negative start, an end before its start or a start past
   * total_tokens is skipped: no state read or write, no output rows. No row
   * arithmetic runs for it, so seq_len and lp0 see a start in [0, total_tokens]
   * and every row the tile writes lies in [seq_start, min(seq_end, total_tokens)). */
  const bool skipped =
      ts.seq_start < 0 || ts.seq_end < ts.seq_start || ts.seq_start > p.total_tokens;
  const int b         = ts.b;
  const int seq_start = ts.seq_start;
  int seq_end = 0, seq_len = 0, lp0 = -1;
  if (!skipped) {
    /* Clipped to total_tokens, so a caller whose qsl[batch] exceeds it never
     * has rows written past the y surface. */
    seq_end = sycl::min(ts.seq_end, p.total_tokens);
    seq_len = seq_end - seq_start;
    lp0     = (tile - (tiles_of(seq_start) + b)) * kTok;
  }

  // A skipped sequence, a spare tile of this sequence (or an empty one), a
  // padding tile, or no sequence found. The padding rows are zeroed even when
  // the last sequence is skipped (none if qsl[batch] is negative).
  if (lp0 < 0 || lp0 >= seq_len) {
    if (b == p.batch_size - 1 && ts.seq_end >= 0) store_padding_rows(ts.seq_end);
    return;
  }

  const int slot     = ts.slot;
  const bool has_state = (p.conv_states.ptr != nullptr);
  /* A slot outside the pool is a pad sequence, so its state is never read or
   * written. */
  const bool inactive = (slot == p.pad_slot_id) || (has_state && !p.conv_states.holds_slot(slot));
  /* The state descriptor is built even where it is never loaded, so the slot is
   * clamped rather than trusted (pad_slot_id is -1 by convention). */
  const int safe_slot = (inactive || !has_state) ? 0 : slot;
  const bool has_init = has_state && ts.has_init;

  const bool first_tile = (lp0 == 0);
  const bool use_state  = first_tile && has_init && !inactive;
  /* The first tile is the only reader of the sequence's old state, so it also
   * writes the new one; see commit_block. A sequence that ends past
   * total_tokens (a caller breaking qsl[batch] <= total_tokens) does not have
   * its last inputs in x, so it leaves its slot as it was. */
  const bool commit     = first_tile && has_state && !inactive && ts.seq_end <= p.total_tokens;
  const int x_row0 = first_tile ? seq_start : (seq_start + lp0 - kTaps);
  const int y_row0 = seq_start + lp0;
  const bool act = act_is_silu(p.activation);

  Tensor mW = make_tensor(make_gmem_ptr(p.weight_tap_major),
                          make_layout(make_shape(Int<kW>{}, p.dim), make_stride(p.dim, _1{})));
  Tensor mB = make_tensor(make_gmem_ptr(p.bias),
                          make_layout(make_shape(_1{}, p.dim), make_stride(p.dim, _1{})));
  TS const* state_slot = has_state
      ? p.conv_states.ptr + static_cast<size_t>(safe_slot) * p.conv_states.stride_slot
      : nullptr;
  // The slot, or a T surface that only shapes the fragment (state_tile_surface).
  Tensor mS = state_tile_surface<kTaps, kStateIsT>(has_state, state_slot, p.conv_states.stride_tap,
                                                   p.weight_tap_major, p.dim);

  auto copy_w = make_block_2d_copy(XE_LOAD_2D<32, kW,    16>{}, mW);
  auto copy_b = make_block_2d_copy(XE_LOAD_2D<32, 1,     16>{}, mB);
  auto copy_s = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mS);
  Tensor cW = make_identity_tensor(mW.shape());
  Tensor cB = make_identity_tensor(mB.shape());
  Tensor cS = make_identity_tensor(mS.shape());

  /* The x surface of channel block blk: its segment, total_tokens rows; xcol
   * is the block's first column in it. */
  auto x_surface = [&](int blk, int& xcol) {
    const Segment<T const> sx = pick_segment<kSegmentedLookup>(p.x, blk * kCPB, xcol);
    return make_tensor(make_gmem_ptr(sx.ptr),
                       make_layout(make_shape(p.total_tokens, sx.chan_count),
                                   make_stride(sx.row_elems, _1{})));
  };

  /* ---- one channel block's loads, issued with no use of the result ---- */
  /* `fstate` (a bool_constant) adds a float state's taps to the in-flight
   * loads. Only work-groups on a sequence's first tile with history take it,
   * so the other tiles carry no state registers. */
  auto load_block = [&](int blk, auto fstate) {
    int xcol = 0;
    Tensor mX = x_surface(blk, xcol);
    auto copy_x = make_block_2d_copy(XE_LOAD_2D<32, kRows, 16>{}, mX);
    /* Row origin from domain_offset: consecutive windows overlap by W - 1 rows,
     * so the row extent is not the row stride. */
    Tensor cX = domain_offset(make_coord(x_row0, 0), make_identity_tensor(mX.shape()));

    Tensor gX = local_tile(cX, Shape<Int<kRows>, Int<kCPB>>{}, make_coord(_0{}, xcol / kCPB));
    Tensor gW = local_tile(cW, Shape<Int<kW>,    Int<kCPB>>{}, make_coord(_0{}, blk));
    Tensor gB = local_tile(cB, Shape<_1,         Int<kCPB>>{}, make_coord(_0{}, blk));
    Tensor gS = local_tile(cS, Shape<Int<kTaps>, Int<kCPB>>{}, make_coord(_0{}, blk));

    auto frags = load_conv_block(lane, copy_x, gX, copy_w, gW, copy_b, gB, copy_s, gS,
                                 blk < blk_end && !inactive, p.bias != nullptr,
                                 kStateIsT && use_state);
    if constexpr (decltype(fstate)::value) {
      return load_float_state_tiles<kTaps>(lane, state_slot, p.dim, p.conv_states.stride_tap,
                                           blk, blk < blk_end, frags);
    } else {
      return frags;
    }
  };

  /* A sequence longer than kTok has its last kTaps rows, its new state, outside
   * the first tile's window. load_tail(blk, issue) is their fragment for one
   * channel block, loaded when `issue`. */
  const bool long_seq = seq_len > kTok;
  auto load_tail = [&](int blk, bool issue) {
    int xcol = 0;
    Tensor mX = x_surface(blk, xcol);
    auto copy_t = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mX);
    auto thr_t = copy_t.get_slice(lane);
    Tensor cT = domain_offset(make_coord(seq_end - kTaps, 0), make_identity_tensor(mX.shape()));
    Tensor gT = local_tile(cT, Shape<Int<kTaps>, Int<kCPB>>{}, make_coord(_0{}, xcol / kCPB));
    auto tail = thr_t.partition_sg_fragment_D(gT);
    if (issue) copy(copy_t, thr_t.partition_S(gT), tail);
    return tail;
  };

  /* ---- one channel block of the sequence's new conv state ----
   * New tap j is local_pos seq_len - kTaps + j. Once convolve_block has shifted
   * the halo in, window row r holds local_pos r - kTaps, so the new tap is
   * window row seq_len + j; rows below kTaps are the old state (or zeros), which
   * is what a sequence shorter than kTaps keeps. A sequence longer than kTok
   * takes them from `tail` (load_tail). A float state's old taps come from its
   * float tiles, not the rounded window, so they stay exact. */
  auto commit_block = [&](int blk, auto& frags, auto& tail) {
    auto& win = get<0>(frags);
    using WinTV = decltype(win.tv_layout());
    // The window convolve_block shifted: kWinRows - kTaps output rows (see emit).
    constexpr int kWinRows = cosize_v<typename remove_cvref_t<decltype(win)>::layout_type> / kCPL;
    constexpr ::cute::detail::Conv1dFragmentMap<WinTV, kWinRows * kCPL, kWinRows, kCPL> smap{};
    using TailTV = decltype(tail.tv_layout());
    constexpr ::cute::detail::Conv1dFragmentMap<TailTV, kTaps * kCPL, kTaps, kCPL> tmap{};
    static_assert(::cute::detail::conv1d_slots_agree(smap, tmap, kCPL),
      "the tail rows' lane->channel map must match the window's");

    /* fill(src): src(Int<j>, Int<s>) is new tap j of slot s, as T, or as an
     * old float tap where it reads one. One branch per short length, so every
     * register index stays static; the store is issued once. */
    auto fill = [&](auto&& put) {
      if (long_seq) {
        put([&](auto j, auto s) { return tail(C<tmap.v_of[int(j) * kCPL + int(s)]>{}); },
            Int<kTaps>{});
      } else {
        for_each(make_seq<kWinRows - kTaps>{}, [&](auto i) {
          constexpr int L = int(i) + 1;
          if (seq_len == L) {
            put([&](auto j, auto s) {
                  return win(C<smap.v_of[(L + int(j)) * kCPL + int(s)]>{});
                }, Int<L>{});
          }
        });
      }
    };

    if constexpr (kStateIsT) {
      Tensor mR = make_tensor(make_gmem_ptr(state_slot),
                              make_layout(make_shape(Int<kTaps>{}, p.dim),
                                          make_stride(p.conv_states.stride_tap, _1{})));
      auto copy_r = make_block_2d_copy(XE_STORE_2D<32, kTaps, 16>{}, mR);
      auto thr_r = copy_r.get_slice(lane);
      Tensor gR = local_tile(make_identity_tensor(mR.shape()), Shape<Int<kTaps>, Int<kCPB>>{},
                             make_coord(_0{}, blk));
      auto tRrR = thr_r.partition_sg_fragment_S(gR);
      using RollTV = decltype(tRrR.tv_layout());
      constexpr ::cute::detail::Conv1dFragmentMap<RollTV, kTaps * kCPL, kTaps, kCPL> rmap{};
      static_assert(rmap.rows_agree() && ::cute::detail::conv1d_slots_agree(smap, rmap, kCPL),
        "the state tile's lane->channel map must match the window's");
      fill([&](auto src, auto) {
        for_each(make_seq<kTaps>{}, [&](auto j) {
          for_each(make_seq<kCPL>{}, [&](auto s) {
            tRrR(C<rmap.v_of[int(j) * kCPL + int(s)]>{}) = src(j, s);
          });
        });
      });
      copy(copy_r, tRrR, thr_r.partition_D(gR));
    } else {
      static_assert(smap.rows_agree() && lane_channel_step<WinTV>() == 1 &&
                    float_tiles_fit(smap, kCPL),
        "float state tiles assume lane l holds channels l and l + 16");
      using FT = FloatStateTiles<kTaps>;
      auto mF = FT::make(state_slot, p.dim, p.conv_states.stride_tap);
      auto copy_fs = make_block_2d_copy(XE_STORE_2D<32, kTaps, 16>{}, mF);
      auto thr_fs = copy_fs.get_slice(lane);
      auto g0 = FT::tile(mF, blk, 0);
      auto g1 = FT::tile(mF, blk, 1);
      auto r0 = thr_fs.partition_sg_fragment_S(g0);
      auto r1 = thr_fs.partition_sg_fragment_S(g1);
      constexpr FloatTileRows<decltype(r0.tv_layout()), kTaps> rfmap{};
      static_assert(rfmap.ok, "float state tile must hold one value per tap");
      auto pick = [](auto hc, auto& a, auto& b) -> auto& {
        if constexpr (decltype(hc)::value == 0) return a; else return b;
      };
      constexpr bool kHasOld = has_float_state_tiles<decltype(frags)>;
      fill([&](auto src, auto len) {
        for_each(make_seq<kCPL>{}, [&](auto s) {
          constexpr int h = smap.col_at(int(s)) / kSubGroupSize;
          auto& dst = pick(Int<h>{}, r0, r1);
          for_each(make_seq<kTaps>{}, [&](auto j) {
            constexpr int old_tap = decltype(len)::value + int(j);
            if constexpr (kHasOld && old_tap < kTaps) {
              dst(C<rfmap.v_of[int(j)]>{}) = float_state_tap<kTaps, h, old_tap>(frags);
            } else {
              dst(C<rfmap.v_of[int(j)]>{}) = static_cast<float>(src(j, s));
            }
          });
        });
      });
      copy(copy_fs, r0, thr_fs.partition_D(g0));
      copy(copy_fs, r1, thr_fs.partition_D(g1));
    }
  };

  /* ---- one channel block: convolve, store, and on a first tile commit ----
   * `ld` is what the load phase issued for the block: its frags, or
   * (frags, tail) where the tail rows were loaded with the window (see the end
   * of the kernel). emit<R> computes and stores R output rows. With `short_tiles`, a
   * tile with at most kShortTileRows valid rows copies the first R + kTaps rows
   * of its window (R = 1, 2 or kShortTileRows) into a smaller fragment and runs
   * the same convolve_block on it: the same bits for less arithmetic. A store
   * past seq_end is clipped. `may_commit` and `short_tiles` are bool_constants,
   * so a loop without either carries none of that code. */
  auto process_block = [&](int blk, auto& ld, auto may_commit, auto short_tiles) {
    constexpr bool kHasTail = tuple_size<remove_cvref_t<decltype(ld)>>::value == 2;
    auto& frags = [&]() -> auto& {
      if constexpr (kHasTail) return get<0>(ld); else return ld;
    }();
    int ycol = 0;
    const Segment<T> sy = pick_segment<kSegmentedLookup || ShortGrid>(p.y, blk * kCPB, ycol);
    /* seq_end rows: the hardware clips a partial last tile, so it never writes
     * the next sequence's rows. */
    Tensor mY = make_tensor(make_gmem_ptr(sy.ptr),
                            make_layout(make_shape(seq_end, sy.chan_count),
                                        make_stride(sy.row_elems, _1{})));
    Tensor cY = domain_offset(make_coord(y_row0, 0), make_identity_tensor(mY.shape()));

    auto emit = [&](auto rows_c, auto& fr) {
      constexpr int R = decltype(rows_c)::value;
      constexpr int kNumV = R * kCPL;
      /* YStore::kAligned64 -> UC.UC.UC: y is write-once, so keeping it out of L2
       * leaves the x halo and weight re-reads resident. YStore::kUnaligned ->
       * Default: a y pitch that is not a multiple of 64 B splits each store row
       * over two lines, and the caches merge those partial writes. */
      constexpr auto kYPolicy = YAligned64 ? XeStoreCachePolicy::kUC_UC_UC
                                           : XeStoreCachePolicy::kDefault;
      auto copy_y = make_block_2d_copy(XE_STORE_2D<32, R, 16, kYPolicy>{}, mY);
      auto thr_y = copy_y.get_slice(lane);
      Tensor gY = local_tile(cY, Shape<Int<R>, Int<kCPB>>{}, make_coord(_0{}, ycol / kCPB));
      auto tYgY = thr_y.partition_D(gY);
      auto tYrY = thr_y.partition_sg_fragment_S(gY);
      using DstTV = decltype(tYrY.tv_layout());
      static_assert(cosize_v<typename decltype(tYrY)::layout_type> == kNumV,
        "the destination fragment is not R rows x kChanPerLane channels");
      constexpr ::cute::detail::Conv1dFragmentMap<DstTV, kNumV, R, kCPL> dmap{};

      if (inactive) {
        // Pad slot: zero rows, no convolution.
        for_each(make_seq<kNumV>{}, [&](auto j) { tYrY(C<int(j)>{}) = T(0.0f); });
        copy(copy_y, tYrY, tYgY);
        return;
      }

      float vals[kNumV];
      convolve_block<T, R, kW, kStateIsT>(fr, tYrY.tv_layout(), first_tile, use_state,
                                          p.bias != nullptr, act, vals);
      for_each(make_seq<kNumV>{}, [&](auto j) {
        tYrY(C<dmap.v_of[int(j)]>{}) = static_cast<T>(vals[int(j)]);
      });
      copy(copy_y, tYrY, tYgY);
      if constexpr (decltype(may_commit)::value) {
        if (commit) {
          if constexpr (kHasTail) {
            commit_block(blk, fr, get<1>(ld));
          } else {
            auto tail = load_tail(blk, long_seq);
            commit_block(blk, fr, tail);
          }
        }
      }
    };

    /* R output rows from the first R + kTaps rows of the loaded window. */
    auto emit_rows = [&](auto rows_c) {
      constexpr int R = decltype(rows_c)::value;
      constexpr int kSubRows = R + kTaps;
      auto& win = get<0>(frags);
      /* The window's own x surface shapes the sub-window fragment; nothing is
       * loaded through it. */
      int xcol = 0;
      Tensor mX = x_surface(blk, xcol);
      auto copy_s = make_block_2d_copy(XE_LOAD_2D<32, kSubRows, 16>{}, mX);
      Tensor gS = local_tile(make_identity_tensor(mX.shape()),
                             Shape<Int<kSubRows>, Int<kCPB>>{}, make_coord(_0{}, xcol / kCPB));
      auto sub = copy_s.get_slice(lane).partition_sg_fragment_D(gS);
      using WinTV = decltype(win.tv_layout());
      using SubTV = decltype(sub.tv_layout());
      constexpr ::cute::detail::Conv1dFragmentMap<WinTV, kRows * kCPL, kRows, kCPL> wmap{};
      constexpr ::cute::detail::Conv1dFragmentMap<SubTV, kSubRows * kCPL, kSubRows, kCPL> submap{};
      static_assert(::cute::detail::conv1d_slots_agree(wmap, submap, kCPL),
        "the sub-window's lane->channel map must match the window's");
      for_each(make_seq<kSubRows * kCPL>{}, [&](auto j) {
        sub(C<submap.v_of[int(j)]>{}) = win(C<wmap.v_of[int(j)]>{});
      });
      if constexpr (has_float_state_tiles<decltype(frags)>) {
        auto sf = cute::make_tuple(sub, get<1>(frags), get<2>(frags), get<3>(frags), get<4>(frags));
        emit(rows_c, sf);
      } else {
        auto sf = cute::make_tuple(sub, get<1>(frags), get<2>(frags), get<3>(frags));
        emit(rows_c, sf);
      }
    };

    if constexpr (decltype(short_tiles)::value) {
      const int rows = seq_len - lp0;  // uniform over the work-group
      if (rows == 1)      emit_rows(Int<1>{});
      else if (rows == 2) emit_rows(Int<2>{});
      else if (rows <= kShortTileRows) emit_rows(Int<kShortTileRows>{});
      else                emit(Int<kTok>{}, frags);
    } else {
      emit(Int<kTok>{}, frags);
    }
  };

  constexpr int kInFlight = ShortGrid ? 1 : SmallGrf ? kShortTileBlkInFlight : kBlkInFlight;
  /* One copy of the block loop per (fstate, may_commit, short_tiles), all
   * bool_constants. In a loop with the state write and full tiles, a long
   * sequence's tail rows are issued with the window, so the state write waits
   * on no load of its own. The short-tile loops load them when they write: a
   * tail per block in flight costs registers they spend on occupancy, and
   * their first tiles are mostly of sequences that fit in the window. */
  auto rounds = [&](auto fstate, auto may_commit, auto short_tiles) {
    constexpr bool kTailInFlight =
        decltype(may_commit)::value && !decltype(short_tiles)::value;
    for_each_block_round<kInFlight>(
        blk_begin + sg_id, blk_end, sg_per_wg,
        [&](int blk) {
          if constexpr (kTailInFlight) {
            auto frags = load_block(blk, fstate);
            return cute::make_tuple(frags,
                                    load_tail(blk, commit && long_seq && blk < blk_end));
          } else {
            return load_block(blk, fstate);
          }
        },
        [&](int blk, auto, auto& ld) { process_block(blk, ld, may_commit, short_tiles); });
  };
  /* use_state and commit are uniform over the work-group. With kLongSequences
   * nearly every tile is past its sequence's first, so the state write gets its
   * own copy of the block loop and the other tiles run one without it: in the
   * shared loop it kept a branch and flag spills in every block. Elsewhere one
   * loop is faster (see kLongSeqMinTiles). With no state pool no tile writes:
   * full tiles run the loop without the write, while the short-tile path
   * (SmallGrf, or kShortTiles above kSmallGrfMaxWidth) keeps a single loop and
   * runs the one with the write, with commit false in every tile. */
  auto run = [&](auto short_tiles) {
    if constexpr (!kStateIsT) {
      if (use_state) { rounds(std::true_type{}, std::true_type{}, short_tiles); return; }
    }
    if constexpr (!decltype(short_tiles)::value) {
      if (!has_state || (variant == FwdVariant::kLongSequences && !commit)) {
        rounds(std::false_type{}, std::false_type{}, short_tiles);
        return;
      }
    }
    rounds(std::false_type{}, std::true_type{}, short_tiles);
  };
  if constexpr (SmallGrf) {
    run(std::true_type{});
  } else if constexpr (Width > kSmallGrfMaxWidth<TS>) {
    if (variant == FwdVariant::kShortTiles) run(std::true_type{});
    else                                    run(std::false_type{});
  } else {
    run(std::false_type{});
  }
}

/* ---------------------------------------------------------------------------
 * Decode step: one 32-channel block of SeqPerSg sequences per sub-group.
 *
 *   win     = [ state[0] .. state[taps-1], x ]          (oldest -> newest)
 *   y       = act( conv1d_dw(win, w) + bias )
 *   state[] = win[1 .. taps]                            (rolled forward by one)
 *
 * The weights and bias are loaded once and shared by the sub-group's
 * sequences; their state and x loads are all issued before any is consumed, so
 * SeqPerSg round trips are in flight per sub-group.
 *
 * The same atom and accumulation order as the forward, so a token's output is
 * bit-identical whichever path it took. causal_conv1d_update runs the batches
 * single_token_fits accepts on the single-token kernel instead: the same state,
 * outputs equal to bf16 rounding (a different SiLU evaluation). The roll is in place: every window
 * element is in registers before the store, and the slot belongs to exactly
 * one sequence. A float state is read and written as two 16-channel block2D
 * tiles and rolled in float, so its values are kept exactly.
 * ------------------------------------------------------------------------- */
template <class T, class TS, int Width, int SeqPerSg>
CUTE_DEVICE void causal_conv1d_update_kernel(sycl::nd_item<2> const& item,
                                             CausalConv1dUpdateArguments<T, TS> const& p,
                                             int sg_per_wg) {
  using namespace cute;

  constexpr int kW    = Width;
  constexpr int kTaps = kW - 1;
  constexpr int kCPB  = kChanPerBlock;
  constexpr int kCPL  = kChanPerLane;
  constexpr bool kStateIsT = std::is_same_v<TS, T>;

  const int b0   = static_cast<int>(item.get_group(0)) * SeqPerSg;
  const int lid  = static_cast<int>(item.get_local_id(1));
  const int lane = lid % kSubGroupSize;
  const int blk  = static_cast<int>(item.get_group(1)) * sg_per_wg + lid / kSubGroupSize;
  if (blk >= p.dim / kCPB) return;  // last work-group's overhang

  const int chan = blk * kCPB;
  int xcol = 0, ycol = 0;
  const Segment<T const> sx = find_segment(p.x, chan, xcol);
  const Segment<T>       sy = find_segment(p.y, chan, ycol);

  Tensor mY = make_tensor(make_gmem_ptr(sy.ptr),
                          make_layout(make_shape(p.batch_size, sy.chan_count),
                                      make_stride(sy.row_elems, _1{})));
  Tensor mX = make_tensor(make_gmem_ptr(sx.ptr),
                          make_layout(make_shape(p.batch_size, sx.chan_count),
                                      make_stride(sx.row_elems, _1{})));
  Tensor mW = make_tensor(make_gmem_ptr(p.weight_tap_major),
                          make_layout(make_shape(Int<kW>{}, p.dim), make_stride(p.dim, _1{})));
  Tensor mB = make_tensor(make_gmem_ptr(p.bias),
                          make_layout(make_shape(_1{}, p.dim), make_stride(p.dim, _1{})));

  auto copy_y = make_block_2d_copy(XE_STORE_2D<32, 1,  16>{}, mY);
  auto copy_x = make_block_2d_copy(XE_LOAD_2D <32, 1,  16>{}, mX);
  auto copy_w = make_block_2d_copy(XE_LOAD_2D <32, kW, 16>{}, mW);
  auto copy_b = make_block_2d_copy(XE_LOAD_2D <32, 1,  16>{}, mB);
  auto thr_y = copy_y.get_slice(lane);
  auto thr_x = copy_x.get_slice(lane);
  auto thr_w = copy_w.get_slice(lane);
  auto thr_b = copy_b.get_slice(lane);

  Tensor gW = local_tile(make_identity_tensor(mW.shape()), Shape<Int<kW>, Int<kCPB>>{},
                         make_coord(_0{}, blk));
  Tensor gB = local_tile(make_identity_tensor(mB.shape()), Shape<_1, Int<kCPB>>{},
                         make_coord(_0{}, blk));
  auto tWrW = thr_w.partition_sg_fragment_D(gW);
  auto tBrB = thr_b.partition_sg_fragment_D(gB);
  copy(copy_w, thr_w.partition_S(gW), tWrW);
  if (p.bias != nullptr) copy(copy_b, thr_b.partition_S(gB), tBrB);

  /* Per-sequence state surfaces. A bf16 state is one block2D tile of kTaps rows;
   * a float state is two 16-channel tiles (see FloatStateTiles). A sequence
   * that is past the batch, on the pad slot or on a slot outside the pool
   * (rejected) is skipped; a rejected sequence writes a zero output row. The
   * slot is read once, in load_seq, and its results travel with the fragments. */
  auto state_ptr = [&](int slot) {
    return p.conv_state.ptr + static_cast<size_t>(slot) * p.conv_state.stride_slot;
  };
  auto make_mS = [&](TS* st) {
    if constexpr (kStateIsT) {
      return make_tensor(make_gmem_ptr(st), make_layout(make_shape(Int<kTaps>{}, p.dim),
                                                        make_stride(p.conv_state.stride_tap, _1{})));
    } else {
      return FloatStateTiles<kTaps>::make(st, p.dim, p.conv_state.stride_tap);
    }
  };
  auto gS  = local_tile(make_identity_tensor(make_shape(Int<kTaps>{}, p.dim)),
                        Shape<Int<kTaps>, Int<kCPB>>{}, make_coord(_0{}, blk));
  auto gF0 = FloatStateTiles<kTaps>::tile(make_identity_tensor(make_shape(Int<kTaps>{}, p.dim)), blk, 0);
  auto gF1 = FloatStateTiles<kTaps>::tile(make_identity_tensor(make_shape(Int<kTaps>{}, p.dim)), blk, 1);

  /* ---- one sequence's loads, issued with no use of the result ----
   * Returns (x, state, live, state pointer, zero_row). */
  auto load_seq = [&](int b) {
    const bool in_batch = b < p.batch_size;
    const int slot = !in_batch ? p.pad_slot_id : p.conv_state_indices ? p.conv_state_indices[b] : b;
    const bool caller_live = slot != p.pad_slot_id;
    const bool live = caller_live && p.conv_state.holds_slot(slot);
    const bool zero_row = in_batch && caller_live && !live;
    TS* st = state_ptr(live ? slot : 0);
    Tensor cX = domain_offset(make_coord(live ? b : 0, 0), make_identity_tensor(mX.shape()));
    Tensor gX = local_tile(cX, Shape<_1, Int<kCPB>>{}, make_coord(_0{}, xcol / kCPB));
    auto tXrX = thr_x.partition_sg_fragment_D(gX);
    auto mS = make_mS(st);
    if constexpr (kStateIsT) {
      auto copy_s = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mS);
      auto thr_s = copy_s.get_slice(lane);
      auto tSrS = thr_s.partition_sg_fragment_D(gS);
      if (live) {
        copy(copy_s, thr_s.partition_S(gS), tSrS);
        copy(copy_x, thr_x.partition_S(gX), tXrX);
      }
      return cute::make_tuple(tXrX, tSrS, live, st, zero_row);
    } else {
      auto copy_f = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mS);
      auto thr_f = copy_f.get_slice(lane);
      auto f0 = thr_f.partition_sg_fragment_D(gF0);
      auto f1 = thr_f.partition_sg_fragment_D(gF1);
      if (live) {
        copy(copy_f, thr_f.partition_S(gF0), f0);
        copy(copy_f, thr_f.partition_S(gF1), f1);
        copy(copy_x, thr_x.partition_S(gX), tXrX);
      }
      return cute::make_tuple(tXrX, cute::make_tuple(f0, f1), live, st, zero_row);
    }
  };

  const bool act = act_is_silu(p.activation);

  /* ---- one sequence: window, convolution, roll, bias, activation, store ---- */
  auto process_seq = [&](int b, auto& frags) {
    Tensor cY = domain_offset(make_coord(b, 0), make_identity_tensor(mY.shape()));
    Tensor gY = local_tile(cY, Shape<_1, Int<kCPB>>{}, make_coord(_0{}, ycol / kCPB));
    auto tYgY = thr_y.partition_D(gY);
    auto tYrY = thr_y.partition_sg_fragment_S(gY);
    if (!get<2>(frags)) {
      // Not live: past the batch, a pad slot (nothing written) or rejected (zero row).
      if (get<4>(frags)) {
        clear(tYrY);
        copy(copy_y, tYrY, tYgY);
      }
      return;
    }
    auto& tXrX = get<0>(frags);
    TS* st = get<3>(frags);

    // The window has the weights' (W, 32) shape, so it borrows their layout.
    auto win = thr_w.partition_sg_fragment_D(gW);

    using DstTV  = decltype(tYrY.tv_layout());
    using WinTV  = decltype(win.tv_layout());
    using XTV    = decltype(tXrX.tv_layout());
    constexpr int kNumWinV = cosize_v<typename decltype(win)::layout_type>;
    static_assert(cosize_v<typename decltype(tYrY)::layout_type> == kCPL,
      "the destination fragment is not 1 row x kChanPerLane channels");
    static_assert(kNumWinV == kW * kCPL, "window and dst disagree on channels per lane");
    constexpr ::cute::detail::Conv1dFragmentMap<DstTV,  kCPL,     1,  kCPL> dmap{};
    constexpr ::cute::detail::Conv1dFragmentMap<WinTV,  kNumWinV, kW, kCPL> wmap{};
    constexpr ::cute::detail::Conv1dFragmentMap<XTV,    kCPL,     1,  kCPL> xmap{};
    static_assert(::cute::detail::conv1d_slots_agree(wmap, xmap, kCPL),
      "window and sample tiles must agree on each lane's channels");

    if constexpr (kStateIsT) {
      auto& tSrS = get<1>(frags);
      auto mS = make_mS(st);
      auto copy_r = make_block_2d_copy(XE_STORE_2D<32, kTaps, 16>{}, mS);
      auto thr_r = copy_r.get_slice(lane);
      auto tRrR = thr_r.partition_sg_fragment_S(gS);
      roll_window<kW>(win, tSrS, tXrX, tRrR);
      copy(copy_r, tRrR, thr_r.partition_D(gS));
    } else {
      static_assert(wmap.rows_agree() && lane_channel_step<WinTV>() == 1 &&
                    float_tiles_fit(wmap, kCPL),
        "float state tiles assume lane l holds channels l and l + 16");
      auto& f0 = get<0>(get<1>(frags));
      auto& f1 = get<1>(get<1>(frags));
      auto mF = make_mS(st);
      auto copy_fs = make_block_2d_copy(XE_STORE_2D<32, kTaps, 16>{}, mF);
      auto thr_fs = copy_fs.get_slice(lane);
      auto r0 = thr_fs.partition_sg_fragment_S(gF0);
      auto r1 = thr_fs.partition_sg_fragment_S(gF1);
      using FTV  = decltype(f0.tv_layout());
      using RFTV = decltype(r0.tv_layout());
      constexpr FloatTileRows<FTV,  kTaps> fmap{};
      constexpr FloatTileRows<RFTV, kTaps> rfmap{};
      static_assert(fmap.ok && rfmap.ok, "float state tile must hold one value per tap");
      // Pick tile h by reference: the store must see the filled fragments.
      auto pick = [](auto hc, auto& a, auto& b) -> auto& {
        if constexpr (decltype(hc)::value == 0) return a; else return b;
      };
      for_each(make_seq<kCPL>{}, [&](auto s) {
        constexpr int h = wmap.col_at(int(s)) / 16;
        auto& src = pick(Int<h>{}, f0, f1);
        auto& dst = pick(Int<h>{}, r0, r1);
        for_each(make_seq<kTaps>{}, [&](auto r) {
          win(C<wmap.v_of[int(r) * kCPL + int(s)]>{}) = static_cast<T>(src(C<fmap.v_of[int(r)]>{}));
          // Roll in float: taps 1.. move down unrounded, the new sample goes last.
          dst(C<rfmap.v_of[int(r)]>{}) =
              int(r) + 1 < kTaps ? src(C<fmap.v_of[(int(r) + 1) % kTaps]>{})
                                 : static_cast<float>(tXrX(C<xmap.v_of[int(s)]>{}));
        });
        win(C<wmap.v_of[kTaps * kCPL + int(s)]>{}) = tXrX(C<xmap.v_of[int(s)]>{});
      });
      copy(copy_fs, r0, thr_fs.partition_D(gF0));
      copy(copy_fs, r1, thr_fs.partition_D(gF1));
    }

    float vals[kCPL];
    // The bias was loaded once for the sub-group's sequences.
    convolve_window(win, tWrW, tBrB, tYrY.tv_layout(), p.bias != nullptr, act, vals, [] {});
    for_each(make_seq<kCPL>{}, [&](auto s) {
      tYrY(C<dmap.v_of[int(s)]>{}) = static_cast<T>(vals[int(s)]);
    });
    copy(copy_y, tYrY, tYgY);
  };

  auto fr = issue_blocks([&](auto i) { return load_seq(b0 + int(i)); }, make_seq<SeqPerSg>{});
  for_each(make_seq<SeqPerSg>{}, [&](auto i) { process_seq(b0 + int(i), get<int(i)>(fr)); });
}

/// A kernel that does nothing, for the launch-floor row of the benchmark.
CUTE_DEVICE void causal_conv1d_empty_kernel(sycl::nd_item<1> const&) {}

/* ---------------------------------------------------------------------------
 * Named kernel classes -- one per submit, so a profiler can tell them apart.
 * ------------------------------------------------------------------------- */
template <class T, class TS, int Width, bool YAligned64, bool SegBands, bool SmallGrf, bool Gates>
class CausalConv1dFwdKernel;
template <class T, class TS, int Width> class CausalConv1dShortGridKernel;
template <class T, class TS, int Width, int SeqPerSg> class CausalConv1dUpdateKernel;
template <class Tin, class T> class CausalConv1dPrepWeightsKernel;
class CausalConv1dEmptyKernel;

}  // namespace deepklox::causal_conv1d::detail

#include "causal_conv1d/kernels/causal_conv1d_single_token.hpp"

/*
  Host entry points for the standalone causal conv1d + SiLU.

    causal_conv1d_prepare_weights<Tin, T>(queue, args)   once, at model load
    causal_conv1d_fwd<T>(queue, args)                    prefill (causal_conv1d_fn)
    causal_conv1d_update<T>(queue, args)                 decode  (causal_conv1d_update)

  Each validates first and returns kErrorInvalidProblem for anything the
  block2D path cannot do; there is no fallback path, so an unsupported shape is
  rejected rather than silently computed wrong. All launches are asynchronous
  on `queue`.
*/

namespace deepklox::causal_conv1d {

namespace detail {

/// Registers per thread for each kernel. The forward kernel needs 512 (it spills
/// below that); the update kernel fits in 128, which doubles the resident
/// threads per XVE and with them the loads in flight. The SmallGrf forward
/// kernel (kShortTiles) runs with 128 too up to kSmallGrfMaxWidth<TS>, at kShortTileBlkInFlight
/// blocks per round: its tiles are one round trip of loads each, so more
/// resident threads beat more blocks in flight per thread. The banded
/// width-3 fp32-state kernel spills at 128 and takes 256.
constexpr int kFwdGrf        = 512;
constexpr int kShortTilesGrf = 128;
constexpr int kUpdateGrf     = 128;
template <class TS, int Width, bool SegBands>
constexpr int kShortTilesGrfFor =
    SegBands && std::is_same_v<TS, float> && Width == 3 ? 256 : kShortTilesGrf;

/* ---------------------------------------------------------------------------
 * Validation
 * ------------------------------------------------------------------------- */

template <class T, class P>
inline bool segments_ok(SegmentList<P> const& l, int dim, int64_t rows) {
  constexpr int kElemsPer16B = 16 / int(sizeof(T));
  if (l.count < 1 || l.count > kMaxSegments) return false;
  if (rows > kBlock2DMax) return false;
  int total = 0;
  for (int i = 0; i < l.count; ++i) {
    auto const& s = l.seg[i];
    if (s.ptr == nullptr || !aligned64(s.ptr)) return false;
    if (s.chan_count <= 0 || s.chan_count % kChanPerBlock != 0) return false;
    if (s.row_elems < s.chan_count || s.row_elems % kElemsPer16B != 0) return false;
    if (int64_t(s.row_elems) * int64_t(sizeof(T)) > kBlock2DMax) return false;
    total += s.chan_count;
  }
  return total == dim;
}

/// True when every segment's base and row pitch are multiples of 64 B, so each
/// block2D store row covers whole cache lines.
template <class T>
inline bool y_aligned64(SegmentList<T> const& l) {
  for (int i = 0; i < l.count; ++i) {
    if (!aligned64(l.seg[i].ptr) || (int64_t(l.seg[i].row_elems) * int64_t(sizeof(T))) % 64 != 0)
      return false;
  }
  return true;
}

/// y must not share storage with x: a forward tile reads halo rows another
/// work-group writes. Checked on segment bases, which catches in-place calls.
template <class T>
inline bool segments_disjoint(SegmentList<T const> const& x, SegmentList<T> const& y) {
  for (int i = 0; i < x.count; ++i)
    for (int j = 0; j < y.count; ++j)
      if (static_cast<void const*>(x.seg[i].ptr) == static_cast<void const*>(y.seg[j].ptr))
        return false;
  return true;
}

template <class TS>
inline bool state_ok(ConvState<TS> const& s, int dim) {
  constexpr int kElemsPer16B = 16 / int(sizeof(TS));
  constexpr int kElemsPer64B = 4 * kElemsPer16B;
  return s.ptr != nullptr && aligned64(s.ptr) &&
         s.stride_tap >= dim && s.stride_tap % kElemsPer16B == 0 &&
         s.stride_slot > 0 && s.stride_slot % kElemsPer64B == 0 &&
         int64_t(s.stride_tap) * int64_t(sizeof(TS)) <= kBlock2DMax;
}

template <class T>
inline bool common_ok(int dim, int width, T const* w_tap, T const* bias) {
  return dim > 0 && dim % kChanPerBlock == 0 &&
         int64_t(dim) * int64_t(sizeof(T)) <= kBlock2DMax &&
         width >= kMinWidth && width <= kMaxWidth &&
         w_tap != nullptr && aligned64(w_tap) &&
         (bias == nullptr || aligned64(bias));
}

/* ---------------------------------------------------------------------------
 * Grid shapes, shared with the benchmark's byte model
 * ------------------------------------------------------------------------- */
inline int sg_per_wg_for(int dim) {
  const int blocks = dim / kChanPerBlock;
  return blocks < kMaxSgPerWg ? blocks : kMaxSgPerWg;
}

/// Forward grid: (channel groups, tiles).
inline sycl::range<2> fwd_groups(int dim, int total_tokens, int batch_size,
                                 int blocks_per_sg = kBlkInFlight) {
  const int blocks = dim / kChanPerBlock;
  const int per_wg = sg_per_wg_for(dim) * blocks_per_sg;
  // + 1: the padding sequence's last tile (see store_padding_rows).
  return sycl::range<2>((blocks + per_wg - 1) / per_wg,
                        total_tokens / kPosPerTile + batch_size + 1);
}

/// One band per x segment that starts a channel group; returns the band count.
/// A channel group straddling two segments joins the band of its first channel.
template <class T, class TS>
inline int fwd_bands(CausalConv1dFwdArguments<T, TS> const& args, FwdBands& out) {
  const sycl::range<2> groups = fwd_groups(args.dim, args.total_tokens, args.batch_size);
  const int ncg = static_cast<int>(groups[0]), ntiles = static_cast<int>(groups[1]);
  const int cpw = sg_per_wg_for(args.dim) * kBlkInFlight * kChanPerBlock;
  int seg_end = 0, cg_end_prev = 0, l = 0, k = 0;
  int l_begin[3] = {0, 0, 0};
  for (int i = 0; i < args.x.count; ++i) {
    seg_end += args.x.seg[i].chan_count;
    const int cg_end = i + 1 == args.x.count ? ncg : std::min((seg_end + cpw - 1) / cpw, ncg);
    const int n = cg_end - cg_end_prev;
    if (n > 0) {
      out.nb[k] = n; out.cg_base[k] = cg_end_prev; l_begin[k] = l;
      ++k; l += n * ntiles;
    }
    cg_end_prev = cg_end;
  }
  out.l1 = k > 1 ? l_begin[1] : l;
  out.l2 = k > 2 ? l_begin[2] : l;
  return k;
}

/* ---------------------------------------------------------------------------
 * Launch stages
 * ------------------------------------------------------------------------- */
template <class T, class TS, int Width, bool YAligned64, bool SegBands, bool SmallGrf, bool Gates,
          bool ShortGrid = false>
void launch_fwd(sycl::queue& queue, CausalConv1dFwdArguments<T, TS> const& args,
                FwdBands const& bands, FwdVariant variant, GateCopy<T> const& gates) {
  static_assert(!SmallGrf || Width <= kSmallGrfMaxWidth<TS>, "SmallGrf is the narrow kShortTiles kernel");
  static_assert(!(ShortGrid && (Gates || SegBands)), "ShortGrid is unbanded, without the gate copy");
  const int sg_per_wg = sg_per_wg_for(args.dim);
  const sycl::range<2> groups =
      fwd_groups(args.dim, args.total_tokens, args.batch_size, ShortGrid ? 1 : kBlkInFlight);
  const sycl::range<2> local(1, static_cast<size_t>(sg_per_wg * kSubGroupSize));
  constexpr int kGrf =
      SmallGrf ? kShortTilesGrfFor<TS, Width, SegBands> : kFwdGrf;
  const auto props = make_kernel_props<kGrf>();
  const auto a = args;
  const FwdBands bd = bands;
  const FwdVariant v = variant;
  const GateCopy<T> g = gates;
  const int64_t conv_groups = int64_t(groups[0]) * int64_t(groups[1]);
  // Gates: whole outer rows appended for the copy.
  const size_t copy_rows =
      Gates ? gate_copy_rows(g, a.total_tokens, static_cast<int>(local[1]),
                             SegBands ? groups[1] : groups[0])
            : 0;
  using Name = std::conditional_t<
      ShortGrid, CausalConv1dShortGridKernel<T, TS, Width>,
      CausalConv1dFwdKernel<T, TS, Width, YAligned64, SegBands, SmallGrf, Gates>>;
  /* One lambda per (SegBands, Gates), not an if constexpr inside one: an
   * external host compiler captures `bd` or `g` even from a discarded
   * branch, and the host and device lambda sizes then disagree. */
  if constexpr (SegBands) {
    const sycl::nd_range<2> nd{sycl::range<2>(groups[0] + copy_rows, groups[1]) * local, local};
    if constexpr (Gates) {
      deepklox::nd_launch<Name>(queue, nd, KernelWithProps{props, [=](sycl::nd_item<2> item) {
        causal_conv1d_fwd_kernel<T, TS, Width, YAligned64, true, SmallGrf, true>(
            item, a, sg_per_wg, bd, v, g, conv_groups);
      }});
    } else {
      deepklox::nd_launch<Name>(queue, nd, KernelWithProps{props, [=](sycl::nd_item<2> item) {
        causal_conv1d_fwd_kernel<T, TS, Width, YAligned64, true, SmallGrf, false>(
            item, a, sg_per_wg, bd, v, GateCopy<T>{}, 0);
      }});
    }
  } else {
    // (tiles, channel groups): the channel group stays fastest in dispatch order.
    const sycl::nd_range<2> nd{sycl::range<2>(groups[1] + copy_rows, groups[0]) * local, local};
    if constexpr (Gates) {
      deepklox::nd_launch<Name>(queue, nd, KernelWithProps{props, [=](sycl::nd_item<2> item) {
        causal_conv1d_fwd_kernel<T, TS, Width, YAligned64, false, SmallGrf, true>(
            item, a, sg_per_wg, FwdBands{}, v, g, conv_groups);
      }});
    } else {
      deepklox::nd_launch<Name>(queue, nd, KernelWithProps{props, [=](sycl::nd_item<2> item) {
        causal_conv1d_fwd_kernel<T, TS, Width, YAligned64, false, SmallGrf, false, ShortGrid>(
            item, a, sg_per_wg, FwdBands{}, v, GateCopy<T>{}, 0);
      }});
    }
  }
}

template <class T, class TS, int Width, int SeqPerSg>
void launch_update_n(sycl::queue& queue, CausalConv1dUpdateArguments<T, TS> const& args) {
  const int blocks = args.dim / kChanPerBlock;
  const int sg_per_wg = sg_per_wg_for(args.dim);
  const sycl::range<2> local(1, static_cast<size_t>(sg_per_wg * kSubGroupSize));
  const sycl::range<2> groups((args.batch_size + SeqPerSg - 1) / SeqPerSg,
                              (blocks + sg_per_wg - 1) / sg_per_wg);
  const auto props = make_kernel_props<kUpdateGrf>();
  const auto a = args;
  deepklox::nd_launch<CausalConv1dUpdateKernel<T, TS, Width, SeqPerSg>>(
      queue, sycl::nd_range<2>{groups * local, local},
      KernelWithProps{props, [=](sycl::nd_item<2> item) {
        causal_conv1d_update_kernel<T, TS, Width, SeqPerSg>(item, a, sg_per_wg);
      }});
}

/// Sequences per decode sub-group. A bf16 state gains from four round trips in
/// flight per thread once the batch fills the grid (B >= 16); below that, or with
/// a float state (twice the bytes per trip), one sequence per sub-group is faster.
constexpr int kDecodeSeqPerSg = 4;
constexpr int kDecodeMultiSeqMinBatch = 16;

template <class T, class TS, int Width>
void launch_update(sycl::queue& queue, CausalConv1dUpdateArguments<T, TS> const& args) {
  if constexpr (Width == kSingleTokenWidth && kSingleTokenTypes<T, TS>) {
    if (single_token_fits(args)) return launch_update_single_token(queue, args);
  }
  if constexpr (!std::is_same_v<TS, float>) {
    if (args.batch_size >= kDecodeMultiSeqMinBatch)
      return launch_update_n<T, TS, Width, kDecodeSeqPerSg>(queue, args);
  }
  launch_update_n<T, TS, Width, 1>(queue, args);
}

}  // namespace detail

/* ---------------------------------------------------------------------------
 * Public entry points
 * ------------------------------------------------------------------------- */

/// kY = YStore::kAligned64 additionally requires every y segment to be 64 B-aligned.
template <YStore kY = YStore::kAligned64, class T, class TS>
inline cutlass::Status causal_conv1d_validate(CausalConv1dFwdArguments<T, TS> const& a) {
  static_assert(sizeof(T) == 2, "16-bit activations only (d32 block2D = 32 channels)");
  static_assert(kStateTypeSupported<T, TS>, "conv state must be the activation type or float");
  using namespace detail;
  if (!common_ok(a.dim, a.width, a.weight_tap_major, a.bias)) return cutlass::Status::kErrorInvalidProblem;
  if (a.batch_size <= 0 || a.total_tokens < 0 || a.query_start_loc == nullptr)
    return cutlass::Status::kErrorInvalidProblem;
  if (!segments_ok<T>(a.x, a.dim, a.total_tokens) ||
      !segments_ok<T>(a.y, a.dim, a.total_tokens) ||
      !segments_disjoint(a.x, a.y))
    return cutlass::Status::kErrorInvalidProblem;
  if (kY == YStore::kAligned64 && !y_aligned64(a.y)) return cutlass::Status::kErrorInvalidProblem;
  if (a.conv_states.ptr != nullptr) {
    if (!state_ok(a.conv_states, a.dim)) return cutlass::Status::kErrorInvalidProblem;
  } else if (a.has_initial_state != nullptr || a.has_initial_state_default) {
    return cutlass::Status::kErrorInvalidProblem;  // history requested with no pool to read it from
  }
  return cutlass::Status::kSuccess;
}

template <class T, class TS>
inline cutlass::Status causal_conv1d_validate(CausalConv1dUpdateArguments<T, TS> const& a) {
  static_assert(sizeof(T) == 2, "16-bit activations only (d32 block2D = 32 channels)");
  static_assert(kStateTypeSupported<T, TS>, "conv state must be the activation type or float");
  using namespace detail;
  if (!common_ok(a.dim, a.width, a.weight_tap_major, a.bias)) return cutlass::Status::kErrorInvalidProblem;
  if (a.batch_size <= 0) return cutlass::Status::kErrorInvalidProblem;
  if (!segments_ok<T>(a.x, a.dim, a.batch_size) || !segments_ok<T>(a.y, a.dim, a.batch_size) ||
      !segments_disjoint(a.x, a.y))
    return cutlass::Status::kErrorInvalidProblem;
  if (!state_ok(a.conv_state, a.dim)) return cutlass::Status::kErrorInvalidProblem;
  return cutlass::Status::kSuccess;
}

namespace detail {

template <YStore kY, bool Gates, class T, class TS>
inline cutlass::Status run_fwd(sycl::queue& queue, CausalConv1dFwdArguments<T, TS> const& args,
                               GateCopy<T> const& gates) {
  const cutlass::Status st = causal_conv1d_validate<kY>(args);
  if (st != cutlass::Status::kSuccess) return st;
  return detail::dispatch_width(args.width, [&](auto w) {
    constexpr int W = decltype(w)::value;
    if (args.total_tokens == 0) return;  // every sequence is empty: nothing to write
    if constexpr (W == detail::kSingleTokenWidth && std::is_same_v<T, TS>) {
      if (detail::single_token_fits(args))
        return detail::launch_fwd_single_token<Gates>(queue, args, gates);
    }
    constexpr bool kAligned = kY == YStore::kAligned64;
    detail::FwdBands bands;
    const bool multi_band = detail::fwd_bands(args, bands) > 1;
    const bool segmented = args.x.count > 1 || args.y.count > 1;
    /* Shorter than a tile on average: most tiles have only a few valid rows, so
     * compute only those (that code is slower on full tiles). At least
     * kLongSeqMinTiles tiles on average: keep the state write off the tiles past
     * a sequence's first. Otherwise neither. */
    const int64_t tokens = args.total_tokens;
    const int64_t batch  = args.batch_size;
    const detail::FwdVariant variant =
        tokens < int64_t(detail::kPosPerTile) * batch ? detail::FwdVariant::kShortTiles
        : tokens >= int64_t(detail::kLongSeqMinTiles) * detail::kPosPerTile * batch
            ? detail::FwdVariant::kLongSequences
            : detail::FwdVariant::kDefault;
    auto launch = [&](auto small_grf) {
      constexpr bool kSmall = decltype(small_grf)::value;
      // The unbanded SmallGrf kernel assumes single-buffer x and y (pick_segment).
      const bool multi = multi_band || (kSmall && segmented);
      multi ? detail::launch_fwd<T, TS, W, kAligned, true, kSmall, Gates>(queue, args, bands,
                                                                          variant, gates)
            : detail::launch_fwd<T, TS, W, kAligned, false, kSmall, Gates>(queue, args, bands,
                                                                           variant, gates);
    };
    if constexpr (W <= detail::kSmallGrfMaxWidth<TS>) {
      if (variant == detail::FwdVariant::kShortTiles) {
        if constexpr (!Gates && W == 4 && kAligned && detail::kSingleTokenTypes<T, TS>) {
          // Split the channel axis only when it yields at least two full groups
          // per tile and the default grid (including padding tiles) is small.
          if (batch <= detail::kShortGridMaxBatch && tokens > batch &&
              args.x.count == 1 &&
              args.dim >= 2 * detail::kShortGridChannelsPerWg &&
              detail::fwd_groups(args.dim, args.total_tokens, args.batch_size)
                      .size() <= detail::kShortGridMaxBaseGroups) {
            return detail::launch_fwd<T, TS, W, true, false, true, false, true>(queue, args, {},
                                                                                variant, gates);
          }
        }
        launch(std::true_type{});
        return;
      }
    }
    launch(std::false_type{});
  });
}

}  // namespace detail

/// causal_conv1d_fn. One submit: the convolution, and (when conv_states is set)
/// the state write-back. kY picks the y store; see YStore.
template <YStore kY = YStore::kAligned64, class T, class TS>
inline cutlass::Status causal_conv1d_fwd(sycl::queue& queue,
                                         CausalConv1dFwdArguments<T, TS> const& args) {
  return detail::run_fwd<kY, false>(queue, args, GateCopy<T>{});
}

/// causal_conv1d_fwd that also runs `gates` (see GateCopy) in the same submit.
template <YStore kY = YStore::kAligned64, class T, class TS>
inline cutlass::Status causal_conv1d_fwd(sycl::queue& queue,
                                         CausalConv1dFwdArguments<T, TS> const& args,
                                         GateCopy<T> const& gates) {
  if (gates.src == nullptr || gates.dst == nullptr || gates.heads <= 0 ||
      gates.row_elems < 2 * int64_t(gates.heads))
    return cutlass::Status::kErrorInvalidProblem;
  return detail::run_fwd<kY, true>(queue, args, gates);
}

/// causal_conv1d_update: one token per sequence, conv_state rolled in place.
template <class T, class TS>
inline cutlass::Status causal_conv1d_update(sycl::queue& queue,
                                            CausalConv1dUpdateArguments<T, TS> const& args) {
  const cutlass::Status st = causal_conv1d_validate(args);
  if (st != cutlass::Status::kSuccess) return st;
  return detail::dispatch_width(args.width, [&](auto w) {
    detail::launch_update<T, TS, decltype(w)::value>(queue, args);
  });
}

/// [dim, W] -> tap-major [W, dim]. Run once per weight tensor.
template <class Tin, class T>
inline cutlass::Status causal_conv1d_prepare_weights(sycl::queue& queue,
                                                     ConvWeightPrepArguments<Tin, T> const& args) {
  if (args.dim <= 0 || args.width < kMinWidth || args.width > kMaxWidth ||
      args.weight == nullptr || args.weight_tap_major == nullptr ||
      !detail::aligned64(args.weight_tap_major))
    return cutlass::Status::kErrorInvalidProblem;
  constexpr int kChanPerGroup = 64;
  const sycl::range<2> local(1, kChanPerGroup);
  const sycl::range<2> groups(args.width, (args.dim + kChanPerGroup - 1) / kChanPerGroup);
  const auto a = args;
  deepklox::nd_launch<detail::CausalConv1dPrepWeightsKernel<Tin, T>>(
      queue, sycl::nd_range<2>{groups * local, local},
      [=](sycl::nd_item<2> item) { detail::causal_conv1d_prep_weights_kernel<Tin, T>(item, a); });
  return cutlass::Status::kSuccess;
}

/// One work-group that does nothing: the launch + timing floor.
inline void causal_conv1d_empty(sycl::queue& queue) {
  deepklox::nd_launch<detail::CausalConv1dEmptyKernel>(
      queue,
      sycl::nd_range<1>{sycl::range<1>(detail::kSubGroupSize), sycl::range<1>(detail::kSubGroupSize)},
      [=](sycl::nd_item<1> item) { detail::causal_conv1d_empty_kernel(item); });
}

}  // namespace deepklox::causal_conv1d

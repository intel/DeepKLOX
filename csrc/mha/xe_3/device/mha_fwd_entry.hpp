/****************************************************************************************************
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
 ***************************************************************************************************/
/*! \file
    \brief Entry point helpers of the Xe FMHA forward API: they select the data format and the
    configuration an entry point chooses for FmhaFwdArguments, prepare and run the launch, and split
    the build of one entry point into one translation unit per data format.
*/
#pragma once

#include <memory>

#include "cutlass/cutlass.h"

#include "mha_fwd_arguments.hpp"
#include "kernel/mha_fwd_tile_scheduler.hpp"
#include "utils/mha_port.hpp"

#include "device/mha_fwd_dispatch.hpp"
#include "device/mha_fwd_config.hpp"

namespace MHA_NAMESPACE::device::detail {

using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////
// Entry point helpers. `select(visit)` calls visit(Config{}) or visit(Config{}, Schedule{}) with
// the XeFmhaFwdConfig (and XeFmhaFwdSchedule) an entry point chooses for the arguments it was
// given. Without a schedule the individual tile scheduler is used.
/////////////////////////////////////////////////////////////////////////////////////////////////

// Tile scheduler selected along with a configuration. DisableGqaKVPrefetch < 0 keeps the
// configuration's default GQA KV prefetch policy; BlhdLayout identifies NHD (BLHD) tensors
// (independently of variable-length mode). DecodeVarLen retains decode validation and padding
// masks when an ordinary scheduler is selected.
template <class Scheduler_, int DisableGqaKVPrefetch_ = -1, bool BlhdLayout_ = false,
          bool DecodeVarLen_ = false>
struct XeFmhaFwdSchedule {
  using Scheduler = Scheduler_;
  static constexpr int DisableGqaKVPrefetch = DisableGqaKVPrefetch_;
  static constexpr bool BlhdLayout = BlhdLayout_;
  static constexpr bool DecodeVarLen = DecodeVarLen_;
};

// KV tile size of the selected configuration; the default page size is a multiple of it.
template <class Select>
int fmha_fwd_kv_tile_size(Select&& select) {
  return select([](auto config, auto...) { return decltype(config)::kKvTileSize; });
}

template <bool isVarLen, bool PagedKVOnly = false, bool FastExp = false, class Config,
          class Schedule = XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>>
cutlass::Status fmha_fwd_make_operation(Config, FmhaFwdArguments const& args,
                                        std::unique_ptr<FmhaFwdOperation>& operation,
                                        Schedule = {}) {
  using Scheduler = typename Schedule::Scheduler;
  constexpr bool DisableGqaKVPrefetch = Schedule::DisableGqaKVPrefetch < 0
      ? Config::kDisableGqaKVPrefetch
      : Schedule::DisableGqaKVPrefetch != 0;
  constexpr bool DisableSplitKVPrefetch = Schedule::DisableGqaKVPrefetch > 0;
  return Config::template make_operation<isVarLen, Scheduler, DisableGqaKVPrefetch,
                       Schedule::BlhdLayout, PagedKVOnly, DisableSplitKVPrefetch,
                       Schedule::DecodeVarLen, FastExp>(args, operation);
}

// Builds the launch of the selected configuration in `operation`.
template <bool isVarLen, bool PagedKVOnly = false, bool FastExp = false, class Select>
cutlass::Status fmha_fwd_prepare(FmhaFwdArguments const& args, Select&& select,
                                 std::unique_ptr<FmhaFwdOperation>& operation) {
  return select([&](auto config, auto... schedule) {
    if constexpr (isVarLen && sizeof...(schedule) == 0) {
      if (fmha_blhd_layout(args)) {
        using Scheduler = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>;
        return fmha_fwd_make_operation<isVarLen, PagedKVOnly, FastExp>(
            config, args, operation, XeFmhaFwdSchedule<Scheduler, -1, true>{});
      }
    }
    return fmha_fwd_make_operation<isVarLen, PagedKVOnly, FastExp>(config, args, operation, schedule...);
  });
}

// Selects the format from args.dtype_q / args.dtype_kv / args.mma_dtype among `formats`, then
// prepares the launch of the configuration `select_for(Format{}, visit)` chooses, runs it on
// args.queue and waits. Returns 0 on success and -1 otherwise.
template <bool isVarLen, bool PagedKVOnly = false, bool FastExp = false, class Formats, class SelectFor>
int fmha_fwd_run(Formats formats, FmhaFwdArguments const& args, SelectFor&& select_for) {
  return fmha_dispatch_dtype(formats, args.dtype_q, args.dtype_kv, args.mma_dtype, [&](auto format) {
    std::unique_ptr<FmhaFwdOperation> operation;
    auto select = [&](auto&& visit) { return select_for(format, visit); };
    if (fmha_fwd_prepare<isVarLen, PagedKVOnly, FastExp>(args, select, operation) != cutlass::Status::kSuccess) {
      return -1;
    }
    operation->run();
    MHA_NAMESPACE::sync_after_launch(*args.queue);
    return 0;
  }, args.error_message);
}

// fmha_fwd_run() over `formats` with the configurations of the entry point selector `Select`.
template <bool isVarLen, class Select, bool PagedKVOnly = false, bool FastExp = false, class Formats>
int fmha_fwd_run_select(Formats formats, FmhaFwdArguments const& args) {
  return fmha_fwd_run<isVarLen, PagedKVOnly, FastExp>(formats, args, [&](auto format, auto&& visit) {
    return Select::template select<decltype(format)>(args, visit);
  });
}

// Runs `Select` restricted to the Part-th format of Select::Formats. Parts past the end of the
// list are never dispatched to and return -1.
template <bool isVarLen, class Select, int Part, bool PagedKVOnly = false, bool FastExp = false>
int fmha_fwd_run_part(FmhaFwdArguments const& args) {
  using Formats = FormatList<typename Select::Formats>;
  if constexpr (Part < Formats::size) {
    using Format = typename Formats::template at<Part>;
    return fmha_fwd_run_select<isVarLen, Select, PagedKVOnly, FastExp>(dtype::List<Format>{}, args);
  } else {
    return -1;
  }
}

} // namespace MHA_NAMESPACE::device::detail

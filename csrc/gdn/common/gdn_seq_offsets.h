/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

#include <ATen/ATen.h>

#include "../../namespace_config.h"

namespace FLASH_NAMESPACE {

/* What the host knows about a packed batch's sequence offsets. */
struct HostSeqOffsets {
  bool from_host = false; // the offsets were read on the host
  bool bounds_ok = true;  // from 0 to total_tokens, nondecreasing
  // Longest sequence; -1 if unknown or one is empty.
  int64_t max_seqlen = -1;
  // Longest sequence, empty ones allowed; -1 if unknown.
  int64_t longest_seqlen = -1;
  // Lengths each rounded up to chunk_size; -1 if unknown.
  int64_t chunk_padded_total = -1;
};

// One walk over num_seqs + 1 host offsets.
inline HostSeqOffsets summarize_seq_offsets(const int64_t *bounds,
                                            int64_t num_seqs,
                                            int64_t total_tokens,
                                            int64_t chunk_size) {
  HostSeqOffsets s;
  s.from_host = true;
  s.bounds_ok = bounds[0] == 0 && bounds[num_seqs] == total_tokens;
  int64_t shortest = total_tokens;
  int64_t longest = 0;
  int64_t padded = 0;
  for (int64_t i = 0; i < num_seqs && s.bounds_ok; ++i) {
    // Range-check before subtracting so extreme values cannot overflow.
    s.bounds_ok = bounds[i + 1] >= bounds[i] && bounds[i + 1] <= total_tokens;
    if (!s.bounds_ok)
      break;
    const int64_t len = bounds[i + 1] - bounds[i];
    shortest = std::min(shortest, len);
    longest = std::max(longest, len);
    padded += (len + chunk_size - 1) / chunk_size * chunk_size;
  }
  if (s.bounds_ok) {
    s.max_seqlen = shortest >= 1 ? longest : -1;
    s.longest_seqlen = longest;
    s.chunk_padded_total = padded;
  }
  return s;
}

/* offsets_cpu, when given, must equal the device offsets; it is checked for
 * shape and bounds. Without it a batch of several sequences is unknown
 * (from_host false); one sequence spans total_tokens either way. */
inline HostSeqOffsets
read_host_seq_offsets(const std::optional<at::Tensor> &offsets_cpu,
                      int64_t num_seqs, int64_t total_tokens,
                      int64_t chunk_size) {
  HostSeqOffsets s;
  if (offsets_cpu.has_value()) {
    TORCH_CHECK(offsets_cpu->is_cpu() && offsets_cpu->dim() == 1 &&
                    offsets_cpu->numel() == num_seqs + 1 &&
                    (offsets_cpu->scalar_type() == at::kLong ||
                     offsets_cpu->scalar_type() == at::kInt),
                "the host copy of the sequence offsets must be an int32 or "
                "int64 1-D CPU tensor of num_seqs + 1 entries");
    const auto host = offsets_cpu->to(at::kLong).contiguous();
    // One sequence spans total_tokens whatever the host copy ends at.
    const int64_t one_seq[2] = {0, total_tokens};
    s = summarize_seq_offsets(num_seqs == 1 ? one_seq
                                            : host.const_data_ptr<int64_t>(),
                              num_seqs, total_tokens, chunk_size);
  }
  if (num_seqs == 1 && s.bounds_ok) {
    s.max_seqlen = total_tokens;
    s.longest_seqlen = total_tokens;
  }
  return s;
}

} // namespace FLASH_NAMESPACE

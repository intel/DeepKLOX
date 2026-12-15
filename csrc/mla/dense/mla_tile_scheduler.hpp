/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.h"

namespace cutlass::fmha::kernel {

struct MlaDecodeTileScheduler {
  struct Params {
    dim3 grid;
    FastDivmod divmod_num_k_heads;
    FastDivmod divmod_batch;
    int num_kv_splits_ = -1;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  MlaDecodeTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      KernelHardwareInfo hw_info,
      TileShape const& tile_shape,
      const int& num_kv_splits = -1) {
    using namespace cute;

    int num_q_heads_per_hk = shape.num_heads_q / shape.num_heads_kv;

    dim3 grid(
        size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),  // V
        size(ceil_div(shape.seq_len_qo * num_q_heads_per_hk, get<0>(tile_shape))),    // Q
        size(shape.batch * shape.num_heads_kv));  // (h,b) -- split later
    int num_heads_kv = shape.num_heads_kv;
    if (num_kv_splits > 1) {
      grid.z *= num_kv_splits;
    }
    // std::cout << "TileScheduler grid: (" << grid.x << ", " << grid.y << ", " << grid.z
    //           << ") for shape (b=" << shape.batch << ", hq=" << shape.num_heads_q
    //           << ", hk=" << shape.num_heads_kv << ", v=" << shape.head_size_vo
    //           << ") with num_kv_splits=" << num_kv_splits << std::endl;
    return Params{grid, {num_heads_kv}, {shape.batch * num_heads_kv}, num_kv_splits};
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() { return valid_; }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int idx_kv_split = static_cast<int>(BlockIdxZ());
    int head_k = 0, idx_b = 0;

    if (params.num_kv_splits_ > 1) {
      params.divmod_batch(idx_kv_split, idx_b, idx_kv_split);
      params.divmod_num_k_heads(idx_b, head_k, idx_b);
      return make_coord(BlockIdxY(), BlockIdxX(), head_k, idx_b, idx_kv_split);
    }

    idx_b = idx_kv_split;
    params.divmod_num_k_heads(idx_b, head_k, idx_b);
    return make_coord(BlockIdxY(), BlockIdxX(), head_k, idx_b, (int)-1);
  }

  CUTLASS_DEVICE
  MlaDecodeTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

} // namespace cutlass::fmha::kernel

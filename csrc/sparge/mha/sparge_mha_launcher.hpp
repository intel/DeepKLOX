/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Block-sparse XE3 MHA prefill launcher.
 *
 * Turns the caller's route metadata into the mainloop's per-work-group tile
 * view and launches the forked kernel. All block-sparse code lives under
 * csrc/sparge/; the dense FMHA sources are only read, never modified.
 *
 * Q/K/V are packed varlen [total, H, D]; each (batch, q head, BLK_Q query
 * block) row attends only the K route blocks listed in its metadata row (see
 * csrc/sparge/block_sparse_ktile.hpp). Non-paged, no sink, no block scale.
 **************************************************************************************************/
#pragma once

#include <torch/extension.h>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "flash.h"
#include "utils.h"

// Launch helper only; nothing in this file instantiates a dense kernel.
#include "mha/xe_3/device/mha_fwd_launch.hpp"

#include "sparge/block_sparse_ktile.hpp"
#include "sparge/mha/sparge_mha_port.hpp"
#include "sparge/mha/sparge_mha_prefill.hpp"

namespace deepklox::sparge::mha {

// Runs one block-sparse prefill call; `sparse` is the route metadata built by
// the Python layer for this head dimension and causality's BLK_Q / BLK_K.
template <typename Element, int HeadDim, bool Causal>
void run_block_sparse_prefill(sycl::queue& queue,
                              FLASH_NAMESPACE::Flash_mha_params const& args,
                              deepklox::block_sparse::SparseKVParams const& sparse,
                              at::TensorOptions const& byte_options) {
  constexpr bool kIsBf16 = cute::is_same_v<Element, cutlass::bfloat16_t>;
  using Tile = BlockSparseTile<HeadDim, Causal, kIsBf16>;
  using ProblemShapeType = SPARGE_MHA_NAMESPACE::kernel::FMHAProblemShape<true>;

  using Config = BlockSparseConfig<
      ProblemShapeType, Tile, Causal, Element,
      Stride<int, _1, int, int>,   // Q
      Stride<int, _1, int, int>,   // K
      Stride<_1, int, int, int>,   // V
      Stride<int, _1, int, int>,   // O
      Stride<_1, int, int, int>,   // scale Q
      Stride<_1, int, int, int>,   // scale K
      Stride<_1, int, int, int>>;  // scale V

  using FMHAKernel = typename Config::BlockSparseKernel;

  int const num_heads_q = int(args.num_heads_q);
  int const batch = int(args.batch_size);

  // Varlen problem shape: every sequence keeps its own Q/K lengths.
  ProblemShapeType shape;
  shape.batch = batch;
  shape.num_heads_q = num_heads_q;
  shape.num_heads_kv = int(args.num_heads_k);
  shape.head_size_qk = int(args.head_size);
  shape.head_size_vo = int(args.v_head_size);
  shape.seq_len_qo = SPARGE_MHA_NAMESPACE::collective::VariableLength{int(args.max_queries)};
  shape.seq_len_kv = SPARGE_MHA_NAMESPACE::collective::VariableLength{int(args.max_keys)};
  shape.seq_len_kv_cache = SPARGE_MHA_NAMESPACE::collective::VariableLength{0};
  shape.seq_len_qo.cumulative_length = static_cast<int*>(args.cu_seqlens_q);
  shape.seq_len_kv.cumulative_length = static_cast<int*>(args.cu_seqlens_k);
  shape.seq_len_kv_cache.cumulative_length = nullptr;

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

  typename FMHAKernel::Arguments arguments{
      {shape,
       static_cast<Element const*>(args.q),
       Stride<int, _1, int, int>(int(args.q_stride_seq), _1{}, int(args.q_stride_heads), 0),
       static_cast<Element const*>(args.k_cache),
       Stride<int, _1, int, int>(int(args.k_stride_seq), _1{}, int(args.k_stride_heads), 0),
       static_cast<Element const*>(args.v_cache),
       Stride<_1, int, int, int>(_1{}, int(args.v_stride_seq), int(args.v_stride_heads), 0),
       static_cast<Element*>(args.out),
       Stride<int, _1, int, int>(int(args.o_stride_seq), _1{}, int(args.o_stride_heads), 0),
       1.f, 1.f, 1.f,
       nullptr, Stride<_1, int, int, int>{},
       nullptr, Stride<_1, int, int, int>{},
       nullptr, Stride<_1, int, int, int>{},
       32,
       static_cast<float*>(args.softmax_lse),
       int(args.lse_stride)},
      {args.sm_scale, nullptr, 0, nullptr, nullptr, nullptr, 0, sparse},
      {},
      hw_info};

  TORCH_CHECK(FMHAKernel::can_implement(arguments),
              "block-sparse XE3 MHA prefill: kernel cannot implement the problem "
              "shape (check the route metadata against BLK_Q/BLK_K)");
  size_t const workspace_size = FMHAKernel::get_workspace_size(arguments);
  at::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    workspace = at::empty({int64_t(workspace_size)}, byte_options);
    workspace_ptr = workspace.data_ptr();
  }
  auto const status = FMHAKernel::initialize_workspace(arguments, workspace_ptr);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "block-sparse XE3 MHA prefill: workspace initialization failed");
  auto params = FMHAKernel::to_underlying_arguments(arguments, workspace_ptr);
  MHA_NAMESPACE::device::detail::fmha_launch_kernel<FMHAKernel>(params, queue);
}

}  // namespace deepklox::sparge::mha

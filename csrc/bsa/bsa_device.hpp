/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * BSA (block-sparse BSA, FP8 E4M3) device helpers for DeepKloX: fused
 * BF16-to-E4M3 quantize + pad-to-128 kernel, router pooling kernel (both
 * ported from the SageAttention V3 Hybrid device header / bridge), and the
 * BSA launch wrapper. Unlike sycl_hybrid::launch_fmha this omits the
 * grf_size<512> kernel property: the BSA source runner compiles it out for
 * SYCL_INTEL_TARGET == 35 (oneAPI 2026.1 rejects it), and DeepKloX already
 * bakes -cl-intel-512-GRF-per-thread into the device-link options.
 **************************************************************************************************/
#pragma once

#include <cstdint>
#include <ATen/ATen.h>
#include "namespace_config.h"
#include "sycl_launch.h"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"

namespace FLASH_NAMESPACE::bsa {

using namespace cute;

constexpr int kHeadDim = 128;
// BSA metadata unit: one sparse block covers 128 KV rows and indexes one
// 128-row Q tile (SparseBlockSize == BLK_Q in the vendored mainloop).
constexpr int kBlockSize = 128;
constexpr float kE4M3Max = 448.0f;

// SYCL kernel names need external linkage (anonymous-namespace names make the
// device compiler emit per-launch-site KernelInfo<> redefinitions) - same
// convention as the v3_hybrid bridge.
template <bool Aligned>
class BsaQuantizePadKernel;
template <int BlockTokens, bool Aligned>
class BsaPoolKernel;

// ---------------------------------------------------------------------------
// E4M3 quantizers (ported from csrc/sageattn/v3_hybrid/sageattn_v3_hybrid_device.hpp;
// provenance there: sycl-tla-inner examples/56). A power-of-two per-tensor
// scale keeps quantization an exponent shift with RNE.
// ---------------------------------------------------------------------------
CUTLASS_DEVICE
uint8_t round_shift_right_rne(uint32_t value, int shift) {
  if (shift <= 0) {
    return uint8_t(value << -shift);
  }
  if (shift >= 32) {
    return 0;
  }
  uint32_t const truncated = value >> shift;
  uint32_t const remainder = value & ((uint32_t(1) << shift) - 1);
  uint32_t const halfway = uint32_t(1) << (shift - 1);
  return uint8_t(truncated +
                 (remainder > halfway ||
                  (remainder == halfway && (truncated & 1))));
}

CUTLASS_DEVICE
uint8_t quantize_bf16_e4m3_rne(uint16_t bits, int scale_exponent) {
  uint8_t const sign = uint8_t((bits >> 8) & 0x80);
  int source_exponent = int((bits >> 7) & 0xff);
  uint32_t mantissa = bits & 0x7f;

  int exponent;
  if (source_exponent == 0) {
    if (mantissa == 0) {
      return sign;
    }
    int const leading_bit = 31 - sycl::clz(mantissa);
    exponent = leading_bit - 133 - scale_exponent;
    mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
  } else {
    exponent = source_exponent - 127 - scale_exponent;
  }

  uint8_t magnitude;
  if (exponent >= -6) {
    magnitude = uint8_t((exponent + 7) << 3) | uint8_t(mantissa >> 4);
    uint32_t const remainder = mantissa & 0xf;
    magnitude = uint8_t(magnitude +
                        (remainder > 8 ||
                         (remainder == 8 && (magnitude & 1))));
  } else {
    magnitude = round_shift_right_rne(128 + mantissa, -(exponent + 2));
  }
  return uint8_t(sign | magnitude);
}

// Element pitches of a BF16 QKV source in (sequence, head_dim, head) mode
// order (head_dim pitch is always 1 - validated at the bridge entry). Same
// role as sycl_hybrid::HybridSourceStrides.
struct BsaSourceStrides {
  int s0, s1, s2;
};

// ---------------------------------------------------------------------------
// Fused quantize + pad. ONE launch produces all three packed E4M3 operands
// [1, H, round_up(S,128), 128]; rows >= S get code 0x00 (the sparse remainder
// mask zeroes tail probabilities anyway, and the tail rows of a 128-padded
// buffer are exactly what the kernel's block-2D reads may touch).
// scale_exp[operand] is the base-2 exponent of that operand's per-tensor
// DEQUANT scale: stored code = bf16 value / 2^scale_exp.
//
// Work item = one 8-element head_dim vector of one operand/head/row.
// Operands are laid out operand-major with PER-OPERAND row counts (Q may be
// shorter than K/V for rectangular Sq x Skv attention):
//   linear in [0, H*pad[0]*16)                      -> Q
//   linear in [H*pad[0]*16, +H*pad[1]*16)           -> K
//   remainder                                       -> V
// Destination address (operand-major, then head, then padded row) is a packed
// u64 per vector; source reads follow the caller's layout pitches (Q/K walk
// (sequence, head), V likewise - all three operands are stored packed HND, so
// only the SOURCE side carries NHD/sliced strides).
// ---------------------------------------------------------------------------
struct BsaQuantizePadArgs {
  uint64_t* dst[3];
  bfloat16_t const* src[3];
  BsaSourceStrides src_stride[3];
  int scale_exp[3];
  int heads;
  int sequence[3];  // logical rows: Q, K, V
  int padded[3];    // round_up(sequence, 128) per operand
};

template <bool Aligned>
struct BsaQuantizePadFunctor {
  BsaQuantizePadArgs a;
  size_t items;

  static constexpr int kVec = 8;  // head_dim elements per work item
  static constexpr int kVecsPerRow = kHeadDim / kVec;

  void operator()(sycl::nd_item<1> item) const {
    if (item.get_global_id(0) >= items) return;
    sycl::id<1> const id = item.get_global_id();
    size_t const vph[3] = {size_t(a.padded[0]) * kVecsPerRow,
                           size_t(a.padded[1]) * kVecsPerRow,
                           size_t(a.padded[2]) * kVecsPerRow};
    size_t const vpo[3] = {vph[0] * a.heads, vph[1] * a.heads,
                           vph[2] * a.heads};
    size_t linear = id[0];
    int operand = 0;
    if (linear >= vpo[0]) {
      linear -= vpo[0];
      operand = 1;
      if (linear >= vpo[1]) {
        linear -= vpo[1];
        operand = 2;
      }
    }
    size_t rest = linear;
    size_t const vectors_per_head = vph[operand];
    int const head = int(rest / vectors_per_head);
    rest %= vectors_per_head;
    size_t const row = rest / kVecsPerRow;
    int const d = int(rest % kVecsPerRow) * kVec;

    uint64_t packed = 0;
    if (row < size_t(a.sequence[operand])) {
      BsaSourceStrides const& st = a.src_stride[operand];
      size_t const src_index =
          row * size_t(st.s0) + d + size_t(head) * st.s2;
      bfloat16_t const* source = a.src[operand];
      int const exponent = a.scale_exp[operand];
      if constexpr (Aligned) {
        uint64_t const lo =
            *reinterpret_cast<uint64_t const*>(source + src_index);
        uint64_t const hi =
            *reinterpret_cast<uint64_t const*>(source + src_index + 4);
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          packed |= uint64_t(quantize_bf16_e4m3_rne(
                      uint16_t(lo >> (i * 16)), exponent))
                    << (i * 8);
        }
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          packed |= uint64_t(quantize_bf16_e4m3_rne(
                      uint16_t(hi >> (i * 16)), exponent))
                    << ((i + 4) * 8);
        }
      } else {
        // A sliced view can put the token pitch off the 8 B boundary; the
        // scalar path stays legal for every accepted stride.
        CUTE_UNROLL
        for (int i = 0; i < kVec; ++i) {
          packed |= uint64_t(quantize_bf16_e4m3_rne(
                      source[src_index + i].storage, exponent))
                    << (i * 8);
        }
      }
    }
    a.dst[operand][((size_t(head) * a.padded[operand] + row) * kVecsPerRow) +
                  (d / kVec)] = packed;
  }
};

// One launch quantizes + pads all three operands.
template <bool Aligned>
inline void bsa_quantize_pad_from_bf16(sycl::queue& queue,
                                       BsaQuantizePadArgs const& args) {
  size_t const items =
      size_t(args.heads) * (args.padded[0] + args.padded[1] + args.padded[2]) *
      (kHeadDim / BsaQuantizePadFunctor<Aligned>::kVec);
  deepklox::nd_launch_1d<BsaQuantizePadKernel<Aligned>>(
      queue, items, BsaQuantizePadFunctor<Aligned>{args, items});
}

// ---------------------------------------------------------------------------
// Router pooling (ported from the hybrid bridge's sparse_pool_blocks):
// pooled[head, block, d] = mean of the source over one BlockTokens block.
// One work item owns 8 contiguous head_dim elements of one block and walks
// the tokens. Block size 128 for BOTH operands matches the BSA metadata unit.
// ---------------------------------------------------------------------------
struct alignas(16) BsaPoolVec8 {
  uint16_t v[8];
};

template <int BlockTokens, bool Aligned>
inline at::Tensor bsa_pool_blocks(sycl::queue& queue,
                                  bfloat16_t const* source,
                                  BsaSourceStrides src, int heads,
                                  int sequence,
                                  at::TensorOptions const& float_options) {
  int const blocks = cute::ceil_div(sequence, BlockTokens);
  int const vectors = kHeadDim / 8;
  at::Tensor pooled = at::empty({heads, blocks, kHeadDim}, float_options);
  float* destination = pooled.data_ptr<float>();
  size_t const work_items = size_t(heads) * blocks * vectors;
  struct Kernel {
    bfloat16_t const* source;
    BsaSourceStrides src;
    int sequence;
    int blocks;
    int vectors;
    float* destination;
    size_t work_items;

    void operator()(sycl::nd_item<1> item) const {
        if (item.get_global_id(0) >= work_items) return;
        size_t const linear = item.get_global_id(0);
        int const vector_index = int(linear % vectors);
        size_t const row = linear / vectors;
        int const block = int(row % blocks);
        int const head = int(row / blocks);
        int const begin = block * BlockTokens;
        int const end = sycl::min(begin + BlockTokens, sequence);
        int const d = vector_index * 8;
        float sum[8] = {};
        for (int token = begin; token < end; ++token) {
          int64_t const offset =
              token * int64_t(src.s0) + d + int64_t(head) * src.s2;
          if constexpr (Aligned) {
            BsaPoolVec8 const values =
                *reinterpret_cast<BsaPoolVec8 const*>(source + offset);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < 8; ++i) {
              sum[i] += float(bfloat16_t::bitcast(values.v[i]));
            }
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < 8; ++i) {
              sum[i] += float(bfloat16_t::bitcast(source[offset + i].storage));
            }
          }
        }
        float const inv = 1.0f / float(end - begin);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) {
          destination[(int64_t(head) * blocks + block) * kHeadDim + d + i] =
              sum[i] * inv;
        }
    }
  };
  deepklox::nd_launch_1d<BsaPoolKernel<BlockTokens, Aligned>>(
      queue, work_items,
      Kernel{source, src, sequence, blocks, vectors, destination, work_items});
  return pooled;
}

// ---------------------------------------------------------------------------
// BSA launch. Clone of sycl_hybrid::launch_fmha minus grf_size<512> (the
// BSA source runner drops the property for target 35; 512-GRF still applies
// through the module-wide device-link internal option).
// ---------------------------------------------------------------------------
template <class BSAKernel>
void launch_bsa(sycl::queue& queue,
                     typename BSAKernel::Params const& params) {
  namespace syclex = sycl::ext::oneapi::experimental;

  dim3 const block = BSAKernel::get_block_shape();
  dim3 const grid = BSAKernel::get_grid_shape(params);
  compat::experimental::launch_properties launch_props{
      syclex::work_group_scratch_size(BSAKernel::SharedStorageSize)};
  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<cute::intel::sg_size>};
  compat::experimental::launch_policy policy{
      compat::dim3(grid.x, grid.y, grid.z),
      compat::dim3(block.x, block.y, block.z),
      launch_props,
      kernel_props};
  compat::experimental::launch<
      cutlass::device_kernel<BSAKernel>, BSAKernel, false>(
      policy, queue, params);
}

}  // namespace FLASH_NAMESPACE::bsa

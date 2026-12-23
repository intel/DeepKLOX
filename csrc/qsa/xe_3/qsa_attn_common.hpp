/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- device building blocks shared by the Xe3P
// prefill (qsa_prefill_kernel.hpp) and decode (qsa_decode_kernel.hpp) kernels.
//
// Both kernels give one sub-group a (query row, KV head, head slice) and walk
// the row's selection 16 tokens at a time, one token per lane, keeping
// everything in registers: Q, the fp32 O accumulator and the online-softmax
// state (RowAttn below).  Per tile:
//
//   * lane l resolves token idx[16t + l] through the page table to its KV row
//     (kv_row_offset);
//   * S = Q K^T (RowAttn::qk): each lane gathers its own token's K row with
//     per-lane LSC loads.  Element e of a per-lane uint32 vector lives in GRF
//     e, so a 16-dim slice of the row is exactly the VNNI B operand a
//     transposing 2D load would produce (lane = token, dword = 2 dims);
//   * online softmax in the exp2 domain (RowAttn::softmax);
//   * O += P V (RowAttn::pv): V needs lane = dim, so each token's row is read
//     with uniform-address sub-group block loads and token pairs are packed
//     into VNNI dwords in registers.  A block load hands lane l dwords
//     l + 16j of the row, i.e. E consecutive dims per dword (E = 2 for bf16,
//     4 for e4m3), so O tile (jg, q) holds dim E * (16 jg + l) + q and the
//     epilogues store each lane's E dims as one vector.
//
// fp8 caches are widened to fp16 in registers by Xe3P's fcvt, which is exact
// and writes the DPAS B layout directly (e4m3_k_to_half, e4m3_v_to_half), so
// fp8 tiles run fp16 DPAS: Q is converted to fp16 once per row (exact within
// fp16's range, far beyond RMS-normalized queries) and P is rounded to fp16.
// Widening to bf16 would go through fp16 and fp32.  k_scale is folded into
// sm_scale_log2 on the host and v_scale is applied in the epilogue as
// o_scale.
//
// Heads go through XE_DPAS_TT<6> in HEADS / 6 chunks that share every B
// operand, or one XE_DPAS_TT<3> for TP8's three query heads per replicated KV.

#pragma once

#include <limits>
#include <type_traits>
#include <utility>

#include "../../register_policy.h"
#include <sycl/sycl.hpp>

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"

// clang-format off
// Include order is load-bearing: cute/tensor.hpp must precede the other cute
// headers (cute::max overloads for integral constants come in through it).
#include "cute/tensor.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"
// clang-format on

#include "../../namespace_config.h"
#include "../qsa.h"
#include "../qsa_kernel_traits.h"
#include "../qsa_sparse_attn_params.h"
#include "qsa_output_gate.hpp"

namespace FLASH_NAMESPACE {

namespace qsa_attn {

using namespace cute;

inline constexpr int kSubgroupSize = 16;
inline constexpr int kHeadDim = 256;
// Tokens per tile: one DPAS N, one token per lane.
inline constexpr int kTileTokens = kQsaTileTokens;
static_assert(kTileTokens == kSubgroupSize);
// DPAS repeat count: heads per MMA chunk.
inline constexpr int kHeadsPerMma = 6;
// cutlass::device_kernel always declares a work-group scratch buffer, which
// needs a size; these kernels use no SLM.
inline constexpr int kScratchBytes = 16;

// Per-lane gather of VEC32 dwords from a per-lane address as one SIMD16 LSC
// message (L1 cached).  A vector load through a plain pointer is split into
// d32x4 messages; same helper as sparse_gather_wide_load in
// csrc/mla/xe_3/sparse_mla_prefill_fwd.hpp.
template <int VEC32>
CUTLASS_DEVICE intel::vector_t<uint32_t, VEC32> lane_load(uintptr_t addr) {
  intel::vector_t<uint32_t, VEC32> dv{};
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm volatile("{\n"
               // Xe3P has three cache levels. Keep K cached in L1/L2 and
               // bypass L3, matching SYCL-TLA's Xe3P load policy.
               "lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x%2 flat[%1]:a64 \n"
               "}\n"
               : "=rw"(dv)
               : "rw"(addr), "P"(VEC32));
#endif
  return dv;
}

// lane_load<VEC32> of addr + OFF, with OFF as the message's immediate address
// offset (no address add per load).
template <int VEC32, int OFF>
CUTLASS_DEVICE intel::vector_t<uint32_t, VEC32> lane_load_off(uintptr_t addr) {
  intel::vector_t<uint32_t, VEC32> dv{};
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm volatile("{\n"
               "lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x%2 flat[%1+%3]:a64 \n"
               "}\n"
               : "=rw"(dv)
               : "rw"(addr), "P"(VEC32), "P"(OFF));
#endif
  return dv;
}

// Per-lane scatter store of VEC32 dwords to a per-lane address, as one SIMD16
// LSC message.  The mirror of lane_load.  Write-back in L1/L2 (bypass L3) so
// the split-KV merge kernel's loads of these partials hit in cache.
template <int VEC32>
CUTLASS_DEVICE void lane_store(uintptr_t addr,
                               const intel::vector_t<uint32_t, VEC32> &dv) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm volatile("{\n"
               "lsc_store.ugm.wb.wb.uc (M1, 16) flat[%1]:a64 %0:d32x%2 \n"
               "}\n"
               :
               : "rw"(dv), "rw"(addr), "P"(VEC32));
#endif
}

template <class T>
using global_ptr_t =
    typename sycl::multi_ptr<const T, sycl::access::address_space::global_space,
                             sycl::access::decorated::yes>::pointer;

// The global-space view of p.  The cast checks p's address space at run time
// (a select per cast), so cast a loop-invariant base once and offset the
// result.
template <class T> CUTLASS_DEVICE global_ptr_t<T> to_global(const T *p) {
  return sycl::address_space_cast<sycl::access::address_space::global_space,
                                  sycl::access::decorated::yes>(p)
      .get_decorated();
}

// Sub-group block read of N elements per lane, striped: lane l gets elements
// l, l + 16, ...  group_load only emits SubgroupBlockReadINTEL for a
// global-space pointer with full_group set; otherwise it falls back to one
// gather per element.
template <int N, class T>
CUTLASS_DEVICE sycl::vec<T, N> block_load_global(global_ptr_t<T> ptr) {
  namespace syclex = sycl::ext::oneapi::experimental;
  sycl::vec<T, N> v;
  syclex::group_load(
      sycl::ext::oneapi::this_work_item::get_sub_group(), ptr, v,
      syclex::properties{syclex::data_placement_striped, syclex::full_group,
                         syclex::contiguous_memory, syclex::alignment<16>});
  return v;
}

template <int N, class T>
CUTLASS_DEVICE sycl::vec<T, N> block_load(const T *ptr) {
  return block_load_global<N, T>(to_global(ptr));
}

// block_load<N> of the uint32 row at byte offset off from base, a generic or a
// global-space byte pointer.
template <int N, class P>
CUTLASS_DEVICE sycl::vec<uint32_t, N> block_load_at(P base, int64_t off) {
  if constexpr (std::is_same_v<P, const uint8_t *>)
    return block_load<N>(reinterpret_cast<const uint32_t *>(base + off));
  else
    return block_load_global<N, uint32_t>(
        reinterpret_cast<global_ptr_t<uint32_t>>(base + off));
}

// e4m3 -> fp16 for K: raw holds a lane's 32 consecutive dims (4 per dword,
// dword e in GRF e), and lo / hi become the B operands of dims 0-15 / 16-31,
// dword r of a lane holding dims (2r, 2r + 1).  Each fcvt converts a byte
// pair of every lane's dword, so the pairs land in place.
CUTLASS_DEVICE void e4m3_k_to_half(const intel::vector_t<uint32_t, 8> &raw,
                                   intel::vector_t<uint32_t, 8> &lo,
                                   intel::vector_t<uint32_t, 8> &hi) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm("{\n"
      ".decl QK_IN v_type=G type=B num_elts=512 alias=<%2,0>\n"
      ".decl QK_LO v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      ".decl QK_HI v_type=G type=HF num_elts=256 alias=<%1,0>\n"
      "fcvt (M1_NM, 32) QK_LO(0,0)<1> QK_IN(0,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(1,0)<1> QK_IN(0,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(2,0)<1> QK_IN(1,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(3,0)<1> QK_IN(1,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(4,0)<1> QK_IN(2,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(5,0)<1> QK_IN(2,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(6,0)<1> QK_IN(3,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_LO(7,0)<1> QK_IN(3,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(0,0)<1> QK_IN(4,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(1,0)<1> QK_IN(4,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(2,0)<1> QK_IN(5,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(3,0)<1> QK_IN(5,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(4,0)<1> QK_IN(6,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(5,0)<1> QK_IN(6,2)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(6,0)<1> QK_IN(7,0)<4;2,1>\n"
      "fcvt (M1_NM, 32) QK_HI(7,0)<1> QK_IN(7,2)<4;2,1>\n"
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(raw));
#endif
}

// e4m3 -> fp16 for V: t[k] is dword j of token k's V row in every lane (dims
// 4 (16 j + lane) + 0..3), and vb becomes the B operand of dim offset Q:
// dword k of a lane holds tokens (2k, 2k + 1).
template <int Q>
CUTLASS_DEVICE void e4m3_v_to_half(const uint32_t (&t)[kTileTokens],
                                   intel::vector_t<uint32_t, 8> &vb) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  // clang-format off
#define QSA_V_PAIR(k, a, b)                                                    \
  "fcvt (M1_NM, 16) QV_VB(" #k ",0)<2> QV_T" #a "(0,%17)<4;1,0>\n"             \
  "fcvt (M1_NM, 16) QV_VB(" #k ",1)<2> QV_T" #b "(0,%17)<4;1,0>\n"
  asm("{\n"
      ".decl QV_VB v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      ".decl QV_T0 v_type=G type=B num_elts=64 alias=<%1,0>\n"
      ".decl QV_T1 v_type=G type=B num_elts=64 alias=<%2,0>\n"
      ".decl QV_T2 v_type=G type=B num_elts=64 alias=<%3,0>\n"
      ".decl QV_T3 v_type=G type=B num_elts=64 alias=<%4,0>\n"
      ".decl QV_T4 v_type=G type=B num_elts=64 alias=<%5,0>\n"
      ".decl QV_T5 v_type=G type=B num_elts=64 alias=<%6,0>\n"
      ".decl QV_T6 v_type=G type=B num_elts=64 alias=<%7,0>\n"
      ".decl QV_T7 v_type=G type=B num_elts=64 alias=<%8,0>\n"
      ".decl QV_T8 v_type=G type=B num_elts=64 alias=<%9,0>\n"
      ".decl QV_T9 v_type=G type=B num_elts=64 alias=<%10,0>\n"
      ".decl QV_T10 v_type=G type=B num_elts=64 alias=<%11,0>\n"
      ".decl QV_T11 v_type=G type=B num_elts=64 alias=<%12,0>\n"
      ".decl QV_T12 v_type=G type=B num_elts=64 alias=<%13,0>\n"
      ".decl QV_T13 v_type=G type=B num_elts=64 alias=<%14,0>\n"
      ".decl QV_T14 v_type=G type=B num_elts=64 alias=<%15,0>\n"
      ".decl QV_T15 v_type=G type=B num_elts=64 alias=<%16,0>\n"
      QSA_V_PAIR(0, 0, 1) QSA_V_PAIR(1, 2, 3) QSA_V_PAIR(2, 4, 5)
      QSA_V_PAIR(3, 6, 7) QSA_V_PAIR(4, 8, 9) QSA_V_PAIR(5, 10, 11)
      QSA_V_PAIR(6, 12, 13) QSA_V_PAIR(7, 14, 15)
      "}\n"
      : "=rw"(vb)
      : "rw"(t[0]), "rw"(t[1]), "rw"(t[2]), "rw"(t[3]), "rw"(t[4]),
        "rw"(t[5]), "rw"(t[6]), "rw"(t[7]), "rw"(t[8]), "rw"(t[9]),
        "rw"(t[10]), "rw"(t[11]), "rw"(t[12]), "rw"(t[13]), "rw"(t[14]),
        "rw"(t[15]), "P"(Q));
#undef QSA_V_PAIR
  // clang-format on
#endif
}

// bf16 bits -> fp16 bits (exact for |x| in [2^-14, 65504]).
CUTLASS_DEVICE uint16_t bf16_bits_to_half(uint16_t bits) {
  const float f = float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(bits));
  return sycl::bit_cast<uint16_t>(sycl::half(f));
}

// Token id -> byte offset of its KV row in the cache, or -1 if the token is
// padding or outside the page table.  bt is the row's block-table row.
template <class ElementKV, bool FastDiv = false,
          class Params = QsaSparseAttnParams>
CUTLASS_DEVICE int64_t kv_row_offset(const Params &p, const int32_t *bt,
                                     bool req_ok, int64_t head_off, int tok) {
  const int safe_tok = tok >= 0 ? tok : 0;
  int logical_page = 0, page_offset = 0;
  if (p.page_shift >= 0) {
    logical_page = safe_tok >> p.page_shift;
    page_offset = safe_tok & p.page_mask;
  } else if (p.page_size == 1664) {
    logical_page = safe_tok / 1664;
    page_offset = safe_tok - logical_page * 1664;
  } else if (p.page_size == 832) {
    logical_page = safe_tok / 832;
    page_offset = safe_tok - logical_page * 832;
  } else {
    if constexpr (FastDiv) {
      // Exact for nonnegative int32. Only the measured 40-row decode
      // specialization and the bf16 block-selection prefill kernel consume
      // these host-precomputed CUTLASS constants.
      logical_page = int(sycl::mul_hi(uint32_t(safe_tok), p.page_multiplier) >>
                         p.page_divisor_shift);
    } else {
      logical_page = safe_tok / p.page_size;
    }
    page_offset = safe_tok - logical_page * p.page_size;
  }
  const int page = (tok >= 0 && req_ok && logical_page < p.page_table_width)
                       ? bt[logical_page]
                       : -1;
  return (page >= 0 && page < p.num_pages)
             ? (int64_t(page) * p.skv_b + int64_t(page_offset) * p.skv_p +
                head_off) *
                   int64_t(sizeof(ElementKV))
             : -1;
}

// One row's selected compression blocks (qsa_sparse_paged_attention_blocks),
// expanded column for column as vLLM's qsa_expand_mask_block_indices does
// (masked by a negative slot): columns [0, expanded) are block idx[c / ratio]
// token c % ratio, then up to ratio - 1 tokens of the incomplete tail group,
// every token at most the query position and below the sequence length.
// Query positions are below 2^31.  load() reads a column's block id and
// token() turns it into the token id (or -1), so that the load can be issued
// a tile ahead of the arithmetic.
struct BlockSelection {
  const int32_t *idx;
  int ratio_shift;
  int loaded;         // columns whose block id is read
  int expanded = 0;   // columns of expanded blocks
  int visible = 0;    // blocks below this one are complete
  int limit = -1;     // last valid token: min(position, sequence length - 1)
  int tail_start = 0; // first token of the incomplete group
  int tail_end = 0;   // columns [expanded, tail_end) hold tail tokens

  CUTLASS_DEVICE BlockSelection(const QsaSparseAttnBlockParams &p, int row)
      : idx(p.idx_ptr + int64_t(row) * p.sidx_r), ratio_shift(p.ratio_shift),
        loaded(p.block_topk << p.ratio_shift) {
    const int req = p.t2r_ptr[row];
    const int64_t position = p.qpos_ptr[row];
    if (req < 0 || req >= p.num_seqs || position < 0 || p.slot_ptr[row] < 0)
      return;
    const int64_t ratio = int64_t{1} << ratio_shift;
    const int64_t seq_len = p.seq_len_ptr[req];
    const int64_t last = sycl::min(position, seq_len - 1);
    if (last < 0)
      return;
    const int64_t groups = (position + 1) >> ratio_shift;
    const int64_t complete = sycl::min(
        sycl::min(groups, seq_len >> ratio_shift), int64_t(p.block_topk));
    const int64_t first_tail = groups << ratio_shift;
    const int64_t tails = sycl::min(
        sycl::min(position + 1 - first_tail, ratio - 1), last - first_tail + 1);
    limit = int(last);
    visible = int(sycl::min(groups, int64_t{0x7fffffff}));
    expanded = int(complete << ratio_shift);
    if (tails > 0) {
      tail_start = int(first_tail);
      tail_end = expanded + int(tails);
    } else {
      tail_end = expanded;
    }
  }

  CUTLASS_DEVICE int load(int column) const {
    return column < loaded ? idx[column >> ratio_shift] : -1;
  }

  CUTLASS_DEVICE int token(int entry, int column) const {
    if (column < expanded) {
      // entry <= limit >> ratio_shift keeps the token in int32.
      if (entry < 0 || entry >= visible || entry > limit >> ratio_shift)
        return -1;
      const int tok =
          (entry << ratio_shift) + (column & ((1 << ratio_shift) - 1));
      return tok <= limit ? tok : -1;
    }
    return column < tail_end ? tail_start + (column - expanded) : -1;
  }
};

// Register-resident attention state of one sub-group: HEADS query heads of
// one row against one KV head, shared by the prefill and decode kernels.
// bf16 KV takes a path that trims the per-tile integer and move work; fp8 KV
// keeps the plain path:
//   * one OR-reduction of the heads' "a lane exceeds the running max" flags
//     per tile, and the per-head max reduction only for the flagged heads;
//   * per-lane softmax sums as plain floats (a vector element update copies
//     the whole vector), a finite running-max sentinel (exp2 of a masked -inf
//     score is then exactly 0 without a guard) and no memory round trip for
//     the reduced max;
//   * K loads at immediate offsets from the lane's K row (qk);
//   * the V repack in 3 ops per token pair (compute_pv).
// Tag type for inline-packed MXFP4 K/V caches: 144 bytes per head
// (128 B packed E2M1 + 8 B UE8M0 scales + 8 B pad for 16-byte alignment).
struct Mxfp4Element {
  uint8_t raw;
};
static_assert(sizeof(Mxfp4Element) == 1);
inline constexpr int kMxfp4RowBytes = 144;
inline constexpr int kMxfp4DataBytes = 128;

// OCP MX v1.0 UE8M0 decode (s=0xFF is NaN; s=0 maps to 0 for masked/zeroed rows;
// s in [1, 254] maps to 2^(s - 127) without saturating s in [241, 254]).
CUTLASS_DEVICE float e8m0_to_float(uint32_t s) {
  if (s == 0u) return 0.0f;
  if (s == 0xffu) return std::numeric_limits<float>::quiet_NaN();
  return sycl::bit_cast<float>(s << 23);
}

// Fast Xe3P SIMD32 vISA dequant for one MXFP4 K group (16 packed bytes/lane ->
// 32 bf16 values = two 16x16 FragB operands kb0, kb1).
CUTLASS_DEVICE void mxfp4_k_to_bf16(const intel::vector_t<uint32_t, 4> &raw,
                                    float factor,
                                    intel::vector_t<uint32_t, 8> &kb0,
                                    intel::vector_t<uint32_t, 8> &kb1) {
#if defined(__SYCL_DEVICE_ONLY__)
  const uint32_t shifts = 0x0008000Cu; // {12:uw, 8:uw}
  const float kPow14 = 16384.0f;
#define QSA_MXK_BYTE(P, p, r, c)                                               \
  "shl (M1_NM, 32) " P "_UW(" #p ",0)<1> RAW_UB(" #r "," #c ")<4;2,0> "        \
  "SH(0,0)<0;2,1>\n"                                                           \
  "asr (M1_NM, 32) " P "_W(" #p ",0)<1> " P "_W(" #p ",0)<1;1,0> 3:uw\n"
#define QSA_MXK_AND(P, p)                                                      \
  "and (M1_NM, 32) " P "_UD(" #p ",0)<1> " P "_UD(" #p ",0)<1;1,0> "           \
  "0x8E008E00:ud\n"
#define QSA_MXK_MUL(P, p, t0, t1)                                              \
  "mul (M1_NM, 16) T_F(" #t0 ",0)<1> " P "_HF(" #p ",0)<1;1,0> %5(0,0)<0;1,0>\n" \
  "mul (M1_NM, 16) T_F(" #t0 ",0)<1> T_F(" #t0 ",0)<1;1,0> S_F(0,0)<1;2,0>\n"   \
  "mul (M1_NM, 16) T_F(" #t1 ",0)<1> " P "_HF(" #p ",16)<1;1,0> %5(0,0)<0;1,0>\n" \
  "mul (M1_NM, 16) T_F(" #t1 ",0)<1> T_F(" #t1 ",0)<1;1,0> S_F(0,8)<1;2,0>\n"
#define QSA_MXK_MOV(P, p, t0)                                                  \
  "mov (M1_NM, 32) " P "_UW(" #p ",0)<1> T_UW(" #t0 ",1)<2;1,0>\n"
#define QSA_MXK_HALF(P, r0, r1)                                                \
  QSA_MXK_BYTE(P, 0, r0, 0) QSA_MXK_BYTE(P, 1, r0, 1)                          \
  QSA_MXK_BYTE(P, 2, r0, 2) QSA_MXK_BYTE(P, 3, r0, 3)                          \
  QSA_MXK_BYTE(P, 4, r1, 0) QSA_MXK_BYTE(P, 5, r1, 1)                          \
  QSA_MXK_BYTE(P, 6, r1, 2) QSA_MXK_BYTE(P, 7, r1, 3)                          \
  QSA_MXK_AND(P, 0) QSA_MXK_AND(P, 2) QSA_MXK_AND(P, 4) QSA_MXK_AND(P, 6)      \
  QSA_MXK_MUL(P, 0, 0, 1) QSA_MXK_MUL(P, 1, 2, 3)                              \
  QSA_MXK_MUL(P, 2, 4, 5) QSA_MXK_MUL(P, 3, 6, 7)                              \
  QSA_MXK_MOV(P, 0, 0) QSA_MXK_MOV(P, 1, 2)                                    \
  QSA_MXK_MOV(P, 2, 4) QSA_MXK_MOV(P, 3, 6)                                    \
  QSA_MXK_MUL(P, 4, 0, 1) QSA_MXK_MUL(P, 5, 2, 3)                              \
  QSA_MXK_MUL(P, 6, 4, 5) QSA_MXK_MUL(P, 7, 6, 7)                              \
  QSA_MXK_MOV(P, 4, 0) QSA_MXK_MOV(P, 5, 2)                                    \
  QSA_MXK_MOV(P, 6, 4) QSA_MXK_MOV(P, 7, 6)
  asm("{\n"
      ".decl LO_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"
      ".decl LO_W  v_type=G type=W  num_elts=256 alias=<%0,0>\n"
      ".decl LO_UD v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl LO_HF v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      ".decl HI_UW v_type=G type=UW num_elts=256 alias=<%1,0>\n"
      ".decl HI_W  v_type=G type=W  num_elts=256 alias=<%1,0>\n"
      ".decl HI_UD v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl HI_HF v_type=G type=HF num_elts=256 alias=<%1,0>\n"
      ".decl RAW_UB v_type=G type=UB num_elts=256 alias=<%2,0>\n"
      ".decl S_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl SH v_type=G type=UW num_elts=2 alias=<%4,0>\n"
      ".decl T_F v_type=G type=F num_elts=128 align=32\n"
      ".decl T_UW v_type=G type=UW num_elts=256 alias=<T_F,0>\n"
      QSA_MXK_HALF("LO", 0, 1)
      QSA_MXK_HALF("HI", 2, 3)
      "}\n"
      : "=rw"(kb0), "=rw"(kb1)
      : "rw"(raw), "rw"(factor), "rw.u"(shifts), "rw.u"(kPow14));
#undef QSA_MXK_BYTE
#undef QSA_MXK_AND
#undef QSA_MXK_MUL
#undef QSA_MXK_MOV
#undef QSA_MXK_HALF
#else
  (void)raw; (void)factor; (void)kb0; (void)kb1;
#endif
}

// Fast Xe3P SIMD32 vISA dequant for one V nibble lane Q (0..7) across 16 tokens
// into one FragB vb (16x16 bf16).
template <int Q>
CUTLASS_DEVICE void mxfp4_v_to_bf16(const uint32_t (&t)[16],
                                    const float (&fac)[16],
                                    intel::vector_t<uint32_t, 8> &vb) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int byte_off = Q >> 1;
  constexpr int sh_bits = (Q & 1) ? 8 : 12;
  const float kPow14 = 16384.0f;
#define QSA_MXV_PAIR(k, a, b)                                                  \
  "shl (M1_NM, 16) VB_UW(" #k ",0)<2> VT" #a "_UB(0,%33)<4;1,0> %34:uw\n"     \
  "shl (M1_NM, 16) VB_UW(" #k ",1)<2> VT" #b "_UB(0,%33)<4;1,0> %34:uw\n"     \
  "asr (M1_NM, 32) VB_W(" #k ",0)<1>  VB_W(" #k ",0)<1;1,0> 3:uw\n"
#define QSA_MXV_AND(k)                                                         \
  "and (M1_NM, 32) VB_UD(" #k ",0)<1> VB_UD(" #k ",0)<1;1,0> 0x8E008E00:ud\n"
#define QSA_MXV_MUL(k, a, b, t0, t1)                                           \
  "mul (M1_NM, 16) T_F(" #t0 ",0)<1> VB_HF(" #k ",0)<2;1,0> %35(0,0)<0;1,0>\n" \
  "mul (M1_NM, 16) T_F(" #t0 ",0)<1> T_F(" #t0 ",0)<1;1,0> VF" #a "_F(0,0)<1;1,0>\n" \
  "mul (M1_NM, 16) T_F(" #t1 ",0)<1> VB_HF(" #k ",1)<2;1,0> %35(0,0)<0;1,0>\n" \
  "mul (M1_NM, 16) T_F(" #t1 ",0)<1> T_F(" #t1 ",0)<1;1,0> VF" #b "_F(0,0)<1;1,0>\n"
#define QSA_MXV_MOV(k, t0, t1)                                                 \
  "mov (M1_NM, 16) VB_UW(" #k ",0)<2> T_UW(" #t0 ",1)<2;1,0>\n"               \
  "mov (M1_NM, 16) VB_UW(" #k ",1)<2> T_UW(" #t1 ",1)<2;1,0>\n"
  asm("{\n"
      ".decl VB_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"
      ".decl VB_W  v_type=G type=W  num_elts=256 alias=<%0,0>\n"
      ".decl VB_UD v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl VB_HF v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      ".decl VT0_UB  v_type=G type=UB num_elts=64 alias=<%1,0>\n"
      ".decl VT1_UB  v_type=G type=UB num_elts=64 alias=<%2,0>\n"
      ".decl VT2_UB  v_type=G type=UB num_elts=64 alias=<%3,0>\n"
      ".decl VT3_UB  v_type=G type=UB num_elts=64 alias=<%4,0>\n"
      ".decl VT4_UB  v_type=G type=UB num_elts=64 alias=<%5,0>\n"
      ".decl VT5_UB  v_type=G type=UB num_elts=64 alias=<%6,0>\n"
      ".decl VT6_UB  v_type=G type=UB num_elts=64 alias=<%7,0>\n"
      ".decl VT7_UB  v_type=G type=UB num_elts=64 alias=<%8,0>\n"
      ".decl VT8_UB  v_type=G type=UB num_elts=64 alias=<%9,0>\n"
      ".decl VT9_UB  v_type=G type=UB num_elts=64 alias=<%10,0>\n"
      ".decl VT10_UB v_type=G type=UB num_elts=64 alias=<%11,0>\n"
      ".decl VT11_UB v_type=G type=UB num_elts=64 alias=<%12,0>\n"
      ".decl VT12_UB v_type=G type=UB num_elts=64 alias=<%13,0>\n"
      ".decl VT13_UB v_type=G type=UB num_elts=64 alias=<%14,0>\n"
      ".decl VT14_UB v_type=G type=UB num_elts=64 alias=<%15,0>\n"
      ".decl VT15_UB v_type=G type=UB num_elts=64 alias=<%16,0>\n"
      ".decl VF0_F  v_type=G type=F num_elts=16 alias=<%17,0>\n"
      ".decl VF1_F  v_type=G type=F num_elts=16 alias=<%18,0>\n"
      ".decl VF2_F  v_type=G type=F num_elts=16 alias=<%19,0>\n"
      ".decl VF3_F  v_type=G type=F num_elts=16 alias=<%20,0>\n"
      ".decl VF4_F  v_type=G type=F num_elts=16 alias=<%21,0>\n"
      ".decl VF5_F  v_type=G type=F num_elts=16 alias=<%22,0>\n"
      ".decl VF6_F  v_type=G type=F num_elts=16 alias=<%23,0>\n"
      ".decl VF7_F  v_type=G type=F num_elts=16 alias=<%24,0>\n"
      ".decl VF8_F  v_type=G type=F num_elts=16 alias=<%25,0>\n"
      ".decl VF9_F  v_type=G type=F num_elts=16 alias=<%26,0>\n"
      ".decl VF10_F v_type=G type=F num_elts=16 alias=<%27,0>\n"
      ".decl VF11_F v_type=G type=F num_elts=16 alias=<%28,0>\n"
      ".decl VF12_F v_type=G type=F num_elts=16 alias=<%29,0>\n"
      ".decl VF13_F v_type=G type=F num_elts=16 alias=<%30,0>\n"
      ".decl VF14_F v_type=G type=F num_elts=16 alias=<%31,0>\n"
      ".decl VF15_F v_type=G type=F num_elts=16 alias=<%32,0>\n"
      ".decl T_F v_type=G type=F num_elts=128 align=32\n"
      ".decl T_UW v_type=G type=UW num_elts=256 alias=<T_F,0>\n"
      QSA_MXV_PAIR(0, 0, 1) QSA_MXV_PAIR(1, 2, 3)
      QSA_MXV_PAIR(2, 4, 5) QSA_MXV_PAIR(3, 6, 7)
      QSA_MXV_PAIR(4, 8, 9) QSA_MXV_PAIR(5, 10, 11)
      QSA_MXV_PAIR(6, 12, 13) QSA_MXV_PAIR(7, 14, 15)
      QSA_MXV_AND(0) QSA_MXV_AND(2) QSA_MXV_AND(4) QSA_MXV_AND(6)
      QSA_MXV_MUL(0, 0, 1, 0, 1) QSA_MXV_MUL(1, 2, 3, 2, 3)
      QSA_MXV_MUL(2, 4, 5, 4, 5) QSA_MXV_MUL(3, 6, 7, 6, 7)
      QSA_MXV_MOV(0, 0, 1) QSA_MXV_MOV(1, 2, 3)
      QSA_MXV_MOV(2, 4, 5) QSA_MXV_MOV(3, 6, 7)
      QSA_MXV_MUL(4, 8, 9, 0, 1) QSA_MXV_MUL(5, 10, 11, 2, 3)
      QSA_MXV_MUL(6, 12, 13, 4, 5) QSA_MXV_MUL(7, 14, 15, 6, 7)
      QSA_MXV_MOV(4, 0, 1) QSA_MXV_MOV(5, 2, 3)
      QSA_MXV_MOV(6, 4, 5) QSA_MXV_MOV(7, 6, 7)
      "}\n"
      : "=rw"(vb)
      : "rw"(t[0]), "rw"(t[1]), "rw"(t[2]), "rw"(t[3]),
        "rw"(t[4]), "rw"(t[5]), "rw"(t[6]), "rw"(t[7]),
        "rw"(t[8]), "rw"(t[9]), "rw"(t[10]), "rw"(t[11]),
        "rw"(t[12]), "rw"(t[13]), "rw"(t[14]), "rw"(t[15]),
        "rw"(fac[0]), "rw"(fac[1]), "rw"(fac[2]), "rw"(fac[3]),
        "rw"(fac[4]), "rw"(fac[5]), "rw"(fac[6]), "rw"(fac[7]),
        "rw"(fac[8]), "rw"(fac[9]), "rw"(fac[10]), "rw"(fac[11]),
        "rw"(fac[12]), "rw"(fac[13]), "rw"(fac[14]), "rw"(fac[15]),
        "P"(byte_off), "P"(sh_bits), "rw.u"(kPow14));
#undef QSA_MXV_PAIR
#undef QSA_MXV_AND
#undef QSA_MXV_MUL
#undef QSA_MXV_MOV
#else
  (void)t; (void)fac; (void)vb;
#endif
}

template <int HEADS, class ElementKV> struct RowAttn {
  static_assert(HEADS == 3 || HEADS == 4 || HEADS == 8 ||
                    HEADS % kHeadsPerMma == 0,
                "heads come in DPAS chunks of 3, 4 or 6");
  using KVType = ElementKV;
  static constexpr bool kFp8 = std::is_same_v<ElementKV, float_e4m3_t>;
  static constexpr bool kMxfp4 = std::is_same_v<ElementKV, Mxfp4Element>;
  static_assert(kFp8 || kMxfp4 || std::is_same_v<ElementKV, bfloat16_t>);
  static constexpr bool kBf16 = !kFp8 && !kMxfp4;

  static constexpr int M =
      HEADS == 3 ? 3 : ((HEADS == 4 || HEADS == 8) ? 4 : kHeadsPerMma);
  static constexpr int MCH = HEADS / M;
  static constexpr int T = kTileTokens;
  static constexpr int E =
      kMxfp4 ? 8 : (4 / int(sizeof(ElementKV))); // elements per dword
  static constexpr int ROW_BYTES =
      kMxfp4 ? kMxfp4DataBytes : (kHeadDim * int(sizeof(ElementKV)));
  static constexpr int KSTEPS = kHeadDim / 16;    // QK reduction steps
  static constexpr int VCHUNKS = ROW_BYTES / 256; // 256 B block loads per row
  static constexpr int DTILES = kHeadDim / 16;    // O tiles of 16 dims

  // MMA operands: bf16, or fp16 over a widened fp8 cache.
  using MmaT = std::conditional_t<kFp8, half_t, bfloat16_t>;
  using DPAS = XE_DPAS_TT<M, float, MmaT>;
  using FragC = typename DPAS::DVector;       // float x M per lane
  using FragA = typename DPAS::AVector;       // 16-bit x M per lane
  using FragB = intel::vector_t<uint32_t, 8>; // one B operand (16 x 16)

  FragA qa[MCH][KSTEPS];
  FragC o[MCH][DTILES];
  // per-lane partial row sums, reduced once at the end
  std::conditional_t<kBf16, float[MCH][M], FragC[MCH]> lsum;
  float mrow[MCH][M];
  // The bf16 path's running-max sentinel: the lowest finite float, so every
  // finite score but kNoMax itself sets its head's grow flag, a score equal to
  // it takes exp2(0) == 1 like any running max, and exp2(kNoMax - m) == 0 for
  // every m > kNoMax.
  static constexpr float kNoMax = std::numeric_limits<float>::lowest();

  // Loads Q (one block read per head and 8 K steps: lane l gets dims
  // l, l + 16, ...) and clears the softmax state.  qp points at head 0.
  CUTLASS_DEVICE void init(const uint16_t *qp, int64_t sq_h) {
    const float kNegInf = -std::numeric_limits<float>::infinity();
    CUTE_UNROLL
    for (int c = 0; c < MCH; ++c) {
      CUTE_UNROLL
      for (int h = 0; h < M; ++h) {
        CUTE_UNROLL
        for (int k0 = 0; k0 < KSTEPS; k0 += 8) {
          const auto qrow =
              block_load<8>(qp + int64_t(c * M + h) * sq_h + static_cast<int64_t>(16 * k0));
          CUTE_UNROLL
          for (int k = 0; k < 8; ++k)
            qa[c][k0 + k][h] = kFp8 ? bf16_bits_to_half(qrow[k]) : qrow[k];
        }
        CUTE_UNROLL
        for (int d = 0; d < DTILES; ++d)
          o[c][d][h] = 0.f;
        lsum[c][h] = 0.f;
        mrow[c][h] = kBf16 ? kNoMax : kNegInf;
      }
    }
  }

  // s = Q K^T for the 16 tokens whose K rows start at krow (one per lane).
  // The first K step uses the non-accumulating DPAS, so s needs no clearing.
  // ShortK keeps main's 4 K loads in flight at immediate offsets; otherwise
  // they are issued KB at a time: 16 for WideK, else 4.
  template <bool ShortK = false, bool WideK = false>
  CUTLASS_DEVICE void qk(FragC (&s)[MCH], uintptr_t krow) const {
    if constexpr (kMxfp4) {
      // 144 B per head: bytes [0..127] are 8 x 16B MXFP4 groups, [128..135] are
      // 8 UE8M0 group scales. Load 4 x 32B (2 groups per lane_load<8>).
      const auto sc = lane_load<2>(krow + static_cast<uintptr_t>(kMxfp4DataBytes));
      intel::vector_t<uint32_t, 8> raw_all[4];
      CUTE_UNROLL
      for (int q = 0; q < 4; ++q)
        raw_all[q] = lane_load<8>(krow + static_cast<uintptr_t>(32 * q));
      CUTE_UNROLL
      for (int g = 0; g < 8; g += 2) {
        intel::vector_t<uint32_t, 4> r0, r1;
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          r0[i] = raw_all[g >> 1][i];
          r1[i] = raw_all[g >> 1][4 + i];
        }
        const uint32_t sc0 = (sc[g >> 2] >> (8 * (g & 3))) & 0xffu;
        const uint32_t sc1 = (sc[(g + 1) >> 2] >> (8 * ((g + 1) & 3))) & 0xffu;
        FragB kb0, kb1, kb2, kb3;
        mxfp4_k_to_bf16(r0, e8m0_to_float(sc0), kb0, kb1);
        mxfp4_k_to_bf16(r1, e8m0_to_float(sc1), kb2, kb3);
        CUTE_UNROLL
        for (int c = 0; c < MCH; ++c) {
          if (g == 0)
            DPAS::fma(s[c], qa[c][0], kb0);
          else
            DPAS::fma(s[c], qa[c][2 * g], kb0, s[c]);
          DPAS::fma(s[c], qa[c][2 * g + 1], kb1, s[c]);
          DPAS::fma(s[c], qa[c][2 * g + 2], kb2, s[c]);
          DPAS::fma(s[c], qa[c][2 * g + 3], kb3, s[c]);
        }
      }
    } else if constexpr (kBf16 && !ShortK) {
      constexpr int KB = WideK ? 16 : 4;
      CUTE_UNROLL
      for (int k = 0; k < KSTEPS; k += KB) {
        FragB kb[KB];
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          kb[i] = lane_load<8>(krow + static_cast<uintptr_t>(32 * (k + i)));
        CUTE_UNROLL
        for (int c = 0; c < MCH; ++c) {
          CUTE_UNROLL
          for (int i = 0; i < KB; ++i) {
            if (k == 0 && i == 0)
              DPAS::fma(s[c], qa[c][k], kb[0]);
            else
              DPAS::fma(s[c], qa[c][k + i], kb[i], s[c]);
          }
        }
      }
    } else if constexpr (kBf16) {
      // 4 K loads in flight, each at an immediate offset from krow.
      [&]<int... G>(std::integer_sequence<int, G...>) {
        (
            [&] {
              constexpr int k = 4 * G;
              const FragB kb0 = lane_load_off<8, 32 * k>(krow);
              const FragB kb1 = lane_load_off<8, 32 * (k + 1)>(krow);
              const FragB kb2 = lane_load_off<8, 32 * (k + 2)>(krow);
              const FragB kb3 = lane_load_off<8, 32 * (k + 3)>(krow);
              CUTE_UNROLL
              for (int c = 0; c < MCH; ++c) {
                if constexpr (k == 0)
                  DPAS::fma(s[c], qa[c][k], kb0);
                else
                  DPAS::fma(s[c], qa[c][k], kb0, s[c]);
                DPAS::fma(s[c], qa[c][k + 1], kb1, s[c]);
                DPAS::fma(s[c], qa[c][k + 2], kb2, s[c]);
                DPAS::fma(s[c], qa[c][k + 3], kb3, s[c]);
              }
            }(),
            ...);
      }(std::make_integer_sequence<int, KSTEPS / 4>{});
    } else {
      // 32 B of a lane's e4m3 K row = 32 dims = two B operands once widened.
      CUTE_UNROLL
      for (int k = 0; k < KSTEPS; k += 2) {
        const auto raw = lane_load<8>(krow + static_cast<uintptr_t>(16 * k));
        FragB kb[2];
        e4m3_k_to_half(raw, kb[0], kb[1]);
        CUTE_UNROLL
        for (int c = 0; c < MCH; ++c) {
          if (k == 0)
            DPAS::fma(s[c], qa[c][k], kb[0]);
          else
            DPAS::fma(s[c], qa[c][k], kb[0], s[c]);
          DPAS::fma(s[c], qa[c][k + 1], kb[1], s[c]);
        }
      }
    }
  }

  // Masks unselected lanes, folds the tile into the running max / sum, rescales
  // O and returns P (MmaT, lane = token) as the PV A operand.  A head's running
  // max only changes when one of the tile's lanes exceeds it; on the bf16
  // path one OR-reduction over all heads' flags replaces the per-head max
  // reductions on the tiles where no head grows, and flagged heads take the
  // same reduction and rescale as before.
  CUTLASS_DEVICE void softmax(FragC (&s)[MCH], bool sel, float scale,
                              FragA (&pa)[MCH]) {
    static_assert(!kBf16 || MCH * M <= 32, "one flag bit per head");
    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
    const float kNegInf = -std::numeric_limits<float>::infinity();
    uint32_t grow = ~0u;
    if constexpr (kBf16) {
      grow = 0;
      CUTE_UNROLL
      for (int c = 0; c < MCH; ++c) {
        CUTE_UNROLL
        for (int h = 0; h < M; ++h) {
          s[c][h] = sel ? s[c][h] * scale : kNegInf;
          if (s[c][h] > mrow[c][h])
            grow |= 1u << (c * M + h);
        }
      }
      grow = sycl::reduce_over_group(sgrp, grow, sycl::bit_or<uint32_t>());
      if (grow == 0u) { // uniform: no head's running max changes in this tile
        CUTE_UNROLL
        for (int c = 0; c < MCH; ++c) {
          CUTE_UNROLL
          for (int h = 0; h < M; ++h) {
            const float e = sycl::native::exp2(s[c][h] - mrow[c][h]);
            lsum[c][h] += e;
            pa[c][h] = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(e));
          }
        }
        return;
      }
    }
    CUTE_UNROLL
    for (int c = 0; c < MCH; ++c) {
      CUTE_UNROLL
      for (int h = 0; h < M; ++h) {
        if constexpr (!kBf16)
          s[c][h] = sel ? s[c][h] * scale : kNegInf;
        if ((grow >> (c * M + h)) & 1u) { // uniform across the sub-group
          float rmax = 0.f;
          if constexpr (kBf16) {
            rmax =
                sycl::reduce_over_group(sgrp, s[c][h], sycl::maximum<float>());
          } else {
            volatile float reduced_max =
                sycl::reduce_over_group(sgrp, s[c][h], sycl::maximum<float>());
            rmax = float(reduced_max);
          }
          const float old_m = mrow[c][h];
          if (rmax > old_m) {
            // bf16: the sentinel's correction exp2(kNoMax - rmax) is 0. It
            // clears only what scores equal to kNoMax added, whose weight
            // against rmax is 0 as well.
            if (kBf16 || old_m > kNegInf) {
              const float cor = sycl::native::exp2(old_m - rmax);
              lsum[c][h] *= cor;
              CUTE_UNROLL
              for (int d = 0; d < DTILES; ++d)
                o[c][d][h] *= cor;
            }
            mrow[c][h] = rmax;
          }
        }
        float e = 0.f;
        if constexpr (kBf16) // masked lanes hold -inf: exp2(-inf - m) == 0
          e = sycl::native::exp2(s[c][h] - mrow[c][h]);
        else
          e = (sel && mrow[c][h] > kNegInf)
                  ? sycl::native::exp2(s[c][h] - mrow[c][h])
                  : 0.f;
        lsum[c][h] += e;
        if constexpr (kFp8)
          pa[c][h] = sycl::bit_cast<uint16_t>(sycl::half(e));
        else
          pa[c][h] = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(e));
      }
    }
  }

  // One block load of the full V row of every selected token (512 B for bf16,
  // 256 B for fp8). v_off is this lane's token's V row offset; word has bit t
  // set for every selected token t.
  static constexpr int VJ =
      ROW_BYTES / 64; // 8 for bf16 (512 B), 4 for fp8 (256 B)
  static_assert(VJ * E == DTILES);
  struct Mxfp4VChunk {
    sycl::vec<uint32_t, VJ> data[T];
    uint64_t scales[T];
  };
  using VChunk =
      std::conditional_t<kMxfp4, Mxfp4VChunk, sycl::vec<uint32_t, VJ>[T]>;

  template <class VP>
  CUTLASS_DEVICE static uint64_t load_scale64(VP base, int64_t off) {
    if constexpr (std::is_same_v<VP, const uint8_t *>)
      return *reinterpret_cast<const uint64_t *>(base + off);
    else
      return *reinterpret_cast<global_ptr_t<uint64_t>>(base + off);
  }

  // Loads the full V row of each selected token into registers.  v_cache is a
  // generic or a global-space byte pointer.  blocks4: lanes 4b .. 4b + 3 of a
  // full tile hold consecutive rows of one page, row_pitch bytes apart, so it
  // needs one row offset per 4 lanes.
  template <class VP>
  CUTLASS_DEVICE void load_v(VChunk &vt, VP v_cache, int64_t v_off,
                             uint32_t word, bool blocks4 = false,
                             int64_t row_pitch = 0) const {
    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
    if constexpr (kMxfp4) {
      if (word == 0xffffu && blocks4) {
        CUTE_UNROLL
        for (int t = 0; t < T; t += 4) {
          const int64_t toff = sycl::select_from_group(sgrp, v_off, t);
          CUTE_UNROLL
          for (int r = 0; r < 4; ++r) {
            const int64_t roff = toff + r * row_pitch;
            vt.data[t + r] = block_load_at<VJ>(v_cache, roff);
            vt.scales[t + r] = load_scale64(v_cache, roff + kMxfp4DataBytes);
          }
        }
      } else if (word == 0xffffu) {
        CUTE_UNROLL
        for (int t = 0; t < T; t += 4) {
          const int64_t toff0 = sycl::select_from_group(sgrp, v_off, t);
          const int64_t toff1 = sycl::select_from_group(sgrp, v_off, t + 1);
          const int64_t toff2 = sycl::select_from_group(sgrp, v_off, t + 2);
          const int64_t toff3 = sycl::select_from_group(sgrp, v_off, t + 3);
          vt.data[t] = block_load_at<VJ>(v_cache, toff0);
          vt.data[t + 1] = block_load_at<VJ>(v_cache, toff1);
          vt.data[t + 2] = block_load_at<VJ>(v_cache, toff2);
          vt.data[t + 3] = block_load_at<VJ>(v_cache, toff3);
          vt.scales[t] = load_scale64(v_cache, toff0 + kMxfp4DataBytes);
          vt.scales[t + 1] = load_scale64(v_cache, toff1 + kMxfp4DataBytes);
          vt.scales[t + 2] = load_scale64(v_cache, toff2 + kMxfp4DataBytes);
          vt.scales[t + 3] = load_scale64(v_cache, toff3 + kMxfp4DataBytes);
        }
      } else {
        CUTE_UNROLL
        for (int t = 0; t < T; ++t) {
          vt.data[t] = sycl::vec<uint32_t, VJ>(0u);
          vt.scales[t] = 0ull;
          if ((word >> t) & 1u) {
            const int64_t toff = sycl::select_from_group(sgrp, v_off, t);
            vt.data[t] = block_load_at<VJ>(v_cache, toff);
            vt.scales[t] = load_scale64(v_cache, toff + kMxfp4DataBytes);
          }
        }
      }
    } else {
      if (word == 0xffffu && blocks4) {
        CUTE_UNROLL
        for (int t = 0; t < T; t += 4) {
          const int64_t toff = sycl::select_from_group(sgrp, v_off, t);
          CUTE_UNROLL
          for (int r = 0; r < 4; ++r)
            vt[t + r] = block_load_at<VJ>(v_cache, toff + r * row_pitch);
        }
      } else if (word == 0xffffu) { // uniform: a full tile needs no masking
        CUTE_UNROLL
        for (int t = 0; t < T; t += 4) {
          const int64_t toff0 = sycl::select_from_group(sgrp, v_off, t);
          const int64_t toff1 = sycl::select_from_group(sgrp, v_off, t + 1);
          const int64_t toff2 = sycl::select_from_group(sgrp, v_off, t + 2);
          const int64_t toff3 = sycl::select_from_group(sgrp, v_off, t + 3);
          vt[t] = block_load_at<VJ>(v_cache, toff0);
          vt[t + 1] = block_load_at<VJ>(v_cache, toff1);
          vt[t + 2] = block_load_at<VJ>(v_cache, toff2);
          vt[t + 3] = block_load_at<VJ>(v_cache, toff3);
        }
      } else {
        CUTE_UNROLL
        for (int t = 0; t < T; ++t) {
          vt[t] = sycl::vec<uint32_t, VJ>(0u);
          if ((word >> t) & 1u) {
            const int64_t toff = sycl::select_from_group(sgrp, v_off, t);
            vt[t] = block_load_at<VJ>(v_cache, toff);
          }
        }
      }
    }
  }

  // P with lanes 2k and 2k + 1 swapped: each dword of the A operand rotated
  // by 16, as one opaque op so that the compiler keeps it out of the repack.
  CUTLASS_DEVICE static FragA swap_lane_pairs(const FragA &x) {
    static_assert(M == 6 || M == 4 || M == 3);
    FragA y;
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    if constexpr (M == 6)
      asm("{\n"
          ".decl QSAP_D v_type=G type=ud num_elts=48 alias=<%0,0>\n"
          ".decl QSAP_S v_type=G type=ud num_elts=48 alias=<%1,0>\n"
          "rol (M1, 16) QSAP_D(0,0)<1> QSAP_S(0,0)<1;1,0> 0x10:ud\n"
          "rol (M1, 16) QSAP_D(1,0)<1> QSAP_S(1,0)<1;1,0> 0x10:ud\n"
          "rol (M1, 16) QSAP_D(2,0)<1> QSAP_S(2,0)<1;1,0> 0x10:ud\n"
          "}\n"
          : "=rw"(y)
          : "rw"(x));
    else if constexpr (M == 4)
      asm("{\n"
          ".decl QSAP_D v_type=G type=ud num_elts=32 alias=<%0,0>\n"
          ".decl QSAP_S v_type=G type=ud num_elts=32 alias=<%1,0>\n"
          "rol (M1, 16) QSAP_D(0,0)<1> QSAP_S(0,0)<1;1,0> 0x10:ud\n"
          "rol (M1, 16) QSAP_D(1,0)<1> QSAP_S(1,0)<1;1,0> 0x10:ud\n"
          "}\n"
          : "=rw"(y)
          : "rw"(x));
    else
      asm("{\n"
          ".decl QSAP_D v_type=G type=ud num_elts=24 alias=<%0,0>\n"
          ".decl QSAP_S v_type=G type=ud num_elts=24 alias=<%1,0>\n"
          "rol (M1, 16) QSAP_D(0,0)<1> QSAP_S(0,0)<1;1,0> 0x10:ud\n"
          "rol (M1, 8) QSAP_D(1,0)<1> QSAP_S(1,0)<1;1,0> 0x10:ud\n"
          "}\n"
          : "=rw"(y)
          : "rw"(x));
#endif
    return y;
  }

  // O += P V using preloaded VChunk.
  CUTLASS_DEVICE void compute_pv(const FragA (&pa)[MCH], const VChunk &vt) {
    if constexpr (kMxfp4) {
      const int lane =
          int(sycl::ext::oneapi::this_work_item::get_sub_group()
                  .get_local_linear_id());
      const int sc_shift = 8 * (lane >> 2);
      CUTE_UNROLL
      for (int j = 0; j < VJ; ++j) {
        uint32_t t[T];
        float fac[T];
        CUTE_UNROLL
        for (int k = 0; k < T; ++k) {
          t[k] = vt.data[k][j];
          const uint32_t sc_word =
              j == 0 ? uint32_t(vt.scales[k]) : uint32_t(vt.scales[k] >> 32);
          fac[k] = e8m0_to_float((sc_word >> sc_shift) & 0xffu);
        }
        [&]<int... Q>(std::integer_sequence<int, Q...>) {
          (
              [&] {
                FragB vb;
                mxfp4_v_to_bf16<Q>(t, fac, vb);
                const int d = j * E + Q;
                CUTE_UNROLL
                for (int c = 0; c < MCH; ++c)
                  DPAS::fma(o[c][d], pa[c], vb, o[c][d]);
              }(),
              ...);
        }(std::make_integer_sequence<int, E>{});
      }
      return;
    } else if constexpr (kBf16) {
      // Dword column j's B operands in 3 ops per token pair (2k, 2k + 1)
      // instead of 4: r = v0 rotated by 16 (its halves swapped), the odd
      // dims' operand (v0.hi, v1.hi) = (r.lo, v1.hi) and the even dims'
      // operand (v1.lo, r.hi), which holds the pair's tokens in swapped order
      // and so takes P with lanes 2k and 2k + 1 swapped.  bfn.xAC is
      // (src0 & src2) | (src1 & ~src2): bfn's truth table takes src0, src1
      // and src2 as 0xAA, 0xCC and 0xF0.  vt goes in as whole vectors, since
      // each vector-element operand would be copied into a fresh variable.
      static_assert(VJ == 8);
      FragA pas[MCH];
      CUTE_UNROLL
      for (int c = 0; c < MCH; ++c)
        pas[c] = swap_lane_pairs(pa[c]);
      FragB vr[T];
      CUTE_UNROLL
      for (int t = 0; t < T; ++t)
        vr[t] = sycl::bit_cast<FragB>(vt[t]);
      CUTE_UNROLL
      for (int j = 0; j < VJ; ++j) {
        FragB vb0, vb1;
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
        asm("{\n"
            ".decl QSAV_M v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T0 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T1 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T2 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T3 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T4 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T5 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T6 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_T7 v_type=G type=ud num_elts=16\n"
            ".decl QSAV_D0 v_type=G type=ud num_elts=128 alias=<%0,0>\n"
            ".decl QSAV_D1 v_type=G type=ud num_elts=128 alias=<%1,0>\n"
            ".decl QSAV_S0 v_type=G type=ud num_elts=128 alias=<%2,0>\n"
            ".decl QSAV_S1 v_type=G type=ud num_elts=128 alias=<%3,0>\n"
            ".decl QSAV_S2 v_type=G type=ud num_elts=128 alias=<%4,0>\n"
            ".decl QSAV_S3 v_type=G type=ud num_elts=128 alias=<%5,0>\n"
            ".decl QSAV_S4 v_type=G type=ud num_elts=128 alias=<%6,0>\n"
            ".decl QSAV_S5 v_type=G type=ud num_elts=128 alias=<%7,0>\n"
            ".decl QSAV_S6 v_type=G type=ud num_elts=128 alias=<%8,0>\n"
            ".decl QSAV_S7 v_type=G type=ud num_elts=128 alias=<%9,0>\n"
            ".decl QSAV_S8 v_type=G type=ud num_elts=128 alias=<%10,0>\n"
            ".decl QSAV_S9 v_type=G type=ud num_elts=128 alias=<%11,0>\n"
            ".decl QSAV_S10 v_type=G type=ud num_elts=128 alias=<%12,0>\n"
            ".decl QSAV_S11 v_type=G type=ud num_elts=128 alias=<%13,0>\n"
            ".decl QSAV_S12 v_type=G type=ud num_elts=128 alias=<%14,0>\n"
            ".decl QSAV_S13 v_type=G type=ud num_elts=128 alias=<%15,0>\n"
            ".decl QSAV_S14 v_type=G type=ud num_elts=128 alias=<%16,0>\n"
            ".decl QSAV_S15 v_type=G type=ud num_elts=128 alias=<%17,0>\n"
            "mov (M1, 16) QSAV_M(0,0)<1> 0xffff:ud\n"
            "rol (M1, 16) QSAV_T0(0,0)<1> QSAV_S0(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(0,0)<1> QSAV_S1(%18,0)<1;1,0> "
            "QSAV_T0(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(0,0)<1> QSAV_T0(0,0)<1;1,0> "
            "QSAV_S1(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T1(0,0)<1> QSAV_S2(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(1,0)<1> QSAV_S3(%18,0)<1;1,0> "
            "QSAV_T1(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(1,0)<1> QSAV_T1(0,0)<1;1,0> "
            "QSAV_S3(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T2(0,0)<1> QSAV_S4(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(2,0)<1> QSAV_S5(%18,0)<1;1,0> "
            "QSAV_T2(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(2,0)<1> QSAV_T2(0,0)<1;1,0> "
            "QSAV_S5(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T3(0,0)<1> QSAV_S6(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(3,0)<1> QSAV_S7(%18,0)<1;1,0> "
            "QSAV_T3(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(3,0)<1> QSAV_T3(0,0)<1;1,0> "
            "QSAV_S7(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T4(0,0)<1> QSAV_S8(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(4,0)<1> QSAV_S9(%18,0)<1;1,0> "
            "QSAV_T4(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(4,0)<1> QSAV_T4(0,0)<1;1,0> "
            "QSAV_S9(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T5(0,0)<1> QSAV_S10(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(5,0)<1> QSAV_S11(%18,0)<1;1,0> "
            "QSAV_T5(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(5,0)<1> QSAV_T5(0,0)<1;1,0> "
            "QSAV_S11(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T6(0,0)<1> QSAV_S12(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(6,0)<1> QSAV_S13(%18,0)<1;1,0> "
            "QSAV_T6(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(6,0)<1> QSAV_T6(0,0)<1;1,0> "
            "QSAV_S13(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "rol (M1, 16) QSAV_T7(0,0)<1> QSAV_S14(%18,0)<1;1,0> 0x10:ud\n"
            "bfn.xAC (M1, 16) QSAV_D0(7,0)<1> QSAV_S15(%18,0)<1;1,0> "
            "QSAV_T7(0,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "bfn.xAC (M1, 16) QSAV_D1(7,0)<1> QSAV_T7(0,0)<1;1,0> "
            "QSAV_S15(%18,0)<1;1,0> QSAV_M(0,0)<1;1,0>\n"
            "}\n"
            : "=rw"(vb0), "=rw"(vb1)
            : "rw"(vr[0]), "rw"(vr[1]), "rw"(vr[2]), "rw"(vr[3]), "rw"(vr[4]),
              "rw"(vr[5]), "rw"(vr[6]), "rw"(vr[7]), "rw"(vr[8]), "rw"(vr[9]),
              "rw"(vr[10]), "rw"(vr[11]), "rw"(vr[12]), "rw"(vr[13]),
              "rw"(vr[14]), "rw"(vr[15]), "P"(j));
#endif
        CUTE_UNROLL
        for (int c = 0; c < MCH; ++c) {
          DPAS::fma(o[c][j * E], pas[c], vb0, o[c][j * E]);
          DPAS::fma(o[c][j * E + 1], pa[c], vb1, o[c][j * E + 1]);
        }
      }
    } else {
      // fp8: lane l's dword j holds dims E * (16 j + l) + q.
      CUTE_UNROLL
      for (int j = 0; j < VJ; ++j) {
        uint32_t t[T];
        CUTE_UNROLL
        for (int k = 0; k < T; ++k)
          t[k] = vt[k][j];
        FragB vb[E];
        e4m3_v_to_half<0>(t, vb[0]);
        e4m3_v_to_half<1>(t, vb[1]);
        e4m3_v_to_half<2>(t, vb[2]);
        e4m3_v_to_half<3>(t, vb[3]);
        CUTE_UNROLL
        for (int q = 0; q < E; ++q) {
          const int d = j * E + q;
          CUTE_UNROLL
          for (int c = 0; c < MCH; ++c)
            DPAS::fma(o[c][d], pa[c], vb[q], o[c][d]);
        }
      }
    }
  }

  // bf16 output: op points at this row's head 0.
  CUTLASS_DEVICE void store_out(uint16_t *op, int64_t so_h, float o_scale,
                                const uint16_t *gp = nullptr, int64_t sg_h = 0,
                                bool round_before_gate = false) const {
    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int lane = int(sgrp.get_local_linear_id());
    CUTE_UNROLL
    for (int c = 0; c < MCH; ++c) {
      CUTE_UNROLL
      for (int h = 0; h < M; ++h) {
        const float l =
            sycl::reduce_over_group(sgrp, lsum[c][h], sycl::plus<float>());
        const float inv = l > 0.f ? o_scale / l : 0.f;
        auto *dst = reinterpret_cast<sycl::vec<uint32_t, E / 2> *>(
            op + int64_t(c * M + h) * so_h);
        const auto *g_src =
            gp != nullptr
                ? reinterpret_cast<const sycl::vec<uint32_t, E / 2> *>(
                      gp + int64_t(c * M + h) * sg_h)
                : nullptr;
        CUTE_UNROLL
        for (int jg = 0; jg < DTILES / E; ++jg) {
          sycl::vec<uint32_t, E / 2> val;
          if (g_src != nullptr && round_before_gate) {
            const auto g_val = g_src[16 * jg + lane];
            CUTE_UNROLL
            for (int q = 0; q < E; q += 2) {
              const uint32_t lo = rounded_gate_bf16(o[c][jg * E + q][h] * inv,
                                                    uint16_t(g_val[q / 2]));
              const uint32_t hi = rounded_gate_bf16(
                  o[c][jg * E + q + 1][h] * inv, uint16_t(g_val[q / 2] >> 16));
              val[q / 2] = lo | (hi << 16);
            }
          } else if (g_src != nullptr) {
            const auto g_val = g_src[16 * jg + lane];
            CUTE_UNROLL
            for (int q = 0; q < E; q += 2) {
              const float g0 =
                  float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(
                      uint16_t(g_val[q / 2])));
              const float g1 =
                  float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(
                      uint16_t(g_val[q / 2] >> 16)));
              const float sig0 = 1.0f / (1.0f + sycl::native::exp(-g0));
              const float sig1 = 1.0f / (1.0f + sycl::native::exp(-g1));
              const uint32_t lo =
                  sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(
                      o[c][jg * E + q][h] * inv * sig0));
              const uint32_t hi =
                  sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(
                      o[c][jg * E + q + 1][h] * inv * sig1));
              val[q / 2] = lo | (hi << 16);
            }
          } else {
            CUTE_UNROLL
            for (int q = 0; q < E; q += 2) {
              const uint32_t lo = sycl::bit_cast<uint16_t>(
                  sycl::ext::oneapi::bfloat16(o[c][jg * E + q][h] * inv));
              const uint32_t hi = sycl::bit_cast<uint16_t>(
                  sycl::ext::oneapi::bfloat16(o[c][jg * E + q + 1][h] * inv));
              val[q / 2] = lo | (hi << 16);
            }
          }
          dst[16 * jg + lane] = val;
        }
      }
    }
  }

  // Split-KV partial (normalised by this split's own sum) and its log2 LSE.
  // po / plse point at this (split, row)'s head 0; heads are kHeadDim floats
  // apart in po and 1 apart in plse.
  CUTLASS_DEVICE void store_partial(float *po, float *plse,
                                    float o_scale) const {
    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int lane = int(sgrp.get_local_linear_id());
    const float kNegInf = -std::numeric_limits<float>::infinity();
    CUTE_UNROLL
    for (int c = 0; c < MCH; ++c) {
      CUTE_UNROLL
      for (int h = 0; h < M; ++h) {
        const int hh = c * M + h;
        const float l =
            sycl::reduce_over_group(sgrp, lsum[c][h], sycl::plus<float>());
        const float inv = l > 0.f ? o_scale / l : 0.f;
        if (lane == 0)
          plse[hh] = l > 0.f ? mrow[c][h] + sycl::log2(l) : kNegInf;
        const uintptr_t base =
            reinterpret_cast<uintptr_t>(po + int64_t(hh) * kHeadDim);
        CUTE_UNROLL
        for (int jg = 0; jg < DTILES / E; ++jg) {
          sycl::vec<float, E> val;
          CUTE_UNROLL
          for (int q = 0; q < E; ++q)
            val[q] = o[c][jg * E + q][h] * inv;
          // Lane l writes dims 16*E*jg + E*l .. +E-1: one scatter store.
          lane_store<E>(
              base + (16 * jg + lane) * E * sizeof(float),
              *reinterpret_cast<const intel::vector_t<uint32_t, E> *>(&val));
        }
      }
    }
  }
};

// The row's token ids, or its BlockSelection.
CUTLASS_DEVICE const int32_t *selection(const QsaSparseAttnParams &p, int row) {
  return p.idx_ptr + int64_t(row) * p.sidx_r;
}
CUTLASS_DEVICE BlockSelection selection(const QsaSparseAttnBlockParams &p,
                                        int row) {
  return BlockSelection(p, row);
}

// Walks the row's selection in 16-token tiles first, first + stride, ...
// The next tile's index list is loaded at the top of each iteration and
// resolved through the page table once this tile's Q K^T has been issued, so
// the dependent idx -> block-table chain overlaps the math.  sel is the row's
// token ids (const int32_t *) or a BlockSelection; bt is the row's
// block-table row.  (Prefetching the next tile's KV rows was measured to cost
// more than it hides, in prefill and decode alike.)
template <class Attn, bool FastDiv = false, bool ShortK = false,
          bool WideK = false, class Params = QsaSparseAttnParams,
          class Selection>
CUTLASS_DEVICE void attend_tiles(Attn &attn, const Params &p,
                                 const Selection &sel, const int32_t *bt,
                                 bool req_ok, int64_t head_off, int first,
                                 int stride) {
  using ElementKV = typename Attn::KVType;
  constexpr int T = kTileTokens;
  auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sgrp.get_local_linear_id());
  const auto *k_cache = reinterpret_cast<const uint8_t *>(p.k_cache);
  const auto *v_cache = reinterpret_cast<const uint8_t *>(p.v_cache);
  const int num_tiles = (p.topk + T - 1) / T;
  constexpr bool kBlocks = std::is_same_v<Selection, BlockSelection>;
  // The bf16 path reads V rows from a global-space base.  With block
  // selections of ratio >= 4 in pages of a multiple of 4 tokens, every 4
  // aligned columns of a full tile are 4 consecutive rows of one page.
  const auto v_base = [&] {
    if constexpr (Attn::kBf16)
      return to_global(v_cache);
    else
      return v_cache;
  }();
  bool blocks4 = false;
  if constexpr (Attn::kBf16 && kBlocks)
    blocks4 = p.ratio_shift >= 2 && p.page_size % 4 == 0;
  const int64_t v_pitch = p.skv_p * int64_t(sizeof(ElementKV));
  auto load_tok = [&](int tile) -> int {
    const int slot = tile * T + lane;
    if constexpr (kBlocks)
      return tile < num_tiles ? sel.load(slot) : -1;
    else
      return (tile < num_tiles && slot < p.topk) ? sel[slot] : -1;
  };
  auto resolve = [&](int entry, int tile) {
    if constexpr (kBlocks)
      entry = sel.token(entry, tile * T + lane);
    return kv_row_offset<ElementKV, FastDiv>(p, bt, req_ok, head_off, entry);
  };

  int64_t off = resolve(load_tok(first), first);
  for (int tt = first; tt < num_tiles; tt += stride) {
    const int next_entry = load_tok(tt + stride);
    uint32_t word = 0xffffu;
    if (!sycl::all_of_group(sgrp, off >= 0)) {
      word = sycl::reduce_over_group(sgrp, off >= 0 ? (1u << lane) : 0u,
                                     sycl::bit_or<uint32_t>());
      if (word == 0u) {
        off = resolve(next_entry, tt + stride);
        continue;
      }
    }
    // Masked lanes read row 0, whose scores are discarded and whose V is
    // never loaded.
    const int64_t row_off = off >= 0 ? off : 0;
    typename Attn::FragC s[Attn::MCH];
    attn.template qk<ShortK, WideK>(
        s, reinterpret_cast<uintptr_t>(k_cache + row_off));

    off = resolve(next_entry, tt + stride);

    // Issue V loads first so memory access overlaps with softmax ALU
    // computations:
    typename Attn::VChunk vt;
    attn.load_v(vt, v_base, row_off, word, blocks4, v_pitch);

    typename Attn::FragA pa[Attn::MCH];
    attn.softmax(s, (word >> lane) & 1u, p.sm_scale_log2, pa);

    attn.compute_pv(pa, vt);
  }
}

// Launches Kernel over grid with the per-kernel GRF mode and slm_bytes of
// work-group scratch.
template <class Kernel, int GrfSize, class Params = QsaSparseAttnParams>
void launch_kernel(const Params &p, compat::dim3 grid,
                   int slm_bytes = kScratchBytes) {
  const auto block = compat::dim3(Kernel::threads_per_wg, 1, 1);
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using namespace compat::experimental;
  launch_policy policy{
      grid, block,
      launch_properties{
          sycl::ext::oneapi::experimental::work_group_scratch_size(slm_bytes)},
      kernel_properties{
          sycl::ext::oneapi::experimental::sub_group_size<kSubgroupSize>,
          DEEPKLOX_GRF_PROP(GrfSize)}};
  launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, p);
}

} // namespace qsa_attn

} // namespace FLASH_NAMESPACE

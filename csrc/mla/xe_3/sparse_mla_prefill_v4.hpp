/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Sparse MLA prefill (DeepSeek V4.1 MXFP8 paged cache, 64 heads x 512 d) with
// the FlashMLA V4 thread roles as a plain SYCL kernel (IGC + inline vISA).
// Product semantics of deepklox's sparse_mla_prefill: top-k indices with an
// optional per-row key count (topk_length), an optional extra cache attended
// after the main top-k sharing the softmax state, optional attention sink,
// outputs out (bf16), lse and max_logits (f32).
//
// A team = 16 SIMD16 sub-groups walking tokens tile by tile (32 keys a tile;
// a token has the tiles its row's key counts reach):
// - LD (4 sub-groups): gather 8 rows each, zero invalid keys, convert to BF16
//   once, store the K/V tile and a per-key bias (0 / -inf) to an SLM slot.
// - QK (4): 16 heads each, Q in 256 GRFs, S = Q K^T + bias, tile maximum and
//   lazy reference update.
// - PV (8): softmax of one head group / key half, then O[64 heads][64 d] +=
//   P V; epilogue per token.
//
// Hand-over through SLM slots with typed named barriers K_READY (LD -> QK),
// P_READY (QK -> PV), P_SHARED (PV <-> PV), K_DONE (PV -> LD). Softmax is base
// 2 with a lazy rescale: the reference of a head is set a headroom (kTau, more
// for tokens of over 1024 keys) above a tile maximum that exceeds it, so it
// moves only when a later maximum is more than the headroom higher. A
// work-group is one team (two work-groups share an Xe
// core), or two teams on one core that split the last token of an odd token
// count between them and merge the halves (see Layout and plan()).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "../../namespace_config.h"
#include "../../register_policy.h"
#include "../../sycl_launch.h"

namespace FLASH_NAMESPACE {
namespace sparse_mla_v4 {

#if defined(__SYCL_DEVICE_ONLY__)
#define V4P_INLINE __attribute__((always_inline)) inline
#else
#define V4P_INLINE inline
#endif

template <class T, int N> using vec_t = T __attribute__((ext_vector_type(N)));
using Blk2 = vec_t<uint32_t, 2>;
using Blk4 = vec_t<uint32_t, 4>;
using Blk8 = vec_t<uint32_t, 8>; // 8 GRFs of a SIMD16 thread
using Blk16 = vec_t<uint32_t, 16>;
using Acc8 = vec_t<float, 8>;
using F4 = vec_t<float, 4>;

constexpr int kHeads = 64, kD = 512, kTile = 32, kRowBytes = 528, kPage = 64;
constexpr uint32_t kSubGroups = 16, kWgSize = 16 * kSubGroups;
// K slot: the BF16 K/V tile [16 chunks of 32 d][4 key blocks][2 x 256 B], then
// the key bias 0 / -inf as [4 LD threads][16 floats] (lanes 8..15 unused).
constexpr uint32_t kKBytes = 16 * 2048;
constexpr uint32_t kBiasOff = kKBytes;
constexpr uint32_t kKSlotBytes = kKBytes + 512;
// P slot: P [2 key halves][64 heads][16 keys bf16], then
// - kFacOff: [64 heads] rescale factors, [4 head groups][16] "reference moved"
// - kInvOff: last tile of a token, [8 PV threads][16] partial row sums
// - kRefOff: [64 heads] reference maximum (log2 units)
// - kMaxOff: last tile of a token, [64 heads] true maximum (log2 units)
// - kSOff: S [4 head groups][4 key blocks][8 keys][16 heads] f32
constexpr uint32_t kPBytes = 16384;
constexpr uint32_t kFacOff = 4096, kInvOff = 4608, kRefOff = 5120;
constexpr uint32_t kMaxOff = 5376, kSOff = 8192;
// log2 units, as SPARSE_MLA_PREFILL_H64_LAZY_MAX_TAU of the fused kernel: each
// unit takes one from the smallest weight the BF16 P can hold.
constexpr float kTau = 8.0f;
// A token of more than 2^kTauKeysLog2 keys gets one more unit per doubling:
// with the weights of a tile at 2^-headroom the row sum stays <= 4, and
// sum(P V) inside FP32 for V up to 2^125.
constexpr uint32_t kTauKeysLog2 = 10;
constexpr float kLn2 = 0.69314718055994530942f, kLog2e = 1.4426950408889634074f;
// Work-groups with this bit set swap the LD and QK sub-groups: with two
// work-groups per core every EU then carries 2 PV + 1 LD + 1 QK thread
// (work-groups g and g + 32 share a core on 32 cores).
constexpr uint32_t kFlipBit = 5;
// SLM layout and named-barrier ids (+ slot, + team_ids for the second team).
// Teams: a work-group of 32 sub-groups runs two teams of 16 on one Xe core,
// each with its own slots and barriers; they split the last token of an odd
// token count between them and the first team merges the two halves. The P
// slots follow the K slots; merge_off holds the second team's O as
// [8 PV threads][16 KiB].
template <bool Teams, uint32_t Chunks = 16, uint32_t Heads = 64,
          bool V32 = false>
struct Layout {
  static_assert(!Teams || Heads == 64, "Teams mode requires Heads == 64");
  static constexpr uint32_t k_bytes = Chunks * 2048u;
  static constexpr uint32_t bias_off = k_bytes;
  static constexpr uint32_t scale_off = bias_off + 512u;
  static constexpr uint32_t k_slot_bytes =
      k_bytes + 512u + (V32 ? 1024u : 0u);
  // V32 stores 4 scale-group copies of P (16 KiB instead of 4 KiB).
  static constexpr uint32_t p_meta_off = V32 ? 12288u : 0u;
  static constexpr uint32_t p_bytes =
      p_meta_off + kSOff + (Heads / 16u) * 2048u;
  static constexpr uint32_t slots = (Teams || Heads < 64u || V32) ? 2u : 3u;
  static constexpr uint32_t p_off = slots * k_slot_bytes;
  static constexpr uint32_t team_bytes = slots * (k_slot_bytes + p_bytes);
  static constexpr uint32_t merge_off = 2 * team_bytes;
  static constexpr uint32_t slm_bytes =
      Teams ? merge_off + 8 * 16384 : team_bytes;
  // with room to round the base up to a 64-byte boundary
  static constexpr uint32_t scratch_bytes = slm_bytes + 64;
  static constexpr uint32_t k_ready = 1, k_done = 1 + slots,
                            p_ready = 1 + 2 * slots, p_shared = 1 + 3 * slots;
  static constexpr uint32_t qk_sync = 1 + 4 * slots;
  static constexpr uint32_t team_ids = 4 * slots + 2,
                            merge = 1 + 2 * team_ids;
};
enum : uint32_t { kProducer = 1, kConsumer = 2 };

enum class KvFmt : uint32_t {
  kV41Mxfp8 = 0,      // d_qk=512, 528 B/row: 512 e4m3 + 16 e8m0
  kRaw512 = 1,        // d_qk=512, 512 B/row: 512 unscaled e4m3 (V32_NO_ROPE_RAW)
  kBf16_512 = 2,      // d_qk=512, 1024 B/row: 512 bf16
  kFp8V32_576 = 3,    // d_qk=576, 656 B/row: 512 e4m3 + 16B (4x f32) + 128B bf16
  kBf16_576 = 4,      // d_qk=576, 1152 B/row: 576 bf16
  kV41Mxfp8Mxfp4 = 5, // d_qk=512, main 528 B MXFP8 + extra 272 B MXFP4
};

constexpr uint32_t kv_row_bytes(KvFmt fmt) {
  switch (fmt) {
  case KvFmt::kV41Mxfp8:
  case KvFmt::kV41Mxfp8Mxfp4:
    return 528u;
  case KvFmt::kRaw512:
    return 512u;
  case KvFmt::kBf16_512:
    return 1024u;
  case KvFmt::kFp8V32_576:
    return 656u;
  case KvFmt::kBf16_576:
    return 1152u;
  }
  return 528u;
}

constexpr uint32_t kv_d_qk(KvFmt fmt) {
  return (fmt == KvFmt::kFp8V32_576 || fmt == KvFmt::kBf16_576) ? 576u : 512u;
}

constexpr uint32_t kv_chunks(KvFmt fmt) { return kv_d_qk(fmt) / 32u; }

struct Params {
  const uint16_t *q; // bf16 [s_q][h_q][512], h_q = head_groups * 64
  // Paged or flat KV cache (page_shift=0, page_mask=0 for flat rows).
  // extra_kv has the same format, or is nullptr.
  const uint8_t *kv;
  const uint8_t *extra_kv;
  const int32_t *indices;       // [s_q][stride_indices]
  const int32_t *extra_indices; // [s_q][stride_extra_indices], or nullptr
  const int32_t *topk_length;   // [s_q / length_rows], or nullptr
  const int32_t *extra_topk_length;
  const float *attn_sink; // [h_q] in nats, or nullptr
  uint16_t *out;          // bf16 [s_q][h_q][512]
  // [s_q][h_q] each. lse: ln sum exp without the sink, +inf when no valid key.
  // max_logits: max scaled logit in nats, -inf when no valid key.
  float *lse;
  float *max_logits;
  uint32_t s_q, s_kv, extra_s_kv;
  uint32_t topk, extra_topk;
  // Index row strides in elements, at most INT32_MAX (checked before launch).
  uint32_t stride_indices, stride_extra_indices;
  // Bytes; page offsets beyond 32 bits select the wide kernel.
  uint64_t stride_kv_block, stride_extra_kv_block;
  uint32_t page_shift, page_mask;
  uint32_t extra_page_shift, extra_page_mask;
  uint32_t head_groups; // h_q / 64 (1 for h_q=64, 2 for h_q=128)
  uint32_t length_rows;
  uint32_t groups;     // work-groups launched
  uint32_t num_splits; // 1 = unsplit; >1 = persistent Split-K (Teams == false)
  uint32_t out_uc;     // 1 = bypass L2 on final O store when working set > L2
  uint32_t kv_prefetch; // 1 = dispatch 2-tile ahead KV prefetch when KV > 2*L2
  float sm_scale_div_log2;
};

// The formatter breaks up the macro tables of the inline vISA below.
// clang-format off

// ---- vISA helpers ----------------------------------------------------------------------------------------------

V4P_INLINE void nb_signal(uint32_t id, uint32_t type, uint32_t producers, uint32_t consumers) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0> %2(0,0)<0;1,0> %3(0,0)<0;1,0>\n"
                 :
                 : "rw.u"(id), "rw.u"(type), "rw.u"(producers), "rw.u"(consumers));
#endif
}
V4P_INLINE void nb_wait(uint32_t id) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.wait %0(0,0)<0;1,0>\n" : : "rw.u"(id));
#endif
}
// All `count` threads signal and wait.
V4P_INLINE void nb_signal_all(uint32_t id, uint32_t count) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0>\n" : : "rw.u"(id), "rw.u"(count));
#endif
}
V4P_INLINE void nb_sync(uint32_t id, uint32_t count) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0>\n" : : "rw.u"(id), "rw.u"(count));
    asm volatile("nbarrier.wait %0(0,0)<0;1,0>\n" : : "rw.u"(id));
#endif
}
V4P_INLINE void slm_fence() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.slm.none.group\n");
#endif
}
// No instruction: the vISA scheduler does not move instructions across it.
V4P_INLINE void order_fence() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("fence_sw\n");
#endif
}

// Message addresses are passed as "rw" (a full register): a uniform scalar may sit at a sub-register offset.
template <int Off, class T> V4P_INLINE void slm_load_512(uint32_t base, T& value) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+%2]:a32" : "=rw"(value) : "rw"(base), "P"(Off));
#endif
}
template <int Off> V4P_INLINE void slm_load_256(uint32_t base, Blk4& value) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%1+%2]:a32" : "=rw"(value) : "rw"(base), "P"(Off));
#endif
}
template <class T> V4P_INLINE void slm_store_512(uint32_t addr, const T& value) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.slm (M1_NM, 1) flat[%0]:a32 %1:d64x64t" : : "rw"(addr), "rw"(value));
#endif
}
template <class T> V4P_INLINE void slm_load_64(uint32_t addr, T& value) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x16t flat[%1]:a32" : "=rw"(value) : "rw"(addr));
#endif
}
// One register (16 lanes of a 32-bit value) to 64 B of SLM.
template <class T> V4P_INLINE void slm_store_64(uint32_t addr, const T& value) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.slm (M1_NM, 1) flat[%0]:a32 %1:d32x16t" : : "rw"(addr), "rw"(value));
#endif
}

// One-hot e4m3 selectors: GRFs 4..11 pick elements 0..15 of a 32-element row, GRFs 0..7 elements 16..31; GRF 15 =
// unit scales.
V4P_INLINE Blk16 fp8_selectors() {
    Blk16 sel {};
#if defined(__SYCL_DEVICE_ONLY__)
#define SEL_ZERO(g) "mov (M1_NM, 16) SEL(" #g ",0)<1> 0x0:ud\n"
#define SEL_ONE(g, l, v) "mov (M1_NM, 1) SEL(" #g "," #l ")<1> " #v ":ud\n"
    asm("{\n"
        ".decl SEL v_type=G type=UD num_elts=256 alias=<%0,0>\n"
        SEL_ZERO(0) SEL_ZERO(1) SEL_ZERO(2) SEL_ZERO(3) SEL_ZERO(4) SEL_ZERO(5) SEL_ZERO(6) SEL_ZERO(7)
        SEL_ZERO(8) SEL_ZERO(9) SEL_ZERO(10) SEL_ZERO(11) SEL_ZERO(12) SEL_ZERO(13) SEL_ZERO(14)
        "mov (M1_NM, 16) SEL(15,0)<1> 0x7F7F7F7F:ud\n"
        SEL_ONE(4, 0, 0x38) SEL_ONE(4, 1, 0x3800) SEL_ONE(4, 2, 0x380000) SEL_ONE(4, 3, 0x38000000)
        SEL_ONE(5, 4, 0x38) SEL_ONE(5, 5, 0x3800) SEL_ONE(5, 6, 0x380000) SEL_ONE(5, 7, 0x38000000)
        SEL_ONE(6, 8, 0x38) SEL_ONE(6, 9, 0x3800) SEL_ONE(6, 10, 0x380000) SEL_ONE(6, 11, 0x38000000)
        SEL_ONE(7, 12, 0x38) SEL_ONE(7, 13, 0x3800) SEL_ONE(7, 14, 0x380000) SEL_ONE(7, 15, 0x38000000)
        "}\n"
        : "=rw"(sel));
#undef SEL_ZERO
#undef SEL_ONE
#endif
    return sel;
}

// One-hot e2m1 selectors: GRFs 6..13 pick elements 0..15 of a 64-element row,
// GRFs 4..11 elements 16..31, GRFs 2..9 elements 32..47, GRFs 0..7 elements 48..63;
// GRF 15 = unit scales.
V4P_INLINE Blk16 mxfp4_selectors() {
    Blk16 sel {};
#if defined(__SYCL_DEVICE_ONLY__)
#define SEL_ZERO(g) "mov (M1_NM, 16) SEL(" #g ",0)<1> 0x0:ud\n"
#define SEL_ONE(g, l, v) "mov (M1_NM, 1) SEL(" #g "," #l ")<1> " #v ":ud\n"
    asm("{\n"
        ".decl SEL v_type=G type=UD num_elts=256 alias=<%0,0>\n"
        SEL_ZERO(0) SEL_ZERO(1) SEL_ZERO(2) SEL_ZERO(3) SEL_ZERO(4) SEL_ZERO(5) SEL_ZERO(6) SEL_ZERO(7)
        SEL_ZERO(8) SEL_ZERO(9) SEL_ZERO(10) SEL_ZERO(11) SEL_ZERO(12) SEL_ZERO(13) SEL_ZERO(14)
        "mov (M1_NM, 16) SEL(15,0)<1> 0x7F7F7F7F:ud\n"
        SEL_ONE(6, 0, 0x2) SEL_ONE(6, 1, 0x20) SEL_ONE(6, 2, 0x200) SEL_ONE(6, 3, 0x2000)
        SEL_ONE(6, 4, 0x20000) SEL_ONE(6, 5, 0x200000) SEL_ONE(6, 6, 0x2000000) SEL_ONE(6, 7, 0x20000000)
        SEL_ONE(7, 8, 0x2) SEL_ONE(7, 9, 0x20) SEL_ONE(7, 10, 0x200) SEL_ONE(7, 11, 0x2000)
        SEL_ONE(7, 12, 0x20000) SEL_ONE(7, 13, 0x200000) SEL_ONE(7, 14, 0x2000000) SEL_ONE(7, 15, 0x20000000)
        "}\n"
        : "=rw"(sel));
#undef SEL_ZERO
#undef SEL_ONE
#endif
    return sel;
}

// ---- LD role ---------------------------------------------------------------------------------------------------

// Row of key I (lane I of `off`, a byte offset: 32-bit, or 64-bit in the wide kernel) as 512 B in 8 GRFs.
template <int I, bool Streaming = true> V4P_INLINE void ld_load_row(const uint8_t* kv, uint32_t off, Blk8& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (Streaming) {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
    } else {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
    }
#endif
}
template <int I, bool Streaming = true> V4P_INLINE void ld_load_row(const uint8_t* kv, uint64_t off, Blk8& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (Streaming) {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
    } else {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
    }
#endif
}

// 128 B (64 bf16 RoPE) of key I (lane I of `off`) in 2 GRFs.
template <int I, bool Streaming = true> V4P_INLINE void ld_load_row_128(const uint8_t* kv, uint32_t off, Blk2& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (Streaming) {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d64x16t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
    } else {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm (M1_NM, 1) %0:d64x16t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
    }
#endif
}
template <int I, bool Streaming = true> V4P_INLINE void ld_load_row_128(const uint8_t* kv, uint64_t off, Blk2& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (Streaming) {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d64x16t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
    } else {
        asm volatile("{\n"
                     ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                     "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                     "lsc_load.ugm (M1_NM, 1) %0:d64x16t flat[ROW_ADDR]:a64\n"
                     "}\n"
                     : "=rw"(row)
                     : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
    }
#endif
}

// 256 B (512 E2M1 nibbles) of key I (lane I of `off`) into the lower 4 GRFs of `row`.
template <int I> V4P_INLINE void ld_load_row_256(const uint8_t* kv, uint32_t off, Blk8& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%2,%3>\n"
                 ".decl DST v_type=G type=ud num_elts=64 alias=<%0,0>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.st.ca.uc (M1_NM, 1) DST:d32x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 : "=rw"(row)
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
#endif
}
template <int I> V4P_INLINE void ld_load_row_256(const uint8_t* kv, uint64_t off, Blk8& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                 ".decl DST v_type=G type=ud num_elts=64 alias=<%0,0>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.st.ca.uc (M1_NM, 1) DST:d32x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 : "=rw"(row)
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
#endif
}

// Software prefetch of 512 B (or 256 B for MXFP4) of key I into L2 cache.
template <int I> V4P_INLINE void ld_prefetch_row(const uint8_t* kv, uint32_t off) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%1,%2>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %0(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.st.ca.uc (M1_NM, 1) %%null:d64x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 :
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
#endif
}
template <int I> V4P_INLINE void ld_prefetch_row(const uint8_t* kv, uint64_t off) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%1,%2>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %0(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.st.ca.uc (M1_NM, 1) %%null:d64x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 :
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
#endif
}
template <int I> V4P_INLINE void ld_prefetch_row_256(const uint8_t* kv, uint32_t off) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%1,%2>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %0(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.st.ca.uc (M1_NM, 1) %%null:d32x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 :
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
#endif
}
template <int I> V4P_INLINE void ld_prefetch_row_256(const uint8_t* kv, uint64_t off) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%1,%2>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %0(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.st.ca.uc (M1_NM, 1) %%null:d32x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 :
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 8));
#endif
}

// Scale bytes gathered as [dword e][lane = key] to [chunk c = 4e + b][8 keys]. The scales of invalid keys (mask 0)
// are zeroed: the row they read may hold NaN scales (0xff). Done here, a tile after the load, so the loader does not
// wait for the gather.
V4P_INLINE Blk2 ld_scales_by_chunk(const Blk4& sc, uint32_t mask) {
    Blk4 src;
    for (int e = 0; e < 4; ++e) src[e] = sc[e] & mask;
    Blk2 out {};
#if defined(__SYCL_DEVICE_ONLY__)
#define SCT(dr, ds, e, b) "mov (M1_NM, 8) DST(" #dr "," #ds ")<1> SRC(" #e "," #b ")<4;1,0>\n"
    asm("{\n"
        ".decl SRC v_type=G type=UB num_elts=256 alias=<%1,0>\n"
        ".decl DST v_type=G type=UB num_elts=128 alias=<%0,0>\n"
        SCT(0, 0, 0, 0) SCT(0, 8, 0, 1) SCT(0, 16, 0, 2) SCT(0, 24, 0, 3)
        SCT(0, 32, 1, 0) SCT(0, 40, 1, 1) SCT(0, 48, 1, 2) SCT(0, 56, 1, 3)
        SCT(1, 0, 2, 0) SCT(1, 8, 2, 1) SCT(1, 16, 2, 2) SCT(1, 24, 2, 3)
        SCT(1, 32, 3, 0) SCT(1, 40, 3, 1) SCT(1, 48, 3, 2) SCT(1, 56, 3, 3)
        "}\n"
        : "=rw"(out)
        : "rw"(src));
#undef SCT
#endif
    return out;
}

// Chunks C and C + 1 (32 d each) of 8 rows: repack to [8 keys][32 B] under the per-key mask (0 for invalid keys),
// convert to BF16 [8 keys][16 d] x 2 and store 512 B each to SLM. Two chunks per block so the second chunk's
// repack and conversion overlap the first chunk's latencies (in-order issue).
template <int C>
V4P_INLINE void ld_convert_chunk(const Blk8& r0, const Blk8& r1, const Blk8& r2, const Blk8& r3, const Blk8& r4,
                                 const Blk8& r5, const Blk8& r6, const Blk8& r7, const Blk2& sct, const Blk16& sel,
                                 uint32_t mask, uint32_t dst) {
#if defined(__SYCL_DEVICE_ONLY__)
#define ROW(i) ".decl R" #i " v_type=G type=UD num_elts=16 alias=<%" #i ",%12>\n"
#define PACK(i, br, bs) "and (M1_NM, 8) PKA(" #br "," #bs ")<1> R" #i "(0,0)<1;1,0> %11(0," #i ")<0;1,0>\n"
#define PACK2(i, br, bs) "and (M1_NM, 8) PKB(" #br "," #bs ")<1> R" #i "(0,8)<1;1,0> %11(0," #i ")<0;1,0>\n"
    asm volatile("{\n"
                 ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7)
                 ".decl KS v_type=G type=UB num_elts=16 alias=<%8,%13>\n"
                 ".decl SELLO v_type=G type=UD num_elts=128 alias=<%9,256>\n"
                 ".decl SELHI v_type=G type=UD num_elts=128 alias=<%9,0>\n"
                 ".decl ONE v_type=G type=UB num_elts=16 alias=<%9,960>\n"
                 ".decl PKA v_type=G type=UD num_elts=64 align=wordx32\n"
                 ".decl PKB v_type=G type=UD num_elts=64 align=wordx32\n"
                 ".decl CVA v_type=G type=bf num_elts=256 align=wordx32\n"
                 ".decl CVAB v_type=G type=bf num_elts=128 alias=<CVA,256>\n"
                 ".decl CVB v_type=G type=bf num_elts=256 align=wordx32\n"
                 ".decl CVBB v_type=G type=bf num_elts=128 alias=<CVB,256>\n"
                 PACK(0, 0, 0) PACK(1, 0, 8) PACK(2, 1, 0) PACK(3, 1, 8)
                 PACK(4, 2, 0) PACK(5, 2, 8) PACK(6, 3, 0) PACK(7, 3, 8)
                 "bdpas.hf8.hf8.8.8 (M1_NM, 16) CVA.0 %%null.0 SELLO.0 PKA.0 ONE(0,0) KS(0,0)\n"
                 "bdpas.hf8.hf8.8.8 (M1_NM, 16) CVAB.0 %%null.0 SELHI.0 PKA.0 ONE(0,0) KS(0,0)\n"
                 PACK2(0, 0, 0) PACK2(1, 0, 8) PACK2(2, 1, 0) PACK2(3, 1, 8)
                 PACK2(4, 2, 0) PACK2(5, 2, 8) PACK2(6, 3, 0) PACK2(7, 3, 8)
                 "bdpas.hf8.hf8.8.8 (M1_NM, 16) CVB.0 %%null.0 SELLO.0 PKB.0 ONE(0,0) KS(0,8)\n"
                 "bdpas.hf8.hf8.8.8 (M1_NM, 16) CVBB.0 %%null.0 SELHI.0 PKB.0 ONE(0,0) KS(0,8)\n"
                 "lsc_store.slm (M1_NM, 1) flat[%10+%14]:a32 CVA:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%10+%15]:a32 CVB:d64x64t\n"
                 "}\n"
                 :
                 : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7), "rw"(sct),
                   "rw"(sel), "rw"(dst), "rw"(mask), "P"(C * 32), "P"(C * 8), "P"(C * 2048), "P"((C + 1) * 2048));
#undef ROW
#undef PACK
#undef PACK2
#endif
}

template <int C>
V4P_INLINE void ld_convert_all(const Blk8 (&r)[8], const Blk2& sct, const Blk16& sel, uint32_t mask, uint32_t dst) {
    ld_convert_chunk<C>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], sct, sel, mask, dst);
    if constexpr (C + 2 < 16) ld_convert_all<C + 2>(r, sct, sel, mask, dst);
}

// MXFP4 extra cache: chunks C and C + 1 (64 E2M1 nibbles = 32 B = 8 dwords per key, at byte offset C * 16 in r[i]).
// Four bdpas.e2m1.e2m1.8.8 produce CVA (chunk C) and CVB (chunk C + 1) directly in the SLM BF16 layout.
template <int C>
V4P_INLINE void ld_convert_chunk_mxfp4(const Blk8& r0, const Blk8& r1, const Blk8& r2, const Blk8& r3, const Blk8& r4,
                                       const Blk8& r5, const Blk8& r6, const Blk8& r7, const Blk2& sct,
                                       const Blk16& sel, uint32_t mask, uint32_t dst) {
#if defined(__SYCL_DEVICE_ONLY__)
#define ROW(i) ".decl R" #i " v_type=G type=UD num_elts=8 alias=<%" #i ",%12>\n"
#define PACK(i, br, bs) "and (M1_NM, 8) PK(" #br "," #bs ")<1> R" #i "(0,0)<1;1,0> %11(0," #i ")<0;1,0>\n"
    asm volatile("{\n"
                 ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7)
                 ".decl KS v_type=G type=UB num_elts=16 alias=<%8,%13>\n"
                 ".decl S4 v_type=G type=UB num_elts=64 align=wordx32\n"
                 ".decl SEL0 v_type=G type=UD num_elts=128 alias=<%9,384>\n"
                 ".decl SEL1 v_type=G type=UD num_elts=128 alias=<%9,256>\n"
                 ".decl SEL2 v_type=G type=UD num_elts=128 alias=<%9,128>\n"
                 ".decl SEL3 v_type=G type=UD num_elts=128 alias=<%9,0>\n"
                 ".decl ONE v_type=G type=UB num_elts=64 alias=<%9,960>\n"
                 ".decl PK v_type=G type=UD num_elts=64 align=wordx32\n"
                 ".decl CVA v_type=G type=bf num_elts=256 align=wordx32\n"
                 ".decl CVAB v_type=G type=bf num_elts=128 alias=<CVA,256>\n"
                 ".decl CVB v_type=G type=bf num_elts=256 align=wordx32\n"
                 ".decl CVBB v_type=G type=bf num_elts=128 alias=<CVB,256>\n"
                 "mov (M1_NM, 8) S4(0,0)<1> KS(0,0)<1;1,0>\n"
                 "mov (M1_NM, 8) S4(0,32)<1> KS(0,8)<1;1,0>\n"
                 PACK(0, 0, 0) PACK(1, 0, 8) PACK(2, 1, 0) PACK(3, 1, 8)
                 PACK(4, 2, 0) PACK(5, 2, 8) PACK(6, 3, 0) PACK(7, 3, 8)
                 "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CVA.0 %%null.0 SEL0.0 PK.0 ONE(0,0) S4(0,0)\n"
                 "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CVAB.0 %%null.0 SEL1.0 PK.0 ONE(0,0) S4(0,0)\n"
                 "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CVB.0 %%null.0 SEL2.0 PK.0 ONE(0,0) S4(0,0)\n"
                 "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CVBB.0 %%null.0 SEL3.0 PK.0 ONE(0,0) S4(0,0)\n"
                 "lsc_store.slm (M1_NM, 1) flat[%10+%14]:a32 CVA:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%10+%15]:a32 CVB:d64x64t\n"
                 "}\n"
                 :
                 : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7), "rw"(sct),
                   "rw"(sel), "rw"(dst), "rw"(mask), "P"(C * 16), "P"(C * 8), "P"(C * 2048), "P"((C + 1) * 2048));
#undef ROW
#undef PACK
#endif
}

template <int C>
V4P_INLINE void ld_convert_all_mxfp4(const Blk8 (&r)[8], const Blk2& sct, const Blk16& sel, uint32_t mask,
                                     uint32_t dst) {
    ld_convert_chunk_mxfp4<C>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], sct, sel, mask, dst);
    if constexpr (C + 2 < 16) ld_convert_all_mxfp4<C + 2>(r, sct, sel, mask, dst);
}

// BF16 KV (512 bf16 = 1024 B/row): pack chunks C and C + 1 directly into the SLM BF16 layout
// ([d 0..15] in GRFs 0..3, [d 16..31] in GRFs 4..7) under the per-key mask, skipping bdpas.
template <int C>
V4P_INLINE void ld_pack_bf16_chunk(const Blk8& r0, const Blk8& r1, const Blk8& r2, const Blk8& r3, const Blk8& r4,
                                   const Blk8& r5, const Blk8& r6, const Blk8& r7, uint32_t mask, uint32_t dst) {
#if defined(__SYCL_DEVICE_ONLY__)
#define ROWA(i) ".decl RA" #i " v_type=G type=UD num_elts=16 alias=<%" #i ",%10>\n"
#define ROWB(i) ".decl RB" #i " v_type=G type=UD num_elts=16 alias=<%" #i ",%11>\n"
#define PACKA(i, g0, g1, s)                                                                                            \
    "and (M1_NM, 8) CVA(" #g0 "," #s ")<1> RA" #i "(0,0)<1;1,0> %9(0," #i ")<0;1,0>\n"                                 \
    "and (M1_NM, 8) CVA(" #g1 "," #s ")<1> RA" #i "(0,8)<1;1,0> %9(0," #i ")<0;1,0>\n"
#define PACKB(i, g0, g1, s)                                                                                            \
    "and (M1_NM, 8) CVB(" #g0 "," #s ")<1> RB" #i "(0,0)<1;1,0> %9(0," #i ")<0;1,0>\n"                                 \
    "and (M1_NM, 8) CVB(" #g1 "," #s ")<1> RB" #i "(0,8)<1;1,0> %9(0," #i ")<0;1,0>\n"
    asm volatile("{\n"
                 ROWA(0) ROWA(1) ROWA(2) ROWA(3) ROWA(4) ROWA(5) ROWA(6) ROWA(7)
                 ROWB(0) ROWB(1) ROWB(2) ROWB(3) ROWB(4) ROWB(5) ROWB(6) ROWB(7)
                 ".decl CVA v_type=G type=UD num_elts=128 align=wordx32\n"
                 ".decl CVB v_type=G type=UD num_elts=128 align=wordx32\n"
                 PACKA(0, 0, 4, 0) PACKA(1, 0, 4, 8) PACKA(2, 1, 5, 0) PACKA(3, 1, 5, 8)
                 PACKA(4, 2, 6, 0) PACKA(5, 2, 6, 8) PACKA(6, 3, 7, 0) PACKA(7, 3, 7, 8)
                 PACKB(0, 0, 4, 0) PACKB(1, 0, 4, 8) PACKB(2, 1, 5, 0) PACKB(3, 1, 5, 8)
                 PACKB(4, 2, 6, 0) PACKB(5, 2, 6, 8) PACKB(6, 3, 7, 0) PACKB(7, 3, 7, 8)
                 "lsc_store.slm (M1_NM, 1) flat[%8+%12]:a32 CVA:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%8+%13]:a32 CVB:d64x64t\n"
                 "}\n"
                 :
                 : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
                   "rw"(dst), "rw"(mask), "P"((C & 7) * 64), "P"(((C & 7) + 1) * 64),
                   "P"(C * 2048), "P"((C + 1) * 2048));
#undef ROWA
#undef ROWB
#undef PACKA
#undef PACKB
#endif
}

template <int C>
V4P_INLINE void ld_pack_bf16_half(const Blk8 (&r)[8], uint32_t mask, uint32_t dst) {
    ld_pack_bf16_chunk<C>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], mask, dst);
    if constexpr ((C & 7) + 2 < 8) ld_pack_bf16_half<C + 2>(r, mask, dst);
}

// Pack 128 B (64 bf16 RoPE = chunks 16 and 17) of 8 keys into SLM under per-key mask.
V4P_INLINE void ld_pack_bf16_rope(const Blk2 (&r)[8], uint32_t mask, uint32_t dst) {
#if defined(__SYCL_DEVICE_ONLY__)
#define ROWA(i) ".decl RA" #i " v_type=G type=UD num_elts=16 alias=<%" #i ",0>\n"
#define ROWB(i) ".decl RB" #i " v_type=G type=UD num_elts=16 alias=<%" #i ",64>\n"
#define PACKA(i, g0, g1, s)                                                                                            \
    "and (M1_NM, 8) CVA(" #g0 "," #s ")<1> RA" #i "(0,0)<1;1,0> %9(0," #i ")<0;1,0>\n"                                 \
    "and (M1_NM, 8) CVA(" #g1 "," #s ")<1> RA" #i "(0,8)<1;1,0> %9(0," #i ")<0;1,0>\n"
#define PACKB(i, g0, g1, s)                                                                                            \
    "and (M1_NM, 8) CVB(" #g0 "," #s ")<1> RB" #i "(0,0)<1;1,0> %9(0," #i ")<0;1,0>\n"                                 \
    "and (M1_NM, 8) CVB(" #g1 "," #s ")<1> RB" #i "(0,8)<1;1,0> %9(0," #i ")<0;1,0>\n"
    asm volatile("{\n"
                 ROWA(0) ROWA(1) ROWA(2) ROWA(3) ROWA(4) ROWA(5) ROWA(6) ROWA(7)
                 ROWB(0) ROWB(1) ROWB(2) ROWB(3) ROWB(4) ROWB(5) ROWB(6) ROWB(7)
                 ".decl CVA v_type=G type=UD num_elts=128 align=wordx32\n"
                 ".decl CVB v_type=G type=UD num_elts=128 align=wordx32\n"
                 PACKA(0, 0, 4, 0) PACKA(1, 0, 4, 8) PACKA(2, 1, 5, 0) PACKA(3, 1, 5, 8)
                 PACKA(4, 2, 6, 0) PACKA(5, 2, 6, 8) PACKA(6, 3, 7, 0) PACKA(7, 3, 7, 8)
                 PACKB(0, 0, 4, 0) PACKB(1, 0, 4, 8) PACKB(2, 1, 5, 0) PACKB(3, 1, 5, 8)
                 PACKB(4, 2, 6, 0) PACKB(5, 2, 6, 8) PACKB(6, 3, 7, 0) PACKB(7, 3, 7, 8)
                 "lsc_store.slm (M1_NM, 1) flat[%8+32768]:a32 CVA:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%8+34816]:a32 CVB:d64x64t\n"
                 "}\n"
                 :
                 : "rw"(r[0]), "rw"(r[1]), "rw"(r[2]), "rw"(r[3]), "rw"(r[4]), "rw"(r[5]), "rw"(r[6]), "rw"(r[7]),
                   "rw"(dst), "rw"(mask));
#undef ROWA
#undef ROWB
#undef PACKA
#undef PACKB
#endif
}

struct LdTile {
    Blk8 r[8];
    Blk4 sc;        // scale bytes as gathered: [dword e][lane = key]
    uint32_t mask;  // lane's key: ~0u valid, 0 invalid
    float bias;     // lane's key: 0 or -inf
    bool is_mxfp4;  // true for MXFP4 extra tiles (256 B packed E2M1 in lower 4 GRFs of r[i])
};

struct LdTileV32 {
    Blk8 r[8];
    Blk2 rope[8];   // 128 B (64 bf16 RoPE) per key
    Blk4 sc;        // 4 float32 scales per key: [group e][lane = key]
    uint32_t mask;  // lane's key: ~0u valid, 0 invalid
    float bias;     // lane's key: 0 or -inf
};

template <bool Streaming = true, class Off> V4P_INLINE void ld_load_rows_512(const uint8_t* kv, Off off, Blk8 (&r)[8]) {
    ld_load_row<0, Streaming>(kv, off, r[0]);
    ld_load_row<1, Streaming>(kv, off, r[1]);
    ld_load_row<2, Streaming>(kv, off, r[2]);
    ld_load_row<3, Streaming>(kv, off, r[3]);
    ld_load_row<4, Streaming>(kv, off, r[4]);
    ld_load_row<5, Streaming>(kv, off, r[5]);
    ld_load_row<6, Streaming>(kv, off, r[6]);
    ld_load_row<7, Streaming>(kv, off, r[7]);
}

template <bool Streaming = true, class Off> V4P_INLINE void ld_load_rows_128(const uint8_t* kv, Off off, Blk2 (&r)[8]) {
    ld_load_row_128<0, Streaming>(kv, off, r[0]);
    ld_load_row_128<1, Streaming>(kv, off, r[1]);
    ld_load_row_128<2, Streaming>(kv, off, r[2]);
    ld_load_row_128<3, Streaming>(kv, off, r[3]);
    ld_load_row_128<4, Streaming>(kv, off, r[4]);
    ld_load_row_128<5, Streaming>(kv, off, r[5]);
    ld_load_row_128<6, Streaming>(kv, off, r[6]);
    ld_load_row_128<7, Streaming>(kv, off, r[7]);
}

template <class Off> V4P_INLINE void ld_load_rows_256(const uint8_t* kv, Off off, Blk8 (&r)[8]) {
    ld_load_row_256<0>(kv, off, r[0]);
    ld_load_row_256<1>(kv, off, r[1]);
    ld_load_row_256<2>(kv, off, r[2]);
    ld_load_row_256<3>(kv, off, r[3]);
    ld_load_row_256<4>(kv, off, r[4]);
    ld_load_row_256<5>(kv, off, r[5]);
    ld_load_row_256<6>(kv, off, r[6]);
    ld_load_row_256<7>(kv, off, r[7]);
}

template <class Off> V4P_INLINE void ld_prefetch_rows_512(const uint8_t* kv, Off off) {
    ld_prefetch_row<0>(kv, off);
    ld_prefetch_row<1>(kv, off);
    ld_prefetch_row<2>(kv, off);
    ld_prefetch_row<3>(kv, off);
    ld_prefetch_row<4>(kv, off);
    ld_prefetch_row<5>(kv, off);
    ld_prefetch_row<6>(kv, off);
    ld_prefetch_row<7>(kv, off);
}

template <class Off> V4P_INLINE void ld_prefetch_rows_256(const uint8_t* kv, Off off) {
    ld_prefetch_row_256<0>(kv, off);
    ld_prefetch_row_256<1>(kv, off);
    ld_prefetch_row_256<2>(kv, off);
    ld_prefetch_row_256<3>(kv, off);
    ld_prefetch_row_256<4>(kv, off);
    ld_prefetch_row_256<5>(kv, off);
    ld_prefetch_row_256<6>(kv, off);
    ld_prefetch_row_256<7>(kv, off);
}

// Rows and scales of the 8 keys whose byte offsets are in lanes 0..7 of `off` (invalid keys read row 0 of the cache;
// the conversion zeroes their codes and scales).
template <bool Scaled, class Off> V4P_INLINE void ld_load_tile(const uint8_t* kv, Off off, LdTile& t) {
    if constexpr (Scaled) {
        const auto sc = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(kv + off + kD);
        t.sc[0] = sc[0];
        t.sc[1] = sc[1];
        t.sc[2] = sc[2];
        t.sc[3] = sc[3];
    }
    ld_load_rows_512(kv, off, t.r);
    t.is_mxfp4 = false;
}

template <class Off>
V4P_INLINE void ld_load_tile_mxfp4(const uint8_t* kv, Off data_off, Off scale_off, LdTile& t) {
    const auto sc = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(kv + scale_off);
    t.sc[0] = sc[0];
    t.sc[1] = sc[1];
    t.sc[2] = sc[2];
    t.sc[3] = sc[3];
    ld_load_rows_256(kv, data_off, t.r);
    t.is_mxfp4 = true;
}

template <class Off> V4P_INLINE void ld_load_tile_v32(const uint8_t* kv, Off off, LdTileV32& t) {
    const auto sc = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(kv + off + kD);
    t.sc[0] = sc[0];
    t.sc[1] = sc[1];
    t.sc[2] = sc[2];
    t.sc[3] = sc[3];
    ld_load_rows_512(kv, off, t.r);
    ld_load_rows_128(kv + 528, off, t.rope);
}

// ---- QK role ---------------------------------------------------------------------------------------------------

#define QK_BF_BLOCK(SRC0)                                                                                              \
    "{\n"                                                                                                              \
    ".decl SA v_type=G type=F num_elts=128 alias=<%0,0>\n"                                                             \
    ".decl Q0 v_type=G type=UD num_elts=128 alias=<%1,0>\n"                                                            \
    ".decl Q1 v_type=G type=UD num_elts=128 alias=<%2,0>\n"                                                            \
    ".decl KA v_type=G type=UD num_elts=64 alias=<%3,0>\n"                                                             \
    ".decl KB v_type=G type=UD num_elts=64 alias=<%3,256>\n"                                                           \
    "dpas.bf.bf.8.8 (M1_NM, 16) SA.0 " SRC0 " Q0.0 KA(0,0)\n"                                                          \
    "dpas.bf.bf.8.8 (M1_NM, 16) SA.0 SA.0 Q1.0 KB(0,0)\n"                                                              \
    "}\n"

// S[8 keys][16 heads] += Q(d 32C..32C+31) . K block; one accumulator per asm statement (IGC copies them otherwise).
template <int C> V4P_INLINE void qk_block(Acc8& s, const Blk8& q0, const Blk8& q1, const Blk8& k) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (C == 0) {
        asm(QK_BF_BLOCK("%%null.0") : "=rw"(s) : "rw"(q0), "rw"(q1), "rw"(k));
    } else {
        asm(QK_BF_BLOCK("SA.0") : "+rw"(s) : "rw"(q0), "rw"(q1), "rw"(k));
    }
#endif
}

// S[key block KB] += bias of its 8 keys (GRF KB of the bias block, dwords 0..7).
template <int KB> V4P_INLINE void qk_bias(Acc8& s, const Blk4& bias) {
#if defined(__SYCL_DEVICE_ONLY__)
#define BADD(e) "add (M1_NM, 16) SA(" #e ",0)<1> SA(" #e ",0)<1;1,0> BK(0," #e ")<0;1,0>\n"
    asm("{\n"
        ".decl SA v_type=G type=F num_elts=128 alias=<%0,0>\n"
        ".decl BK v_type=G type=F num_elts=16 alias=<%1,%2>\n"
        BADD(0) BADD(1) BADD(2) BADD(3) BADD(4) BADD(5) BADD(6) BADD(7)
        "}\n"
        : "+rw"(s)
        : "rw"(bias), "P"(KB * 64));
#undef BADD
#endif
}

V4P_INLINE void qk_add_acc(Acc8& dst, const Acc8& other) {
#if defined(__SYCL_DEVICE_ONLY__)
#define AADD(e) "add (M1_NM, 16) DA(" #e ",0)<1> DA(" #e ",0)<1;1,0> OA(" #e ",0)<1;1,0>\n"
    asm("{\n"
        ".decl DA v_type=G type=F num_elts=128 alias=<%0,0>\n"
        ".decl OA v_type=G type=F num_elts=128 alias=<%1,0>\n"
        AADD(0) AADD(1) AADD(2) AADD(3) AADD(4) AADD(5) AADD(6) AADD(7)
        "}\n"
        : "+rw"(dst)
        : "rw"(other));
#undef AADD
#endif
}

template <int Chunks = 16> struct QkThread {
    Blk8 q[2 * Chunks]; // [d group of 16][8 d pairs][lane = head]
    Acc8 s[4];          // [key block][8 keys][lane = head]
};

template <int HalfChunks> struct QkSplitDThread {
    Blk8 q[2][2 * HalfChunks]; // [0 = own 16h, 1 = partner 16h][d group of 16]
    Acc8 s[2][4];              // [0 = own 16h, 1 = partner 16h][key block 0..3]
};

// One transposed 2D block load of 16 dwords x 16 rows (DQk*2 B rows at `base`, column x in dwords) into two Q
// registers: q[g0] = dwords x..x+7 of every row (lanes = rows), q[g0 + 1] = dwords x+8..x+15.
template <uint32_t DQk = 512> V4P_INLINE void q_block(Blk8& qa, Blk8& qb, uint64_t base, uint32_t x) {
#if defined(__SYCL_DEVICE_ONLY__)
    Blk16 v {};
    asm volatile("{\n"
                 ".decl QP v_type=G type=d num_elts=8 align=wordx32\n"
                 ".decl QPB v_type=G type=uq num_elts=1 alias=<QP,0>\n"
                 "mov (M1_NM, 1) QPB(0,0)<1> %1(0,0)<0;1,0>\n"
                 "mov (M1_NM, 1) QP(0,2)<1> %3:d\n"
                 "mov (M1_NM, 1) QP(0,3)<1> 0xF:d\n"
                 "mov (M1_NM, 1) QP(0,4)<1> %3:d\n"
                 "mov (M1_NM, 1) QP(0,5)<1> %2(0,0)<0;1,0>\n"
                 "mov (M1_NM, 1) QP(0,6)<1> 0x0:d\n"
                 "mov (M1_NM, 1) QP(0,7)<1> 0xF0F:d\n"
                 "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d32.1x16x16tn flat[QP+(0,0)]\n"
                 "}\n"
                 : "=rw"(v)
                 : "rw.u"(base), "rw.u"(x), "P"(DQk * 2u - 1u));
    for (int e = 0; e < 8; ++e) {
        qa[e] = v[e];
        qb[e] = v[8 + e];
    }
#endif
}

// Q of 16 heads (16 rows of DQk*2 B at `base`): Chunks block loads, block m giving q[2m] and q[2m + 1].
template <int Chunks, int M = 0> V4P_INLINE void q_load(QkThread<Chunks>& t, uint64_t base) {
    q_block<uint32_t(Chunks * 32)>(t.q[2 * M], t.q[2 * M + 1], base, M * 16);
    if constexpr (M + 1 < Chunks) q_load<Chunks, M + 1>(t, base);
}

// Split-D Q load: 32 heads (own 16 + partner 16) x HalfChunks chunks starting at D-half `dh`.
template <int HalfChunks, uint32_t DQk, int M = 0>
V4P_INLINE void q_load_splitd(QkSplitDThread<HalfChunks>& t, uint64_t own_base, uint64_t partner_base, uint32_t dh) {
    const uint32_t x = (dh * uint32_t(HalfChunks) + uint32_t(M)) * 16u;
    q_block<DQk>(t.q[0][2 * M], t.q[0][2 * M + 1], own_base, x);
    q_block<DQk>(t.q[1][2 * M], t.q[1][2 * M + 1], partner_base, x);
    if constexpr (M + 1 < HalfChunks) q_load_splitd<HalfChunks, DQk, M + 1>(t, own_base, partner_base, dh);
}

// Split-D Q load for V3.2 (d_qk=576): 8 FP8 chunks (dh*8..dh*8+7) + 1 RoPE chunk (16+dh).
template <int M = 0>
V4P_INLINE void q_load_splitd_v32(QkSplitDThread<9>& t, uint64_t own_base, uint64_t partner_base, uint32_t dh) {
    const uint32_t chunk = (M < 8) ? (dh * 8u + uint32_t(M)) : (16u + dh);
    const uint32_t x = chunk * 16u;
    q_block<576u>(t.q[0][2 * M], t.q[0][2 * M + 1], own_base, x);
    q_block<576u>(t.q[1][2 * M], t.q[1][2 * M + 1], partner_base, x);
    if constexpr (M + 1 < 9) q_load_splitd_v32<M + 1>(t, own_base, partner_base, dh);
}

// 16 heads of Q (16 KiB for d=512, 18 KiB for d=576) into the caches.
template <uint32_t DQk = 512> V4P_INLINE void q_prefetch(uint64_t addr) {
#if defined(__SYCL_DEVICE_ONLY__)
#define PF(imm) "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %%null:d64x64t flat[ADDR+" #imm "]:a64\n"
    asm volatile("{\n"
                 ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 "mov (M1_NM, 1) ADDR(0,0)<1> %0(0,0)<0;1,0>\n"
                 PF(0x0) PF(0x200) PF(0x400) PF(0x600) PF(0x800) PF(0xA00) PF(0xC00) PF(0xE00)
                 PF(0x1000) PF(0x1200) PF(0x1400) PF(0x1600) PF(0x1800) PF(0x1A00) PF(0x1C00) PF(0x1E00)
                 PF(0x2000) PF(0x2200) PF(0x2400) PF(0x2600) PF(0x2800) PF(0x2A00) PF(0x2C00) PF(0x2E00)
                 PF(0x3000) PF(0x3200) PF(0x3400) PF(0x3600) PF(0x3800) PF(0x3A00) PF(0x3C00) PF(0x3E00)
                 "}\n"
                 :
                 : "rw.u"(addr));
    if constexpr (DQk == 576) {
        asm volatile("{\n"
                     ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     "mov (M1_NM, 1) ADDR(0,0)<1> %0(0,0)<0;1,0>\n"
                     PF(0x4000) PF(0x4200) PF(0x4400) PF(0x4600)
                     "}\n"
                     :
                     : "rw.u"(addr));
    }
#undef PF
#endif
}

// Chunk C of the tile; the four loads of chunk C + 1 are issued before its dot products.
template <int C, int Chunks = 16>
V4P_INLINE void qk_chunk(QkThread<Chunks>& t, uint32_t kbase, const Blk8& k0, const Blk8& k1, const Blk8& k2,
                         const Blk8& k3) {
    Blk8 n0 {}, n1 {}, n2 {}, n3 {};
    if constexpr (C + 1 < Chunks) {
        slm_load_512<(C + 1) * 2048>(kbase, n0);
        slm_load_512<(C + 1) * 2048 + 512>(kbase, n1);
        slm_load_512<(C + 1) * 2048 + 1024>(kbase, n2);
        slm_load_512<(C + 1) * 2048 + 1536>(kbase, n3);
    } else {
        n0 = k0;
        n1 = k1;
        n2 = k2;
        n3 = k3;
    }
    // otherwise the scheduler moves the loads above in between the dot products, which then wait for them
    order_fence();
    qk_block<C>(t.s[0], t.q[2 * C], t.q[2 * C + 1], k0);
    qk_block<C>(t.s[1], t.q[2 * C], t.q[2 * C + 1], k1);
    qk_block<C>(t.s[2], t.q[2 * C], t.q[2 * C + 1], k2);
    qk_block<C>(t.s[3], t.q[2 * C], t.q[2 * C + 1], k3);
    if constexpr (C + 1 < Chunks) qk_chunk<C + 1, Chunks>(t, kbase, n0, n1, n2, n3);
}

// Split-D QK chunk: each K block read from SLM is reused across both 16-head groups (2x DPAS per SLM read).
template <int C, int HalfChunks>
V4P_INLINE void qk_chunk_splitd(QkSplitDThread<HalfChunks>& t, uint32_t kbase_dh, const Blk8& k0, const Blk8& k1,
                                const Blk8& k2, const Blk8& k3) {
    Blk8 n0 {}, n1 {}, n2 {}, n3 {};
    if constexpr (C + 1 < HalfChunks) {
        slm_load_512<(C + 1) * 2048>(kbase_dh, n0);
        slm_load_512<(C + 1) * 2048 + 512>(kbase_dh, n1);
        slm_load_512<(C + 1) * 2048 + 1024>(kbase_dh, n2);
        slm_load_512<(C + 1) * 2048 + 1536>(kbase_dh, n3);
    }
    order_fence();
    qk_block<C>(t.s[0][0], t.q[0][2 * C], t.q[0][2 * C + 1], k0);
    qk_block<C>(t.s[1][0], t.q[1][2 * C], t.q[1][2 * C + 1], k0);
    qk_block<C>(t.s[0][1], t.q[0][2 * C], t.q[0][2 * C + 1], k1);
    qk_block<C>(t.s[1][1], t.q[1][2 * C], t.q[1][2 * C + 1], k1);
    qk_block<C>(t.s[0][2], t.q[0][2 * C], t.q[0][2 * C + 1], k2);
    qk_block<C>(t.s[1][2], t.q[1][2 * C], t.q[1][2 * C + 1], k2);
    qk_block<C>(t.s[0][3], t.q[0][2 * C], t.q[0][2 * C + 1], k3);
    qk_block<C>(t.s[1][3], t.q[1][2 * C], t.q[1][2 * C + 1], k3);
    if constexpr (C + 1 < HalfChunks) qk_chunk_splitd<C + 1, HalfChunks>(t, kbase_dh, n0, n1, n2, n3);
}

// V3.2 FP32 scale accumulation: for group G == 0, dst = src * sc[KB]; for G > 0, dst += src * sc[KB].
template <int G, int KB> V4P_INLINE void qk_scale_acc(Acc8& dst, const Acc8& src, const Blk4& sc) {
#if defined(__SYCL_DEVICE_ONLY__)
#define SMUL(e) "mul (M1_NM, 16) DST(" #e ",0)<1> SRC(" #e ",0)<1;1,0> SC(0," #e ")<0;1,0>\n"
// vISA mad computes dst = src0 * src1 + src2
#define SMAD(e) "mad (M1_NM, 16) DST(" #e ",0)<1> SRC(" #e ",0)<1;1,0> SC(0," #e ")<0;1,0> DST(" #e ",0)<1;1,0>\n"
    if constexpr (G == 0) {
        asm("{\n"
            ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl SRC v_type=G type=F num_elts=128 alias=<%1,0>\n"
            ".decl SC v_type=G type=F num_elts=16 alias=<%2,%3>\n"
            SMUL(0) SMUL(1) SMUL(2) SMUL(3) SMUL(4) SMUL(5) SMUL(6) SMUL(7)
            "}\n"
            : "=rw"(dst)
            : "rw"(src), "rw"(sc), "P"(KB * 64));
    } else {
        asm("{\n"
            ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl SRC v_type=G type=F num_elts=128 alias=<%1,0>\n"
            ".decl SC v_type=G type=F num_elts=16 alias=<%2,%3>\n"
            SMAD(0) SMAD(1) SMAD(2) SMAD(3) SMAD(4) SMAD(5) SMAD(6) SMAD(7)
            "}\n"
            : "+rw"(dst)
            : "rw"(src), "rw"(sc), "P"(KB * 64));
    }
#undef SMUL
#undef SMAD
#endif
}

// V3.2 QK over 18 chunks (4 FP8 scale groups of 4 chunks = 128 d each, plus 2 unscaled BF16 RoPE chunks).
template <int C, int BiasOff = int(Layout<false, 18, 64, true>::bias_off)>
V4P_INLINE void qk_chunk_v32_step(QkThread<18>& t, Acc8 (&tmp)[4], uint32_t kbase, uint32_t scale_off,
                                  const Blk8& k0, const Blk8& k1, const Blk8& k2, const Blk8& k3, Blk4& bias) {
    Blk8 n0 {}, n1 {}, n2 {}, n3 {};
    Blk4 sc {};
    if constexpr (C + 1 < 18) {
        slm_load_512<(C + 1) * 2048>(kbase, n0);
        slm_load_512<(C + 1) * 2048 + 512>(kbase, n1);
        slm_load_512<(C + 1) * 2048 + 1024>(kbase, n2);
        slm_load_512<(C + 1) * 2048 + 1536>(kbase, n3);
    } else {
        slm_load_256<BiasOff>(kbase, bias);
    }
    if constexpr (C < 16 && (C & 3) == 3) {
        constexpr int G = C / 4;
        slm_load_256<G * 256>(kbase + scale_off, sc);
    }
    order_fence();
    if constexpr (C < 16) {
        constexpr int kLocal = C & 3;
        qk_block<kLocal>(tmp[0], t.q[2 * C], t.q[2 * C + 1], k0);
        qk_block<kLocal>(tmp[1], t.q[2 * C], t.q[2 * C + 1], k1);
        qk_block<kLocal>(tmp[2], t.q[2 * C], t.q[2 * C + 1], k2);
        qk_block<kLocal>(tmp[3], t.q[2 * C], t.q[2 * C + 1], k3);
        if constexpr (kLocal == 3) {
            constexpr int G = C / 4;
            qk_scale_acc<G, 0>(t.s[0], tmp[0], sc);
            qk_scale_acc<G, 1>(t.s[1], tmp[1], sc);
            qk_scale_acc<G, 2>(t.s[2], tmp[2], sc);
            qk_scale_acc<G, 3>(t.s[3], tmp[3], sc);
        }
    } else {
        qk_block<1>(t.s[0], t.q[2 * C], t.q[2 * C + 1], k0);
        qk_block<1>(t.s[1], t.q[2 * C], t.q[2 * C + 1], k1);
        qk_block<1>(t.s[2], t.q[2 * C], t.q[2 * C + 1], k2);
        qk_block<1>(t.s[3], t.q[2 * C], t.q[2 * C + 1], k3);
    }
    if constexpr (C + 1 < 18) qk_chunk_v32_step<C + 1, BiasOff>(t, tmp, kbase, scale_off, n0, n1, n2, n3, bias);
}

// Split-D V3.2 QK over 9 chunks (2 FP8 scale groups of 4 chunks + 1 RoPE chunk).
// Group 0 accumulates directly into t.s and scales in-place to save 64 GRFs.
template <int C>
V4P_INLINE void qk_chunk_splitd_v32(QkSplitDThread<9>& t, Acc8 (&tmp)[2][4], uint32_t kbase_fp8, uint32_t kbase_rope,
                                    uint32_t kbase_sc, const Blk8& k0, const Blk8& k1, const Blk8& k2,
                                    const Blk8& k3) {
    Blk8 n0 {}, n1 {}, n2 {}, n3 {};
    Blk4 sc {};
    if constexpr (C + 1 < 8) {
        slm_load_512<(C + 1) * 2048>(kbase_fp8, n0);
        slm_load_512<(C + 1) * 2048 + 512>(kbase_fp8, n1);
        slm_load_512<(C + 1) * 2048 + 1024>(kbase_fp8, n2);
        slm_load_512<(C + 1) * 2048 + 1536>(kbase_fp8, n3);
    } else if constexpr (C == 7) {
        slm_load_512<0>(kbase_rope, n0);
        slm_load_512<512>(kbase_rope, n1);
        slm_load_512<1024>(kbase_rope, n2);
        slm_load_512<1536>(kbase_rope, n3);
    }
    if constexpr (C == 3) {
        slm_load_256<0>(kbase_sc, sc);
    } else if constexpr (C == 7) {
        slm_load_256<256>(kbase_sc, sc);
    }
    order_fence();
    if constexpr (C < 4) {
        qk_block<C>(t.s[0][0], t.q[0][2 * C], t.q[0][2 * C + 1], k0);
        qk_block<C>(t.s[1][0], t.q[1][2 * C], t.q[1][2 * C + 1], k0);
        qk_block<C>(t.s[0][1], t.q[0][2 * C], t.q[0][2 * C + 1], k1);
        qk_block<C>(t.s[1][1], t.q[1][2 * C], t.q[1][2 * C + 1], k1);
        qk_block<C>(t.s[0][2], t.q[0][2 * C], t.q[0][2 * C + 1], k2);
        qk_block<C>(t.s[1][2], t.q[1][2 * C], t.q[1][2 * C + 1], k2);
        qk_block<C>(t.s[0][3], t.q[0][2 * C], t.q[0][2 * C + 1], k3);
        qk_block<C>(t.s[1][3], t.q[1][2 * C], t.q[1][2 * C + 1], k3);
        if constexpr (C == 3) {
            qk_scale_acc<0, 0>(t.s[0][0], t.s[0][0], sc);
            qk_scale_acc<0, 1>(t.s[0][1], t.s[0][1], sc);
            qk_scale_acc<0, 2>(t.s[0][2], t.s[0][2], sc);
            qk_scale_acc<0, 3>(t.s[0][3], t.s[0][3], sc);
            qk_scale_acc<0, 0>(t.s[1][0], t.s[1][0], sc);
            qk_scale_acc<0, 1>(t.s[1][1], t.s[1][1], sc);
            qk_scale_acc<0, 2>(t.s[1][2], t.s[1][2], sc);
            qk_scale_acc<0, 3>(t.s[1][3], t.s[1][3], sc);
        }
    } else if constexpr (C < 8) {
        constexpr int kLocal = C - 4;
        qk_block<kLocal>(tmp[0][0], t.q[0][2 * C], t.q[0][2 * C + 1], k0);
        qk_block<kLocal>(tmp[1][0], t.q[1][2 * C], t.q[1][2 * C + 1], k0);
        qk_block<kLocal>(tmp[0][1], t.q[0][2 * C], t.q[0][2 * C + 1], k1);
        qk_block<kLocal>(tmp[1][1], t.q[1][2 * C], t.q[1][2 * C + 1], k1);
        qk_block<kLocal>(tmp[0][2], t.q[0][2 * C], t.q[0][2 * C + 1], k2);
        qk_block<kLocal>(tmp[1][2], t.q[1][2 * C], t.q[1][2 * C + 1], k2);
        qk_block<kLocal>(tmp[0][3], t.q[0][2 * C], t.q[0][2 * C + 1], k3);
        qk_block<kLocal>(tmp[1][3], t.q[1][2 * C], t.q[1][2 * C + 1], k3);
        if constexpr (C == 7) {
            qk_scale_acc<1, 0>(t.s[0][0], tmp[0][0], sc);
            qk_scale_acc<1, 1>(t.s[0][1], tmp[0][1], sc);
            qk_scale_acc<1, 2>(t.s[0][2], tmp[0][2], sc);
            qk_scale_acc<1, 3>(t.s[0][3], tmp[0][3], sc);
            qk_scale_acc<1, 0>(t.s[1][0], tmp[1][0], sc);
            qk_scale_acc<1, 1>(t.s[1][1], tmp[1][1], sc);
            qk_scale_acc<1, 2>(t.s[1][2], tmp[1][2], sc);
            qk_scale_acc<1, 3>(t.s[1][3], tmp[1][3], sc);
        }
    } else {
        qk_block<1>(t.s[0][0], t.q[0][2 * C], t.q[0][2 * C + 1], k0);
        qk_block<1>(t.s[1][0], t.q[1][2 * C], t.q[1][2 * C + 1], k0);
        qk_block<1>(t.s[0][1], t.q[0][2 * C], t.q[0][2 * C + 1], k1);
        qk_block<1>(t.s[1][1], t.q[1][2 * C], t.q[1][2 * C + 1], k1);
        qk_block<1>(t.s[0][2], t.q[0][2 * C], t.q[0][2 * C + 1], k2);
        qk_block<1>(t.s[1][2], t.q[1][2 * C], t.q[1][2 * C + 1], k2);
        qk_block<1>(t.s[0][3], t.q[0][2 * C], t.q[0][2 * C + 1], k3);
        qk_block<1>(t.s[1][3], t.q[1][2 * C], t.q[1][2 * C + 1], k3);
    }
    if constexpr (C + 1 < 9) qk_chunk_splitd_v32<C + 1>(t, tmp, kbase_fp8, kbase_rope, kbase_sc, n0, n1, n2, n3);
}

// P of 16 keys (one register each, lane = head) to 8 registers of bf16 pairs: dword e of lane h = keys 2e, 2e + 1.
V4P_INLINE void p_pack(Blk8& pk, const float* p) {
#if defined(__SYCL_DEVICE_ONLY__)
#define PK(g, a, b)                                                                                                    \
    "mov (M1_NM, 16) D(" #g ",0)<2> %" #a "(0,0)<1;1,0>\n"                                                             \
    "mov (M1_NM, 16) D(" #g ",1)<2> %" #b "(0,0)<1;1,0>\n"
    asm("{\n"
        ".decl D v_type=G type=bf num_elts=256 alias=<%0,0>\n"
        PK(0, 1, 2) PK(1, 3, 4) PK(2, 5, 6) PK(3, 7, 8) PK(4, 9, 10) PK(5, 11, 12) PK(6, 13, 14) PK(7, 15, 16)
        "}\n"
        : "=rw"(pk)
        : "rw"(p[0]), "rw"(p[1]), "rw"(p[2]), "rw"(p[3]), "rw"(p[4]), "rw"(p[5]), "rw"(p[6]), "rw"(p[7]),
          "rw"(p[8]), "rw"(p[9]), "rw"(p[10]), "rw"(p[11]), "rw"(p[12]), "rw"(p[13]), "rw"(p[14]), "rw"(p[15]));
#undef PK
#endif
}

// Lane h writes its 8 dwords (16 keys of P) to its own row.
V4P_INLINE void p_store(uint32_t row_addr, const Blk8& pk) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.slm (M1_NM, 16) flat[%0]:a32 %1:d32x8" : : "rw"(row_addr), "rw"(pk));
#endif
}

// QK side of the split softmax: tile maximum, reference update, S and the per-head values to the P slot.
template <bool EarlyStore = true>
V4P_INLINE void qk_handoff(const Acc8* s, float& ref, float& tmax, float sm2, float tau, bool first, uint32_t pbase,
                           uint32_t j) {
    if constexpr (EarlyStore) {
        for (int kb = 0; kb < 4; ++kb) slm_store_512(pbase + kSOff + j * 2048 + kb * 512, s[kb]);
    }
    float m[32];
    for (int kb = 0; kb < 4; ++kb)
        for (int e = 0; e < 8; ++e) m[kb * 8 + e] = s[kb][e];
    for (int n = 32; n > 1; n /= 2)
        for (int i = 0; i < n / 2; ++i) m[i] = sycl::fmax(m[2 * i], m[2 * i + 1]);
    const float tm = m[0] * sm2;
    tmax = sycl::fmax(tmax, tm);
    // The reference goes tau above a maximum that exceeds it: P stays <= 1 and the next maxima up to tau higher
    // need no rescale.
    const bool up = tm > ref;
    const float nref = up ? tm + tau : ref;
    const float fac = up ? sycl::native::exp2(ref - nref) : 1.0f;
    const uint32_t moved = (up && !first) ? 1u : 0u;
    ref = nref;
    if constexpr (!EarlyStore) {
        for (int kb = 0; kb < 4; ++kb) slm_store_512(pbase + kSOff + j * 2048 + kb * 512, s[kb]);
    }
    slm_store_64(pbase + kRefOff + j * 64, nref);
    slm_store_64(pbase + kFacOff + j * 64, fac);
    slm_store_64(pbase + kFacOff + 256 + j * 64, moved);
    // stored every tile: under `if (last)` IGC splits the hand-off into blocks
    slm_store_64(pbase + kMaxOff + j * 64, tmax);
}

// PV side: P of 16 keys for the 16 heads of group i / 2 (on the lanes), written as rows of the P slot; l is this
// thread's part of the row sums.
V4P_INLINE void pv_softmax(float& l, float sm2, bool last, uint32_t pbase, uint32_t i, uint32_t lane) {
    const uint32_t j = i >> 1, kh = i & 1;
    const uint32_t sbase = pbase + kSOff + j * 2048 + kh * 1024;
    Acc8 sa, sb;
    slm_load_512<0>(sbase, sa);
    slm_load_512<512>(sbase, sb);
    float nref, fac;
    slm_load_64(pbase + kRefOff + j * 64, nref);
    slm_load_64(pbase + kFacOff + j * 64, fac);
    float p[16], a0 = 0, a1 = 0;
    for (int e = 0; e < 8; ++e) {
        p[e] = sycl::native::exp2(sa[e] * sm2 - nref);
        a0 += p[e];
        p[8 + e] = sycl::native::exp2(sb[e] * sm2 - nref);
        a1 += p[8 + e];
    }
    l = l * fac + (a0 + a1);
    Blk8 pk;
    p_pack(pk, p);
    p_store(pbase + kh * 2048 + (16 * j + lane) * 32, pk);
    if (last) slm_store_64(pbase + kInvOff + i * 64, l);
}

// V3.2 PV softmax: computes unscaled row sums `l`, and writes 4 scale-group copies of P
// (each multiplied in FP32 by the group's per-key scale before packing to BF16).
V4P_INLINE void pv_softmax_v32(float& l, float sm2, bool last, uint32_t pbase, uint32_t pmeta,
                               uint32_t ksc_base, uint32_t i, uint32_t lane, sycl::sub_group sub) {
    const uint32_t j = i >> 1, kh = i & 1;
    const uint32_t sbase = pmeta + kSOff + j * 2048 + kh * 1024;
    Acc8 sa, sb;
    slm_load_512<0>(sbase, sa);
    slm_load_512<512>(sbase, sb);
    float nref, fac;
    slm_load_64(pmeta + kRefOff + j * 64, nref);
    slm_load_64(pmeta + kFacOff + j * 64, fac);
    // Issue all 4 scale-group loads before exp2 so SLM latency hides behind exp2.
    float sc0[4], sc1[4];
    for (uint32_t g = 0; g < 4u; ++g) {
        slm_load_64(ksc_base + g * 256u + kh * 128u, sc0[g]);
        slm_load_64(ksc_base + g * 256u + kh * 128u + 64u, sc1[g]);
    }
    float p[16], a0 = 0, a1 = 0;
    for (int e = 0; e < 8; ++e) {
        p[e] = sycl::native::exp2(sa[e] * sm2 - nref);
        a0 += p[e];
        p[8 + e] = sycl::native::exp2(sb[e] * sm2 - nref);
        a1 += p[8 + e];
    }
    l = l * fac + (a0 + a1);
    if (last) slm_store_64(pmeta + kInvOff + i * 64, l);
    for (uint32_t g = 0; g < 4u; ++g) {
        float ps[16];
        for (int e = 0; e < 8; ++e) {
            ps[e] = p[e] * sycl::select_from_group(sub, sc0[g], uint32_t(e));
            ps[8 + e] = p[8 + e] * sycl::select_from_group(sub, sc1[g], uint32_t(e));
        }
        Blk8 pk;
        p_pack(pk, ps);
        p_store(pbase + g * 4096u + kh * 2048u + (16 * j + lane) * 32, pk);
    }
}

// ---- PV role ---------------------------------------------------------------------------------------------------

// V^T of 16 keys x 32 d from two BF16 key blocks of one chunk: registers 0..7 = d 0..15, 8..15 = d 16..31, each
// [8 key pairs][lane = d] (dword = keys 2e, 2e + 1).
template <int Off0, int Off1> V4P_INLINE void vt_load(uint32_t base, Blk16& vt) {
#if defined(__SYCL_DEVICE_ONLY__)
#define IL(d, S, g)                                                                                                    \
    "mov (M1_NM, 16) VT(" #d ",0)<2> " #S "(" #g ",0)<1;1,0>\n"                                                        \
    "mov (M1_NM, 16) VT(" #d ",1)<2> " #S "(" #g ",16)<1;1,0>\n"
    asm volatile("{\n"
                 ".decl KA v_type=G type=UW num_elts=256 align=wordx32\n"
                 ".decl KB v_type=G type=UW num_elts=256 align=wordx32\n"
                 ".decl VT v_type=G type=UW num_elts=512 alias=<%0,0>\n"
                 "lsc_load.slm (M1_NM, 1) KA:d64x64t flat[%1+%2]:a32\n"
                 "lsc_load.slm (M1_NM, 1) KB:d64x64t flat[%1+%3]:a32\n"
                 IL(0, KA, 0) IL(1, KA, 1) IL(2, KA, 2) IL(3, KA, 3)
                 IL(4, KB, 0) IL(5, KB, 1) IL(6, KB, 2) IL(7, KB, 3)
                 IL(8, KA, 4) IL(9, KA, 5) IL(10, KA, 6) IL(11, KA, 7)
                 IL(12, KB, 4) IL(13, KB, 5) IL(14, KB, 6) IL(15, KB, 7)
                 "}\n"
                 : "=rw"(vt)
                 : "rw"(base), "P"(Off0), "P"(Off1));
#undef IL
#endif
}

template <int Heads = 64> struct PvThread {
    static constexpr int kHeadBlocks16 = Heads / 16;
    Blk16 vt[2][2];             // [key half][chunk within 64-d group]
    Blk8 pk[2][kHeadBlocks16];  // [key half][16 heads][16 keys bf16]
};

// O lives in the kernel-scope vISA variable PVO (256 GRFs): for `Heads` heads (kHGroups8 = Heads / 8)
// and `kDSlices = 32 / kHGroups8` 16-d slices per PV thread, accumulator (Hg, Ds) is the 8 registers
// [8 heads][lane = d] at byte (Hg * kDSlices + Ds) * 512. As loop-carried LLVM vectors IGC splits the
// accumulators into 256 single registers and copies them around every asm statement.
#define ROWS8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define ZEROROW(r) "mov (M1_NM, 16) O(" #r ",0)<1> 0x0:f\n"
#define MULROW(r) "mul (M1_NM, 16) O(" #r ",0)<1> O(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"

template <int N = 0> V4P_INLINE void pv_zero() {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (N == 0) asm volatile(".decl PVO v_type=G type=F num_elts=4096 align=wordx32\n");
    asm volatile("{\n"
                 ".decl O v_type=G type=F num_elts=128 alias=<PVO,%0>\n"
                 ROWS8(ZEROROW)
                 "}\n"
                 :
                 : "P"(N * 512));
#endif
    if constexpr (N + 1 < 32) pv_zero<N + 1>();
}

// O[head group Hg][group G * 4 + slice Ds] += P V for the 32 keys of the tile.
template <int Heads, int G, int Hg, int Ds> V4P_INLINE void pv_block(const PvThread<Heads>& t) {
    constexpr int kDSlices = 256 / Heads;
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl O v_type=G type=F num_elts=128 alias=<PVO,%6>\n"
                 ".decl VA v_type=G type=UD num_elts=128 alias=<%0,%4>\n"
                 ".decl VB v_type=G type=UD num_elts=128 alias=<%1,%4>\n"
                 ".decl PA v_type=G type=UD num_elts=64 alias=<%2,%5>\n"
                 ".decl PB v_type=G type=UD num_elts=64 alias=<%3,%5>\n"
                 "dpas.bf.bf.8.8 (M1_NM, 16) O.0 O.0 VA.0 PA(0,0)\n"
                 "dpas.bf.bf.8.8 (M1_NM, 16) O.0 O.0 VB.0 PB(0,0)\n"
                 "}\n"
                 :
                 : "rw"(t.vt[0][Ds / 2]), "rw"(t.vt[1][Ds / 2]), "rw"(t.pk[0][Hg / 2]), "rw"(t.pk[1][Hg / 2]),
                   "P"((Ds & 1) * 512), "P"((Hg & 1) * 256), "P"((Hg * kDSlices + G * 4 + Ds) * 512));
#endif
}
template <int Heads, int G, int Half, int N = 0> V4P_INLINE void pv_group_half(const PvThread<Heads>& t) {
    constexpr int kCount = (Heads / 8) * 2;
    pv_block<Heads, G, N / 2, Half * 2 + (N & 1)>(t);
    if constexpr (N + 1 < kCount) pv_group_half<Heads, G, Half, N + 1>(t);
}
template <int Heads, int G, int N = 0> V4P_INLINE void pv_group(const PvThread<Heads>& t) {
    constexpr int kCount = (Heads / 8) * 4;
    pv_block<Heads, G, N / 4, N % 4>(t);
    if constexpr (N + 1 < kCount) pv_group<Heads, G, N + 1>(t);
}

// O rows of head group Hg times the per-head factors in fb (Heads floats).
template <int Heads = 64, int N = 0> V4P_INLINE void pv_rescale(const Blk8& fb) {
    constexpr int kDSlices = 256 / Heads;
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl O v_type=G type=F num_elts=128 alias=<PVO,%2>\n"
                 ".decl FA v_type=G type=F num_elts=8 alias=<%0,%1>\n"
                 ROWS8(MULROW)
                 "}\n"
                 :
                 : "rw"(fb), "P"((N / kDSlices) * 32), "P"(N * 512));
#endif
    if constexpr (N + 1 < 32) pv_rescale<Heads, N + 1>(fb);
}

// Store 8 heads x 64 bf16 (128 B each, row stride 1024 B) with explicit L1/L2/L3 cache policy.
template <bool OutUc> V4P_INLINE void pv_store_8h(uint64_t addr, const Blk16& t) {
#if defined(__SYCL_DEVICE_ONLY__)
#define FDECL(r, off) ".decl TR" #r " v_type=G type=uq num_elts=16 alias=<%0," #off ">\n"
    if constexpr (OutUc) {
#define FSTORE(r, imm) "lsc_store.ugm.uc.uc.uc (M1_NM, 1) flat[ADDR+" #imm "]:a64 TR" #r ":d64x16t\n"
        asm volatile("{\n"
                     ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     FDECL(0, 0) FDECL(1, 128) FDECL(2, 256) FDECL(3, 384)
                     FDECL(4, 512) FDECL(5, 640) FDECL(6, 768) FDECL(7, 896)
                     "mov (M1_NM, 1) ADDR(0,0)<1> %1(0,0)<0;1,0>\n"
                     FSTORE(0, 0x0) FSTORE(1, 0x400) FSTORE(2, 0x800) FSTORE(3, 0xC00)
                     FSTORE(4, 0x1000) FSTORE(5, 0x1400) FSTORE(6, 0x1800) FSTORE(7, 0x1C00)
                     "}\n"
                     :
                     : "rw"(t), "rw.u"(addr));
#undef FSTORE
    } else {
#define FSTORE(r, imm) "lsc_store.ugm (M1_NM, 1) flat[ADDR+" #imm "]:a64 TR" #r ":d64x16t\n"
        asm volatile("{\n"
                     ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                     FDECL(0, 0) FDECL(1, 128) FDECL(2, 256) FDECL(3, 384)
                     FDECL(4, 512) FDECL(5, 640) FDECL(6, 768) FDECL(7, 896)
                     "mov (M1_NM, 1) ADDR(0,0)<1> %1(0,0)<0;1,0>\n"
                     FSTORE(0, 0x0) FSTORE(1, 0x400) FSTORE(2, 0x800) FSTORE(3, 0xC00)
                     FSTORE(4, 0x1000) FSTORE(5, 0x1400) FSTORE(6, 0x1800) FSTORE(7, 0x1C00)
                     "}\n"
                     :
                     : "rw"(t), "rw.u"(addr));
#undef FSTORE
    }
#undef FDECL
#endif
}

// End of a token, 8-head group Hg, 64-d group G: O rows times inv as bf16, one 128-B store per head
// (row stride 1024 B), then cleared.
template <int Heads = 64, bool AlwaysWb = false, int Hg = 0, int G = 0>
V4P_INLINE void pv_finish(const F4& inv, uint64_t obase, bool out_uc = false) {
    constexpr int kHGroups8 = Heads / 8;
    constexpr int kGroups64 = 64 / Heads;
    constexpr int kDSlices = 256 / Heads;
#if defined(__SYCL_DEVICE_ONLY__)
#define FMUL(r)                                                                                                        \
    "mul (M1_NM, 16) O0(" #r ",0)<1> O0(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"                                         \
    "mul (M1_NM, 16) O1(" #r ",0)<1> O1(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"                                         \
    "mul (M1_NM, 16) O2(" #r ",0)<1> O2(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"                                         \
    "mul (M1_NM, 16) O3(" #r ",0)<1> O3(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"
#define FCVT(r, t0, t1)                                                                                                \
    "mov (M1_NM, 16) T(" #t0 ",0)<1> O0(" #r ",0)<1;1,0>\n"                                                            \
    "mov (M1_NM, 16) T(" #t0 ",16)<1> O1(" #r ",0)<1;1,0>\n"                                                           \
    "mov (M1_NM, 16) T(" #t1 ",0)<1> O2(" #r ",0)<1;1,0>\n"                                                            \
    "mov (M1_NM, 16) T(" #t1 ",16)<1> O3(" #r ",0)<1;1,0>\n"
#define FZERO(r)                                                                                                       \
    "mov (M1_NM, 16) O0(" #r ",0)<1> 0x0:f\n"                                                                         \
    "mov (M1_NM, 16) O1(" #r ",0)<1> 0x0:f\n"                                                                         \
    "mov (M1_NM, 16) O2(" #r ",0)<1> 0x0:f\n"                                                                         \
    "mov (M1_NM, 16) O3(" #r ",0)<1> 0x0:f\n"
    Blk16 t {};
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%3>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%4>\n"
                 ".decl O2 v_type=G type=F num_elts=128 alias=<PVO,%5>\n"
                 ".decl O3 v_type=G type=F num_elts=128 alias=<PVO,%6>\n"
                 ".decl FA v_type=G type=F num_elts=8 alias=<%1,%2>\n"
                 ".decl T v_type=G type=bf num_elts=512 alias=<%0,0>\n"
                 ROWS8(FMUL)
                 FCVT(0, 0, 1) FCVT(1, 2, 3) FCVT(2, 4, 5) FCVT(3, 6, 7)
                 FCVT(4, 8, 9) FCVT(5, 10, 11) FCVT(6, 12, 13) FCVT(7, 14, 15)
                 ROWS8(FZERO)
                 "}\n"
                 : "=rw"(t)
                 : "rw"(inv), "P"(Hg * 32),
                   "P"((Hg * kDSlices + G * 4) * 512), "P"((Hg * kDSlices + G * 4 + 1) * 512),
                   "P"((Hg * kDSlices + G * 4 + 2) * 512), "P"((Hg * kDSlices + G * 4 + 3) * 512));
#undef FMUL
#undef FCVT
#undef FZERO
    const uint64_t addr = obase + Hg * 8 * 1024 + G * 128;
    if constexpr (AlwaysWb) {
        pv_store_8h<false>(addr, t);
    } else if (out_uc) {
        pv_store_8h<true>(addr, t);
    } else {
        pv_store_8h<false>(addr, t);
    }
#endif
    if constexpr (G + 1 < kGroups64)
        pv_finish<Heads, AlwaysWb, Hg, G + 1>(inv, obase, out_uc);
    else if constexpr (Hg + 1 < kHGroups8)
        pv_finish<Heads, AlwaysWb, Hg + 1, 0>(inv, obase, out_uc);
}

// Split token, second team: this thread's O accumulators (16 KiB) to the merge area.
template <int N = 0> V4P_INLINE void pv_publish(uint32_t addr) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl O v_type=G type=F num_elts=128 alias=<PVO,%1>\n"
                 "lsc_store.slm (M1_NM, 1) flat[%0+%1]:a32 O:d64x64t\n"
                 "}\n"
                 :
                 : "rw"(addr), "P"(N * 512));
#endif
    if constexpr (N + 1 < 32) pv_publish<N + 1>(addr);
}

// Split token, first team, 8-head group Hg: O = O * f0 + (the second team's O) * f1 per head (f0, f1: 64 floats).
template <int Hg = 0> V4P_INLINE void pv_merge(uint32_t addr, const F4& f0, const F4& f1) {
#if defined(__SYCL_DEVICE_ONLY__)
#define MG_MUL0(r)                                                                                                     \
    "mul (M1_NM, 16) O0(" #r ",0)<1> O0(" #r ",0)<1;1,0> F0(0," #r ")<0;1,0>\n"                                         \
    "mul (M1_NM, 16) O1(" #r ",0)<1> O1(" #r ",0)<1;1,0> F0(0," #r ")<0;1,0>\n"                                         \
    "mul (M1_NM, 16) O2(" #r ",0)<1> O2(" #r ",0)<1;1,0> F0(0," #r ")<0;1,0>\n"                                         \
    "mul (M1_NM, 16) O3(" #r ",0)<1> O3(" #r ",0)<1;1,0> F0(0," #r ")<0;1,0>\n"
#define MG_MUL1(r)                                                                                                     \
    "mul (M1_NM, 16) MG0(" #r ",0)<1> MG0(" #r ",0)<1;1,0> F1(0," #r ")<0;1,0>\n"                                       \
    "mul (M1_NM, 16) MG1(" #r ",0)<1> MG1(" #r ",0)<1;1,0> F1(0," #r ")<0;1,0>\n"                                       \
    "mul (M1_NM, 16) MG2(" #r ",0)<1> MG2(" #r ",0)<1;1,0> F1(0," #r ")<0;1,0>\n"                                       \
    "mul (M1_NM, 16) MG3(" #r ",0)<1> MG3(" #r ",0)<1;1,0> F1(0," #r ")<0;1,0>\n"
#define MG_ADD(r)                                                                                                      \
    "add (M1_NM, 16) O0(" #r ",0)<1> O0(" #r ",0)<1;1,0> MG0(" #r ",0)<1;1,0>\n"                                        \
    "add (M1_NM, 16) O1(" #r ",0)<1> O1(" #r ",0)<1;1,0> MG1(" #r ",0)<1;1,0>\n"                                        \
    "add (M1_NM, 16) O2(" #r ",0)<1> O2(" #r ",0)<1;1,0> MG2(" #r ",0)<1;1,0>\n"                                        \
    "add (M1_NM, 16) O3(" #r ",0)<1> O3(" #r ",0)<1;1,0> MG3(" #r ",0)<1;1,0>\n"
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%4>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%5>\n"
                 ".decl O2 v_type=G type=F num_elts=128 alias=<PVO,%6>\n"
                 ".decl O3 v_type=G type=F num_elts=128 alias=<PVO,%7>\n"
                 ".decl MG0 v_type=G type=F num_elts=128 align=wordx32\n"
                 ".decl MG1 v_type=G type=F num_elts=128 align=wordx32\n"
                 ".decl MG2 v_type=G type=F num_elts=128 align=wordx32\n"
                 ".decl MG3 v_type=G type=F num_elts=128 align=wordx32\n"
                 ".decl F0 v_type=G type=F num_elts=8 alias=<%0,%3>\n"
                 ".decl F1 v_type=G type=F num_elts=8 alias=<%1,%3>\n"
                 "lsc_load.slm (M1_NM, 1) MG0:d64x64t flat[%2+%4]:a32\n"
                 "lsc_load.slm (M1_NM, 1) MG1:d64x64t flat[%2+%5]:a32\n"
                 "lsc_load.slm (M1_NM, 1) MG2:d64x64t flat[%2+%6]:a32\n"
                 "lsc_load.slm (M1_NM, 1) MG3:d64x64t flat[%2+%7]:a32\n"
                 ROWS8(MG_MUL0)
                 ROWS8(MG_MUL1)
                 ROWS8(MG_ADD)
                 "}\n"
                 :
                 : "rw"(f0), "rw"(f1), "rw"(addr), "P"(Hg * 32), "P"(Hg * 4 * 512), "P"((Hg * 4 + 1) * 512),
                   "P"((Hg * 4 + 2) * 512), "P"((Hg * 4 + 3) * 512));
#undef MG_MUL0
#undef MG_MUL1
#undef MG_ADD
#endif
    if constexpr (Hg + 1 < 8) pv_merge<Hg + 1>(addr, f0, f1);
}

// clang-format on

// ---- kernel ----

// Wide: page offsets of 64 bits (caches above 4 GiB). Teams: see Layout.
// SplitK: persistent Split-K over (unit, split) pairs (Teams == false).
// Fmt: KV row storage format. Heads: 64, 32, or 16.
// Variant1Opt: variant1-only DSv4.1 prefill optimizations (QK Split-D,
// overlapped PV vt_load, and MXFP4 2-tile prefetch).
template <int Heads, bool Pipelined = true, bool OverlapVt = false, int G = 0>
V4P_INLINE void pv_run_groups(PvThread<Heads> &t, uint32_t kbase) {
  constexpr int kGroups64 = 64 / Heads;
  if constexpr (Pipelined && OverlapVt) {
    // G == 0 already loaded its first 32-d (t.vt[*][0]) during P_SHARED wait;
    // G > 0 already had its first 32-d preloaded before G - 1's second half.
    vt_load<2048, 2048 + 512>(kbase + G * 4096, t.vt[0][1]);
    vt_load<2048 + 1024, 2048 + 1536>(kbase + G * 4096, t.vt[1][1]);
    order_fence();
    pv_group_half<Heads, G, 0>(t);
    if constexpr (G + 1 < kGroups64) {
      vt_load<0, 512>(kbase + (G + 1) * 4096, t.vt[0][0]);
      vt_load<1024, 1536>(kbase + (G + 1) * 4096, t.vt[1][0]);
      order_fence();
    }
    pv_group_half<Heads, G, 1>(t);
  } else if constexpr (Pipelined) {
    // G == 0 already loaded its first 32-d (t.vt[*][0]) during P_SHARED wait.
    if constexpr (G > 0) {
      vt_load<0, 512>(kbase + G * 4096, t.vt[0][0]);
      vt_load<1024, 1536>(kbase + G * 4096, t.vt[1][0]);
    }
    pv_group_half<Heads, G, 0>(t);
    vt_load<2048, 2048 + 512>(kbase + G * 4096, t.vt[0][1]);
    vt_load<2048 + 1024, 2048 + 1536>(kbase + G * 4096, t.vt[1][1]);
    pv_group_half<Heads, G, 1>(t);
  } else {
    vt_load<0, 512>(kbase + G * 4096, t.vt[0][0]);
    vt_load<1024, 1536>(kbase + G * 4096, t.vt[1][0]);
    vt_load<2048, 2048 + 512>(kbase + G * 4096, t.vt[0][1]);
    vt_load<2048 + 1024, 2048 + 1536>(kbase + G * 4096, t.vt[1][1]);
    pv_group<Heads, G>(t);
  }
  if constexpr (G + 1 < kGroups64)
    pv_run_groups<Heads, Pipelined, OverlapVt, G + 1>(t, kbase);
}

template <bool Wide, bool Teams, bool SplitK, KvFmt Fmt = KvFmt::kV41Mxfp8,
          uint32_t Heads = 64, bool Variant1Opt = false,
          bool KvPrefetch2 = false>
V4P_INLINE void kernel_body(const Params &P, sycl::nd_item<1> it,
                            uint32_t slm_wg) {
  static_assert(!(Teams && SplitK), "SplitK uses one-team work-groups");
  static_assert(Heads == 64 || Heads == 32 || Heads == 16,
                "Heads must be 64, 32, or 16");
  static_assert(!Teams || Heads == 64, "Teams mode requires Heads == 64");
  using Off = std::conditional_t<Wide, uint64_t, uint32_t>;
  constexpr uint32_t kDQk = kv_d_qk(Fmt);
  constexpr uint32_t kChunks = kv_chunks(Fmt);
  constexpr uint32_t kHeadBlocks16 = Heads / 16u;
  constexpr uint32_t kQkSgs = Heads / 16u;
  constexpr uint32_t kPvSgs = Heads / 8u;
  constexpr uint32_t kGroups64 = 64u / Heads;
  constexpr bool kIsV32 = (Fmt == KvFmt::kFp8V32_576);
  using L = Layout<Teams, kChunks, Heads, kIsV32>;
  constexpr uint32_t kRowB = kv_row_bytes(Fmt);
  constexpr bool kIsBf16 =
      (Fmt == KvFmt::kBf16_512 || Fmt == KvFmt::kBf16_576);
  constexpr bool kExtraMxfp4 = (Fmt == KvFmt::kV41Mxfp8Mxfp4);
  constexpr bool kHasScales =
      (Fmt == KvFmt::kV41Mxfp8 || Fmt == KvFmt::kV41Mxfp8Mxfp4);
  constexpr bool kHasRope = (kDQk == 576u);
  const auto sub = it.get_sub_group();
  const uint32_t team = Teams ? sub.get_group_id()[0] >> 4 : 0u;
  const uint32_t sg = Teams ? (sub.get_group_id()[0] & 15u)
                            : uint32_t(sub.get_group_id()[0]);
  const uint32_t lane = sub.get_local_id()[0];
  const uint32_t wg = uint32_t(it.get_group(0));
  const uint32_t groups = P.groups;
  const uint32_t head_groups = P.head_groups;
  const uint32_t units = P.s_q * head_groups;
  const uint32_t total_jobs = SplitK ? units * P.num_splits : units;
  const float sm2 = P.sm_scale_div_log2;
  enum : uint32_t { kPV, kLD, kQK };
  uint32_t role, ri;
  if constexpr (Heads == 64) {
    // LD and QK swap in the second team (or work-group) of a core: every EU
    // then carries 2 PV + 1 LD + 1 QK thread
    const uint32_t flip = Teams ? team : (wg >> kFlipBit) & 1u;
    const uint32_t rs = sg >= 8 ? sg ^ (flip << 2) : sg;
    role = rs < 8 ? kPV : rs < 12 ? kLD : kQK;
    ri = rs < 8 ? rs : rs < 12 ? rs - 8 : rs - 12;
  } else {
    role = sg < kPvSgs ? kPV : sg < kPvSgs + 4u ? kLD : kQK;
    ri = sg < kPvSgs ? sg : sg < kPvSgs + 4u ? sg - kPvSgs : sg - (kPvSgs + 4u);
  }
  if (wg >= total_jobs)
    return;
  const uint32_t slm0 = slm_wg + team * L::team_bytes;
  const uint32_t bar = team * L::team_ids;

  // Key counts of a token's row as stored. When there is no length array or
  // every token shares row 0 (e.g. single-batch prefill), hoist the single
  // load out of the per-job loops and skip the integer division.
  struct Lens {
    int32_t main, extra;
  };
  const bool uniform_lens =
      (!P.topk_length && !P.extra_topk_length) || P.length_rows >= P.s_q;
  const Lens l_uni{P.topk_length ? P.topk_length[0] : INT32_MAX,
                   P.extra_topk_length ? P.extra_topk_length[0] : INT32_MAX};
  const auto read_lens = [=](uint32_t tok) {
    if (uniform_lens)
      return l_uni;
    const uint32_t lrow = P.length_rows == 1u ? tok : tok / P.length_rows;
    return Lens{P.topk_length ? P.topk_length[lrow] : INT32_MAX,
                P.extra_topk_length ? P.extra_topk_length[lrow] : INT32_MAX};
  };
  // Tiles of a token: the ones its key lengths reach, main keys first. Every
  // job needs a tile, a split token one for each team; the tiles added for
  // that are main tiles past the length, where every key is invalid.
  struct TokTiles {
    uint32_t main, all, len, elen; // main tiles, tiles, valid key counts
  };
  const auto tok_tiles = [=](Lens l, uint32_t least) {
    const int32_t lv = P.topk_length ? l.main : INT32_MAX;
    const int32_t ev = P.extra_topk_length ? l.extra : INT32_MAX;
    const uint32_t len = std::min(uint32_t(std::max(lv, 0)), P.topk);
    const uint32_t elen = std::min(uint32_t(std::max(ev, 0)), P.extra_topk);
    const uint32_t mt = (len + kTile - 1) / kTile;
    const uint32_t et = (elen + kTile - 1) / kTile;
    return TokTiles{mt + et < least ? least - et : mt, std::max(mt + et, least),
                    len, elen};
  };

  // Jobs of this team: its whole (tok, hg) units (or (unit, split) pairs when
  // SplitK, flat = split * units + tok * head_groups + hg), then, with teams
  // and an odd unit count, its half of the tiles of the last unit.
  const uint32_t wg_jobs = (total_jobs - wg + groups - 1) / groups;
  const uint32_t whole = Teams ? wg_jobs / 2 : wg_jobs;
  const bool split = Teams && (wg_jobs & 1u);
  const uint32_t jobs = whole + (split ? 1u : 0u);
  // Every role issues the length loads of a job one job ahead (QK behind its
  // first Q loads) and uses the values when it gets to the job, so no role
  // waits for them past its first job.
  struct Job {
    uint32_t tok, main, all, begin, end; // tiles begin..end - 1, `main` main tiles
    uint32_t len, elen;
  };
  const auto job_flat = [=](uint32_t jb) {
    return wg + (jb == whole ? wg_jobs - 1 : team + jb * (Teams ? 2u : 1u)) *
                    groups;
  };
  const auto job_unit = [=](uint32_t jb) {
    const uint32_t flat = job_flat(jb);
    if constexpr (SplitK)
      return flat % units;
    else
      return flat;
  };
  const auto job_tok = [=](uint32_t jb) {
    const uint32_t u = job_unit(jb);
    return head_groups == 1u ? u : u / head_groups;
  };
  const auto job_hg = [=](uint32_t jb) {
    const uint32_t u = job_unit(jb);
    return head_groups == 1u ? 0u : u % head_groups;
  };
  const auto job_out = [=](uint32_t jb) { return job_flat(jb); };
  const auto job = [=](uint32_t jb, Lens l) {
    const bool half = Teams && jb == whole;
    const uint32_t least = SplitK ? P.num_splits : (half ? 2u : 1u);
    const TokTiles n = tok_tiles(l, least);
    uint32_t begin = 0u, end = n.all;
    if constexpr (SplitK) {
      const uint32_t s_id = job_flat(jb) / units;
      begin = (n.all * s_id) / P.num_splits;
      end = (n.all * (s_id + 1u)) / P.num_splits;
    } else if constexpr (Teams) {
      begin = half && team ? n.all / 2 : 0u;
      end = half && !team ? n.all / 2 : n.all;
    }
    return Job{job_tok(jb), n.main, n.all, begin, end, n.len, n.elen};
  };
  const auto q_addr = [=](uint32_t unit, uint32_t j) {
    return reinterpret_cast<uint64_t>(P.q) +
           (uint64_t(unit) * Heads + j * 16) * kDQk * 2;
  };

  if (role == kQK) {
    const uint32_t j = ri;
    constexpr bool kQkSplitD = Variant1Opt && (Heads == 64u);
    if constexpr (kQkSplitD) {
      constexpr int kHalf = int(kChunks / 2u);
      const uint32_t partner_j = j ^ 1u;
      const uint32_t dh = j & 1u;
      QkSplitDThread<kHalf> t;
      uint32_t slot = 0;
      for (uint32_t jb = 0; jb < jobs; ++jb) {
        const uint32_t unit = job_unit(jb);
        if constexpr (kIsV32) {
          q_load_splitd_v32(t, q_addr(unit, j), q_addr(unit, partner_j), dh);
        } else {
          q_load_splitd<kHalf, kDQk>(t, q_addr(unit, j),
                                     q_addr(unit, partner_j), dh);
        }
        const Job jd = job(jb, read_lens(job_tok(jb)));
        const uint32_t keys_log2 = 5u + 32u - sycl::clz(jd.all - 1u);
        const float tau =
            kTau + float(std::max(keys_log2, kTauKeysLog2) - kTauKeysLog2);
        const uint32_t p_begin = jd.begin, p_end = jd.end;
        float ref = std::numeric_limits<float>::lowest(), tmax = -INFINITY;
        const uint32_t pf_tile = p_end - p_begin > 3 ? p_end - 3 : p_begin;
        for (uint32_t p = p_begin; p < p_end; ++p) {
          if (p == pf_tile && jb + 1 < jobs)
            q_prefetch<kDQk>(q_addr(job_unit(jb + 1), j));
          nb_signal(bar + L::k_ready + slot, kConsumer, 4, kQkSgs);
          nb_wait(bar + L::k_ready + slot);
          const uint32_t kbase = slm0 + slot * L::k_slot_bytes;
          if constexpr (kIsV32) {
            const uint32_t kbase_fp8 = kbase + dh * (8u * 2048u);
            const uint32_t kbase_rope = kbase + (16u + dh) * 2048u;
            const uint32_t kbase_sc = kbase + L::scale_off + dh * 512u;
            Blk8 k0{}, k1{}, k2{}, k3{};
            slm_load_512<0>(kbase_fp8, k0);
            slm_load_512<512>(kbase_fp8, k1);
            slm_load_512<1024>(kbase_fp8, k2);
            slm_load_512<1536>(kbase_fp8, k3);
            Acc8 tmp[2][4];
            qk_chunk_splitd_v32<0>(t, tmp, kbase_fp8, kbase_rope, kbase_sc, k0,
                                   k1, k2, k3);
          } else {
            const uint32_t kbase_dh = kbase + dh * (uint32_t(kHalf) * 2048u);
            Blk8 k0{}, k1{}, k2{}, k3{};
            slm_load_512<0>(kbase_dh, k0);
            slm_load_512<512>(kbase_dh, k1);
            slm_load_512<1024>(kbase_dh, k2);
            slm_load_512<1536>(kbase_dh, k3);
            qk_chunk_splitd<0, kHalf>(t, kbase_dh, k0, k1, k2, k3);
          }
          const uint32_t pmeta =
              slm0 + L::p_off + slot * L::p_bytes + L::p_meta_off;
          // Publish partner's half of S into partner's S slot, then sync
          // pairwise (2 SGs per pair) while overlapping the bias load.
          for (int kb = 0; kb < 4; ++kb)
            slm_store_512(pmeta + kSOff + partner_j * 2048u + kb * 512u,
                          t.s[1][kb]);
          slm_fence();
          const uint32_t qk_bar = bar + L::qk_sync + (j >> 1);
          nb_signal_all(qk_bar, 2u);
          Blk4 bias{};
          slm_load_256<L::bias_off>(kbase, bias);
          nb_wait(qk_bar);
          Acc8 p0{}, p1{}, p2{}, p3{};
          const uint32_t my_sbase = pmeta + kSOff + j * 2048u;
          slm_load_512<0>(my_sbase, p0);
          slm_load_512<512>(my_sbase, p1);
          slm_load_512<1024>(my_sbase, p2);
          slm_load_512<1536>(my_sbase, p3);
          qk_add_acc(t.s[0][0], p0);
          qk_add_acc(t.s[0][1], p1);
          qk_add_acc(t.s[0][2], p2);
          qk_add_acc(t.s[0][3], p3);
          qk_bias<0>(t.s[0][0], bias);
          qk_bias<1>(t.s[0][1], bias);
          qk_bias<2>(t.s[0][2], bias);
          qk_bias<3>(t.s[0][3], bias);
          qk_handoff(t.s[0], ref, tmax, sm2, tau, p == p_begin, pmeta, j);
          slm_fence();
          nb_signal(bar + L::p_ready + slot, kProducer, kQkSgs, kPvSgs);
          slot = slot + 1 == L::slots ? 0 : slot + 1;
        }
      }
    } else {
      QkThread<int(kChunks)> t;
      uint32_t slot = 0;
      for (uint32_t jb = 0; jb < jobs; ++jb) {
        q_load<int(kChunks)>(t, q_addr(job_unit(jb), j));
        const Job jd = job(jb, read_lens(job_tok(jb)));
        const uint32_t keys_log2 = 5u + 32u - sycl::clz(jd.all - 1u);
        const float tau =
            kTau + float(std::max(keys_log2, kTauKeysLog2) - kTauKeysLog2);
        const uint32_t p_begin = jd.begin, p_end = jd.end;
        float ref = std::numeric_limits<float>::lowest(), tmax = -INFINITY;
        const uint32_t pf_tile = p_end - p_begin > 3 ? p_end - 3 : p_begin;
        for (uint32_t p = p_begin; p < p_end; ++p) {
          if (p == pf_tile && jb + 1 < jobs)
            q_prefetch<kDQk>(q_addr(job_unit(jb + 1), j));
          nb_signal(bar + L::k_ready + slot, kConsumer, 4, kQkSgs);
          nb_wait(bar + L::k_ready + slot);
          const uint32_t kbase = slm0 + slot * L::k_slot_bytes;
          Blk4 bias{};
          if constexpr (!kIsV32)
            slm_load_256<L::bias_off>(kbase, bias);
          Blk8 k0{}, k1{}, k2{}, k3{};
          slm_load_512<0>(kbase, k0);
          slm_load_512<512>(kbase, k1);
          slm_load_512<1024>(kbase, k2);
          slm_load_512<1536>(kbase, k3);
          if constexpr (kIsV32) {
            Acc8 tmp[4];
            qk_chunk_v32_step<0, int(L::bias_off)>(t, tmp, kbase, L::scale_off,
                                                   k0, k1, k2, k3, bias);
          } else {
            qk_chunk<0, int(kChunks)>(t, kbase, k0, k1, k2, k3);
          }
          qk_bias<0>(t.s[0], bias);
          qk_bias<1>(t.s[1], bias);
          qk_bias<2>(t.s[2], bias);
          qk_bias<3>(t.s[3], bias);
          qk_handoff<Variant1Opt>(
              t.s, ref, tmax, sm2, tau, p == p_begin,
              slm0 + L::p_off + slot * L::p_bytes + L::p_meta_off, j);
          slm_fence();
          nb_signal(bar + L::p_ready + slot, kProducer, kQkSgs, kPvSgs);
          slot = slot + 1 == L::slots ? 0 : slot + 1;
        }
      }
    }
  } else if (role == kLD) {
    const uint32_t j = ri;
    // keys are resolved two tiles ahead and their rows loaded one tile ahead;
    // past the end the last tile repeats. `total` counts the tiles of the jobs
    // entered so far: the look-ahead enters a job before its first tile is due.
    const Job j0 = job(0, read_lens(job_tok(0)));
    uint32_t a_job = 0, a_tok = j0.tok, a_main = j0.main, a_p = j0.begin,
             a_end = j0.end, a_len = j0.len, a_elen = j0.elen;
    uint32_t total = a_end - a_p;
    // The index load of a tile is consumed one step later (fill), its row loads
    // another step later (convert).
    struct Key {
      const uint8_t *base;
      Off stride;
      uint32_t id, skv, page_shift, page_mask;
      bool in_range; // position below the row's key count
      bool ex;       // true for extra_kv tile
    };
    const auto next_key = [&]() {
      const bool ex = a_p >= a_main;
      const uint32_t pos =
          (ex ? a_p - a_main : a_p) * kTile + j * 8 + (lane & 7);
      const int32_t *ip =
          ex ? P.extra_indices + size_t(a_tok) * P.stride_extra_indices
             : P.indices + size_t(a_tok) * P.stride_indices;
      Key k;
      k.skv = ex ? P.extra_s_kv : P.s_kv;
      k.stride = Off(ex ? P.stride_extra_kv_block : P.stride_kv_block);
      k.base = ex ? P.extra_kv : P.kv;
      k.page_shift = ex ? P.extra_page_shift : P.page_shift;
      k.page_mask = ex ? P.extra_page_mask : P.page_mask;
      // branch-free: positions past the key count read index 0 (always present)
      k.in_range = pos < (ex ? a_elen : a_len);
      k.ex = ex;
      k.id = uint32_t(ip[k.in_range ? pos : 0u]);
      if (a_p + 1 < a_end) {
        ++a_p;
      } else if (a_job + 1 < jobs) {
        ++a_job;
        const Job jn = job(a_job, read_lens(job_tok(a_job)));
        a_tok = jn.tok;
        a_main = jn.main;
        a_p = jn.begin;
        a_end = jn.end;
        a_len = jn.len;
        a_elen = jn.elen;
        total += a_end - a_p;
      }
      return k;
    };
    uint32_t n = 0, slot = 0;
    if constexpr (kIsBf16) {
      // Half-tile double-buffering (128 GRFs for 512, +16 GRFs rope for 576):
      // while lo is packed to SLM, hi (and rope) are already in flight.
      Blk8 lo[8], hi[8];
      Blk2 rope[8];
      Key cur = next_key();
      bool cur_valid = cur.in_range && cur.id < cur.skv;
      Off cur_off = cur_valid ? Off(cur.id >> cur.page_shift) * cur.stride +
                                    Off(cur.id & cur.page_mask) * Off(kRowB)
                              : Off(0);
      uint32_t cur_mask = cur_valid ? ~0u : 0u;
      float cur_bias = cur_valid ? 0.0f : -INFINITY;
      ld_load_rows_512<false>(cur.base, cur_off, lo);
      ld_load_rows_512<false>(cur.base + 512, cur_off, hi);
      if constexpr (kHasRope)
        ld_load_rows_128<false>(cur.base + 1024, cur_off, rope);
      Key nxt = next_key();
      while (n < total) {
        const bool nxt_valid = nxt.in_range && nxt.id < nxt.skv;
        const Off nxt_off =
            nxt_valid ? Off(nxt.id >> nxt.page_shift) * nxt.stride +
                            Off(nxt.id & nxt.page_mask) * Off(kRowB)
                      : Off(0);
        if (n >= L::slots) {
          nb_signal(bar + L::k_done + slot, kConsumer, kPvSgs, 4);
          nb_wait(bar + L::k_done + slot);
        }
        const uint32_t kbase = slm0 + slot * L::k_slot_bytes;
        ld_pack_bf16_half<0>(lo, cur_mask, kbase + j * 512);
        ld_load_rows_512<false>(nxt.base, nxt_off, lo);
        ld_pack_bf16_half<8>(hi, cur_mask, kbase + j * 512);
        if constexpr (kHasRope)
          ld_pack_bf16_rope(rope, cur_mask, kbase + j * 512);
        slm_store_64(kbase + L::bias_off + j * 64, cur_bias);
        slm_fence();
        nb_signal(bar + L::k_ready + slot, kProducer, 4, kQkSgs);
        ld_load_rows_512<false>(nxt.base + 512, nxt_off, hi);
        if constexpr (kHasRope)
          ld_load_rows_128<false>(nxt.base + 1024, nxt_off, rope);
        cur_mask = nxt_valid ? ~0u : 0u;
        cur_bias = nxt_valid ? 0.0f : -INFINITY;
        nxt = next_key();
        ++n;
        slot = slot + 1 == L::slots ? 0 : slot + 1;
      }
    } else if constexpr (kIsV32) {
      const Blk16 sel = fp8_selectors();
      const Blk2 unit_sct = {0x7F7F7F7Fu, 0x7F7F7F7Fu};
      const auto fill = [&](const Key &k, LdTileV32 &t) {
        const bool valid = k.in_range && k.id < k.skv;
        const Off off = valid ? Off(k.id >> k.page_shift) * k.stride +
                                    Off(k.id & k.page_mask) * Off(kRowB)
                              : Off(0);
        ld_load_tile_v32(k.base, off, t);
        t.mask = valid ? ~0u : 0u;
        t.bias = valid ? 0.0f : -INFINITY;
      };
      LdTileV32 a, b;
      Key key = next_key();
      fill(key, a);
      key = next_key();
      const auto step = [&](const LdTileV32 &use, LdTileV32 &next) {
        fill(key, next);
        key = next_key();
        if (n >= L::slots) {
          nb_signal(bar + L::k_done + slot, kConsumer, kPvSgs, 4);
          nb_wait(bar + L::k_done + slot);
        }
        const uint32_t kbase = slm0 + slot * L::k_slot_bytes;
        ld_convert_all<0>(use.r, unit_sct, sel, use.mask, kbase + j * 512);
        ld_pack_bf16_rope(use.rope, use.mask, kbase + j * 512);
        for (uint32_t g = 0; g < 4u; ++g) {
          const uint32_t sc_u = use.sc[g] & use.mask;
          slm_store_64(kbase + L::scale_off + g * 256u + j * 64u, sc_u);
        }
        slm_store_64(kbase + L::bias_off + j * 64, use.bias);
        slm_fence();
        nb_signal(bar + L::k_ready + slot, kProducer, 4, kQkSgs);
        ++n;
        slot = slot + 1 == L::slots ? 0 : slot + 1;
      };
      while (n < total) {
        step(a, b);
        if (n >= total)
          break;
        step(b, a);
      }
    } else {
      const Blk16 sel = fp8_selectors();
      Blk16 sel4{};
      if constexpr (kExtraMxfp4)
        sel4 = mxfp4_selectors();
      const Blk2 unit_sct = {0x7F7F7F7Fu, 0x7F7F7F7Fu};
      const auto fill = [&](const Key &k, LdTile &t) {
        const bool valid = k.in_range && k.id < k.skv;
        if constexpr (kExtraMxfp4) {
          if (k.ex) {
            const Off page_off = Off(k.id >> k.page_shift) * k.stride;
            const Off rel = Off(k.id & k.page_mask);
            const Off data_off = valid ? page_off + rel * Off(256u) : Off(0);
            const Off scale_off =
                valid ? page_off + (Off(k.page_mask) + Off(1u)) * Off(256u) +
                            rel * Off(16u)
                      : Off(0);
            ld_load_tile_mxfp4(k.base, data_off, scale_off, t);
          } else {
            const Off off = valid ? Off(k.id >> k.page_shift) * k.stride +
                                        Off(k.id & k.page_mask) * Off(kRowB)
                                  : Off(0);
            ld_load_tile<true>(k.base, off, t);
          }
        } else {
          const Off off = valid ? Off(k.id >> k.page_shift) * k.stride +
                                      Off(k.id & k.page_mask) * Off(kRowB)
                                : Off(0);
          ld_load_tile<kHasScales>(k.base, off, t);
        }
        t.mask = valid ? ~0u : 0u;
        t.bias = valid ? 0.0f : -INFINITY;
      };
      const auto prefetch_tile = [&](const Key &k) {
        const bool valid = k.in_range && k.id < k.skv;
        if constexpr (kExtraMxfp4) {
          if (k.ex) {
            const Off page_off = Off(k.id >> k.page_shift) * k.stride;
            const Off rel = Off(k.id & k.page_mask);
            const Off data_off = valid ? page_off + rel * Off(256u) : Off(0);
            ld_prefetch_rows_256(k.base, data_off);
          } else {
            const Off off = valid ? Off(k.id >> k.page_shift) * k.stride +
                                        Off(k.id & k.page_mask) * Off(kRowB)
                                  : Off(0);
            ld_prefetch_rows_512(k.base, off);
          }
        } else {
          const Off off = valid ? Off(k.id >> k.page_shift) * k.stride +
                                      Off(k.id & k.page_mask) * Off(kRowB)
                                : Off(0);
          ld_prefetch_rows_512(k.base, off);
        }
      };
      // two row buffers take turns: a copy of next into current costs 64
      // register moves a tile
      constexpr bool kKvPrefetch2 =
          KvPrefetch2 || (Variant1Opt && kExtraMxfp4);
      LdTile a, b;
      Key key = next_key();
      fill(key, a);
      key = next_key();
      Key key2{};
      if constexpr (kKvPrefetch2)
        key2 = next_key();
      const auto step = [&](const LdTile &use, LdTile &next) {
        fill(key, next);
        if constexpr (kKvPrefetch2) {
          prefetch_tile(key2);
          key = key2;
          key2 = next_key();
        } else {
          key = next_key();
        }
        if (n >= L::slots) {
          nb_signal(bar + L::k_done + slot, kConsumer, kPvSgs, 4);
          nb_wait(bar + L::k_done + slot);
        }
        const uint32_t kbase = slm0 + slot * L::k_slot_bytes;
        if constexpr (kHasScales) {
          // Scale bytes written between conversions can reach a later
          // conversion stale, so all of them are written before the first.
          const Blk2 sct = ld_scales_by_chunk(use.sc, use.mask);
          order_fence();
          if constexpr (kExtraMxfp4) {
            if (use.is_mxfp4)
              ld_convert_all_mxfp4<0>(use.r, sct, sel4, use.mask,
                                      kbase + j * 512);
            else
              ld_convert_all<0>(use.r, sct, sel, use.mask, kbase + j * 512);
          } else {
            ld_convert_all<0>(use.r, sct, sel, use.mask, kbase + j * 512);
          }
        } else {
          ld_convert_all<0>(use.r, unit_sct, sel, use.mask, kbase + j * 512);
        }
        slm_store_64(kbase + L::bias_off + j * 64, use.bias);
        slm_fence();
        nb_signal(bar + L::k_ready + slot, kProducer, 4, kQkSgs);
        ++n;
        slot = slot + 1 == L::slots ? 0 : slot + 1;
      };
      while (n < total) {
        step(a, b);
        if (n >= total)
          break;
        step(b, a);
      }
    }
    // the K_DONE signals of the last tiles still need their consumers
    for (uint32_t m = n < L::slots ? 0 : n - L::slots; m < n; ++m) {
      nb_signal(bar + L::k_done + m % L::slots, kConsumer, kPvSgs, 4);
      nb_wait(bar + L::k_done + m % L::slots);
    }
  } else {
    const uint32_t i = ri;
    PvThread<int(Heads)> t;
    pv_zero();
    F4 sink;
    for (int g = 0; g < 4; ++g)
      sink[g] = -INFINITY;
    uint32_t slot = 0;
    for (uint32_t jb = 0; jb < jobs; ++jb) {
      const Job jd = job(jb, read_lens(job_tok(jb)));
      if (P.attn_sink) {
        const uint32_t hg = job_hg(jb);
        for (uint32_t g = 0; g < kHeadBlocks16; ++g)
          sink[g] = P.attn_sink[hg * Heads + g * 16 + lane] * kLog2e;
      }
      const uint32_t tok = jd.tok, out_row = job_out(jb),
                     p_begin = jd.begin, p_end = jd.end;
      const bool half =
          Teams && jb == whole; // this job is one half of a split token
      const uint64_t obase =
          reinterpret_cast<uint64_t>(P.out) +
          (uint64_t(out_row) * Heads * kD + i * kGroups64 * 64u) * 2;
      float l = 0;
      for (uint32_t p = p_begin; p < p_end; ++p) {
        const bool last = p + 1 == p_end;
        bool done = false;
        nb_signal(bar + L::p_ready + slot, kConsumer, kQkSgs, kPvSgs);
        nb_wait(bar + L::p_ready + slot);
        const uint32_t kslot = slm0 + slot * L::k_slot_bytes;
        const uint32_t kbase = kslot + i * kGroups64 * 4096u;
        const uint32_t pbase = slm0 + L::p_off + slot * L::p_bytes;
        const uint32_t pmeta = pbase + L::p_meta_off;
        if constexpr (kIsV32) {
          pv_softmax_v32(l, sm2, last, pbase, pmeta, kslot + L::scale_off, i,
                         lane, sub);
        } else {
          pv_softmax(l, sm2, last, pbase, i, lane);
        }
        slm_fence();
        Blk8 fb{};
        nb_signal_all(bar + L::p_shared + slot, kPvSgs);
        if constexpr (Variant1Opt || kIsV32) {
          // Overlap P_SHARED barrier wait with loading rescale factors and the
          // first 32-d of V^T (both valid since P_READY).
          slm_load_512<kFacOff>(pmeta, fb);
          vt_load<0, 512>(kbase, t.vt[0][0]);
          vt_load<1024, 1536>(kbase, t.vt[1][0]);
          nb_wait(bar + L::p_shared + slot);
        } else {
          vt_load<0, 512>(kbase, t.vt[0][0]);
          vt_load<1024, 1536>(kbase, t.vt[1][0]);
          nb_wait(bar + L::p_shared + slot);
          slm_load_512<kFacOff>(pmeta, fb);
        }
        uint32_t moved = fb[4];
        if constexpr (kHeadBlocks16 >= 2)
          moved |= fb[5];
        if constexpr (kHeadBlocks16 >= 4)
          moved |= fb[6] | fb[7];
        if (sycl::any_of_group(sub, moved != 0))
          pv_rescale<int(Heads)>(fb);
        if constexpr (kIsV32 && Heads == 16) {
          // Heads=16: each PV thread handles 256 d = two 128-d scale groups
          // (2*i for d_group 0..1, 2*i+1 for d_group 2..3).
          const uint32_t pg0 = pbase + (2u * i) * 4096u;
          slm_load_512<0>(pg0, t.pk[0][0]);
          slm_load_512<2048>(pg0, t.pk[1][0]);
          pv_group_half<16, 0, 0>(t);
          vt_load<2048, 2048 + 512>(kbase, t.vt[0][1]);
          vt_load<2048 + 1024, 2048 + 1536>(kbase, t.vt[1][1]);
          pv_group_half<16, 0, 1>(t);
          vt_load<0, 512>(kbase + 4096, t.vt[0][0]);
          vt_load<1024, 1536>(kbase + 4096, t.vt[1][0]);
          pv_group_half<16, 1, 0>(t);
          vt_load<2048, 2048 + 512>(kbase + 4096, t.vt[0][1]);
          vt_load<2048 + 1024, 2048 + 1536>(kbase + 4096, t.vt[1][1]);
          pv_group_half<16, 1, 1>(t);
          const uint32_t pg1 = pbase + (2u * i + 1u) * 4096u;
          slm_load_512<0>(pg1, t.pk[0][0]);
          slm_load_512<2048>(pg1, t.pk[1][0]);
          vt_load<0, 512>(kbase + 8192, t.vt[0][0]);
          vt_load<1024, 1536>(kbase + 8192, t.vt[1][0]);
          pv_group_half<16, 2, 0>(t);
          vt_load<2048, 2048 + 512>(kbase + 8192, t.vt[0][1]);
          vt_load<2048 + 1024, 2048 + 1536>(kbase + 8192, t.vt[1][1]);
          pv_group_half<16, 2, 1>(t);
          vt_load<0, 512>(kbase + 12288, t.vt[0][0]);
          vt_load<1024, 1536>(kbase + 12288, t.vt[1][0]);
          pv_group_half<16, 3, 0>(t);
          vt_load<2048, 2048 + 512>(kbase + 12288, t.vt[0][1]);
          vt_load<2048 + 1024, 2048 + 1536>(kbase + 12288, t.vt[1][1]);
          pv_group_half<16, 3, 1>(t);
        } else {
          const uint32_t pk_base =
              kIsV32 ? pbase + (Heads == 64 ? (i >> 1) : i) * 4096u : pbase;
          slm_load_512<0>(pk_base, t.pk[0][0]);
          slm_load_512<2048>(pk_base, t.pk[1][0]);
          if constexpr (kHeadBlocks16 >= 2) {
            slm_load_512<512>(pk_base, t.pk[0][1]);
            slm_load_512<2560>(pk_base, t.pk[1][1]);
          }
          if constexpr (kHeadBlocks16 >= 4) {
            slm_load_512<1024>(pk_base, t.pk[0][2]);
            slm_load_512<1536>(pk_base, t.pk[0][3]);
            slm_load_512<3072>(pk_base, t.pk[1][2]);
            slm_load_512<3584>(pk_base, t.pk[1][3]);
          }
          pv_run_groups<int(Heads), true, Variant1Opt || kIsV32>(t, kbase);
        }
        if constexpr (Teams) {
          if (last && half && team == 1) {
            // the row sums, reference and maximum stay in this team's last P
            // slot for the first team
            pv_publish(slm_wg + L::merge_off + i * 16384);
            slm_fence();
            nb_signal(L::merge, kProducer, 8, 8);
            if (!done)
              nb_signal(bar + L::k_done + slot, kProducer, kPvSgs, 4);
            slot = slot + 1 == L::slots ? 0 : slot + 1;
            continue;
          }
        }
        if (last) {
          Blk8 lb{};
          Blk4 rb{}, mb{};
          slm_load_512<kInvOff>(pmeta, lb);
          slm_load_256<kRefOff>(pmeta, rb);
          slm_load_256<kMaxOff>(pmeta, mb);
          F4 lsum{}, ref{}, mx{}, inv{};
          for (uint32_t g = 0; g < kHeadBlocks16; ++g) {
            lsum[g] = sycl::bit_cast<float>(lb[2 * g]) +
                      sycl::bit_cast<float>(lb[2 * g + 1]);
            ref[g] = sycl::bit_cast<float>(rb[g]);
            mx[g] = sycl::bit_cast<float>(mb[g]);
          }
          if constexpr (Teams) {
            if (half) {
              // the loader of this team needs the slot's K_DONE before it can
              // exit
              nb_signal(bar + L::k_done + slot, kProducer, kPvSgs, 4);
              done = true;
              nb_signal(L::merge, kConsumer, 8, 8);
              nb_wait(L::merge);
              // the second team's last P slot, from its tile count
              const uint32_t all = tok_tiles(read_lens(tok), 2).all;
              uint32_t other_tiles = all - all / 2;
              for (uint32_t ob = 0; ob < whole; ++ob) {
                const uint32_t ou = wg + (1u + 2u * ob) * groups;
                const uint32_t ot = head_groups == 1u ? ou : ou / head_groups;
                other_tiles += tok_tiles(read_lens(ot), 1).all;
              }
              const uint32_t opb = slm_wg + L::team_bytes + L::p_off +
                                   ((other_tiles - 1) % L::slots) * L::p_bytes +
                                   L::p_meta_off;
              Blk8 lb1{};
              Blk4 rb1{}, mb1{};
              slm_load_512<kInvOff>(opb, lb1);
              slm_load_256<kRefOff>(opb, rb1);
              slm_load_256<kMaxOff>(opb, mb1);
              F4 f0, f1;
              for (int g = 0; g < 4; ++g) {
                const float l1 = sycl::bit_cast<float>(lb1[2 * g]) +
                                 sycl::bit_cast<float>(lb1[2 * g + 1]);
                const float r1 = sycl::bit_cast<float>(rb1[g]);
                const float rm = sycl::fmax(ref[g], r1);
                f0[g] = sycl::native::exp2(ref[g] - rm);
                f1[g] = sycl::native::exp2(r1 - rm);
                lsum[g] = lsum[g] * f0[g] + l1 * f1[g];
                ref[g] = rm;
                mx[g] = sycl::fmax(mx[g], sycl::bit_cast<float>(mb1[g]));
              }
              pv_merge(slm_wg + L::merge_off + i * 16384, f0, f1);
            }
          }
          for (uint32_t g = 0; g < kHeadBlocks16; ++g) {
            // 1 / (lsum + 2^d); 2^d may not fit FP32, so for d > 0 both sides
            // are divided by it
            const float d = sink[g] - ref[g];
            const float e = sycl::native::exp2(-sycl::fabs(d));
            const float num = d > 0 ? e : 1.0f;
            const float den = d > 0 ? lsum[g] * e + 1.0f : lsum[g] + e;
            inv[g] = lsum[g] > 0 ? num / den : 0.0f;
            if ((i & 1) == 0 && g == (i >> 1)) {
              const size_t o = size_t(out_row) * Heads + g * 16 + lane;
              if (P.lse) {
                P.lse[o] = lsum[g] > 0 ? (ref[g] + sycl::log2(lsum[g])) * kLn2
                                       : INFINITY;
              }
              if (P.max_logits) {
                P.max_logits[o] = mx[g] * kLn2;
              }
            }
          }
          // Ensure mb load completes before releasing K_DONE even when
          // max_logits is null.
          if (!done) {
#if defined(__SYCL_DEVICE_ONLY__)
            asm volatile("" : : "rw"(mb));
#endif
            order_fence();
            nb_signal(bar + L::k_done + slot, kProducer, kPvSgs, 4);
            done = true;
          }
          pv_finish<int(Heads), SplitK || kIsBf16>(inv, obase, P.out_uc != 0u);
        }
        if (!done)
          nb_signal(bar + L::k_done + slot, kProducer, kPvSgs, 4);
        slot = slot + 1 == L::slots ? 0 : slot + 1;
      }
    }
  }
}

template <bool Wide, bool Teams, bool SplitK = false,
          KvFmt Fmt = KvFmt::kV41Mxfp8, uint32_t Heads = 64,
          bool Variant1Opt = false, bool KvPrefetch2 = false>
struct Kernel {
  Params P;
  void operator()(sycl::nd_item<1> it) const {
    // The 512-byte SLM messages are laid out on 64-byte lines; the scratch base
    // is not on one.
    const uint32_t slm =
        uint32_t(reinterpret_cast<uintptr_t>(deepklox::scratch_ptr<void>()));
    kernel_body<Wide, Teams, SplitK, Fmt, Heads, Variant1Opt, KvPrefetch2>(
        P, it, (slm + 63u) & ~63u);
  }
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            Layout<Teams, kv_chunks(Fmt), Heads,
                   Fmt == KvFmt::kFp8V32_576>::scratch_bytes)};
  }
};

// Every row offset (+ a row tail) of a cache fits 32 bits.
inline bool page_offsets_fit_u32(uint64_t s_kv, uint64_t stride,
                                 uint32_t page_shift, uint32_t page_mask,
                                 uint32_t row_bytes) {
  if (s_kv == 0)
    return true;
  if (stride > 0xFFFFFFFFull)
    return false;
  const uint64_t pages = (s_kv - 1) >> page_shift;
  const uint64_t tail = uint64_t(page_mask) * row_bytes + row_bytes;
  if (tail > 0xFFFFFFFFull)
    return false;
  if (pages > 0 && stride > (0xFFFFFFFFull - tail) / pages)
    return false;
  return pages * stride + tail <= 0xFFFFFFFFull;
}

// Work-groups and mode for s_q units of `tiles` tiles on `cores` Xe cores: two
// teams when a core's unit count is odd and small and the units are long
// enough for the split to beat its merge.
struct Plan {
  uint32_t groups;
  bool teams;
};
inline Plan plan(uint32_t s_q, uint32_t tiles, uint32_t cores) {
  const uint32_t per_core = (s_q + cores - 1) / cores;
  const bool teams =
      (per_core & 1u) && per_core <= 5 && tiles >= 4 * (per_core + 1);
  return {std::min(s_q, teams ? cores : 2 * cores), teams};
}

template <uint32_t Heads> constexpr size_t wg_size_for() {
  return 16u * (Heads / 8u + 4u + Heads / 16u);
}

template <KvFmt Fmt, uint32_t Heads = 64>
inline void launch_fmt_impl(sycl::queue &q, const Params &P, bool teams,
                            bool wide, bool split_k,
                            bool variant1_opt = false) {
  constexpr size_t kLocal = wg_size_for<Heads>();
  if constexpr (Heads == 64) {
    const size_t local = teams ? 2 * kLocal : kLocal;
    const sycl::nd_range<1> range(sycl::range<1>(size_t(P.groups) * local),
                                  sycl::range<1>(local));
    constexpr bool kHasVariant1Opt =
        (Fmt == KvFmt::kV41Mxfp8 || Fmt == KvFmt::kV41Mxfp8Mxfp4 ||
         Fmt == KvFmt::kFp8V32_576);
    if constexpr (Fmt == KvFmt::kV41Mxfp8) {
      if (P.kv_prefetch && !teams && !split_k) {
        if (variant1_opt) {
          if (wide)
            deepklox::nd_launch(
                q, range, Kernel<true, false, false, Fmt, 64, true, true>{P});
          else
            deepklox::nd_launch(
                q, range, Kernel<false, false, false, Fmt, 64, true, true>{P});
        } else {
          if (wide)
            deepklox::nd_launch(
                q, range, Kernel<true, false, false, Fmt, 64, false, true>{P});
          else
            deepklox::nd_launch(
                q, range, Kernel<false, false, false, Fmt, 64, false, true>{P});
        }
        return;
      }
    }
    if constexpr (kHasVariant1Opt) {
      if (variant1_opt && !teams && !split_k) {
        if (wide)
          deepklox::nd_launch(
              q, range, Kernel<true, false, false, Fmt, 64, true>{P});
        else
          deepklox::nd_launch(
              q, range, Kernel<false, false, false, Fmt, 64, true>{P});
        return;
      }
    } else {
      (void)variant1_opt;
    }
    if (teams && wide)
      deepklox::nd_launch(q, range, Kernel<true, true, false, Fmt, 64>{P});
    else if (teams)
      deepklox::nd_launch(q, range, Kernel<false, true, false, Fmt, 64>{P});
    else if (split_k && wide)
      deepklox::nd_launch(q, range, Kernel<true, false, true, Fmt, 64>{P});
    else if (split_k)
      deepklox::nd_launch(q, range, Kernel<false, false, true, Fmt, 64>{P});
    else if (wide)
      deepklox::nd_launch(q, range, Kernel<true, false, false, Fmt, 64>{P});
    else
      deepklox::nd_launch(q, range, Kernel<false, false, false, Fmt, 64>{P});
  } else {
    (void)teams;
    (void)variant1_opt;
    const sycl::nd_range<1> range(sycl::range<1>(size_t(P.groups) * kLocal),
                                  sycl::range<1>(kLocal));
    if (split_k && wide)
      deepklox::nd_launch(q, range, Kernel<true, false, true, Fmt, Heads>{P});
    else if (split_k)
      deepklox::nd_launch(q, range, Kernel<false, false, true, Fmt, Heads>{P});
    else if (wide)
      deepklox::nd_launch(q, range, Kernel<true, false, false, Fmt, Heads>{P});
    else
      deepklox::nd_launch(q, range, Kernel<false, false, false, Fmt, Heads>{P});
  }
}

// Each (KvFmt, Heads) variant is instantiated in its own translation unit in
// csrc/mla/instantiations/ for parallel SYCL compilation and ocloc linking.
void launch_v41(sycl::queue &q, const Params &P, bool teams, bool wide,
                bool split_k, bool variant1_opt);
void launch_v41_mxfp4(sycl::queue &q, const Params &P, bool teams, bool wide,
                      bool split_k, bool variant1_opt);
void launch_raw512(sycl::queue &q, const Params &P, bool teams, bool wide,
                   bool split_k, bool variant1_opt);
void launch_bf16(sycl::queue &q, const Params &P, bool teams, bool wide,
                 bool split_k, bool variant1_opt);
void launch_fp8_v32(sycl::queue &q, const Params &P, bool teams, bool wide,
                    bool split_k, bool variant1_opt);
void launch_bf16_576(sycl::queue &q, const Params &P, bool teams, bool wide,
                     bool split_k, bool variant1_opt);
void launch_v41_h32(sycl::queue &q, const Params &P, bool teams, bool wide,
                    bool split_k, bool variant1_opt);
void launch_v41_mxfp4_h32(sycl::queue &q, const Params &P, bool teams,
                          bool wide, bool split_k, bool variant1_opt);
void launch_raw512_h32(sycl::queue &q, const Params &P, bool teams, bool wide,
                       bool split_k, bool variant1_opt);
void launch_bf16_h32(sycl::queue &q, const Params &P, bool teams, bool wide,
                     bool split_k, bool variant1_opt);
void launch_fp8_v32_h32(sycl::queue &q, const Params &P, bool teams, bool wide,
                        bool split_k, bool variant1_opt);
void launch_bf16_576_h32(sycl::queue &q, const Params &P, bool teams, bool wide,
                         bool split_k, bool variant1_opt);
void launch_v41_h16(sycl::queue &q, const Params &P, bool teams, bool wide,
                    bool split_k, bool variant1_opt);
void launch_v41_mxfp4_h16(sycl::queue &q, const Params &P, bool teams,
                          bool wide, bool split_k, bool variant1_opt);
void launch_raw512_h16(sycl::queue &q, const Params &P, bool teams, bool wide,
                       bool split_k, bool variant1_opt);
void launch_bf16_h16(sycl::queue &q, const Params &P, bool teams, bool wide,
                     bool split_k, bool variant1_opt);
void launch_fp8_v32_h16(sycl::queue &q, const Params &P, bool teams, bool wide,
                        bool split_k, bool variant1_opt);

// P.groups work-groups (size depends on heads_per_unit), or with `teams` of 32
// sub-groups (Heads == 64 only). force_wide: -1 = by the page offsets.
inline void launch(sycl::queue &q, const Params &P,
                   KvFmt fmt = KvFmt::kV41Mxfp8, uint32_t heads_per_unit = 64,
                   bool teams = false, int force_wide = -1,
                   bool variant1_opt = false) {
  const uint32_t row_b = kv_row_bytes(fmt);
  const uint32_t extra_row_b =
      (fmt == KvFmt::kV41Mxfp8Mxfp4) ? 272u : row_b;
  const bool wide =
      force_wide >= 0
          ? force_wide != 0
          : !page_offsets_fit_u32(P.s_kv, P.stride_kv_block, P.page_shift,
                                  P.page_mask, row_b) ||
                (P.extra_topk > 0 &&
                 !page_offsets_fit_u32(P.extra_s_kv, P.stride_extra_kv_block,
                                       P.extra_page_shift, P.extra_page_mask,
                                       extra_row_b));
  const bool split_k = !teams && P.num_splits > 1u;
  if (heads_per_unit == 32u) {
    switch (fmt) {
    case KvFmt::kV41Mxfp8:
      launch_v41_h32(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kV41Mxfp8Mxfp4:
      launch_v41_mxfp4_h32(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kRaw512:
      launch_raw512_h32(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kBf16_512:
      launch_bf16_h32(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kFp8V32_576:
      launch_fp8_v32_h32(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kBf16_576:
      launch_bf16_576_h32(q, P, false, wide, split_k, false);
      break;
    default:
      break;
    }
    return;
  }
  if (heads_per_unit == 16u) {
    switch (fmt) {
    case KvFmt::kV41Mxfp8:
      launch_v41_h16(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kV41Mxfp8Mxfp4:
      launch_v41_mxfp4_h16(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kRaw512:
      launch_raw512_h16(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kBf16_512:
      launch_bf16_h16(q, P, false, wide, split_k, false);
      break;
    case KvFmt::kFp8V32_576:
      launch_fp8_v32_h16(q, P, false, wide, split_k, false);
      break;
    default:
      break;
    }
    return;
  }
  switch (fmt) {
  case KvFmt::kV41Mxfp8:
    launch_v41(q, P, teams, wide, split_k, variant1_opt);
    break;
  case KvFmt::kV41Mxfp8Mxfp4:
    launch_v41_mxfp4(q, P, teams, wide, split_k, variant1_opt);
    break;
  case KvFmt::kRaw512:
    launch_raw512(q, P, teams, wide, split_k, false);
    break;
  case KvFmt::kBf16_512:
    launch_bf16(q, P, teams, wide, split_k, false);
    break;
  case KvFmt::kFp8V32_576:
    launch_fp8_v32(q, P, teams, wide, split_k, variant1_opt);
    break;
  case KvFmt::kBf16_576:
    launch_bf16_576(q, P, teams, wide, split_k, false);
    break;
  }
}

} // namespace sparse_mla_v4
} // namespace FLASH_NAMESPACE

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
template <bool Teams> struct Layout {
  static constexpr uint32_t slots = Teams ? 2 : 3;
  static constexpr uint32_t p_off = slots * kKSlotBytes;
  static constexpr uint32_t team_bytes = slots * (kKSlotBytes + kPBytes);
  static constexpr uint32_t merge_off = 2 * team_bytes;
  static constexpr uint32_t slm_bytes =
      Teams ? merge_off + 8 * 16384 : team_bytes;
  // with room to round the base up to a 64-byte boundary
  static constexpr uint32_t scratch_bytes = slm_bytes + 64;
  static constexpr uint32_t k_ready = 1, k_done = 1 + slots,
                            p_ready = 1 + 2 * slots, p_shared = 1 + 3 * slots;
  static constexpr uint32_t team_ids = 4 * slots, merge = 1 + 2 * team_ids;
};
enum : uint32_t { kProducer = 1, kConsumer = 2 };

struct Params {
  const uint16_t *q; // bf16 [s_q][64][512]
  // Pages of 64 rows x 528 B (512 e4m3 + 16 e8m0), page stride stride_kv_block;
  // extra_kv has the same layout, or is nullptr.
  const uint8_t *kv;
  const uint8_t *extra_kv;
  const int32_t *indices;       // [s_q][stride_indices]
  const int32_t *extra_indices; // [s_q][stride_extra_indices], or nullptr
  const int32_t *topk_length;   // [s_q / length_rows], or nullptr
  const int32_t *extra_topk_length;
  const float *attn_sink; // [64] in nats, or nullptr
  uint16_t *out;          // bf16 [s_q][64][512]
  // [s_q][64] each. lse: ln sum exp without the sink, +inf when no valid key.
  // max_logits: max scaled logit in nats, -inf when no valid key.
  float *lse;
  float *max_logits;
  uint32_t s_q, s_kv, extra_s_kv;
  uint32_t topk, extra_topk;
  // Index row strides in elements, at most INT32_MAX (checked before launch).
  uint32_t stride_indices, stride_extra_indices;
  // Bytes; page offsets beyond 32 bits select the wide kernel.
  uint64_t stride_kv_block, stride_extra_kv_block;
  uint32_t length_rows;
  uint32_t groups; // work-groups launched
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

// ---- LD role ---------------------------------------------------------------------------------------------------

// Row of key I (lane I of `off`, a byte offset: 32-bit, or 64-bit in the wide kernel) as 512 B in 8 GRFs.
template <int I> V4P_INLINE void ld_load_row(const uint8_t* kv, uint32_t off, Blk8& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%2,%3>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 : "=rw"(row)
                 : "rw.u"(reinterpret_cast<uint64_t>(kv)), "rw"(off), "P"(I * 4));
#endif
}
template <int I> V4P_INLINE void ld_load_row(const uint8_t* kv, uint64_t off, Blk8& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 : "=rw"(row)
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
                 PACK2(0, 0, 0) PACK2(1, 0, 8) PACK2(2, 1, 0) PACK2(3, 1, 8)
                 PACK2(4, 2, 0) PACK2(5, 2, 8) PACK2(6, 3, 0) PACK2(7, 3, 8)
                 "bdpas.hf8.hf8.8.8 (M1_NM, 16) CVA.0 %%null.0 SELLO.0 PKA.0 ONE(0,0) KS(0,0)\n"
                 "bdpas.hf8.hf8.8.8 (M1_NM, 16) CVAB.0 %%null.0 SELHI.0 PKA.0 ONE(0,0) KS(0,0)\n"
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

struct LdTile {
    Blk8 r[8];
    Blk4 sc;        // scale bytes as gathered: [dword e][lane = key]
    uint32_t mask;  // lane's key: ~0u valid, 0 invalid
    float bias;     // lane's key: 0 or -inf
};

// Rows and scales of the 8 keys whose byte offsets are in lanes 0..7 of `off` (invalid keys read row 0 of the cache;
// the conversion zeroes their codes and scales).
template <class Off> V4P_INLINE void ld_load_tile(const uint8_t* kv, Off off, LdTile& t) {
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(kv + off + kD);
    for (int e = 0; e < 4; ++e) t.sc[e] = sp[e];
    ld_load_row<0>(kv, off, t.r[0]);
    ld_load_row<1>(kv, off, t.r[1]);
    ld_load_row<2>(kv, off, t.r[2]);
    ld_load_row<3>(kv, off, t.r[3]);
    ld_load_row<4>(kv, off, t.r[4]);
    ld_load_row<5>(kv, off, t.r[5]);
    ld_load_row<6>(kv, off, t.r[6]);
    ld_load_row<7>(kv, off, t.r[7]);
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

struct QkThread {
    Blk8 q[32]; // [d group of 16][8 d pairs][lane = head]
    Acc8 s[4];  // [key block][8 keys][lane = head]
};

// One transposed 2D block load of 16 dwords x 16 rows (1 KiB rows at `base`, column x in dwords) into two Q
// registers: q[g0] = dwords x..x+7 of every row (lanes = rows), q[g0 + 1] = dwords x+8..x+15.
V4P_INLINE void q_block(Blk8& qa, Blk8& qb, uint64_t base, uint32_t x) {
#if defined(__SYCL_DEVICE_ONLY__)
    Blk16 v {};
    asm volatile("{\n"
                 ".decl QP v_type=G type=d num_elts=8 align=wordx32\n"
                 ".decl QPB v_type=G type=uq num_elts=1 alias=<QP,0>\n"
                 "mov (M1_NM, 1) QPB(0,0)<1> %1(0,0)<0;1,0>\n"
                 "mov (M1_NM, 1) QP(0,2)<1> 0x3FF:d\n"
                 "mov (M1_NM, 1) QP(0,3)<1> 0xF:d\n"
                 "mov (M1_NM, 1) QP(0,4)<1> 0x3FF:d\n"
                 "mov (M1_NM, 1) QP(0,5)<1> %2(0,0)<0;1,0>\n"
                 "mov (M1_NM, 1) QP(0,6)<1> 0x0:d\n"
                 "mov (M1_NM, 1) QP(0,7)<1> 0xF0F:d\n"
                 "lsc_load_block2d.ugm (M1, 1) %0:d32.1x16x16tn flat[QP+(0,0)]\n"
                 "}\n"
                 : "=rw"(v)
                 : "rw.u"(base), "rw.u"(x));
    for (int e = 0; e < 8; ++e) {
        qa[e] = v[e];
        qb[e] = v[8 + e];
    }
#endif
}

// Q of 16 heads (16 rows of 1 KiB at `base`): 16 block loads, block m giving q[2m] and q[2m + 1].
template <int M = 0> V4P_INLINE void q_load(QkThread& t, uint64_t base) {
    q_block(t.q[2 * M], t.q[2 * M + 1], base, M * 16);
    if constexpr (M + 1 < 16) q_load<M + 1>(t, base);
}

// 16 KiB (the Q rows of 16 heads) into the caches.
V4P_INLINE void q_prefetch(uint64_t addr) {
#if defined(__SYCL_DEVICE_ONLY__)
#define PF(imm) "lsc_load.ugm (M1_NM, 1) %%null:d64x64t flat[ADDR+" #imm "]:a64\n"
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
#undef PF
#endif
}

// Chunk C of the tile; the four loads of chunk C + 1 are issued before its dot products.
template <int C>
V4P_INLINE void qk_chunk(QkThread& t, uint32_t kbase, const Blk8& k0, const Blk8& k1, const Blk8& k2,
                         const Blk8& k3) {
    Blk8 n0 {}, n1 {}, n2 {}, n3 {};
    constexpr int kLoadChunks = 16;
    if constexpr (C + 1 < kLoadChunks) {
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
    if constexpr (C + 1 < 16) qk_chunk<C + 1>(t, kbase, n0, n1, n2, n3);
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
V4P_INLINE void qk_handoff(const Acc8* s, float& ref, float& tmax, float sm2, float tau, bool first, uint32_t pbase,
                           uint32_t j) {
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
    for (int kb = 0; kb < 4; ++kb) slm_store_512(pbase + kSOff + j * 2048 + kb * 512, s[kb]);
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

struct PvThread {
    Blk16 vt[2][2]; // [key half][chunk]
    Blk8 pk[2][4];  // [key half][16 heads][16 keys bf16]
};

// O lives in the kernel-scope vISA variable PVO (256 GRFs): accumulator (head group Hg, 16-d slice Ds) is the
// 8 registers [8 heads][lane = d] at byte (Hg * 4 + Ds) * 512. As loop-carried LLVM vectors IGC splits the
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

// O[head group Hg][slice Ds] += P V for the 32 keys of the tile.
template <int Hg, int Ds> V4P_INLINE void pv_block(const PvThread& t) {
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
                   "P"((Ds & 1) * 512), "P"((Hg & 1) * 256), "P"((Hg * 4 + Ds) * 512));
#endif
}
template <int N = 0> V4P_INLINE void pv_all(const PvThread& t) {
    pv_block<N / 4, N % 4>(t);
    if constexpr (N + 1 < 32) pv_all<N + 1>(t);
}

// O rows of head group Hg times the per-head factors in fb (64 floats).
template <int N = 0> V4P_INLINE void pv_rescale(const Blk8& fb) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl O v_type=G type=F num_elts=128 alias=<PVO,%2>\n"
                 ".decl FA v_type=G type=F num_elts=8 alias=<%0,%1>\n"
                 ROWS8(MULROW)
                 "}\n"
                 :
                 : "rw"(fb), "P"((N / 4) * 32), "P"(N * 512));
#endif
    if constexpr (N + 1 < 32) pv_rescale<N + 1>(fb);
}

// End of a token, 8-head group Hg: O rows times inv (64 floats) as bf16, one 128-B store per head (this thread's
// 64 d, row stride 1024 B), then cleared.
template <int Hg = 0> V4P_INLINE void pv_finish(const F4& inv, uint64_t obase) {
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
#define FDECL(r, off) ".decl TR" #r " v_type=G type=uq num_elts=16 alias=<T," #off ">\n"
#define FSTORE(r, imm) "lsc_store.ugm (M1_NM, 1) flat[ADDR+" #imm "]:a64 TR" #r ":d64x16t\n"
#define FZERO(r)                                                                                                       \
    "mov (M1_NM, 16) O0(" #r ",0)<1> 0x0:f\n"                                                                         \
    "mov (M1_NM, 16) O1(" #r ",0)<1> 0x0:f\n"                                                                         \
    "mov (M1_NM, 16) O2(" #r ",0)<1> 0x0:f\n"                                                                         \
    "mov (M1_NM, 16) O3(" #r ",0)<1> 0x0:f\n"
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%3>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%4>\n"
                 ".decl O2 v_type=G type=F num_elts=128 alias=<PVO,%5>\n"
                 ".decl O3 v_type=G type=F num_elts=128 alias=<PVO,%6>\n"
                 ".decl FA v_type=G type=F num_elts=8 alias=<%0,%2>\n"
                 ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl T v_type=G type=bf num_elts=512 align=wordx32\n"
                 FDECL(0, 0) FDECL(1, 128) FDECL(2, 256) FDECL(3, 384)
                 FDECL(4, 512) FDECL(5, 640) FDECL(6, 768) FDECL(7, 896)
                 "mov (M1_NM, 1) ADDR(0,0)<1> %1(0,0)<0;1,0>\n"
                 ROWS8(FMUL)
                 FCVT(0, 0, 1) FCVT(1, 2, 3) FCVT(2, 4, 5) FCVT(3, 6, 7)
                 FCVT(4, 8, 9) FCVT(5, 10, 11) FCVT(6, 12, 13) FCVT(7, 14, 15)
                 FSTORE(0, 0x0) FSTORE(1, 0x400) FSTORE(2, 0x800) FSTORE(3, 0xC00)
                 FSTORE(4, 0x1000) FSTORE(5, 0x1400) FSTORE(6, 0x1800) FSTORE(7, 0x1C00)
                 ROWS8(FZERO)
                 "}\n"
                 :
                 : "rw"(inv), "rw.u"(obase + Hg * 8 * 1024), "P"(Hg * 32), "P"(Hg * 4 * 512),
                   "P"((Hg * 4 + 1) * 512), "P"((Hg * 4 + 2) * 512), "P"((Hg * 4 + 3) * 512));
#undef FMUL
#undef FCVT
#undef FDECL
#undef FSTORE
#undef FZERO
#endif
    if constexpr (Hg + 1 < 8) pv_finish<Hg + 1>(inv, obase);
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
template <bool Wide, bool Teams>
V4P_INLINE void kernel_body(const Params &P, sycl::nd_item<1> it,
                            uint32_t slm_wg) {
  using Off = std::conditional_t<Wide, uint64_t, uint32_t>;
  using L = Layout<Teams>;
  const auto sub = it.get_sub_group();
  const uint32_t team = Teams ? sub.get_group_id()[0] >> 4 : 0u;
  const uint32_t sg = sub.get_group_id()[0] & 15u;
  const uint32_t lane = sub.get_local_id()[0];
  const uint32_t wg = uint32_t(it.get_group(0));
  const uint32_t groups = P.groups;
  const uint32_t tokens = P.s_q;
  const float sm2 = P.sm_scale_div_log2;
  enum : uint32_t { kPV, kLD, kQK };
  // LD and QK swap in the second team (or work-group) of a core: every EU then
  // carries 2 PV + 1 LD + 1 QK thread
  const uint32_t flip = Teams ? team : (wg >> kFlipBit) & 1u;
  const uint32_t rs = sg >= 8 ? sg ^ (flip << 2) : sg;
  const uint32_t role = rs < 8 ? kPV : rs < 12 ? kLD : kQK;
  const uint32_t ri = rs < 8 ? rs : rs < 12 ? rs - 8 : rs - 12;
  if (wg >= tokens)
    return;
  const uint32_t slm0 = slm_wg + team * L::team_bytes;
  const uint32_t bar = team * L::team_ids;

  // Key counts of a token's row as stored. Without a length array the load
  // reads a word that is always there and tok_tiles() ignores it.
  struct Lens {
    int32_t main, extra;
  };
  const auto read_lens = [=](uint32_t tok) {
    const uint32_t lrow = tok / P.length_rows;
    const int32_t *lp = P.topk_length ? P.topk_length + lrow : P.indices;
    const int32_t *ep =
        P.extra_topk_length ? P.extra_topk_length + lrow : P.indices;
    return Lens{*lp, *ep};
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

  // Jobs of this team: its whole tokens (the work-group's tokens are wg, wg +
  // groups, ...), then, with teams and an odd token count, its half of the
  // tiles of the last token.
  const uint32_t wg_tokens = (tokens - wg + groups - 1) / groups;
  const uint32_t whole = Teams ? wg_tokens / 2 : wg_tokens;
  const bool split = Teams && (wg_tokens & 1u);
  const uint32_t jobs = whole + (split ? 1u : 0u);
  // Every role issues the length loads of a job one job ahead (QK behind its
  // first Q loads) and uses the values when it gets to the job, so no role
  // waits for them past its first job.
  struct Job {
    uint32_t tok, main, begin, end; // tiles begin..end - 1, `main` main tiles
    uint32_t len, elen;
    float tau; // softmax headroom, by the token's tiles
  };
  const auto job_tok = [=](uint32_t jb) {
    return wg + (jb == whole ? wg_tokens - 1 : team + jb * (Teams ? 2u : 1u)) *
                    groups;
  };
  const auto job = [=](uint32_t jb, Lens l) {
    const bool half = jb == whole;
    const TokTiles n = tok_tiles(l, half ? 2u : 1u);
    // ceil(log2) of the token's key slots
    const uint32_t keys_log2 = 5u + 32u - sycl::clz(n.all - 1u);
    return Job{job_tok(jb),
               n.main,
               half && team ? n.all / 2 : 0u,
               half && !team ? n.all / 2 : n.all,
               n.len,
               n.elen,
               kTau + float(std::max(keys_log2, kTauKeysLog2) - kTauKeysLog2)};
  };
  const auto q_addr = [=](uint32_t tok, uint32_t j) {
    return reinterpret_cast<uint64_t>(P.q) +
           (uint64_t(tok) * kHeads + j * 16) * kD * 2;
  };

  if (role == kQK) {
    const uint32_t j = ri;
    QkThread t;
    uint32_t slot = 0;
    // the first Q loads go out before anything waits for the lengths
    q_load(t, q_addr(job_tok(0), j));
    Lens nl = read_lens(job_tok(0));
    for (uint32_t jb = 0; jb < jobs; ++jb) {
      const Job jd = job(jb, nl);
      nl = read_lens(job_tok(jb + 1 < jobs ? jb + 1 : jb));
      if (jb)
        q_load(t, q_addr(jd.tok, j));
      const uint32_t p_begin = jd.begin, p_end = jd.end;
      float ref = std::numeric_limits<float>::lowest(), tmax = -INFINITY;
      const uint32_t pf_tile = p_end - p_begin > 3 ? p_end - 3 : p_begin;
      for (uint32_t p = p_begin; p < p_end; ++p) {
        if (p == pf_tile && jb + 1 < jobs)
          q_prefetch(q_addr(job_tok(jb + 1), j));
        nb_signal(bar + L::k_ready + slot, kConsumer, 4, 4);
        nb_wait(bar + L::k_ready + slot);
        const uint32_t kbase = slm0 + slot * kKSlotBytes;
        Blk4 bias{};
        slm_load_256<kBiasOff>(kbase, bias);
        Blk8 k0{}, k1{}, k2{}, k3{};
        slm_load_512<0>(kbase, k0);
        slm_load_512<512>(kbase, k1);
        slm_load_512<1024>(kbase, k2);
        slm_load_512<1536>(kbase, k3);
        qk_chunk<0>(t, kbase, k0, k1, k2, k3);
        qk_bias<0>(t.s[0], bias);
        qk_bias<1>(t.s[1], bias);
        qk_bias<2>(t.s[2], bias);
        qk_bias<3>(t.s[3], bias);
        qk_handoff(t.s, ref, tmax, sm2, jd.tau, p == p_begin,
                   slm0 + L::p_off + slot * kPBytes, j);
        slm_fence();
        nb_signal(bar + L::p_ready + slot, kProducer, 4, 8);
        slot = slot + 1 == L::slots ? 0 : slot + 1;
      }
    }
  } else if (role == kLD) {
    const uint32_t j = ri;
    const Blk16 sel = fp8_selectors();
    // keys are resolved two tiles ahead and their rows loaded one tile ahead;
    // past the end the last tile repeats. `total` counts the tiles of the jobs
    // entered so far: the look-ahead enters a job before its first tile is due.
    Job cur = job(0, read_lens(job_tok(0)));
    Lens nl = read_lens(job_tok(jobs > 1 ? 1u : 0u));
    uint32_t a_job = 0, a_p = cur.begin, total = cur.end - cur.begin;
    // The index load of a tile is consumed one step later (fill), its row loads
    // another step later (convert).
    struct Key {
      const uint8_t *base;
      Off stride;
      uint32_t id, skv;
      bool in_range; // position below the row's key count
    };
    const auto next_key = [&]() {
      const bool ex = a_p >= cur.main;
      const uint32_t pos =
          (ex ? a_p - cur.main : a_p) * kTile + j * 8 + (lane & 7);
      const int32_t *ip =
          ex ? P.extra_indices + size_t(cur.tok) * P.stride_extra_indices
             : P.indices + size_t(cur.tok) * P.stride_indices;
      Key k;
      k.skv = ex ? P.extra_s_kv : P.s_kv;
      k.stride = Off(ex ? P.stride_extra_kv_block : P.stride_kv_block);
      k.base = ex ? P.extra_kv : P.kv;
      // branch-free: positions past the key count read index 0 (always present)
      k.in_range = pos < (ex ? cur.elen : cur.len);
      k.id = uint32_t(ip[k.in_range ? pos : 0u]);
      if (a_p + 1 < cur.end) {
        ++a_p;
      } else if (a_job + 1 < jobs) {
        ++a_job;
        cur = job(a_job, nl);
        nl = read_lens(job_tok(a_job + 1 < jobs ? a_job + 1 : a_job));
        a_p = cur.begin;
        total += cur.end - cur.begin;
      }
      return k;
    };
    const auto fill = [&](const Key &k, LdTile &t) {
      const bool valid = k.in_range && k.id < k.skv;
      const Off off = valid
                          ? Off(k.id >> 6) * k.stride +
                                Off((k.id & (kPage - 1)) * uint32_t(kRowBytes))
                          : Off(0);
      ld_load_tile(k.base, off, t);
      t.mask = valid ? ~0u : 0u;
      t.bias = valid ? 0.0f : -INFINITY;
    };
    uint32_t n = 0, slot = 0;
    // two row buffers take turns: a copy of next into current costs 64 register
    // moves a tile
    LdTile a, b;
    Key key = next_key();
    fill(key, a);
    key = next_key();
    const auto step = [&](const LdTile &use, LdTile &next) {
      fill(key, next);
      key = next_key();
      if (n >= L::slots) {
        nb_signal(bar + L::k_done + slot, kConsumer, 8, 4);
        nb_wait(bar + L::k_done + slot);
      }
      const uint32_t kbase = slm0 + slot * kKSlotBytes;
      // Scale bytes written between the conversions can reach a later
      // conversion stale, so all of them are written before the first.
      const Blk2 sct = ld_scales_by_chunk(use.sc, use.mask);
      order_fence();
      ld_convert_all<0>(use.r, sct, sel, use.mask, kbase + j * 512);
      slm_store_64(kbase + kBiasOff + j * 64, use.bias);
      slm_fence();
      nb_signal(bar + L::k_ready + slot, kProducer, 4, 4);
      ++n;
      slot = slot + 1 == L::slots ? 0 : slot + 1;
    };
    while (n < total) {
      step(a, b);
      if (n >= total)
        break;
      step(b, a);
    }
    // the K_DONE signals of the last tiles still need their consumers
    for (uint32_t m = n < L::slots ? 0 : n - L::slots; m < n; ++m) {
      nb_signal(bar + L::k_done + m % L::slots, kConsumer, 8, 4);
      nb_wait(bar + L::k_done + m % L::slots);
    }
  } else {
    const uint32_t i = ri;
    PvThread t;
    pv_zero();
    F4 sink;
    for (int g = 0; g < 4; ++g)
      sink[g] = P.attn_sink ? P.attn_sink[g * 16 + lane] * kLog2e : -INFINITY;
    uint32_t slot = 0;
    Lens nl = read_lens(job_tok(0));
    for (uint32_t jb = 0; jb < jobs; ++jb) {
      const Job jd = job(jb, nl);
      nl = read_lens(job_tok(jb + 1 < jobs ? jb + 1 : jb));
      const uint32_t tok = jd.tok, p_begin = jd.begin, p_end = jd.end;
      const bool half =
          Teams && jb == whole; // this job is one half of a split token
      const uint64_t obase = reinterpret_cast<uint64_t>(P.out) +
                             (uint64_t(tok) * kHeads * kD + 64 * i) * 2;
      float l = 0;
      for (uint32_t p = p_begin; p < p_end; ++p) {
        const bool last = p + 1 == p_end;
        bool done = false;
        nb_signal(bar + L::p_ready + slot, kConsumer, 4, 8);
        nb_wait(bar + L::p_ready + slot);
        const uint32_t kbase = slm0 + slot * kKSlotBytes + i * 4096;
        const uint32_t pbase = slm0 + L::p_off + slot * kPBytes;
        pv_softmax(l, sm2, last, pbase, i, lane);
        slm_fence();
        nb_sync(bar + L::p_shared + slot, 8);
        Blk8 fb{};
        slm_load_512<kFacOff>(pbase, fb);
        slm_load_512<0>(pbase, t.pk[0][0]);
        slm_load_512<512>(pbase, t.pk[0][1]);
        slm_load_512<1024>(pbase, t.pk[0][2]);
        slm_load_512<1536>(pbase, t.pk[0][3]);
        slm_load_512<2048>(pbase, t.pk[1][0]);
        slm_load_512<2560>(pbase, t.pk[1][1]);
        slm_load_512<3072>(pbase, t.pk[1][2]);
        slm_load_512<3584>(pbase, t.pk[1][3]);
        vt_load<0, 512>(kbase, t.vt[0][0]);
        vt_load<1024, 1536>(kbase, t.vt[1][0]);
        vt_load<2048, 2048 + 512>(kbase, t.vt[0][1]);
        vt_load<2048 + 1024, 2048 + 1536>(kbase, t.vt[1][1]);
        const uint32_t moved = fb[4] | fb[5] | fb[6] | fb[7];
        if (sycl::any_of_group(sub, moved != 0))
          pv_rescale(fb);
        pv_all(t);
        if (last && half && team == 1) {
          // the row sums, reference and maximum stay in this team's last P slot
          // for the first team
          pv_publish(slm_wg + L::merge_off + i * 16384);
          slm_fence();
          nb_signal(L::merge, kProducer, 8, 8);
        } else if (last) {
          Blk8 lb{};
          Blk4 rb{}, mb{};
          slm_load_512<kInvOff>(pbase, lb);
          slm_load_256<kRefOff>(pbase, rb);
          slm_load_256<kMaxOff>(pbase, mb);
          F4 lsum, ref, mx, inv;
          for (int g = 0; g < 4; ++g) {
            lsum[g] = sycl::bit_cast<float>(lb[2 * g]) +
                      sycl::bit_cast<float>(lb[2 * g + 1]);
            ref[g] = sycl::bit_cast<float>(rb[g]);
            mx[g] = sycl::bit_cast<float>(mb[g]);
          }
          if (half) {
            // the loader of this team needs the slot's K_DONE before it can
            // exit
            nb_signal(bar + L::k_done + slot, kProducer, 8, 4);
            done = true;
            nb_signal(L::merge, kConsumer, 8, 8);
            nb_wait(L::merge);
            // the second team's last P slot, from its tile count
            const uint32_t all = tok_tiles(read_lens(tok), 2).all;
            uint32_t other_tiles = all - all / 2;
            for (uint32_t ob = 0; ob < whole; ++ob)
              other_tiles +=
                  tok_tiles(read_lens(wg + (1 + 2 * ob) * groups), 1).all;
            const uint32_t opb = slm_wg + L::team_bytes + L::p_off +
                                 ((other_tiles - 1) % L::slots) * kPBytes;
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
          for (int g = 0; g < 4; ++g) {
            // 1 / (lsum + 2^d); 2^d may not fit FP32, so for d > 0 both sides
            // are divided by it
            const float d = sink[g] - ref[g];
            const float e = sycl::native::exp2(-sycl::fabs(d));
            const float num = d > 0 ? e : 1.0f;
            const float den = d > 0 ? lsum[g] * e + 1.0f : lsum[g] + e;
            inv[g] = lsum[g] > 0 ? num / den : 0.0f;
            if ((i & 1) == 0 && g == int(i >> 1)) {
              const size_t o = size_t(tok) * kHeads + g * 16 + lane;
              P.lse[o] = lsum[g] > 0 ? (ref[g] + sycl::log2(lsum[g])) * kLn2
                                     : INFINITY;
              P.max_logits[o] = mx[g] * kLn2;
            }
          }
          pv_finish(inv, obase);
        }
        if (!done)
          nb_signal(bar + L::k_done + slot, kProducer, 8, 4);
        slot = slot + 1 == L::slots ? 0 : slot + 1;
      }
    }
  }
}

template <bool Wide, bool Teams> struct Kernel {
  Params P;
  void operator()(sycl::nd_item<1> it) const {
    // The 512-byte SLM messages are laid out on 64-byte lines; the scratch base
    // is not on one.
    const uint32_t slm =
        uint32_t(reinterpret_cast<uintptr_t>(deepklox::scratch_ptr<void>()));
    kernel_body<Wide, Teams>(P, it, (slm + 63u) & ~63u);
  }
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            Layout<Teams>::scratch_bytes)};
  }
};

// Every page offset (+ a 512 B tail) of a cache fits 32 bits.
inline bool page_offsets_fit_u32(uint64_t s_kv, uint64_t stride) {
  if (s_kv == 0)
    return true;
  if (stride > 0xFFFFFFFFull)
    return false;
  const uint64_t pages = (s_kv - 1) / kPage;
  if (pages > 0 &&
      stride > (0xFFFFFFFFull - 63ull * kRowBytes - 512ull) / pages)
    return false;
  return pages * stride + 63ull * kRowBytes + 512ull <= 0xFFFFFFFFull;
}

// Work-groups and mode for s_q tokens of `tiles` tiles on `cores` Xe cores: two
// teams when a core's token count is odd and small and the tokens are long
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

// P.groups work-groups of 16 sub-groups, or with `teams` of 32 (needs at least
// two tiles a token). force_wide: -1 = by the page offsets, 0 = 32-bit offsets,
// 1 = 64-bit offsets.
inline void launch(sycl::queue &q, const Params &P, bool teams = false,
                   int force_wide = -1) {
  const bool wide =
      force_wide >= 0
          ? force_wide != 0
          : !page_offsets_fit_u32(P.s_kv, P.stride_kv_block) ||
                (P.extra_topk > 0 &&
                 !page_offsets_fit_u32(P.extra_s_kv, P.stride_extra_kv_block));
  const size_t local = teams ? 2 * kWgSize : kWgSize;
  const sycl::nd_range<1> range(sycl::range<1>(size_t(P.groups) * local),
                                sycl::range<1>(local));
  if (teams && wide)
    deepklox::nd_launch(q, range, Kernel<true, true>{P});
  else if (teams)
    deepklox::nd_launch(q, range, Kernel<false, true>{P});
  else if (wide)
    deepklox::nd_launch(q, range, Kernel<true, false>{P});
  else
    deepklox::nd_launch(q, range, Kernel<false, false>{P});
}

} // namespace sparse_mla_v4
} // namespace FLASH_NAMESPACE

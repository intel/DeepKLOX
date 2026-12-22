/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief Shared tag-based MoE weight and scale layout contract definitions.

    Single source of truth for layout tag IDs and compile-time tile geometry
    constants shared across layout transformers and consumer kernels.
    Must stay in lock-step with deepklox/moe_layout.py.

    Normative rules:
      - Append-only: registered tag IDs and their physical layouts never change.
      - Tag 0 (NONE) denotes the absence of a tensor.
      - Standard (dense) layouts and tiled/blocked layouts share one registry.
*/
#pragma once

#include <cstdint>

namespace deepklox::moe_layout {

inline constexpr const char* kLayoutRegistryVersion = "0.1.0";

// Append-only canonical layout tag registry.
// Weight layouts: 1..99, Scale layouts: 100..199 (0 = NONE).
enum class LayoutTag : int64_t {
  NONE = 0,

  // --- Standard (dense) weight layouts ---
  // ENK: [E, N, K] row-major, K contiguous (4-bit: [E, N, K/2], low K in low nibble).
  ENK = 1,
  // EKN: [E, K, N] row-major, N contiguous.
  EKN = 2,

  // --- 2D-tiled weight layouts ---
  // EKN_8R16C: 2D tiled [E][K/(8*p)][N/16][8][16] 32-bit words (p = 32 / elem_bits).
  EKN_8R16C = 3,
  // EKN_8R16C_K2: 2D tiled with 2 K-tiles grouped [E][K/(16*p)][N/16][2][8][16] 32-bit words.
  EKN_8R16C_K2 = 4,
  // EKN_8R16C_FP4_TO_E4M3: 8R16C 2D tiled 4-bit FP4 (e2m1) with intra-word nibble
  // interleave for direct in-register unpack to FP8 (e4m3) VNNI dwords.
  EKN_8R16C_FP4_TO_E4M3 = 5,
  // EKN_8R16C_S4_TO_S8: 8R16C 2D tiled 4-bit INT4 (s4) with intra-word nibble
  // interleave for direct in-register unpack to INT8 (s8) VNNI dwords.
  EKN_8R16C_S4_TO_S8 = 6,

  // --- Scale layouts ---
  // ENG: standard dense [E, N_s, G] row-major, G contiguous.
  ENG = 100,
  // EGN: standard dense [E, G, N_s] row-major, N_s contiguous.
  EGN = 101,
  // E: one scalar scale per expert [E].
  E = 102,
  // EGN_PAD64: [E, G, round_up(N_s, 64)] zero-padded; per-expert [E] uses G=2, N_s_pad=64.
  EGN_PAD64 = 103,
};

// Compile-time tile geometry metadata for a layout tag.
struct TileGeometry {
  int word_bytes;    // Packed word width in bytes (4 for 32-bit words; 0 for non-packed)
  int tile_rows;     // Word-rows per 2D tile along K (e.g. 8; 0 for dense)
  int tile_cols;     // Columns per 2D tile along N (e.g. 16; 0 for dense)
  int k_group;       // Consecutive K-tiles grouped per N-tile (e.g. 1 or 2; 0 for dense)
  int pad_inner;     // Innermost dimension padding alignment (e.g. 64 for EGN_PAD64; 1 otherwise)
};

inline constexpr int kWordBytes = 4;
inline constexpr int kScalePad64 = 64;
inline constexpr int kTensorScaleK = 2;

constexpr TileGeometry layout_geometry(LayoutTag tag) {
  switch (tag) {
    case LayoutTag::EKN_8R16C:
    case LayoutTag::EKN_8R16C_FP4_TO_E4M3:
    case LayoutTag::EKN_8R16C_S4_TO_S8:
      return {kWordBytes, 8, 16, 1, 1};
    case LayoutTag::EKN_8R16C_K2:
      return {kWordBytes, 8, 16, 2, 1};
    case LayoutTag::EGN_PAD64:
      return {0, 0, 0, 0, kScalePad64};
    default:
      return {0, 0, 0, 0, 1};
  }
}

constexpr bool is_valid_layout_tag(int64_t tag) {
  switch (static_cast<LayoutTag>(tag)) {
    case LayoutTag::NONE:
    case LayoutTag::ENK:
    case LayoutTag::EKN:
    case LayoutTag::EKN_8R16C:
    case LayoutTag::EKN_8R16C_K2:
    case LayoutTag::EKN_8R16C_FP4_TO_E4M3:
    case LayoutTag::EKN_8R16C_S4_TO_S8:
    case LayoutTag::ENG:
    case LayoutTag::EGN:
    case LayoutTag::E:
    case LayoutTag::EGN_PAD64:
      return true;
    default:
      return false;
  }
}

constexpr bool is_standard_layout(LayoutTag tag) {
  switch (tag) {
    case LayoutTag::NONE:
    case LayoutTag::ENK:
    case LayoutTag::EKN:
    case LayoutTag::ENG:
    case LayoutTag::EGN:
    case LayoutTag::E:
      return true;
    default:
      return false;
  }
}

constexpr const char* layout_name(LayoutTag tag) {
  switch (tag) {
    case LayoutTag::NONE:
      return "NONE";
    case LayoutTag::ENK:
      return "ENK";
    case LayoutTag::EKN:
      return "EKN";
    case LayoutTag::EKN_8R16C:
      return "EKN_8R16C";
    case LayoutTag::EKN_8R16C_K2:
      return "EKN_8R16C_K2";
    case LayoutTag::EKN_8R16C_FP4_TO_E4M3:
      return "EKN_8R16C_FP4_TO_E4M3";
    case LayoutTag::EKN_8R16C_S4_TO_S8:
      return "EKN_8R16C_S4_TO_S8";
    case LayoutTag::ENG:
      return "ENG";
    case LayoutTag::EGN:
      return "EGN";
    case LayoutTag::E:
      return "E";
    case LayoutTag::EGN_PAD64:
      return "EGN_PAD64";
    default:
      return "UNKNOWN";
  }
}

}  // namespace deepklox::moe_layout

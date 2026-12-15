/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Variable-length sequence helpers for the block-sparse FMHA fork.
 *
 * Copy of csrc/mha/utils/mha_varlen.hpp compiled into SPARGE_MHA_NAMESPACE so
 * the sparse kernel can use it without pulling the dense namespace in.
 **************************************************************************************************/
#pragma once

#include "cutlass/cutlass.h"
#include <cute/tensor.hpp>

#include "sparge/mha/sparge_mha_port.hpp"

namespace SPARGE_MHA_NAMESPACE::collective {

using namespace cute;

struct VariableLength {
  int max_length;
  int* cumulative_length = nullptr;
  int* cumulative_scale_length = nullptr;

  CUTE_HOST_DEVICE operator int() const {
    return max_length;
  }
};

template<class T> struct is_variable_length : std::false_type {};
template<> struct is_variable_length<VariableLength> : std::true_type {};
template<class T> constexpr bool is_variable_length_v = is_variable_length<T>::value;

template<class Shape, class Idx>
CUTE_HOST_DEVICE
constexpr auto
apply_variable_length(Shape const& shape, Idx const& idx) {
  return transform_leaf(shape, [&](auto const& s) {
    if constexpr (is_variable_length_v<remove_cvref_t<decltype(s)>>) {
      return s.cumulative_length[idx+1] - s.cumulative_length[idx];
    }
    else {
      return s;
    }
  });
}

template<class Shape, class Coord, class Idx>
CUTE_HOST_DEVICE
constexpr auto
apply_variable_length(Shape const& shape, Coord const& coord, Idx const& idx) {
  auto new_shape = apply_variable_length(shape, idx);
  auto new_coord = transform_leaf(shape, coord, [&](auto const& s, auto const& c) {
    if constexpr (is_variable_length_v<remove_cvref_t<decltype(s)>>) {
      return cute::make_tuple(c, s.cumulative_length[idx]);
    }
    else {
      return c;
    }
  });
  return cute::make_tuple(new_shape, new_coord);
}

}  // namespace SPARGE_MHA_NAMESPACE::collective

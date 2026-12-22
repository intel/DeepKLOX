/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Fold pre-pass and wrap guard of the fused sageattn_v3 call, in their own TU
 * (own device module, see sageattn_v3_tqk_fold.cpp).
 **************************************************************************************************/
#include "sageattn_v3_pure_common.hpp"

#include <cmath>

namespace FLASH_NAMESPACE {
namespace sage_v3_pure {

void tqk_fold_guard(const PurePrep &prep, sycl::queue &queue, int heads,
                    int sequence_q, int *list, int *count,
                    int const *listed_count, int capacity) {
  namespace tq = sage_v3_online_p_mxfp4::tqk;
  float const score_mult = float(2 * tq::kFoldW) *
                           sycl::ldexp(1.f, tq::fold_exponent(tqk_qk_scale()));
  ::deepklox::sageattn::pure::tqk::fold_wrap_guard(
      queue, prep.fold_q_n2.data_ptr<float>(), prep.padded_sequence_q,
      sequence_q, prep.fold_k_n2.data_ptr<float>(), prep.padded_sequence_kv,
      heads, list, count, listed_count, capacity, 256, kTqkFoldSubGroups,
      score_mult);
}

// Gaussian model of a row's scores (natural-log sd sigma) over n keys: the
// softmax mass sits on n exp(sigma^2 / 2 - sigma sqrt(2 ln n)) keys, fewer than
// kFoldPredictMinKeys above sigma = sqrt(2 ln n) - sqrt(2 ln
// kFoldPredictMinKeys). Above that sd fold pass 1 lists most sub-groups (it
// lists rows on fewer than 32 keys); N(0,1) Q and K give sigma = 1.
constexpr double kFoldPredictMinKeys = 80.0;
void tqk_fold_predict(const PurePrep &prep, sycl::queue &queue, int heads,
                      int sequence_q, int sequence_kv, int *list, int *count,
                      int *skip, int capacity) {
  double const sd = std::sqrt(2.0 * std::log(double(sequence_kv))) -
                    std::sqrt(2.0 * std::log(kFoldPredictMinKeys));
  double const sd_log2 = sd / std::log(2.0);
  ::deepklox::sageattn::pure::tqk::fold_predict(
      queue, reinterpret_cast<bfloat16_t const *>(prep.q_source.data_ptr()),
      prep.q_source_strides, sequence_q,
      reinterpret_cast<bfloat16_t const *>(prep.k_source.data_ptr()),
      prep.k_source_strides, sequence_kv, prep.fold_k_n2.data_ptr<float>(),
      prep.padded_sequence_kv, heads, tqk_qk_scale(), float(sd_log2 * sd_log2),
      float(std::log2(kFoldPredictMinKeys)), list, count, skip, capacity);
}

} // namespace sage_v3_pure
} // namespace FLASH_NAMESPACE

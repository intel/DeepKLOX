// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 Intel Corporation

#include <sycl/sycl.hpp>

#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "../../namespace_config.h"
#include "../../utils.h"
#include "deepklox_bindings_config.h"
#include "phhybrid_fmha.hpp"
#include "phhybrid_quant.hpp"

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
#include "../v2/sageattn_v2_fwd.h"
#endif

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
#include "../v3_pure/sageattn_v3_pure_fwd.h"
#endif

#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
#include "../v3_hybrid/sageattn_v3_hybrid_fwd.h"
#endif

namespace FLASH_NAMESPACE {

using Bf16 = sycl::ext::oneapi::bfloat16;

namespace {

void check_phhybrid_inputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           bool nhd, int64_t outlier_heads, const char* name) {
  TORCH_CHECK(q.defined() && k.defined() && v.defined(), name, ": Q/K/V must be defined");
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu(), name, ": Q/K/V must be XPU tensors");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), name,
              ": Q/K/V must be on the same XPU");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                  v.scalar_type() == at::kBFloat16,
              name, ": Q/K/V must be BF16");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, name,
              ": Q/K/V must be rank-4 tensors");
  TORCH_CHECK(k.sizes() == v.sizes(), name,
              ": K/V must have identical shapes");

  const int64_t batch = q.size(0);
  const int64_t heads = nhd ? q.size(2) : q.size(1);
  const int64_t kv_batch = k.size(0);
  const int64_t kv_heads = nhd ? k.size(2) : k.size(1);
  const int64_t sequence_q = nhd ? q.size(1) : q.size(2);
  const int64_t sequence_kv = nhd ? k.size(1) : k.size(2);
  const int64_t head_dim = q.size(3);
  TORCH_CHECK(k.size(3) == head_dim, name,
              ": Q/K/V must have the same head dimension");
  TORCH_CHECK(batch == kv_batch && batch == 1, name,
              ": batch=1 only (got batch=", batch,
              "; batch>1 should be folded into the head axis by the caller)");
  TORCH_CHECK(heads == kv_heads && heads == v.size(nhd ? 2 : 1), name,
              ": Q/K/V must have the same head count");
  TORCH_CHECK(heads <= phhybrid_quant::kMaxHeads, name,
              ": head count must be <= ", phhybrid_quant::kMaxHeads,
              " (got ", heads, ")");
  TORCH_CHECK(head_dim == 128, name,
              ": unsupported head_dim ", head_dim, " (v3-pure path requires D=128)");
  TORCH_CHECK(sequence_q > 0 && sequence_kv > 0 &&
                  outlier_heads >= 0 && outlier_heads < heads,
              name, ": Sq/Skv must be positive and outlier_heads must be in "
                    "[0, heads), got ", outlier_heads, " for H=", heads);

  const int64_t q_seq_stride = nhd ? heads * head_dim : head_dim;
  const int64_t q_head_stride = nhd ? head_dim : sequence_q * head_dim;
  const int64_t q_batch_stride = heads * sequence_q * head_dim;
  const int64_t kv_seq_stride = nhd ? heads * head_dim : head_dim;
  const int64_t kv_head_stride = nhd ? head_dim : sequence_kv * head_dim;
  const int64_t kv_batch_stride = heads * sequence_kv * head_dim;
  const int64_t expected_q_strides[] = {
      q_batch_stride,
      nhd ? q_seq_stride : q_head_stride,
      nhd ? q_head_stride : q_seq_stride,
      1};
  const int64_t expected_kv_strides[] = {
      kv_batch_stride,
      nhd ? kv_seq_stride : kv_head_stride,
      nhd ? kv_head_stride : kv_seq_stride,
      1};
  for (int dim = 0; dim < 4; ++dim) {
    TORCH_CHECK(q.stride(dim) == expected_q_strides[dim], name,
                ": Q must use packed ", nhd ? "NHD" : "HND", " layout");
    TORCH_CHECK(k.stride(dim) == expected_kv_strides[dim] &&
                    v.stride(dim) == expected_kv_strides[dim],
                name, ": K/V must use packed ", nhd ? "NHD" : "HND",
                " layout");
  }
}

phhybrid_quant::Partition run_head_partition(
    sycl::queue &queue, const at::Tensor &q, const at::Tensor &k,
    const phhybrid_quant::Layout &q_layout,
    const phhybrid_quant::Layout &kv_layout, const std::string &mode,
    int outlier_heads, float ratio, int kmin, int kmax, float *partials) {
  if (mode == "k") {
    if (ratio > 0.0f)
      return phhybrid_quant::run_partition_dynamic<Bf16>(
          queue, reinterpret_cast<const Bf16 *>(k.data_ptr()), kv_layout,
          ratio, kmin, kmax, partials);
    return phhybrid_quant::run_partition<Bf16>(
        queue, reinterpret_cast<const Bf16 *>(k.data_ptr()), kv_layout,
        outlier_heads, partials);
  }

  auto head_amax = [&](const at::Tensor &input,
                       const phhybrid_quant::Layout &layout) {
    phhybrid_quant::launch_head_amax<Bf16>(
        queue, reinterpret_cast<const Bf16 *>(input.data_ptr()), partials,
        layout);
    std::vector<float> host_partials(phhybrid_quant::num_partials(layout));
    queue.memcpy(host_partials.data(), partials,
                 host_partials.size() * sizeof(float)).wait_and_throw();
    std::vector<float> amax;
    phhybrid_quant::reduce_partials(
        host_partials.data(), layout.B, layout.H,
        phhybrid_quant::num_chunks(layout.S), amax);
    return amax;
  };
  const auto q_amax = head_amax(q, q_layout);
  const auto k_amax = head_amax(k, kv_layout);
  auto scores = q_amax;
  if (mode == "qk" || mode == "q+k") {
    for (size_t h = 0; h < scores.size(); ++h)
      scores[h] = std::max(scores[h], k_amax[h]);
  }
  auto partition = ratio > 0.0f
                       ? phhybrid_quant::select_outliers_dynamic(
                             scores.data(), q_layout.B, q_layout.H,
                             ratio, kmin, kmax)
                       : phhybrid_quant::select_outliers(
                             scores.data(), q_layout.B, q_layout.H,
                             outlier_heads);
  // Change only selection: retain upstream's K-only main-head calibration.
  partition.amax_k = 0.0f;
  for (int slot = 0; slot < partition.heads_main; ++slot) {
    const float amax = k_amax[partition.slot_to_head[slot]];
    const float scale = amax > 0.0f ? amax / phhybrid_quant::kFP8Max : 1.0f;
    const float inv = amax > 0.0f ? phhybrid_quant::kFP8Max / amax : 0.0f;
    partition.slot_scale_q[slot] = partition.slot_scale_k[slot] =
        partition.slot_scale_v[slot] = scale;
    partition.slot_inv_q[slot] = partition.slot_inv_k[slot] =
        partition.slot_inv_v[slot] = inv;
    partition.amax_k = std::max(partition.amax_k, amax);
  }
  partition.amax_q = partition.amax_v = partition.amax_k;
  partition.scale_q = partition.scale_k = partition.scale_v =
      partition.amax_k > 0.0f ? partition.amax_k / phhybrid_quant::kFP8Max : 1.0f;
  return partition;
}

void run_outlier_fallback(const at::Tensor &q, const at::Tensor &k,
                          const at::Tensor &v, at::Tensor &output,
                          const phhybrid_quant::Partition &partition,
                          const phhybrid::Options &base,
                          const std::string &backend,
                          const std::string &rotation, bool smooth_v,
                          const at::Tensor &signs, const at::Tensor &mask) {
  const int heads = base.heads;
  if (partition.heads_main == heads)
    return;
  if (backend == "bf16") {
    int head = 0;
    while (head < heads) {
      if (partition.mask[head] == 0) {
        ++head;
        continue;
      }
      const int begin = head;
      while (head < heads && partition.mask[head] != 0)
        ++head;
      phhybrid::Options run = base;
      run.heads_main = begin;
      run.heads_outlier = head - begin;
      run.head_map = nullptr;
      phhybrid::launch_bf16_outlier<false, phhybrid::kTileLarge>(run);
    }
    return;
  }
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
  TORCH_CHECK(
      rotation != "rh128" || (signs.defined() && signs.numel() == 128 &&
                              mask.defined() && mask.numel() == 4),
      "sageattn_phhybrid: rh128 fallback requires rotation signs and mask");
  std::array<int32_t, phhybrid_quant::kMaxHeads> selected{};
  int selected_count = 0;
  for (int head = 0; head < heads; ++head) {
    if (partition.mask[head] != 0)
      selected[selected_count++] = head;
  }
  auto head_map =
      at::tensor(c10::ArrayRef<int32_t>(selected.data(), selected_count),
                 at::TensorOptions().dtype(at::kInt))
          .to(q.device());
  sageattn_v2_mxfp8_forward_packed(
      q, k, v, output, base.nhd ? 1 : 0,
      static_cast<float>(1.0 / std::sqrt(double(base.head_dim))), smooth_v,
      signs, mask, head_map.data_ptr<int32_t>(), selected_count);
#else
  TORCH_CHECK(
      false,
      "sageattn_phhybrid: mxfp8 fallback requires DEEPKLOX_SAGEATTN_V2=1");
#endif
}

}  // namespace

at::Tensor sageattn_phhybrid_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, bool nhd,
    int64_t outlier_heads, const std::string &main_head_method,
    double dynamic_ratio, int64_t dynamic_kmin, int64_t dynamic_kmax,
    const std::string &fp8_scale_mode, std::optional<bool> hmt,
    const std::string &outlier_mode,
    const std::string &fallback_backend,
    const std::string &fallback_qk_rotation, bool fallback_smooth_v,
    std::optional<at::Tensor> rotation_signs,
    std::optional<at::Tensor> rotation_mask,
    bool bf16_scores) {
  const at::Tensor fallback_rotation_signs =
      rotation_signs.value_or(at::Tensor());
  const at::Tensor fallback_rotation_mask =
      rotation_mask.value_or(at::Tensor());
  check_phhybrid_inputs(q, k, v, nhd, outlier_heads, "sageattn_phhybrid");
  bool use_hmt = hmt.has_value()
                     ? *hmt
                     : (main_head_method == "fp8" || main_head_method == "v3_pure");
  TORCH_CHECK(!use_hmt || main_head_method == "fp8" ||
                  main_head_method == "v3_hybrid" ||
                  main_head_method == "v3_pure",
              "sageattn_phhybrid: hmt=True requires "
              "main_head_method='fp8', 'v3_pure', or 'v3_hybrid'");
  TORCH_CHECK(main_head_method == "fp8" || main_head_method == "v3_pure" ||
                  main_head_method == "v3_hybrid",
              "sageattn_phhybrid: unknown main_head_method");
  TORCH_CHECK(fp8_scale_mode == "per_head" || fp8_scale_mode == "per_tensor",
              "sageattn_phhybrid: invalid fp8_scale_mode");
  TORCH_CHECK(outlier_mode == "k" || outlier_mode == "q" ||
                  outlier_mode == "qk" || outlier_mode == "q+k",
              "sageattn_phhybrid: outlier_mode must be 'k', 'q', 'qk', or 'q+k'");
  TORCH_CHECK(fallback_backend == "bf16" || fallback_backend == "mxfp8",
              "sageattn_phhybrid: fallback_backend must be 'bf16' or 'mxfp8'");
  TORCH_CHECK(fallback_backend != "mxfp8" ||
                  q.size(nhd ? 1 : 2) == k.size(nhd ? 1 : 2),
              "sageattn_phhybrid: mxfp8 fallback supports self-attention only "
              "(Sq == Skv); rectangular cross-attention requires "
              "fallback_backend='bf16'");
  TORCH_CHECK(
      fallback_qk_rotation == "rh128" || fallback_qk_rotation == "none",
      "sageattn_phhybrid: fallback_qk_rotation must be 'rh128' or 'none'");
#if !defined(DEEPKLOX_ENABLED_SAGEATTN_V2)
  TORCH_CHECK(
      fallback_backend != "mxfp8",
      "sageattn_phhybrid: mxfp8 fallback requires DEEPKLOX_SAGEATTN_V2=1");
#endif
  const bool has_signs =
      fallback_rotation_signs.defined() && fallback_rotation_signs.numel() > 0;
  const bool has_mask =
      fallback_rotation_mask.defined() && fallback_rotation_mask.numel() > 0;
  TORCH_CHECK(has_signs == has_mask,
              "sageattn_phhybrid: fallback rotation signs and mask must be "
              "provided together");
  if (has_signs) {
    TORCH_CHECK(
        fallback_backend == "mxfp8" && fallback_qk_rotation == "rh128",
        "sageattn_phhybrid: rotation tensors require mxfp8 rh128 fallback");
    TORCH_CHECK(fallback_rotation_signs.device() == q.device() &&
                    fallback_rotation_signs.scalar_type() == at::kFloat &&
                    fallback_rotation_signs.dim() == 1 &&
                    fallback_rotation_signs.numel() == 128 &&
                    fallback_rotation_signs.is_contiguous(),
                "sageattn_phhybrid: fallback signs must be packed FP32 [128] "
                "on the Q device");
    TORCH_CHECK(fallback_rotation_mask.device() == q.device() &&
                    fallback_rotation_mask.scalar_type() == at::kInt &&
                    fallback_rotation_mask.dim() == 1 &&
                    fallback_rotation_mask.numel() == 4 &&
                    fallback_rotation_mask.is_contiguous(),
                "sageattn_phhybrid: fallback mask must be packed int32 [4] on "
                "the Q device");
  }
  c10::DeviceGuard device_guard(q.device());
  TORCH_CHECK(is_xe3p_arch(),
              "sageattn_phhybrid: requires an Xe3P (CRI) device");
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();

  const int B = 1;
  const int H = static_cast<int>(nhd ? q.size(2) : q.size(1));
  const int Sq = static_cast<int>(nhd ? q.size(1) : q.size(2));
  const int Skv = static_cast<int>(nhd ? k.size(1) : k.size(2));
  const int D = static_cast<int>(q.size(3));
  const bool hmt_dim_supported =
      (main_head_method == "fp8") ? (D == 64 || D == 128 || D == 256)
                                  : (D == 128);
  if (use_hmt && !hmt_dim_supported) {
    use_hmt = false;
  }
  // Dynamic threshold uses the selected operand's head-amax scores.
  const bool use_dynamic = (dynamic_ratio > 0.0);
  const int K_fixed = static_cast<int>(outlier_heads);
  int K = K_fixed;  // may be overwritten by partition in dynamic mode
  int kmin = static_cast<int>(dynamic_kmin);
  int kmax = static_cast<int>(dynamic_kmax);
  if (kmax <= 0) kmax = K_fixed;  // default: caller's budget
  kmax = std::min(kmax, std::min(K_fixed, H - 1));
  kmin = std::min(kmin, std::max(0, kmax));
  const bool is_per_head_scale = (fp8_scale_mode == "per_head");

  const int64_t q_seq_stride = nhd ? H * D : D;
  const int64_t q_head_stride = nhd ? D : int64_t(Sq) * D;
  const int64_t q_batch_stride = int64_t(H) * Sq * D;
  const int64_t kv_seq_stride = nhd ? H * D : D;
  const int64_t kv_head_stride = nhd ? D : int64_t(Skv) * D;
  const int64_t kv_batch_stride = int64_t(H) * Skv * D;

  if (main_head_method == "fp8") {
    const phhybrid_quant::Layout q_quant_layout(B, H, Sq, D, nhd,
                                                /*output_nhd=*/false);
    const phhybrid_quant::Layout kv_quant_layout(B, H, Skv, D, nhd,
                                                 /*output_nhd=*/false);
    auto d_part_tensor = at::empty({static_cast<int64_t>(std::max(
                                       phhybrid_quant::num_partials(q_quant_layout),
                                       phhybrid_quant::num_partials(kv_quant_layout)))},
                                   q.options().dtype(at::kFloat));
    auto partition = run_head_partition(
        queue, q, k, q_quant_layout, kv_quant_layout, outlier_mode, K,
        use_dynamic ? static_cast<float>(dynamic_ratio) : -1.0f,
        kmin, kmax, d_part_tensor.data_ptr<float>());
    K = H - partition.heads_main;

    const int Hm_actual = partition.heads_main;
    TORCH_CHECK(Hm_actual > 0,
                "sageattn_phhybrid: every head was selected as an outlier "
                "(outlier fraction ", double(K) / H,
                " is too aggressive; lower outlier_heads)");
    if (use_hmt) phhybrid_quant::apply_hmt_dequant_scales(partition, D);

    const size_t q_compact_elements = size_t(B) * Hm_actual * Sq * D;
    const size_t kv_compact_elements = size_t(B) * Hm_actual * Skv * D;
    auto output = at::empty(q.sizes(), q.options());
    auto q_fp8 = at::empty({static_cast<int64_t>(q_compact_elements)},
                           q.options().dtype(at::kByte));
    auto k_fp8 = at::empty({static_cast<int64_t>(kv_compact_elements)},
                           q.options().dtype(at::kByte));
    auto v_fp8 = at::empty_like(k_fp8);

    auto d_s2h_tensor = at::empty({static_cast<int64_t>(Hm_actual)},
                                  q.options().dtype(at::kInt));
    // Complete each upload before its stack-backed source can leave scope.
    queue.memcpy(d_s2h_tensor.data_ptr<int>(), partition.slot_to_head.data(),
                 size_t(Hm_actual) * sizeof(int)).wait_and_throw();

    at::Tensor d_scales_tensor;
    float* d_inv_k = nullptr;
    float* d_inv_q = nullptr;
    float* d_inv_v = nullptr;
    float* d_scale_k = nullptr;
    float* d_scale_q = nullptr;
    float* d_scale_v = nullptr;
    if (is_per_head_scale) {
      d_scales_tensor = at::empty({6 * static_cast<int64_t>(Hm_actual)},
                                  q.options().dtype(at::kFloat));
      float host_scales[6 * phhybrid_quant::kMaxHeads];
      for (int i = 0; i < Hm_actual; ++i) {
        host_scales[0 * Hm_actual + i] = partition.slot_inv_k[i];
        host_scales[1 * Hm_actual + i] = partition.slot_inv_q[i];
        host_scales[2 * Hm_actual + i] = partition.slot_inv_v[i];
        host_scales[3 * Hm_actual + i] = partition.slot_scale_k[i];
        host_scales[4 * Hm_actual + i] = partition.slot_scale_q[i];
        host_scales[5 * Hm_actual + i] = partition.slot_scale_v[i];
      }
      queue.memcpy(d_scales_tensor.data_ptr<float>(), host_scales,
                    6 * Hm_actual * sizeof(float)).wait_and_throw();
      float* d_ptr = d_scales_tensor.data_ptr<float>();
      // Multiply in ptrdiff_t: `int * int` as a pointer offset is the
      // bugprone-implicit-widening-of-multiplication-result pattern.
      std::ptrdiff_t const per_head = Hm_actual;
      d_inv_k   = d_ptr + 0 * per_head;
      d_inv_q   = d_ptr + 1 * per_head;
      d_inv_v   = d_ptr + 2 * per_head;
      d_scale_k = d_ptr + 3 * per_head;
      d_scale_q = d_ptr + 4 * per_head;
      d_scale_v = d_ptr + 5 * per_head;
    }

    phhybrid_quant::launch_quant_main<Bf16>(
        queue, reinterpret_cast<const Bf16*>(k.data_ptr()),
        k_fp8.data_ptr<uint8_t>(), d_s2h_tensor.data_ptr<int>(),
        partition.amax_k, kv_quant_layout, Hm_actual, d_inv_k, use_hmt);
    phhybrid_quant::launch_quant_main<Bf16>(
        queue, reinterpret_cast<const Bf16*>(q.data_ptr()),
        q_fp8.data_ptr<uint8_t>(), d_s2h_tensor.data_ptr<int>(),
        partition.amax_q, q_quant_layout, Hm_actual, d_inv_q, use_hmt);
    phhybrid_quant::launch_quant_main<Bf16>(
        queue, reinterpret_cast<const Bf16*>(v.data_ptr()),
        v_fp8.data_ptr<uint8_t>(), d_s2h_tensor.data_ptr<int>(),
        partition.amax_v, kv_quant_layout, Hm_actual, d_inv_v);

    phhybrid::Options base{};
    base.queue = &queue;
    base.q_fp8 = q_fp8.data_ptr<uint8_t>();
    base.k_fp8 = k_fp8.data_ptr<uint8_t>();
    base.v_fp8 = v_fp8.data_ptr<uint8_t>();
    base.scale_q = partition.scale_q;
    base.scale_k = partition.scale_k;
    base.scale_v = partition.scale_v;
    base.scale_q_ptr = d_scale_q;
    base.scale_k_ptr = d_scale_k;
    base.scale_v_ptr = d_scale_v;
    base.head_map = d_s2h_tensor.data_ptr<int>();
    base.q_bf16 = q.data_ptr();
    base.k_bf16 = k.data_ptr();
    base.v_bf16 = v.data_ptr();
    base.o = output.data_ptr();
    base.batch = B;
    base.heads = H;
    base.heads_main = Hm_actual;
    base.heads_outlier = 0;
    base.seq_len_qo = Sq;
    base.seq_len_kv = Skv;
    base.head_dim = D;
    base.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
    base.nhd = nhd;
    base.fp8_nhd = false;
    base.q_stride_s = static_cast<int>(q_seq_stride);
    base.q_stride_h = static_cast<int>(q_head_stride);
    base.q_stride_b = static_cast<int>(q_batch_stride);
    base.k_stride_s = static_cast<int>(kv_seq_stride);
    base.k_stride_h = static_cast<int>(kv_head_stride);
    base.k_stride_b = static_cast<int>(kv_batch_stride);
    base.v_stride_s = base.k_stride_s;
    base.v_stride_h = base.k_stride_h;
    base.v_stride_b = base.k_stride_b;
    base.o_stride_s = base.q_stride_s;
    base.o_stride_h = base.q_stride_h;
    base.o_stride_b = base.q_stride_b;

    // Single-Main-Launch for ALL Hm_actual main heads:
    phhybrid::launch_fp8_main<false, phhybrid::kTileLarge>(base);

    run_outlier_fallback(q, k, v, output, partition, base, fallback_backend,
                         fallback_qk_rotation, fallback_smooth_v,
                         fallback_rotation_signs, fallback_rotation_mask);
    return output;
  }

  if (main_head_method == "v3_pure" || main_head_method == "v3_hybrid") {
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3) || defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
    auto const i32 = q.options().dtype(at::kInt);
    phhybrid_quant::Layout q_layout(B, H, Sq, D, nhd);
    phhybrid_quant::Layout kv_layout(B, H, Skv, D, nhd);
    auto d_part_tensor = at::empty(
        {static_cast<int64_t>(std::max(
            phhybrid_quant::num_partials(q_layout),
            phhybrid_quant::num_partials(kv_layout)))},
        q.options().dtype(at::kFloat));
    auto p = run_head_partition(
        queue, q, k, q_layout, kv_layout, outlier_mode, K,
        use_dynamic ? static_cast<float>(dynamic_ratio) : -1.0f,
        kmin, kmax, d_part_tensor.data_ptr<float>());
    K = H - p.heads_main;
    const int h_main = p.heads_main;
    TORCH_CHECK(h_main > 0,
                "sageattn_phhybrid: every head was selected as an outlier "
                "(outlier fraction ", double(K) / H,
                " is too aggressive; lower outlier_heads)");

    auto output = at::empty(q.sizes(), q.options());
    auto head_map_dev = at::empty({h_main}, i32);
    queue.memcpy(head_map_dev.data_ptr<int>(), p.slot_to_head.data(),
                 h_main * sizeof(int)).wait_and_throw();
    int const* head_map = head_map_dev.data_ptr<int>();

    if (main_head_method == "v3_pure") {
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
      sageattn_v3_pure::pure_forward_packed(q, k, v, output, nhd,
                                            nullptr, head_map, h_main, H, use_hmt,
                                            bf16_scores);
#else
      TORCH_CHECK(false, "sageattn_phhybrid with main_head_method='v3_pure' requires "
                         "DEEPKLOX_SAGEATTN_V3=1");
#endif
    } else {
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID)
      sageattn_v3_hybrid::hybrid_forward_packed(q, k, v, output, nhd,
                                                nullptr, head_map, h_main, H, use_hmt);
#else
      TORCH_CHECK(false, "sageattn_phhybrid with main_head_method='v3_hybrid' requires "
                         "DEEPKLOX_SAGEATTN_V3_HYBRID=1");
#endif
    }

    if (K > 0) {
      phhybrid::Options base{};
      base.queue = &queue;
      base.q_bf16 = q.data_ptr();
      base.k_bf16 = k.data_ptr();
      base.v_bf16 = v.data_ptr();
      base.o = output.data_ptr();
      base.batch = B;
      base.heads = H;
      base.seq_len_qo = Sq;
      base.seq_len_kv = Skv;
      base.head_dim = D;
      base.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
      base.nhd = nhd;
      base.fp8_nhd = false;
      base.q_stride_s = static_cast<int>(q_seq_stride);
      base.q_stride_h = static_cast<int>(q_head_stride);
      base.q_stride_b = static_cast<int>(q_batch_stride);
      base.k_stride_s = static_cast<int>(kv_seq_stride);
      base.k_stride_h = static_cast<int>(kv_head_stride);
      base.k_stride_b = static_cast<int>(kv_batch_stride);
      base.v_stride_s = base.k_stride_s;
      base.v_stride_h = base.k_stride_h;
      base.v_stride_b = base.k_stride_b;
      base.o_stride_s = base.q_stride_s;
      base.o_stride_h = base.q_stride_h;
      base.o_stride_b = base.q_stride_b;

      run_outlier_fallback(q, k, v, output, p, base, fallback_backend,
                           fallback_qk_rotation, fallback_smooth_v,
                           fallback_rotation_signs, fallback_rotation_mask);
    }
    return output;
#else
    TORCH_CHECK(false, "sageattn_phhybrid with main_head_method='", main_head_method,
                "' requires V3/V3_HYBRID enabled");
#endif
  }

  TORCH_CHECK(false, "Unknown main_head_method: ", main_head_method);
}

}  // namespace FLASH_NAMESPACE

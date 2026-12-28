/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE kernel launch.
#pragma once

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../sycl_launch.h"
#include "megamoe_kernel.hpp"
#include "register_policy.h"

namespace megamoe {

template <class C> struct MegamoeKernel {
  Args a;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    // kGrf 0: the compiler picks the register file.
    if constexpr (C::kGrf == 0)
      return syclex::properties{
          syclex::sub_group_size<kSG>,
          syclex::work_group_scratch_size(sizeof(Slm<C>))};
    else
      return syclex::properties{
          syclex::sub_group_size<kSG>, DEEPKLOX_GRF_PROP(C::kGrf),
          syclex::work_group_scratch_size(sizeof(Slm<C>))};
  }

  void operator()(sycl::nd_item<1> it) const {
    if constexpr (C::kPairHidden != 0) {
      Args fixed = a;
      fixed.H = fixed.k13 = C::kPairHidden;
      fused_kernel(fixed, *deepklox::scratch_ptr<Slm<C>>(), it);
    } else {
      fused_kernel(a, *deepklox::scratch_ptr<Slm<C>>(), it);
    }
  }
};

// Xe-cores (sub-slices) of the device: one work-group each by default.
inline int64_t xe_cores(const sycl::device &dev) {
  return dev.get_info<sycl::info::device::max_compute_units>() /
         dev.get_info<
             sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
}

// Persistent work-groups that can run at the same time. The kernel's largest
// work-group fills one sub-slice, so a sub-slice holds that many work-groups'
// worth.
template <class C> int64_t persistent_workgroups(sycl::queue &queue) {
  static std::mutex mutex;
  static std::vector<std::pair<sycl::device, int64_t>> cache;
  const sycl::device dev = queue.get_device();
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto &[d, n] : cache)
    if (d == dev)
      return n;
  const auto id = sycl::get_kernel_id<MegamoeKernel<C>>();
  auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      queue.get_context(), {dev}, {id});
  const size_t max_wg =
      bundle.get_kernel(id)
          .template get_info<
              sycl::info::kernel_device_specific::work_group_size>(dev);
  cache.emplace_back(dev, xe_cores(dev) * (int64_t(max_wg) / C::kThreads));
  return cache.back().second;
}

template <class C>
void launch(sycl::queue &queue, const Args &a, int64_t workers) {
  // The work-groups wait on each other, so all of them must run at the same
  // time; otherwise the kernel hangs.
  const int64_t persistent = persistent_workgroups<C>(queue);
  if (workers > persistent)
    throw std::runtime_error(
        "MegaMOE: " + std::to_string(workers) +
        " persistent work-groups cannot all run at the same time (limit " +
        std::to_string(persistent) + "); not launched");
  deepklox::nd_launch(
      queue, sycl::nd_range<1>(size_t(workers) * C::kThreads, C::kThreads),
      MegamoeKernel<C>{a});
}

// Compiled kernel facts of one instance: spill bytes and the largest
// work-group, which is 512 work-items in the 256-GRF mode (4 threads an EU)
// and 1024 up to 192 GRF.
struct KernelCheck {
  std::string name;
  int64_t spill, max_wg, threads, grf;
};
template <class C>
void check_kernel(sycl::queue &queue, const char *name,
                  std::vector<KernelCheck> &out) {
  const sycl::device dev = queue.get_device();
  const auto id = sycl::get_kernel_id<MegamoeKernel<C>>();
  auto k = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
               queue.get_context(), {dev}, {id})
               .get_kernel(id);
  const int64_t spill = int64_t(
      k.template get_info<
          sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(
          dev));
  const int64_t max_wg = int64_t(
      k.template get_info<sycl::info::kernel_device_specific::work_group_size>(
          dev));
  out.push_back({name, spill, max_wg, C::kThreads, C::kGrf});
}

// An instance is the base config with feature wrappers applied outermost
// first: Compose<GivenX, SigmoidBiasRouter>::apply<B> = GivenX<
// SigmoidBiasRouter<B>>. A runtime flag then picks among the compositions a
// caller lists, so a new feature is one wrapper template, not a new launcher.
template <template <class> class... Ws> struct Compose {
  template <class B> using apply = B;
};
template <template <class> class W, template <class> class... Rest>
struct Compose<W, Rest...> {
  template <class B>
  using apply = W<typename Compose<Rest...>::template apply<B>>;
};

// Launches Compose<Ws...> on the 8-token or the 16-token base config.
template <template <class> class... Ws>
void launch_composed(sycl::queue &queue, const Args &a, int64_t workers,
                     bool small) {
  using Small = typename Compose<Ws...>::template apply<Mxfp4Moe<8>>;
  using Large = typename Compose<Ws...>::template apply<Mxfp4Moe<16>>;
  small ? launch<Small>(queue, a, workers) : launch<Large>(queue, a, workers);
}
template <template <class> class... Ws>
void check_composed(sycl::queue &queue, const char *name_8, const char *name_16,
                    std::vector<KernelCheck> &out) {
  check_kernel<typename Compose<Ws...>::template apply<Mxfp4Moe<8>>>(
      queue, name_8, out);
  check_kernel<typename Compose<Ws...>::template apply<Mxfp4Moe<16>>>(
      queue, name_16, out);
}

// BF16 / FP16 routed expert instances (megamoe_w16.cpp).
void launch_w16(sycl::queue &queue, const Args &a, int64_t workers, bool fp16,
                bool clamp, int mode);
void check_w16(sycl::queue &queue, std::vector<KernelCheck> &out);

// MXFP4 instances with one unit a task, M <= 8, no shared expert
// (megamoe_one.cpp).
void launch_one(sycl::queue &queue, const Args &a, int64_t workers,
                bool given_x, bool clamp);
void check_one(sycl::queue &queue, std::vector<KernelCheck> &out);

void launch_pair(sycl::queue &queue, const Args &a, int64_t workers, bool small,
                 int mode, int slice, int64_t experts);
void check_pair(sycl::queue &queue, std::vector<KernelCheck> &out);

// MXFP8 shared expert instances (megamoe_mx8.cpp).
void launch_mx8(sycl::queue &queue, const Args &a, int64_t workers, bool small,
                bool clamp);
void check_mx8(sycl::queue &queue, std::vector<KernelCheck> &out);

// MXFP8 routed expert instances, with or without an MXFP8 shared expert
// (megamoe_routed_mx8.cpp).
void launch_routed_mx8(sycl::queue &queue, const Args &a, int64_t workers,
                       bool small, bool clamp, bool shared, int mode,
                       bool packed_shared);
void check_routed_mx8(sycl::queue &queue, std::vector<KernelCheck> &out);

// GLM-5.x sigmoid + bias router instances (megamoe_sigmoid.cpp).
void launch_sigmoid(sycl::queue &queue, const Args &a, int64_t workers,
                    bool small, bool clamp, bool given_x, bool apart);
void check_sigmoid(sycl::queue &queue, std::vector<KernelCheck> &out);

// sqrtsoftplus + bias router instances (megamoe_sqrtsoftplus.cpp).
void launch_sqrtsoftplus(sycl::queue &queue, const Args &a, int64_t workers,
                         bool small, bool clamp, bool shared_mx8,
                         int64_t n_experts);
void check_sqrtsoftplus(sycl::queue &queue, std::vector<KernelCheck> &out);

// 256-expert top-8 softmax router instances (megamoe_softmax256.cpp).
void launch_softmax256(sycl::queue &queue, const Args &a, int64_t workers,
                       bool small, bool clamp, bool shared_mx8, bool one_unit);
void check_softmax256(sycl::queue &queue, std::vector<KernelCheck> &out);

// Sigmoid + bias router with MXFP8 routed experts, optionally the packed MXFP8
// shared expert (megamoe_sigmoid_mx8.cpp).
void launch_sigmoid_mx8(sycl::queue &queue, const Args &a, int64_t workers,
                        bool small, bool clamp, bool apart, int mode);
void check_sigmoid_mx8(sycl::queue &queue, std::vector<KernelCheck> &out);

} // namespace megamoe

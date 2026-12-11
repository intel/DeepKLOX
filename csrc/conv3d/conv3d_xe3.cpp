/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <ATen/MemoryOverlap.h>
#include <algorithm>
#include <c10/xpu/XPUStream.h>
#include <cstdint>
#include <torch/all.h>

#include "conv3d/conv3d_instances.h"
#include "conv3d/conv3d_interface.h"
#include "utils.h"

namespace FLASH_NAMESPACE {
namespace {

namespace c3 = deepklox::conv3d_cl;
namespace c3cf = deepklox::conv3d_cf;
using bf16 = cute::bfloat16_t;
// Block-2D surfaces: at most 2^24 rows; width and pitch below 2^24 bytes.
constexpr int64_t kMaxRows = (int64_t(1) << 24) - 1;
constexpr int64_t kMaxBytes = (int64_t(1) << 24) - 1;

// out is written while x, x_prev, w (and bias) are still read by other
// work-groups: no memory overlap.
void check_no_overlap(const char *op, const at::Tensor &out,
                      std::initializer_list<const at::Tensor *> ins) {
  for (const at::Tensor *t : ins)
    TORCH_CHECK(at::get_overlap_status(out, *t) == at::MemOverlapStatus::No, op,
                ": out must not overlap an input");
}

// Cout <= 16: one 16-column block. Else the widest column block (NT channels x
// NS sub-groups) that divides Cout; else 64 x 1 with a masked tail block.
void pick_block(int cout, int &nt, int &ns) {
  if (cout <= 16) {
    nt = 16;
    ns = 1;
    return;
  }
  for (int t : {96, 64})
    for (int s : {4, 2, 1})
      if (cout % (t * s) == 0) {
        nt = t;
        ns = s;
        return;
      }
  nt = 64;
  ns = 1;
}

void check_frames(const char *op, const char *name, const at::Tensor &t,
                  const at::Tensor &x) {
  TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kBFloat16 &&
                  t.dim() == 5 && t.size(0) == 1 && t.size(1) == x.size(1) &&
                  t.size(3) == x.size(3) && t.size(4) == x.size(4) &&
                  t.is_contiguous(at::MemoryFormat::ChannelsLast3d),
              op, ": ", name,
              " must be a channels_last_3d bf16 [1, Cin, T, Hin, Win] tensor "
              "on x's device");
}

} // namespace

void conv3d_cl_fwd(const at::Tensor &x, const at::Tensor &w,
                   const std::optional<at::Tensor> &bias, at::Tensor &out,
                   int64_t kd, int64_t padding,
                   const std::optional<at::Tensor> &x_prev, int64_t zero_frames,
                   const std::optional<at::Tensor> &residual) {
  const char *op = "conv3d_cl_fwd";
  TORCH_CHECK(x.is_xpu(), op, ": x must be on XPU");
  TORCH_CHECK(is_xe3p_arch(x.device().index()), op,
              ": requires an Xe3P (CRI) device");
  TORCH_CHECK(kd == 1 || kd == 3, op, ": kd must be 1 or 3, got ", kd);
  TORCH_CHECK(padding == 0 || padding == 1, op,
              ": spatial padding must be 0 or 1, got ", padding);
  TORCH_CHECK(zero_frames >= 0, op, ": zero_frames must be >= 0");
  TORCH_CHECK(w.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              op, ": w and out must be bf16");
  TORCH_CHECK(
      x.dim() == 5 && out.dim() == 5 && x.size(0) == 1 && out.size(0) == 1, op,
      ": x and out must be 5-D [1, C, T, H, W] (fold frames into T for kd == "
      "1)");
  check_frames(op, "x", x, x);
  if (x_prev.has_value())
    check_frames(op, "x_prev", *x_prev, x);
  TORCH_CHECK(out.is_contiguous(at::MemoryFormat::ChannelsLast3d) &&
                  out.device() == x.device(),
              op, ": out must be channels_last_3d contiguous on x's device");
  const int64_t cin = x.size(1), cout = out.size(1),
                tp = x_prev.has_value() ? x_prev->size(2) : 0;
  const int64_t D = zero_frames + tp + x.size(2) - (kd - 1);
  const int64_t H = x.size(3) + 2 * padding - 2,
                W = x.size(4) + 2 * padding - 2;
  TORCH_CHECK(cin % 32 == 0, op, ": Cin must be a multiple of 32, got ", cin);
  TORCH_CHECK(cout >= 1, op, ": Cout must be positive");
  TORCH_CHECK(D >= 1 && H >= 1 && W >= 1, op,
              ": the input is smaller than the padded kernel extent");
  TORCH_CHECK(out.size(2) == D && out.size(3) == H && out.size(4) == W, op,
              ": out must be [1, Cout, ", D, ", ", H, ", ", W, "]");
  const int64_t ldw = std::max<int64_t>(32, (cout + 7) / 8 * 8);
  TORCH_CHECK(
      w.dim() == 2 && w.is_contiguous() && w.size(0) == kd * 9 * cin &&
          w.size(1) == ldw && w.device() == x.device(),
      op,
      ": w must be contiguous [kd*9*Cin, max(32, Cout rounded up to 8)] = [",
      kd * 9 * cin, ", ", ldw, "] (conv3d_cl_prepare_weight)");
  TORCH_CHECK(x.size(4) <= kMaxRows && w.size(0) <= kMaxRows, op,
              ": W or kd*9*Cin is above 2^24 - 1");
  TORCH_CHECK(cin * 2 <= kMaxBytes && ldw * 2 <= kMaxBytes, op,
              ": Cin or the packed weight width is 2^23 or more");
  TORCH_CHECK((zero_frames + tp + x.size(2)) * x.size(3) <= INT32_MAX &&
                  D * H <= INT32_MAX,
              op, ": too many frame rows");
  at::Tensor bias32;
  if (bias.has_value()) {
    TORCH_CHECK((bias->scalar_type() == at::kBFloat16 ||
                 bias->scalar_type() == at::kFloat) &&
                    bias->dim() == 1 && bias->size(0) == cout &&
                    bias->device() == x.device(),
                op, ": bias must be bf16 or fp32 [Cout]");
    bias32 = bias->to(at::kFloat).contiguous();
  }
  if (residual.has_value()) {
    TORCH_CHECK(
        residual->scalar_type() == at::kBFloat16 &&
            residual->sizes() == out.sizes() &&
            residual->is_contiguous(at::MemoryFormat::ChannelsLast3d) &&
            residual->device() == x.device(),
        op, ": residual must be a channels_last_3d bf16 tensor of out's shape");
  }
  // residual may be out itself (each element is read before it is written by
  // the same work-item), not a partial overlap.
  if (residual.has_value() && !residual->is_same(out))
    check_no_overlap(op, out, {&*residual});
  check_no_overlap(op, out, {&x, &w});
  if (x_prev.has_value())
    check_no_overlap(op, out, {&*x_prev});
  if (bias.has_value())
    check_no_overlap(op, out, {&*bias});
  auto &q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  auto bf = [](const at::Tensor &t) {
    return reinterpret_cast<const bf16 *>(t.data_ptr());
  };
  c3::Args a;
  a.x = bf(x);
  a.xp = x_prev.has_value() ? bf(*x_prev) : nullptr;
  a.w = bf(w);
  a.bias = bias.has_value() ? bias32.data_ptr<float>() : nullptr;
  a.r = residual.has_value() ? bf(*residual) : nullptr;
  a.y = reinterpret_cast<bf16 *>(out.data_ptr());
  a.D = int(D);
  a.Hin = int(x.size(3));
  a.Win = int(x.size(4));
  a.P = int(padding);
  a.Cin = int(cin);
  a.Cout = int(cout);
  a.ldw = int(ldw);
  a.Z = int(zero_frames);
  a.Tp = int(tp);
  int nt, ns;
  pick_block(int(cout), nt, ns);
#define CONV3D_CL_LAUNCH(NT, NS, KD)                                           \
  if (nt == NT && ns == NS && kd == KD)                                        \
    return c3::run<NT, NS, KD>(q, a);
  CONV3D_CL_CONFIGS(CONV3D_CL_LAUNCH)
#undef CONV3D_CL_LAUNCH
  TORCH_CHECK(false, op, ": no kernel for Cout ", cout, ", kd ", kd);
}

void conv3d_cf_fwd(const at::Tensor &x, const at::Tensor &w,
                   const std::optional<at::Tensor> &bias, at::Tensor &out,
                   int64_t kd, int64_t padding,
                   const std::optional<at::Tensor> &x_prev,
                   int64_t zero_frames) {
  const char *op = "conv3d_cf_fwd";
  TORCH_CHECK(x.is_xpu(), op, ": x must be on XPU");
  TORCH_CHECK(is_xe3p_arch(x.device().index()), op,
              ": requires an Xe3P (CRI) device");
  TORCH_CHECK(kd == 1 || kd == 3, op, ": kd must be 1 or 3, got ", kd);
  TORCH_CHECK(padding == 0 || padding == 1, op,
              ": spatial padding must be 0 or 1, got ", padding);
  TORCH_CHECK(zero_frames >= 0, op, ": zero_frames must be >= 0");
  TORCH_CHECK(w.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              op, ": w and out must be bf16");
  // [1, C, T, H, W] views: rows of a frame contiguous (strides W, 1); channel
  // and frame strides free (a contiguous NCDHW tensor, or a batch of NCHW
  // images seen as frames).
  auto check_cf = [&](const at::Tensor &t, const char *name, int64_t c) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kBFloat16 &&
                    t.dim() == 5 && t.size(0) == 1 && t.size(1) == c &&
                    t.stride(4) == 1 && t.stride(3) == t.size(4) &&
                    t.stride(1) >= 0 && t.stride(2) >= 0,
                op, ": ", name,
                " must be a bf16 [1, C, T, H, W] view with rows contiguous on "
                "x's device");
  };
  TORCH_CHECK(x.dim() == 5 && out.dim() == 5, op, ": x and out must be 5-D");
  check_cf(x, "x", x.size(1));
  check_cf(out, "out", out.size(1));
  if (x_prev.has_value()) {
    check_cf(*x_prev, "x_prev", x.size(1));
    TORCH_CHECK(x_prev->size(3) == x.size(3) && x_prev->size(4) == x.size(4),
                op, ": x_prev must match x in H, W");
  }
  const int64_t cin = x.size(1), cout = out.size(1),
                tp = x_prev.has_value() ? x_prev->size(2) : 0;
  const int64_t D = zero_frames + tp + x.size(2) - (kd - 1);
  const int64_t Hin = x.size(3), Win = x.size(4), H = Hin + 2 * padding - 2,
                W = Win + 2 * padding - 2;
  TORCH_CHECK(cin % 16 == 0, op, ": Cin must be a multiple of 16, got ", cin);
  TORCH_CHECK(D >= 1 && H >= 1 && W >= 1, op,
              ": the input is smaller than the padded kernel extent");
  TORCH_CHECK(out.size(2) == D && out.size(3) == H && out.size(4) == W, op,
              ": out must be [1, Cout, ", D, ", ", H, ", ", W, "]");
  const int64_t K = cin / 16 * kd * 9 * 16;
  TORCH_CHECK(
      w.dim() == 2 && w.is_contiguous() && w.size(0) == cout &&
          w.size(1) == K && w.device() == x.device(),
      op, ": w must be contiguous [Cout, kd*9*Cin] (conv3d_cf_prepare_weight)");
  TORCH_CHECK(K * 2 <= kMaxBytes && Win * 2 <= kMaxBytes && cout <= kMaxRows &&
                  cin <= kMaxRows,
              op,
              ": kd*9*Cin or W is 2^23 or more, or Cin / Cout is 2^24 or "
              "more");
  c3cf::CfStrides st{x.stride(1),
                     x.stride(2),
                     tp ? x_prev->stride(1) : 0,
                     tp ? x_prev->stride(2) : 0,
                     out.stride(1),
                     out.stride(2)};
  // Block-2D surfaces: channel strides (row pitch) a multiple of 16 bytes below
  // 2^24 bytes.
  for (int64_t cs : {st.x_cs, st.xp_cs, st.y_cs})
    TORCH_CHECK(cs * 2 % 16 == 0 && cs * 2 < (int64_t(1) << 24), op,
                ": a channel stride of x, x_prev or out is not a multiple of "
                "16 bytes below 16 MiB");
  auto addr = [](const at::Tensor &t) {
    return reinterpret_cast<intptr_t>(t.data_ptr());
  };
  if (padding == 1) {
    // The left halo of every input row must read as zeros: rows start 64-byte
    // aligned.
    bool ok = Win * 2 % 64 == 0 && addr(x) % 64 == 0 && st.x_fs * 2 % 64 == 0 &&
              st.x_cs * 2 % 64 == 0;
    if (tp)
      ok = ok && addr(*x_prev) % 64 == 0 && st.xp_fs * 2 % 64 == 0 &&
           st.xp_cs * 2 % 64 == 0;
    TORCH_CHECK(ok, op,
                ": with padding 1, input rows must start 64-byte aligned");
  } else {
    // All input rows must start at the same 4-byte parity (one tap shift
    // pattern per launch).
    bool ok = Win % 2 == 0 && st.x_fs % 2 == 0 && st.x_cs % 2 == 0;
    if (tp)
      ok = ok && ((addr(*x_prev) >> 1) & 1) == ((addr(x) >> 1) & 1) &&
           st.xp_fs % 2 == 0 && st.xp_cs % 2 == 0;
    TORCH_CHECK(
        ok, op,
        ": with padding 0, input rows must start at the same 4-byte parity");
  }
  at::Tensor bias32;
  if (bias.has_value()) {
    TORCH_CHECK((bias->scalar_type() == at::kBFloat16 ||
                 bias->scalar_type() == at::kFloat) &&
                    bias->dim() == 1 && bias->size(0) == cout &&
                    bias->device() == x.device(),
                op, ": bias must be bf16 or fp32 [Cout]");
    bias32 = bias->to(at::kFloat).contiguous();
  }
  check_no_overlap(op, out, {&x, &w});
  if (x_prev.has_value())
    check_no_overlap(op, out, {&*x_prev});
  if (bias.has_value())
    check_no_overlap(op, out, {&*bias});
  auto &q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  auto bf = [](const at::Tensor &t) {
    return reinterpret_cast<const bf16 *>(t.data_ptr());
  };
  c3::Args a;
  a.x = bf(x);
  a.xp = x_prev.has_value() ? bf(*x_prev) : nullptr;
  a.w = bf(w);
  a.bias = bias.has_value() ? bias32.data_ptr<float>() : nullptr;
  a.r = nullptr;
  a.y = reinterpret_cast<bf16 *>(out.data_ptr());
  a.D = int(D);
  a.Hin = int(Hin);
  a.Win = int(Win);
  a.P = int(padding);
  a.Cin = int(cin);
  a.Cout = int(cout);
  a.ldw = int(K);
  a.Z = int(zero_frames);
  a.Tp = int(tp);
  if (kd == 3)
    c3cf::run_cf<3>(q, a, st);
  else
    c3cf::run_cf<1>(q, a, st);
}

} // namespace FLASH_NAMESPACE

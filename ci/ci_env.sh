#!/bin/bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# temporary use CMake build for CI
export DEEPKLOX_BUILD_BACKEND=cmake

# select kernel group to reduce build time
export DEEPKLOX_ENABLED_KERNELS=sparse_mla_decode,sparse_mla_prefill,mha_prefill,mha_decode,mqa_logits,mhc,ihc,gated_mla_gemm,sageattn,bsa,router_gemm,moe_gemm,moe,activation,kda,norm,causal_conv1d,conv3d,gdn,qsa,hc,ple,kpool

# CI environment: small shapes + minimal build config.

# Build only the kernel groups and configs used by the unit tests.
# Tests use: head_dim=128, page_size=64, both varlen and non-varlen, both paged and non-paged.
export DEEPKLOX_MHA_HEAD_DIMS=128,256
# Every page size except 1024 (in "all"), which adds compile time and binary size.
export DEEPKLOX_MHA_PAGE_SIZES=16,32,64,128,256,512
export DEEPKLOX_MHA_VARLEN=all
export DEEPKLOX_MHA_PAGED=all

# SageAttention build scope - only the kernels the unit tests reach:
#   * V2 FP8/MXFP8, V3 pure, V3 Hybrid, V3 per-head hybrid (phhybrid),
#   * head_dim 64/128/256 for V2, fp16 + bf16.
# Keep this in sync with the parametrize tables in tests/test_sageattn*.py: a
# config left out of the build is a stub that raises "was not compiled", and
# the V2 test skips uncompiled configs on RuntimeError("was not compiled").
#
# V1 (INT8 QK + MXFP8 PV) is built so tests/test_sageattn.py exercises the
# quant/attend split and the fused entry in CI.
export DEEPKLOX_SAGEATTN_V1=1
export DEEPKLOX_SAGEATTN_V2=1
export DEEPKLOX_SAGEATTN_V3=1
export DEEPKLOX_SAGEATTN_V3_HYBRID=1
export DEEPKLOX_SAGEATTN_PHYBRID=1
# The V2 tests sweep head_dim 64/128/256.
export DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=64,128,256
export DEEPKLOX_SAGEATTN_DTYPES=fp16,bf16
export DEEPKLOX_SAGEATTN_V2_BACKENDS=fp8,mxfp8

# Build both Xe3P BSA precisions exercised by the reduced CI suite.
export DEEPKLOX_BSA=1

# Enable small-shape mode in tests (fewer parametrize combos).
export DEEPKLOX_KERNEL_TEST_SCOPE=ci


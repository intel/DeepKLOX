# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.26)

project(deepklox_native LANGUAGES CXX)

if(NOT CMAKE_GENERATOR MATCHES "Ninja")
  message(FATAL_ERROR "DeepKLOX's split SYCL build requires Ninja")
endif()

foreach(_required
        DEEPKLOX_OUTPUT_DIR
        DEEPKLOX_SOURCE_MANIFEST
        DEEPKLOX_TORCH_LIB_DIR
        DEEPKLOX_SYCL_HOME
        DEEPKLOX_SYCL_TLA_DIR
        DEEPKLOX_CXX11_ABI
        DEEPKLOX_COMPILE_JOBS
        DEEPKLOX_HEAVY_COMPILE_JOBS
        DEEPKLOX_PARALLEL_LINKS
        DEEPKLOX_LINK_JOBS
        DEEPKLOX_GRF_SIZE
        DEEPKLOX_USE_LEGACY_GRF_MODE
        DEEPKLOX_AOT_DEVICE)
  if(NOT DEFINED ${_required} OR "${${_required}}" STREQUAL "")
    message(FATAL_ERROR "Missing required CMake variable: ${_required}")
  endif()
endforeach()

include("${DEEPKLOX_SOURCE_MANIFEST}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set_property(
  GLOBAL PROPERTY JOB_POOLS
                  deepklox_compile=${DEEPKLOX_COMPILE_JOBS}
                  deepklox_link=${DEEPKLOX_PARALLEL_LINKS})
set(DEEPKLOX_HEAVY_COMPILE_POOL deepklox_compile)
if(DEEPKLOX_HEAVY_COMPILE_JOBS GREATER 0)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS
                                      deepklox_heavy_compile=${DEEPKLOX_HEAVY_COMPILE_JOBS})
  set(DEEPKLOX_HEAVY_COMPILE_POOL deepklox_heavy_compile)
endif()
# DEEPKLOX_MHA_COMPILE_TIERS lists the non-empty MHA kernel tiers (source manifest).
# DEEPKLOX_MHA_HEAVY_JOBS=0 compiles the heavy tier in the light pool.
if(DEEPKLOX_MHA_COMPILE_TIERS)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS deepklox_mha_light=${DEEPKLOX_MHA_LIGHT_JOBS})
  set(DEEPKLOX_MHA_LIGHT_POOL deepklox_mha_light)
  set(DEEPKLOX_MHA_HEAVY_POOL deepklox_mha_light)
  if("heavy" IN_LIST DEEPKLOX_MHA_COMPILE_TIERS AND DEEPKLOX_MHA_HEAVY_JOBS GREATER 0)
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS
                                        deepklox_mha_heavy=${DEEPKLOX_MHA_HEAVY_JOBS})
    set(DEEPKLOX_MHA_HEAVY_POOL deepklox_mha_heavy)
  endif()
endif()

set(DEEPKLOX_COMMON_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/build/generated"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/gdn"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/gdn/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/gdn/xe_3"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/compat/mkl_shim"
    "${DEEPKLOX_SYCL_TLA_DIR}/include"
    "${DEEPKLOX_SYCL_TLA_DIR}/tools/util/include"
    "${DEEPKLOX_SYCL_TLA_DIR}/applications"
    "${DEEPKLOX_SYCL_TLA_DIR}/examples"
    "${DEEPKLOX_SYCL_TLA_DIR}/examples/common"
    ${DEEPKLOX_TORCH_INCLUDE_DIRS}
    "${DEEPKLOX_SYCL_HOME}/include"
    "${DEEPKLOX_SYCL_HOME}/include/sycl")

# Family-private include roots, added after the common ones. MHA headers include each other
# relative to csrc/mha/xe_3 (e.g. "mha_fwd_api.hpp", "utils/mha_port.hpp").
set(DEEPKLOX_MHA_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/mha/xe_3")
# SageAttention reuses the MHA headers, which need the MHA include root. Its generated
# instantiations are currently classified into the core family, so core needs it too.
set(DEEPKLOX_SAGE_ATTN_INCLUDE_DIRS ${DEEPKLOX_MHA_INCLUDE_DIRS})
set(DEEPKLOX_CORE_INCLUDE_DIRS ${DEEPKLOX_MHA_INCLUDE_DIRS})

function(deepklox_find_library out_var name)
  find_library(
    _library_${name}
    NAMES ${name}
      PATHS ${DEEPKLOX_LIBRARY_DIRS} "${DEEPKLOX_TORCH_LIB_DIR}"
        "${DEEPKLOX_SYCL_HOME}/lib" "${DEEPKLOX_SYCL_HOME}/lib64"
        "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
    REQUIRED)
  set(${out_var}
      "${_library_${name}}"
      PARENT_SCOPE)
endfunction()

deepklox_find_library(DEEPKLOX_LIB_C10 c10)
deepklox_find_library(DEEPKLOX_LIB_C10_XPU c10_xpu)
deepklox_find_library(DEEPKLOX_LIB_TORCH torch)
deepklox_find_library(DEEPKLOX_LIB_TORCH_CPU torch_cpu)
deepklox_find_library(DEEPKLOX_LIB_TORCH_XPU torch_xpu)
deepklox_find_library(DEEPKLOX_LIB_SYCL sycl)

set(DEEPKLOX_RUNTIME_LIBRARIES
    ${DEEPKLOX_LIB_C10}
    ${DEEPKLOX_LIB_C10_XPU}
    ${DEEPKLOX_LIB_TORCH}
    ${DEEPKLOX_LIB_TORCH_CPU}
    ${DEEPKLOX_LIB_TORCH_XPU}
    ${DEEPKLOX_LIB_SYCL})

function(deepklox_resolve_sources out_var)
  set(_resolved)
  foreach(_source IN LISTS ARGN)
    if(IS_ABSOLUTE "${_source}")
      list(APPEND _resolved "${_source}")
    else()
      list(APPEND _resolved "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
    endif()
  endforeach()
  set(${out_var}
      "${_resolved}"
      PARENT_SCOPE)
endfunction()

function(deepklox_configure_common target)
  target_include_directories(${target} PRIVATE ${DEEPKLOX_COMMON_INCLUDE_DIRS})
  target_compile_definitions(
    ${target}
    PRIVATE ${DEEPKLOX_COMPILE_DEFINITIONS}
            _GLIBCXX_USE_CXX11_ABI=${DEEPKLOX_CXX11_ABI})
  target_compile_options(
    ${target}
    PRIVATE -O3 -DNDEBUG -g0 -ftemplate-backtrace-limit=0
            -fdiagnostics-color=always)
  set_property(TARGET ${target} PROPERTY JOB_POOL_COMPILE deepklox_compile)
endfunction()

set(DEEPKLOX_FAMILY_TARGETS)

function(deepklox_add_family family)
  string(TOUPPER "${family}" _family_upper)
  set(_sycl_var "DEEPKLOX_${_family_upper}_SYCL_SOURCES")
  set(_heavy_sycl_var "DEEPKLOX_${_family_upper}_HEAVY_SYCL_SOURCES")
  set(_host_var "DEEPKLOX_${_family_upper}_HOST_SOURCES")
  set(_tiers)
  if(family STREQUAL "mha")
    set(_tiers ${DEEPKLOX_MHA_COMPILE_TIERS})
  endif()
  if("${${_sycl_var}}" STREQUAL "" AND "${${_heavy_sycl_var}}" STREQUAL "" AND "${${_host_var}}" STREQUAL "" AND NOT _tiers)
    return()
  endif()

  deepklox_resolve_sources(_sycl_sources ${${_sycl_var}})
  deepklox_resolve_sources(_heavy_sycl_sources ${${_heavy_sycl_var}})
  deepklox_resolve_sources(_host_sources ${${_host_var}})
  set(_target "deepklox_${family}")
  set(_family_include_dirs ${DEEPKLOX_${_family_upper}_INCLUDE_DIRS})

  if(_host_sources)
    add_library(${_target}_host OBJECT ${_host_sources})
    deepklox_configure_common(${_target}_host)
    target_include_directories(${_target}_host PRIVATE ${_family_include_dirs})
  endif()

  if(_heavy_sycl_sources)
    add_library(${_target}_heavy_compile OBJECT ${_heavy_sycl_sources})
    deepklox_configure_common(${_target}_heavy_compile)
    target_include_directories(${_target}_heavy_compile PRIVATE ${_family_include_dirs})
    target_compile_options(
      ${_target}_heavy_compile
      PRIVATE -fsycl
              -fsycl-targets=spir64_gen
              -fno-sycl-instrument-device-code)
    set_property(TARGET ${_target}_heavy_compile PROPERTY JOB_POOL_COMPILE ${DEEPKLOX_HEAVY_COMPILE_POOL})
  endif()

  add_library(${_target} SHARED ${_sycl_sources})
  if(_host_sources)
    target_sources(${_target} PRIVATE $<TARGET_OBJECTS:${_target}_host>)
  endif()
  if(_heavy_sycl_sources)
    target_sources(${_target} PRIVATE $<TARGET_OBJECTS:${_target}_heavy_compile>)
  endif()
  deepklox_configure_common(${_target})
  target_include_directories(${_target} PRIVATE ${_family_include_dirs})
  target_compile_options(
    ${_target}
    PRIVATE -fsycl
            -fsycl-targets=spir64_gen
            -fno-sycl-instrument-device-code)
  # Same flags as ${_target}; only the compile job pool differs.
  foreach(_tier IN LISTS _tiers)
    string(TOUPPER "${_tier}" _tier_upper)
    deepklox_resolve_sources(_tier_sources ${DEEPKLOX_MHA_${_tier_upper}_SOURCES})
    add_library(${_target}_${_tier} OBJECT ${_tier_sources})
    deepklox_configure_common(${_target}_${_tier})
    target_include_directories(${_target}_${_tier} PRIVATE ${_family_include_dirs})
    target_compile_options(
      ${_target}_${_tier}
      PRIVATE -fsycl
              -fsycl-targets=spir64_gen
              -fno-sycl-instrument-device-code)
    set_property(TARGET ${_target}_${_tier}
                 PROPERTY JOB_POOL_COMPILE ${DEEPKLOX_MHA_${_tier_upper}_POOL})
    target_sources(${_target} PRIVATE $<TARGET_OBJECTS:${_target}_${_tier}>)
  endforeach()
  target_link_options(
    ${_target}
    PRIVATE -fsycl
            -fPIC
            -fsycl-targets=spir64_gen
            -fno-sycl-instrument-device-code
            --offload-compress
            -fsycl-max-parallel-link-jobs=${DEEPKLOX_LINK_JOBS}
            "SHELL:-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_KHR_bfloat16,+SPV_INTEL_float4,+SPV_INTEL_sigmoid"
            "SHELL:-Xs '-device ${DEEPKLOX_AOT_DEVICE}'")
  if(DEEPKLOX_USE_LEGACY_GRF_MODE)
    target_link_options(
      ${_target} PRIVATE
      "SHELL:-Xs '-internal_options -cl-intel-${DEEPKLOX_GRF_SIZE}-GRF-per-thread'")
  endif()
  if(DEEPKLOX_PRINT_GRF_USAGE)
    target_link_options(
      ${_target} PRIVATE
      "SHELL:-Xs '-options -cl-intel-print-grf-usage'")
  endif()
  if(NOT "${DEEPKLOX_IGC_VECTOR_ALIAS_BB_THRESHOLD}" STREQUAL "")
    target_link_options(
      ${_target}
      PRIVATE
        "SHELL:-Xs '-options -igc_opts VectorAliasBBThreshold=${DEEPKLOX_IGC_VECTOR_ALIAS_BB_THRESHOLD}'"
    )
  endif()
  target_link_libraries(${_target} PRIVATE ${DEEPKLOX_RUNTIME_LIBRARIES})
  set_target_properties(
    ${_target}
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${DEEPKLOX_OUTPUT_DIR}"
               BUILD_RPATH "$ORIGIN"
               INSTALL_RPATH "$ORIGIN"
               JOB_POOL_LINK deepklox_link)
  list(APPEND DEEPKLOX_FAMILY_TARGETS ${_target})
  set(DEEPKLOX_FAMILY_TARGETS
      "${DEEPKLOX_FAMILY_TARGETS}"
      PARENT_SCOPE)
endfunction()

# Keep this list synchronized with DEEPKLOX_CMAKE_FAMILIES in setup.py.
foreach(_family mha sparse_attn sage_attn linear moe_gemm core)
  deepklox_add_family(${_family})
endforeach()

# Every compile outside the MHA pools (other families and the non-tier MHA sources) runs after
# the MHA kernels so its memory never adds to the pools.
# Ninja orders compiles only on a utility target that depends on the objects themselves.
set(_mha_kernel_objects)
foreach(_tier light heavy)
  if(TARGET deepklox_mha_${_tier})
    list(APPEND _mha_kernel_objects $<TARGET_OBJECTS:deepklox_mha_${_tier}>)
  endif()
endforeach()
if(_mha_kernel_objects)
  add_custom_target(deepklox_mha_kernels DEPENDS ${_mha_kernel_objects})
  foreach(_target IN LISTS DEEPKLOX_FAMILY_TARGETS)
    add_dependencies(${_target} deepklox_mha_kernels)
    if(TARGET ${_target}_host)
      add_dependencies(${_target}_host deepklox_mha_kernels)
    endif()
    if(TARGET ${_target}_heavy_compile)
      add_dependencies(${_target}_heavy_compile deepklox_mha_kernels)
    endif()
  endforeach()
endif()

if(TARGET deepklox_mha)
  # Rotate acc0..acc7 across the mad -> math.exp pairs in the Xe3p FP8 Q16xK64
  # softmax ring so IGC does not serialize all exp inputs through acc0.
  target_link_options(
    deepklox_mha PRIVATE
    -Xs "-options \"-igc_opts 'VISAOptions=-roundRobinAccSub'\"")
endif()

add_library(deepklox_ops SHARED csrc/torch_bindings.cpp)
deepklox_configure_common(deepklox_ops)
target_link_libraries(
  deepklox_ops PRIVATE ${DEEPKLOX_FAMILY_TARGETS} ${DEEPKLOX_RUNTIME_LIBRARIES})
set_target_properties(
  deepklox_ops
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${DEEPKLOX_OUTPUT_DIR}"
             BUILD_RPATH "$ORIGIN"
             INSTALL_RPATH "$ORIGIN"
             JOB_POOL_LINK deepklox_link)

add_custom_target(deepklox_all DEPENDS deepklox_ops ${DEEPKLOX_FAMILY_TARGETS})

message(STATUS "DeepKLOX family targets: ${DEEPKLOX_FAMILY_TARGETS}")
message(STATUS "DeepKLOX output directory: ${DEEPKLOX_OUTPUT_DIR}")
message(STATUS "DeepKLOX link topology: ${DEEPKLOX_PARALLEL_LINKS} x ${DEEPKLOX_LINK_JOBS}")

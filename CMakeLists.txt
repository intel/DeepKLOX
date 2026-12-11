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
        DEEPKLOX_PYTHON_EXECUTABLE
        DEEPKLOX_PYTHON_INCLUDE_DIRS
        DEEPKLOX_EXTENSION_SUFFIX
        DEEPKLOX_TORCH_LIB_DIR
        DEEPKLOX_SYCL_HOME
        DEEPKLOX_SYCL_TLA_DIR
        DEEPKLOX_CXX11_ABI
        DEEPKLOX_COMPILE_JOBS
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

set(Python_EXECUTABLE "${DEEPKLOX_PYTHON_EXECUTABLE}")
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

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
    ${DEEPKLOX_PYTHON_INCLUDE_DIRS}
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
deepklox_find_library(DEEPKLOX_LIB_TORCH_PYTHON torch_python)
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
            TORCH_API_INCLUDE_EXTENSION_H
          TORCH_EXTENSION_NAME=_C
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
  set(_host_var "DEEPKLOX_${_family_upper}_HOST_SOURCES")
  if("${${_sycl_var}}" STREQUAL "" AND "${${_host_var}}" STREQUAL "")
    return()
  endif()

  deepklox_resolve_sources(_sycl_sources ${${_sycl_var}})
  deepklox_resolve_sources(_host_sources ${${_host_var}})
  set(_target "deepklox_${family}")
  set(_family_include_dirs ${DEEPKLOX_${_family_upper}_INCLUDE_DIRS})

  if(_host_sources)
    add_library(${_target}_host OBJECT ${_host_sources})
    deepklox_configure_common(${_target}_host)
    target_include_directories(${_target}_host PRIVATE ${_family_include_dirs})
  endif()

  add_library(${_target} SHARED ${_sycl_sources})
  if(_host_sources)
    target_sources(${_target} PRIVATE $<TARGET_OBJECTS:${_target}_host>)
  endif()
  deepklox_configure_common(${_target})
  target_include_directories(${_target} PRIVATE ${_family_include_dirs})
  target_compile_options(
    ${_target}
    PRIVATE -fsycl
            -fsycl-targets=spir64_gen
            -fno-sycl-instrument-device-code)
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

add_library(_C MODULE "${CMAKE_CURRENT_SOURCE_DIR}/csrc/flash_api.cpp")
deepklox_configure_common(_C)
target_link_libraries(
  _C PRIVATE ${DEEPKLOX_FAMILY_TARGETS} ${DEEPKLOX_RUNTIME_LIBRARIES}
             ${DEEPKLOX_LIB_TORCH_PYTHON})
set_target_properties(
  _C
  PROPERTIES PREFIX ""
             SUFFIX "${DEEPKLOX_EXTENSION_SUFFIX}"
             LIBRARY_OUTPUT_DIRECTORY "${DEEPKLOX_OUTPUT_DIR}"
             BUILD_RPATH "$ORIGIN"
             INSTALL_RPATH "$ORIGIN"
             JOB_POOL_LINK deepklox_link)

add_custom_target(deepklox_all DEPENDS _C ${DEEPKLOX_FAMILY_TARGETS})

message(STATUS "DeepKLOX family targets: ${DEEPKLOX_FAMILY_TARGETS}")
message(STATUS "DeepKLOX output directory: ${DEEPKLOX_OUTPUT_DIR}")
message(STATUS "DeepKLOX link topology: ${DEEPKLOX_PARALLEL_LINKS} x ${DEEPKLOX_LINK_JOBS}")

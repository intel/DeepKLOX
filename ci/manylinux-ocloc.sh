#!/bin/sh
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
exec /opt/public-igc/lib/ld-linux-x86-64.so.2 \
    --library-path /opt/public-igc/lib \
    /opt/public-igc/bin/ocloc "$@"
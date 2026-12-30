#!/usr/bin/env bash
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
if [[ ${RVSP_TEST_VECTOR:-true} == false ]]; then
    cpu='rv64,v=false'
else
    cpu="rv64,v=true,vlen=${RVSP_TEST_VLEN:-128},elen=64,vext_spec=v1.0"
fi
exec "${QEMU_RISCV64:-qemu-riscv64}" -L "${RVSP_TEST_SYSROOT:-/usr/riscv64-linux-gnu}" -cpu "$cpu" "$@"

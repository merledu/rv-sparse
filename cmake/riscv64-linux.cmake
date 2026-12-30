# SPDX-License-Identifier: GPL-3.0-only
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
if(NOT DEFINED CMAKE_C_COMPILER)
    set(CMAKE_C_COMPILER riscv64-linux-gnu-gcc)
endif()
if(NOT DEFINED CMAKE_AR)
    set(CMAKE_AR riscv64-linux-gnu-ar)
endif()
set(CMAKE_C_FLAGS_INIT "-march=rv64gc -mabi=lp64d")
# Override the emulator and sysroot to suit the installation.
set(CMAKE_CROSSCOMPILING_EMULATOR
    bash;${CMAKE_CURRENT_LIST_DIR}/../tools/qemu_rvv.sh
    CACHE STRING "Functional emulator (never use for performance claims)")

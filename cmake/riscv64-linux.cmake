# SPDX-License-Identifier: GPL-3.0-only
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_C_COMPILER riscv64-linux-gnu-gcc)
set(CMAKE_AR riscv64-linux-gnu-ar)
set(CMAKE_C_FLAGS_INIT "-march=rv64gc -mabi=lp64d")
# Override the emulator and sysroot to suit the installation.
set(CMAKE_CROSSCOMPILING_EMULATOR
    qemu-riscv64;-L;/usr/riscv64-linux-gnu;-cpu;rv64,v=true,vlen=128,elen=64
    CACHE STRING "Functional emulator (never use for performance claims)")

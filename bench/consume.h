/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_BENCH_CONSUME_H
#define RVSP_BENCH_CONSUME_H
#if !defined(__GNUC__) && !defined(__clang__)
#error "Benchmark compiler barriers currently require GCC or Clang"
#endif
static inline void rvsp_bench_consume(const void *pointer)
{
    /* The compiler must expose ALL output stores at each batch iteration.
     * A volatile checksum of one entry alone may permit dead-store removal
     * of other rows under LTO. This emits no CPU instruction. */
    __asm__ __volatile__("" : : "r"(pointer) : "memory");
}
#endif

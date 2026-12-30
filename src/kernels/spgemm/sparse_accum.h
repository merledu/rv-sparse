/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_SPARSE_ACCUM_H
#define RVSP_SPARSE_ACCUM_H
#include <stdint.h>
#include <stddef.h>
typedef struct { int32_t col, pos, end, ap; } rvsp_heap_node_t;

static inline int rvsp_heap_less(rvsp_heap_node_t a, rvsp_heap_node_t b)
{
    return a.col < b.col || (a.col == b.col && a.ap < b.ap);
}
static inline void rvsp_heap_down(rvsp_heap_node_t *heap, int32_t n, int32_t root)
{
    const rvsp_heap_node_t item = heap[root];
    while (root < n / 2) {
        int32_t child = root * 2 + 1;
        if (child + 1 < n && rvsp_heap_less(heap[child + 1], heap[child]))
            ++child;
        if (!rvsp_heap_less(heap[child], item))
            break;
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = item;
}
static inline size_t rvsp_hash_slot(int32_t col, size_t mask)
{
    return ((uint32_t)col * UINT32_C(2654435761)) & mask;
}
static inline size_t rvsp_hash_find(const int32_t *keys, size_t mask, int32_t col)
{
    size_t slot = rvsp_hash_slot(col, mask);
    while (keys[slot] != -1 && keys[slot] != col)
        slot = (slot + 1) & mask;
    return slot;
}
#endif

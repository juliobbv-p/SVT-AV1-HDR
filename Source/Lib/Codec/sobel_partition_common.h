/* SPDX-License-Identifier: BSD-2-Clause */
#ifndef SVT_SOBEL_PARTITION_COMMON_H
#define SVT_SOBEL_PARTITION_COMMON_H

#include <assert.h>
#include <string.h>

#include "intra_classifier.h"
#include "sobel_partition.h"

enum { XX, XY, YY, XSUM, YSUM, SUM, SUM2, COUNT, HOG };

static INLINE void sobel_gradient(const uint8_t* t, const uint8_t* m, const uint8_t* b, int left, int x, int right,
                                  int* dx, int* dy) {
    *dx = (t[right] - t[left] + 2 * (m[right] - m[left]) + b[right] - b[left]) / 4;
    *dy = (b[left] - t[left] + 2 * (b[x] - t[x]) + b[right] - t[right]) / 4;
}

static INLINE void sobel_partition_reset_map(SobelPartitionMap* map, int size) {
    assert(size >= 4 && size <= SOBEL_PARTITION_MAX_SIZE && !(size & (size - 1)));
    map->size = size;
    // The first cost query clears the square and layout caches
    map->cached_qstep = 0;
    memset(map->structure_state, 0, sizeof(map->structure_state));
    memset(map->prefix[0], 0, sizeof(map->prefix[0]));
}

static INLINE void sobel_partition_accumulate_cell(SobelPartitionMap* map, int cy, int cx,
                                                   int32_t       row[SOBEL_PARTITION_TERMS],
                                                   const int32_t cell[SOBEL_PARTITION_TERMS]) {
    for (int k = 0; k < SOBEL_PARTITION_TERMS; ++k) {
        row[k] += cell[k];
        map->prefix[cy + 1][cx + 1][k] = map->prefix[cy][cx + 1][k] + row[k];
    }
}

#endif

/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

#ifndef SVT_AV1_PSY_ENERGY_CACHE_H_
#define SVT_AV1_PSY_ENERGY_CACHE_H_

#include <stdint.h>

// The input stays fixed during block search. NULL marks an empty cache.
typedef struct PsyEnergyCache {
    const uint16_t* input;
    uint32_t        stride;
    uint16_t        width, height;
    // Store the four 8x8 energies of a 16x16 group together for one vector load.
    int32_t energy[256];
} PsyEnergyCache;

#endif // SVT_AV1_PSY_ENERGY_CACHE_H_

/*
 * Copyright (c) 2023, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#ifndef WARP_FILTER_NEON_H_
#define WARP_FILTER_NEON_H_

#include <arm_neon.h>
#include "definitions.h"
#include "transpose_neon.h"
#include "warped_motion.h"

static AOM_FORCE_INLINE int warp_filter_offset(int phase) {
    return phase + (1 << (WARPEDDIFF_PREC_BITS - 1)) + (WARPEDPIXEL_PREC_SHIFTS << WARPEDDIFF_PREC_BITS);
}

// Each vector contains two adjacent 8-tap windows.
DECLARE_ALIGNED(16, static const uint8_t, warp_pair_perm[4][16]) = {
    {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 8},
    {2, 3, 4, 5, 6, 7, 8, 9, 3, 4, 5, 6, 7, 8, 9, 10},
    {4, 5, 6, 7, 8, 9, 10, 11, 5, 6, 7, 8, 9, 10, 11, 12},
    {6, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 14},
};

static AOM_FORCE_INLINE int16x8_t warp_filter(int offset, int stride, int n) {
    return vld1q_s16(svt_aom_warped_filter[(offset + n * stride) >> WARPEDDIFF_PREC_BITS]);
}

// All taps fit in signed bytes.
static AOM_FORCE_INLINE int8x16_t warp_filter_pair(int offset, int stride, int n) {
    return vcombine_s8(vmovn_s16(warp_filter(offset, stride, n)), vmovn_s16(warp_filter(offset, stride, n + 1)));
}

static AOM_FORCE_INLINE void warp_vertical_8x1_neon(const int16x8_t* src, int32x4_t* res_low, int32x4_t* res_high,
                                                    int sy, int gamma) {
    // Transpose from one filter per output pixel to one vector per source row.
    int16x8_t filters[8], taps[8];
    for (int x = 0; x < 8; x++) {
        filters[x] = warp_filter(sy, gamma, x);
    }
    transpose_arrays_s16_8x8(filters, taps);

    int32x4_t lo = vmull_s16(vget_low_s16(src[0]), vget_low_s16(taps[0]));
    int32x4_t hi = vmull_high_s16(src[0], taps[0]);
    for (int t = 1; t < 8; t++) {
        lo = vmlal_s16(lo, vget_low_s16(src[t]), vget_low_s16(taps[t]));
        hi = vmlal_high_s16(hi, src[t], taps[t]);
    }
    *res_low  = lo;
    *res_high = hi;
}

#endif // WARP_FILTER_NEON_H_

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

#include "definitions.h"
#if CONFIG_ENABLE_HIGH_BIT_DEPTH && HAVE_NEON_I8MM
#include <arm_neon.h>
#include "common_dsp_rtcd.h"
#include "highbd_warp_plane_neon.h"
#include "mem_neon.h"
#include "sum_neon.h"
#include "transpose_neon.h"
#include "highbd_warp_plane_neon_kernels.h"

static AOM_FORCE_INLINE int16x8_t horizontal_filter_8x1_i8mm(uint8x16_t hi, uint8x16_t lo, int sx, int alpha) {
    const int32x4_t bias   = vreinterpretq_s32_u64(vdupq_n_u64(1 << (10 + FILTER_BITS - 1 - 8)));
    const int       offset = warp_filter_offset(sx);
    int32x4_t       sum[4];
    for (int i = 0; i < 4; ++i) {
        const int8x16_t  f    = warp_filter_pair(offset, alpha, 2 * i);
        const uint8x16_t idx  = vld1q_u8(warp_pair_perm[i]);
        const int32x4_t  high = vusdotq_s32(bias, vqtbl1q_u8(hi, idx), f);
        sum[i]                = vusdotq_s32(vshlq_n_s32(high, 8), vqtbl1q_u8(lo, idx), f);
    }
    const int32x4_t first = vpaddq_s32(sum[0], sum[1]);
    const int32x4_t last  = vpaddq_s32(sum[2], sum[3]);
    return vcombine_s16(vrshrn_n_s32(first, ROUND0_BITS), vrshrn_n_s32(last, ROUND0_BITS));
}

static AOM_FORCE_INLINE void warp_affine_horizontal_i8mm(const uint16_t* samples, int width, int height, int stride,
                                                         int p_width, int16_t alpha, int16_t beta, int iy4, int sx4,
                                                         int ix4, int16x8_t tmp[], int bd) {
    (void)p_width;
    assert(bd == 10);
    (void)bd;
    if (ix4 <= -7 || ix4 >= width + 6) {
        const int ix = ix4 <= -7 ? 0 : width - 1;
        for (int k = 0; k < 15; ++k) {
            const int iy    = clamp(iy4 + k - 7, 0, height - 1);
            const int value = samples[iy * stride + ix];
            tmp[k]          = vdupq_n_s16((1 << (10 + FILTER_BITS - ROUND0_BITS - 1)) +
                                 value * (1 << (FILTER_BITS - ROUND0_BITS)));
        }
        return;
    }
#define WARP_I8MM_ROWS(phase, shear)                                                                   \
    do {                                                                                               \
        for (int k = 0; k < 15; ++k) {                                                                 \
            const int          iy  = clamp(iy4 + k - 7, 0, height - 1);                                \
            const uint8x16x2_t row = vld2q_u8((const uint8_t*)(samples + iy * stride + ix4 - 7));      \
            tmp[k]                 = horizontal_filter_8x1_i8mm(row.val[1], row.val[0], phase, shear); \
        }                                                                                              \
    } while (0)
    if (!beta) {
        if (!alpha) {
            WARP_I8MM_ROWS(sx4, 0);
        } else {
            WARP_I8MM_ROWS(sx4, alpha);
        }
    } else {
        if (!alpha) {
            WARP_I8MM_ROWS(sx4 + beta * (k - 3), 0);
        } else {
            WARP_I8MM_ROWS(sx4 + beta * (k - 3), alpha);
        }
    }
#undef WARP_I8MM_ROWS
}

void svt_av1_highbd_warp_affine_neon_i8mm(const int32_t* mat, const uint16_t* samples, int width, int height,
                                          int stride, uint16_t* pred, int p_col, int p_row, int p_width, int p_height,
                                          int p_stride, int subsampling_x, int subsampling_y, int bd,
                                          ConvolveParams* conv_params, int16_t alpha, int16_t beta, int16_t gamma,
                                          int16_t delta) {
    // The encoder uses eight-wide tiles. Preserve the general NEON API for other inputs.
    if (bd != 10 || p_width == 4) {
        svt_av1_highbd_warp_affine_neon(mat,
                                        samples,
                                        width,
                                        height,
                                        stride,
                                        pred,
                                        p_col,
                                        p_row,
                                        p_width,
                                        p_height,
                                        p_stride,
                                        subsampling_x,
                                        subsampling_y,
                                        bd,
                                        conv_params,
                                        alpha,
                                        beta,
                                        gamma,
                                        delta);
        return;
    }

    highbd_warp_affine_common(mat,
                              samples,
                              width,
                              height,
                              stride,
                              pred,
                              p_col,
                              p_row,
                              p_width,
                              p_height,
                              p_stride,
                              subsampling_x,
                              subsampling_y,
                              bd,
                              conv_params,
                              alpha,
                              beta,
                              gamma,
                              delta,
                              warp_affine_horizontal_i8mm);
}

#endif // CONFIG_ENABLE_HIGH_BIT_DEPTH && HAVE_NEON_I8MM

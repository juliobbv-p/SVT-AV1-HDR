/*
 * Copyright (c) 2024, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#ifndef HIGHBD_CONVOLVE_NEON_H_
#define HIGHBD_CONVOLVE_NEON_H_

#include "highbd_jnt_convolve_neon.h"
#include "highbd_10_convolve_neon.h"

// The input starts at the first active tap for 4- and 6-tap filters.
static AOM_FORCE_INLINE int32x4_t highbd_mac4(const int16x4_t* s, int16x8_t filter, int32x4_t sum, int taps) {
    const int16x4_t a     = vget_low_s16(filter);
    const int16x4_t b     = vget_high_s16(filter);
    const int       start = taps / 2 - 2;
    if (taps == 8) {
        sum = vmlal_lane_s16(sum, s[0], a, 0);
    }
    if (taps >= 6) {
        sum = vmlal_lane_s16(sum, s[start - 1], a, 1);
    }
    sum = vmlal_lane_s16(sum, s[start], a, 2);
    sum = vmlal_lane_s16(sum, s[start + 1], a, 3);
    sum = vmlal_lane_s16(sum, s[start + 2], b, 0);
    sum = vmlal_lane_s16(sum, s[start + 3], b, 1);
    if (taps >= 6) {
        sum = vmlal_lane_s16(sum, s[start + 4], b, 2);
    }
    if (taps == 8) {
        sum = vmlal_lane_s16(sum, s[7], b, 3);
    }
    return sum;
}

typedef enum {
    HBD_FIRST_PASS,
    HBD_SINGLE_1D,
    HBD_SINGLE_2D,
    HBD_COMPOUND_2D,
    HBD_DUAL_1D,
    HBD_DUAL_2D
} HighbdFilterPass;

static AOM_FORCE_INLINE bool highbd_dual(HighbdFilterPass pass) {
    return pass == HBD_DUAL_1D || pass == HBD_DUAL_2D;
}

static AOM_FORCE_INLINE uint16x4_t highbd_convolve_4(const int16x4_t* s, int16x8_t filter, int32x4_t offset, int taps,
                                                     HighbdFilterPass pass, int bd, uint16x4_t* compound) {
    const int32x4_t sum = highbd_mac4(s, filter, offset, taps);
    if (pass == HBD_FIRST_PASS) {
        return vqshrun_n_s32(sum, ROUND0_BITS);
    }
    if (pass == HBD_COMPOUND_2D) {
        return vqrshrun_n_s32(sum, COMPOUND_ROUND1_BITS);
    }
    const bool two_d = pass == HBD_SINGLE_2D || pass == HBD_DUAL_2D;
    if (highbd_dual(pass)) {
        const int16x4_t mid = two_d ? vrshrn_n_s32(sum, COMPOUND_ROUND1_BITS) : vrshrn_n_s32(sum, ROUND0_BITS);
        *compound           = vreinterpret_u16_s16(vadd_s16(mid, vdup_n_s16(HBD10_CMP_OFFSET)));
    }
    const uint16x4_t pix = two_d ? vqrshrun_n_s32(sum, 2 * FILTER_BITS - ROUND0_BITS)
                                 : vqrshrun_n_s32(sum, FILTER_BITS);
    return vmin_u16(pix, vdup_n_u16((1 << bd) - 1));
}

static AOM_FORCE_INLINE uint16x8_t highbd_convolve_8(const int16x8_t* s, int16x8_t filter, int32x4_t sum, int taps,
                                                     HighbdFilterPass pass, int bd, uint16x8_t* compound) {
    int16x4_t lo[8], hi[8];
    for (int i = 0; i < taps; i++) {
        lo[i] = vget_low_s16(s[i]);
        hi[i] = vget_high_s16(s[i]);
    }
    uint16x4_t       c0, c1;
    const uint16x4_t p0 = highbd_convolve_4(lo, filter, sum, taps, pass, bd, &c0);
    const uint16x4_t p1 = highbd_convolve_4(hi, filter, sum, taps, pass, bd, &c1);
    if (highbd_dual(pass)) {
        *compound = vcombine_u16(c0, c1);
    }
    return vcombine_u16(p0, p1);
}

static AOM_FORCE_INLINE void highbd_filter_row_block(const uint16_t* src, int ss, uint16_t* dst, int ds, int w, int h,
                                                     const int16_t* filter, int offset, int taps, HighbdFilterPass pass,
                                                     int bd) {
    const int16x8_t f   = vld1q_s16(filter);
    const int32x4_t sum = vdupq_n_s32(offset);
    for (int y = 0; y < h; y++) {
        const int16_t* row = (const int16_t*)src + y * ss;
        if (taps == 4) {
            int16x4_t s[4];
            load_s16_4x4(row, 1, &s[0], &s[1], &s[2], &s[3]);
            vst1_u16(dst + y * ds, highbd_convolve_4(s, f, sum, 4, pass, bd, NULL));
        } else {
            for (int x = 0; x < w; x += 8) {
                int16x8_t s[8];
                for (int i = 0; i < taps; i++) {
                    s[i] = vld1q_s16(row + x + i);
                }
                vst1q_u16(dst + y * ds + x, highbd_convolve_8(s, f, sum, taps, pass, bd, NULL));
            }
        }
    }
}

// The 2D pass skips a zero first tap. Width 4 uses the middle four taps.
static AOM_FORCE_INLINE void highbd_filter_horizontal(const uint16_t* src, int ss, uint16_t* dst, int ds, int w, int h,
                                                      const int16_t* filter, int offset, int taps, int first,
                                                      HighbdFilterPass pass, int bd) {
    if (w == 4) {
        highbd_filter_row_block(src + (2 - first), ss, dst, ds, w, h, filter, offset, 4, pass, bd);
    } else if (taps <= 6) {
        highbd_filter_row_block(src + (1 - first), ss, dst, ds, w, h, filter, offset, 6, pass, bd);
    } else {
        highbd_filter_row_block(src, ss, dst, ds, w, h, filter, offset, 8, pass, bd);
    }
}

// The other buffer supplies the first compound reference or receives the second output.
static AOM_FORCE_INLINE void highbd_filter_vertical(const uint16_t* src, int ss, uint16_t* dst, int ds, int w, int h,
                                                    const int16_t* filter, int offset, int taps, HighbdFilterPass pass,
                                                    uint16_t* other, int os, int bd) {
    const int16x8_t f   = vld1q_s16(filter);
    int32x4_t       sum = vdupq_n_s32(offset);
    // Keep the offset in the initial accumulator so Clang does not add it inside the loop.
#if defined(__GNUC__) || defined(__clang__)
    if (pass == HBD_DUAL_2D || pass == HBD_SINGLE_2D) {
        __asm__("" : "+w"(sum));
    }
#endif
    const bool     dual = highbd_dual(pass);
    const int16_t* s    = (const int16_t*)src;
    if (w == 4) {
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
        for (int y = 0; y < h; y++) {
            int16x4_t rows[8];
            for (int i = 0; i < taps; i++) {
                rows[i] = vld1_s16(s + (y + i) * ss);
            }
            uint16x4_t       cmp;
            const uint16x4_t p = highbd_convolve_4(rows, f, sum, taps, pass, bd, &cmp);
            if (dual) {
                vst1_u16(other + y * os, cmp);
            }
            vst1_u16(dst + y * ds, !dual && other ? highbd_avg_4(p, other + y * os, bd) : p);
        }
        return;
    }
    for (int x = 0; x < w; x += 8) {
        const int16_t* col = s + x;
        int16x8_t      rows[8];
        for (int i = 0; i < taps - 1; i++) {
            rows[i] = vld1q_s16(col + i * ss);
        }
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
        for (int y = 0; y < h; y++) {
            rows[taps - 1] = vld1q_s16(col + (y + taps - 1) * ss);
            uint16x8_t       cmp;
            const uint16x8_t p = highbd_convolve_8(rows, f, sum, taps, pass, bd, &cmp);
            if (dual) {
                vst1q_u16(other + y * os + x, cmp);
            }
            vst1q_u16(dst + y * ds + x, !dual && other ? highbd_avg_8(p, other + y * os + x, bd) : p);
            rows[0] = rows[1];
            rows[1] = rows[2];
            rows[2] = rows[3];
            if (taps >= 6) {
                rows[3] = rows[4];
                rows[4] = rows[5];
            }
            if (taps == 8) {
                rows[5] = rows[6];
                rows[6] = rows[7];
            }
        }
    }
}

#endif // HIGHBD_CONVOLVE_NEON_H_

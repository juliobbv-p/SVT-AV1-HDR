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

#ifndef HIGHBD_10_CONVOLVE_NEON_H_
#define HIGHBD_10_CONVOLVE_NEON_H_

#include "definitions.h"

#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
#include <arm_neon.h>
#include <assert.h>

#include "highbd_jnt_convolve_neon.h"

// Keep Clang from adding the constant after each multiply-accumulate chain.
static AOM_FORCE_INLINE int16x8_t highbd_10_seed(int16_t value) {
    int16x8_t v = vdupq_n_s16(value);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+w"(v));
#endif
    return v;
}

// Split the halved filter into a center predictor and a zero-sum residual.
// Positive and negative residual weights each sum to at most 31 in magnitude.
static AOM_FORCE_INLINE void highbd_10_filter_split(const int16_t* filter, int16x8_t* residual, int16x4_t* base) {
    // At most one central tap can reach 110 for an AV1 filter.
    const unsigned       mode         = (filter[3] < 110) + (filter[4] >= 110);
    static const int16_t centre[3][8] = {
        {0, 0, 0, 64, 0, 0, 0, 0}, {0, 0, 0, 32, 32, 0, 0, 0}, {0, 0, 0, 0, 64, 0, 0, 0}};
    const int16x8_t correction = vld1q_s16(centre[mode]);
    *base                      = vshr_n_s16(vld1_s16(centre[mode] + 3), 2);
    *residual                  = vsubq_s16(vshrq_n_s16(vld1q_s16(filter), 1), correction);
}

// For filter sum S, S / 2 = 4*C + D with 0 <= C <= 16368 and abs(D) <= 31 * 1023.
// Return seed + C and store D in delta.
static AOM_FORCE_INLINE int16x8_t highbd_10_chains6(int16x8_t s0, int16x8_t s1, int16x8_t s2, int16x8_t s3,
                                                    int16x8_t s4, int16x8_t s5, int16x8_t f, int16x4_t base,
                                                    int16x8_t seed, int16x8_t* delta) {
    const int16x4_t f0 = vget_low_s16(f);
    const int16x4_t f1 = vget_high_s16(f);

    int16x8_t d      = vmulq_lane_s16(s0, f0, 1);
    d                = vmlaq_lane_s16(d, s1, f0, 2);
    d                = vmlaq_lane_s16(d, s2, f0, 3);
    d                = vmlaq_lane_s16(d, s3, f1, 0);
    d                = vmlaq_lane_s16(d, s4, f1, 1);
    d                = vmlaq_lane_s16(d, s5, f1, 2);
    *delta           = d;
    int16x8_t centre = vmlaq_lane_s16(seed, s2, base, 0);
    return vmlaq_lane_s16(centre, s3, base, 1);
}

static AOM_FORCE_INLINE int16x8_t highbd_10_chains8(int16x8_t s0, int16x8_t s1, int16x8_t s2, int16x8_t s3,
                                                    int16x8_t s4, int16x8_t s5, int16x8_t s6, int16x8_t s7, int16x8_t f,
                                                    int16x4_t base, int16x8_t seed, int16x8_t* delta) {
    const int16x4_t f0 = vget_low_s16(f);
    const int16x4_t f1 = vget_high_s16(f);

    int16x8_t d      = vmulq_lane_s16(s0, f0, 0);
    d                = vmlaq_lane_s16(d, s1, f0, 1);
    d                = vmlaq_lane_s16(d, s2, f0, 2);
    d                = vmlaq_lane_s16(d, s3, f0, 3);
    d                = vmlaq_lane_s16(d, s4, f1, 0);
    d                = vmlaq_lane_s16(d, s5, f1, 1);
    d                = vmlaq_lane_s16(d, s6, f1, 2);
    d                = vmlaq_lane_s16(d, s7, f1, 3);
    *delta           = d;
    int16x8_t centre = vmlaq_lane_s16(seed, s3, base, 0);
    return vmlaq_lane_s16(centre, s4, base, 1);
}

// Horizontal prediction rounds D / 4 while vertical prediction truncates it.
// Add 8192 for the first 2D pass or 24576 for compound output. Only the latter
// can exceed INT16_MAX, so interpret the final sum as unsigned.
typedef enum { HBD10_SINGLE, HBD10_HORIZONTAL, HBD10_COMPOUND, HBD10_AVERAGE, HBD10_DUAL } Hbd10Output;

static AOM_FORCE_INLINE int16x8_t highbd_10_filter_seed(Hbd10Output output) {
    if (output == HBD10_HORIZONTAL) {
        return highbd_10_seed(8192);
    }
    if (output == HBD10_COMPOUND || output == HBD10_AVERAGE) {
        return highbd_10_seed(HBD10_CMP_OFFSET);
    }
    return highbd_10_seed(8);
}

static AOM_FORCE_INLINE uint16x8_t highbd_10_shift4_clip(int16x8_t v) {
    return vshrq_n_u16(vqshluq_n_s16(v, 2), 6);
}

static AOM_FORCE_INLINE uint16x8_t highbd_10_filter_8(const int16x8_t* rows, int taps, int16x8_t f, int16x4_t base,
                                                      int16x8_t seed, bool vertical, Hbd10Output output,
                                                      uint16_t* other) {
    int16x8_t       delta;
    const int16x8_t centre  = taps == 6
         ? highbd_10_chains6(rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], f, base, seed, &delta)
         : highbd_10_chains8(
              rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7], f, base, seed, &delta);
    const int16x8_t rounded = vrsraq_n_s16(centre, delta, 2);
    if (output == HBD10_DUAL) {
        const int16x8_t cmp = vertical ? vrsraq_n_s16(vaddq_s16(centre, vdupq_n_s16(HBD10_CMP_OFFSET - 8)), delta, 2)
                                       : vaddq_s16(rounded, vdupq_n_s16(HBD10_CMP_OFFSET - 8));
        vst1q_u16(other, vreinterpretq_u16_s16(cmp));
    }
    if (output == HBD10_SINGLE || output == HBD10_DUAL) {
        return highbd_10_shift4_clip(vertical ? vsraq_n_s16(centre, delta, 2) : rounded);
    }
    const uint16x8_t p = vreinterpretq_u16_s16(rounded);
    return output == HBD10_AVERAGE ? highbd_avg_8(p, other, 10) : p;
}

// The second buffer holds the first reference for blending or receives the compound output.
static AOM_FORCE_INLINE void highbd_10_filter_rows(const uint16_t* src, int ss, uint16_t* dst, int ds, int w, int h,
                                                   int16x8_t f, int16x4_t base, int16x8_t seed, int taps,
                                                   Hbd10Output output, uint16_t* other, int os) {
    for (int y = 0; y < h; y++) {
        const int16_t* row = (const int16_t*)src + y * ss;
        for (int x = 0; x < w; x += 8) {
            int16x8_t s[8];
            for (int i = 0; i < taps; i++) {
                s[i] = vld1q_s16(row + x + i);
            }
            uint16_t* alt = (output == HBD10_AVERAGE || output == HBD10_DUAL) ? other + y * os + x : NULL;
            vst1q_u16(dst + y * ds + x, highbd_10_filter_8(s, taps, f, base, seed, false, output, alt));
        }
    }
}

static AOM_FORCE_INLINE void highbd_10_filter_columns(const uint16_t* src, int ss, uint16_t* dst, int ds, int w, int h,
                                                      int16x8_t f, int16x4_t base, int16x8_t seed, int taps,
                                                      Hbd10Output output, uint16_t* other, int os) {
    for (int x = 0; x < w; x += 8) {
        const int16_t* s = (const int16_t*)src + x;
        int16x8_t      rows[8];
        for (int i = 0; i < taps - 1; i++) {
            rows[i] = vld1q_s16(s + i * ss);
        }
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
        for (int y = 0; y < h; y++) {
            rows[taps - 1] = vld1q_s16(s + (y + taps - 1) * ss);
            uint16_t* alt  = (output == HBD10_AVERAGE || output == HBD10_DUAL) ? other + y * os + x : NULL;
            vst1q_u16(dst + y * ds + x, highbd_10_filter_8(rows, taps, f, base, seed, true, output, alt));
            rows[0] = rows[1];
            rows[1] = rows[2];
            rows[2] = rows[3];
            rows[3] = rows[4];
            rows[4] = rows[5];
            if (taps == 8) {
                rows[5] = rows[6];
                rows[6] = rows[7];
            }
        }
    }
}

static AOM_FORCE_INLINE void highbd_10_filter(const uint16_t* src, int ss, uint16_t* dst, int ds, int w, int h,
                                              const int16_t* filter, int taps, bool vertical, Hbd10Output output,
                                              uint16_t* other, int os) {
    int16x8_t f;
    int16x4_t base;
    highbd_10_filter_split(filter, &f, &base);
    const int16x8_t seed = highbd_10_filter_seed(output);
    if (vertical) {
        if (taps <= 6) {
            highbd_10_filter_columns(src + ss, ss, dst, ds, w, h, f, base, seed, 6, output, other, os);
        } else {
            highbd_10_filter_columns(src, ss, dst, ds, w, h, f, base, seed, 8, output, other, os);
        }
    } else if (taps <= 6) {
        highbd_10_filter_rows(
            output == HBD10_HORIZONTAL ? src : src + 1, ss, dst, ds, w, h, f, base, seed, 6, output, other, os);
    } else {
        highbd_10_filter_rows(src, ss, dst, ds, w, h, f, base, seed, 8, output, other, os);
    }
}

static AOM_FORCE_INLINE void highbd_10_convolve_2d_horiz_neon(const uint16_t* src, int ss, uint16_t* dst, int ds, int w,
                                                              int h, const int16_t* filter, int taps) {
    highbd_10_filter(src, ss, dst, ds, w, h, filter, taps, false, HBD10_HORIZONTAL, NULL, 0);
}

#endif // ARCH_AARCH64 && CONFIG_ENABLE_HIGH_BIT_DEPTH
#endif // HIGHBD_10_CONVOLVE_NEON_H_

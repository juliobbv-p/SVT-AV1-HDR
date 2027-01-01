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

#ifndef HIGHBD_JNT_CONVOLVE_NEON_H_
#define HIGHBD_JNT_CONVOLVE_NEON_H_

#include <assert.h>

#include <arm_neon.h>

#include "common_dsp_rtcd.h"
#include "convolve.h"
#include "definitions.h"
#include "mem_neon.h"

#define ROUND_SHIFT (2 * FILTER_BITS - ROUND0_BITS - COMPOUND_ROUND1_BITS)

#define HBD10_CMP_OFFSET (3 << (10 + ROUND_SHIFT - 1))

static inline int highbd_compound_offset(int bd) {
    return 3 << (bd + ROUND_SHIFT - 1);
}

// The positive weights sum to 1 << DIST_PRECISION_BITS.
static AOM_FORCE_INLINE uint16x4_t highbd_weighted_avg_4(uint16x4_t a, uint16x4_t b, const ConvolveParams* weights) {
    const uint32x4_t fwd = vmull_n_u16(b, weights->fwd_offset);
    return vshrn_n_u32(vmlal_n_u16(fwd, a, weights->bck_offset), DIST_PRECISION_BITS);
}

// Halve before adding to avoid overflow. Saturating subtraction clips at zero.
static AOM_FORCE_INLINE uint16x4_t highbd_blend_4(uint16x4_t a, uint16x4_t b, int bd, const ConvolveParams* weights) {
    uint16x4_t avg;
    if (weights) {
        avg = highbd_weighted_avg_4(a, b, weights);
    } else {
        avg = vhadd_u16(a, b);
    }
    const uint16x4_t off = vdup_n_u16(highbd_compound_offset(bd) - (1 << (ROUND_SHIFT - 1)));
    return vmin_u16(vshr_n_u16(vqsub_u16(avg, off), ROUND_SHIFT), vdup_n_u16((1 << bd) - 1));
}

static AOM_FORCE_INLINE uint16x4_t highbd_avg_4(uint16x4_t a, const uint16_t* b, int bd) {
    return highbd_blend_4(a, vld1_u16(b), bd, NULL);
}

static AOM_FORCE_INLINE uint16x8_t highbd_blend_8(uint16x8_t a, uint16x8_t b, int bd, const ConvolveParams* weights) {
    uint16x8_t avg;
    if (weights) {
        avg = vcombine_u16(highbd_weighted_avg_4(vget_low_u16(a), vget_low_u16(b), weights),
                           highbd_weighted_avg_4(vget_high_u16(a), vget_high_u16(b), weights));
    } else {
        avg = vhaddq_u16(a, b);
    }
    const uint16x8_t off = vdupq_n_u16(highbd_compound_offset(bd) - (1 << (ROUND_SHIFT - 1)));
    return vminq_u16(vshrq_n_u16(vqsubq_u16(avg, off), ROUND_SHIFT), vdupq_n_u16((1 << bd) - 1));
}

static AOM_FORCE_INLINE uint16x8_t highbd_avg_8(uint16x8_t a, const uint16_t* b, int bd) {
    return highbd_blend_8(a, vld1q_u16(b), bd, NULL);
}

// Promote a full-pel predictor to compound precision in registers.
static AOM_FORCE_INLINE void highbd_compound_avg(const uint16_t* src, int ss, const uint16_t* ref, int rs,
                                                 uint16_t* dst, int ds, int w, int h, int bd, bool fullpel,
                                                 const ConvolveParams* weights) {
    for (int y = 0; y < h; y++) {
        if (w == 4) {
            uint16x4_t v = vld1_u16(src + y * ss);
            if (fullpel) {
                v = vadd_u16(vshl_n_u16(v, ROUND_SHIFT), vdup_n_u16(highbd_compound_offset(bd)));
            }
            vst1_u16(dst + y * ds, ref ? highbd_blend_4(v, vld1_u16(ref + y * rs), bd, weights) : v);
        } else {
            for (int x = 0; x < w; x += 8) {
                uint16x8_t v = vld1q_u16(src + y * ss + x);
                if (fullpel) {
                    v = vaddq_u16(vshlq_n_u16(v, ROUND_SHIFT), vdupq_n_u16(highbd_compound_offset(bd)));
                }
                vst1q_u16(dst + y * ds + x, ref ? highbd_blend_8(v, vld1q_u16(ref + y * rs + x), bd, weights) : v);
            }
        }
    }
}

static inline void highbd_comp_avg_neon(const uint16_t* src_ptr, int src_stride, uint16_t* dst_ptr, int dst_stride,
                                        int w, int h, ConvolveParams* conv_params, int bd) {
    highbd_compound_avg(
        src_ptr, src_stride, conv_params->dst, conv_params->dst_stride, dst_ptr, dst_stride, w, h, bd, false, NULL);
}

static inline void highbd_jnt_comp_avg_neon(const uint16_t* src_ptr, int src_stride, uint16_t* dst_ptr, int dst_stride,
                                            int w, int h, ConvolveParams* conv_params, const int bd) {
    highbd_compound_avg(src_ptr,
                        src_stride,
                        conv_params->dst,
                        conv_params->dst_stride,
                        dst_ptr,
                        dst_stride,
                        w,
                        h,
                        bd,
                        false,
                        conv_params);
}

#endif // HIGHBD_JNT_CONVOLVE_NEON_H_

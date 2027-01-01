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

#include <arm_neon.h>
#include <assert.h>

#include "common_dsp_rtcd.h"
#include "convolve.h"
#include "definitions.h"
#include "mem_neon.h"
#include "highbd_convolve_neon.h"

// The halved taps sum to 64, so the weighted sum of 10-bit pixels fits in 16 bits.
static inline void highbd_10_convolve_y_sr_2tap_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride,
                                                     int w, int h, const int16_t* y_filter_ptr) {
    const uint16x4_t filter = vshr_n_u16(vreinterpret_u16_s16(vld1_s16(y_filter_ptr + 3)), 1);
    do {
        int x = 0;
        do {
            uint16x8_t sum = vmulq_lane_u16(vld1q_u16(src + x), filter, 0);

            sum = vmlaq_lane_u16(sum, vld1q_u16(src + src_stride + x), filter, 1);
            vst1q_u16(dst + x, vrshrq_n_u16(sum, FILTER_BITS - 1));
            x += 8;
        } while (x < w);
        src += src_stride;
        dst += dst_stride;
    } while (--h != 0);
}

static inline void highbd_10_convolve_x_sr_2tap_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride,
                                                     int w, int h, const int16_t* x_filter_ptr) {
    const uint16x4_t filter = vshr_n_u16(vreinterpret_u16_s16(vld1_s16(x_filter_ptr + 3)), 1);
    do {
        int x = 0;
        do {
            uint16x8_t sum = vmulq_lane_u16(vld1q_u16(src + x), filter, 0);

            sum = vmlaq_lane_u16(sum, vld1q_u16(src + x + 1), filter, 1);
            // Horizontal prediction rounds twice, first by 3 bits and then by 4.
            vst1q_u16(dst + x, vrshrq_n_u16(vrshrq_n_u16(sum, ROUND0_BITS - 1), FILTER_BITS - ROUND0_BITS));
            x += 8;
        } while (x < w);
        src += src_stride;
        dst += dst_stride;
    } while (--h != 0);
}

void svt_av1_highbd_convolve_y_sr_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w, int h,
                                       const InterpFilterParams* filter_params_x,
                                       const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                       const int subpel_y_qn, ConvolveParams* conv_params, int bd) {
    if (w == 2 || h == 2) {
        svt_av1_highbd_convolve_y_sr_c(src,
                                       src_stride,
                                       dst,
                                       dst_stride,
                                       w,
                                       h,
                                       filter_params_x,
                                       filter_params_y,
                                       subpel_x_qn,
                                       subpel_y_qn,
                                       conv_params,
                                       bd);
        return;
    }
    const int      y_filter_taps = get_filter_tap(filter_params_y, subpel_y_qn);
    const int      vert_offset   = filter_params_y->taps / 2 - 1;
    const int16_t* y_filter_ptr  = av1_get_interp_filter_subpel_kernel(*filter_params_y, subpel_y_qn & SUBPEL_MASK);

    if (bd == 10 && w >= 8 && filter_params_y->interp_filter == BILINEAR && filter_params_y->taps == SUBPEL_TAPS) {
        highbd_10_convolve_y_sr_2tap_neon(src, src_stride, dst, dst_stride, w, h, y_filter_ptr);
        return;
    }

    src -= vert_offset * src_stride;

#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (bd == 10 && w >= 8 && filter_params_y->taps == SUBPEL_TAPS && filter_params_y->interp_filter < BILINEAR) {
        highbd_10_filter(
            src, src_stride, dst, dst_stride, w, h, y_filter_ptr, y_filter_taps, true, HBD10_SINGLE, NULL, 0);
        return;
    }
#endif

    if (y_filter_taps < 8) {
        highbd_filter_vertical(
            src + src_stride, src_stride, dst, dst_stride, w, h, y_filter_ptr, 0, 6, HBD_SINGLE_1D, NULL, 0, bd);
    } else {
        highbd_filter_vertical(src, src_stride, dst, dst_stride, w, h, y_filter_ptr, 0, 8, HBD_SINGLE_1D, NULL, 0, bd);
    }
}

void svt_av1_highbd_convolve_x_sr_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w, int h,
                                       const InterpFilterParams* filter_params_x,
                                       const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                       const int subpel_y_qn, ConvolveParams* conv_params, int bd) {
    (void)filter_params_y;
    (void)subpel_y_qn;
    if (w == 2 || h == 2) {
        svt_av1_highbd_convolve_x_sr_c(src,
                                       src_stride,
                                       dst,
                                       dst_stride,
                                       w,
                                       h,
                                       filter_params_x,
                                       filter_params_y,
                                       subpel_x_qn,
                                       subpel_y_qn,
                                       conv_params,
                                       bd);
        return;
    }
    const int      x_filter_taps = get_filter_tap(filter_params_x, subpel_x_qn);
    const int      horiz_offset  = filter_params_x->taps / 2 - 1;
    const int16_t* x_filter_ptr  = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_qn & SUBPEL_MASK);

    if (bd == 10 && w >= 8 && filter_params_x->interp_filter == BILINEAR && filter_params_x->taps == SUBPEL_TAPS) {
        highbd_10_convolve_x_sr_2tap_neon(src, src_stride, dst, dst_stride, w, h, x_filter_ptr);
        return;
    }

    src -= horiz_offset;

#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (bd == 10 && w >= 8 && filter_params_x->taps == SUBPEL_TAPS && filter_params_x->interp_filter < BILINEAR) {
        highbd_10_filter(
            src, src_stride, dst, dst_stride, w, h, x_filter_ptr, x_filter_taps, false, HBD10_SINGLE, NULL, 0);
        return;
    }
#endif

    highbd_filter_horizontal(src,
                             src_stride,
                             dst,
                             dst_stride,
                             w,
                             h,
                             x_filter_ptr,
                             1 << (ROUND0_BITS - 1),
                             x_filter_taps,
                             0,
                             HBD_SINGLE_1D,
                             bd);
}

static inline uint16x8_t highbd_convolve2_8_h(const uint16_t* src, const uint16x4_t filter) {
    uint16x8_t sum = vmulq_lane_u16(vld1q_u16(src), filter, 0);
    sum            = vmlaq_lane_u16(sum, vld1q_u16(src + 1), filter, 1);
    return vrshrq_n_u16(sum, ROUND0_BITS - 1);
}

static inline uint16x8_t highbd_convolve2_8_v(const uint16x8_t s0, const uint16x8_t s1, const uint16x4_t filter) {
    uint32x4_t lo = vmull_lane_u16(vget_low_u16(s0), filter, 0);
    lo            = vmlal_lane_u16(lo, vget_low_u16(s1), filter, 1);
    uint32x4_t hi = vmull_lane_u16(vget_high_u16(s0), filter, 0);
    hi            = vmlal_lane_u16(hi, vget_high_u16(s1), filter, 1);
    return vcombine_u16(vrshrn_n_u32(lo, 2 * FILTER_BITS - ROUND0_BITS - 1),
                        vrshrn_n_u32(hi, 2 * FILTER_BITS - ROUND0_BITS - 1));
}

static inline void highbd_convolve_2d_sr_2tap_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride,
                                                   int w, int h, const int16_t* x_filter_ptr,
                                                   const int16_t* y_filter_ptr) {
    // Bilinear taps are nonnegative, even and sum to 128. Halving the taps
    // keeps the horizontal sum within 1023 * 64 = 65472, so unsigned 16-bit
    // MACs are exact. The unbiased rounded result fits in 14 bits; the vertical
    // MACs need 32 bits. Both passes remain convex, so clipping is unnecessary.
    const uint16x4_t x_filter = vshr_n_u16(vreinterpret_u16_s16(vld1_s16(x_filter_ptr + 3)), 1);
    const uint16x4_t y_filter = vshr_n_u16(vreinterpret_u16_s16(vld1_s16(y_filter_ptr + 3)), 1);
    for (int x = 0; x < w; x += 8) {
        const uint16_t* s    = src + x;
        uint16_t*       d    = dst + x;
        uint16x8_t      prev = highbd_convolve2_8_h(s, x_filter);
        for (int y = 0; y < h; ++y) {
            s += src_stride;
            const uint16x8_t next = highbd_convolve2_8_h(s, x_filter);
            vst1q_u16(d, highbd_convolve2_8_v(prev, next, y_filter));
            prev = next;
            d += dst_stride;
        }
    }
}

// Reuse the vertical products for both the pixels and the compound prediction.
static AOM_FORCE_INLINE bool highbd_filter_2d(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                              int h, const InterpFilterParams* filter_params_x,
                                              const InterpFilterParams* filter_params_y, int subpel_x_qn,
                                              int subpel_y_qn, int bd, uint16_t* cmp, int cmp_stride, bool dual) {
    DECLARE_ALIGNED(16, uint16_t, im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * MAX_SB_SIZE]);
    const int x_filter_taps  = get_filter_tap(filter_params_x, subpel_x_qn);
    const int clamped_x_taps = x_filter_taps < 6 ? 6 : x_filter_taps;

    const int y_filter_taps    = get_filter_tap(filter_params_y, subpel_y_qn);
    const int clamped_y_taps   = y_filter_taps < 6 ? 6 : y_filter_taps;
    const int im_h             = h + clamped_y_taps - 1;
    const int im_stride        = dual ? w : MAX_SB_SIZE;
    const int vert_offset      = clamped_y_taps / 2 - 1;
    const int horiz_offset     = clamped_x_taps / 2 - 1;
    const int x_offset_initial = (1 << (bd + FILTER_BITS - 1));
    const int y_offset_bits    = bd + 2 * FILTER_BITS - ROUND0_BITS;
    // Subtract the horizontal bias times the vertical filter sum (128) before rounding.
    const int y_offset = -(1 << (y_offset_bits - 1));

    const uint16_t* src_ptr = src - vert_offset * src_stride - horiz_offset;

    const int16_t* x_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_qn & SUBPEL_MASK);
    const int16_t* y_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_y, subpel_y_qn & SUBPEL_MASK);

    if (x_filter_taps == 2 && y_filter_taps == 2) {
        if (dual) {
            return false;
        }
        if (w >= 8 && bd <= 10) {
            highbd_convolve_2d_sr_2tap_neon(src, src_stride, dst, dst_stride, w, h, x_filter_ptr, y_filter_ptr);
            return true;
        }
    }

#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (bd == 10 && w >= 8 && filter_params_x->taps == SUBPEL_TAPS && filter_params_x->interp_filter <= BILINEAR) {
        highbd_10_convolve_2d_horiz_neon(
            src_ptr, src_stride, im_block, im_stride, w, im_h, x_filter_ptr, x_filter_taps);
    } else {
#endif
        highbd_filter_horizontal(src_ptr,
                                 src_stride,
                                 im_block,
                                 im_stride,
                                 w,
                                 im_h,
                                 x_filter_ptr,
                                 x_offset_initial + (1 << (ROUND0_BITS - 1)),
                                 x_filter_taps,
                                 3 - horiz_offset,
                                 HBD_FIRST_PASS,
                                 bd);

#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    }
#endif

    const HighbdFilterPass pass = dual ? HBD_DUAL_2D : HBD_SINGLE_2D;
    if (y_filter_taps <= 6) {
        highbd_filter_vertical(
            im_block, im_stride, dst, dst_stride, w, h, y_filter_ptr, y_offset, 6, pass, cmp, cmp_stride, bd);
    } else {
        highbd_filter_vertical(
            im_block, im_stride, dst, dst_stride, w, h, y_filter_ptr, y_offset, 8, pass, cmp, cmp_stride, bd);
    }
    return true;
}

void svt_av1_highbd_convolve_2d_sr_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                        int h, const InterpFilterParams* filter_params_x,
                                        const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                        const int subpel_y_qn, ConvolveParams* conv_params, int bd) {
    if (w == 2 || h == 2) {
        svt_av1_highbd_convolve_2d_sr_c(src,
                                        src_stride,
                                        dst,
                                        dst_stride,
                                        w,
                                        h,
                                        filter_params_x,
                                        filter_params_y,
                                        subpel_x_qn,
                                        subpel_y_qn,
                                        conv_params,
                                        bd);
        return;
    }
    (void)highbd_filter_2d(src,
                           src_stride,
                           dst,
                           dst_stride,
                           w,
                           h,
                           filter_params_x,
                           filter_params_y,
                           subpel_x_qn,
                           subpel_y_qn,
                           bd,
                           NULL,
                           0,
                           false);
}

void svt_av1_highbd_convolve_2d_copy_sr_neon(const uint16_t* src, int32_t src_stride, uint16_t* dst, int32_t dst_stride,
                                             int32_t w, int32_t h, const InterpFilterParams* filter_params_x,
                                             const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                             const int32_t subpel_y_q4, ConvolveParams* conv_params, int32_t bd) {
    (void)filter_params_x;
    (void)filter_params_y;
    (void)subpel_x_q4;
    (void)subpel_y_q4;
    (void)conv_params;
    (void)bd;

    if (w == 2 || h == 2) {
        svt_av1_highbd_convolve_2d_copy_sr_c(src,
                                             src_stride,
                                             dst,
                                             dst_stride,
                                             w,
                                             h,
                                             filter_params_x,
                                             filter_params_y,
                                             subpel_x_q4,
                                             subpel_y_q4,
                                             conv_params,
                                             bd);
        return;
    }

    if (w <= 4) {
        do {
            vst1_u16(dst, vld1_u16(src));

            src += src_stride;
            dst += dst_stride;
        } while (--h != 0);
    } else if (w == 8) {
        do {
            vst1q_u16(dst, vld1q_u16(src));

            src += src_stride;
            dst += dst_stride;
        } while (--h != 0);
    } else {
        assert(w % 16 == 0);
        do {
            int             width   = w;
            const uint16_t* src_ptr = src;
            uint16_t*       dst_ptr = dst;

            do {
                uint16x8_t s0, s1;
                load_u16_8x2(src_ptr, 8, &s0, &s1);
                store_u16_8x2(dst_ptr, 8, s0, s1);

                src_ptr += 16;
                dst_ptr += 16;
                width -= 16;
            } while (width != 0);
            src += src_stride;
            dst += dst_stride;
        } while (--h != 0);
    }
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
// Round pixels and compound samples separately. The shifts are 11 and 7 for 2D,
// 7 and 3 for vertical filtering. Only the pixel output needs clipping.
bool svt_aom_highbd_10_convolve_2d_sr_dual_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride,
                                                uint16_t* cmp, int cmp_stride, int w, int h,
                                                const InterpFilterParams* filter_params_x,
                                                const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                                const int subpel_y_qn) {
    if (w < 4 || h < 4 || (h & 3) || (w != 4 && (w & 7))) {
        return false;
    }
    return highbd_filter_2d(src,
                            src_stride,
                            dst,
                            dst_stride,
                            w,
                            h,
                            filter_params_x,
                            filter_params_y,
                            subpel_x_qn,
                            subpel_y_qn,
                            10,
                            cmp,
                            cmp_stride,
                            true);
}

bool svt_aom_highbd_10_convolve_y_sr_dual_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride,
                                               uint16_t* cmp, int cmp_stride, int w, int h,
                                               const InterpFilterParams* filter_params_y, const int subpel_y_qn) {
    if (w < 4 || h < 4 || (h & 3) || (w != 4 && (w & 7))) {
        return false;
    }
    const int      y_filter_taps = get_filter_tap(filter_params_y, subpel_y_qn);
    const int      vert_offset   = filter_params_y->taps / 2 - 1;
    const int16_t* y_filter_ptr  = av1_get_interp_filter_subpel_kernel(*filter_params_y, subpel_y_qn & SUBPEL_MASK);
    if (filter_params_y->taps != SUBPEL_TAPS) {
        return false;
    }
    src -= vert_offset * src_stride;
    if (w >= 8 && filter_params_y->interp_filter < BILINEAR) {
        highbd_10_filter(
            src, src_stride, dst, dst_stride, w, h, y_filter_ptr, y_filter_taps, true, HBD10_DUAL, cmp, cmp_stride);
        return true;
    }
    if (y_filter_taps < 8) {
        highbd_filter_vertical(
            src + src_stride, src_stride, dst, dst_stride, w, h, y_filter_ptr, 0, 6, HBD_DUAL_1D, cmp, cmp_stride, 10);
    } else {
        highbd_filter_vertical(
            src, src_stride, dst, dst_stride, w, h, y_filter_ptr, 0, 8, HBD_DUAL_1D, cmp, cmp_stride, 10);
    }
    return true;
}

// Horizontal prediction rounds at compound precision before rounding to pixels.
void svt_aom_highbd_10_convolve_x_sr_dual_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride,
                                               uint16_t* cmp, int cmp_stride, int w, int h,
                                               const InterpFilterParams* filter_params_x, const int subpel_x_qn) {
    assert(filter_params_x->taps == SUBPEL_TAPS);
    const int16_t* filter = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_qn & SUBPEL_MASK);
    const int      taps   = get_filter_tap(filter_params_x, subpel_x_qn);
    if (w >= 8 && filter_params_x->interp_filter <= BILINEAR) {
        highbd_10_filter(src - 3, src_stride, dst, dst_stride, w, h, filter, taps, false, HBD10_DUAL, cmp, cmp_stride);
        return;
    }
    highbd_filter_horizontal(src - 3,
                             src_stride,
                             cmp,
                             cmp_stride,
                             w,
                             h,
                             filter,
                             (HBD10_CMP_OFFSET << ROUND0_BITS) + (1 << (ROUND0_BITS - 1)),
                             taps,
                             0,
                             HBD_FIRST_PASS,
                             10);
    const uint16x8_t off = vdupq_n_u16(HBD10_CMP_OFFSET - 8);
    const uint16x8_t max = vdupq_n_u16(1023);
    do {
        if (w == 4) {
            vst1_u16(dst, vmin_u16(vshr_n_u16(vqsub_u16(vld1_u16(cmp), vget_low_u16(off)), 4), vget_low_u16(max)));
        } else {
            for (int x = 0; x < w; x += 8) {
                vst1q_u16(dst + x, vminq_u16(vshrq_n_u16(vqsubq_u16(vld1q_u16(cmp + x), off), 4), max));
            }
        }
        cmp += cmp_stride;
        dst += dst_stride;
    } while (--h != 0);
}

// Share the 10-bit horizontal pass across temporal filter probes at the same x position.

void svt_aom_highbd_10_sr_horiz_rows_neon(const uint16_t* src, int src_stride, uint16_t* im, int im_stride, int w,
                                          int rows, const InterpFilterParams* filter_params_x, int subpel_x_qn) {
    assert(w >= 8 && filter_params_x->taps == SUBPEL_TAPS && filter_params_x->interp_filter <= BILINEAR);
    const int      x_filter_taps  = get_filter_tap(filter_params_x, subpel_x_qn);
    const int      clamped_x_taps = x_filter_taps < 6 ? 6 : x_filter_taps;
    const int      horiz_offset   = clamped_x_taps / 2 - 1;
    const int16_t* x_filter_ptr   = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_qn & SUBPEL_MASK);
    highbd_10_convolve_2d_horiz_neon(
        src - horiz_offset, src_stride, im, im_stride, w, rows, x_filter_ptr, x_filter_taps);
}

// Include three rows above the output and four below it in the intermediate buffer.
void svt_aom_highbd_10_sr_vert_from_horiz_neon(const uint16_t* im, int im_stride, uint16_t* dst, int dst_stride, int w,
                                               int h, const InterpFilterParams* filter_params_y, int subpel_y_qn) {
    const int bd = 10;

    const int y_filter_taps  = get_filter_tap(filter_params_y, subpel_y_qn);
    const int clamped_y_taps = y_filter_taps < 6 ? 6 : y_filter_taps;
    const int vert_offset    = clamped_y_taps / 2 - 1;
    const int y_offset_bits  = bd + 2 * FILTER_BITS - ROUND0_BITS;

    const int      y_offset     = -(1 << (y_offset_bits - 1));
    const int16_t* y_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_y, subpel_y_qn & SUBPEL_MASK);
    im -= vert_offset * im_stride;
    if (y_filter_taps <= 6) {
        highbd_filter_vertical(
            im, im_stride, dst, dst_stride, w, h, y_filter_ptr, y_offset, 6, HBD_SINGLE_2D, NULL, 0, bd);
    } else {
        highbd_filter_vertical(
            im, im_stride, dst, dst_stride, w, h, y_filter_ptr, y_offset, 8, HBD_SINGLE_2D, NULL, 0, bd);
    }
}

// The horizontal-only predictor needs a second rounding after removing the 8192 bias.
void svt_aom_highbd_10_sr_round_from_horiz_neon(const uint16_t* im, int im_stride, uint16_t* dst, int dst_stride, int w,
                                                int h) {
    const int16x8_t offset = vdupq_n_s16(1 << (10 + FILTER_BITS - 1 - ROUND0_BITS));
    const int16x8_t max    = vdupq_n_s16(1023);
    do {
        int x = 0;
        do {
            const int16x8_t v = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(im + x)), offset);
            const int16x8_t r = vrshrq_n_s16(v, FILTER_BITS - ROUND0_BITS);
            vst1q_u16(dst + x, vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(r, vdupq_n_s16(0)), max)));
            x += 8;
        } while (x < w);
        im += im_stride;
        dst += dst_stride;
    } while (--h != 0);
}
#endif // CONFIG_ENABLE_HIGH_BIT_DEPTH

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
#include "highbd_convolve_neon.h"

static NOINLINE void highbd_jnt_filter_x_wide(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                              int h, const int16_t* x_filter_ptr, int x_filter_taps,
                                              int offset_convolve, ConvolveParams* conv_params, int bd) {
    CONV_BUF_TYPE* dst16        = conv_params->dst;
    const int      dst16_stride = conv_params->dst_stride;
    DECLARE_ALIGNED(16, uint16_t, im_block[MAX_SB_SQUARE]);
    const int im_stride = MAX_SB_SIZE;
    uint16_t* out       = conv_params->do_average ? im_block : dst16;
    const int st        = conv_params->do_average ? im_stride : dst16_stride;
    highbd_filter_horizontal(
        src, src_stride, out, st, w, h, x_filter_ptr, offset_convolve, x_filter_taps, 0, HBD_FIRST_PASS, bd);
    if (conv_params->do_average) {
        if (conv_params->use_jnt_comp_avg) {
            highbd_jnt_comp_avg_neon(im_block, im_stride, dst, dst_stride, w, h, conv_params, bd);
        } else {
            highbd_comp_avg_neon(im_block, im_stride, dst, dst_stride, w, h, conv_params, bd);
        }
    }
}

void svt_av1_highbd_jnt_convolve_x_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                        int h, const InterpFilterParams* filter_params_x,
                                        const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                        const int subpel_y_qn, ConvolveParams* conv_params, int bd) {
    (void)filter_params_y;
    (void)subpel_y_qn;
    if (h == 2 || w == 2) {
        svt_av1_highbd_jnt_convolve_x_c(src,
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
    CONV_BUF_TYPE* dst16         = conv_params->dst;
    const int      x_filter_taps = get_filter_tap(filter_params_x, subpel_x_qn);
    int            dst16_stride  = conv_params->dst_stride;
    const int      horiz_offset  = filter_params_x->taps / 2 - 1;
    assert(FILTER_BITS == COMPOUND_ROUND1_BITS);
    const int offset_convolve = (1 << (ROUND0_BITS - 1)) + (1 << (bd + FILTER_BITS)) + (1 << (bd + FILTER_BITS - 1));

    const int16_t* x_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_qn & SUBPEL_MASK);

    src -= horiz_offset;
#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (bd == 10 && w >= 8 && filter_params_x->taps == SUBPEL_TAPS && filter_params_x->interp_filter < BILINEAR) {
        if (!conv_params->do_average) {
            highbd_10_filter(src,
                             src_stride,
                             dst16,
                             dst16_stride,
                             w,
                             h,
                             x_filter_ptr,
                             x_filter_taps,
                             false,
                             HBD10_COMPOUND,
                             NULL,
                             0);
            return;
        }
        if (!conv_params->use_jnt_comp_avg) {
            highbd_10_filter(src,
                             src_stride,
                             dst,
                             dst_stride,
                             w,
                             h,
                             x_filter_ptr,
                             x_filter_taps,
                             false,
                             HBD10_AVERAGE,
                             dst16,
                             dst16_stride);
            return;
        }
    }
#endif
    highbd_jnt_filter_x_wide(
        src, src_stride, dst, dst_stride, w, h, x_filter_ptr, x_filter_taps, offset_convolve, conv_params, bd);
}

static NOINLINE void highbd_jnt_filter_y_wide(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                              int h, const int16_t* y_filter_ptr, int y_filter_taps,
                                              int round_offset_conv, ConvolveParams* conv_params, int bd) {
    CONV_BUF_TYPE* dst16        = conv_params->dst;
    const int      dst16_stride = conv_params->dst_stride;
    DECLARE_ALIGNED(16, uint16_t, im_block[MAX_SB_SQUARE]);
    const int im_stride = MAX_SB_SIZE;
    uint16_t* out       = conv_params->do_average ? im_block : dst16;
    const int st        = conv_params->do_average ? im_stride : dst16_stride;
    if (y_filter_taps <= 4) {
        highbd_filter_vertical(src + 2 * src_stride,
                               src_stride,
                               out,
                               st,
                               w,
                               h,
                               y_filter_ptr,
                               round_offset_conv,
                               4,
                               HBD_FIRST_PASS,
                               NULL,
                               0,
                               bd);
    } else if (y_filter_taps == 6) {
        highbd_filter_vertical(src + src_stride,
                               src_stride,
                               out,
                               st,
                               w,
                               h,
                               y_filter_ptr,
                               round_offset_conv,
                               6,
                               HBD_FIRST_PASS,
                               NULL,
                               0,
                               bd);
    } else {
        highbd_filter_vertical(
            src, src_stride, out, st, w, h, y_filter_ptr, round_offset_conv, 8, HBD_FIRST_PASS, NULL, 0, bd);
    }
    if (conv_params->do_average) {
        if (conv_params->use_jnt_comp_avg) {
            highbd_jnt_comp_avg_neon(im_block, im_stride, dst, dst_stride, w, h, conv_params, bd);
        } else {
            highbd_comp_avg_neon(im_block, im_stride, dst, dst_stride, w, h, conv_params, bd);
        }
    }
}

void svt_av1_highbd_jnt_convolve_y_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                        int h, const InterpFilterParams* filter_params_x,
                                        const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                        const int subpel_y_qn, ConvolveParams* conv_params, int bd) {
    (void)filter_params_x;
    (void)subpel_x_qn;
    if (h == 2 || w == 2) {
        svt_av1_highbd_jnt_convolve_y_c(src,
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
    CONV_BUF_TYPE* dst16         = conv_params->dst;
    const int      y_filter_taps = get_filter_tap(filter_params_y, subpel_y_qn);
    int            dst16_stride  = conv_params->dst_stride;
    const int      vert_offset   = filter_params_y->taps / 2 - 1;
    assert(FILTER_BITS == COMPOUND_ROUND1_BITS);
    const int round_offset_conv = (1 << (ROUND0_BITS - 1)) + (1 << (bd + FILTER_BITS)) + (1 << (bd + FILTER_BITS - 1));

    const int16_t* y_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_y, subpel_y_qn & SUBPEL_MASK);

    src -= vert_offset * src_stride;
#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (bd == 10 && w >= 8 && filter_params_y->taps == SUBPEL_TAPS && filter_params_y->interp_filter < BILINEAR) {
        if (!conv_params->do_average) {
            highbd_10_filter(
                src, src_stride, dst16, dst16_stride, w, h, y_filter_ptr, y_filter_taps, true, HBD10_COMPOUND, NULL, 0);
            return;
        }
        if (!conv_params->use_jnt_comp_avg) {
            highbd_10_filter(src,
                             src_stride,
                             dst,
                             dst_stride,
                             w,
                             h,
                             y_filter_ptr,
                             y_filter_taps,
                             true,
                             HBD10_AVERAGE,
                             dst16,
                             dst16_stride);
            return;
        }
    }
#endif
    highbd_jnt_filter_y_wide(
        src, src_stride, dst, dst_stride, w, h, y_filter_ptr, y_filter_taps, round_offset_conv, conv_params, bd);
}

void svt_av1_highbd_jnt_convolve_2d_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                         int h, const InterpFilterParams* filter_params_x,
                                         const InterpFilterParams* filter_params_y, const int subpel_x_qn,
                                         const int subpel_y_qn, ConvolveParams* conv_params, int bd) {
    if (h == 2 || w == 2) {
        svt_av1_highbd_jnt_convolve_2d_c(src,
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
    DECLARE_ALIGNED(16, uint16_t, im_block[(MAX_SB_SIZE + MAX_FILTER_TAP) * MAX_SB_SIZE]);

    CONV_BUF_TYPE* dst16          = conv_params->dst;
    int            dst16_stride   = conv_params->dst_stride;
    const int      x_filter_taps  = get_filter_tap(filter_params_x, subpel_x_qn);
    const int      clamped_x_taps = x_filter_taps < 6 ? 6 : x_filter_taps;
    const int      y_filter_taps  = get_filter_tap(filter_params_y, subpel_y_qn);
    const int      clamped_y_taps = y_filter_taps < 6 ? 6 : y_filter_taps;

    const int im_h                = h + clamped_y_taps - 1;
    const int im_stride           = MAX_SB_SIZE;
    const int vert_offset         = clamped_y_taps / 2 - 1;
    const int horiz_offset        = clamped_x_taps / 2 - 1;
    const int round_offset_conv_x = (1 << (bd + FILTER_BITS - 1)) + (1 << (ROUND0_BITS - 1));
    const int y_offset_bits       = bd + 2 * FILTER_BITS - ROUND0_BITS;
    const int round_offset_conv_y = (1 << y_offset_bits);

    const uint16_t* src_ptr = src - vert_offset * src_stride - horiz_offset;

    const int16_t* x_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_x, subpel_x_qn & SUBPEL_MASK);
    const int16_t* y_filter_ptr = av1_get_interp_filter_subpel_kernel(*filter_params_y, subpel_y_qn & SUBPEL_MASK);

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
                                 round_offset_conv_x,
                                 x_filter_taps,
                                 3 - horiz_offset,
                                 HBD_FIRST_PASS,
                                 bd);

#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    }
#endif
    // Weighted averaging reads each intermediate row before overwriting it.
    const bool weighted = conv_params->do_average && conv_params->use_jnt_comp_avg;
    const bool avg      = conv_params->do_average && !weighted;
    uint16_t*  filtered = weighted ? im_block : avg ? dst : dst16;
    const int  stride   = weighted ? im_stride : avg ? dst_stride : dst16_stride;
    uint16_t*  ref      = avg ? dst16 : NULL;
    if (y_filter_taps <= 6) {
        highbd_filter_vertical(im_block,
                               im_stride,
                               filtered,
                               stride,
                               w,
                               h,
                               y_filter_ptr,
                               round_offset_conv_y,
                               6,
                               HBD_COMPOUND_2D,
                               ref,
                               dst16_stride,
                               bd);
    } else {
        highbd_filter_vertical(im_block,
                               im_stride,
                               filtered,
                               stride,
                               w,
                               h,
                               y_filter_ptr,
                               round_offset_conv_y,
                               8,
                               HBD_COMPOUND_2D,
                               ref,
                               dst16_stride,
                               bd);
    }
    if (weighted) {
        highbd_jnt_comp_avg_neon(im_block, im_stride, dst, dst_stride, w, h, conv_params, bd);
    }
}

void svt_av1_highbd_jnt_convolve_2d_copy_neon(const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int w,
                                              int h, const InterpFilterParams* filter_params_x,
                                              const InterpFilterParams* filter_params_y, const int32_t subpel_x_q4,
                                              const int32_t subpel_y_q4, ConvolveParams* conv_params, int bd) {
    if (h == 2 || w == 2) {
        svt_av1_highbd_jnt_convolve_2d_copy_c(src,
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

    const int rs  = conv_params->dst_stride;
    uint16_t* ref = conv_params->dst;
    if (!conv_params->do_average) {
        highbd_compound_avg(src, src_stride, NULL, 0, ref, rs, w, h, bd, true, NULL);
    } else if (conv_params->use_jnt_comp_avg) {
        highbd_compound_avg(src, src_stride, ref, rs, dst, dst_stride, w, h, bd, true, conv_params);
    } else {
        highbd_compound_avg(src, src_stride, ref, rs, dst, dst_stride, w, h, bd, true, NULL);
    }
}

void svt_aom_highbd_10_comp_avg_cached_neon(const uint16_t* cmp0, const uint16_t* cmp1, int stride0, int stride1,
                                            uint16_t* dst, int dst_stride, int w, int h) {
    highbd_compound_avg(cmp0, stride0, cmp1, stride1, dst, dst_stride, w, h, 10, false, NULL);
}

void svt_aom_highbd_10_fullpel_avg_neon(const uint16_t* src0, int stride0, const uint16_t* src1, int stride1,
                                        uint16_t* dst, int dst_stride, int w, int h) {
    assert(w == 4 || (w > 0 && !(w & 7)));
    do {
        if (w == 4) {
            vst1_u16(dst, vrhadd_u16(vld1_u16(src0), vld1_u16(src1)));
        } else {
            for (int x = 0; x < w; x += 8) {
                vst1q_u16(dst + x, vrhaddq_u16(vld1q_u16(src0 + x), vld1q_u16(src1 + x)));
            }
        }
        src0 += stride0;
        src1 += stride1;
        dst += dst_stride;
    } while (--h != 0);
}

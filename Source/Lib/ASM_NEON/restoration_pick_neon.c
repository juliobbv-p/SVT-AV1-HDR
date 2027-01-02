/*
 * Copyright (c) 2023, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <arm_neon.h>

#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "restoration.h"
#include "restoration_pick.h"

static inline void svt_calc_proj_params_r0_r1_lowbd_neon(const uint8_t* src8, int32_t width, int32_t height,
                                                         int32_t src_stride, const uint8_t* dat8, int32_t dat_stride,
                                                         int32_t* flt0, int32_t flt0_stride, int32_t* flt1,
                                                         int32_t flt1_stride, double H[2][2], double C[2]) {
    const int32_t size   = width * height;
    int64x2_t     h00_lo = vdupq_n_s64(0);
    int64x2_t     h00_hi = vdupq_n_s64(0);
    int64x2_t     h11_lo = vdupq_n_s64(0);
    int64x2_t     h11_hi = vdupq_n_s64(0);
    int64x2_t     h01_lo = vdupq_n_s64(0);
    int64x2_t     h01_hi = vdupq_n_s64(0);
    int64x2_t     c0_lo  = vdupq_n_s64(0);
    int64x2_t     c0_hi  = vdupq_n_s64(0);
    int64x2_t     c1_lo  = vdupq_n_s64(0);
    int64x2_t     c1_hi  = vdupq_n_s64(0);

    assert(width % 8 == 0);
    do {
        const uint8_t* src_ptr  = src8;
        const uint8_t* dat_ptr  = dat8;
        int32_t*       flt0_ptr = flt0;
        int32_t*       flt1_ptr = flt1;
        int            w        = width;
        do {
            uint8x8_t u     = vld1_u8(dat_ptr);
            uint8x8_t s     = vld1_u8(src_ptr);
            int32x4_t f0_lo = vld1q_s32(flt0_ptr);
            int32x4_t f0_hi = vld1q_s32(flt0_ptr + 4);
            int32x4_t f1_lo = vld1q_s32(flt1_ptr);
            int32x4_t f1_hi = vld1q_s32(flt1_ptr + 4);

            int16x8_t u_s16 = vreinterpretq_s16_u16(vshll_n_u8(u, SGRPROJ_RST_BITS));
            int16x8_t s_s16 = vreinterpretq_s16_u16(vshll_n_u8(s, SGRPROJ_RST_BITS));

            int32x4_t s_lo = vsubl_s16(vget_low_s16(s_s16), vget_low_s16(u_s16));
            int32x4_t s_hi = vsubl_s16(vget_high_s16(s_s16), vget_high_s16(u_s16));
            f0_lo          = vsubw_s16(f0_lo, vget_low_s16(u_s16));
            f0_hi          = vsubw_s16(f0_hi, vget_high_s16(u_s16));
            f1_lo          = vsubw_s16(f1_lo, vget_low_s16(u_s16));
            f1_hi          = vsubw_s16(f1_hi, vget_high_s16(u_s16));

            h00_lo = vmlal_s32(h00_lo, vget_low_s32(f0_lo), vget_low_s32(f0_lo));
            h00_lo = vmlal_s32(h00_lo, vget_high_s32(f0_lo), vget_high_s32(f0_lo));
            h00_hi = vmlal_s32(h00_hi, vget_low_s32(f0_hi), vget_low_s32(f0_hi));
            h00_hi = vmlal_s32(h00_hi, vget_high_s32(f0_hi), vget_high_s32(f0_hi));

            h11_lo = vmlal_s32(h11_lo, vget_low_s32(f1_lo), vget_low_s32(f1_lo));
            h11_lo = vmlal_s32(h11_lo, vget_high_s32(f1_lo), vget_high_s32(f1_lo));
            h11_hi = vmlal_s32(h11_hi, vget_low_s32(f1_hi), vget_low_s32(f1_hi));
            h11_hi = vmlal_s32(h11_hi, vget_high_s32(f1_hi), vget_high_s32(f1_hi));

            h01_lo = vmlal_s32(h01_lo, vget_low_s32(f0_lo), vget_low_s32(f1_lo));
            h01_lo = vmlal_s32(h01_lo, vget_high_s32(f0_lo), vget_high_s32(f1_lo));
            h01_hi = vmlal_s32(h01_hi, vget_low_s32(f0_hi), vget_low_s32(f1_hi));
            h01_hi = vmlal_s32(h01_hi, vget_high_s32(f0_hi), vget_high_s32(f1_hi));

            c0_lo = vmlal_s32(c0_lo, vget_low_s32(f0_lo), vget_low_s32(s_lo));
            c0_lo = vmlal_s32(c0_lo, vget_high_s32(f0_lo), vget_high_s32(s_lo));
            c0_hi = vmlal_s32(c0_hi, vget_low_s32(f0_hi), vget_low_s32(s_hi));
            c0_hi = vmlal_s32(c0_hi, vget_high_s32(f0_hi), vget_high_s32(s_hi));

            c1_lo = vmlal_s32(c1_lo, vget_low_s32(f1_lo), vget_low_s32(s_lo));
            c1_lo = vmlal_s32(c1_lo, vget_high_s32(f1_lo), vget_high_s32(s_lo));
            c1_hi = vmlal_s32(c1_hi, vget_low_s32(f1_hi), vget_low_s32(s_hi));
            c1_hi = vmlal_s32(c1_hi, vget_high_s32(f1_hi), vget_high_s32(s_hi));

            src_ptr += 8;
            dat_ptr += 8;
            flt0_ptr += 8;
            flt1_ptr += 8;
            w -= 8;
        } while (w != 0);

        src8 += src_stride;
        dat8 += dat_stride;
        flt0 += flt0_stride;
        flt1 += flt1_stride;
    } while (--height != 0);

    H[0][0] = (double)vaddvq_s64(vaddq_s64(h00_lo, h00_hi));
    H[0][1] = (double)vaddvq_s64(vaddq_s64(h01_lo, h01_hi));
    H[1][1] = (double)vaddvq_s64(vaddq_s64(h11_lo, h11_hi));
    C[0]    = (double)vaddvq_s64(vaddq_s64(c0_lo, c0_hi));
    C[1]    = (double)vaddvq_s64(vaddq_s64(c1_lo, c1_hi));

    H[0][0] /= size;
    H[0][1] /= size;
    H[1][1] /= size;
    H[1][0] = H[0][1];
    C[0] /= size;
    C[1] /= size;
}

static inline void svt_calc_proj_params_r0_lowbd_neon(const uint8_t* src8, int32_t width, int32_t height,
                                                      int32_t src_stride, const uint8_t* dat8, int32_t dat_stride,
                                                      int32_t* flt0, int32_t flt0_stride, double H[2][2], double C[2]) {
    const int32_t size   = width * height;
    int64x2_t     h00_lo = vdupq_n_s64(0);
    int64x2_t     h00_hi = vdupq_n_s64(0);
    int64x2_t     c0_lo  = vdupq_n_s64(0);
    int64x2_t     c0_hi  = vdupq_n_s64(0);

    assert(width % 8 == 0);
    do {
        const uint8_t* src_ptr  = src8;
        const uint8_t* dat_ptr  = dat8;
        int32_t*       flt0_ptr = flt0;
        int            w        = width;
        do {
            uint8x8_t u     = vld1_u8(dat_ptr);
            uint8x8_t s     = vld1_u8(src_ptr);
            int32x4_t f0_lo = vld1q_s32(flt0_ptr);
            int32x4_t f0_hi = vld1q_s32(flt0_ptr + 4);

            int16x8_t u_s16 = vreinterpretq_s16_u16(vshll_n_u8(u, SGRPROJ_RST_BITS));
            int16x8_t s_s16 = vreinterpretq_s16_u16(vshll_n_u8(s, SGRPROJ_RST_BITS));

            int32x4_t s_lo = vsubl_s16(vget_low_s16(s_s16), vget_low_s16(u_s16));
            int32x4_t s_hi = vsubl_s16(vget_high_s16(s_s16), vget_high_s16(u_s16));
            f0_lo          = vsubw_s16(f0_lo, vget_low_s16(u_s16));
            f0_hi          = vsubw_s16(f0_hi, vget_high_s16(u_s16));

            h00_lo = vmlal_s32(h00_lo, vget_low_s32(f0_lo), vget_low_s32(f0_lo));
            h00_lo = vmlal_s32(h00_lo, vget_high_s32(f0_lo), vget_high_s32(f0_lo));
            h00_hi = vmlal_s32(h00_hi, vget_low_s32(f0_hi), vget_low_s32(f0_hi));
            h00_hi = vmlal_s32(h00_hi, vget_high_s32(f0_hi), vget_high_s32(f0_hi));

            c0_lo = vmlal_s32(c0_lo, vget_low_s32(f0_lo), vget_low_s32(s_lo));
            c0_lo = vmlal_s32(c0_lo, vget_high_s32(f0_lo), vget_high_s32(s_lo));
            c0_hi = vmlal_s32(c0_hi, vget_low_s32(f0_hi), vget_low_s32(s_hi));
            c0_hi = vmlal_s32(c0_hi, vget_high_s32(f0_hi), vget_high_s32(s_hi));

            src_ptr += 8;
            dat_ptr += 8;
            flt0_ptr += 8;
            w -= 8;
        } while (w != 0);

        src8 += src_stride;
        dat8 += dat_stride;
        flt0 += flt0_stride;
    } while (--height != 0);

    H[0][0] = (double)vaddvq_s64(vaddq_s64(h00_lo, h00_hi));
    C[0]    = (double)vaddvq_s64(vaddq_s64(c0_lo, c0_hi));

    H[0][0] /= size;
    C[0] /= size;
}

static inline void svt_calc_proj_params_r1_lowbd_neon(const uint8_t* src8, int32_t width, int32_t height,
                                                      int32_t src_stride, const uint8_t* dat8, int32_t dat_stride,
                                                      int32_t* flt1, int32_t flt1_stride, double H[2][2], double C[2]) {
    const int32_t size   = width * height;
    int64x2_t     h11_lo = vdupq_n_s64(0);
    int64x2_t     h11_hi = vdupq_n_s64(0);
    int64x2_t     c1_lo  = vdupq_n_s64(0);
    int64x2_t     c1_hi  = vdupq_n_s64(0);

    assert(width % 8 == 0);
    do {
        const uint8_t* src_ptr  = src8;
        const uint8_t* dat_ptr  = dat8;
        int32_t*       flt1_ptr = flt1;
        int            w        = width;
        do {
            uint8x8_t u     = vld1_u8(dat_ptr);
            uint8x8_t s     = vld1_u8(src_ptr);
            int32x4_t f1_lo = vld1q_s32(flt1_ptr);
            int32x4_t f1_hi = vld1q_s32(flt1_ptr + 4);

            int16x8_t u_s16 = vreinterpretq_s16_u16(vshll_n_u8(u, SGRPROJ_RST_BITS));
            int16x8_t s_s16 = vreinterpretq_s16_u16(vshll_n_u8(s, SGRPROJ_RST_BITS));

            int32x4_t s_lo = vsubl_s16(vget_low_s16(s_s16), vget_low_s16(u_s16));
            int32x4_t s_hi = vsubl_s16(vget_high_s16(s_s16), vget_high_s16(u_s16));
            f1_lo          = vsubw_s16(f1_lo, vget_low_s16(u_s16));
            f1_hi          = vsubw_s16(f1_hi, vget_high_s16(u_s16));

            h11_lo = vmlal_s32(h11_lo, vget_low_s32(f1_lo), vget_low_s32(f1_lo));
            h11_lo = vmlal_s32(h11_lo, vget_high_s32(f1_lo), vget_high_s32(f1_lo));
            h11_hi = vmlal_s32(h11_hi, vget_low_s32(f1_hi), vget_low_s32(f1_hi));
            h11_hi = vmlal_s32(h11_hi, vget_high_s32(f1_hi), vget_high_s32(f1_hi));

            c1_lo = vmlal_s32(c1_lo, vget_low_s32(f1_lo), vget_low_s32(s_lo));
            c1_lo = vmlal_s32(c1_lo, vget_high_s32(f1_lo), vget_high_s32(s_lo));
            c1_hi = vmlal_s32(c1_hi, vget_low_s32(f1_hi), vget_low_s32(s_hi));
            c1_hi = vmlal_s32(c1_hi, vget_high_s32(f1_hi), vget_high_s32(s_hi));

            src_ptr += 8;
            dat_ptr += 8;
            flt1_ptr += 8;
            w -= 8;
        } while (w != 0);

        src8 += src_stride;
        dat8 += dat_stride;
        flt1 += flt1_stride;
    } while (--height != 0);

    H[1][1] = (double)vaddvq_s64(vaddq_s64(h11_lo, h11_hi));
    C[1]    = (double)vaddvq_s64(vaddq_s64(c1_lo, c1_hi));
    H[1][1] /= size;
    C[1] /= size;
}

// The function calls 3 subfunctions for the following cases :
// 1) When params->r[0] > 0 and params->r[1] > 0. In this case all elements
//    of C and H need to be computed.
// 2) When only params->r[0] > 0. In this case only H[0][0] and C[0] are
//    non-zero and need to be computed.
// 3) When only params->r[1] > 0. In this case only H[1][1] and C[1] are
//    non-zero and need to be computed.
static inline void av1_calc_proj_params_lowbd_neon(const uint8_t* src8, int32_t width, int32_t height,
                                                   int32_t src_stride, const uint8_t* dat8, int32_t dat_stride,
                                                   int32_t* flt0, int32_t flt0_stride, int32_t* flt1,
                                                   int32_t flt1_stride, double H[2][2], double C[2],
                                                   const SgrParamsType* params) {
    if (params->r[0] > 0 && params->r[1] > 0) {
        svt_calc_proj_params_r0_r1_lowbd_neon(
            src8, width, height, src_stride, dat8, dat_stride, flt0, flt0_stride, flt1, flt1_stride, H, C);
    } else if (params->r[0] > 0) {
        svt_calc_proj_params_r0_lowbd_neon(src8, width, height, src_stride, dat8, dat_stride, flt0, flt0_stride, H, C);
    } else if (params->r[1] > 0) {
        svt_calc_proj_params_r1_lowbd_neon(src8, width, height, src_stride, dat8, dat_stride, flt1, flt1_stride, H, C);
    }
}

static inline int16x8_t filter_residual(const int32_t* flt, uint16x8_t u) {
    const uint32x4_t lo = vsubw_u16(vreinterpretq_u32_s32(vld1q_s32(flt)), vget_low_u16(u));
    const uint32x4_t hi = vsubw_high_u16(vreinterpretq_u32_s32(vld1q_s32(flt + 4)), u);
    return vqmovn_high_s32(vqmovn_s32(vreinterpretq_s32_u32(lo)), vreinterpretq_s32_u32(hi));
}

static inline int64x2_t add_products(int64x2_t sum, int16x8_t a, int16x8_t b) {
    const int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
    return vpadalq_s32(sum, vmlal_high_s16(lo, a, b));
}

// Accumulate the normal equations and optionally save the residuals for refinement.
static inline bool av1_calc_proj_params_highbd_neon(const uint8_t* src8, int width, int height, int src_stride,
                                                    const uint8_t* dat8, int dat_stride, const int32_t* flt0,
                                                    int stride0, const int32_t* flt1, int stride1, double H[2][2],
                                                    double C[2], const SgrParamsType* params, SgrprojResiduals* res) {
    const uint16_t* src = CONVERT_TO_SHORTPTR(src8);
    const uint16_t* dat = CONVERT_TO_SHORTPTR(dat8);
    int64x2_t       h00 = vdupq_n_s64(0), h01 = vdupq_n_s64(0), h11 = vdupq_n_s64(0);
    int64x2_t       c0 = vdupq_n_s64(0), c1 = vdupq_n_s64(0);
    uint16x8_t      max0 = vdupq_n_u16(0), max1 = vdupq_n_u16(0), delta = vdupq_n_u16(0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; x += 8) {
            const uint16x8_t d    = vld1q_u16(dat + y * dat_stride + x);
            const uint16x8_t u    = vshlq_n_u16(d, SGRPROJ_RST_BITS);
            const int16x8_t  r0   = params->r[0] ? filter_residual(flt0 + y * stride0 + x, u) : vdupq_n_s16(0);
            const int16x8_t  r1   = params->r[1] ? filter_residual(flt1 + y * stride1 + x, u) : vdupq_n_s16(0);
            const int16x8_t  diff = vreinterpretq_s16_u16(vsubq_u16(d, vld1q_u16(src + y * src_stride + x)));
            max0                  = vmaxq_u16(max0, vreinterpretq_u16_s16(vabsq_s16(r0)));
            max1                  = vmaxq_u16(max1, vreinterpretq_u16_s16(vabsq_s16(r1)));
            h00                   = add_products(h00, r0, r0);
            h01                   = add_products(h01, r0, r1);
            h11                   = add_products(h11, r1, r1);
            c0                    = add_products(c0, r0, diff);
            c1                    = add_products(c1, r1, diff);
            if (res) {
                const int i = y * width + x;
                vst1q_s16(res->r0 + i, r0);
                vst1q_s16(res->r1 + i, r1);
                vst1q_s16(res->diff + i, diff);
                delta = vmaxq_u16(delta, vreinterpretq_u16_s16(vabdq_s16(r0, r1)));
            }
        }
    }
    // A saturated residual invalidates the narrow products and the stored planes.
    if (vmaxvq_u16(vmaxq_u16(max0, max1)) >= INT16_MAX) {
        return false;
    }
    if (res) {
        res->max_delta = vmaxvq_u16(delta);
        res->max_r1    = vmaxvq_u16(max1);
    }
    const double size = width * height;
    H[0][0]           = vaddvq_s64(h00) / size;
    H[0][1]           = vaddvq_s64(h01) / size;
    H[1][0]           = H[0][1];
    H[1][1]           = vaddvq_s64(h11) / size;
    C[0]              = -vaddvq_s64(c0) * (1 << SGRPROJ_RST_BITS) / size;
    C[1]              = -vaddvq_s64(c1) * (1 << SGRPROJ_RST_BITS) / size;
    return true;
}

static inline void get_proj_subspace(const uint8_t* src8, int32_t width, int32_t height, int32_t src_stride,
                                     const uint8_t* dat8, int32_t dat_stride, int32_t highbd, int32_t* flt0,
                                     int32_t stride0, int32_t* flt1, int32_t stride1, int32_t* xq,
                                     const SgrParamsType* params, SgrprojResiduals* res) {
    double H[2][2] = {{0, 0}, {0, 0}};
    double C[2]    = {0, 0};
    bool   valid   = width % 8 == 0;
    if (valid && highbd) {
        valid = av1_calc_proj_params_highbd_neon(
            src8, width, height, src_stride, dat8, dat_stride, flt0, stride0, flt1, stride1, H, C, params, res);
    }
    if (!valid) {
        if (res) {
            res->count = 0;
        }
        svt_get_proj_subspace_c(
            src8, width, height, src_stride, dat8, dat_stride, highbd, flt0, stride0, flt1, stride1, xq, params);
        return;
    }
    if (!highbd) {
        av1_calc_proj_params_lowbd_neon(
            src8, width, height, src_stride, dat8, dat_stride, flt0, stride0, flt1, stride1, H, C, params);
    }
    svt_av1_solve_proj_subspace(H, C, xq, params);
}

void svt_get_proj_subspace_neon(const uint8_t* src8, int32_t width, int32_t height, int32_t src_stride,
                                const uint8_t* dat8, int32_t dat_stride, int32_t highbd, int32_t* flt0, int32_t stride0,
                                int32_t* flt1, int32_t stride1, int32_t* xq, const SgrParamsType* params) {
    get_proj_subspace(
        src8, width, height, src_stride, dat8, dat_stride, highbd, flt0, stride0, flt1, stride1, xq, params, NULL);
}

static AOM_FORCE_INLINE int64_t residual_error(const SgrprojResiduals* res, int xq0, int xq1, bool narrow) {
    int64x2_t sum = vdupq_n_s64(0);
    // Widen after at most 16 squared errors per lane, including for 12-bit input.
    for (int start = 0; start < res->count; start += 128) {
        const int end = AOMMIN(start + 128, res->count);
        int32x4_t lo  = vdupq_n_s32(0);
        int32x4_t hi  = vdupq_n_s32(0);
        for (int i = start; i < end; i += 8) {
            const int16x8_t r0   = vld1q_s16(res->r0 + i);
            const int16x8_t r1   = vld1q_s16(res->r1 + i);
            const int16x8_t diff = vld1q_s16(res->diff + i);
            int16x8_t       e;
            if (narrow) {
                const int16x8_t v = vmlaq_n_s16(vmulq_n_s16(r0, xq0), r1, xq1);
                e                 = vrsraq_n_s16(diff, v, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
            } else {
                const int32x4_t a = vmlal_n_s16(vmull_n_s16(vget_low_s16(r0), xq0), vget_low_s16(r1), xq1);
                const int32x4_t b = vmlal_high_n_s16(vmull_high_n_s16(r0, xq0), r1, xq1);
                const int16x4_t v = vrshrn_n_s32(a, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
                e                 = vaddq_s16(diff, vrshrn_high_n_s32(v, b, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS));
            }
            lo = vmlal_s16(lo, vget_low_s16(e), vget_low_s16(e));
            hi = vmlal_high_s16(hi, e, e);
        }
        sum = vpadalq_s32(sum, lo);
        sum = vpadalq_s32(sum, hi);
    }
    return vaddvq_s64(sum);
}

int64_t svt_av1_proj_residual_error_neon(const SgrprojSearch* s, const int32_t* xq) {
    const SgrprojResiduals* res = &s->res;
    if (!res->count) {
        return svt_av1_proj_residual_error_c(s, xq);
    }
    // Bound xq0 * (r0 - r1) + (xq0 + xq1) * r1 before the rounding shift.
    const int bound = abs(xq[0]) * res->max_delta + abs(xq[0] + xq[1]) * res->max_r1;
    if (bound <= INT16_MAX) {
        return residual_error(res, xq[0], xq[1], true);
    }
    return residual_error(res, xq[0], xq[1], false);
}

void svt_av1_prepare_sgrproj_neon(SgrprojSearch* s, int32_t* xq) {
    const int w = s->width, h = s->height;
    const int stride = s->flt_stride;
    const int n      = w * h;
    const int offset = stride * h;
    int32_t*  flt0   = s->flt0;
    int32_t*  flt1   = s->flt1;

    // Keep the filter outputs intact until the clipped error is known.
    SgrprojResiduals* res = NULL;
    if (s->highbd && s->refine && offset + n <= RESTORATION_UNITPELS_MAX) {
        res        = &s->res;
        res->r0    = (int16_t*)(flt0 + offset);
        res->r1    = (int16_t*)(flt1 + offset);
        res->diff  = res->r0 + n;
        res->count = n;
    } else {
        s->res.count = 0;
    }
    get_proj_subspace(
        s->src, w, h, s->src_stride, s->dat, s->dat_stride, s->highbd, flt0, stride, flt1, stride, xq, s->params, res);
}

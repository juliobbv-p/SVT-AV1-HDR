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

#ifndef HIGHBD_WARP_PLANE_NEON_KERNELS_H_
#define HIGHBD_WARP_PLANE_NEON_KERNELS_H_

#include "warp_filter_neon.h"

static AOM_FORCE_INLINE int16x8_t highbd_horizontal_filter_4x1_f4(int16x8_t rv0, int16x8_t rv1, int16x8_t rv2,
                                                                  int16x8_t rv3, int bd, int sx, int alpha) {
    int16x8_t f[4];
    load_filters_4(f, sx, alpha);

    int32x4_t m0 = vmull_s16(vget_low_s16(f[0]), vget_low_s16(rv0));
    m0           = vmlal_s16(m0, vget_high_s16(f[0]), vget_high_s16(rv0));
    int32x4_t m1 = vmull_s16(vget_low_s16(f[1]), vget_low_s16(rv1));
    m1           = vmlal_s16(m1, vget_high_s16(f[1]), vget_high_s16(rv1));
    int32x4_t m2 = vmull_s16(vget_low_s16(f[2]), vget_low_s16(rv2));
    m2           = vmlal_s16(m2, vget_high_s16(f[2]), vget_high_s16(rv2));
    int32x4_t m3 = vmull_s16(vget_low_s16(f[3]), vget_low_s16(rv3));
    m3           = vmlal_s16(m3, vget_high_s16(f[3]), vget_high_s16(rv3));

    int32x4_t m0123[] = {m0, m1, m2, m3};

    const int offset_const = (1 << (bd + FILTER_BITS - 1)) + (1 << (ROUND0_BITS - 1));

    int32x4_t res = horizontal_add_4d_s32x4(m0123);
    res           = vaddq_s32(res, vdupq_n_s32(offset_const));
    return vcombine_s16(vshrn_n_s32(res, ROUND0_BITS), vdup_n_s16(0));
}

static AOM_FORCE_INLINE int16x8_t highbd_horizontal_filter_8x1_f8(int16x8_t rv0, int16x8_t rv1, int16x8_t rv2,
                                                                  int16x8_t rv3, int16x8_t rv4, int16x8_t rv5,
                                                                  int16x8_t rv6, int16x8_t rv7, int bd, int sx,
                                                                  int alpha) {
    int16x8_t f[8];
    load_filters_8(f, sx, alpha);

    int32x4_t m0 = vmull_s16(vget_low_s16(f[0]), vget_low_s16(rv0));
    m0           = vmlal_s16(m0, vget_high_s16(f[0]), vget_high_s16(rv0));
    int32x4_t m1 = vmull_s16(vget_low_s16(f[1]), vget_low_s16(rv1));
    m1           = vmlal_s16(m1, vget_high_s16(f[1]), vget_high_s16(rv1));
    int32x4_t m2 = vmull_s16(vget_low_s16(f[2]), vget_low_s16(rv2));
    m2           = vmlal_s16(m2, vget_high_s16(f[2]), vget_high_s16(rv2));
    int32x4_t m3 = vmull_s16(vget_low_s16(f[3]), vget_low_s16(rv3));
    m3           = vmlal_s16(m3, vget_high_s16(f[3]), vget_high_s16(rv3));
    int32x4_t m4 = vmull_s16(vget_low_s16(f[4]), vget_low_s16(rv4));
    m4           = vmlal_s16(m4, vget_high_s16(f[4]), vget_high_s16(rv4));
    int32x4_t m5 = vmull_s16(vget_low_s16(f[5]), vget_low_s16(rv5));
    m5           = vmlal_s16(m5, vget_high_s16(f[5]), vget_high_s16(rv5));
    int32x4_t m6 = vmull_s16(vget_low_s16(f[6]), vget_low_s16(rv6));
    m6           = vmlal_s16(m6, vget_high_s16(f[6]), vget_high_s16(rv6));
    int32x4_t m7 = vmull_s16(vget_low_s16(f[7]), vget_low_s16(rv7));
    m7           = vmlal_s16(m7, vget_high_s16(f[7]), vget_high_s16(rv7));

    int32x4_t m0123[] = {m0, m1, m2, m3};
    int32x4_t m4567[] = {m4, m5, m6, m7};

    const int offset_const = (1 << (bd + FILTER_BITS - 1)) + (1 << (ROUND0_BITS - 1));

    int32x4_t res0 = horizontal_add_4d_s32x4(m0123);
    int32x4_t res1 = horizontal_add_4d_s32x4(m4567);
    res0           = vaddq_s32(res0, vdupq_n_s32(offset_const));
    res1           = vaddq_s32(res1, vdupq_n_s32(offset_const));
    return vcombine_s16(vshrn_n_s32(res0, ROUND0_BITS), vshrn_n_s32(res1, ROUND0_BITS));
}

static AOM_FORCE_INLINE int16x8_t highbd_horizontal_filter_4x1_f1(int16x8_t rv0, int16x8_t rv1, int16x8_t rv2,
                                                                  int16x8_t rv3, int bd, int sx) {
    int16x8_t f = load_filters_1(sx);

    int32x4_t m0 = vmull_s16(vget_low_s16(f), vget_low_s16(rv0));
    m0           = vmlal_s16(m0, vget_high_s16(f), vget_high_s16(rv0));
    int32x4_t m1 = vmull_s16(vget_low_s16(f), vget_low_s16(rv1));
    m1           = vmlal_s16(m1, vget_high_s16(f), vget_high_s16(rv1));
    int32x4_t m2 = vmull_s16(vget_low_s16(f), vget_low_s16(rv2));
    m2           = vmlal_s16(m2, vget_high_s16(f), vget_high_s16(rv2));
    int32x4_t m3 = vmull_s16(vget_low_s16(f), vget_low_s16(rv3));
    m3           = vmlal_s16(m3, vget_high_s16(f), vget_high_s16(rv3));

    int32x4_t m0123[] = {m0, m1, m2, m3};

    const int offset_const = (1 << (bd + FILTER_BITS - 1)) + (1 << (ROUND0_BITS - 1));

    int32x4_t res = horizontal_add_4d_s32x4(m0123);
    res           = vaddq_s32(res, vdupq_n_s32(offset_const));
    return vcombine_s16(vshrn_n_s32(res, ROUND0_BITS), vdup_n_s16(0));
}

static AOM_FORCE_INLINE int16x8_t highbd_horizontal_filter_8x1_f1(int16x8_t rv0, int16x8_t rv1, int16x8_t rv2,
                                                                  int16x8_t rv3, int16x8_t rv4, int16x8_t rv5,
                                                                  int16x8_t rv6, int16x8_t rv7, int bd, int sx) {
    int16x8_t f = load_filters_1(sx);

    int32x4_t m0 = vmull_s16(vget_low_s16(f), vget_low_s16(rv0));
    m0           = vmlal_s16(m0, vget_high_s16(f), vget_high_s16(rv0));
    int32x4_t m1 = vmull_s16(vget_low_s16(f), vget_low_s16(rv1));
    m1           = vmlal_s16(m1, vget_high_s16(f), vget_high_s16(rv1));
    int32x4_t m2 = vmull_s16(vget_low_s16(f), vget_low_s16(rv2));
    m2           = vmlal_s16(m2, vget_high_s16(f), vget_high_s16(rv2));
    int32x4_t m3 = vmull_s16(vget_low_s16(f), vget_low_s16(rv3));
    m3           = vmlal_s16(m3, vget_high_s16(f), vget_high_s16(rv3));
    int32x4_t m4 = vmull_s16(vget_low_s16(f), vget_low_s16(rv4));
    m4           = vmlal_s16(m4, vget_high_s16(f), vget_high_s16(rv4));
    int32x4_t m5 = vmull_s16(vget_low_s16(f), vget_low_s16(rv5));
    m5           = vmlal_s16(m5, vget_high_s16(f), vget_high_s16(rv5));
    int32x4_t m6 = vmull_s16(vget_low_s16(f), vget_low_s16(rv6));
    m6           = vmlal_s16(m6, vget_high_s16(f), vget_high_s16(rv6));
    int32x4_t m7 = vmull_s16(vget_low_s16(f), vget_low_s16(rv7));
    m7           = vmlal_s16(m7, vget_high_s16(f), vget_high_s16(rv7));

    int32x4_t m0123[] = {m0, m1, m2, m3};
    int32x4_t m4567[] = {m4, m5, m6, m7};

    const int offset_const = (1 << (bd + FILTER_BITS - 1)) + (1 << (ROUND0_BITS - 1));

    int32x4_t res0 = horizontal_add_4d_s32x4(m0123);
    int32x4_t res1 = horizontal_add_4d_s32x4(m4567);
    res0           = vaddq_s32(res0, vdupq_n_s32(offset_const));
    res1           = vaddq_s32(res1, vdupq_n_s32(offset_const));
    return vcombine_s16(vshrn_n_s32(res0, ROUND0_BITS), vshrn_n_s32(res1, ROUND0_BITS));
}

static AOM_FORCE_INLINE int32x4_t vertical_filter_4x1_f1(const int16x8_t* tmp, int sy) {
    const int16x8_t f     = load_filters_1(sy);
    const int16x4_t f0123 = vget_low_s16(f);
    const int16x4_t f4567 = vget_high_s16(f);

    int32x4_t m0123 = vmull_lane_s16(vget_low_s16(tmp[0]), f0123, 0);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[1]), f0123, 1);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[2]), f0123, 2);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[3]), f0123, 3);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[4]), f4567, 0);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[5]), f4567, 1);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[6]), f4567, 2);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[7]), f4567, 3);
    return m0123;
}

static AOM_FORCE_INLINE int32x4x2_t vertical_filter_8x1_f1(const int16x8_t* tmp, int sy) {
    const int16x8_t f     = load_filters_1(sy);
    const int16x4_t f0123 = vget_low_s16(f);
    const int16x4_t f4567 = vget_high_s16(f);

    int32x4_t m0123 = vmull_lane_s16(vget_low_s16(tmp[0]), f0123, 0);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[1]), f0123, 1);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[2]), f0123, 2);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[3]), f0123, 3);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[4]), f4567, 0);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[5]), f4567, 1);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[6]), f4567, 2);
    m0123           = vmlal_lane_s16(m0123, vget_low_s16(tmp[7]), f4567, 3);

    int32x4_t m4567 = vmull_lane_s16(vget_high_s16(tmp[0]), f0123, 0);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[1]), f0123, 1);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[2]), f0123, 2);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[3]), f0123, 3);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[4]), f4567, 0);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[5]), f4567, 1);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[6]), f4567, 2);
    m4567           = vmlal_lane_s16(m4567, vget_high_s16(tmp[7]), f4567, 3);
    return (int32x4x2_t){{m0123, m4567}};
}

static AOM_FORCE_INLINE int32x4_t vertical_filter_4x1_f4(const int16x8_t* tmp, int sy, int gamma) {
    int16x8_t s0, s1, s2, s3;
    transpose_elems_s16_4x8(vget_low_s16(tmp[0]),
                            vget_low_s16(tmp[1]),
                            vget_low_s16(tmp[2]),
                            vget_low_s16(tmp[3]),
                            vget_low_s16(tmp[4]),
                            vget_low_s16(tmp[5]),
                            vget_low_s16(tmp[6]),
                            vget_low_s16(tmp[7]),
                            &s0,
                            &s1,
                            &s2,
                            &s3);

    int16x8_t f[4];
    load_filters_4(f, sy, gamma);

    int32x4_t m0 = vmull_s16(vget_low_s16(s0), vget_low_s16(f[0]));
    m0           = vmlal_s16(m0, vget_high_s16(s0), vget_high_s16(f[0]));
    int32x4_t m1 = vmull_s16(vget_low_s16(s1), vget_low_s16(f[1]));
    m1           = vmlal_s16(m1, vget_high_s16(s1), vget_high_s16(f[1]));
    int32x4_t m2 = vmull_s16(vget_low_s16(s2), vget_low_s16(f[2]));
    m2           = vmlal_s16(m2, vget_high_s16(s2), vget_high_s16(f[2]));
    int32x4_t m3 = vmull_s16(vget_low_s16(s3), vget_low_s16(f[3]));
    m3           = vmlal_s16(m3, vget_high_s16(s3), vget_high_s16(f[3]));

    int32x4_t m0123[] = {m0, m1, m2, m3};
    return horizontal_add_4d_s32x4(m0123);
}

static AOM_FORCE_INLINE int32x4x2_t vertical_filter_8x1_f8(const int16x8_t* tmp, int sy, int gamma) {
    int32x4x2_t sums;
    warp_vertical_8x1_neon(tmp, &sums.val[0], &sums.val[1], warp_filter_offset(sy), gamma);
    return sums;
}

#endif // HIGHBD_WARP_PLANE_NEON_KERNELS_H_

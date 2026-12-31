/*
 * Copyright (c) 2022, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <arm_neon.h>

#include "common_dsp_rtcd.h"
#include "definitions.h"
#include "mem_neon.h"
#include "transpose_neon.h"

// Pack p and q in one vector for a single edge and separate vectors for a pair.
// The filter reads both sides from the edge outwards.
typedef struct {
    uint16x8_t side[2][8];
} LpfSamples;

static inline uint16x8_t convert_to_unsigned_pixel_u16(int16x8_t val, int bitdepth) {
    const int16x8_t  low  = vdupq_n_s16(0);
    const uint16x8_t high = vdupq_n_u16((1 << bitdepth) - 1);

    return vminq_u16(vreinterpretq_u16_s16(vmaxq_s16(val, low)), high);
}

static inline uint16x8x2_t permute_acdb64(const uint16x8_t ab, const uint16x8_t cd) {
    uint16x8x2_t acdb;
    // ab cd -> ac
    acdb.val[0] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u16(ab), vreinterpretq_u64_u16(cd)));
    // ab cd -> db
    acdb.val[1] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u16(cd), vreinterpretq_u64_u16(ab)));
    return acdb;
}

static const uint8_t rev_low_half_tbl[16] = {6, 7, 4, 5, 2, 3, 0, 1, 8, 9, 10, 11, 12, 13, 14, 15};

static inline uint16x8_t reverse_low_half(const uint16x8_t a) {
    uint8x16_t idx = vld1q_u8(rev_low_half_tbl);
    return vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(a), idx));
}

static AOM_FORCE_INLINE void load_four(uint16_t* s, int pitch, uint16x8_t a[8], int n, bool vert) {
    if (!vert) {
        for (int i = 0; i < n / 2; i++) {
            a[i] = vcombine_u16(vld1_u16(s - (i + 1) * pitch), vld1_u16(s + i * pitch));
        }
    } else if (n == 4) {
        uint16x4_t x[4];
        load_u16_4x4(s - 2, pitch, &x[0], &x[1], &x[2], &x[3]);
        transpose_array_inplace_u16_4x4(x);
        a[0] = vcombine_u16(x[1], x[2]);
        a[1] = vcombine_u16(x[0], x[3]);
    } else if (n == 14) {
        uint16x8_t p[4], q[4];
        load_u16_8x4(s - 8, pitch, &p[0], &p[1], &p[2], &p[3]);
        load_u16_8x4(s, pitch, &q[0], &q[1], &q[2], &q[3]);
        transpose_array_inplace_u16_4x8(p);
        transpose_array_inplace_u16_4x8(q);
        for (int j = 0; j < 4; j++) {
            a[j]     = vextq_u16(p[3 - j], q[j], 4);
            a[j + 4] = vcombine_u16(vget_low_u16(p[3 - j]), vget_high_u16(q[j]));
        }
    } else {
        load_u16_8x4(s - 4, pitch, &a[0], &a[1], &a[2], &a[3]);
        loop_filter_transpose_u16_4x8q(a);
    }
}

static AOM_FORCE_INLINE void store_four(uint16_t* s, int pitch, uint16x8_t a[8], int n, bool vert) {
    if (!vert) {
        for (int i = 0; i < (n == 4 ? 2 : n / 2 - 1); i++) {
            vst1_u16(s - (i + 1) * pitch, vget_low_u16(a[i]));
            vst1_u16(s + i * pitch, vget_high_u16(a[i]));
        }
    } else if (n <= 6) {
        uint16x4_t x[4] = {vget_low_u16(a[1]), vget_low_u16(a[0]), vget_high_u16(a[0]), vget_high_u16(a[1])};
        transpose_array_inplace_u16_4x4(x);
        store_u16_4x4(s - 2, pitch, x[0], x[1], x[2], x[3]);
    } else if (n == 14) {
        uint16x8_t p[4], q[4];
        for (int j = 0; j < 4; j++) {
            const uint16x8x2_t t = permute_acdb64(a[j + 4], a[j]);
            p[3 - j]             = t.val[0];
            q[j]                 = t.val[1];
        }
        transpose_array_inplace_u16_4x8(p);
        transpose_array_inplace_u16_4x8(q);
        store_u16_8x4(s - 8, pitch, p[0], p[1], p[2], p[3]);
        store_u16_8x4(s, pitch, q[0], q[1], q[2], q[3]);
    } else {
        transpose_array_inplace_u16_4x8(a);
        store_u16_8x4(s - 4,
                      pitch,
                      reverse_low_half(a[0]),
                      reverse_low_half(a[1]),
                      reverse_low_half(a[2]),
                      reverse_low_half(a[3]));
    }
}

static inline void transpose_lpf(uint16x8_t x[8]) {
    transpose_elems_inplace_u16_8x8(&x[0], &x[1], &x[2], &x[3], &x[4], &x[5], &x[6], &x[7]);
}

static AOM_FORCE_INLINE void load_eight(uint16_t* s, int pitch, int n, bool vert, uint16x8_t p[8], uint16x8_t q[8]) {
    if (!vert) {
        for (int i = 0; i < n / 2; i++) {
            p[i] = vld1q_u16(s - (i + 1) * pitch);
            q[i] = vld1q_u16(s + i * pitch);
        }
    } else if (n == 14) {
        for (int i = 0; i < 8; i++) {
            p[i] = vld1q_u16(s + i * pitch - 8);
            q[i] = vld1q_u16(s + i * pitch);
        }
        transpose_lpf(p);
        transpose_lpf(q);
        for (int j = 0; j < 4; j++) {
            uint16x8_t u = p[7 - j];
            p[7 - j]     = p[j];
            p[j]         = u;
        }
    } else {
        uint16x8_t x[8];
        for (int i = 0; i < 8; i++) {
            x[i] = vld1q_u16(s + i * pitch - 4);
        }
        transpose_lpf(x);
        for (int i = 0; i < 4; i++) {
            p[i] = x[3 - i];
            q[i] = x[4 + i];
        }
    }
}

static AOM_FORCE_INLINE void store_eight(uint16_t* s, int pitch, int n, bool vert, uint16x8_t p[8], uint16x8_t q[8]) {
    if (!vert) {
        for (int i = 0; i < (n > 4 ? n / 2 - 1 : 2); i++) {
            vst1q_u16(s - (i + 1) * pitch, p[i]);
            vst1q_u16(s + i * pitch, q[i]);
        }
    } else if (n == 14) {
        for (int j = 0; j < 4; j++) {
            uint16x8_t u = p[7 - j];
            p[7 - j]     = p[j];
            p[j]         = u;
        }
        transpose_lpf(p);
        transpose_lpf(q);
        for (int i = 0; i < 8; i++) {
            vst1q_u16(s + i * pitch - 8, p[i]);
            vst1q_u16(s + i * pitch, q[i]);
        }
    } else {
        uint16x8_t x[8];
        for (int i = 0; i < 4; i++) {
            x[3 - i] = p[i];
            x[4 + i] = q[i];
        }
        transpose_lpf(x);
        for (int i = 0; i < 8; i++) {
            vst1q_u16(s + i * pitch - 4, x[i]);
        }
    }
}

static inline int16x8_t clamp_s16(int16x8_t x, int16x8_t lo, int16x8_t hi) {
    return vminq_s16(vmaxq_s16(x, lo), hi);
}

// Zero the correction before rounding for disabled taps.
static AOM_FORCE_INLINE void narrow_filter(const LpfSamples* src, LpfSamples* out, uint16x8_t mask, uint16x8_t hev,
                                           int bd, bool dual) {
    const uint16x8_t* p      = src->side[0];
    const uint16x8_t* q      = src->side[1];
    uint16x8_t*       a      = out->side[0];
    uint16x8_t*       b      = out->side[1];
    const int16x8_t   minval = vdupq_n_s16(-(1 << (bd - 1)));
    const int16x8_t   maxval = vdupq_n_s16((1 << (bd - 1)) - 1);
    const int16x8_t   d      = vreinterpretq_s16_u16(vsubq_u16(q[0], p[0]));
    const int16x8_t   m      = vreinterpretq_s16_u16(vsubq_u16(p[1], q[1]));
    const int16x8_t   f      = vandq_s16(
        vmlaq_n_s16(vandq_s16(clamp_s16(m, minval, maxval), vreinterpretq_s16_u16(hev)), d, 3),
        vreinterpretq_s16_u16(mask));
    const int16x8_t f1 = vshrq_n_s16(clamp_s16(vaddq_s16(f, vdupq_n_s16(4)), minval, maxval), 3);
    const int16x8_t f2 = vshrq_n_s16(clamp_s16(vaddq_s16(f, vdupq_n_s16(3)), minval, maxval), 3);
    const int16x8_t f3 = vbicq_s16(vrshrq_n_s16(f1, 1), vreinterpretq_s16_u16(hev));
    if (dual) {
        a[0] = convert_to_unsigned_pixel_u16(vaddq_s16(vreinterpretq_s16_u16(p[0]), f2), bd);
        a[1] = convert_to_unsigned_pixel_u16(vaddq_s16(vreinterpretq_s16_u16(p[1]), f3), bd);
        b[0] = convert_to_unsigned_pixel_u16(vsubq_s16(vreinterpretq_s16_u16(q[0]), f1), bd);
        b[1] = convert_to_unsigned_pixel_u16(vsubq_s16(vreinterpretq_s16_u16(q[1]), f3), bd);

    } else {
        const int16x8_t c0 = vcombine_s16(vget_low_s16(f2), vneg_s16(vget_low_s16(f1)));
        const int16x8_t c1 = vcombine_s16(vget_low_s16(f3), vneg_s16(vget_low_s16(f3)));
        a[0]               = convert_to_unsigned_pixel_u16(vaddq_s16(vreinterpretq_s16_u16(p[0]), c0), bd);
        a[1]               = convert_to_unsigned_pixel_u16(vaddq_s16(vreinterpretq_s16_u16(p[1]), c1), bd);
    }
}

static AOM_FORCE_INLINE void load_edge(LpfSamples* samples, uint16_t* s, int pitch, int n, bool vert, bool dual) {
    uint16x8_t* p = samples->side[0];
    uint16x8_t* q = samples->side[1];
    if (dual) {
        load_eight(s, pitch, n, vert, p, q);
    } else {
        load_four(s, pitch, p, n, vert);
        for (int i = 0; i < n / 2; i++) {
            q[i] = vextq_u16(p[i], p[i], 4);
        }
    }
}

static AOM_FORCE_INLINE void store_edge(LpfSamples* samples, uint16_t* s, int pitch, int n, bool vert, bool dual) {
    if (dual) {
        store_eight(s, pitch, n, vert, samples->side[0], samples->side[1]);
    } else {
        store_four(s, pitch, samples->side[0], n, vert);
    }
}

// The 14-tap weights sum to 16, so the running sum fits in 16 bits even at 12 bits.
static AOM_FORCE_INLINE void wide_filter6(const uint16x8_t* p, const uint16x8_t* q, uint16x8_t* out) {
    uint16x8_t sum             = vaddq_u16(p[2], p[1]);
    sum                        = vaddq_u16(sum, p[0]);
    const uint16x8_t outer_sum = vaddq_u16(p[2], q[0]);
    sum                        = vmlaq_n_u16(outer_sum, sum, 2);
    out[1]                     = vrshrq_n_u16(sum, 3);
    sum                        = vmlsq_n_u16(sum, p[2], 2);
    sum                        = vaddq_u16(sum, vaddq_u16(q[0], q[1]));
    out[0]                     = vrshrq_n_u16(sum, 3);
}

static AOM_FORCE_INLINE void wide_filter8(const uint16x8_t* p, const uint16x8_t* q, uint16x8_t* out) {
    const uint16x8_t p23 = vaddq_u16(p[3], p[2]);
    const uint16x8_t p01 = vaddq_u16(p[0], p[1]);
    uint16x8_t       sum = vmlaq_n_u16(p01, p23, 2);
    sum                  = vaddq_u16(sum, p[3]);
    sum                  = vaddq_u16(sum, q[0]);
    out[2]               = vrshrq_n_u16(sum, 3);
    sum                  = vsubq_u16(sum, p23);
    sum                  = vaddq_u16(sum, vaddq_u16(p[1], q[1]));
    out[1]               = vrshrq_n_u16(sum, 3);
    sum                  = vsubq_u16(sum, vaddq_u16(p[3], p[1]));
    sum                  = vaddq_u16(sum, vaddq_u16(p[0], q[2]));
    out[0]               = vrshrq_n_u16(sum, 3);
}

static AOM_FORCE_INLINE void wide_filter14(const uint16x8_t* p, const uint16x8_t* q, uint16x8_t* out) {
    const uint16x8_t p6x7 = vsubq_u16(vshlq_n_u16(p[6], 3), p[6]);
    const uint16x8_t p45  = vaddq_u16(p[5], p[4]);
    uint16x8_t       sum  = vmlaq_n_u16(p6x7, p45, 2);
    sum                   = vaddq_u16(vaddq_u16(p[3], p[2]), sum);
    sum                   = vaddq_u16(vaddq_u16(p[1], p[0]), sum);
    sum                   = vaddq_u16(sum, q[0]);
    out[5]                = vrshrq_n_u16(sum, 4);
    for (int i = 4; i >= 0; i--) {
        const uint16x8_t next = i ? p[i - 1] : q[0];
        sum                   = vsubq_u16(sum, vaddq_u16(p[6], p[i + 2]));
        sum                   = vaddq_u16(sum, vaddq_u16(next, q[5 - i]));
        out[i]                = vrshrq_n_u16(sum, 4);
    }
}

static inline uint16x8_t abs_both(const uint16x8_t* p, const uint16x8_t* q, int i, int j) {
    return vmaxq_u16(vabdq_u16(p[i], p[j]), vabdq_u16(q[i], q[j]));
}

static inline bool any_enabled(uint16x8_t m, bool dual) {
    return dual ? vmaxvq_u16(m) != 0 : vgetq_lane_u64(vreinterpretq_u64_u16(m), 0) != 0;
}

static inline bool all_enabled(uint16x8_t m, bool dual) {
    return dual ? vminvq_u16(m) != 0 : vgetq_lane_s64(vreinterpretq_s64_u16(m), 0) == -1;
}

static AOM_FORCE_INLINE void filter_lpf_block(uint16_t* s, int pitch, int n, bool vert, bool dual, int blimit,
                                              int limit, int thresh, int bd) {
    LpfSamples src;
    load_edge(&src, s, pitch, n, vert, dual);
    uint16x8_t*      p     = src.side[0];
    uint16x8_t*      q     = src.side[1];
    const int        tol   = 1 << (bd - 8);
    const int        sides = dual ? 2 : 1;
    const uint16x8_t d     = abs_both(p, q, 0, 1);
    const uint16x8_t outer = vcleq_u16(
        vaddq_u16(vshlq_n_u16(vabdq_u16(p[0], q[0]), 1), vshrq_n_u16(vabdq_u16(p[1], q[1]), 1)),
        vdupq_n_u16(blimit * tol));
    uint16x8_t inner = d;
    for (int i = 2; i < AOMMIN(n / 2, 4); i++) {
        inner = vmaxq_u16(inner, abs_both(p, q, i, i - 1));
    }
    const uint16x8_t mask = vandq_u16(outer, vcleq_u16(inner, vdupq_n_u16(limit * tol)));
    const uint16x8_t hev  = vcgtq_u16(d, vdupq_n_u16(thresh * tol));
    uint16x8_t       flat = d;
    for (int i = 2; i < AOMMIN(n / 2, 4); i++) {
        flat = vmaxq_u16(flat, abs_both(p, q, 0, i));
    }
    flat = vandq_u16(mask, vcleq_u16(flat, vdupq_n_u16(tol)));
    if (n == 4 || (n >= 8 && !any_enabled(flat, dual))) {
        narrow_filter(&src, &src, mask, hev, bd, dual);
        store_edge(&src, s, pitch, 4, vert, dual);
        return;
    }
    uint16x8_t wide = vdupq_n_u16(0);
    if (n == 14) {
        for (int i = 4; i < 7; i++) {
            wide = vmaxq_u16(wide, abs_both(p, q, 0, i));
        }
        wide = vandq_u16(flat, vcleq_u16(wide, vdupq_n_u16(tol)));
    }
    // For mixed edges, select the longest enabled filter per lane.
    LpfSamples out;
    if ((n == 14 && all_enabled(wide, dual)) || (n == 6 && all_enabled(flat, dual))) {
        for (int j = 0; j < sides; j++) {
            if (n == 14) {
                wide_filter14(src.side[j], src.side[1 - j], out.side[j]);
            } else {
                wide_filter6(src.side[j], src.side[1 - j], out.side[j]);
            }
        }
    } else {
        narrow_filter(&src, &out, mask, hev, bd, dual);
        for (int j = 0; j < sides; j++) {
            uint16x8_t  t[6];
            uint16x8_t* x = src.side[j];
            uint16x8_t* y = src.side[1 - j];
            uint16x8_t* o = out.side[j];
            if (n == 6) {
                wide_filter6(x, y, t);
            } else {
                wide_filter8(x, y, t);
            }
            o[0] = vbslq_u16(flat, t[0], o[0]);
            o[1] = vbslq_u16(flat, t[1], o[1]);
            if (n >= 8) {
                o[2] = vbslq_u16(flat, t[2], x[2]);
            }
            if (n == 14) {
                if (!any_enabled(wide, dual)) {
                    for (int i = 3; i < 6; i++) {
                        o[i] = x[i];
                    }
                    continue;
                }
                wide_filter14(x, y, t);
                for (int i = 0; i < 3; i++) {
                    o[i] = vbslq_u16(wide, t[i], o[i]);
                }
                for (int i = 3; i < 6; i++) {
                    o[i] = vbslq_u16(wide, t[i], x[i]);
                }
            }
        }
    }
    // Vertical stores include unchanged columns around the filter.
    if (vert && (n > 6 || dual)) {
        for (int j = 0; j < sides; j++) {
            for (int i = n / 2 - 1; i < (n == 14 ? 8 : 4); i++) {
                out.side[j][i] = src.side[j][i];
            }
        }
    }
    store_edge(&out, s, pitch, n, vert, dual);
}

void svt_aom_highbd_lpf_horizontal_4_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                          const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 4, false, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_vertical_4_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                        const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 4, true, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_horizontal_6_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                          const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 6, false, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_vertical_6_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                        const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 6, true, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_horizontal_8_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                          const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 8, false, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_vertical_8_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                        const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 8, true, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_horizontal_14_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                           const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 14, false, false, *blimit, *limit, *thresh, bd);
}

void svt_aom_highbd_lpf_vertical_14_neon(uint16_t* s, int pitch, const uint8_t* blimit, const uint8_t* limit,
                                         const uint8_t* thresh, int bd) {
    filter_lpf_block(s, pitch, 14, true, false, *blimit, *limit, *thresh, bd);
}

static AOM_FORCE_INLINE void filter_pair(uint16_t* s, int pitch, int length, bool vertical, int blimit, int limit,
                                         int thresh, int bd) {
    switch (length) {
    case 4:
        filter_lpf_block(s, pitch, 4, vertical, true, blimit, limit, thresh, bd);
        break;
    case 6:
        filter_lpf_block(s, pitch, 6, vertical, true, blimit, limit, thresh, bd);
        break;
    case 8:
        filter_lpf_block(s, pitch, 8, vertical, true, blimit, limit, thresh, bd);
        break;
    case 14:
        filter_lpf_block(s, pitch, 14, vertical, true, blimit, limit, thresh, bd);
        break;
    default:
        assert(0);
    }
}

// Both edges use the same filter. The 4x4 grid permits four columns per side.
void svt_aom_highbd_lpf_pair_neon(uint16_t* s, int pitch, int length, bool vertical, int blimit, int limit, int thresh,
                                  int bd) {
    if (vertical) {
        filter_pair(s, pitch, length, true, blimit, limit, thresh, bd);
    } else {
        filter_pair(s, pitch, length, false, blimit, limit, thresh, bd);
    }
}

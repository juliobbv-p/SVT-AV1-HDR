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
#include <string.h>

#include "aom_dsp_rtcd.h"
#include "common_dsp_rtcd.h"
#include "restoration.h"
#include "definitions.h"

enum {
    SGR_EVEN_BITS = SGRPROJ_SGR_BITS + 5 - SGRPROJ_RST_BITS,
    SGR_ODD_BITS  = SGRPROJ_SGR_BITS + 4 - SGRPROJ_RST_BITS,
    SGR_STRIDE    = RESTORATION_PROC_UNIT_SIZE + 24,
    SGR_ROWS      = RESTORATION_PROC_UNIT_SIZE + 2 * SGRPROJ_BORDER_VERT
};

// Store 256 - A in a byte. TBX keeps the threshold result for indices >= 64.
static const uint8_t sgr_256_minus_x_by_xplus1_lo[64] = {
    255, 128, 85, 64, 51, 43, 37, 32, 28, 26, 23, 21, 20, 18, 17, 16, 15, 14, 13, 13, 12, 12,
    11,  11,  10, 10, 9,  9,  9,  9,  8,  8,  8,  8,  7,  7,  7,  7,  7,  6,  6,  6,  6,  6,
    6,   6,   5,  5,  5,  5,  5,  5,  5,  5,  5,  5,  4,  4,  4,  4,  4,  4,  4,  4,
};

static inline uint8x16_t sgr_256_minus_x_by_xplus1(uint8x16_t z) {
    const uint8x16x4_t tbl = {{vld1q_u8(sgr_256_minus_x_by_xplus1_lo),
                               vld1q_u8(sgr_256_minus_x_by_xplus1_lo + 16),
                               vld1q_u8(sgr_256_minus_x_by_xplus1_lo + 32),
                               vld1q_u8(sgr_256_minus_x_by_xplus1_lo + 48)}};
    uint8x16_t         hi  = vdupq_n_u8(4);
    hi                     = vaddq_u8(hi, vcgtq_u8(z, vdupq_n_u8(72)));
    hi                     = vaddq_u8(hi, vcgtq_u8(z, vdupq_n_u8(101)));
    hi                     = vaddq_u8(hi, vcgtq_u8(z, vdupq_n_u8(169)));
    hi                     = vaddq_u8(hi, vcgtq_u8(z, vdupq_n_u8(254)));
    return vqtbx4q_u8(hi, tbl, z);
}

typedef struct {
    uint16x8_t sum;
    uint32x4_t lo, hi;
} SgrColumns;

// A column sum fits in 16 bits even for five 12-bit samples.
static AOM_FORCE_INLINE SgrColumns sgr_columns(const uint16_t* src, int stride, int r) {
    uint16x8_t a = vld1q_u16(src);
    SgrColumns c = {a, vmull_u16(vget_low_u16(a), vget_low_u16(a)), vmull_high_u16(a, a)};
    for (int i = 1; i <= 2 * r; i++) {
        a     = vld1q_u16(src + i * stride);
        c.sum = vaddq_u16(c.sum, a);
        c.lo  = vmlal_u16(c.lo, vget_low_u16(a), vget_low_u16(a));
        c.hi  = vmlal_high_u16(c.hi, a, a);
    }
    return c;
}

static AOM_FORCE_INLINE uint32x4_t sgr_squares(uint32x4_t a, uint32x4_t b, int r) {
    uint32x4_t x = vaddq_u32(vextq_u32(a, b, 1), vextq_u32(a, b, 2));
    if (r == 2) {
        x = vaddq_u32(x, vaddq_u32(vextq_u32(a, b, 3), b));
    }
    return vaddq_u32(x, a);
}

// Compute the variance numerator and scaled box sum. For radius 2 store only
// the odd rows, starting at -1.
static AOM_FORCE_INLINE void sgr_box_rows(const uint16_t* src, int src_stride, int stride, int height, int depth, int r,
                                          uint32_t* var, uint32_t* scaled) {
    const int      n        = r == 2 ? 25 : 9;
    const uint32_t inv      = svt_aom_eb_one_by_x[n - 1];
    int32x4_t      sq_shift = vdupq_n_s32(-2 * (depth - 8)), sum_shift = vdupq_n_s32(8 - depth);
    for (int y = 0; y < height; y++) {
        const uint16_t* p = src + (y * r - 1 - r) * src_stride - 1 - r;
        SgrColumns      a = sgr_columns(p, src_stride, r);
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
        for (int x = 0; x < stride; x += 8) {
            const SgrColumns b = sgr_columns(p + x + 8, src_stride, r);
            // At 12 bits only the first three columns fit in 16 bits (15 * 4095).
            const uint16x8_t sum = vaddq_u16(a.sum, vaddq_u16(vextq_u16(a.sum, b.sum, 1), vextq_u16(a.sum, b.sum, 2)));
            uint32x4_t       s0, s1;
            if (r == 2) {
                const uint16x8_t far = vaddq_u16(vextq_u16(a.sum, b.sum, 3), vextq_u16(a.sum, b.sum, 4));
                s0                   = vaddl_u16(vget_low_u16(sum), vget_low_u16(far));
                s1                   = vaddl_high_u16(sum, far);
            } else {
                s0 = vmovl_u16(vget_low_u16(sum));
                s1 = vmovl_high_u16(sum);
            }
            vst1q_u32(scaled + x, vmulq_n_u32(s0, inv));
            vst1q_u32(scaled + x + 4, vmulq_n_u32(s1, inv));
            s0            = vrshlq_u32(s0, sum_shift);
            s1            = vrshlq_u32(s1, sum_shift);
            uint32x4_t q0 = vrshlq_u32(sgr_squares(a.lo, a.hi, r), sq_shift);
            uint32x4_t q1 = vrshlq_u32(sgr_squares(a.hi, b.lo, r), sq_shift);
            vst1q_u32(var + x, vqsubq_u32(vmulq_n_u32(q0, n), vmulq_u32(s0, s0)));
            vst1q_u32(var + x + 4, vqsubq_u32(vmulq_n_u32(q1, n), vmulq_u32(s1, s1)));
            a = b;
        }
        var += stride;
        scaled += stride;
    }
}

// Truncate before the rounded shift to avoid double rounding.
static void sgr_weights(const uint32_t* var, const uint32_t* scaled, uint8_t* a, int32_t* b, int size, int s) {
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
    for (int i = 0; i < size; i += 16) {
        uint16x8_t z[2];
        for (int k = 0; k < 2; k++) {
            uint32x4_t lo = vmulq_n_u32(vld1q_u32(var + i + k * 8), s);
            uint32x4_t hi = vmulq_n_u32(vld1q_u32(var + i + k * 8 + 4), s);
            z[k]          = vshrn_high_n_u32(vshrn_n_u32(lo, 16), hi, 16);
        }
        const uint8x16_t w = sgr_256_minus_x_by_xplus1(
            vqrshrn_high_n_u16(vqrshrn_n_u16(z[0], SGRPROJ_MTABLE_BITS - 16), z[1], SGRPROJ_MTABLE_BITS - 16));
        vst1q_u8(a + i, w);
        for (int k = 0; k < 2; k++) {
            uint16x8_t t = k ? vmovl_high_u8(w) : vmovl_u8(vget_low_u8(w));

            uint32x4_t lo = vmulq_u32(vld1q_u32(scaled + i + k * 8), vmovl_u16(vget_low_u16(t)));
            uint32x4_t hi = vmulq_u32(vld1q_u32(scaled + i + k * 8 + 4), vmovl_high_u16(t));
            vst1q_u32((uint32_t*)(b + i + k * 8), vrshrq_n_u32(lo, SGRPROJ_RECIP_BITS));
            vst1q_u32((uint32_t*)(b + i + k * 8 + 4), vrshrq_n_u32(hi, SGRPROJ_RECIP_BITS));
        }
    }
}

typedef struct {
    uint16x8_t weight;
    int32x4_t  lo, hi;
} SgrGroup;

static inline SgrGroup sgr_get(const uint8_t* a, const int32_t* b, int i) {
    return (SgrGroup){vmovl_u8(vld1_u8(a + i)), vld1q_s32(b + i), vld1q_s32(b + i + 4)};
}

static inline SgrGroup sgr_add(SgrGroup l, SgrGroup r) {
    return (SgrGroup){vaddq_u16(l.weight, r.weight), vaddq_s32(l.lo, r.lo), vaddq_s32(l.hi, r.hi)};
}

// Radius 2 uses [5, 6, 5] on odd rows. Radius 1 uses [3, 4, 3] on the outer rows
// and [4, 4, 4] on the middle row.
static inline SgrGroup sgr_row(const uint8_t* a, const int32_t* b, int i, bool fast, SgrGroup* center) {
    const SgrGroup c     = sgr_get(a, b, i);
    const SgrGroup sides = sgr_add(sgr_get(a, b, i - 1), sgr_get(a, b, i + 1));
    const SgrGroup tot   = sgr_add(c, sides);
    const SgrGroup mid   = {vshlq_n_u16(tot.weight, 2), vshlq_n_s32(tot.lo, 2), vshlq_n_s32(tot.hi, 2)};
    if (fast) {
        return sgr_add(sgr_add(tot, mid), c);
    }
    *center = mid;
    return (SgrGroup){vsubq_u16(mid.weight, sides.weight), vsubq_s32(mid.lo, sides.lo), vsubq_s32(mid.hi, sides.hi)};
}

// Recover the source weight from the sum of the complements.
static AOM_FORCE_INLINE void sgr_store(SgrGroup g, const int16_t* src, int32_t* dst, bool odd, int valid) {
    int16x8_t v     = vld1q_s16(src);
    int16x8_t a     = vreinterpretq_s16_u16(g.weight);
    const int total = odd ? 16 : 32;
    a               = vsubq_s16(vdupq_n_s16(total * SGRPROJ_SGR), a);
    int32x4_t lo = vmlal_s16(g.lo, vget_low_s16(a), vget_low_s16(v)), hi = vmlal_high_s16(g.hi, a, v);
    lo = odd ? vrshrq_n_s32(lo, SGR_ODD_BITS) : vrshrq_n_s32(lo, SGR_EVEN_BITS);
    hi = odd ? vrshrq_n_s32(hi, SGR_ODD_BITS) : vrshrq_n_s32(hi, SGR_EVEN_BITS);
    if (valid < 8) {
        const int32x4_t tail[2] = {lo, hi};
        memcpy(dst, tail, valid * sizeof(*dst));
    } else {
        vst1q_s32(dst, lo);
        vst1q_s32(dst + 4, hi);
    }
}

static AOM_FORCE_INLINE void final_filter_fast(const uint8_t* weights, const int32_t* bias, const int buf_stride,
                                               const int16_t* src, const int src_stride, int32_t* out,
                                               const int out_stride, const int width, const int height) {
    for (int x = 0; x < width; x += 8) {
        SgrGroup last = sgr_row(weights, bias, x, true, NULL);
        for (int y = 0; y < height; y += 2) {
            SgrGroup curr = sgr_row(weights, bias, x + (y / 2 + 1) * buf_stride, true, NULL);
            int      i = x + y * src_stride, j = x + y * out_stride;
            sgr_store(sgr_add(last, curr), src + i, out + j, false, width - x);
            if (y + 1 < height) {
                sgr_store(curr, src + i + src_stride, out + j + out_stride, true, width - x);
            }
            last = curr;
        }
    }
}

static AOM_FORCE_INLINE void final_filter(const uint8_t* weights, const int32_t* bias, const int buf_stride,
                                          const int16_t* src, const int src_stride, int32_t* out, const int out_stride,
                                          const int width, const int height) {
    for (int x = 0; x < width; x += 8) {
        SgrGroup mid;
        SgrGroup last = sgr_row(weights, bias, x - buf_stride, false, &mid);
        SgrGroup here = sgr_row(weights, bias, x, false, &mid);
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
        for (int y = 0; y < height; y++) {
            SgrGroup mid2;
            SgrGroup next = sgr_row(weights, bias, x + (y + 1) * buf_stride, false, &mid2);
            int      i = x + y * src_stride, j = x + y * out_stride;
            sgr_store(sgr_add(sgr_add(next, last), mid), src + i, out + j, false, width - x);
            last = here;
            here = next;
            mid  = mid2;
        }
    }
}

static AOM_FORCE_INLINE void sgr_filter(const uint16_t* src, int width, int height, int bit_depth, int idx,
                                        const SgrParamsType* params, int32_t* dst, int dst_stride,
                                        const SgrParamsType* next, int32_t* dst2) {
    const int r = idx == 0 ? 2 : 1;
    if (!params->r[idx] && (!next || !next->r[idx])) {
        return;
    }

    // Radius 2 uses only odd rows. Split radius 1 into two strips to fit the same arrays.
    enum { step = RESTORATION_PROC_UNIT_SIZE / 2, count = (RESTORATION_PROC_UNIT_SIZE + 8) * (step + 2) };

    uint32_t  var[count], scaled[count];
    int32_t   b[count];
    uint8_t   a[count];
    const int stride = ((width + 7) & ~7) + 8;
    for (int y = 0; y < height; y += step * r) {
        const int       h      = AOMMIN(height - y, step * r);
        const int       rows   = (h + 1 + r) / r;
        const uint16_t* input  = src + y * SGR_STRIDE;
        const int16_t*  pixels = (const int16_t*)input;
        sgr_box_rows(input, SGR_STRIDE, stride, rows, bit_depth, r, var, scaled);
        if ((stride * rows) & 8) {
            memset(var + rows * stride, 0, 8 * sizeof(*var));
            memset(scaled + rows * stride, 0, 8 * sizeof(*scaled));
        }

        // Both strengths use the same box sums.
        for (int pass = 0; pass < (next ? 2 : 1); ++pass) {
            const SgrParamsType* filter = pass ? next : params;
            if (!filter->r[idx]) {
                continue;
            }
            int32_t* out = (pass ? dst2 : dst) + y * dst_stride;
            sgr_weights(var, scaled, a, b, stride * rows, filter->s[idx]);
            if (r == 2) {
                final_filter_fast(a + 1, b + 1, stride, pixels, SGR_STRIDE, out, dst_stride, width, h);
            } else {
                final_filter(a + stride + 1, b + stride + 1, stride, pixels, SGR_STRIDE, out, dst_stride, width, h);
            }
        }
    }
}

// Pad the local copy for the final vector load. The input has only a three-pixel border.
static inline uint16_t* sgr_source(uint16_t* buf, const uint8_t* input, int stride, int width, int height, int highbd) {
    const int rows = height + 2 * SGRPROJ_BORDER_VERT;
    const int cols = width + 2 * SGRPROJ_BORDER_HORZ;
    // Radius 1 starts one column into the copy and loads 16 samples at a time.
    const int padded = (width + 7) & ~7;
    const int end    = padded + 1 + 16;
    assert(width > 0 && height > 0 && width <= RESTORATION_PROC_UNIT_SIZE && height <= RESTORATION_PROC_UNIT_SIZE);
    for (int y = 0; y < rows; y++) {
        const int i   = (y - SGRPROJ_BORDER_VERT) * stride - SGRPROJ_BORDER_HORZ;
        uint16_t* row = buf + y * SGR_STRIDE;
        memset(row + end - 24, 0, 24 * sizeof(*row));
        if (highbd) {
            memcpy(row, CONVERT_TO_SHORTPTR(input) + i, cols * sizeof(*row));
        } else {
            for (int k = 0; k < cols; k++) {
                row[k] = input[i + k];
            }
        }
    }
    return buf + SGR_STRIDE * SGRPROJ_BORDER_VERT + SGRPROJ_BORDER_HORZ;
}

static AOM_FORCE_INLINE void sgr_filter_pair(const uint16_t* input, int width, int height, int depth, int ep,
                                             int32_t* flt0, int32_t* flt1, int stride, const SgrParamsType* next,
                                             int32_t* next0, int32_t* next1) {
    const SgrParamsType* params = &svt_aom_eb_sgr_params[ep];
    sgr_filter(input, width, height, depth, 0, params, flt0, stride, next, next0);
    sgr_filter(input, width, height, depth, 1, params, flt1, stride, next, next1);
}

void svt_av1_selfguided_restoration_neon(const uint8_t* dat8, int32_t width, int32_t height, int32_t stride,
                                         int32_t* flt0, int32_t* flt1, int32_t flt_stride, int32_t sgr_params_idx,
                                         int32_t bit_depth, int32_t highbd) {
    uint16_t        buf[SGR_STRIDE * SGR_ROWS];
    const uint16_t* src = sgr_source(buf, dat8, stride, width, height, highbd);
    sgr_filter_pair(src, width, height, bit_depth, sgr_params_idx, flt0, flt1, flt_stride, NULL, NULL, NULL);
}

void svt_av1_selfguided_restoration_pair_neon(const uint8_t* dat8, int width, int height, int stride, int32_t* flt0,
                                              int32_t* flt1, int32_t* next0, int32_t* next1, int flt_stride, int ep,
                                              int next_ep, int bit_depth, int highbd) {
    uint16_t        buf[SGR_STRIDE * SGR_ROWS];
    const uint16_t* src = sgr_source(buf, dat8, stride, width, height, highbd);
    sgr_filter_pair(
        src, width, height, bit_depth, ep, flt0, flt1, flt_stride, &svt_aom_eb_sgr_params[next_ep], next0, next1);
}

void svt_aom_apply_selfguided_restoration_neon(const uint8_t* dat, int32_t width, int32_t height, int32_t stride,
                                               int32_t eps, const int32_t* xqd, uint8_t* dst, int32_t dst_stride,
                                               int32_t* tmpbuf, int32_t bit_depth, int32_t highbd) {
    const SgrParamsType* params = &svt_aom_eb_sgr_params[eps];
    int32_t              xq[2];
    svt_decode_xq(xqd, xq, params);
    const int16_t    src_weight = ((1 << SGRPROJ_PRJ_BITS) - xq[0] - xq[1]) * (1 << SGRPROJ_RST_BITS);
    const uint16x8_t limit      = vdupq_n_u16((1 << bit_depth) - 1);
    const int        pitch      = (width + 7) & ~7;
    int32_t*         flt0       = tmpbuf;
    int32_t*         flt1       = tmpbuf + RESTORATION_UNITPELS_MAX;
    uint16_t         buf[SGR_STRIDE * SGR_ROWS];
    const uint16_t*  src = sgr_source(buf, dat, stride, width, height, highbd);
    // Only the local buffers have padding for a full vector.
    sgr_filter_pair(src, pitch, height, bit_depth, eps, flt0, flt1, pitch, NULL, NULL, NULL);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x += 8) {
            const int16x8_t d  = vreinterpretq_s16_u16(vld1q_u16(src + y * SGR_STRIDE + x));
            int32x4_t       lo = vmull_n_s16(vget_low_s16(d), src_weight);
            int32x4_t       hi = vmull_high_n_s16(d, src_weight);
            const int       i  = y * pitch + x;
            if (params->r[0]) {
                lo = vmlaq_n_s32(lo, vld1q_s32(flt0 + i), xq[0]);
                hi = vmlaq_n_s32(hi, vld1q_s32(flt0 + i + 4), xq[0]);
            }
            if (params->r[1]) {
                lo = vmlaq_n_s32(lo, vld1q_s32(flt1 + i), xq[1]);
                hi = vmlaq_n_s32(hi, vld1q_s32(flt1 + i + 4), xq[1]);
            }
            const uint16x8_t out    = vcombine_u16(vqrshrun_n_s32(lo, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS),
                                                vqrshrun_n_s32(hi, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS));
            const int        offset = y * dst_stride + x;
            if (highbd) {
                uint16_t*        p       = CONVERT_TO_SHORTPTR(dst) + offset;
                const uint16x8_t clipped = vminq_u16(out, limit);
                if (width - x >= 8) {
                    vst1q_u16(p, clipped);
                } else {
                    memcpy(p, &clipped, (width - x) * sizeof(*p));
                }
            } else {
                const uint8x8_t clipped = vqmovn_u16(out);
                if (width - x >= 8) {
                    vst1_u8(dst + offset, clipped);
                } else {
                    memcpy(dst + offset, &clipped, width - x);
                }
            }
        }
    }
}

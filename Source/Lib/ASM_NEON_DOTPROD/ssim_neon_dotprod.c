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
#include <string.h>

#include "aom_dsp_rtcd.h"
#include "enc_dec_process.h"

double svt_ssim_8x8_neon_dotprod(const uint8_t* s, uint32_t sp, const uint8_t* r, uint32_t rp) {
    const uint8x16_t ones  = vdupq_n_u8(1);
    uint32x4_t       acc_s = vdupq_n_u32(0), acc_r = vdupq_n_u32(0);
    uint32x4_t       acc_sq_s = vdupq_n_u32(0), acc_sq_r = vdupq_n_u32(0), acc_sxr = vdupq_n_u32(0);
    for (int i = 0; i < 8; i += 2) {
        // Two 8-wide rows packed into one 16-byte vector.
        const uint8x16_t vs = vcombine_u8(vld1_u8(s), vld1_u8(s + sp));
        const uint8x16_t vr = vcombine_u8(vld1_u8(r), vld1_u8(r + rp));
        acc_s               = vdotq_u32(acc_s, vs, ones);
        acc_r               = vdotq_u32(acc_r, vr, ones);
        acc_sq_s            = vdotq_u32(acc_sq_s, vs, vs);
        acc_sq_r            = vdotq_u32(acc_sq_r, vr, vr);
        acc_sxr             = vdotq_u32(acc_sxr, vs, vr);
        s += 2 * sp;
        r += 2 * rp;
    }
    return svt_aom_similarity(
        vaddvq_u32(acc_s), vaddvq_u32(acc_r), vaddvq_u32(acc_sq_s), vaddvq_u32(acc_sq_r), vaddvq_u32(acc_sxr), 64, 8);
}

double svt_ssim_4x4_neon_dotprod(const uint8_t* s, uint32_t sp, const uint8_t* r, uint32_t rp) {
    // Pack the four 4-byte rows into one 16-byte vector.
    uint32_t s0, s1, s2, s3, r0, r1, r2, r3;
    memcpy(&s0, s, 4);
    memcpy(&s1, s + sp, 4);
    memcpy(&s2, s + 2 * sp, 4);
    memcpy(&s3, s + 3 * sp, 4);
    memcpy(&r0, r, 4);
    memcpy(&r1, r + rp, 4);
    memcpy(&r2, r + 2 * rp, 4);
    memcpy(&r3, r + 3 * rp, 4);
    const uint8x16_t vs   = vreinterpretq_u8_u32((uint32x4_t){s0, s1, s2, s3});
    const uint8x16_t vr   = vreinterpretq_u8_u32((uint32x4_t){r0, r1, r2, r3});
    const uint8x16_t ones = vdupq_n_u8(1);
    return svt_aom_similarity(vaddvq_u32(vdotq_u32(vdupq_n_u32(0), vs, ones)),
                              vaddvq_u32(vdotq_u32(vdupq_n_u32(0), vr, ones)),
                              vaddvq_u32(vdotq_u32(vdupq_n_u32(0), vs, vs)),
                              vaddvq_u32(vdotq_u32(vdupq_n_u32(0), vr, vr)),
                              vaddvq_u32(vdotq_u32(vdupq_n_u32(0), vs, vr)),
                              16,
                              8);
}

/* Two adjacent windows retain separate exact integer moments. All
 * pre-product double intermediates are integers smaller than 2^53.
 * Match svt_aom_similarity constants and final multiplication/division. */
static inline float64x2_t moments_to_double(uint32x4_t v, int size) {
    uint32x2_t pair = size == 8 ? vget_low_u32(vpaddq_u32(v, v)) : vadd_u32(vget_low_u32(v), vget_high_u32(v));
    return vcvtq_f64_u64(vmovl_u32(pair));
}

static inline void ssim_pair(const uint8_t* s, uint32_t sp, const uint8_t* r, uint32_t rp, int size, double out[2]) {
    const uint8x16_t ones  = vdupq_n_u8(1);
    uint32x4_t       sum_s = vdupq_n_u32(0), sum_r = vdupq_n_u32(0), sq_s = vdupq_n_u32(0), sq_r = vdupq_n_u32(0),
               cross = vdupq_n_u32(0);
    const int step   = size == 8 ? 1 : 2;
    for (int row = 0; row < size; row += step) {
        const uint8x16_t src = size == 8 ? vld1q_u8(s) : vcombine_u8(vld1_u8(s), vld1_u8(s + sp));
        const uint8x16_t rec = size == 8 ? vld1q_u8(r) : vcombine_u8(vld1_u8(r), vld1_u8(r + rp));
        sum_s                = vdotq_u32(sum_s, src, ones);
        sum_r                = vdotq_u32(sum_r, rec, ones);
        sq_s                 = vdotq_u32(sq_s, src, src);
        sq_r                 = vdotq_u32(sq_r, rec, rec);
        cross                = vdotq_u32(cross, src, rec);
        s += step * sp;
        r += step * rp;
    }
    const double      count = size * size;
    const float64x2_t c1 = vdupq_n_f64(size == 8 ? 26634 : 1664), c2 = vdupq_n_f64(size == 8 ? 239708 : 14981);
    const float64x2_t a = moments_to_double(sum_s, size), b = moments_to_double(sum_r, size);
    const float64x2_t aa = vmulq_f64(a, a), bb = vmulq_f64(b, b);
    const float64x2_t ab2       = vmulq_f64(vmulq_n_f64(a, 2.0), b);
    const float64x2_t numerator = vmulq_f64(
        vaddq_f64(ab2, c1), vaddq_f64(vsubq_f64(vmulq_n_f64(moments_to_double(cross, size), 2 * count), ab2), c2));
    const float64x2_t variance = vaddq_f64(
        vsubq_f64(vaddq_f64(vsubq_f64(vmulq_n_f64(moments_to_double(sq_s, size), count), aa),
                            vmulq_n_f64(moments_to_double(sq_r, size), count)),
                  bb),
        c2);
    const float64x2_t denominator = vmulq_f64(vaddq_f64(vaddq_f64(aa, bb), c1), variance);
    vst1q_f64(out, vdivq_f64(numerator, denominator));
}

void svt_aom_ssim_8x8_pair_neon_dotprod(const uint8_t* s, uint32_t sp, const uint8_t* r, uint32_t rp, double out[2]) {
    ssim_pair(s, sp, r, rp, 8, out);
}

void svt_aom_ssim_4x4_pair_neon_dotprod(const uint8_t* s, uint32_t sp, const uint8_t* r, uint32_t rp, double out[2]) {
    ssim_pair(s, sp, r, rp, 4, out);
}

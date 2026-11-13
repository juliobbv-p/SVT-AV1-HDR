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
#include "definitions.h"
#include "mem_neon.h"
#include "transpose_neon.h"
#include "pack_unpack_c.h"

static inline void residual_kernel4xh_neon(const uint8_t* restrict input, const uint32_t input_stride,
                                           const uint8_t* restrict pred, const uint32_t pred_stride, int16_t* residual,
                                           const uint32_t residual_stride, uint32_t area_height) {
    do {
        uint8x8_t s = load_u8_4x2(input, input_stride);
        uint8x8_t p = load_u8_4x2(pred, pred_stride);

        int16x8_t diff = vreinterpretq_s16_u16(vsubl_u8(s, p));

        vst1_s16(residual + 0 * residual_stride, vget_low_s16(diff));
        vst1_s16(residual + 1 * residual_stride, vget_high_s16(diff));

        input += 2 * input_stride;
        pred += 2 * pred_stride;
        residual += 2 * residual_stride;
        area_height -= 2;
    } while (area_height != 0);
}

static inline void residual_kernel8xh_neon(const uint8_t* restrict input, const uint32_t input_stride,
                                           const uint8_t* restrict pred, const uint32_t pred_stride, int16_t* residual,
                                           const uint32_t residual_stride, uint32_t area_height) {
    do {
        const uint8x8_t in = vld1_u8(input);
        const uint8x8_t pr = vld1_u8(pred);
        const int16x8_t re = vreinterpretq_s16_u16(vsubl_u8(in, pr));
        vst1q_s16(residual, re);

        input += input_stride;
        pred += pred_stride;
        residual += residual_stride;
    } while (--area_height != 0);
}

static inline void residual_kernel16xh_neon(const uint8_t* restrict input, const uint32_t input_stride,
                                            const uint8_t* restrict pred, const uint32_t pred_stride, int16_t* residual,
                                            const uint32_t residual_stride, uint32_t area_height) {
    do {
        const uint8x16_t in = vld1q_u8(input);
        const uint8x16_t pr = vld1q_u8(pred);

        const int16x8_t diff0 = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(in), vget_low_u8(pr)));
        const int16x8_t diff1 = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(in), vget_high_u8(pr)));

        store_s16_8x2(residual, 8, diff0, diff1);

        input += input_stride;
        pred += pred_stride;
        residual += residual_stride;
    } while (--area_height != 0);
}

static inline void residual_kernel32x1_neon(const uint8_t* restrict input, const uint8_t* restrict pred,
                                            int16_t* residual) {
    const uint8x16_t in0 = vld1q_u8(input);
    const uint8x16_t in1 = vld1q_u8(input + 16);
    const uint8x16_t pr0 = vld1q_u8(pred);
    const uint8x16_t pr1 = vld1q_u8(pred + 16);

    const int16x8_t diff0_lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(in0), vget_low_u8(pr0)));
    const int16x8_t diff0_hi = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(in0), vget_high_u8(pr0)));
    const int16x8_t diff1_lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(in1), vget_low_u8(pr1)));
    const int16x8_t diff1_hi = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(in1), vget_high_u8(pr1)));

    store_s16_8x4(residual, 8, diff0_lo, diff0_hi, diff1_lo, diff1_hi);
}

static inline void residual_kernel32xh_neon(const uint8_t* restrict input, const uint32_t input_stride,
                                            const uint8_t* restrict pred, const uint32_t pred_stride, int16_t* residual,
                                            const uint32_t residual_stride, uint32_t area_height) {
    do {
        residual_kernel32x1_neon(input, pred, residual);

        input += input_stride;
        pred += pred_stride;
        residual += residual_stride;
    } while (--area_height != 0);
}

static inline void residual_kernel64xh_neon(const uint8_t* restrict input, const uint32_t input_stride,
                                            const uint8_t* restrict pred, const uint32_t pred_stride, int16_t* residual,
                                            const uint32_t residual_stride, uint32_t area_height) {
    do {
        residual_kernel32x1_neon(input, pred, residual);
        residual_kernel32x1_neon(input + 32, pred + 32, residual + 32);

        input += input_stride;
        pred += pred_stride;
        residual += residual_stride;
    } while (--area_height != 0);
}

static inline void residual_kernel128xh_neon(const uint8_t* restrict input, const uint32_t input_stride,
                                             const uint8_t* restrict pred, const uint32_t  pred_stride,
                                             int16_t* residual, const uint32_t residual_stride, uint32_t area_height) {
    do {
        for (int i = 0; i < 128; i += 32) {
            residual_kernel32x1_neon(input + i, pred + i, residual + i);
        }

        input += input_stride;
        pred += pred_stride;
        residual += residual_stride;
    } while (--area_height != 0);
}

void svt_residual_kernel8bit_neon(uint8_t* input, uint32_t input_stride, uint8_t* pred, uint32_t pred_stride,
                                  int16_t* residual, uint32_t residual_stride, uint32_t area_width,
                                  uint32_t area_height) {
    switch (area_width) {
    case 4: {
        residual_kernel4xh_neon(input, input_stride, pred, pred_stride, residual, residual_stride, area_height);
        break;
    }

    case 8: {
        residual_kernel8xh_neon(input, input_stride, pred, pred_stride, residual, residual_stride, area_height);
        break;
    }

    case 16: {
        residual_kernel16xh_neon(input, input_stride, pred, pred_stride, residual, residual_stride, area_height);
        break;
    }

    case 32: {
        residual_kernel32xh_neon(input, input_stride, pred, pred_stride, residual, residual_stride, area_height);
        break;
    }

    case 64: {
        residual_kernel64xh_neon(input, input_stride, pred, pred_stride, residual, residual_stride, area_height);
        break;
    }

    default: // 128
    {
        residual_kernel128xh_neon(input, input_stride, pred, pred_stride, residual, residual_stride, area_height);
        break;
    }
    }
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
static inline void full_dist_sqacc_hbd_neon(const int32_t* coeff, const int32_t* recon_coeff, int64x2_t* p0,
                                            int64x2_t* p1, int64x2_t* r0, int64x2_t* r1) {
    const int32x4_t c = vld1q_s32(coeff);
    const int32x4_t d = vsubq_s32(c, vld1q_s32(recon_coeff));
    // Highbd coefficients and errors can exceed int16. Keep exact widening
    // squares, with independent low/high chains instead of serial updates.
    *p0 = vmlal_s32(*p0, vget_low_s32(c), vget_low_s32(c));
    *p1 = vmlal_high_s32(*p1, c, c);
    *r0 = vmlal_s32(*r0, vget_low_s32(d), vget_low_s32(d));
    *r1 = vmlal_high_s32(*r1, d, d);
}

static inline void full_distortion_hbd_neon(const int32_t* coeff, const int32_t* recon_coeff, uint32_t stride,
                                            uint32_t width, uint32_t height, uint64_t* distortion) {
    int64x2_t p0 = vdupq_n_s64(0), p1 = vdupq_n_s64(0);
    int64x2_t r0 = vdupq_n_s64(0), r1 = vdupq_n_s64(0);
    // a second set of chains for every other vector
    int64x2_t p2 = vdupq_n_s64(0), p3 = vdupq_n_s64(0);
    int64x2_t r2 = vdupq_n_s64(0), r3 = vdupq_n_s64(0);
    for (uint32_t y = 0; y < height; ++y) {
        uint32_t x = 0;
        for (; x + 8 <= width; x += 8) {
            full_dist_sqacc_hbd_neon(coeff + x, recon_coeff + x, &p0, &p1, &r0, &r1);
            full_dist_sqacc_hbd_neon(coeff + x + 4, recon_coeff + x + 4, &p2, &p3, &r2, &r3);
        }
        if (x < width) {
            full_dist_sqacc_hbd_neon(coeff + x, recon_coeff + x, &p0, &p1, &r0, &r1);
        }
        coeff += stride;
        recon_coeff += stride;
    }
    p0 = vaddq_s64(vaddq_s64(p0, p1), vaddq_s64(p2, p3));
    r0 = vaddq_s64(vaddq_s64(r0, r1), vaddq_s64(r2, r3));
    vst1q_s64((int64_t*)distortion, vpaddq_s64(r0, p0));
}

void svt_full_distortion_kernel32_bits_neon(int32_t* coeff, int32_t* recon_coeff, uint32_t stride, uint32_t area_width,
                                            uint32_t area_height, uint64_t distortion_result[DIST_CALC_TOTAL]) {
    // Constant widths let the compiler unroll each row, including the short
    // heights produced by N2/N4 transforms. Retain arbitrary row strides.
    switch (area_width) {
    case 4:
        full_distortion_hbd_neon(coeff, recon_coeff, stride, 4, area_height, distortion_result);
        break;
    case 8:
        full_distortion_hbd_neon(coeff, recon_coeff, stride, 8, area_height, distortion_result);
        break;
    case 16:
        full_distortion_hbd_neon(coeff, recon_coeff, stride, 16, area_height, distortion_result);
        break;
    case 32:
        full_distortion_hbd_neon(coeff, recon_coeff, stride, 32, area_height, distortion_result);
        break;
    default:
        full_distortion_hbd_neon(coeff, recon_coeff, stride, area_width, area_height, distortion_result);
        break;
    }
}

#else
// 8 bit depth variant that assumes the coefficient buffers hold 8-bit-depth
// transform coefficients, i.e. every element fits in the int16 range
// [-32768, 32767] (see the AV1 "bd + 8" coefficient clamp). Under that
// assumption:
//   - coeff^2            <= 32768^2 = 2^30  -> fits in 32 bits (signed).
//   - (coeff-recon)^2    <= 65535^2 < 2^32  -> fits in 32 bits (unsigned).
// So each square equals the low 32 bits of a 32x32->32 multiply (vmulq_s32),
// letting us square 4 lanes per instruction instead of the 2-lane widening
// vmlal_s32 used by the generic kernel. The 32-bit squares are then widened
// and accumulated into 64-bit lanes with vpadalq_u32 (UADALP).
static inline void full_dist_sqacc_8bd_neon(const int32_t* coeff, const int32_t* recon_coeff, uint64x2_t* p_dist,
                                            uint64x2_t* r_dist) {
    int32x4_t c = vld1q_s32(coeff);
    int32x4_t r = vld1q_s32(recon_coeff);
    int32x4_t d = vsubq_s32(c, r);
    // Low 32 bits of the 32x32 product = exact square under the 8bd range.
    *p_dist = vpadalq_u32(*p_dist, vreinterpretq_u32_s32(vmulq_s32(c, c)));
    *r_dist = vpadalq_u32(*r_dist, vreinterpretq_u32_s32(vmulq_s32(d, d)));
}

void svt_full_distortion_kernel32_bits_neon(int32_t* coeff, int32_t* recon_coeff, uint32_t stride, uint32_t area_width,
                                            uint32_t area_height, uint64_t distortion_result[DIST_CALC_TOTAL]) {
    // The caller (svt_aom_picture_full_distortion32_bits_single) uses one stride
    // for both buffers, so this kernel takes a single stride.
    // The kernel is only ever called with a transform-block width of 4, 8, 16
    // or 32 (64-wide transforms pass width 32). Specializing per width lets the
    // compiler fully unroll each row, dropping the inner column loop and tail.
    assert(area_width == 4 || area_width == 8 || area_width == 16 || area_width == 32);

    // Two accumulators per term to break the UADALP serial dependency chain
    // (lets the out-of-order core run both halves of a row in parallel).
    uint64x2_t p_dist0 = vdupq_n_u64(0);
    uint64x2_t p_dist1 = vdupq_n_u64(0);
    uint64x2_t r_dist0 = vdupq_n_u64(0);
    uint64x2_t r_dist1 = vdupq_n_u64(0);

    switch (area_width) {
    case 4:
        // Width 4 = one vector per row; unroll 2 rows (alternating the two
        // accumulator pairs for 2-way ILP). Heights are always powers of two,
        // so the only odd value is 1 -- which occurs when a 4-tall TX (4x4/8x4/
        // 16x4) is reduced by pf_shape N4 (>>2). Handle that single row up front,
        // leaving an even count for the 2-row loop (no trailing remainder).
        if (area_height == 1) {
            full_dist_sqacc_8bd_neon(coeff, recon_coeff, &p_dist0, &r_dist0);
            coeff += stride;
            recon_coeff += stride;
            --area_height;
        } else {
            do {
                full_dist_sqacc_8bd_neon(coeff + 0 * stride, recon_coeff + 0 * stride, &p_dist0, &r_dist0);
                full_dist_sqacc_8bd_neon(coeff + 1 * stride, recon_coeff + 1 * stride, &p_dist1, &r_dist1);
                coeff += 2 * stride;
                recon_coeff += 2 * stride;
                area_height -= 2;
            } while (area_height != 0);
        }
        break;
    case 8:
        // Width 8 = two vectors per row; unroll 2 rows. Width 8 only arises from
        // >=2:1 transforms, so its height is always even (>=2) -- no remainder.
        do {
            full_dist_sqacc_8bd_neon(coeff + 0, recon_coeff + 0, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 4, recon_coeff + 4, &p_dist1, &r_dist1);
            full_dist_sqacc_8bd_neon(coeff + stride + 0, recon_coeff + stride + 0, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + stride + 4, recon_coeff + stride + 4, &p_dist1, &r_dist1);
            coeff += 2 * stride;
            recon_coeff += 2 * stride;
            area_height -= 2;
        } while (area_height != 0);
        break;
    case 16:
        do {
            full_dist_sqacc_8bd_neon(coeff + 0, recon_coeff + 0, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 4, recon_coeff + 4, &p_dist1, &r_dist1);
            full_dist_sqacc_8bd_neon(coeff + 8, recon_coeff + 8, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 12, recon_coeff + 12, &p_dist1, &r_dist1);
            coeff += stride;
            recon_coeff += stride;
        } while (--area_height != 0);
        break;
    case 32:
        do {
            full_dist_sqacc_8bd_neon(coeff + 0, recon_coeff + 0, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 4, recon_coeff + 4, &p_dist1, &r_dist1);
            full_dist_sqacc_8bd_neon(coeff + 8, recon_coeff + 8, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 12, recon_coeff + 12, &p_dist1, &r_dist1);
            full_dist_sqacc_8bd_neon(coeff + 16, recon_coeff + 16, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 20, recon_coeff + 20, &p_dist1, &r_dist1);
            full_dist_sqacc_8bd_neon(coeff + 24, recon_coeff + 24, &p_dist0, &r_dist0);
            full_dist_sqacc_8bd_neon(coeff + 28, recon_coeff + 28, &p_dist1, &r_dist1);
            coeff += stride;
            recon_coeff += stride;
        } while (--area_height != 0);
        break;
    }

    uint64x2_t prediction_distortion = vaddq_u64(p_dist0, p_dist1);
    uint64x2_t residual_distortion   = vaddq_u64(r_dist0, r_dist1);

    // distortion_result[DIST_CALC_RESIDUAL]   = sum (coeff - recon)^2
    // distortion_result[DIST_CALC_PREDICTION] = sum  coeff^2
    vst1q_u64((uint64_t*)distortion_result, vpaddq_u64(residual_distortion, prediction_distortion));
}
#endif

// Packs the 2-bit LSBs of 16 samples (one per byte) into 4 bytes, first sample in the top bits.
static inline uint8x8_t compress_2b_16_neon(uint8x16_t lsb) {
    // Pairs of bytes (a, b) -> a << 2 | b, then pairs of nibbles (c, d) -> c << 4 | d.
    const uint16x8_t p   = vreinterpretq_u16_u8(lsb);
    const uint8x8_t  nib = vmovn_u16(vsliq_n_u16(vshrq_n_u16(p, 8), p, 2));
    const uint16x4_t q   = vreinterpret_u16_u8(nib);
    return vreinterpret_u8_u16(vsli_n_u16(vshr_n_u16(q, 8), q, 4)); // even bytes hold the result
}

// width_rep groups of 16 samples.
static inline void unpack_and_2bcompress_32_neon(uint16_t* in16b_buffer, uint8_t* out8b_buffer, uint8_t* out2b_buffer,
                                                 uint32_t width_rep) {
    const uint8x16_t msk_2b = vdupq_n_u8(3);

    uint32_t w = 0;
    for (; w + 2 <= width_rep; w += 2) {
        const uint16x8_t in0 = vld1q_u16(in16b_buffer + w * 16);
        const uint16x8_t in1 = vld1q_u16(in16b_buffer + w * 16 + 8);
        const uint16x8_t in2 = vld1q_u16(in16b_buffer + w * 16 + 16);
        const uint16x8_t in3 = vld1q_u16(in16b_buffer + w * 16 + 24);
        vst1q_u8(out8b_buffer + w * 16, vcombine_u8(vshrn_n_u16(in0, 2), vshrn_n_u16(in1, 2)));
        vst1q_u8(out8b_buffer + w * 16 + 16, vcombine_u8(vshrn_n_u16(in2, 2), vshrn_n_u16(in3, 2)));
        const uint8x16_t lsb0 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(in0), vreinterpretq_u8_u16(in1)), msk_2b);
        const uint8x16_t lsb1 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(in2), vreinterpretq_u8_u16(in3)), msk_2b);
        const uint8x8_t  c0   = compress_2b_16_neon(lsb0);
        const uint8x8_t  c1   = compress_2b_16_neon(lsb1);
        vst1_u8(out2b_buffer + w * 4, vuzp1_u8(c0, c1));
    }
    if (w < width_rep) {
        const uint16x8_t in0 = vld1q_u16(in16b_buffer + w * 16);
        const uint16x8_t in1 = vld1q_u16(in16b_buffer + w * 16 + 8);
        vst1q_u8(out8b_buffer + w * 16, vcombine_u8(vshrn_n_u16(in0, 2), vshrn_n_u16(in1, 2)));
        const uint8x16_t lsb0 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(in0), vreinterpretq_u8_u16(in1)), msk_2b);
        const uint8x8_t  c0   = compress_2b_16_neon(lsb0);
        const uint32_t   out  = vget_lane_u32(vreinterpret_u32_u8(vuzp1_u8(c0, c0)), 0);
        memcpy(out2b_buffer + w * 4, &out, sizeof(out));
    }
}

static inline void svt_unpack_and_2bcompress_remainder(uint16_t* in16b_buffer, uint8_t* out8b_buffer,
                                                       uint8_t* out2b_buffer, uint32_t width) {
    uint32_t col;
    uint16_t in_pixel;
    uint8_t  tmp_pixel;

    uint32_t w_m4  = (width / 4) * 4;
    uint32_t w_rem = width - w_m4;

    for (col = 0; col < w_m4; col += 4) {
        uint8_t compressed_unpacked_pixel = 0;
        //+0
        in_pixel              = in16b_buffer[col + 0];
        out8b_buffer[col + 0] = (uint8_t)(in_pixel >> 2);
        tmp_pixel             = (uint8_t)(in_pixel << 6);
        compressed_unpacked_pixel |= ((tmp_pixel >> 0) & 0xC0); //1100.0000

        //+1
        in_pixel              = in16b_buffer[col + 1];
        out8b_buffer[col + 1] = (uint8_t)(in_pixel >> 2);
        tmp_pixel             = (uint8_t)(in_pixel << 6);
        compressed_unpacked_pixel |= ((tmp_pixel >> 2) & 0x30); //0011.0000

        //+2
        in_pixel              = in16b_buffer[col + 2];
        out8b_buffer[col + 2] = (uint8_t)(in_pixel >> 2);
        tmp_pixel             = (uint8_t)(in_pixel << 6);
        compressed_unpacked_pixel |= ((tmp_pixel >> 4) & 0x0C); //0000.1100

        //+3
        in_pixel              = in16b_buffer[col + 3];
        out8b_buffer[col + 3] = (uint8_t)(in_pixel >> 2);
        tmp_pixel             = (uint8_t)(in_pixel << 6);
        compressed_unpacked_pixel |= ((tmp_pixel >> 6) & 0x03); //0000.0011

        out2b_buffer[col / 4] = compressed_unpacked_pixel;
    }

    //we can have up to 3 pixels remaining
    if (w_rem > 0) {
        uint8_t compressed_unpacked_pixel = 0;
        //+0
        in_pixel              = in16b_buffer[col + 0];
        out8b_buffer[col + 0] = (uint8_t)(in_pixel >> 2);
        tmp_pixel             = (uint8_t)(in_pixel << 6);
        compressed_unpacked_pixel |= ((tmp_pixel >> 0) & 0xC0); //1100.0000

        if (w_rem > 1) {
            //+1
            in_pixel              = in16b_buffer[col + 1];
            out8b_buffer[col + 1] = (uint8_t)(in_pixel >> 2);
            tmp_pixel             = (uint8_t)(in_pixel << 6);
            compressed_unpacked_pixel |= ((tmp_pixel >> 2) & 0x30); //0011.0000
        }
        if (w_rem > 2) {
            //+2
            in_pixel              = in16b_buffer[col + 2];
            out8b_buffer[col + 2] = (uint8_t)(in_pixel >> 2);
            tmp_pixel             = (uint8_t)(in_pixel << 6);
            compressed_unpacked_pixel |= ((tmp_pixel >> 4) & 0x0C); //0000.1100
        }

        out2b_buffer[col / 4] = compressed_unpacked_pixel;
    }
}

void svt_unpack_and_2bcompress_neon(uint16_t* in16b_buffer, uint32_t in16b_stride, uint8_t* out8b_buffer,
                                    uint32_t out8b_stride, uint8_t* out2b_buffer, uint32_t out2b_stride, uint32_t width,
                                    uint32_t height) {
    if (width == 32) {
        for (uint32_t h = 0; h < height; h++) {
            unpack_and_2bcompress_32_neon(
                in16b_buffer + h * in16b_stride, out8b_buffer + h * out8b_stride, out2b_buffer + h * out2b_stride, 2);
        }
    } else if (width == 64) {
        for (uint32_t h = 0; h < height; h++) {
            unpack_and_2bcompress_32_neon(
                in16b_buffer + h * in16b_stride, out8b_buffer + h * out8b_stride, out2b_buffer + h * out2b_stride, 4);
        }
    } else {
        uint32_t offset_rem   = width & 0xfffffff0;
        uint32_t offset2b_rem = offset_rem >> 2;
        uint32_t remainder    = width & 0xf;
        for (uint32_t h = 0; h < height; h++) {
            unpack_and_2bcompress_32_neon(in16b_buffer + h * in16b_stride,
                                          out8b_buffer + h * out8b_stride,
                                          out2b_buffer + h * out2b_stride,
                                          width >> 4);
            if (remainder) {
                svt_unpack_and_2bcompress_remainder(in16b_buffer + h * in16b_stride + offset_rem,
                                                    out8b_buffer + h * out8b_stride + offset_rem,
                                                    out2b_buffer + h * out2b_stride + offset2b_rem,
                                                    remainder);
            }
        }
    }
}

static const uint8_t unpack_tbl[64] = {0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3,
                                       4,  4,  4,  4,  5,  5,  5,  5,  6,  6,  6,  6,  7,  7,  7,  7,
                                       8,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 10, 11, 11, 11, 11,
                                       12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15};

static const int8_t shift[4] = {0, 2, 4, 6};

static inline void compressed_packmsb_8x2h(const uint8_t* in8_bit_buffer, uint32_t in8_stride,
                                           const uint8_t* inn_bit_buffer, uint32_t inn_stride,
                                           uint16_t* out16_bit_buffer, uint32_t out_stride, uint32_t height) {
    const uint8x8_t idx0_1   = vld1_u8(unpack_tbl + 0 * 8);
    const uint8x8_t idx2_3   = vld1_u8(unpack_tbl + 1 * 8);
    const int8x8_t  shift_s8 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)shift));

    do {
        const uint8x8_t in_2_bit = load_u8_2x2(inn_bit_buffer, inn_stride);

        uint8x8_t ext0_7  = vtbl1_u8(in_2_bit, idx0_1);
        uint8x8_t ext8_15 = vtbl1_u8(in_2_bit, idx2_3);
        ext0_7            = vshl_u8(ext0_7, shift_s8);
        ext8_15           = vshl_u8(ext8_15, shift_s8);

        const uint8x16_t ext0_7q  = vcombine_u8(ext0_7, vdup_n_u8(0));
        const uint8x16_t ext8_15q = vcombine_u8(ext8_15, vdup_n_u8(0));

        const uint8x16_t in_8_bit0 = vcombine_u8(vld1_u8(in8_bit_buffer + 0 * in8_stride), vdup_n_u8(0));
        const uint8x16_t in_8_bit2 = vcombine_u8(vld1_u8(in8_bit_buffer + 1 * in8_stride), vdup_n_u8(0));

        const uint16x8_t concat0 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext0_7q, in_8_bit0)), 6);
        const uint16x8_t concat1 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext8_15q, in_8_bit2)), 6);

        vst1q_u16(out16_bit_buffer + 0 * out_stride, concat0);
        vst1q_u16(out16_bit_buffer + 1 * out_stride, concat1);

        in8_bit_buffer += 2 * in8_stride;
        inn_bit_buffer += 2 * inn_stride;
        out16_bit_buffer += 2 * out_stride;
        height -= 2;
    } while (height != 0);
}

static inline void compressed_packmsb_16x2h(const uint8_t* in8_bit_buffer, uint32_t in8_stride,
                                            const uint8_t* inn_bit_buffer, uint32_t inn_stride,
                                            uint16_t* out16_bit_buffer, uint32_t out_stride, uint32_t height) {
    const uint8x16_t idx0_3   = vld1q_u8(unpack_tbl + 0 * 16);
    const uint8x16_t idx4_7   = vld1q_u8(unpack_tbl + 1 * 16);
    const int8x16_t  shift_s8 = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t*)shift));

    do {
        const uint8x8_t  in_2_bit_lo = load_u8_4x2(inn_bit_buffer, inn_stride);
        const uint8x16_t in_2_bit    = vcombine_u8(in_2_bit_lo, vdup_n_u8(0));

        uint8x16_t ext0_15  = vqtbl1q_u8(in_2_bit, idx0_3);
        uint8x16_t ext16_31 = vqtbl1q_u8(in_2_bit, idx4_7);

        ext0_15  = vshlq_u8(ext0_15, shift_s8);
        ext16_31 = vshlq_u8(ext16_31, shift_s8);

        const uint8x16_t in_8_bit0 = vld1q_u8(in8_bit_buffer + 0 * in8_stride);
        const uint8x16_t in_8_bit2 = vld1q_u8(in8_bit_buffer + 1 * in8_stride);

        const uint16x8_t concat0 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext0_15, in_8_bit0)), 6);
        const uint16x8_t concat1 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext0_15, in_8_bit0)), 6);

        vst1q_u16(out16_bit_buffer + 0, concat0);
        vst1q_u16(out16_bit_buffer + 8, concat1);

        const uint16x8_t concat2 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext16_31, in_8_bit2)), 6);
        const uint16x8_t concat3 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext16_31, in_8_bit2)), 6);

        vst1q_u16(out16_bit_buffer + out_stride + 0, concat2);
        vst1q_u16(out16_bit_buffer + out_stride + 8, concat3);

        in8_bit_buffer += 2 * in8_stride;
        inn_bit_buffer += 2 * inn_stride;
        out16_bit_buffer += 2 * out_stride;
        height -= 2;
    } while (height != 0);
}

static inline void compressed_packmsb_32x2h(const uint8_t* in8_bit_buffer, uint32_t in8_stride,
                                            const uint8_t* inn_bit_buffer, uint32_t inn_stride,
                                            uint16_t* out16_bit_buffer, uint32_t out_stride, uint32_t height) {
    const uint8x16_t idx0_3   = vld1q_u8(unpack_tbl + 0 * 16);
    const uint8x16_t idx4_7   = vld1q_u8(unpack_tbl + 1 * 16);
    const uint8x16_t idx8_11  = vld1q_u8(unpack_tbl + 2 * 16);
    const uint8x16_t idx12_15 = vld1q_u8(unpack_tbl + 3 * 16);
    const int8x16_t  shift_s8 = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t*)shift));

    do {
        const uint8x16_t in_2_bit = load_u8_8x2(inn_bit_buffer, inn_stride);

        uint8x16_t ext0_15  = vqtbl1q_u8(in_2_bit, idx0_3);
        uint8x16_t ext16_31 = vqtbl1q_u8(in_2_bit, idx4_7);
        uint8x16_t ext32_47 = vqtbl1q_u8(in_2_bit, idx8_11);
        uint8x16_t ext48_63 = vqtbl1q_u8(in_2_bit, idx12_15);

        ext0_15  = vshlq_u8(ext0_15, shift_s8);
        ext16_31 = vshlq_u8(ext16_31, shift_s8);
        ext32_47 = vshlq_u8(ext32_47, shift_s8);
        ext48_63 = vshlq_u8(ext48_63, shift_s8);

        const uint8x16_t in_8_bit0 = vld1q_u8(in8_bit_buffer + 0);
        const uint8x16_t in_8_bit1 = vld1q_u8(in8_bit_buffer + 16);
        const uint8x16_t in_8_bit2 = vld1q_u8(in8_bit_buffer + in8_stride);
        const uint8x16_t in_8_bit3 = vld1q_u8(in8_bit_buffer + in8_stride + 16);

        const uint16x8_t concat00 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext0_15, in_8_bit0)), 6);
        const uint16x8_t concat01 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext0_15, in_8_bit0)), 6);
        const uint16x8_t concat02 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext16_31, in_8_bit1)), 6);
        const uint16x8_t concat03 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext16_31, in_8_bit1)), 6);

        vst1q_u16(out16_bit_buffer + 0, concat00);
        vst1q_u16(out16_bit_buffer + 8, concat01);
        vst1q_u16(out16_bit_buffer + 16, concat02);
        vst1q_u16(out16_bit_buffer + 24, concat03);

        const uint16x8_t concat10 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext32_47, in_8_bit2)), 6);
        const uint16x8_t concat11 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext32_47, in_8_bit2)), 6);
        const uint16x8_t concat12 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext48_63, in_8_bit3)), 6);
        const uint16x8_t concat13 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext48_63, in_8_bit3)), 6);

        vst1q_u16(out16_bit_buffer + out_stride + 0, concat10);
        vst1q_u16(out16_bit_buffer + out_stride + 8, concat11);
        vst1q_u16(out16_bit_buffer + out_stride + 16, concat12);
        vst1q_u16(out16_bit_buffer + out_stride + 24, concat13);

        in8_bit_buffer += 2 * in8_stride;
        inn_bit_buffer += 2 * inn_stride;
        out16_bit_buffer += 2 * out_stride;
        height -= 2;
    } while (height != 0);
}

static inline void compressed_packmsb_64xh(const uint8_t* in8_bit_buffer, uint32_t in8_stride,
                                           const uint8_t* inn_bit_buffer, uint32_t inn_stride,
                                           uint16_t* out16_bit_buffer, uint32_t out_stride, uint32_t height) {
    const uint8x16_t idx0_3   = vld1q_u8(unpack_tbl + 0 * 16);
    const uint8x16_t idx4_7   = vld1q_u8(unpack_tbl + 1 * 16);
    const uint8x16_t idx8_11  = vld1q_u8(unpack_tbl + 2 * 16);
    const uint8x16_t idx12_15 = vld1q_u8(unpack_tbl + 3 * 16);
    const int8x16_t  shift_s8 = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t*)shift));

    // one row per iteration
    do {
        const uint8x16_t in_2_bit = vld1q_u8(inn_bit_buffer);

        uint8x16_t ext0_15  = vqtbl1q_u8(in_2_bit, idx0_3);
        uint8x16_t ext16_31 = vqtbl1q_u8(in_2_bit, idx4_7);
        uint8x16_t ext32_47 = vqtbl1q_u8(in_2_bit, idx8_11);
        uint8x16_t ext48_63 = vqtbl1q_u8(in_2_bit, idx12_15);

        ext0_15  = vshlq_u8(ext0_15, shift_s8);
        ext16_31 = vshlq_u8(ext16_31, shift_s8);
        ext32_47 = vshlq_u8(ext32_47, shift_s8);
        ext48_63 = vshlq_u8(ext48_63, shift_s8);

        const uint8x16_t in_8_bit0 = vld1q_u8(in8_bit_buffer + 0);
        const uint8x16_t in_8_bit1 = vld1q_u8(in8_bit_buffer + 16);
        const uint8x16_t in_8_bit2 = vld1q_u8(in8_bit_buffer + 32);
        const uint8x16_t in_8_bit3 = vld1q_u8(in8_bit_buffer + 48);

        // (out_pixel | n_bit_pixel) concatenation
        const uint16x8_t concat00 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext0_15, in_8_bit0)), 6);
        const uint16x8_t concat01 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext0_15, in_8_bit0)), 6);
        const uint16x8_t concat02 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext16_31, in_8_bit1)), 6);
        const uint16x8_t concat03 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext16_31, in_8_bit1)), 6);

        vst1q_u16(out16_bit_buffer + 0, concat00);
        vst1q_u16(out16_bit_buffer + 8, concat01);
        vst1q_u16(out16_bit_buffer + 16, concat02);
        vst1q_u16(out16_bit_buffer + 24, concat03);

        // (out_pixel | n_bit_pixel) concatenation
        const uint16x8_t concat10 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext32_47, in_8_bit2)), 6);
        const uint16x8_t concat11 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext32_47, in_8_bit2)), 6);
        const uint16x8_t concat12 = vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext48_63, in_8_bit3)), 6);
        const uint16x8_t concat13 = vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext48_63, in_8_bit3)), 6);

        vst1q_u16(out16_bit_buffer + 32, concat10);
        vst1q_u16(out16_bit_buffer + 40, concat11);
        vst1q_u16(out16_bit_buffer + 48, concat12);
        vst1q_u16(out16_bit_buffer + 56, concat13);

        in8_bit_buffer += in8_stride;
        inn_bit_buffer += inn_stride;
        out16_bit_buffer += out_stride;
    } while (--height != 0);
}

// The 64-sample groups of whole rows, a row at a time. A wide plane used to be packed as 64-sample columns of
// the full height: a picture was walked top to bottom once per column, with a new cache line (and, for the
// 16-bit output, a new page every few rows) on every access. Row order reads and writes each plane as one
// forward stream. The samples written are the same.
static inline void compressed_packmsb_rows_neon(const uint8_t* in8_bit_buffer, uint32_t in8_stride,
                                                const uint8_t* inn_bit_buffer, uint32_t inn_stride,
                                                uint16_t* out16_bit_buffer, uint32_t out_stride, uint32_t width64,
                                                uint32_t height) {
    const uint8x16_t idx0_3   = vld1q_u8(unpack_tbl + 0 * 16);
    const uint8x16_t idx4_7   = vld1q_u8(unpack_tbl + 1 * 16);
    const uint8x16_t idx8_11  = vld1q_u8(unpack_tbl + 2 * 16);
    const uint8x16_t idx12_15 = vld1q_u8(unpack_tbl + 3 * 16);
    const int8x16_t  shift_s8 = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t*)shift));
    do {
        for (uint32_t x = 0; x < width64; x += 64) {
            const uint8x16_t in_2_bit = vld1q_u8(inn_bit_buffer + (x >> 2));
            const uint8x16_t ext0     = vshlq_u8(vqtbl1q_u8(in_2_bit, idx0_3), shift_s8);
            const uint8x16_t ext1     = vshlq_u8(vqtbl1q_u8(in_2_bit, idx4_7), shift_s8);
            const uint8x16_t ext2     = vshlq_u8(vqtbl1q_u8(in_2_bit, idx8_11), shift_s8);
            const uint8x16_t ext3     = vshlq_u8(vqtbl1q_u8(in_2_bit, idx12_15), shift_s8);
            const uint8x16_t in0      = vld1q_u8(in8_bit_buffer + x + 0);
            const uint8x16_t in1      = vld1q_u8(in8_bit_buffer + x + 16);
            const uint8x16_t in2      = vld1q_u8(in8_bit_buffer + x + 32);
            const uint8x16_t in3      = vld1q_u8(in8_bit_buffer + x + 48);
            uint16_t* const  out      = out16_bit_buffer + x;
            // (out_pixel | n_bit_pixel) concatenation
            vst1q_u16(out + 0, vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext0, in0)), 6));
            vst1q_u16(out + 8, vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext0, in0)), 6));
            vst1q_u16(out + 16, vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext1, in1)), 6));
            vst1q_u16(out + 24, vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext1, in1)), 6));
            vst1q_u16(out + 32, vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext2, in2)), 6));
            vst1q_u16(out + 40, vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext2, in2)), 6));
            vst1q_u16(out + 48, vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(ext3, in3)), 6));
            vst1q_u16(out + 56, vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(ext3, in3)), 6));
        }
        in8_bit_buffer += in8_stride;
        inn_bit_buffer += inn_stride;
        out16_bit_buffer += out_stride;
    } while (--height != 0);
}

void svt_compressed_packmsb_neon(uint8_t* in8_bit_buffer, uint32_t in8_stride, uint8_t* inn_bit_buffer,
                                 uint32_t inn_stride, uint16_t* out16_bit_buffer, uint32_t out_stride, uint32_t width,
                                 uint32_t height) {
    if (width >= 128 && height) {
        const uint32_t width64 = width & ~63u;
        compressed_packmsb_rows_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, width64, height);
        // what is left of each row (fewer than 64 samples) goes through the narrow paths below
        inn_bit_buffer += width64 >> 2;
        in8_bit_buffer += width64;
        out16_bit_buffer += width64;
        width -= width64;
        if (!width) {
            return;
        }
    }
    if (width == 32) {
        compressed_packmsb_32x2h(
            in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, height);
    } else if (width == 64) {
        compressed_packmsb_64xh(
            in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, height);
    } else {
        while (width >= 64) {
            compressed_packmsb_64xh(
                in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, height);

            inn_bit_buffer += 16; // 4 elements per byte.
            in8_bit_buffer += 64;
            out16_bit_buffer += 64;
            width -= 64;
        }
        if (width >= 32) {
            compressed_packmsb_32x2h(
                in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, height);

            inn_bit_buffer += 8; // 4 elements per byte.
            in8_bit_buffer += 32;
            out16_bit_buffer += 32;
            width -= 32;
        }
        if (width >= 16) {
            compressed_packmsb_16x2h(
                in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, height);

            inn_bit_buffer += 4; // 4 elements per byte.
            in8_bit_buffer += 16;
            out16_bit_buffer += 16;
            width -= 16;
        }
        if (width >= 8) {
            compressed_packmsb_8x2h(
                in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, height);

            inn_bit_buffer += 2; // 4 elements per byte.
            in8_bit_buffer += 8;
            out16_bit_buffer += 8;
            width -= 8;
        }
        if (width) {
            svt_compressed_packmsb_c(
                in8_bit_buffer, in8_stride, inn_bit_buffer, inn_stride, out16_bit_buffer, out_stride, width, height);
        }
    }
}

static INLINE void pack2d_16_neon(const uint8_t* msb, const uint8_t* lsb, uint16_t* out) {
    const uint8x16_t m = vld1q_u8(msb);
    const uint8x16_t l = vld1q_u8(lsb);
    vst1q_u16(out, vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(l, m)), 6));
    vst1q_u16(out + 8, vshrq_n_u16(vreinterpretq_u16_u8(vzip2q_u8(l, m)), 6));
}

static INLINE void pack2d_padded_rows_neon(const uint8_t* msb, uint32_t msb_stride, const uint8_t* lsb, uint16_t* out,
                                           uint32_t lsb_stride, uint32_t out_stride, uint32_t width, uint32_t rows) {
    for (uint32_t y = 0; y < rows; ++y) {
        for (uint32_t x = 0; x + 16 <= width; x += 16) {
            pack2d_16_neon(msb + y * msb_stride + x, lsb + y * lsb_stride + x, out + y * out_stride + x);
        }
        if ((width & 15) == 8) {
            const uint32_t   tail = width & ~15u;
            const uint8x16_t m    = vcombine_u8(vld1_u8(msb + y * msb_stride + tail), vdup_n_u8(0));
            const uint8x16_t l    = vcombine_u8(vld1_u8(lsb + y * lsb_stride + tail), vdup_n_u8(0));
            vst1q_u16(out + y * out_stride + tail, vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(l, m)), 6));
        } else if (width == 20) {
            const uint8x8_t m = load_unaligned_u8_4x1(msb + y * msb_stride + 16);
            const uint8x8_t l = load_unaligned_u8_4x1(lsb + y * lsb_stride + 16);
            vst1_u16(out + y * out_stride + 16, vshr_n_u16(vreinterpret_u16_u8(vzip1_u8(l, m)), 6));
        }
    }
}

// Specialize padded prediction widths while retaining arbitrary strides
// and even heights. Unscaled NEON 2D windows need only a four-pixel border.
static INLINE void pack2d_padded_neon(uint8_t* msb, uint32_t msb_stride, uint8_t* lsb, uint16_t* out,
                                      uint32_t lsb_stride, uint32_t out_stride, uint32_t width, uint32_t height,
                                      uint32_t rows) {
    uint32_t y = 0;
    for (; y + rows <= height; y += rows) {
        pack2d_padded_rows_neon(msb, msb_stride, lsb, out, lsb_stride, out_stride, width, rows);
        msb += rows * msb_stride;
        lsb += rows * lsb_stride;
        out += rows * out_stride;
    }
    for (; y < height; y += 2) {
        pack2d_padded_rows_neon(msb, msb_stride, lsb, out, lsb_stride, out_stride, width, 2);
        msb += 2 * msb_stride;
        lsb += 2 * lsb_stride;
        out += 2 * out_stride;
    }
}

// Isolate the unrolled widths so their register allocation does not slow
// the common 32-pixel path.
static NOINLINE void pack2d_padded_widths_neon(uint8_t* in8_bit_buffer, uint32_t in8_stride, uint8_t* inn_bit_buffer,
                                               uint16_t* out16_bit_buffer, uint32_t inn_stride, uint32_t out_stride,
                                               uint32_t width, uint32_t height) {
    if (width == 24) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 24, height, 4);
        return;
    }
    if (width == 48) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 48, height, 4);
        return;
    }
    if (width == 80) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 80, height, 4);
        return;
    }
    if (width == 40) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 40, height, 4);
        return;
    }
    if (width == 72) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 72, height, 4);
        return;
    }
    if (width == 136) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 136, height, 4);
        return;
    }
    if (width == 20) {
        pack2d_padded_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, 20, height, 2);
        return;
    }
}

void svt_enc_msb_pack2d_neon(uint8_t* in8_bit_buffer, uint32_t in8_stride, uint8_t* inn_bit_buffer,
                             uint16_t* out16_bit_buffer, uint32_t inn_stride, uint32_t out_stride, uint32_t width,
                             uint32_t height) {
    uint32_t count_width, count_height;

    if (width == 32) {
        for (count_height = 0; count_height < height; count_height += 2) {
            const uint8x16_t inn_bit_buffer_1 = vld1q_u8(inn_bit_buffer);
            const uint8x16_t inn_bit_buffer_2 = vld1q_u8(inn_bit_buffer + 16);
            const uint8x16_t inn_bit_buffer_3 = vld1q_u8(inn_bit_buffer + inn_stride);
            const uint8x16_t inn_bit_buffer_4 = vld1q_u8(inn_bit_buffer + inn_stride + 16);

            const uint8x16_t in_8bit_buffer1 = vld1q_u8(in8_bit_buffer);
            const uint8x16_t in_8bit_buffer2 = vld1q_u8(in8_bit_buffer + 16);
            const uint8x16_t in_8bit_buffer3 = vld1q_u8(in8_bit_buffer + in8_stride);
            const uint8x16_t in_8bit_buffer4 = vld1q_u8(in8_bit_buffer + in8_stride + 16);

            const uint16x8_t out_pixel_1 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_1, in_8bit_buffer1)), 6);
            const uint16x8_t out_pixel_2 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_1, in_8bit_buffer1)), 6);
            const uint16x8_t out_pixel_3 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_2, in_8bit_buffer2)), 6);
            const uint16x8_t out_pixel_4 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_2, in_8bit_buffer2)), 6);
            const uint16x8_t out_pixel_5 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_3, in_8bit_buffer3)), 6);
            const uint16x8_t out_pixel_6 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_3, in_8bit_buffer3)), 6);
            const uint16x8_t out_pixel_7 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_4, in_8bit_buffer4)), 6);
            const uint16x8_t out_pixel_8 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_4, in_8bit_buffer4)), 6);

            vst1q_u16(out16_bit_buffer + 0, out_pixel_1);
            vst1q_u16(out16_bit_buffer + 8, out_pixel_2);
            vst1q_u16(out16_bit_buffer + 16, out_pixel_3);
            vst1q_u16(out16_bit_buffer + 24, out_pixel_4);
            vst1q_u16(out16_bit_buffer + out_stride + 0, out_pixel_5);
            vst1q_u16(out16_bit_buffer + out_stride + 8, out_pixel_6);
            vst1q_u16(out16_bit_buffer + out_stride + 16, out_pixel_7);
            vst1q_u16(out16_bit_buffer + out_stride + 24, out_pixel_8);

            in8_bit_buffer += (in8_stride << 1);
            inn_bit_buffer += (inn_stride << 1);
            out16_bit_buffer += (out_stride << 1);
        }
    } else if (width == 24 || width == 48 || width == 80 || width == 20 || width == 40 || width == 72 || width == 136) {
        pack2d_padded_widths_neon(
            in8_bit_buffer, in8_stride, inn_bit_buffer, out16_bit_buffer, inn_stride, out_stride, width, height);
    } else if (width == 4) {
        for (count_height = 0; count_height < height; count_height += 2) {
            vst1_u16(out16_bit_buffer,
                     vshr_n_u16(vreinterpret_u16_u8(vzip1_u8(load_unaligned_u8_4x1(inn_bit_buffer),
                                                             load_unaligned_u8_4x1(in8_bit_buffer))),
                                6));
            vst1_u16(out16_bit_buffer + out_stride,
                     vshr_n_u16(vreinterpret_u16_u8(vzip1_u8(load_unaligned_u8_4x1(inn_bit_buffer + inn_stride),
                                                             load_unaligned_u8_4x1(in8_bit_buffer + in8_stride))),
                                6));

            out16_bit_buffer += (out_stride << 1);
            in8_bit_buffer += (in8_stride << 1);
            inn_bit_buffer += (inn_stride << 1);
        }
    } else if (width == 8) {
        for (count_height = 0; count_height < height; count_height += 2) {
            vst1q_u16(
                out16_bit_buffer,
                vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(inn_bit_buffer))), vdup_n_u8(0)),
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(in8_bit_buffer))), vdup_n_u8(0)))),
                            6));
            vst1q_u16(
                out16_bit_buffer + out_stride,
                vshrq_n_u16(vreinterpretq_u16_u8(vzip1q_u8(
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(inn_bit_buffer + inn_stride))),
                                            vdup_n_u8(0)),
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(in8_bit_buffer + in8_stride))),
                                            vdup_n_u8(0)))),
                            6));

            out16_bit_buffer += (out_stride << 1);
            in8_bit_buffer += (in8_stride << 1);
            inn_bit_buffer += (inn_stride << 1);
        }
    } else if (width == 16) {
        for (count_height = 0; count_height < height; count_height += 2) {
            const uint8x16_t inn_bit_buffer_lo = vld1q_u8(inn_bit_buffer);
            const uint8x16_t inn_bit_buffer_hi = vld1q_u8(inn_bit_buffer + inn_stride);
            const uint8x16_t in_8bit_buffer_lo = vld1q_u8(in8_bit_buffer);
            const uint8x16_t in_8bit_buffer_hi = vld1q_u8(in8_bit_buffer + in8_stride);

            const uint16x8_t out_pixel_1 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_lo, in_8bit_buffer_lo)), 6);
            const uint16x8_t out_pixel_2 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_lo, in_8bit_buffer_lo)), 6);
            const uint16x8_t out_pixel_3 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_hi, in_8bit_buffer_hi)), 6);
            const uint16x8_t out_pixel_4 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_hi, in_8bit_buffer_hi)), 6);

            vst1q_u16(out16_bit_buffer + 0, out_pixel_1);
            vst1q_u16(out16_bit_buffer + 8, out_pixel_2);
            vst1q_u16(out16_bit_buffer + out_stride + 0, out_pixel_3);
            vst1q_u16(out16_bit_buffer + out_stride + 8, out_pixel_4);

            in8_bit_buffer += (in8_stride << 1);
            inn_bit_buffer += (inn_stride << 1);
            out16_bit_buffer += (out_stride << 1);
        }
    } else if (width == 64) {
        for (count_height = 0; count_height < height; ++count_height) {
            const uint8x16_t inn_bit_buffer_1 = vld1q_u8(inn_bit_buffer);
            const uint8x16_t inn_bit_buffer_2 = vld1q_u8(inn_bit_buffer + 16);
            const uint8x16_t inn_bit_buffer_3 = vld1q_u8(inn_bit_buffer + 32);
            const uint8x16_t inn_bit_buffer_4 = vld1q_u8(inn_bit_buffer + 48);

            const uint8x16_t in_8bit_buffer1 = vld1q_u8(in8_bit_buffer);
            const uint8x16_t in_8bit_buffer2 = vld1q_u8(in8_bit_buffer + 16);
            const uint8x16_t in_8bit_buffer3 = vld1q_u8(in8_bit_buffer + 32);
            const uint8x16_t in_8bit_buffer4 = vld1q_u8(in8_bit_buffer + 48);

            const uint16x8_t out_pixel_1 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_1, in_8bit_buffer1)), 6);
            const uint16x8_t out_pixel_2 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_1, in_8bit_buffer1)), 6);
            const uint16x8_t out_pixel_3 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_2, in_8bit_buffer2)), 6);
            const uint16x8_t out_pixel_4 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_2, in_8bit_buffer2)), 6);
            const uint16x8_t out_pixel_5 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_3, in_8bit_buffer3)), 6);
            const uint16x8_t out_pixel_6 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_3, in_8bit_buffer3)), 6);
            const uint16x8_t out_pixel_7 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip1q_u8(inn_bit_buffer_4, in_8bit_buffer4)), 6);
            const uint16x8_t out_pixel_8 = vshrq_n_u16(
                vreinterpretq_u16_u8(vzip2q_u8(inn_bit_buffer_4, in_8bit_buffer4)), 6);

            vst1q_u16(out16_bit_buffer + 0, out_pixel_1);
            vst1q_u16(out16_bit_buffer + 8, out_pixel_2);
            vst1q_u16(out16_bit_buffer + 16, out_pixel_3);
            vst1q_u16(out16_bit_buffer + 24, out_pixel_4);
            vst1q_u16(out16_bit_buffer + 32, out_pixel_5);
            vst1q_u16(out16_bit_buffer + 40, out_pixel_6);
            vst1q_u16(out16_bit_buffer + 48, out_pixel_7);
            vst1q_u16(out16_bit_buffer + 56, out_pixel_8);

            in8_bit_buffer += in8_stride;
            inn_bit_buffer += inn_stride;
            out16_bit_buffer += out_stride;
        }
    } else {
        uint32_t in_n_stride_diff = (inn_stride << 1) - width;
        uint32_t in_8_stride_diff = (in8_stride << 1) - width;
        uint32_t out_stride_diff  = (out_stride << 1) - width;

        if (!(width & 7)) {
            for (count_height = 0; count_height < height; count_height += 2) {
                for (count_width = 0; count_width < width; count_width += 8) {
                    vst1q_u16(
                        out16_bit_buffer,
                        vshrq_n_u16(
                            vreinterpretq_u16_u8(vzip1q_u8(
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(inn_bit_buffer))), vdup_n_u8(0)),
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(in8_bit_buffer))), vdup_n_u8(0)))),
                            6));
                    vst1q_u16(
                        out16_bit_buffer + out_stride,
                        vshrq_n_u16(
                            vreinterpretq_u16_u8(vzip1q_u8(
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(inn_bit_buffer + inn_stride))),
                                            vdup_n_u8(0)),
                                vcombine_u8(vreinterpret_u8_u64(vld1_u64((uint64_t*)(in8_bit_buffer + in8_stride))),
                                            vdup_n_u8(0)))),
                            6));

                    out16_bit_buffer += 8;
                    in8_bit_buffer += 8;
                    inn_bit_buffer += 8;
                }
                in8_bit_buffer += in_8_stride_diff;
                inn_bit_buffer += in_n_stride_diff;
                out16_bit_buffer += out_stride_diff;
            }
        } else {
            for (count_height = 0; count_height < height; count_height += 2) {
                for (count_width = 0; count_width < width; count_width += 4) {
                    vst1_u16(out16_bit_buffer,
                             vshr_n_u16(vreinterpret_u16_u8(vzip1_u8(load_unaligned_u8_4x1(inn_bit_buffer),
                                                                     load_unaligned_u8_4x1(in8_bit_buffer))),
                                        6));
                    vst1_u16(
                        out16_bit_buffer + out_stride,
                        vshr_n_u16(vreinterpret_u16_u8(vzip1_u8(load_unaligned_u8_4x1(inn_bit_buffer + inn_stride),
                                                                load_unaligned_u8_4x1(in8_bit_buffer + in8_stride))),
                                   6));

                    out16_bit_buffer += 4;
                    in8_bit_buffer += 4;
                    inn_bit_buffer += 4;
                }
                in8_bit_buffer += in_8_stride_diff;
                inn_bit_buffer += in_n_stride_diff;
                out16_bit_buffer += out_stride_diff;
            }
        }
    }
}

// Use separate 64-bit accumulators for the two halves of each coefficient row
static INLINE void accumulate_coeff_sse_neon(const int32_t* coeff, const int32_t* recon, int64x2_t* lo, int64x2_t* hi) {
    int32x4_t diff = vld1q_s32(coeff);
    if (recon) {
        diff = vsubq_s32(diff, vld1q_s32(recon));
    }
    *lo = vmlal_s32(*lo, vget_low_s32(diff), vget_low_s32(diff));
    *hi = vmlal_high_s32(*hi, diff, diff);
}

static AOM_FORCE_INLINE uint64_t coeff_sse_neon(const int32_t* coeff, const int32_t* recon, uint32_t stride,
                                                uint32_t width, uint32_t height) {
    assert(!(width & 3));
    int64x2_t s0 = vdupq_n_s64(0), s1 = vdupq_n_s64(0);
    int64x2_t s2 = vdupq_n_s64(0), s3 = vdupq_n_s64(0);
    for (uint32_t y = 0; y < height; ++y) {
        uint32_t x = 0;
        for (; x + 8 <= width; x += 8) {
            accumulate_coeff_sse_neon(coeff + x, recon ? recon + x : NULL, &s0, &s1);
            accumulate_coeff_sse_neon(coeff + x + 4, recon ? recon + x + 4 : NULL, &s2, &s3);
        }
        if (x < width) {
            accumulate_coeff_sse_neon(coeff + x, recon ? recon + x : NULL, &s0, &s1);
        }
        coeff += stride;
        if (recon) {
            recon += stride;
        }
    }
    return (uint64_t)vaddvq_s64(vaddq_s64(vaddq_s64(s0, s1), vaddq_s64(s2, s3)));
}

uint64_t svt_aom_coeff_sse_neon(const int32_t* coeff, const int32_t* recon, uint32_t stride, uint32_t width,
                                uint32_t height) {
    EB_ASSUME(recon != NULL);
    return coeff_sse_neon(coeff, recon, stride, width, height);
}

void svt_full_distortion_kernel_cbf_zero32_bits_neon(int32_t* coeff, uint32_t coeff_stride,
                                                     uint64_t distortion_result[DIST_CALC_TOTAL], uint32_t area_width,
                                                     uint32_t area_height) {
    const uint64_t energy = coeff_sse_neon(coeff, NULL, coeff_stride, area_width, area_height);
    vst1q_u64(distortion_result, vdupq_n_u64(energy));
}

/******************************************************************************************************
                                       svt_residual_kernel16bit_neon
******************************************************************************************************/
void svt_residual_kernel16bit_neon(uint16_t* input, uint32_t input_stride, uint16_t* pred, uint32_t pred_stride,
                                   int16_t* residual, uint32_t residual_stride, uint32_t area_width,
                                   uint32_t area_height) {
    if (area_width == 4) {
        for (uint32_t height = 0; height < area_height; height += 2) {
            const uint16x4_t residual64_0 = vsub_u16(vld1_u16(input), vld1_u16(pred));
            const uint16x4_t residual64_1 = vsub_u16(vld1_u16((input + input_stride)), vld1_u16((pred + pred_stride)));

            vst1_s16(residual, vreinterpret_s16_u16(residual64_0));
            vst1_s16((residual + residual_stride), vreinterpret_s16_u16(residual64_1));

            input += input_stride << 1;
            pred += pred_stride << 1;
            residual += residual_stride << 1;
        }
    } else if (area_width == 8) {
        for (uint32_t height = 0; height < area_height; height += 2) {
            const uint16x8_t residual0 = vsubq_u16(vld1q_u16(input), vld1q_u16(pred));
            const uint16x8_t residual1 = vsubq_u16(vld1q_u16((input + input_stride)), vld1q_u16((pred + pred_stride)));

            vst1q_s16(residual, vreinterpretq_s16_u16(residual0));
            vst1q_s16((residual + residual_stride), vreinterpretq_s16_u16(residual1));

            input += input_stride << 1;
            pred += pred_stride << 1;
            residual += residual_stride << 1;
        }
    } else if (area_width == 16) {
        for (uint32_t height = 0; height < area_height; height += 2) {
            const uint16x8_t residual0 = vsubq_u16(vld1q_u16(input), vld1q_u16(pred));
            const uint16x8_t residual1 = vsubq_u16(vld1q_u16((input + 8)), vld1q_u16((pred + 8)));
            const uint16x8_t residual2 = vsubq_u16(vld1q_u16((input + input_stride)), vld1q_u16((pred + pred_stride)));
            const uint16x8_t residual3 = vsubq_u16(vld1q_u16((input + input_stride + 8)),
                                                   vld1q_u16((pred + pred_stride + 8)));

            vst1q_s16(residual, vreinterpretq_s16_u16(residual0));
            vst1q_s16((residual + 8), vreinterpretq_s16_u16(residual1));
            vst1q_s16((residual + residual_stride), vreinterpretq_s16_u16(residual2));
            vst1q_s16((residual + residual_stride + 8), vreinterpretq_s16_u16(residual3));

            input += input_stride << 1;
            pred += pred_stride << 1;
            residual += residual_stride << 1;
        }
    } else if (area_width == 32) {
        for (uint32_t height = 0; height < area_height; height += 2) {
            vst1q_s16(residual, vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(input), vld1q_u16(pred))));
            vst1q_s16((residual + 8), vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 8)), vld1q_u16((pred + 8)))));
            vst1q_s16((residual + 16),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 16)), vld1q_u16((pred + 16)))));
            vst1q_s16((residual + 24),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 24)), vld1q_u16((pred + 24)))));

            vst1q_s16(
                (residual + residual_stride),
                vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + input_stride)), vld1q_u16((pred + pred_stride)))));
            vst1q_s16((residual + residual_stride + 8),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 8)), vld1q_u16((pred + pred_stride + 8)))));
            vst1q_s16((residual + residual_stride + 16),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 16)), vld1q_u16((pred + pred_stride + 16)))));
            vst1q_s16((residual + residual_stride + 24),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 24)), vld1q_u16((pred + pred_stride + 24)))));

            input += input_stride << 1;
            pred += pred_stride << 1;
            residual += residual_stride << 1;
        }
    } else if (area_width == 64) { // Branch was not tested because the encoder had max txb_size of 32
        for (uint32_t height = 0; height < area_height; height += 2) {
            vst1q_s16(residual, vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(input), vld1q_u16(pred))));
            vst1q_s16((residual + 8), vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 8)), vld1q_u16((pred + 8)))));
            vst1q_s16((residual + 16),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 16)), vld1q_u16((pred + 16)))));
            vst1q_s16((residual + 24),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 24)), vld1q_u16((pred + 24)))));
            vst1q_s16((residual + 32),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 32)), vld1q_u16((pred + 32)))));
            vst1q_s16((residual + 40),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 40)), vld1q_u16((pred + 40)))));
            vst1q_s16((residual + 48),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 48)), vld1q_u16((pred + 48)))));
            vst1q_s16((residual + 56),
                      vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + 56)), vld1q_u16((pred + 56)))));

            vst1q_s16(
                (residual + residual_stride),
                vreinterpretq_s16_u16(vsubq_u16(vld1q_u16((input + input_stride)), vld1q_u16((pred + pred_stride)))));
            vst1q_s16((residual + residual_stride + 8),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 8)), vld1q_u16((pred + pred_stride + 8)))));
            vst1q_s16((residual + residual_stride + 16),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 16)), vld1q_u16((pred + pred_stride + 16)))));
            vst1q_s16((residual + residual_stride + 24),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 24)), vld1q_u16((pred + pred_stride + 24)))));
            vst1q_s16((residual + residual_stride + 32),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 32)), vld1q_u16((pred + pred_stride + 32)))));
            vst1q_s16((residual + residual_stride + 40),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 40)), vld1q_u16((pred + pred_stride + 40)))));
            vst1q_s16((residual + residual_stride + 48),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 48)), vld1q_u16((pred + pred_stride + 48)))));
            vst1q_s16((residual + residual_stride + 56),
                      vreinterpretq_s16_u16(
                          vsubq_u16(vld1q_u16((input + input_stride + 56)), vld1q_u16((pred + pred_stride + 56)))));

            input += input_stride << 1;
            pred += pred_stride << 1;
            residual += residual_stride << 1;
        }
    } else {
        const uint32_t input_stride_diff    = 2 * input_stride - area_width;
        const uint32_t pred_stride_diff     = 2 * pred_stride - area_width;
        const uint32_t residual_stride_diff = 2 * residual_stride - area_width;

        if (!(area_width & 7)) {
            for (uint32_t height = 0; height < area_height; height += 2) {
                for (uint32_t width = 0; width < area_width; width += 8) {
                    vst1q_s16(residual, vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(input), vld1q_u16(pred))));
                    vst1q_s16((residual + residual_stride),
                              vreinterpretq_s16_u16(
                                  vsubq_u16(vld1q_u16((input + input_stride)), vld1q_u16((pred + pred_stride)))));

                    input += 8;
                    pred += 8;
                    residual += 8;
                }
                input    = input + input_stride_diff;
                pred     = pred + pred_stride_diff;
                residual = residual + residual_stride_diff;
            }
        } else {
            for (uint32_t height = 0; height < area_height; height += 2) {
                for (uint32_t width = 0; width < area_width; width += 4) {
                    vst1_s16(residual,
                             vreinterpret_s16_u16(vget_low_u16(vsubq_u16(vld1q_u16(input), vld1q_u16(pred)))));
                    vst1_s16((residual + residual_stride),
                             vreinterpret_s16_u16(vget_low_u16(
                                 vsubq_u16(vld1q_u16((input + input_stride)), vld1q_u16((pred + pred_stride))))));

                    input += 4;
                    pred += 4;
                    residual += 4;
                }
                input += input_stride_diff;
                pred += pred_stride_diff;
                residual += residual_stride_diff;
            }
        }
    }
}

void svt_convert_8bit_to_16bit_neon(uint8_t* src, uint32_t src_stride, uint16_t* dst, uint32_t dst_stride,
                                    uint32_t width, uint32_t height) {
    do {
        uint32_t       w       = width;
        const uint8_t* src_ptr = src;
        uint16_t*      dst_ptr = dst;
        while (w >= 16) {
            const uint8x16_t s = vld1q_u8(src_ptr);
            vst1q_u16(dst_ptr, vmovl_u8(vget_low_u8(s)));
            vst1q_u16(dst_ptr + 8, vmovl_high_u8(s));
            src_ptr += 16;
            dst_ptr += 16;
            w -= 16;
        }
        if (w >= 8) {
            vst1q_u16(dst_ptr, vmovl_u8(vld1_u8(src_ptr)));
            src_ptr += 8;
            dst_ptr += 8;
            w -= 8;
        }
        for (uint32_t i = 0; i < w; i++) {
            dst_ptr[i] = src_ptr[i];
        }
        src += src_stride;
        dst += dst_stride;
    } while (--height != 0);
}

// Function is created with assumption that src buffer stores values in range [0..255]
void svt_convert_16bit_to_8bit_neon(uint16_t* src, uint32_t src_stride, uint8_t* dst, uint32_t dst_stride,
                                    uint32_t width, uint32_t height) {
    do {
        uint32_t        w       = width;
        const uint16_t* src_ptr = src;
        uint8_t*        dst_ptr = dst;
        while (w >= 16) {
            vst1q_u8(dst_ptr, vmovn_high_u16(vmovn_u16(vld1q_u16(src_ptr)), vld1q_u16(src_ptr + 8)));
            src_ptr += 16;
            dst_ptr += 16;
            w -= 16;
        }
        if (w >= 8) {
            vst1_u8(dst_ptr, vmovn_u16(vld1q_u16(src_ptr)));
            src_ptr += 8;
            dst_ptr += 8;
            w -= 8;
        }
        for (uint32_t i = 0; i < w; i++) {
            dst_ptr[i] = (uint8_t)src_ptr[i];
        }
        src += src_stride;
        dst += dst_stride;
    } while (--height != 0);
}

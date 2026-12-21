/* SPDX-License-Identifier: BSD-2-Clause */
#include <arm_neon.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "aom_dsp_rtcd.h"
#include "hadamard_path_neon.h"
#include "intra_classifier_neon.h"
#include "intra_prediction.h"
#include "transpose_neon.h"

static inline int16x8_t intra_axis_hadamard_neon(int16x8_t a) {
    for (int pass = 0; pass < 3; pass++) {
        const int16x8_t b = vrev32q_s16(a);
        a                 = vuzp1q_s16(vaddq_s16(a, b), vsubq_s16(a, b));
    }
    static const uint8_t order[16] = {0, 1, 12, 13, 8, 9, 4, 5, 6, 7, 14, 15, 10, 11, 2, 3};
    return vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(a), vld1q_u8(order)));
}

static inline uint32_t residual_satd_4x4_neon(int16x8_t d02, int16x8_t d13) {
    int16x8_t a0 = vhaddq_s16(d02, d13);
    int16x8_t a1 = vhsubq_s16(d02, d13);
    int16x8_t b0 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s16(a0), vreinterpretq_s64_s16(a1)));
    int16x8_t b1 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s16(a0), vreinterpretq_s64_s16(a1)));
    a0           = vaddq_s16(b0, b1);
    a1           = vsubq_s16(b0, b1);
    b0           = vtrn1q_s16(a0, a1);
    b1           = vtrn2q_s16(a0, a1);
    a0           = vabsq_s16(vhaddq_s16(b0, b1));
    a1           = vabsq_s16(vhsubq_s16(b0, b1));
    b0           = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a1)));
    b1           = vreinterpretq_s16_s32(vtrn2q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a1)));
    return vaddlvq_s16(vmaxq_s16(b0, b1)) << 1;
}

static inline uint8x8_t smooth4_repeat4(const uint8_t* p) {
    uint32_t value;
    memcpy(&value, p, sizeof(value));
    return vreinterpret_u8_u32(vdup_n_u32(value));
}

static inline uint8x8_t smooth4_repeat_rows(uint8_t first, uint8_t second) {
    return vreinterpret_u8_u32(
        vset_lane_u32((uint32_t)second * 0x01010101U, vdup_n_u32((uint32_t)first * 0x01010101U), 1));
}

static inline uint8x8_t smooth4_inverse_weight(uint8x8_t weight) {
    return vreinterpret_u8_s8(vneg_s8(vreinterpret_s8_u8(weight)));
}

static inline uint8x8_t smooth4_paeth8(uint8x8_t top, uint8x8_t left, uint8x8_t corner) {
    const uint8x8_t  left_dist   = vabd_u8(top, corner);
    const uint8x8_t  top_dist    = vabd_u8(left, corner);
    const uint16x8_t corner_dist = vabdq_u16(vaddl_u8(top, left), vaddl_u8(corner, corner));
    const uint8x8_t  left_mask   = vand_u8(vcle_u8(left_dist, top_dist),
                                        vmovn_u16(vcleq_u16(vmovl_u8(left_dist), corner_dist)));
    const uint8x8_t  top_mask    = vmovn_u16(vcleq_u16(vmovl_u8(top_dist), corner_dist));
    return vbsl_u8(vorr_u8(left_mask, top_mask), vbsl_u8(left_mask, left, top), corner);
}

static inline uint32_t intra_satd_4x4_neon(uint8x8_t s02, uint8x8_t s13, uint8x8_t pred02, uint8x8_t pred13) {
    return residual_satd_4x4_neon(vreinterpretq_s16_u16(vsubl_u8(s02, pred02)),
                                  vreinterpretq_s16_u16(vsubl_u8(s13, pred13)));
}

void svt_aom_intra_pd0_satd_4x4_neon(const uint8_t* src, ptrdiff_t stride, const uint8_t* top, const uint8_t* left,
                                     int width, int height, uint8_t dc, uint32_t costs[7]) {
    assert(width % 4 == 0 && height % 4 == 0 && width <= 32 && height <= 32);
    memset(costs, 0, 7 * sizeof(*costs));
    const uint8x8_t dc_pred = vdup_n_u8(dc);
    const uint8x8_t right   = vdup_n_u8(top[width - 1]);
    const uint8x8_t bottom  = vdup_n_u8(left[height - 1]);
    const uint8x8_t corner  = vdup_n_u8(top[-1]);
    for (int y = 0; y < height; y += 4) {
        const uint8x8_t  left02 = smooth4_repeat_rows(left[y], left[y + 2]);
        const uint8x8_t  left13 = smooth4_repeat_rows(left[y + 1], left[y + 3]);
        const uint8x8_t  wy02   = smooth4_repeat_rows(sm_weight_arrays[height + y], sm_weight_arrays[height + y + 2]);
        const uint8x8_t  wy13 = smooth4_repeat_rows(sm_weight_arrays[height + y + 1], sm_weight_arrays[height + y + 3]);
        const uint16x8_t bottom02 = vmull_u8(smooth4_inverse_weight(wy02), bottom);
        const uint16x8_t bottom13 = vmull_u8(smooth4_inverse_weight(wy13), bottom);
        for (int x = 0; x < width; x += 4) {
            const uint8x8_t  above          = smooth4_repeat4(top + x);
            const uint8x8_t  wx             = smooth4_repeat4(sm_weight_arrays + width + x);
            const uint16x8_t weighted_right = vmull_u8(smooth4_inverse_weight(wx), right);
            const uint16x8_t h02            = vmlal_u8(weighted_right, wx, left02);
            const uint16x8_t h13            = vmlal_u8(weighted_right, wx, left13);
            const uint16x8_t v02            = vmlal_u8(bottom02, wy02, above);
            const uint16x8_t v13            = vmlal_u8(bottom13, wy13, above);
            const uint8x8_t  smooth02       = vrshrn_n_u16(vhaddq_u16(h02, v02), 8);
            const uint8x8_t  smooth13       = vrshrn_n_u16(vhaddq_u16(h13, v13), 8);
            const uint8x8_t  s02            = load_u8x4_strided_x2(src + y * stride + x, 2 * stride);
            const uint8x8_t  s13            = load_u8x4_strided_x2(src + (y + 1) * stride + x, 2 * stride);
            costs[0] += intra_satd_4x4_neon(s02, s13, dc_pred, dc_pred);
            costs[1] += intra_satd_4x4_neon(s02, s13, above, above);
            costs[2] += intra_satd_4x4_neon(s02, s13, left02, left13);
            costs[3] += intra_satd_4x4_neon(s02, s13, smooth02, smooth13);
            costs[4] += intra_satd_4x4_neon(s02, s13, vrshrn_n_u16(v02, 8), vrshrn_n_u16(v13, 8));
            costs[5] += intra_satd_4x4_neon(s02, s13, vrshrn_n_u16(h02, 8), vrshrn_n_u16(h13, 8));
            costs[6] += intra_satd_4x4_neon(
                s02, s13, smooth4_paeth8(above, left02, corner), smooth4_paeth8(above, left13, corner));
        }
    }
}

void svt_aom_intra_axis_satd_8x8_neon(const uint8_t* src, ptrdiff_t stride, const uint8_t* top, const uint8_t* left,
                                      int width, int height, uint8_t dc, bool include_dc, uint32_t costs[3]) {
    assert(width >= 8 && height >= 8 && width % 8 == 0 && height % 8 == 0);
    costs[0] = costs[1] = costs[2] = 0;
    for (int y = 0; y < height; y += 8) {
        const int16x8_t horizontal = intra_axis_hadamard_neon(vreinterpretq_s16_u16(vshll_n_u8(vld1_u8(left + y), 3)));
        for (int x = 0; x < width; x += 8) {
            const int16x8_t vertical = intra_axis_hadamard_neon(vreinterpretq_s16_u16(vshll_n_u8(vld1_u8(top + x), 3)));
            int16x8_t       a[8];
            for (int row = 0; row < 8; row++) {
                a[row] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + (y + row) * stride + x)));
            }
            hadamard_8x8_v_pass_neon(a);
            transpose_elems_inplace_s16_8x8(a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7);
            hadamard_8x8_v_pass_neon(a);
            uint32x4_t total = vdupq_n_u32(0);
            for (int h = 0; h < 8; h++) {
                total = vpadalq_u16(total, vreinterpretq_u16_s16(vabsq_s16(a[h])));
            }
            const uint32_t sum       = vaddvq_u32(total);
            const int      source_dc = vgetq_lane_s16(a[0], 0);
            if (include_dc) {
                costs[0] += sum - source_dc + abs(source_dc - 64 * dc);
            }
            // H prediction affects only a[0], V prediction only lane zero of each vector
            costs[2] += sum - vaddlvq_s16(vabsq_s16(a[0])) + vaddlvq_s16(vabsq_s16(vsubq_s16(a[0], horizontal)));
            const int16x8_t b0 = vzip1q_s16(a[0], a[1]);
            const int16x8_t b1 = vzip1q_s16(a[2], a[3]);
            const int16x8_t b2 = vzip1q_s16(a[4], a[5]);
            const int16x8_t b3 = vzip1q_s16(a[6], a[7]);
            const int16x8_t c0 = vreinterpretq_s16_s32(
                vzip1q_s32(vreinterpretq_s32_s16(b0), vreinterpretq_s32_s16(b1)));
            const int16x8_t c1 = vreinterpretq_s16_s32(
                vzip1q_s32(vreinterpretq_s32_s16(b2), vreinterpretq_s32_s16(b3)));
            const int16x8_t axis = vcombine_s16(vget_low_s16(c0), vget_low_s16(c1));
            costs[1] += sum - vaddlvq_s16(vabsq_s16(axis)) + vaddlvq_s16(vabsq_s16(vsubq_s16(axis, vertical)));
        }
    }
}

uint32_t svt_aom_intra_satd_8x8_neon(const uint8_t* src, ptrdiff_t src_stride, const uint8_t* pred,
                                     ptrdiff_t pred_stride, int width, int height) {
    assert(width >= 8 && height >= 8 && width % 8 == 0 && height % 8 == 0);
    EB_ASSUME(pred != NULL);
    int32x4_t sum = vdupq_n_s32(0);
    for (int y = 0; y < height; y += 8) {
        for (int x = 0; x < width; x += 8) {
            int32x4_t tile;
            hadamard_8x8_neon(
                src + y * src_stride + x, src_stride, pred + y * pred_stride + x, pred_stride, NULL, &tile, NULL);
            sum = vaddq_s32(sum, tile);
        }
    }
    return vaddvq_s32(sum) << 1;
}

void svt_aom_intra_sample_grid_neon(const uint8_t* src, ptrdiff_t stride, uint8_t* dst, int width, int height, int step,
                                    int phase) {
    assert(step > 0 && phase >= 0 && phase < step);
    if (width < 8 || (step != 1 && step != 2 && step != 4 && step != 8)) {
        svt_aom_intra_sample_grid_c(src, stride, dst, width, height, step, phase);
        return;
    }
    for (int y = 0; y < height; y++) {
        const uint8_t* row = src + (y * step + phase) * stride;
        int            x   = 0;
        for (; x + 8 <= width; x += 8) {
            uint8x8_t samples;
            if (step == 1) {
                samples = vld1_u8(row + x);
            } else if (step == 2) {
                const uint8x8x2_t cells = vld2_u8(row + x * 2);
                samples                 = cells.val[phase];
            } else if (step == 4) {
                const uint8x8x4_t cells = vld4_u8(row + x * 4);
                samples                 = cells.val[phase];
            } else {
                const uint8x16x4_t cells = vld4q_u8(row + x * 8);
                const uint8x16_t   v     = cells.val[phase & 3];
                samples                  = phase < 4 ? vuzp1_u8(vget_low_u8(v), vget_high_u8(v))
                                                     : vuzp2_u8(vget_low_u8(v), vget_high_u8(v));
            }
            vst1_u8(dst + y * width + x, samples);
        }
        for (; x < width; x++) {
            dst[y * width + x] = row[x * step + phase];
        }
    }
}

static inline void intra_hog_accumulate_neon(int16x8_t dx, int16x8_t dy, uint16x8_t bins[8]) {
    const uint16x8_t bin       = intra_hog_bin_neon(dx, dy);
    const uint16x8_t magnitude = vreinterpretq_u16_s16(vaddq_s16(vabsq_s16(dx), vabsq_s16(dy)));
    for (int i = 0; i < 8; i++) {
        bins[i] = vaddq_u16(bins[i], vandq_u16(magnitude, vceqq_u16(bin, vdupq_n_u16(i))));
    }
}

void svt_aom_intra_hog_neon(const uint8_t* src, ptrdiff_t stride, int width, int height, uint32_t histogram[8]) {
    assert(width <= 64 && height <= 64);
    if (width < 8 || (width & 7)) {
        svt_aom_intra_hog_c(src, stride, width, height, histogram);
        return;
    }
    uint16x8_t bins[8];
    for (int i = 0; i < 8; i++) {
        bins[i] = vdupq_n_u16(0);
    }
    for (int y = 1; y < height - 1; y += height >= 8 ? height / 8 : 1) {
        int x = 1;
        for (; x + 8 < width; x += 8) {
            const int16x8_t dx = vreinterpretq_s16_u16(
                vsubl_u8(vld1_u8(src + y * stride + x + 1), vld1_u8(src + y * stride + x - 1)));
            const int16x8_t dy = vreinterpretq_s16_u16(
                vsubl_u8(vld1_u8(src + (y + 1) * stride + x), vld1_u8(src + (y - 1) * stride + x)));
            intra_hog_accumulate_neon(dx, dy, bins);
        }
        {
            x = width - 7;
            /* A legal power-of-two row ends in six interior pixels. Load the
             * last eight pixels, shift within registers, and mask wrap lanes. */
            const uint8x8_t row   = vld1_u8(src + y * stride + x - 1);
            const uint8x8_t above = vld1_u8(src + (y - 1) * stride + x - 1);
            const uint8x8_t below = vld1_u8(src + (y + 1) * stride + x - 1);
            int16x8_t       dx    = vreinterpretq_s16_u16(vsubl_u8(vext_u8(row, row, 2), row));
            int16x8_t       dy    = vreinterpretq_s16_u16(vsubl_u8(vext_u8(below, below, 1), vext_u8(above, above, 1)));
            dx                    = vsetq_lane_s16(0, vsetq_lane_s16(0, dx, 6), 7);
            dy                    = vsetq_lane_s16(0, vsetq_lane_s16(0, dy, 6), 7);
            intra_hog_accumulate_neon(dx, dy, bins);
        }
    }
    /* Even non-power-of-two test sizes accumulate at most 104 vectors, each
     * lane at most 510. Widen only for the final horizontal reduction. */
    for (int i = 0; i < 8; i++) {
        histogram[i] = vaddlvq_u16(bins[i]);
    }
}

typedef struct IntraGradientsNeon {
    int32x4_t xx, xy, yy;
} IntraGradientsNeon;

static inline void intra_accumulate_tensor_neon(IntraGradientsNeon* tensor, int16x8_t dx, int16x8_t dy) {
    tensor->xx = vmlal_s16(tensor->xx, vget_low_s16(dx), vget_low_s16(dx));
    tensor->xx = vmlal_high_s16(tensor->xx, dx, dx);
    tensor->xy = vmlal_s16(tensor->xy, vget_low_s16(dx), vget_low_s16(dy));
    tensor->xy = vmlal_high_s16(tensor->xy, dx, dy);
    tensor->yy = vmlal_s16(tensor->yy, vget_low_s16(dy), vget_low_s16(dy));
    tensor->yy = vmlal_high_s16(tensor->yy, dy, dy);
}

static AOM_FORCE_INLINE void intra_sobel_accumulate_neon(uint8x16_t top, uint8x16_t mid, uint8x16_t bottom, int tail,
                                                         uint16x8_t bins[8], IntraGradientsNeon* tensor) {
    const uint8x8_t t0 = vget_low_u8(top), t1 = vget_low_u8(vextq_u8(top, top, 1));
    const uint8x8_t t2 = vget_low_u8(vextq_u8(top, top, 2));
    const uint8x8_t m0 = vget_low_u8(mid), m2 = vget_low_u8(vextq_u8(mid, mid, 2));
    const uint8x8_t b0 = vget_low_u8(bottom), b1 = vget_low_u8(vextq_u8(bottom, bottom, 1));
    const uint8x8_t b2    = vget_low_u8(vextq_u8(bottom, bottom, 2));
    const int16x8_t diag0 = vreinterpretq_s16_u16(vsubl_u8(b2, t0));
    const int16x8_t diag1 = vreinterpretq_s16_u16(vsubl_u8(t2, b0));
    int16x8_t       dx    = vaddq_s16(diag0, diag1);
    int16x8_t       dy    = vsubq_s16(diag0, diag1);
    dx = intra_sobel_normalize_neon(vaddq_s16(dx, vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(m2, m0)), 1)));
    dy = intra_sobel_normalize_neon(vaddq_s16(dy, vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(b1, t1)), 1)));
    if (tail) {
        dx = vsetq_lane_s16(0, vsetq_lane_s16(0, dx, 6), 7);
        dy = vsetq_lane_s16(0, vsetq_lane_s16(0, dy, 6), 7);
    }
    intra_accumulate_tensor_neon(tensor, dx, dy);
    intra_hog_accumulate_neon(dx, dy, bins);
}

void svt_aom_intra_sobel_gradients_neon(const uint8_t* src, ptrdiff_t stride, int width, int height,
                                        IntraGradients* gradients, uint32_t histogram[8]) {
    assert(width <= 64 && height <= 64);
    if (width < 8 || (width & 7)) {
        svt_aom_intra_sobel_gradients_c(src, stride, width, height, gradients, histogram);
        return;
    }
    IntraGradientsNeon tensor = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    uint16x8_t         bins[8];
    for (int i = 0; i < 8; i++) {
        bins[i] = vdupq_n_u16(0);
    }
    for (int y = 1; y < height - 1; y += height >= 8 ? height / 8 : 1) {
        int x = 1;
        for (; x + 8 < width; x += 8) {
            /* Legal widths leave a six-pixel tail: each 16-byte load here
             * stays within its row while supplying the overlapping taps. */
            intra_sobel_accumulate_neon(vld1q_u8(src + (y - 1) * stride + x - 1),
                                        vld1q_u8(src + y * stride + x - 1),
                                        vld1q_u8(src + (y + 1) * stride + x - 1),
                                        0,
                                        bins,
                                        &tensor);
        }
        const uint8x8_t t = vld1_u8(src + (y - 1) * stride + width - 8);
        const uint8x8_t m = vld1_u8(src + y * stride + width - 8);
        const uint8x8_t b = vld1_u8(src + (y + 1) * stride + width - 8);
        intra_sobel_accumulate_neon(vcombine_u8(t, t), vcombine_u8(m, m), vcombine_u8(b, b), 1, bins, &tensor);
    }
    for (int i = 0; i < 8; i++) {
        histogram[i] = vaddlvq_u16(bins[i]);
    }

    gradients->xx = vaddvq_s32(tensor.xx);
    gradients->xy = vaddvq_s32(tensor.xy);
    gradients->yy = vaddvq_s32(tensor.yy);
}

void svt_aom_intra_gradients_neon(const uint8_t* src, ptrdiff_t stride, int width, int height,
                                  IntraGradients* gradients) {
    IntraGradientsNeon tensor = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    *gradients                = (IntraGradients){0};
    for (int y = 0; y < height - 1; y += height >= 8 ? height / 8 : 1) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            const uint8x8_t center = vld1_u8(src + y * stride + x);
            const uint8x8_t right  = x + 8 == width ? vext_u8(center, center, 1) : vld1_u8(src + y * stride + x + 1);
            int16x8_t       dx     = vreinterpretq_s16_u16(vsubl_u8(right, center));
            int16x8_t       dy     = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(src + (y + 1) * stride + x), center));
            if (x + 8 == width) {
                dx = vsetq_lane_s16(0, dx, 7);
                dy = vsetq_lane_s16(0, dy, 7);
            }
            intra_accumulate_tensor_neon(&tensor, dx, dy);
        }
        for (; x < width - 1; x++) {
            const int dx = src[y * stride + x + 1] - src[y * stride + x];
            const int dy = src[(y + 1) * stride + x] - src[y * stride + x];
            gradients->xx += dx * dx;
            gradients->xy += dx * dy;
            gradients->yy += dy * dy;
        }
    }
    gradients->xx += vaddvq_s32(tensor.xx);
    gradients->xy += vaddvq_s32(tensor.xy);
    gradients->yy += vaddvq_s32(tensor.yy);
}

void svt_aom_intra_prune_gradients_neon(const uint8_t* src, ptrdiff_t stride, int width, int height,
                                        IntraGradients* gradients) {
    assert(width >= 8 && height >= 8);
    IntraGradientsNeon tensor = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    for (int sample = 0; sample < 4; sample++) {
        const int       sy     = ((2 * sample + 1) * height) >> 3;
        const int       y      = sy < height - 2 ? sy : height - 2;
        const int       x      = sample & 1 ? width - 8 : 0;
        const uint8_t*  row    = src + y * stride + x;
        const uint8x8_t center = vld1_u8(row);
        int16x8_t       dx     = vreinterpretq_s16_u16(vsubl_u8(vext_u8(center, center, 1), center));
        int16x8_t       dy     = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row + stride), center));
        dx                     = vsetq_lane_s16(0, dx, 7);
        dy                     = vsetq_lane_s16(0, dy, 7);
        intra_accumulate_tensor_neon(&tensor, dx, dy);
    }
    gradients->xx = vaddvq_s32(tensor.xx);
    gradients->xy = vaddvq_s32(tensor.xy);
    gradients->yy = vaddvq_s32(tensor.yy);
}

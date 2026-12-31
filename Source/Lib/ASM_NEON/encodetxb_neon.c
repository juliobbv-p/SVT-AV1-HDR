/*
 * Copyright (c) 2024, Alliance for Open Media. All rights reserved
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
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
#include "cabac_context_model.h"
#include "common_utils.h"
#include "coefficients.h"
#include "full_loop.h"
#include "mem_neon.h"
#include "motion_estimation.h" //svt_aom_downsample_2d_c()

static inline int16x8_t load_coeffs_8(const TranLow* q) {
    return vqmovn_high_s32(vqmovn_s32(vld1q_s32(q)), vld1q_s32(q + 4));
}

static inline uint8x16_t load_abs_16(const TranLow* q) {
    // Saturate abs(-128) to 127 as well.
    const int8x16_t x = vqmovn_high_s16(vqmovn_s16(load_coeffs_8(q)), load_coeffs_8(q + 8));
    return vreinterpretq_u8_s8(vqabsq_s8(x));
}

void svt_av1_txb_init_levels_neon(const TranLow* const coeff, const int32_t width, const int32_t height,
                                  uint8_t* const levels) {
    assert(height > 0 && !(height & 3));
    assert(width == 4 || width == 8 || width == 16 || width == 32);
    const int stride = width + TX_PAD_HOR;
    if (width == 4) {
        for (int r = 0; r < height; r += 4) {
            const uint32x4_t x = vreinterpretq_u32_u8(load_abs_16(coeff + 4 * r));
            vst1q_u8(levels + r * stride, vreinterpretq_u8_u32(vzip1q_u32(x, vdupq_n_u32(0))));
            vst1q_u8(levels + r * stride + 16, vreinterpretq_u8_u32(vzip2q_u32(x, vdupq_n_u32(0))));
        }
    } else if (width == 8) {
        for (int r = 0; r < height; r += 2) {
            const uint8x16_t x = load_abs_16(coeff + 8 * r);
            uint8_t*         p = levels + r * stride;
            vst1_u8(p, vget_low_u8(x));
            memset(p + 8, 0, TX_PAD_HOR);
            vst1_u8(p + stride, vget_high_u8(x));
            memset(p + stride + 8, 0, TX_PAD_HOR);
        }
    } else {
        for (int r = 0; r < height; r++) {
            uint8_t* p = levels + r * stride;
            vst1q_u8(p, load_abs_16(coeff + r * width));
            if (width == 32) {
                vst1q_u8(p + 16, load_abs_16(coeff + r * width + 16));
            }
            memset(p + width, 0, TX_PAD_HOR);
        }
    }
}

// Load 16 coefficients at a time. For 4x4, skip the padding by taking the even 32-bit lanes.
static AOM_FORCE_INLINE uint8x16_t load_levels(const uint8_t* src, int width) {
    if (width == 4) {
        const uint32x4_t a = vreinterpretq_u32_u8(vld1q_u8(src));
        const uint32x4_t b = vreinterpretq_u32_u8(vld1q_u8(src + 16));
        return vreinterpretq_u8_u32(vuzp1q_u32(a, b));
    }
    if (width == 8) {
        return vcombine_u8(vld1_u8(src), vld1_u8(src + 8 + TX_PAD_HOR));
    }
    return vld1q_u8(src);
}

static AOM_FORCE_INLINE uint8x16_t nz_contexts(const uint8_t* src, int width, TxClass tx_class, uint8x16_t bias) {
    // All classes use the right and bottom neighbors. The other three depend on the transform class.
    const int        stride = width + TX_PAD_HOR;
    const int        off0   = tx_class == TX_CLASS_VERT ? 2 * stride : 2;
    const int        off1   = tx_class == TX_CLASS_2D ? stride + 1 : tx_class == TX_CLASS_VERT ? 3 * stride : 3;
    const int        off2   = tx_class == TX_CLASS_2D ? 2 * stride : tx_class == TX_CLASS_VERT ? 4 * stride : 4;
    const uint8x16_t lim    = vdupq_n_u8(3);
    const uint8x16_t a      = vminq_u8(load_levels(src + 1, width), lim);
    const uint8x16_t b      = vminq_u8(load_levels(src + stride, width), lim);
    const uint8x16_t c      = vminq_u8(load_levels(src + off0, width), lim);
    const uint8x16_t d      = vminq_u8(load_levels(src + off1, width), lim);
    const uint8x16_t e      = vminq_u8(load_levels(src + off2, width), lim);
    const uint8x16_t sum    = vrhaddq_u8(vaddq_u8(a, c), vaddq_u8(vaddq_u8(b, d), e));
    return vaddq_u8(bias, vminq_u8(sum, vdupq_n_u8(4)));
}

static AOM_FORCE_INLINE uint8x16_t nz_1d_offset(int width, int row, int col, TxClass tx_class) {
    const uint8x16_t lane = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    uint8x16_t       index;
    if (tx_class == TX_CLASS_HORIZ) {
        index = vaddq_u8(vdupq_n_u8(col), vandq_u8(lane, vdupq_n_u8(width - 1)));
    } else {
        const uint8x16_t y = width == 4 ? vshrq_n_u8(lane, 2) : width == 8 ? vshrq_n_u8(lane, 3) : vdupq_n_u8(0);
        index              = vaddq_u8(vdupq_n_u8(row), y);
    }
    return vmlaq_u8(vdupq_n_u8(NZ_MAP_CTX_0), vminq_u8(index, vdupq_n_u8(2)), vdupq_n_u8(5));
}

static AOM_FORCE_INLINE void nz_rows(const uint8_t* levels, int width, int rows, int diag, TxSize tx_size,
                                     TxClass tx_class, int8_t* out) {
    const int     step    = width >= 16 ? 1 : 16 / width;
    const int     stride  = width + TX_PAD_HOR;
    const int8_t* offsets = eb_av1_nz_map_ctx_offset[tx_size];
    for (int r = 0; r < rows; r += step) {
        for (int c = 0; c < width; c += 16) {
            if (width == 32 && c && c + r > diag) {
                break;
            }
            const int        p    = r * width + c;
            const uint8x16_t bias = tx_class == TX_CLASS_2D ? vreinterpretq_u8_s8(vld1q_s8(offsets + p))
                                                            : nz_1d_offset(width, r, c, tx_class);
            vst1q_s8(out + p, vreinterpretq_s8_u8(nz_contexts(levels + r * stride + c, width, tx_class, bias)));
        }
    }
    if (tx_class == TX_CLASS_2D) {
        out[0] = 0;
    }
}

static AOM_FORCE_INLINE void nz_map(const uint8_t* levels, int width, int rows, int diag, TxSize tx_size,
                                    TxClass tx_class, int8_t* out) {
    if (width == 4) {
        nz_rows(levels, 4, rows, diag, tx_size, tx_class, out);
    } else if (width == 8) {
        nz_rows(levels, 8, rows, diag, tx_size, tx_class, out);
    } else if (width == 16) {
        nz_rows(levels, 16, rows, diag, tx_size, tx_class, out);
    } else {
        nz_rows(levels, 32, rows, diag, tx_size, tx_class, out);
    }
}

void svt_av1_get_nz_map_contexts_neon(const uint8_t* const levels, const int16_t* const scan, const uint16_t eob,
                                      TxSize tx_size, const TxClass tx_class, int8_t* const coeff_contexts) {
    if (eob == 1) {
        coeff_contexts[0] = 0;
        return;
    }
    const int width  = AOMMIN(tx_size_wide[tx_size], 32);
    const int height = AOMMIN(tx_size_high[tx_size], 32);
    const int bwl    = AOMMIN(tx_size_wide_log2[tx_size], 5);
    const int pos    = scan[eob - 1];
    if (tx_class == TX_CLASS_2D) {
        const int diag = (pos >> bwl) + (pos & (width - 1));
        nz_map(levels, width, AOMMIN(height, diag + 1), diag, tx_size, TX_CLASS_2D, coeff_contexts);
    } else if (tx_class == TX_CLASS_HORIZ) {
        nz_map(levels, width, height, 2 * MAX_TX_SIZE, tx_size, TX_CLASS_HORIZ, coeff_contexts);
    } else {
        nz_map(levels, width, height, 2 * MAX_TX_SIZE, tx_size, TX_CLASS_VERT, coeff_contexts);
    }
    coeff_contexts[pos] = get_lower_levels_ctx_eob(bwl, height, eob - 1);
}

void svt_av1_get_nz_map_contexts_2d_rows_neon(const uint8_t* const levels, const TxSize tx_size, const int32_t rows,
                                              int8_t* const coeff_contexts) {
    assert(rows > 0 && rows <= get_txb_high(tx_size));
    nz_map(levels, AOMMIN(tx_size_wide[tx_size], 32), rows, 2 * MAX_TX_SIZE, tx_size, TX_CLASS_2D, coeff_contexts);
}

// Return a 4-bit mask per coefficient needing a base range cost.
static AOM_FORCE_INLINE uint64_t cost_base_16(const int16_t* iscan, uint8x16_t ctx, uint8x16_t lv,
                                              const uint8x16x4_t tbl[4], uint16x8_t last, uint16x8_t acc[2]) {
    // Subtracting 1 excludes DC by wrapping its index to 65535.
    const uint16x8_t in0 = vcltq_u16(vsubq_u16(vld1q_u16((const uint16_t*)iscan), vdupq_n_u16(1)), last);
    const uint16x8_t in1 = vcltq_u16(vsubq_u16(vld1q_u16((const uint16_t*)iscan + 8), vdupq_n_u16(1)), last);
    const uint8x16_t in  = vuzp1q_u8(vreinterpretq_u8_u16(in0), vreinterpretq_u8_u16(in1));

    // Index the cost by context and min(level, 3). Inactive indices miss both lookups.
    const uint8x16_t idx  = vornq_u8(vsliq_n_u8(ctx, vminq_u8(lv, vdupq_n_u8(3)), 5), in);
    const uint8x16_t idx2 = vsubq_u8(idx, vdupq_n_u8(64));
    const uint8x16_t lo   = vqtbx4q_u8(vqtbl4q_u8(tbl[0], idx), tbl[1], idx2);
    const uint8x16_t hi   = vqtbx4q_u8(vqtbl4q_u8(tbl[2], idx), tbl[3], idx2);

    acc[0] = vpadalq_u8(acc[0], lo);
    acc[1] = vpadalq_u8(acc[1], hi);

    const uint8x16_t big = vandq_u8(vcgtq_u8(lv, vdupq_n_u8(NUM_BASE_LEVELS)), in);
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(big), 4)), 0);
}

// Zero the vacated columns at each row boundary.
static AOM_FORCE_INLINE uint8x16_t right_levels(uint8x16_t v, uint8x16_t next, int width, int distance) {
    if (width >= 16) {
        return distance == 1 ? vextq_u8(v, next, 1) : vextq_u8(v, next, 2);
    }
    const uint8x16_t lane  = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const uint8x16_t col   = vandq_u8(lane, vdupq_n_u8(width - 1));
    const uint8x16_t valid = vcltq_u8(col, vdupq_n_u8(width - distance));
    const uint8x16_t idx   = vornq_u8(vaddq_u8(lane, vdupq_n_u8(distance)), valid);
    return vqtbl1q_u8(v, idx);
}

static inline uint8x16_t load_right_edge(const TranLow* q) {
    const int16x4_t v = vqmovn_s32(vld1q_s32(q));
    return vreinterpretq_u8_s8(vqabsq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(v, v)), vdup_n_s8(0))));
}

static AOM_FORCE_INLINE int raster_cost(const int16_t* iscan, const int8_t* offsets, const TranLow* qcoeff, int width,
                                        int height, int diag, const uint8x16x4_t tbl[4], uint16x8_t last,
                                        uint16x8_t acc[2], uint16_t* big_start, uint64_t* big_mask) {
    int              n    = 0;
    const int        step = width >= 16 ? 1 : 16 / width;
    const uint8x16_t zero = vdupq_n_u8(0), lim = vdupq_n_u8(3);
    for (int col = 0; col < width && col <= diag; col += 16) {
        const int  end  = AOMMIN(height, (diag + step - col) & ~(step - 1));
        uint8x16_t prev = zero, prev2 = zero, prev_right = zero;
        // Only columns 16 and 17 can contribute across the vector boundary.
        const bool cross = width == 32 && col == 0 && diag >= 14;
        // Include the two context rows below the last coded diagonal even for a shortened scan.
        if (end < height) {
            const TranLow* v = qcoeff + end * width + col;
            prev             = vminq_u8(load_abs_16(v), lim);
            if (step == 1) {
                const uint8x16_t tail = cross ? vminq_u8(load_right_edge(v + 16), lim) : zero;
                prev_right            = right_levels(prev, tail, width, 1);
                if (end + 1 < height) {
                    prev2 = vminq_u8(load_abs_16(v + width), lim);
                }
            }
        }
        // Clip levels at 3 before computing the five-neighbor sum.
        for (int r = end - step; r >= 0; r -= step) {
            const int        p      = r * width + col;
            const uint8x16_t lv     = load_abs_16(qcoeff + p);
            const uint8x16_t here   = vminq_u8(lv, lim);
            const uint8x16_t next   = cross ? vminq_u8(load_right_edge(qcoeff + p + 16), lim) : zero;
            const uint8x16_t right  = right_levels(here, next, width, 1);
            const uint8x16_t right2 = right_levels(here, next, width, 2);
            const uint8x16_t below = width == 4 ? vextq_u8(here, prev, 4) : width == 8 ? vextq_u8(here, prev, 8) : prev;
            const uint8x16_t below2      = width == 4 ? vextq_u8(here, prev, 8) : width == 8 ? prev : prev2;
            const uint8x16_t below_right = width < 16 ? right_levels(below, zero, width, 1) : prev_right;
            const uint8x16_t raw  = vrhaddq_u8(vaddq_u8(right, right2), vaddq_u8(vaddq_u8(below, below_right), below2));
            const uint8x16_t bias = vreinterpretq_u8_s8(vld1q_s8(offsets + p));
            const uint8x16_t ctx  = vaddq_u8(bias, vminq_u8(raw, vdupq_n_u8(4)));
            const uint64_t   big  = cost_base_16(iscan + p, ctx, lv, tbl, last, acc);
            big_start[n]          = (uint16_t)p;
            big_mask[n]           = big;
            n += big != 0;
            prev2      = prev;
            prev       = here;
            prev_right = right;
        }
    }
    return n;
}

// At most 64 groups contribute 2 * 255 each to a 16-bit lane.
int svt_av1_cost_coeffs_base_2d_neon(const int16_t* iscan, const int8_t* offsets, const TranLow* qcoeff,
                                     const uint8_t* ac_cost_2d_bytes, int bwl, int height, int diag, int ac_end,
                                     int32_t* cost, uint16_t* big_start, uint64_t* big_mask) {
    const uint8x16x4_t tbl[4] = {vld1q_u8_x4(ac_cost_2d_bytes),
                                 vld1q_u8_x4(ac_cost_2d_bytes + 64),
                                 vld1q_u8_x4(ac_cost_2d_bytes + 128),
                                 vld1q_u8_x4(ac_cost_2d_bytes + 192)};
    const uint16x8_t   last   = vdupq_n_u16((uint16_t)ac_end);
    uint16x8_t         acc[2] = {vdupq_n_u16(0), vdupq_n_u16(0)};
    int                n;
    switch (bwl) {
    case 2:
        n = raster_cost(iscan, offsets, qcoeff, 4, height, diag, tbl, last, acc, big_start, big_mask);
        break;
    case 3:
        n = raster_cost(iscan, offsets, qcoeff, 8, height, diag, tbl, last, acc, big_start, big_mask);
        break;
    case 4:
        n = raster_cost(iscan, offsets, qcoeff, 16, height, diag, tbl, last, acc, big_start, big_mask);
        break;
    case 5:
        n = raster_cost(iscan, offsets, qcoeff, 32, height, diag, tbl, last, acc, big_start, big_mask);
        break;
    default:
        assert(false);
        return 0;
    }
    *cost = (int32_t)(vaddlvq_u16(acc[0]) + ((uint32_t)vaddlvq_u16(acc[1]) << 8));
    return n;
}

static inline uint8x8_t compute_sum(uint8x16_t in, uint8x16_t prev_in) {
    uint16x8_t sum = vpaddlq_u8(in);
    sum            = vpadalq_u8(sum, prev_in);

    return vqrshrn_n_u16(sum, 2);
}

void svt_aom_downsample_2d_neon(uint8_t* input_samples, // input parameter, input samples Ptr
                                uint32_t input_stride, // input parameter, input stride
                                uint32_t input_area_width, // input parameter, input area width
                                uint32_t input_area_height, // input parameter, input area height
                                uint8_t* decim_samples, // output parameter, decimated samples Ptr
                                uint32_t decim_stride, // input parameter, output stride
                                uint32_t decim_step) // input parameter, decimation amount in pixels
{
    uint32_t input_stripe_stride = input_stride * decim_step;
    uint8_t* in_ptr              = input_samples;
    uint8_t* out_ptr             = decim_samples;
    uint32_t width_align16       = input_area_width - (input_area_width % 16);

    if (decim_step == 2) {
        in_ptr += input_stride;
        for (uint32_t vert_idx = 1; vert_idx < input_area_height; vert_idx += 2) {
            uint8_t* prev_in_line           = in_ptr - input_stride;
            uint32_t decim_horizontal_index = 0;

            for (uint32_t horiz_idx = 1; horiz_idx < width_align16; horiz_idx += 16) {
                uint8x16_t prev_in  = vld1q_u8(prev_in_line + horiz_idx - 1);
                uint8x16_t in       = vld1q_u8(in_ptr + horiz_idx - 1);
                uint8x8_t  sum_epu8 = compute_sum(in, prev_in);
                vst1_u8(out_ptr + decim_horizontal_index, sum_epu8);
                decim_horizontal_index += 8;
            }

            // complement when input_area_width is not multiple of 16
            if (width_align16 < input_area_width) {
                DECLARE_ALIGNED(16, uint8_t, tmp_buf[8]);
                uint8x16_t prev_in  = vld1q_u8(prev_in_line + width_align16);
                uint8x16_t in       = vld1q_u8(in_ptr + width_align16);
                uint8x8_t  sum_epu8 = compute_sum(in, prev_in);
                int        count    = (input_area_width - width_align16) >> 1;
                vst1_u8(tmp_buf, sum_epu8);
                memcpy(out_ptr + decim_horizontal_index, tmp_buf, count * sizeof(uint8_t));
            }

            in_ptr += input_stripe_stride;
            out_ptr += decim_stride;
        }
    } else if (decim_step == 4) {
        in_ptr += 2 * input_stride;
        for (uint32_t vertical_index = 2; vertical_index < input_area_height; vertical_index += 4) {
            uint8_t* prev_in_line           = in_ptr - input_stride;
            uint32_t decim_horizontal_index = 0;

            for (uint32_t horiz_idx = 2; horiz_idx < width_align16; horiz_idx += 16) {
                uint8x16_t prev_in  = vld1q_u8(prev_in_line + horiz_idx - 1);
                uint8x16_t in       = vld1q_u8(in_ptr + horiz_idx - 1);
                uint8x8_t  sum_epu8 = compute_sum(in, prev_in);
                sum_epu8            = vuzp1_u8(sum_epu8, sum_epu8);
                store_u8_4x1(out_ptr + decim_horizontal_index, sum_epu8);
                decim_horizontal_index += 4;
            }

            // complement when input_area_width is not multiple of 16
            if (width_align16 < input_area_width) {
                uint8x16_t prev_in  = vld1q_u8(prev_in_line + width_align16 + 1);
                uint8x16_t in       = vld1q_u8(in_ptr + width_align16 + 1);
                uint8x8_t  sum_epu8 = compute_sum(in, prev_in);
                sum_epu8            = vuzp1_u8(sum_epu8, sum_epu8);
                int      count      = (input_area_width - width_align16) >> 2;
                uint32_t tmp        = vget_lane_u32(vreinterpret_u32_u8(sum_epu8), 0);
                memcpy(out_ptr + decim_horizontal_index, &tmp, count * sizeof(uint8_t));
            }

            in_ptr += input_stripe_stride;
            out_ptr += decim_stride;
        }
    } else {
        // fallback for other decimation step values
        svt_aom_downsample_2d_c(
            input_samples, input_stride, input_area_width, input_area_height, decim_samples, decim_stride, decim_step);
    }
}

void svt_copy_mi_map_grid_neon(MbModeInfo** mi_grid_ptr, uint32_t mi_stride, uint8_t num_rows, uint8_t num_cols) {
    MbModeInfo* target = mi_grid_ptr[0];
    if (num_cols == 1) {
        for (uint8_t mi_y = 0; mi_y < num_rows; mi_y++) {
            const int32_t mi_idx = 0 + mi_y * mi_stride;
            // width is 1 block (corresponds to block width 4)
            mi_grid_ptr[mi_idx] = target;
        }
    } else if (num_cols == 2) {
        const uint64x2_t target_sse = vdupq_n_u64((uint64_t)target);
        for (uint8_t mi_y = 0; mi_y < num_rows; mi_y++) {
            const int32_t mi_idx = 0 + mi_y * mi_stride;
            // width is 2 blocks, so can copy 2 at once (corresponds to block width 8)
            vst1q_u64((uint64_t*)&mi_grid_ptr[mi_idx], target_sse);
        }
    } else {
        const uint64x2_t target_avx = vdupq_n_u64((uint64_t)target);
        for (uint8_t mi_y = 0; mi_y < num_rows; mi_y++) {
            for (uint8_t mi_x = 0; mi_x < num_cols; mi_x += 4) {
                const int32_t mi_idx = mi_x + mi_y * mi_stride;
                // width is >=4 blocks, so can copy 4 at once; (corresponds to block width >=16).
                // All blocks >= 16 have widths that are divisible by 16, so it is ok to copy 4 blocks at once
                vst1q_u64((uint64_t*)&mi_grid_ptr[mi_idx + 0], target_avx);
                vst1q_u64((uint64_t*)&mi_grid_ptr[mi_idx + 2], target_avx);
            }
        }
    }
}

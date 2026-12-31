/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved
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
#include "mem_neon.h"
#include "me_context.h"
#include "sad_neon_dotprod.h"
#include "sum_neon.h"

void svt_ext_sad_calculation_8x8_16x16_neon_dotprod(uint8_t* src, uint32_t src_stride, uint8_t* ref,
                                                    uint32_t ref_stride, uint32_t* p_best_sad_8x8,
                                                    uint32_t* p_best_sad_16x16, uint32_t* p_best_mv8x8,
                                                    uint32_t* p_best_mv16x16, uint32_t mv, uint32_t* p_sad16x16,
                                                    uint32_t* p_sad8x8, bool sub_sad) {
    uint32_t   sad16x16;
    uint32x4_t sad;
    uint32x4_t best_sad_vec = vld1q_u32(p_best_sad_8x8);
    uint32x4_t best_mv_vec  = vld1q_u32(p_best_mv8x8);
    uint32x4_t mv_vec       = vdupq_n_u32(mv);

    if (sub_sad) {
        uint32x4_t sad01 = sad_8x4_dual_neon(
            src + 0 * src_stride, 2 * src_stride, ref + 0 * ref_stride, 2 * ref_stride, 2);
        uint32x4_t sad23 = sad_8x4_dual_neon(
            src + 8 * src_stride, 2 * src_stride, ref + 8 * ref_stride, 2 * ref_stride, 2);

        sad = vpaddq_u32(sad01, sad23);
    } else {
        uint32x4_t sad01 = sad_8x8_dual_neon(src + 0 * src_stride, src_stride, ref + 0 * ref_stride, ref_stride, 1);
        uint32x4_t sad23 = sad_8x8_dual_neon(src + 8 * src_stride, src_stride, ref + 8 * ref_stride, ref_stride, 1);

        sad = vpaddq_u32(sad01, sad23);
    }

    uint32x4_t cmp = vcltq_u32(sad, best_sad_vec);
    best_sad_vec   = vbslq_u32(cmp, sad, best_sad_vec);
    best_mv_vec    = vbslq_u32(cmp, mv_vec, best_mv_vec);

    sad16x16 = vaddvq_u32(sad);
    if (sad16x16 < p_best_sad_16x16[0]) {
        p_best_sad_16x16[0] = sad16x16;
        p_best_mv16x16[0]   = mv;
    }

    *p_sad16x16 = sad16x16;
    vst1q_u32(p_sad8x8, sad);
    vst1q_u32(p_best_sad_8x8, best_sad_vec);
    vst1q_u32(p_best_mv8x8, best_mv_vec);
}

// Bound the absolute difference over the full search area for each 16x16 block.
// Accumulate 1, 2, 4 or 8 rows before the dot product so each byte stays below 256.
static void get_sad_rows_per_chunk(const uint8_t* src, uint32_t src_stride, const uint8_t* ref, uint32_t ref_stride,
                                   uint32_t area_w, uint32_t area_h, uint8_t rows_per_chunk[16]) {
    const uint32_t reg_w = area_w + 15, reg_h = area_h + 15;
    for (int by = 0; by < 4; by++) {
        for (int bx = 0; bx < 4; bx++) {
            const uint8_t* s    = src + 16 * by * src_stride + 16 * bx;
            const uint8_t* r    = ref + 16 * by * ref_stride + 16 * bx;
            uint8x16_t     smin = vdupq_n_u8(255), smax = vdupq_n_u8(0);
            for (int y = 0; y < 16; y++) {
                const uint8x16_t v = vld1q_u8(s + y * src_stride);
                smin               = vminq_u8(smin, v);
                smax               = vmaxq_u8(smax, v);
            }
            uint8x16_t rmin0 = vdupq_n_u8(255), rmax0 = vdupq_n_u8(0), rmin1 = rmin0, rmax1 = rmax0;
            for (uint32_t y = 0; y < reg_h; y++) {
                const uint8_t* p = r + y * ref_stride;
                uint32_t       x = 0;
                for (; x + 16 <= reg_w; x += 16) {
                    const uint8x16_t v = vld1q_u8(p + x);
                    rmin0              = vminq_u8(rmin0, v);
                    rmax0              = vmaxq_u8(rmax0, v);
                }
                // Overlap the last load with the previous vector.
                const uint8x16_t v = vld1q_u8(p + reg_w - 16);
                rmin1              = vminq_u8(rmin1, v);
                rmax1              = vmaxq_u8(rmax1, v);
            }
            const int s_lo = vminvq_u8(smin), s_hi = vmaxvq_u8(smax);
            const int r_lo = vminvq_u8(vminq_u8(rmin0, rmin1)), r_hi = vmaxvq_u8(vmaxq_u8(rmax0, rmax1));
            const int d                 = AOMMAX(s_hi - r_lo, r_hi - s_lo);
            rows_per_chunk[4 * by + bx] = d <= 31 ? 8 : d <= 63 ? 4 : d <= 127 ? 2 : 1;
        }
    }
}

// Rank up to 64 positions by (SAD << 7) + 2 * index. Both halves of an 8x8 block
// start at index. Subtract 6 * index when combining four blocks to retain one tie breaker.
enum { SAD_GROUPS = 8, SAD_SHIFT = 7 };

static const uint16_t first_adjust[8] = {0, 6, 12, 18, 24, 30, 36, 42};

static AOM_FORCE_INLINE void eight_sad_chunked_neon_dotprod(const uint8_t* src, uint32_t src_stride, const uint8_t* ref,
                                                            uint32_t ref_stride, const int rows, const int chunk,
                                                            int index, uint32x4_t key[8]) {
    const uint8x16_t weight = vdupq_n_u8(1 << SAD_SHIFT);

    uint32x4_t half[2][8];
    for (int h = 0; h < 2; h++) {
        for (int k = 0; k < 8; k++) {
            half[h][k] = vdupq_n_u32(index + k);
        }
        for (int r = 0; r < rows; r += chunk) {
            uint8x16_t acc[8];

            const uint8x16_t s0 = vld1q_u8(src);
            for (int k = 0; k < 8; k++) {
                acc[k] = vabdq_u8(s0, vld1q_u8(ref + k));
            }
            src += src_stride;
            ref += ref_stride;
            for (int c = 1; c < chunk; c++) {
                const uint8x16_t s = vld1q_u8(src);
                for (int k = 0; k < 8; k++) {
                    acc[k] = vabaq_u8(acc[k], s, vld1q_u8(ref + k));
                }
                src += src_stride;
                ref += ref_stride;
            }
            for (int k = 0; k < 8; k++) {
                half[h][k] = vdotq_u32(half[h][k], acc[k], weight);
            }
        }
    }
    for (int k = 0; k < 8; k++) {
        key[k] = vpaddq_u32(half[0][k], half[1][k]);
    }
}

typedef struct {
    uint32_t *sad8, *sad16;
    uint32_t *mv8, *mv16;
} SadBest;

typedef struct {
    // The upper bits of the index select the row. Move them to the high half of the packed MV.
    uint32_t row_mask, row_scale;
    uint32_t ref_offsets[SAD_GROUPS];
} SadBatch;

static inline void update_best(uint32_t key, bool sub_sad, uint32_t mv, const SadBatch* batch, uint32_t* sad,
                               uint32_t* best_mv) {
    const uint32_t cost = (key >> SAD_SHIFT) << sub_sad;
    if (cost < *sad) {
        *sad                 = cost;
        const uint32_t index = (key >> 1) & 63;
        const uint32_t row   = (index & batch->row_mask) * batch->row_scale;
        // Add the components separately so that crossing x = 0 cannot change y.
        *best_mv = ((mv & 0xffff0000) + row) | ((mv + (index & ~batch->row_mask)) & 0xffff);
    }
}

static AOM_FORCE_INLINE void search_16x16(const uint8_t* src, uint32_t src_stride, const uint8_t* ref,
                                          uint32_t ref_stride, uint32_t mv, int pos, SadBest best, int groups,
                                          bool sub_sad, int chunk, uint32_t sums[][8], bool accumulate,
                                          const SadBatch* batch) {
    const int  mult   = sub_sad ? 2 : 1;
    uint32x4_t best8  = vdupq_n_u32(UINT32_MAX);
    uint32x4_t best16 = vdupq_n_u32(UINT32_MAX);
    uint16x8_t adjust = vld1q_u16(first_adjust);
    for (int g = 0; g < groups; g++) {
        uint32x4_t key[8];
        eight_sad_chunked_neon_dotprod(
            src, mult * src_stride, ref + batch->ref_offsets[g], mult * ref_stride, sub_sad ? 4 : 8, chunk, g * 8, key);
        const uint32x4_t a = vminq_u32(vminq_u32(key[0], key[1]), vminq_u32(key[2], key[3]));
        const uint32x4_t b = vminq_u32(vminq_u32(key[4], key[5]), vminq_u32(key[6], key[7]));
        best8              = vminq_u32(best8, vminq_u32(a, b));
        uint32x4_t lo      = vpaddq_u32(vpaddq_u32(key[0], key[1]), vpaddq_u32(key[2], key[3]));
        uint32x4_t hi      = vpaddq_u32(vpaddq_u32(key[4], key[5]), vpaddq_u32(key[6], key[7]));
        lo                 = vsubw_u16(lo, vget_low_u16(adjust));
        hi                 = vsubw_high_u16(hi, adjust);
        best16             = vminq_u32(best16, vminq_u32(lo, hi));

        if (!accumulate) {
            lo = vmulq_n_u32(vshrq_n_u32(lo, SAD_SHIFT), mult);
            hi = vmulq_n_u32(vshrq_n_u32(hi, SAD_SHIFT), mult);
        } else if (pos & 3) {
            lo = vaddq_u32(lo, vld1q_u32(sums[g]));
            hi = vaddq_u32(hi, vld1q_u32(sums[g] + 4));
        }
        vst1q_u32(sums[g], lo);
        vst1q_u32(sums[g] + 4, hi);
        adjust = vaddq_u16(adjust, vdupq_n_u16(6 * 8));
    }

    const uint32x4_t index  = vandq_u32(vshrq_n_u32(best8, 1), vdupq_n_u32(63));
    const uint32x4_t row    = vandq_u32(index, vdupq_n_u32(batch->row_mask));
    const uint32x4_t delta  = vmlaq_n_u32(index, row, batch->row_scale - 1);
    const uint32x4_t new_mv = vreinterpretq_u32_u16(
        vaddq_u16(vreinterpretq_u16_u32(vdupq_n_u32(mv)), vreinterpretq_u16_u32(delta)));
    const uint32x4_t sad8   = vmulq_n_u32(vshrq_n_u32(best8, SAD_SHIFT), mult);
    const uint32x4_t old    = vld1q_u32(best.sad8 + 4 * pos);
    const uint32x4_t better = vcltq_u32(sad8, old);
    vst1q_u32(best.sad8 + 4 * pos, vminq_u32(old, sad8));
    vst1q_u32(best.mv8 + 4 * pos, vbslq_u32(better, new_mv, vld1q_u32(best.mv8 + 4 * pos)));
    update_best(vminvq_u32(best16), sub_sad, mv, batch, best.sad16 + pos, best.mv16 + pos);
}

// Convert 32x32 quadrant order to raster order.
static const uint8_t raster[16] = {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15};

void svt_fullpel_search_neon_dotprod(const uint8_t* src, uint32_t src_stride, const uint8_t* ref, uint32_t ref_stride,
                                     int16_t x_origin, int16_t y_origin, uint32_t width, uint32_t height,
                                     uint32_t* best_sad, uint32_t* best_mv, bool sub_sad) {
    assert(width && !(width & 7));
    // Only scan the sample ranges if enough positions can share the result.
    uint8_t rows_per_chunk[16];
    if (height * (width / 8) >= (sub_sad ? 24u : 12u)) {
        get_sad_rows_per_chunk(src, src_stride, ref, ref_stride, width, height, rows_per_chunk);
    } else {
        memset(rows_per_chunk, 1, sizeof(rows_per_chunk));
    }
    const SadBest best = {best_sad + ME_TIER_ZERO_PU_8x8_0,
                          best_sad + ME_TIER_ZERO_PU_16x16_0,
                          best_mv + ME_TIER_ZERO_PU_8x8_0,
                          best_mv + ME_TIER_ZERO_PU_16x16_0};
    uint32_t      sums[4][SAD_GROUPS][8];
    // Batch whole rows for widths 8, 16 and 32. Otherwise process up to 64 positions per row.
    const uint32_t shift   = width <= 32 && !(width & (width - 1)) ? svt_ctzll(width) : 6;
    const uint32_t batch_h = 64u >> shift;
    SadBatch       batch   = {64 - (1u << shift), 65536u >> shift, {0}};
    for (int g = 0; g < SAD_GROUPS; g++) {
        const uint32_t index = 8 * g;
        batch.ref_offsets[g] = (index & ~batch.row_mask) + (index >> shift) * ref_stride;
    }
    for (uint32_t y = 0; y < height; y += batch_h) {
        const int count = AOMMIN(height - y, batch_h);
        for (uint32_t x = 0; x < width; x += 8 * SAD_GROUPS) {
            const int      groups = AOMMIN(SAD_GROUPS, (width - x) / 8) * count;
            const uint32_t mv     = ((y + y_origin) << 16) | ((x + x_origin) & 0xffff);
            for (int pos = 0; pos < 16; pos++) {
                const int      r    = raster[pos];
                const int      rows = rows_per_chunk[r];
                const uint8_t* s    = src + 16 * (r >> 2) * src_stride + 16 * (r & 3);
                const uint8_t* p    = ref + (y + 16 * (r >> 2)) * ref_stride + x + 16 * (r & 3);
#define SEARCH(sub, chunk) \
    search_16x16(s, src_stride, p, ref_stride, mv, pos, best, groups, sub, chunk, sums[pos >> 2], true, &batch)
                if (sub_sad) {
                    if (rows >= 4) {
                        SEARCH(true, 4);
                    } else if (rows == 2) {
                        SEARCH(true, 2);
                    } else {
                        SEARCH(true, 1);
                    }
                } else {
                    switch (rows) {
                    case 8:
                        SEARCH(false, 8);
                        break;
                    case 4:
                        SEARCH(false, 4);
                        break;
                    case 2:
                        SEARCH(false, 2);
                        break;
                    default:
                        SEARCH(false, 1);
                        break;
                    }
                }
#undef SEARCH
            }

            uint32x4_t best64    = vdupq_n_u32(UINT32_MAX);
            uint32x4_t best32[4] = {best64, best64, best64, best64};
            uint16x8_t adjust    = vld1q_u16(first_adjust);
            for (int g = 0; g < groups; g++) {
                uint32x4_t lo = vdupq_n_u32(0), hi = lo;
                for (int i = 0; i < 4; i++) {
                    const uint32x4_t l = vsubw_u16(vld1q_u32(sums[i][g]), vget_low_u16(adjust));
                    const uint32x4_t h = vsubw_high_u16(vld1q_u32(sums[i][g] + 4), adjust);
                    best32[i]          = vminq_u32(best32[i], vminq_u32(l, h));
                    lo                 = vaddq_u32(lo, l);
                    hi                 = vaddq_u32(hi, h);
                }
                lo     = vsubw_u16(lo, vget_low_u16(adjust));
                hi     = vsubw_high_u16(hi, adjust);
                best64 = vminq_u32(best64, vminq_u32(lo, hi));
                adjust = vaddq_u16(adjust, vdupq_n_u16(6 * 8));
            }
            for (int i = 0; i < 4; i++) {
                const int pos = ME_TIER_ZERO_PU_32x32_0 + i;
                update_best(vminvq_u32(best32[i]), sub_sad, mv, &batch, best_sad + pos, best_mv + pos);
            }
            update_best(vminvq_u32(best64), sub_sad, mv, &batch, best_sad, best_mv);
        }
    }
}

void svt_ext_all_sad_calculation_8x8_16x16_neon_dotprod(uint8_t* src, uint32_t src_stride, uint8_t* ref,
                                                        uint32_t ref_stride, uint32_t mv, uint32_t* p_best_sad_8x8,
                                                        uint32_t* p_best_sad_16x16, uint32_t* p_best_mv8x8,
                                                        uint32_t* p_best_mv16x16, uint32_t p_eight_sad16x16[16][8],
                                                        bool sub_sad) {
    const SadBatch batch = {0, 1, {0}};
    const SadBest  best  = {p_best_sad_8x8, p_best_sad_16x16, p_best_mv8x8, p_best_mv16x16};
    for (int pos = 0; pos < 16; pos++) {
        const int      r = raster[pos];
        const uint8_t* s = src + 16 * (r >> 2) * src_stride + 16 * (r & 3);
        const uint8_t* p = ref + 16 * (r >> 2) * ref_stride + 16 * (r & 3);
        if (sub_sad) {
            search_16x16(
                s, src_stride, p, ref_stride, mv, pos, best, 1, true, 1, &p_eight_sad16x16[pos], false, &batch);
        } else {
            search_16x16(
                s, src_stride, p, ref_stride, mv, pos, best, 1, false, 1, &p_eight_sad16x16[pos], false, &batch);
        }
    }
}

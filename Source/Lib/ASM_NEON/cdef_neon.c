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
#include <math.h>
#include <string.h>
#include "aom_dsp_rtcd.h"
#include "cdef.h"
#include "definitions.h"
#include "mem_neon.h"

/* 8-bit MSE (no FEAT_DotProd): abs-diff fits u8 and d*d fits u16 (255^2=65025), so use
 * vabdq_u8 (16-lane abs in one op) + vmull_u8/vmull2 (square 8 lanes each into u16) +
 * vpadalq_u16 (widen-add into u32). ~17% fewer inner ops than vabdl_u8 + 2x vmlal_u16.
 * 4-way block unroll for ILP. */
static inline uint32x4_t mse_block_8w_neon_v2(uint32x4_t acc, const uint8_t* s, const uint8_t* d, int32_t dstride,
                                              int bh, int sub) {
    uint32x4_t b0 = vdupq_n_u32(0), b1 = vdupq_n_u32(0);
    for (int h = 0; h < bh; h += 2 * sub) {
        const uint8x16_t sv = vcombine_u8(vld1_u8(s), vld1_u8(s + sub * 8));
        const uint8x16_t dv = vcombine_u8(vld1_u8(d), vld1_u8(d + sub * dstride));
        const uint8x16_t ab = vabdq_u8(dv, sv);
        b0                  = vpadalq_u16(b0, vmull_u8(vget_low_u8(ab), vget_low_u8(ab)));
        b1                  = vpadalq_u16(b1, vmull_u8(vget_high_u8(ab), vget_high_u8(ab)));
        s += 8 * 2 * sub;
        d += 2 * sub * dstride;
    }
    return vaddq_u32(acc, vaddq_u32(b0, b1));
}

static inline uint32x4_t mse_block_4w_neon_v2(uint32x4_t acc, const uint8_t* s, const uint8_t* d, int32_t dstride,
                                              int bh, int sub) {
    uint32x4_t b0 = vdupq_n_u32(0), b1 = vdupq_n_u32(0);
    for (int h = 0; h < bh; h += 4 * sub) {
        const uint8x16_t sv = load_u8_4x4(s, 4 * sub);
        const uint8x16_t dv = load_u8_4x4(d, dstride * sub);
        const uint8x16_t ab = vabdq_u8(dv, sv);
        b0                  = vpadalq_u16(b0, vmull_u8(vget_low_u8(ab), vget_low_u8(ab)));
        b1                  = vpadalq_u16(b1, vmull_u8(vget_high_u8(ab), vget_high_u8(ab)));
        s += 4 * 4 * sub;
        d += 4 * sub * dstride;
    }
    return vaddq_u32(acc, vaddq_u32(b0, b1));
}

uint64_t svt_aom_compute_cdef_dist_8bit_neon(const uint8_t* dst8, int32_t dstride, const uint8_t* src8,
                                             const CdefList* dlist, int32_t cdef_count, BlockSize bsize,
                                             int32_t coeff_shift, uint8_t subsampling_factor) {
    uint32x4_t a0 = vdupq_n_u32(0), a1 = vdupq_n_u32(0), a2 = vdupq_n_u32(0), a3 = vdupq_n_u32(0);

    const int bw  = (bsize == BLOCK_8X8 || bsize == BLOCK_8X4) ? 8 : 4;
    const int bh  = (bsize == BLOCK_8X8 || bsize == BLOCK_4X8) ? 8 : 4;
    const int sub = subsampling_factor;
    const int blk = bw * bh;

    int bi = 0;
    if (bw == 8) {
        for (; bi + 4 <= cdef_count; bi += 4) {
            const uint8_t* s = src8 + bi * blk;
            a0               = mse_block_8w_neon_v2(
                a0, s + 0 * blk, dst8 + bh * dlist[bi + 0].by * dstride + 8 * dlist[bi + 0].bx, dstride, bh, sub);
            a1 = mse_block_8w_neon_v2(
                a1, s + 1 * blk, dst8 + bh * dlist[bi + 1].by * dstride + 8 * dlist[bi + 1].bx, dstride, bh, sub);
            a2 = mse_block_8w_neon_v2(
                a2, s + 2 * blk, dst8 + bh * dlist[bi + 2].by * dstride + 8 * dlist[bi + 2].bx, dstride, bh, sub);
            a3 = mse_block_8w_neon_v2(
                a3, s + 3 * blk, dst8 + bh * dlist[bi + 3].by * dstride + 8 * dlist[bi + 3].bx, dstride, bh, sub);
        }
        for (; bi < cdef_count; bi++) {
            a0 = mse_block_8w_neon_v2(
                a0, src8 + bi * blk, dst8 + bh * dlist[bi].by * dstride + 8 * dlist[bi].bx, dstride, bh, sub);
        }
    } else {
        for (; bi + 4 <= cdef_count; bi += 4) {
            const uint8_t* s = src8 + bi * blk;
            a0               = mse_block_4w_neon_v2(
                a0, s + 0 * blk, dst8 + bh * dlist[bi + 0].by * dstride + 4 * dlist[bi + 0].bx, dstride, bh, sub);
            a1 = mse_block_4w_neon_v2(
                a1, s + 1 * blk, dst8 + bh * dlist[bi + 1].by * dstride + 4 * dlist[bi + 1].bx, dstride, bh, sub);
            a2 = mse_block_4w_neon_v2(
                a2, s + 2 * blk, dst8 + bh * dlist[bi + 2].by * dstride + 4 * dlist[bi + 2].bx, dstride, bh, sub);
            a3 = mse_block_4w_neon_v2(
                a3, s + 3 * blk, dst8 + bh * dlist[bi + 3].by * dstride + 4 * dlist[bi + 3].bx, dstride, bh, sub);
        }
        for (; bi < cdef_count; bi++) {
            a0 = mse_block_4w_neon_v2(
                a0, src8 + bi * blk, dst8 + bh * dlist[bi].by * dstride + 4 * dlist[bi].bx, dstride, bh, sub);
        }
    }

    const uint32x4_t mse = vaddq_u32(vaddq_u32(a0, a1), vaddq_u32(a2, a3));
    const uint64_t   sum = vaddlvq_u32(mse);
    return sum >> 2 * coeff_shift;
}

static inline uint32x4_t mse_8xn_16bit_neon(const uint16_t* src, const uint16_t* dst, const int32_t dstride,
                                            uint8_t height, uint8_t subsampling_factor) {
    uint32x4_t sse0 = vdupq_n_u32(0);
    uint32x4_t sse1 = vdupq_n_u32(0);

    do {
        const uint16x8_t s0 = vld1q_u16(src);
        const uint16x8_t s1 = vld1q_u16(src + subsampling_factor * 8);
        const uint16x8_t d0 = vld1q_u16(dst);
        const uint16x8_t d1 = vld1q_u16(dst + subsampling_factor * dstride);

        const uint16x8_t abs0 = vabdq_u16(d0, s0);
        const uint16x8_t abs1 = vabdq_u16(d1, s1);

        sse0 = vmlal_u16(sse0, vget_low_u16(abs0), vget_low_u16(abs0));
        sse0 = vmlal_u16(sse0, vget_high_u16(abs0), vget_high_u16(abs0));
        sse1 = vmlal_u16(sse1, vget_low_u16(abs1), vget_low_u16(abs1));
        sse1 = vmlal_u16(sse1, vget_high_u16(abs1), vget_high_u16(abs1));

        src += 8 * 2 * subsampling_factor;
        dst += 2 * subsampling_factor * dstride;
        height -= 2 * subsampling_factor;
    } while (height != 0);

    return vaddq_u32(sse0, sse1);
}

static inline uint32x4_t mse_4xn_16bit_neon(const uint16_t* src, const uint16_t* dst, const int32_t dstride,
                                            uint8_t height, uint8_t subsampling_factor) {
    uint32x4_t sse = vdupq_n_u32(0);

    do {
        const uint16x8_t s0 = load_u16_4x2(src, 4 * subsampling_factor);
        const uint16x8_t d0 = load_u16_4x2(dst, dstride * subsampling_factor);

        const uint16x8_t diff_0 = vabdq_u16(d0, s0);

        sse = vmlal_u16(sse, vget_low_u16(diff_0), vget_low_u16(diff_0));
        sse = vmlal_u16(sse, vget_high_u16(diff_0), vget_high_u16(diff_0));

        src += 2 * 4 * subsampling_factor; // with * 4 rows per iter * subsampling
        dst += 2 * subsampling_factor * dstride;
        height -= 2 * subsampling_factor;
    } while (height != 0);

    return sse;
}

uint64_t svt_aom_compute_cdef_dist_16bit_neon(const uint16_t* dst, int32_t dstride, const uint16_t* src,
                                              const CdefList* dlist, int32_t cdef_count, BlockSize bsize,
                                              int32_t coeff_shift, uint8_t subsampling_factor) {
    uint64_t sum;
    int32_t  bi, bx, by;

    uint64x2_t mse64 = vdupq_n_u64(0);

    if (bsize == BLOCK_8X8) {
        for (bi = 0; bi < cdef_count; bi++) {
            by               = dlist[bi].by;
            bx               = dlist[bi].bx;
            uint32x4_t mse32 = mse_8xn_16bit_neon(src, dst + 8 * by * dstride + 8 * bx, dstride, 8, subsampling_factor);
            mse64            = vpadalq_u32(mse64, mse32);
            src += 8 * 8;
        }
    } else if (bsize == BLOCK_4X8) {
        for (bi = 0; bi < cdef_count; bi++) {
            by               = dlist[bi].by;
            bx               = dlist[bi].bx;
            uint32x4_t mse32 = mse_4xn_16bit_neon(src, dst + 8 * by * dstride + 4 * bx, dstride, 8, subsampling_factor);
            mse64            = vpadalq_u32(mse64, mse32);
            src += 4 * 8;
        }
    } else if (bsize == BLOCK_8X4) {
        for (bi = 0; bi < cdef_count; bi++) {
            by               = dlist[bi].by;
            bx               = dlist[bi].bx;
            uint32x4_t mse32 = mse_8xn_16bit_neon(src, dst + 4 * by * dstride + 8 * bx, dstride, 4, subsampling_factor);
            mse64            = vpadalq_u32(mse64, mse32);
            src += 8 * 4;
        }
    } else {
        assert(bsize == BLOCK_4X4);
        for (bi = 0; bi < cdef_count; bi++) {
            by               = dlist[bi].by;
            bx               = dlist[bi].bx;
            uint32x4_t mse32 = mse_4xn_16bit_neon(src, dst + 4 * by * dstride + 4 * bx, dstride, 4, subsampling_factor);
            mse64            = vpadalq_u32(mse64, mse32);
            src += 4 * 4;
        }
    }

    sum = vaddvq_u64(mse64);

    return sum >> 2 * coeff_shift;
}

/* Loop over the already selected nb_strengths (Luma_strength,
   Chroma_strength) pairs, and find the pair that has the smallest mse
   (best_mse) for the current filter block. */
static inline uint64_t find_best_mse(const uint64_t* mse0, const uint64_t* mse1, const int* lev0, const int* lev1,
                                     int n) {
    uint64_t best_mse = (uint64_t)1 << 63;
    for (int i = 0; i < n; i++) {
        uint64_t curr = mse0[(uint32_t)lev0[i]] + mse1[(uint32_t)lev1[i]];
        if (curr < best_mse) {
            best_mse = curr;
        }
    }
    return best_mse;
}

uint64_t svt_search_one_dual_neon(int* lev0, int* lev1, int nb_strengths, uint64_t** mse[2], int sb_count, int start_gi,
                                  int end_gi) {
    if (start_gi != 0 || end_gi <= 0 || !sb_count) {
        return svt_search_one_dual_c(lev0, lev1, nb_strengths, mse, sb_count, start_gi, end_gi);
    }

    // Before the first pair is chosen the two planes are independent.
    if (!nb_strengths) {
        uint64_t total = 0;
        for (int p = 0; p < 2; ++p) {
            uint64_t sum[TOTAL_STRENGTHS] = {0};
            for (int i = 0; i < sb_count; ++i) {
                for (int j = 0; j < end_gi; ++j) {
                    sum[j] += mse[p][i][j];
                }
            }
            int best = 0;
            for (int j = 1; j < end_gi; ++j) {
                if (sum[j] < sum[best]) {
                    best = j;
                }
            }
            (p ? lev1 : lev0)[0] = best;
            total += sum[best];
        }
        return total;
    }

    // Sum max(0, best - luma - chroma) for each pair. Subtract the total gain once
    // and visit pairs in search order to preserve ties.
    uint64_t gain[end_gi][end_gi];
    memset(gain, 0, sizeof(gain));
    uint64_t baseline = 0;
    for (int i = 0; i < sb_count; i += 2) {
        // Give an unpaired last block a second contribution of zero.
        const int       next  = i + 1 < sb_count ? i + 1 : i;
        const uint64_t* y0    = mse[0][i];
        const uint64_t* y1    = mse[0][next];
        const uint64_t* uv0   = mse[1][i];
        const uint64_t* uv1   = mse[1][next];
        const uint64_t  best0 = find_best_mse(y0, uv0, lev0, lev1, nb_strengths);
        const uint64_t  best1 = next == i ? 0 : find_best_mse(y1, uv1, lev0, lev1, nb_strengths);
        baseline += best0 + best1;
        for (int j = 0; j < end_gi; ++j) {
            const uint64_t left0 = best0 > y0[j] ? best0 - y0[j] : 0;
            const uint64_t left1 = best1 > y1[j] ? best1 - y1[j] : 0;
            if (!left0 && !left1) {
                continue;
            }
            const uint64x2_t limit0 = vdupq_n_u64(left0);
            const uint64x2_t limit1 = vdupq_n_u64(left1);
            int              k      = 0;
            for (; k + 1 < end_gi; k += 2) {
                const uint64x2_t a = vqsubq_u64(limit0, vld1q_u64(uv0 + k));
                const uint64x2_t b = vqsubq_u64(limit1, vld1q_u64(uv1 + k));
                vst1q_u64(gain[j] + k, vaddq_u64(vld1q_u64(gain[j] + k), vaddq_u64(a, b)));
            }
            if (k < end_gi) {
                gain[j][k] += left0 > uv0[k] ? left0 - uv0[k] : 0;
                gain[j][k] += left1 > uv1[k] ? left1 - uv1[k] : 0;
            }
        }
    }
    uint64_t least     = (uint64_t)1 << 63;
    lev0[nb_strengths] = lev1[nb_strengths] = 0;
    for (int j = 0; j < end_gi; ++j) {
        for (int k = 0; k < end_gi; ++k) {
            const uint64_t cost = baseline - gain[j][k];
            if (cost < least) {
                least              = cost;
                lev0[nb_strengths] = j;
                lev1[nb_strengths] = k;
            }
        }
    }
    return least;
}

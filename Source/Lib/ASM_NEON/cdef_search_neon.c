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

#include "definitions.h"
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
#include <arm_neon.h>
#include "cdef.h"
#include "utility.h"

// Reuse unrounded primary/secondary contributions across the requested strengths.
// Round only their sum, and accumulate distortion without an intermediate image.
typedef struct {
    int16x8_t magnitude, difference;
} CdefDifference;

static INLINE CdefDifference cdef_difference(int16x8_t tap, int16x8_t center) {
    // Valid 10-bit pixels and the 0x7f7f sentinel have representable signed
    // differences. Form the magnitude independently of the signed subtraction.
    const int16x8_t difference = vsubq_s16(tap, center);
    return (CdefDifference){vabdq_s16(tap, center), difference};
}

static INLINE int16x8_t cdef_constrained(CdefDifference difference, int16x8_t threshold, int16x8_t damping) {
    const uint16x8_t bound = vqsubq_u16(vreinterpretq_u16_s16(threshold),
                                        vreinterpretq_u16_s16(vshlq_s16(difference.magnitude, damping)));
    const int16x8_t  limit = vreinterpretq_s16_u16(bound);
    return vmaxq_s16(vminq_s16(difference.difference, limit), vnegq_s16(limit));
}

static INLINE int16x8_t cdef_secondary(const CdefDifference taps[8], int strength, int damping) {
    const int16x8_t threshold = vdupq_n_s16(strength);
    const int16x8_t shift     = vdupq_n_s16(-AOMMAX(0, damping - get_msb(strength)));
    int16x8_t       near      = vaddq_s16(cdef_constrained(taps[0], threshold, shift),
                               cdef_constrained(taps[1], threshold, shift));
    near                      = vaddq_s16(
        near, vaddq_s16(cdef_constrained(taps[2], threshold, shift), cdef_constrained(taps[3], threshold, shift)));
    int16x8_t far = vaddq_s16(cdef_constrained(taps[4], threshold, shift), cdef_constrained(taps[5], threshold, shift));
    far           = vaddq_s16(
        far, vaddq_s16(cdef_constrained(taps[6], threshold, shift), cdef_constrained(taps[7], threshold, shift)));
    return vaddq_s16(vaddq_s16(near, near), far);
}

static INLINE int16x8_t cdef_primary(const CdefDifference taps[4], int strength, int damping) {
    if (!strength) {
        return vdupq_n_s16(0);
    }
    const int16x8_t threshold = vdupq_n_s16(strength);
    const int16x8_t shift     = vdupq_n_s16(-AOMMAX(0, damping - get_msb(strength)));
    const int16x8_t near      = vaddq_s16(cdef_constrained(taps[0], threshold, shift),
                                     cdef_constrained(taps[1], threshold, shift));
    const int16x8_t far       = vaddq_s16(cdef_constrained(taps[2], threshold, shift),
                                    cdef_constrained(taps[3], threshold, shift));
    // Primary weights are either (3,3) or (4,2). Adds/shifts avoid the
    // per-strength broadcasts and vector multipliers for these small constants.
    if (strength & 4) {
        const int16x8_t total = vaddq_s16(near, far);
        return vaddq_s16(total, vshlq_n_s16(total, 1));
    }
    return vshlq_n_s16(vaddq_s16(vaddq_s16(near, near), far), 1);
}

static INLINE void cdef_accumulate(int32x4_t* ssd, int16x8_t difference, int16x8_t sum, int16x8_t minimum,
                                   int16x8_t maximum, int clamp_output) {
    sum             = vaddq_s16(sum, vreinterpretq_s16_u16(vcltq_s16(sum, vdupq_n_s16(0))));
    int16x8_t value = vaddq_s16(difference, vrshrq_n_s16(sum, 4));
    if (clamp_output) {
        value = vminq_s16(vmaxq_s16(value, minimum), maximum);
    }
    *ssd = vmlal_s16(*ssd, vget_low_s16(value), vget_low_s16(value));
    *ssd = vmlal_high_s16(*ssd, value, value);
}

static INLINE int16x8_t cdef_load(const int16_t* src, int width, int row_stride) {
    return width == 8 ? vld1q_s16(src) : vcombine_s16(vld1_s16(src), vld1_s16(src + row_stride));
}

void svt_cdef_search_block_10bit_neon(const uint16_t* input, const uint16_t* target, int target_stride,
                                      const CdefSearchPlan* plan, const uint8_t primary[16], int dir, int damping,
                                      int bsize, int subsampling_factor, uint64_t ssd[64]) {
    // Each lane accumulates at most 16 * 1023^2, safely within signed 32 bits.
    int32x4_t accum[64];
    for (int i = 0; i < plan->strength_count; ++i) {
        accum[i] = vdupq_n_s32(0);
    }
    const int  width              = bsize == BLOCK_8X8 || bsize == BLOCK_8X4 ? 8 : 4;
    const int  height             = bsize == BLOCK_8X8 || bsize == BLOCK_4X8 ? 8 : 4;
    const int  row_step           = subsampling_factor * (8 / width);
    const bool has_primary        = plan->primary_count && plan->primary[plan->primary_count - 1] != 0;
    const bool mixed              = plan->secondary_mask != 0;
    const int  primary_offsets[4] = {svt_aom_eb_cdef_directions[dir][0],
                                     -svt_aom_eb_cdef_directions[dir][0],
                                     svt_aom_eb_cdef_directions[dir][1],
                                     -svt_aom_eb_cdef_directions[dir][1]};
    int        offsets[8], zero_offsets[8];
    for (int k = 0; k < 2; ++k) {
        offsets[k * 4]          = svt_aom_eb_cdef_directions[dir + 2][k];
        offsets[k * 4 + 1]      = -offsets[k * 4];
        offsets[k * 4 + 2]      = svt_aom_eb_cdef_directions[dir - 2][k];
        offsets[k * 4 + 3]      = -offsets[k * 4 + 2];
        zero_offsets[k * 4]     = svt_aom_eb_cdef_directions[2][k];
        zero_offsets[k * 4 + 1] = -zero_offsets[k * 4];
        zero_offsets[k * 4 + 2] = svt_aom_eb_cdef_directions[-2][k];
        zero_offsets[k * 4 + 3] = -zero_offsets[k * 4 + 2];
    }
    for (int row = 0; row < height; row += row_step) {
        const int16_t*  src       = (const int16_t*)(input + row * CDEF_BSTRIDE);
        const int16x8_t center    = cdef_load(src, width, subsampling_factor * CDEF_BSTRIDE);
        const int16x8_t reference = cdef_load(
            (const int16_t*)target + row * target_stride, width, subsampling_factor * target_stride);
        // Doubling keeps 10-bit pixels ordered but makes the 0x7f7f sentinel negative.
        // Include the valid center so an off-frame tap can never win the maximum.
        int16x8_t      minimum = center, maximum = vaddq_s16(center, center);
        CdefDifference pri_taps[4], sec_taps[8], zero_taps[8];
        if (has_primary) {
            for (int k = 0; k < 4; ++k) {
                const int16x8_t tap = cdef_load(src + primary_offsets[k], width, subsampling_factor * CDEF_BSTRIDE);
                if (mixed) {
                    minimum = vminq_s16(minimum, tap);
                    maximum = vmaxq_s16(maximum, vaddq_s16(tap, tap));
                }
                pri_taps[k] = cdef_difference(tap, center);
            }
        }
        // Directions 0 and 4 have the same secondary neighbor sets. Share their
        // loads and contributions with the configured-primary-zero trials.
        const int sec_mask = plan->secondary_mask | ((dir & 3) ? 0 : plan->zero_secondary_mask);
        if (sec_mask) {
            for (int k = 0; k < 8; ++k) {
                const int16x8_t tap = cdef_load(src + offsets[k], width, subsampling_factor * CDEF_BSTRIDE);
                if (mixed) {
                    minimum = vminq_s16(minimum, tap);
                    maximum = vmaxq_s16(maximum, vaddq_s16(tap, tap));
                }
                sec_taps[k] = cdef_difference(tap, center);
            }
        }
        if ((dir & 3) && plan->zero_secondary_mask) {
            for (int k = 0; k < 8; ++k) {
                zero_taps[k] = cdef_difference(
                    cdef_load(src + zero_offsets[k], width, subsampling_factor * CDEF_BSTRIDE), center);
            }
        }
        maximum = vshrq_n_s16(maximum, 1);
        int16x8_t secondary[4], secondary_zero[4];
        secondary[0] = secondary_zero[0] = vdupq_n_s16(0);
        for (int sec = 1; sec < 4; ++sec) {
            if (sec_mask & (1 << sec)) {
                secondary[sec] = cdef_secondary(sec_taps, 2 << sec, damping);
            }
            if (plan->zero_secondary_mask & (1 << sec)) {
                secondary_zero[sec] = (dir & 3) ? cdef_secondary(zero_taps, 2 << sec, damping) : secondary[sec];
            }
        }
        // Translate into distortion space once per vector, preserving the clamp
        // while avoiding a target subtraction for every filtered candidate.
        const int16x8_t difference = vsubq_s16(center, reference);
        if (mixed) {
            minimum = vsubq_s16(minimum, reference);
            maximum = vsubq_s16(maximum, reference);
        }
        for (int p = 0; p < plan->primary_count; ++p) {
            const bool      configured_primary = plan->primary[p] != 0;
            const int16x8_t contribution       = configured_primary ? cdef_primary(pri_taps, primary[p], damping)
                                                                    : vdupq_n_s16(0);
            const int       first              = plan->group_start[p];
            if (plan->group_start[p + 1] - first == 4) {
                // A complete secondary group is always ordered 0,1,2,3. Keep
                // constant offsets here so dense grids retain the unrolled SSD loop.
                const int16x8_t* sec = configured_primary ? secondary : secondary_zero;
                cdef_accumulate(&accum[first], difference, contribution, minimum, maximum, 0);
                cdef_accumulate(
                    &accum[first + 1], difference, vaddq_s16(contribution, sec[1]), minimum, maximum, primary[p] != 0);
                cdef_accumulate(
                    &accum[first + 2], difference, vaddq_s16(contribution, sec[2]), minimum, maximum, primary[p] != 0);
                cdef_accumulate(
                    &accum[first + 3], difference, vaddq_s16(contribution, sec[3]), minimum, maximum, primary[p] != 0);
                continue;
            }
            for (int slot = plan->group_start[p]; slot < plan->group_start[p + 1]; ++slot) {
                const int       sec = plan->secondary[slot];
                const int16x8_t sum = vaddq_s16(contribution,
                                                configured_primary ? secondary[sec] : secondary_zero[sec]);
                // Single-family filtering is a convex constrained average, so
                // only mixed nonzero contributions require the neighbor clamp.
                cdef_accumulate(&accum[slot], difference, sum, minimum, maximum, primary[p] && sec);
            }
        }
    }
    for (int i = 0; i < plan->strength_count; ++i) {
        ssd[i] = (uint32_t)vaddvq_s32(accum[i]);
    }
}

// A constrained tap never exceeds its strength (at most 63). With damping <= 7,
// 255 >> shift is at least the strength, so a saturated magnitude contributes zero.
// For damping 8, halve the magnitude before narrowing and reduce the shift by one.
typedef struct {
    uint8x16_t magnitude; // min(|tap - center|, 255)
    uint8x16_t scaled; // min(|tap - center| >> pre, 255)
    int8x16_t  sign; // -1 where tap < center, otherwise 1
} CdefTap8;

typedef struct {
    int16x8_t a, b;
} CdefSum16;

typedef struct {
    int8x16_t secondary_shift[4];
    uint8_t   group_mask[CDEF_PRI_STRENGTHS]; // secondary strengths of each group, one bit each
    uint8_t   first_nonzero;
    bool      has_primary, mixed;
} CdefNarrow;

static bool cdef_narrow_setup(CdefNarrow* narrow, const CdefSearchPlan* plan, int damping, int width, int height,
                              int subsampling_factor, bool halved) {
    const int row_step = subsampling_factor * (8 / width);
    // Each vector covers two rows of eight samples or four rows of four.
    if ((halved ? damping != 8 : damping > 7) || damping < 0 ||
        (2 * row_step != height && 4 * row_step != height && 8 * row_step != height)) {
        return false;
    }
    for (int sec = 1; sec < 4; ++sec) {
        narrow->secondary_shift[sec] = vdupq_n_s8(halved - AOMMAX(0, damping - sec - 1));
    }
    narrow->first_nonzero = plan->primary_count && !plan->primary[0];
    narrow->has_primary   = plan->primary_count && plan->primary[plan->primary_count - 1] != 0;
    narrow->mixed         = plan->secondary_mask != 0;
    for (int p = 0; p < plan->primary_count; ++p) {
        int mask = 0;
        for (int slot = plan->group_start[p]; slot < plan->group_start[p + 1]; ++slot) {
            mask |= 1 << plan->secondary[slot];
        }
        narrow->group_mask[p] = mask;
    }
    return true;
}

typedef struct {
    const int16_t* src;
    int            width, row_stride, vector_stride;
    int16x8_t      center_a, center_b;
    uint8x16_t     rise, fall;
} CdefSamples;

static AOM_FORCE_INLINE CdefTap8 cdef_tap8(CdefSamples* block, int offset, bool halved, bool bounds) {
    const int16_t*   src       = block->src + offset;
    const int16x8_t  tap_a     = cdef_load(src, block->width, block->row_stride);
    const int16x8_t  tap_b     = cdef_load(src + block->vector_stride, block->width, block->row_stride);
    const uint16x8_t wide_a    = vreinterpretq_u16_s16(vabdq_s16(tap_a, block->center_a));
    const uint16x8_t wide_b    = vreinterpretq_u16_s16(vabdq_s16(tap_b, block->center_b));
    const uint8x16_t magnitude = vqmovn_high_u16(vqmovn_u16(wide_a), wide_b);
    const uint8x16_t scaled    = halved ? vqshrn_high_n_u16(vqshrn_n_u16(wide_a, 1), wide_b, 1) : magnitude;
    const uint8x16_t below_a   = vreinterpretq_u8_u16(vcgtq_s16(block->center_a, tap_a));
    const uint8x16_t below_b   = vreinterpretq_u8_u16(vcgtq_s16(block->center_b, tap_b));
    const uint8x16_t below     = vuzp1q_u8(below_a, below_b);
    if (bounds) {
        block->rise = vmaxq_u8(block->rise, vbicq_u8(magnitude, below));
        block->fall = vmaxq_u8(block->fall, vandq_u8(magnitude, below));
    }
    return (CdefTap8){magnitude, scaled, vreinterpretq_s8_u8(vorrq_u8(below, vdupq_n_u8(1)))};
}

static INLINE int8x16_t cdef_constrained8(CdefTap8 tap, uint8x16_t threshold, int8x16_t shift, bool halved) {
    return vreinterpretq_s8_u8(
        vminq_u8(tap.magnitude, vqsubq_u8(threshold, vshlq_u8(halved ? tap.scaled : tap.magnitude, shift))));
}

static AOM_FORCE_INLINE void cdef_secondary_taps8(int8x16_t sums[4], CdefSamples* block, const int offsets[4], int mask,
                                                  const int8x16_t shifts[4], bool halved, bool bounds) {
    for (int k = 0; k < 4; ++k) {
        const CdefTap8 tap = cdef_tap8(block, offsets[k], halved, bounds);
        if (mask & 2) {
            sums[1] = vmlaq_s8(sums[1], cdef_constrained8(tap, vdupq_n_u8(4), shifts[1], halved), tap.sign);
        }
        if (mask & 4) {
            sums[2] = vmlaq_s8(sums[2], cdef_constrained8(tap, vdupq_n_u8(8), shifts[2], halved), tap.sign);
        }
        if (mask & 8) {
            sums[3] = vmlaq_s8(sums[3], cdef_constrained8(tap, vdupq_n_u8(16), shifts[3], halved), tap.sign);
        }
    }
}

static AOM_FORCE_INLINE void cdef_secondary_mask8(CdefSum16 sums[4], CdefSamples* block, const int offsets[8], int mask,
                                                  const int8x16_t shifts[4], bool halved, bool bounds) {
    int8x16_t near[4] = {vdupq_n_s8(0), vdupq_n_s8(0), vdupq_n_s8(0), vdupq_n_s8(0)};
    int8x16_t far[4]  = {vdupq_n_s8(0), vdupq_n_s8(0), vdupq_n_s8(0), vdupq_n_s8(0)};
    cdef_secondary_taps8(near, block, offsets, mask, shifts, halved, bounds);
    cdef_secondary_taps8(far, block, offsets + 4, mask, shifts, halved, bounds);
    for (int sec = 1; sec < 4; ++sec) {
        if (mask & (1 << sec)) {
            sums[sec] = (CdefSum16){vaddw_s8(vshll_n_s8(vget_low_s8(near[sec]), 1), vget_low_s8(far[sec])),
                                    vaddw_high_s8(vshll_high_n_s8(near[sec], 1), far[sec])};
        }
    }
}

static AOM_FORCE_INLINE void cdef_secondary8(CdefSum16 sums[4], CdefSamples* block, const int offsets[8], int mask,
                                             const int8x16_t shifts[4], bool halved, bool bounds) {
    // The sparse search often asks for just the second secondary strength.
    if (mask == (1 << 2) && !halved && block->width == 8) {
        cdef_secondary_mask8(sums, block, offsets, 1 << 2, shifts, halved, bounds);
    } else {
        cdef_secondary_mask8(sums, block, offsets, mask, shifts, halved, bounds);
    }
}

static AOM_FORCE_INLINE CdefSum16 cdef_primary8(const CdefTap8 taps[4], int strength, int damping, bool halved) {
    const int        shift_bits  = AOMMAX(0, damping - get_msb(strength | 1));
    const int        near_w      = strength & 4 ? 3 : 4;
    const uint8x16_t threshold   = vdupq_n_u8(strength);
    const int8x16_t  shift       = vdupq_n_s8(halved - shift_bits);
    const int8x16_t  near_weight = vdupq_n_s8(near_w);
    const int8x16_t  far_weight  = vdupq_n_s8(6 - near_w);
    int8x16_t        near        = vmulq_s8(cdef_constrained8(taps[0], threshold, shift, halved), taps[0].sign);
    int8x16_t        far         = vmulq_s8(cdef_constrained8(taps[2], threshold, shift, halved), taps[2].sign);

    near = vmlaq_s8(near, cdef_constrained8(taps[1], threshold, shift, halved), taps[1].sign);
    far  = vmlaq_s8(far, cdef_constrained8(taps[3], threshold, shift, halved), taps[3].sign);
    return (CdefSum16){
        vmlal_s8(vmull_s8(vget_low_s8(near), vget_low_s8(near_weight)), vget_low_s8(far), vget_low_s8(far_weight)),
        vmlal_high_s8(vmull_high_s8(near, near_weight), far, far_weight)};
}

static INLINE int16x8_t cdef_round16(int16x8_t sum) {
    return vsraq_n_s16(sum, sum, 15);
}

static AOM_FORCE_INLINE void cdef_trial(int32x4_t* accum, int8x16_t d) {
#if defined(__ARM_FEATURE_DOTPROD)
    *accum = vdotq_s32(*accum, d, d);
#else
    // Two squares of values in [-127,127] fit in a signed 16-bit lane.
    const int16x8_t sq = vmull_s8(vget_low_s8(d), vget_low_s8(d));
    *accum             = vpadalq_s16(*accum, vmlal_high_s8(sq, d, d));
#endif
}

static AOM_FORCE_INLINE int8x16_t cdef_single_delta(int8x16_t d, CdefSum16 sum) {
    return vaddq_s8(d, vrshrn_high_n_s16(vrshrn_n_s16(cdef_round16(sum.a), 4), cdef_round16(sum.b), 4));
}

// With only secondary taps the result is a convex average and needs no clamping.
static AOM_FORCE_INLINE void cdef_group_secondary(int32x4_t* accum, int mask, int8x16_t delta, const CdefSum16 sums[4],
                                                  bool with_secondary) {
    if (mask & 1) {
        cdef_trial(accum++, delta);
    }
    if (with_secondary) {
        for (int sec = 1; sec < 4; ++sec) {
            if (mask & (1 << sec)) {
                cdef_trial(accum++, cdef_single_delta(delta, sums[sec]));
            }
        }
    }
}

// Only mixed filters need the neighbor bounds. The correction is at most 59,
// so clipping the bounds to 127 is safe.
static AOM_FORCE_INLINE void cdef_group_primary(int32x4_t* accum, int mask, int8x16_t delta, CdefSum16 primary,
                                                const CdefSum16 sums[4], int8x16_t lower, int8x16_t upper,
                                                bool with_secondary) {
    if (mask & 1) {
        cdef_trial(accum++, cdef_single_delta(delta, primary));
    }
    if (with_secondary) {
        for (int sec = 1; sec < 4; ++sec) {
            if (mask & (1 << sec)) {
                const int16x8_t sum_a = cdef_round16(vaddq_s16(primary.a, sums[sec].a));
                const int16x8_t sum_b = cdef_round16(vaddq_s16(primary.b, sums[sec].b));
                int8x16_t       step  = vrshrn_high_n_s16(vrshrn_n_s16(sum_a, 4), sum_b, 4);
                step                  = vminq_s8(vmaxq_s8(step, lower), upper);
                cdef_trial(accum++, vaddq_s8(delta, step));
            }
        }
    }
}

static INLINE bool cdef_has_unavailable(const uint16_t* input, int width, int last_row) {
    uint16x8_t seen = vdupq_n_u16(0);
    for (int row = -2; row <= last_row + 2; ++row) {
        const uint16_t* src = input + row * CDEF_BSTRIDE - 2;
        seen                = vorrq_u16(seen, vld1q_u16(src));
        if (width == 8) {
            seen = vorrq_u16(seen, vld1q_u16(src + 4));
        }
    }
    return vmaxvq_u16(seen) > 1023;
}

// Use direction 0 for secondary taps when the primary strength is zero.
typedef struct {
    int  primary[4], secondary[8], zero[8];
    int  secondary_mask; // secondary strengths to filter with the block's secondary taps
    bool own_zero_taps;
} CdefBlockTaps;

static AOM_FORCE_INLINE void cdef_block_taps(CdefBlockTaps* taps, const CdefSearchPlan* plan, int dir,
                                             bool with_secondary) {
    taps->primary[0] = svt_aom_eb_cdef_directions[dir][0];
    taps->primary[1] = -taps->primary[0];
    taps->primary[2] = svt_aom_eb_cdef_directions[dir][1];
    taps->primary[3] = -taps->primary[2];
    // Directions 0 and 4 share the secondary taps for zero primary strength.
    taps->own_zero_taps  = with_secondary && (dir & 3) && plan->zero_secondary_mask;
    taps->secondary_mask = with_secondary ? plan->secondary_mask : 0;
    if (with_secondary) {
        if (!(dir & 3)) {
            taps->secondary_mask |= plan->zero_secondary_mask;
        }
        for (int k = 0; k < 2; ++k) {
            taps->secondary[k * 4]     = svt_aom_eb_cdef_directions[dir + 2][k];
            taps->secondary[k * 4 + 1] = -taps->secondary[k * 4];
            taps->secondary[k * 4 + 2] = svt_aom_eb_cdef_directions[dir - 2][k];
            taps->secondary[k * 4 + 3] = -taps->secondary[k * 4 + 2];
            taps->zero[k * 4]          = svt_aom_eb_cdef_directions[2][k];
            taps->zero[k * 4 + 1]      = -taps->zero[k * 4];
            taps->zero[k * 4 + 2]      = svt_aom_eb_cdef_directions[-2][k];
            taps->zero[k * 4 + 3]      = -taps->zero[k * 4 + 2];
        }
    }
}

static AOM_FORCE_INLINE void cdef_search_unit(const int16_t* src, int8x16_t delta, const CdefSearchPlan* plan,
                                              const CdefNarrow* narrow, int damping, const uint8_t primary[16],
                                              const CdefBlockTaps* offsets, int width, int subsampling_factor,
                                              bool halved, bool with_secondary, int32x4_t* accum) {
    const bool      mixed         = with_secondary && narrow->mixed;
    const int       row_step      = subsampling_factor * (8 / width);
    const int       row_stride    = subsampling_factor * CDEF_BSTRIDE;
    const int       vector_stride = row_step * CDEF_BSTRIDE;
    const int16x8_t center_a      = cdef_load(src, width, row_stride);
    const int16x8_t center_b      = cdef_load(src + vector_stride, width, row_stride);
    const CdefSum16 none          = {vdupq_n_s16(0), vdupq_n_s16(0)};
    CdefSum16       sums[4]       = {none, none, none, none};
    CdefSamples     block = {src, width, row_stride, vector_stride, center_a, center_b, vdupq_n_u8(0), vdupq_n_u8(0)};
    if (offsets->secondary_mask) {
        cdef_secondary8(
            sums, &block, offsets->secondary, offsets->secondary_mask, narrow->secondary_shift, halved, mixed);
    }
    if (narrow->first_nonzero) {
        if (offsets->own_zero_taps) {
            CdefSum16 zero_sums[4] = {none, none, none, none};
            cdef_secondary8(
                zero_sums, &block, offsets->zero, plan->zero_secondary_mask, narrow->secondary_shift, halved, false);
            cdef_group_secondary(accum, narrow->group_mask[0], delta, zero_sums, with_secondary);
        } else {
            cdef_group_secondary(accum, narrow->group_mask[0], delta, sums, with_secondary);
        }
    }
    if (!narrow->has_primary) {
        return;
    }
    CdefTap8 taps[4];
    for (int k = 0; k < 4; ++k) {
        taps[k] = cdef_tap8(&block, offsets->primary[k], halved, mixed);
    }
    const int8x16_t upper = vreinterpretq_s8_u8(vminq_u8(block.rise, vdupq_n_u8(127)));
    const int8x16_t lower = vnegq_s8(vreinterpretq_s8_u8(vminq_u8(block.fall, vdupq_n_u8(127))));
    for (int p = narrow->first_nonzero; p < plan->primary_count; ++p) {
        int32x4_t* scores = accum + plan->group_start[p];
        const int  mask   = narrow->group_mask[p];
        if (!primary[p]) {
            cdef_group_secondary(scores, mask, delta, sums, with_secondary);
        } else {
            const CdefSum16 sum = cdef_primary8(taps, primary[p], damping, halved);
            cdef_group_primary(scores, mask, delta, sum, sums, lower, upper, with_secondary);
        }
    }
}

typedef struct {
    const uint16_t* in;
    const uint16_t* target;
    int             target_stride;
    uint8_t (*dir)[CDEF_NBLOCKS];
    int32_t (*var)[CDEF_NBLOCKS];
    const CdefList*       list;
    const CdefSearchPlan* plan;
    const uint8_t*        primary;
    int                   bsize;
    int                   count;
    int                   damping;
    int                   height;
    int                   subsampling;
} CdefSearch;

// Allow for the largest correction when packing unfiltered differences.
static AOM_FORCE_INLINE bool cdef_pack_errors(const uint16_t* pixels, const uint16_t* target, int stride, int width,
                                              int height, int step, int8x16_t delta[4]) {
    const int16_t* in      = (const int16_t*)pixels;
    const int16_t* ref     = (const int16_t*)target;
    int16x8_t      max_abs = vdupq_n_s16(0);
    const int      rows    = step * (8 / width);
    int            k       = 0;
    for (int r = 0; r < height; r += 2 * rows) {
        const int16x8_t a  = cdef_load(in + r * CDEF_BSTRIDE, width, step * CDEF_BSTRIDE);
        const int16x8_t b  = cdef_load(in + (r + rows) * CDEF_BSTRIDE, width, step * CDEF_BSTRIDE);
        const int16x8_t x  = cdef_load(ref + r * stride, width, step * stride);
        const int16x8_t y  = cdef_load(ref + (r + rows) * stride, width, step * stride);
        const int16x8_t da = vsubq_s16(a, x), db = vsubq_s16(b, y);
        max_abs    = vmaxq_s16(max_abs, vmaxq_s16(vabsq_s16(da), vabsq_s16(db)));
        delta[k++] = vuzp1q_s8(vreinterpretq_s8_s16(da), vreinterpretq_s8_s16(db));
    }
    const int max_correction = (12 * 63 + 12 * 16 + 8) >> 4;
    return vmaxvq_s16(max_abs) <= INT8_MAX - max_correction;
}

// Accumulate scores across the block list and reduce each strength once.
static AOM_FORCE_INLINE void cdef_search_blocks(const CdefSearch* search, int width, bool halved, bool with_secondary,
                                                uint64_t ssd[TOTAL_STRENGTHS]) {
    const CdefSearchPlan* plan               = search->plan;
    const int             height             = search->height;
    const int             damping            = search->damping;
    const int             subsampling_factor = search->subsampling;
    const int             target_stride      = search->target_stride;
    CdefNarrow            narrow;
    const bool            usable = cdef_narrow_setup(&narrow, plan, damping, width, height, subsampling_factor, halved);
    const bool            mixed  = usable && with_secondary && narrow.mixed;
    int32x4_t             accum[TOTAL_STRENGTHS];
    for (int i = 0; i < plan->strength_count; ++i) {
        accum[i] = vdupq_n_s32(0);
        ssd[i]   = 0;
    }
    // Even the largest sum fits in 32 bits (256 * 64 * 127^2).
    assert(search->count <= CDEF_NBLOCKS * CDEF_NBLOCKS);
    const int row_step = subsampling_factor * (8 / width);
    for (int bi = 0; bi < search->count; ++bi) {
        const int       by = search->list[bi].by, bx = search->list[bi].bx;
        const int       y = height * by, x = width * bx;
        const uint16_t* in      = search->in + y * CDEF_BSTRIDE + x;
        const uint16_t* target  = search->target + y * target_stride + x;
        const uint8_t*  primary = search->primary;
        if (!primary) {
            primary = plan->luma_primary[svt_cdef_variance_class(search->var[by][bx])];
        }
        const int dir = plan->primary_count && plan->primary[plan->primary_count - 1] ? search->dir[by][bx] : 0;

        // A mixed filter needs the neighbor bounds. Narrowing would hide the unavailable sample marker.
        int8x16_t delta[4];
        if (!usable || !cdef_pack_errors(in, target, target_stride, width, height, subsampling_factor, delta) ||
            (mixed && cdef_has_unavailable(in, width, height - subsampling_factor))) {
            uint64_t one[TOTAL_STRENGTHS];
            svt_cdef_search_block_10bit_neon(
                in, target, target_stride, plan, primary, dir, damping, search->bsize, subsampling_factor, one);
            for (int i = 0; i < plan->strength_count; ++i) {
                ssd[i] += one[i];
            }
            continue;
        }
        CdefBlockTaps offsets;
        cdef_block_taps(&offsets, plan, dir, with_secondary);
        for (int row = 0, k = 0; row < height; row += 2 * row_step, ++k) {
            const int16_t* src = (const int16_t*)(in + row * CDEF_BSTRIDE);
            cdef_search_unit(src,
                             delta[k],
                             plan,
                             &narrow,
                             damping,
                             primary,
                             &offsets,
                             width,
                             subsampling_factor,
                             halved,
                             with_secondary,
                             accum);
        }
    }
    for (int i = 0; i < plan->strength_count; ++i) {
        ssd[i] += (uint32_t)vaddvq_s32(accum[i]);
    }
}

// Sum squared errors over the block list before normalization in svt_cdef_search_fb_10bit().
void svt_cdef_search_blocks_10bit_neon(const uint16_t* in, const uint16_t* target, int target_stride,
                                       uint8_t dir[CDEF_NBLOCKS][CDEF_NBLOCKS], int32_t var[CDEF_NBLOCKS][CDEF_NBLOCKS],
                                       const CdefList* dlist, int count, const CdefSearchPlan* plan, int pli,
                                       int damping, int bsize, int subsampling_factor, uint64_t ssd[TOTAL_STRENGTHS]) {
    uint8_t chroma_primary[CDEF_PRI_STRENGTHS];
    for (int p = 0; p < plan->primary_count; ++p) {
        chroma_primary[p] = plan->primary[p] << 2;
    }
    const CdefSearch search = {.in            = in,
                               .target        = target,
                               .target_stride = target_stride,
                               .dir           = dir,
                               .var           = var,
                               .list          = dlist,
                               .plan          = plan,
                               .primary       = pli ? chroma_primary : NULL,
                               .bsize         = bsize,
                               .count         = count,
                               .damping       = damping,
                               .height        = bsize == BLOCK_8X8 || bsize == BLOCK_4X8 ? 8 : 4,
                               .subsampling   = subsampling_factor};
    if (bsize == BLOCK_4X4 || bsize == BLOCK_4X8) {
        if (plan->secondary_mask || plan->zero_secondary_mask) {
            cdef_search_blocks(&search, 4, false, true, ssd);
        } else {
            cdef_search_blocks(&search, 4, false, false, ssd);
        }
    } else if (damping == 8) {
        cdef_search_blocks(&search, 8, true, true, ssd);
    } else {
        cdef_search_blocks(&search, 8, false, true, ssd);
    }
}

#endif // CONFIG_ENABLE_HIGH_BIT_DEPTH

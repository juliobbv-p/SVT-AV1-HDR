/* SPDX-License-Identifier: BSD-2-Clause */
#ifndef SVT_INTRA_CLASSIFIER_NEON_H
#define SVT_INTRA_CLASSIFIER_NEON_H

#include <arm_neon.h>

static inline int16x8_t intra_sobel_normalize_neon(int16x8_t value) {
    // Sobel responses are in [-1020, 1020], so the top two bits give the bias for truncation toward zero
    const int16x8_t bias = vreinterpretq_s16_u16(vshrq_n_u16(vreinterpretq_u16_s16(value), 14));
    return vshrq_n_s16(vaddq_s16(value, bias), 2);
}

static inline uint16x8_t intra_hog_bin_neon(int16x8_t dx, int16x8_t dy) {
    const uint16x8_t ax  = vreinterpretq_u16_s16(vabsq_s16(dx));
    const uint16x8_t ay  = vreinterpretq_u16_s16(vabsq_s16(dy));
    uint16x8_t       bin = vbslq_u16(vcleq_u16(vmulq_n_u16(ax, 3), vmulq_n_u16(ay, 2)), vdupq_n_u16(3), vdupq_n_u16(2));
    bin                  = vbslq_u16(vcleq_u16(vmulq_n_u16(ay, 3), vmulq_n_u16(ax, 2)), vdupq_n_u16(1), bin);
    bin                  = vbslq_u16(vcleq_u16(vmulq_n_u16(ax, 5), ay), vdupq_n_u16(4), bin);
    bin                  = vbslq_u16(vcleq_u16(vmulq_n_u16(ay, 5), ax), vdupq_n_u16(0), bin);
    const uint16x8_t negative = vcltzq_s16(veorq_s16(dx, dy));
    return vbslq_u16(negative, vandq_u16(vsubq_u16(vdupq_n_u16(8), bin), vdupq_n_u16(7)), bin);
}

#endif // SVT_INTRA_CLASSIFIER_NEON_H

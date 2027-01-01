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
#include <assert.h>
#include <math.h>

#include "aom_dsp_rtcd.h"
#include "inv_transforms.h"
#include "mem_neon.h"
#include "sum_neon.h"
#include "utility.h"

static inline uint16_t get_max_eob(int16x8_t v_eobmax) {
    int16_t max_val = vmaxvq_s16(v_eobmax);
    return (uint16_t)max_val + 1;
}

static inline int16x8_t get_max_lane_eob(const int16_t* iscan, int16x8_t v_eobmax, uint16x8_t v_mask) {
    const int16x8_t v_iscan    = vld1q_s16(iscan);
    const int16x8_t v_nz_iscan = vbslq_s16(v_mask, v_iscan, vdupq_n_s16(-1));
    return vmaxq_s16(v_eobmax, v_nz_iscan);
}

static AOM_FORCE_INLINE int64_t quantize_fp_block(const TranLow* coeff, intptr_t count, const int16_t* round,
                                                  const int16_t* quant, TranLow* qcoeff, TranLow* dqcoeff,
                                                  const int16_t* dequant, uint16_t* eob, const int16_t* iscan,
                                                  bool distortion, bool n4) {
    // Accumulate the TPL reconstruction error before widening the coefficients.
    assert(count >= 8 && !(count & 7));
    int16x8_t       max_pos = vdupq_n_s16(-1);
    int64x2_t       error   = vdupq_n_s64(0);
    const int16x8_t q = vld1q_s16(quant), dq = vld1q_s16(dequant), r = vld1q_s16(round);
    for (intptr_t i = 0; i < count; i += n4 ? 32 : 8) {
        int16x8_t c, order;
        if (n4) {
            // N4 uses only the first four coefficients of each row. The caller zeros the rest.
            c     = vmovn_high_s32(vmovn_s32(vld1q_s32(coeff + i)), vld1q_s32(coeff + i + 16));
            order = vcombine_s16(vld1_s16(iscan + i), vld1_s16(iscan + i + 16));
        } else {
            c     = load_tran_low_to_s16q(coeff + i);
            order = vld1q_s16(iscan + i);
        }
        const int16x8_t sign          = vshrq_n_s16(c, 15);
        const int16x8_t t             = vqaddq_s16(vabsq_s16(c), i ? vdupq_laneq_s16(r, 1) : r);
        const int16x8_t mag           = vshrq_n_s16(vqdmulhq_s16(t, i ? vdupq_laneq_s16(q, 1) : q), 1);
        const int16x8_t qc            = vsubq_s16(veorq_s16(mag, sign), sign);
        const int16x8_t reconstructed = vmulq_s16(qc, i ? vdupq_laneq_s16(dq, 1) : dq);
        max_pos = vmaxq_s16(max_pos, vbslq_s16(vcgtq_s16(mag, vdupq_n_s16(0)), order, vdupq_n_s16(-1)));
        if (n4) {
            vst1q_s32(qcoeff + i, vmovl_s16(vget_low_s16(qc)));
            vst1q_s32(qcoeff + i + 16, vmovl_s16(vget_high_s16(qc)));
            vst1q_s32(dqcoeff + i, vmovl_s16(vget_low_s16(reconstructed)));
            vst1q_s32(dqcoeff + i + 16, vmovl_s16(vget_high_s16(reconstructed)));
        } else {
            store_s16q_to_tran_low(qcoeff + i, qc);
            store_s16q_to_tran_low(dqcoeff + i, reconstructed);
        }
        if (distortion) {
            // Match the 16-bit subtraction in block_error_neon().
            const int16x8_t diff = vsubq_s16(c, reconstructed);
            const int32x4_t sq   = vmull_s16(vget_low_s16(diff), vget_low_s16(diff));
            error                = vpadalq_s32(error, vmlal_high_s16(sq, diff, diff));
        }
    }
    *eob = get_max_eob(max_pos);
    return vaddvq_s64(error);
}

int64_t svt_aom_tpl_quantize_error_neon(const TranLow* coeff, intptr_t count, const int16_t* round,
                                        const int16_t* quant, TranLow* qcoeff, TranLow* dqcoeff, const int16_t* dequant,
                                        uint16_t* eob, const int16_t* iscan, bool n4) {
    if (n4) {
        assert(count == 64);
        return quantize_fp_block(coeff, 64, round, quant, qcoeff, dqcoeff, dequant, eob, iscan, true, true);
    }
    return quantize_fp_block(coeff, count, round, quant, qcoeff, dqcoeff, dequant, eob, iscan, true, false);
}

void svt_av1_quantize_fp_neon(const TranLow* coeff_ptr, intptr_t count, const int16_t* zbin_ptr,
                              const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                              TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr, uint16_t* eob_ptr,
                              const int16_t* scan, const int16_t* iscan) {
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)scan;
    quantize_fp_block(
        coeff_ptr, count, round_ptr, quant_ptr, qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, iscan, false, false);
}

static AOM_FORCE_INLINE uint16x8_t quantize_fp_logscale_8(const TranLow* coeff_ptr, TranLow* qcoeff_ptr,
                                                          TranLow* dqcoeff_ptr, int16x8_t v_quant, int16x8_t v_dequant,
                                                          int16x8_t v_round, int16x8_t v_zero, int log_scale) {
    const int16x8_t  v_log_scale_minus_1    = vdupq_n_s16(log_scale - 1);
    const int16x8_t  v_neg_log_scale_plus_1 = vdupq_n_s16(-(1 + log_scale));
    const int16x8_t  v_coeff                = load_tran_low_to_s16q(coeff_ptr);
    const int16x8_t  v_coeff_sign           = vshrq_n_s16(v_coeff, 15);
    const int16x8_t  v_abs_coeff            = vabsq_s16(v_coeff);
    const uint16x8_t v_mask                 = vcgeq_s16(v_abs_coeff, vshlq_s16(v_dequant, v_neg_log_scale_plus_1));
    // const int64_t tmp = vmask ? (int64_t)abs_coeff + log_scaled_round : 0
    const int16x8_t  v_tmp     = vandq_s16(vqaddq_s16(v_abs_coeff, v_round), vreinterpretq_s16_u16(v_mask));
    const int16x8_t  v_tmp2    = vqdmulhq_s16(vshlq_s16(v_tmp, v_log_scale_minus_1), v_quant);
    const uint16x8_t v_nz_mask = vcgtq_s16(v_tmp2, v_zero);
    const int16x8_t  v_qcoeff  = vsubq_s16(veorq_s16(v_tmp2, v_coeff_sign), v_coeff_sign);
    // Multiplying by dequant here will use all 16 bits. Cast to unsigned before
    // shifting right. (vshlq_s16 will shift right if shift value is negative)
    const uint16x8_t v_abs_dqcoeff = vshlq_u16(vreinterpretq_u16_s16(vmulq_s16(v_tmp2, v_dequant)),
                                               vdupq_n_s16(-log_scale));
    const int16x8_t  v_dqcoeff = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(v_abs_dqcoeff), v_coeff_sign), v_coeff_sign);
    store_s16q_to_tran_low(qcoeff_ptr, v_qcoeff);
    store_s16q_to_tran_low(dqcoeff_ptr, v_dqcoeff);
    return v_nz_mask;
}

static AOM_FORCE_INLINE uint16x8_t quantize_fp_logscale2_8(const TranLow* coeff_ptr, TranLow* qcoeff_ptr,
                                                           TranLow* dqcoeff_ptr, int16x8_t v_quant, int16x8_t v_dequant,
                                                           int16x8_t v_round, int16x8_t v_zero) {
    const int16x8_t  v_coeff      = load_tran_low_to_s16q(coeff_ptr);
    const int16x8_t  v_coeff_sign = vshrq_n_s16(v_coeff, 15);
    const int16x8_t  v_abs_coeff  = vabsq_s16(v_coeff);
    const uint16x8_t v_mask       = vcgeq_u16(vshlq_n_u16(vreinterpretq_u16_s16(v_abs_coeff), 1),
                                        vshrq_n_u16(vreinterpretq_u16_s16(v_dequant), 2));
    // abs_coeff = vmask ? (int64_t)abs_coeff + log_scaled_round : 0
    const int16x8_t v_tmp = vandq_s16(vqaddq_s16(v_abs_coeff, v_round), vreinterpretq_s16_u16(v_mask));
    // tmp32 = (int)((abs_coeff * quant_ptr[rc != 0]) >> (16 - log_scale));
    const int16x8_t v_tmp2 = vorrq_s16(
        vshlq_n_s16(vqdmulhq_s16(v_tmp, v_quant), 1),
        vreinterpretq_s16_u16(vshrq_n_u16(vreinterpretq_u16_s16(vmulq_s16(v_tmp, v_quant)), 14)));
    const uint16x8_t v_nz_mask = vcgtq_s16(v_tmp2, v_zero);
    const int16x8_t  v_qcoeff  = vsubq_s16(veorq_s16(v_tmp2, v_coeff_sign), v_coeff_sign);
    // const TranLow abs_dqcoeff = (tmp32 * dequant_ptr[rc != 0]) >> log_scale;
    const int16x8_t v_abs_dqcoeff = vorrq_s16(
        vshlq_n_s16(vqdmulhq_s16(v_tmp2, v_dequant), 13),
        vreinterpretq_s16_u16(vshrq_n_u16(vreinterpretq_u16_s16(vmulq_s16(v_tmp2, v_dequant)), 2)));
    const int16x8_t v_dqcoeff = vsubq_s16(veorq_s16(v_abs_dqcoeff, v_coeff_sign), v_coeff_sign);
    store_s16q_to_tran_low(qcoeff_ptr, v_qcoeff);
    store_s16q_to_tran_low(dqcoeff_ptr, v_dqcoeff);
    return v_nz_mask;
}

static AOM_FORCE_INLINE void quantize_fp_no_qmatrix_neon(const TranLow* coeff_ptr, intptr_t n_coeffs,
                                                         const int16_t* round_ptr, const int16_t* quant_ptr,
                                                         TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                                         const int16_t* dequant_ptr, uint16_t* eob_ptr,
                                                         const int16_t* iscan, int log_scale) {
    const int16x8_t v_zero            = vdupq_n_s16(0);
    int16x8_t       v_quant           = vld1q_s16(quant_ptr);
    int16x8_t       v_dequant         = vld1q_s16(dequant_ptr);
    const int16x8_t v_round_no_scale  = vld1q_s16(round_ptr);
    int16x8_t       v_round           = vqrdmulhq_n_s16(v_round_no_scale, (int16_t)(1 << (15 - log_scale)));
    int16x8_t       v_eobmax_76543210 = vdupq_n_s16(-1);
    intptr_t        non_zero_count    = n_coeffs;

    assert(n_coeffs > 16);
    // Pre-scan pass. Zero the skipped chunks in place as we go: fusing the store into the scan is
    // markedly faster on sparse blocks than memset-ing the whole tail afterwards, and free when nothing
    // is skipped.
    const int16x8_t v_dequant_scaled = vshlq_s16(v_dequant, vdupq_n_s16(-(1 + log_scale)));
    const int16x8_t v_zbin_s16       = vdupq_lane_s16(vget_low_s16(v_dequant_scaled), 1);
    const int32x4_t v_zero32         = vdupq_n_s32(0);
    intptr_t        i                = n_coeffs;
    do {
        const int16x8_t  v_coeff_a     = load_tran_low_to_s16q(coeff_ptr + i - 8);
        const int16x8_t  v_coeff_b     = load_tran_low_to_s16q(coeff_ptr + i - 16);
        const int16x8_t  v_abs_coeff_a = vabsq_s16(v_coeff_a);
        const int16x8_t  v_abs_coeff_b = vabsq_s16(v_coeff_b);
        const uint16x8_t v_mask_a      = vcgeq_s16(v_abs_coeff_a, v_zbin_s16);
        const uint16x8_t v_mask_b      = vcgeq_s16(v_abs_coeff_b, v_zbin_s16);
        // If the coefficient is in the base ZBIN range, then discard.
        if (horizontal_long_add_u16x8(v_mask_a, v_mask_b) != 0) {
            break;
        }
        vst1q_s32(qcoeff_ptr + i - 4, v_zero32);
        vst1q_s32(qcoeff_ptr + i - 8, v_zero32);
        vst1q_s32(qcoeff_ptr + i - 12, v_zero32);
        vst1q_s32(qcoeff_ptr + i - 16, v_zero32);
        vst1q_s32(dqcoeff_ptr + i - 4, v_zero32);
        vst1q_s32(dqcoeff_ptr + i - 8, v_zero32);
        vst1q_s32(dqcoeff_ptr + i - 12, v_zero32);
        vst1q_s32(dqcoeff_ptr + i - 16, v_zero32);
        non_zero_count -= 16;
        i -= 16;
    } while (i > 0);

    // process dc and the first seven ac coeffs
    uint16x8_t v_nz_mask;
    if (log_scale == 2) {
        v_nz_mask = quantize_fp_logscale2_8(coeff_ptr, qcoeff_ptr, dqcoeff_ptr, v_quant, v_dequant, v_round, v_zero);
    } else {
        v_nz_mask = quantize_fp_logscale_8(
            coeff_ptr, qcoeff_ptr, dqcoeff_ptr, v_quant, v_dequant, v_round, v_zero, log_scale);
    }
    v_eobmax_76543210 = get_max_lane_eob(iscan, v_eobmax_76543210, v_nz_mask);
    // overwrite the dc constants with ac constants
    v_quant   = vdupq_lane_s16(vget_low_s16(v_quant), 1);
    v_dequant = vdupq_lane_s16(vget_low_s16(v_dequant), 1);
    v_round   = vdupq_lane_s16(vget_low_s16(v_round), 1);

    for (intptr_t count = non_zero_count - 8; count > 0; count -= 8) {
        coeff_ptr += 8;
        qcoeff_ptr += 8;
        dqcoeff_ptr += 8;
        iscan += 8;
        if (log_scale == 2) {
            v_nz_mask = quantize_fp_logscale2_8(
                coeff_ptr, qcoeff_ptr, dqcoeff_ptr, v_quant, v_dequant, v_round, v_zero);
        } else {
            v_nz_mask = quantize_fp_logscale_8(
                coeff_ptr, qcoeff_ptr, dqcoeff_ptr, v_quant, v_dequant, v_round, v_zero, log_scale);
        }
        v_eobmax_76543210 = get_max_lane_eob(iscan, v_eobmax_76543210, v_nz_mask);
    }
    *eob_ptr = get_max_eob(v_eobmax_76543210);
}

void svt_av1_quantize_fp_32x32_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                    const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                    TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                    uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan) {
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)scan;
    quantize_fp_no_qmatrix_neon(
        coeff_ptr, n_coeffs, round_ptr, quant_ptr, qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, iscan, 1);
}

void svt_av1_quantize_fp_64x64_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                    const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                    TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                    uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan) {
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)scan;
    quantize_fp_no_qmatrix_neon(
        coeff_ptr, n_coeffs, round_ptr, quant_ptr, qcoeff_ptr, dqcoeff_ptr, dequant_ptr, eob_ptr, iscan, 2);
}

// Build a per-lane parameter vector holding the DC value in lane 0 and the AC value in lanes 1..3.
static AOM_FORCE_INLINE int32x4_t dc_ac_s32(int32_t dc, int32_t ac) {
    return vsetq_lane_s32(dc, vdupq_n_s32(ac), 0);
}

static AOM_FORCE_INLINE uint32x4_t quantize_qm_4(int32x4_t v_coeff, int32x4_t v_abs, uint32x4_t v_below, int32x4_t v_qm,
                                                 int32x4_t v_iqm, int32x4_t v_round, int32x4_t v_quant_scl,
                                                 int32x4_t v_qshift_scl, int32x4_t v_dequant, TranLow* qcoeff_ptr,
                                                 TranLow* dqcoeff_ptr, int log_scale, bool highbd) {
    const int32x4_t v_sign = vshrq_n_s32(v_coeff, 31);
    // SQDMULH applies the two quantizer shifts using the pre-scaled multipliers.
    // The weighted input is below 2^27 and the first sum below 2^28, so neither product saturates.
    int32x4_t v_q = vaddq_s32(v_abs, v_round);
    if (!highbd) {
        v_q = vminq_s32(v_q, vdupq_n_s32(32767));
    }
    // Zero the below-ZBIN lanes once, here; the zeros propagate through the two-step quant to qcoeff and
    // dqcoeff, so no separate output masking is needed.
    v_q                      = vbicq_s32(v_q, vreinterpretq_s32_u32(v_below));
    const int32x4_t v_q_wt   = vmulq_s32(v_q, v_qm);
    const int32x4_t v_step1  = vqdmulhq_s32(v_q_wt, v_quant_scl);
    const int32x4_t v_q2     = vaddq_s32(v_step1, v_q_wt);
    int32x4_t       v_qcoeff = vqdmulhq_s32(v_q2, v_qshift_scl);

    // Round the matrix weight before multiplying by the quantized coefficient.
    int32x4_t v_dqf     = vmulq_s32(v_dequant, v_iqm);
    v_dqf               = vrshrq_n_s32(v_dqf, AOM_QM_BITS);
    int32x4_t v_dqcoeff = vshlq_s32(vmulq_s32(v_qcoeff, v_dqf), vdupq_n_s32(-log_scale));

    // Per-lane nonzero mask (abs_qcoeff != 0; below-ZBIN lanes excluded), scanned by the caller for the EOB.
    const uint32x4_t v_nz = vbicq_u32(vmvnq_u32(vceqzq_s32(v_qcoeff)), v_below);

    v_qcoeff  = vsubq_s32(veorq_s32(v_qcoeff, v_sign), v_sign);
    v_dqcoeff = vsubq_s32(veorq_s32(v_dqcoeff, v_sign), v_sign);
    vst1q_s32(qcoeff_ptr, v_qcoeff);
    vst1q_s32(dqcoeff_ptr, v_dqcoeff);
    return v_nz;
}

static AOM_FORCE_INLINE void quantize_qm(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                         const int16_t* round_ptr, const int16_t* quant_ptr,
                                         const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                         const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* iscan,
                                         const QmVal* qm_ptr, const QmVal* iqm_ptr, int log_scale, bool highbd) {
    assert(qm_ptr != NULL && iqm_ptr != NULL);
    assert(n_coeffs >= 16 && (n_coeffs & 7) == 0);

    // The fast quantizer omits the first multiply and supplies no quant_shift.
    const bool     fp      = quant_shift_ptr == NULL;
    const int      shift_q = 16 - log_scale + AOM_QM_BITS;
    const int32_t  rnd_dc  = ROUND_POWER_OF_TWO(round_ptr[0], log_scale);
    const int32_t  rnd_ac  = ROUND_POWER_OF_TWO(round_ptr[1], log_scale);
    const int32_t  zbn_dc  = fp ? dequant_ptr[0] << (AOM_QM_BITS - 1 - log_scale)
                                : ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale) << AOM_QM_BITS;
    const int32_t  zbn_ac  = fp ? dequant_ptr[1] << (AOM_QM_BITS - 1 - log_scale)
                                : ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale) << AOM_QM_BITS;
    const int16_t* mul     = fp ? quant_ptr : quant_shift_ptr;

    const int32x4_t v_round_ac    = vdupq_n_s32(rnd_ac);
    const int32x4_t v_quant_ac    = vdupq_n_s32(fp ? 0 : quant_ptr[1]);
    const int32x4_t v_qshift_ac   = vdupq_n_s32(mul[1]);
    const int32x4_t v_dequant_ac  = vdupq_n_s32(dequant_ptr[1]);
    const int32x4_t v_zbin_thr_ac = vdupq_n_s32(zbn_ac);
    // quant << 15 and quant_shift << (31 - shift_q) are loop-invariant; precompute them once.
    const int       qsh             = 31 - shift_q;
    const int32x4_t v_quant_scl_ac  = vshlq_s32(v_quant_ac, vdupq_n_s32(15));
    const int32x4_t v_qshift_scl_ac = vshlq_s32(v_qshift_ac, vdupq_n_s32(qsh));

    int32x4_t v_round_lo      = dc_ac_s32(rnd_dc, rnd_ac);
    int32x4_t v_quant_lo      = fp ? vdupq_n_s32(0) : dc_ac_s32(quant_ptr[0], quant_ptr[1]);
    int32x4_t v_qshift_lo     = dc_ac_s32(mul[0], mul[1]);
    int32x4_t v_dequant_lo    = dc_ac_s32(dequant_ptr[0], dequant_ptr[1]);
    int32x4_t v_zbin_thr_lo   = dc_ac_s32(zbn_dc, zbn_ac);
    int32x4_t v_quant_scl_lo  = vshlq_s32(v_quant_lo, vdupq_n_s32(15));
    int32x4_t v_qshift_scl_lo = vshlq_s32(v_qshift_lo, vdupq_n_s32(qsh));

    int16x8_t v_eobmax = vdupq_n_s16(-1);
    for (intptr_t i = 0; i < n_coeffs; i += 8) {
        const int32x4_t  coeff_lo = vld1q_s32(coeff_ptr + i);
        const int32x4_t  coeff_hi = vld1q_s32(coeff_ptr + i + 4);
        const int32x4_t  abs_lo = vabsq_s32(coeff_lo), abs_hi = vabsq_s32(coeff_hi);
        const uint16x8_t v_qm     = vmovl_u8(vld1_u8(qm_ptr + i));
        const int32x4_t  v_qm_lo  = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_qm)));
        const int32x4_t  v_qm_hi  = vreinterpretq_s32_u32(vmovl_high_u16(v_qm));
        const uint32x4_t below_lo = vcgtq_s32(v_zbin_thr_lo, vmulq_s32(abs_lo, v_qm_lo));
        const uint32x4_t below_hi = vcgtq_s32(v_zbin_thr_ac, vmulq_s32(abs_hi, v_qm_hi));
        // Eight below-threshold coefficients cannot affect EOB. Skip inverse-matrix
        // loads and scan tracking as well as the quantization and dequantization math.
        if (vminvq_u32(vandq_u32(below_lo, below_hi)) == UINT32_MAX) {
            vst1q_s32(qcoeff_ptr + i, vdupq_n_s32(0));
            vst1q_s32(qcoeff_ptr + i + 4, vdupq_n_s32(0));
            vst1q_s32(dqcoeff_ptr + i, vdupq_n_s32(0));
            vst1q_s32(dqcoeff_ptr + i + 4, vdupq_n_s32(0));
        } else {
            const uint16x8_t v_iqm     = vmovl_u8(vld1_u8(iqm_ptr + i));
            const int32x4_t  v_iqm_lo  = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_iqm)));
            const int32x4_t  v_iqm_hi  = vreinterpretq_s32_u32(vmovl_high_u16(v_iqm));
            const uint32x4_t nz_lo     = quantize_qm_4(coeff_lo,
                                                   abs_lo,
                                                   below_lo,
                                                   v_qm_lo,
                                                   v_iqm_lo,
                                                   v_round_lo,
                                                   v_quant_scl_lo,
                                                   v_qshift_scl_lo,
                                                   v_dequant_lo,
                                                   qcoeff_ptr + i,
                                                   dqcoeff_ptr + i,
                                                   log_scale,
                                                   highbd);
            const uint32x4_t nz_hi     = quantize_qm_4(coeff_hi,
                                                   abs_hi,
                                                   below_hi,
                                                   v_qm_hi,
                                                   v_iqm_hi,
                                                   v_round_ac,
                                                   v_quant_scl_ac,
                                                   v_qshift_scl_ac,
                                                   v_dequant_ac,
                                                   qcoeff_ptr + i + 4,
                                                   dqcoeff_ptr + i + 4,
                                                   log_scale,
                                                   highbd);
            const uint16x8_t v_nz_mask = vcombine_u16(vmovn_u32(nz_lo), vmovn_u32(nz_hi));
            v_eobmax                   = get_max_lane_eob(iscan + i, v_eobmax, v_nz_mask);
        }
        v_round_lo      = v_round_ac;
        v_quant_scl_lo  = v_quant_scl_ac;
        v_qshift_scl_lo = v_qshift_scl_ac;
        v_dequant_lo    = v_dequant_ac;
        v_zbin_thr_lo   = v_zbin_thr_ac;
    }
    *eob_ptr = get_max_eob(v_eobmax);
}

void svt_av1_quantize_fp_qm_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                 const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                 TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr,
                                 const QmVal* iqm_ptr, int16_t log_scale) {
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)scan;
    quantize_qm(coeff_ptr,
                n_coeffs,
                NULL,
                round_ptr,
                quant_ptr,
                NULL,
                qcoeff_ptr,
                dqcoeff_ptr,
                dequant_ptr,
                eob_ptr,
                iscan,
                qm_ptr,
                iqm_ptr,
                log_scale,
                /*highbd=*/false);
}

void svt_av1_highbd_quantize_fp_qm_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                        const int16_t* round_ptr, const int16_t* quant_ptr,
                                        const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                        const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan,
                                        const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                                        int16_t log_scale) {
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)scan;
    quantize_qm(coeff_ptr,
                n_coeffs,
                NULL,
                round_ptr,
                quant_ptr,
                NULL,
                qcoeff_ptr,
                dqcoeff_ptr,
                dequant_ptr,
                eob_ptr,
                iscan,
                qm_ptr,
                iqm_ptr,
                log_scale,
                /*highbd=*/true);
}

void svt_av1_quantize_b_qm_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr,
                                const QmVal* iqm_ptr, const int32_t log_scale) {
    (void)scan;
    quantize_qm(coeff_ptr,
                n_coeffs,
                zbin_ptr,
                round_ptr,
                quant_ptr,
                quant_shift_ptr,
                qcoeff_ptr,
                dqcoeff_ptr,
                dequant_ptr,
                eob_ptr,
                iscan,
                qm_ptr,
                iqm_ptr,
                log_scale,
                /*highbd=*/false);
}

void svt_av1_highbd_quantize_b_qm_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                       const int16_t* round_ptr, const int16_t* quant_ptr,
                                       const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                       const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan,
                                       const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                                       const int32_t log_scale) {
    (void)scan;
    quantize_qm(coeff_ptr,
                n_coeffs,
                zbin_ptr,
                round_ptr,
                quant_ptr,
                quant_shift_ptr,
                qcoeff_ptr,
                dqcoeff_ptr,
                dequant_ptr,
                eob_ptr,
                iscan,
                qm_ptr,
                iqm_ptr,
                log_scale,
                /*highbd=*/true);
}

// Quantizes 8 coefficients whose zbin test is in cond (a lane failing it quantizes to 0); returns the nonzero mask.
static AOM_FORCE_INLINE uint16x8_t quantize_b_8(int16x8_t coeff, int16x8_t abs, uint16x8_t cond, int16x8_t round,
                                                int16x8_t dequant, int16x8_t quant, int16x8_t neg_shift,
                                                TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int log_scale) {
    int16x8_t coeff_sign = vreinterpretq_s16_u16(vcltzq_s16(coeff));

    int16x8_t tmp = vqaddq_s16(abs, round);
    tmp           = vsraq_n_s16(tmp, vqdmulhq_s16(tmp, quant), 1);
    tmp           = vshlq_s16(tmp, neg_shift);
    tmp           = vandq_s16(tmp, vreinterpretq_s16_u16(cond));

    int16x8_t qcoeff = vsubq_s16(veorq_s16(tmp, coeff_sign), coeff_sign);
    store_s16q_to_tran_low(qcoeff_ptr, qcoeff);

    int16x8_t dqcoeff;
    if (log_scale == 0) {
        dqcoeff = vmulq_s16(qcoeff, dequant);
    } else {
        // Shift the product right by log_scale; for log_scale 2 the low bits of its high half fill the top bits.
        const uint16x8_t prod = vreinterpretq_u16_s16(vmulq_s16(tmp, dequant));
        if (log_scale == 1) {
            dqcoeff = vreinterpretq_s16_u16(vshrq_n_u16(prod, 1));
        } else {
            dqcoeff = vorrq_s16(vshlq_n_s16(vqdmulhq_s16(tmp, dequant), 13),
                                vreinterpretq_s16_u16(vshrq_n_u16(prod, 2)));
        }
        dqcoeff = vsubq_s16(veorq_s16(dqcoeff, coeff_sign), coeff_sign);
    }
    store_s16q_to_tran_low(dqcoeff_ptr, dqcoeff);

    return vtstq_s16(qcoeff, qcoeff);
}

static AOM_FORCE_INLINE int16x8_t update_eobmax(int16x8_t eobmax, uint16x8_t nz_mask, const int16_t* iscan) {
    return vbslq_s16(nz_mask, vmaxq_s16(vld1q_s16(iscan), eobmax), eobmax);
}

// Coefficients are in raster order, so the nonzero ones cluster in the first columns of the first rows: each
// 16-coefficient group is tested at once and an all-zero group (most of them) is only zero-filled.
static AOM_FORCE_INLINE void aom_quantize_b_helper_group_neon(const TranLow* coeff_ptr, intptr_t n_coeffs,
                                                              const int16_t* zbin_ptr, const int16_t* round_ptr,
                                                              const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                                              TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                                              const int16_t* dequant_ptr, uint16_t* eob_ptr,
                                                              const int16_t* iscan, const int log_scale) {
    const int zbins[2]  = {ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale), ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale)};
    const int rounds[2] = {ROUND_POWER_OF_TWO(round_ptr[0], log_scale), ROUND_POWER_OF_TWO(round_ptr[1], log_scale)};

    // The shift path is valid only because quant_shift is a power of two.
    assert(quant_shift_ptr[0] == (1 << svt_ctz((unsigned)quant_shift_ptr[0])));
    assert(quant_shift_ptr[1] == (1 << svt_ctz((unsigned)quant_shift_ptr[1])));
    const int16x8_t v_zbins     = vdupq_n_s16(zbins[1]);
    const int16x8_t v_round     = vdupq_n_s16(rounds[1]);
    const int16x8_t v_dequant   = vdupq_n_s16(dequant_ptr[1]);
    const int16x8_t v_quant     = vdupq_n_s16(quant_ptr[1]);
    const int16x8_t v_neg_shift = vdupq_n_s16((int16_t)(svt_ctz((unsigned)quant_shift_ptr[1]) - (16 - log_scale)));
    // DC in lane 0 of the first group
    const int16x8_t v_zbins0     = vsetq_lane_s16(zbins[0], v_zbins, 0);
    const int16x8_t v_round0     = vsetq_lane_s16(rounds[0], v_round, 0);
    const int16x8_t v_dequant0   = vsetq_lane_s16(dequant_ptr[0], v_dequant, 0);
    const int16x8_t v_quant0     = vsetq_lane_s16(quant_ptr[0], v_quant, 0);
    const int16x8_t v_neg_shift0 = vsetq_lane_s16(
        (int16_t)(svt_ctz((unsigned)quant_shift_ptr[0]) - (16 - log_scale)), v_neg_shift, 0);

    int16x8_t v_eobmax = vdupq_n_s16(-1);
    for (intptr_t i = 0; i < n_coeffs; i += 16) {
        const int16x8_t  v_coeff0 = load_tran_low_to_s16q(coeff_ptr + i);
        const int16x8_t  v_coeff1 = load_tran_low_to_s16q(coeff_ptr + i + 8);
        const int16x8_t  v_abs0   = vabsq_s16(v_coeff0);
        const int16x8_t  v_abs1   = vabsq_s16(v_coeff1);
        const uint16x8_t v_cond0  = vcgeq_s16(v_abs0, i ? v_zbins : v_zbins0);
        const uint16x8_t v_cond1  = vcgeq_s16(v_abs1, v_zbins);

        if (!vmaxvq_u16(vorrq_u16(v_cond0, v_cond1))) {
            store_s16q_to_tran_low(qcoeff_ptr + i, vdupq_n_s16(0));
            store_s16q_to_tran_low(qcoeff_ptr + i + 8, vdupq_n_s16(0));
            store_s16q_to_tran_low(dqcoeff_ptr + i, vdupq_n_s16(0));
            store_s16q_to_tran_low(dqcoeff_ptr + i + 8, vdupq_n_s16(0));
            continue;
        }
        if (vmaxvq_u16(v_cond0)) {
            const uint16x8_t v_nz0 = i ? quantize_b_8(v_coeff0,
                                                      v_abs0,
                                                      v_cond0,
                                                      v_round,
                                                      v_dequant,
                                                      v_quant,
                                                      v_neg_shift,
                                                      qcoeff_ptr + i,
                                                      dqcoeff_ptr + i,
                                                      log_scale)
                                       : quantize_b_8(v_coeff0,
                                                      v_abs0,
                                                      v_cond0,
                                                      v_round0,
                                                      v_dequant0,
                                                      v_quant0,
                                                      v_neg_shift0,
                                                      qcoeff_ptr,
                                                      dqcoeff_ptr,
                                                      log_scale);
            v_eobmax               = update_eobmax(v_eobmax, v_nz0, iscan + i);
        } else {
            store_s16q_to_tran_low(qcoeff_ptr + i, vdupq_n_s16(0));
            store_s16q_to_tran_low(dqcoeff_ptr + i, vdupq_n_s16(0));
        }
        if (vmaxvq_u16(v_cond1)) {
            const uint16x8_t v_nz1 = quantize_b_8(v_coeff1,
                                                  v_abs1,
                                                  v_cond1,
                                                  v_round,
                                                  v_dequant,
                                                  v_quant,
                                                  v_neg_shift,
                                                  qcoeff_ptr + i + 8,
                                                  dqcoeff_ptr + i + 8,
                                                  log_scale);
            v_eobmax               = update_eobmax(v_eobmax, v_nz1, iscan + i + 8);
        } else {
            store_s16q_to_tran_low(qcoeff_ptr + i + 8, vdupq_n_s16(0));
            store_s16q_to_tran_low(dqcoeff_ptr + i + 8, vdupq_n_s16(0));
        }
    }
    *eob_ptr = vmaxvq_s16(v_eobmax) + 1;
}

void svt_aom_quantize_b_neon(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                             const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                             TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr, uint16_t* eob_ptr,
                             const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                             const int log_scale) {
    assert(qm_ptr == NULL);
    assert(iqm_ptr == NULL);
    (void)scan;
    (void)qm_ptr;
    (void)iqm_ptr;

    // log_scale for AV1 encoder can be only 0, 1, 2
    switch (log_scale) {
    case 0: {
        aom_quantize_b_helper_group_neon(coeff_ptr,
                                         n_coeffs,
                                         zbin_ptr,
                                         round_ptr,
                                         quant_ptr,
                                         quant_shift_ptr,
                                         qcoeff_ptr,
                                         dqcoeff_ptr,
                                         dequant_ptr,
                                         eob_ptr,
                                         iscan,
                                         0);
        break;
    }
    case 1: {
        aom_quantize_b_helper_group_neon(coeff_ptr,
                                         n_coeffs,
                                         zbin_ptr,
                                         round_ptr,
                                         quant_ptr,
                                         quant_shift_ptr,
                                         qcoeff_ptr,
                                         dqcoeff_ptr,
                                         dequant_ptr,
                                         eob_ptr,
                                         iscan,
                                         1);
        break;
    }
    default: {
        aom_quantize_b_helper_group_neon(coeff_ptr,
                                         n_coeffs,
                                         zbin_ptr,
                                         round_ptr,
                                         quant_ptr,
                                         quant_shift_ptr,
                                         qcoeff_ptr,
                                         dqcoeff_ptr,
                                         dequant_ptr,
                                         eob_ptr,
                                         iscan,
                                         2);
        break;
    }
    }
}

int32_t svt_av1_compute_cul_level_neon(const int16_t* const scan, const int32_t* const quant_coeff, int32_t eob,
                                       int32_t n_coeffs) {
    if (eob * 12 < n_coeffs || n_coeffs % 16) {
        return svt_av1_compute_cul_level_c(scan, quant_coeff, eob, n_coeffs);
    }

    // Only the capped sum matters. Dense blocks often reach it in the first 16 coefficients.
    int sum = 0;
    for (int i = 0; i < n_coeffs && sum < COEFF_CONTEXT_MASK; i += 16) {
        sum += svt_aom_satd_neon(quant_coeff + i, 16);
    }
    return sum;
}

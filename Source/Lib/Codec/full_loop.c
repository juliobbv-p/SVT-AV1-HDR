/*
* Copyright(c) 2019 Intel Corporation
* Copyright (c) 2016, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 3-Clause Clear License and
* the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/

#include "qm_psnr.h"
#include "definitions.h"
#include "full_loop.h"
#include "enc_intra_prediction.h"
#include "pcs.h"
#include "rd_cost.h"
#include "aom_dsp_rtcd.h"
#include "sequence_control_set.h"
#include "utility.h"
#include "ac_bias.h"
#if defined(ARCH_AARCH64)
#include <arm_neon.h>
#endif

const int av1_get_tx_scale_tab[TX_SIZES_ALL] = {0, 0, 0, 1, 2, 0, 0, 0, 0, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1};

void svt_aom_residual_kernel(uint8_t* input, uint32_t input_offset, uint32_t input_stride, uint8_t* pred,
                             uint32_t pred_offset, uint32_t pred_stride, int16_t* residual, uint32_t residual_offset,
                             uint32_t residual_stride, bool hbd, uint32_t area_width, uint32_t area_height);
uint64_t svt_spatial_full_distortion_ssim_kernel(uint8_t* input, uint32_t input_offset, uint32_t input_stride,
                                                 uint8_t* recon, int32_t recon_offset, uint32_t recon_stride,
                                                 uint32_t area_width, uint32_t area_height, bool hbd, double ac_bias);

void svt_aom_quantize_b_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                          const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                          TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr, uint16_t* eob_ptr,
                          const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                          const int32_t log_scale) {
    const int32_t zbins[2]  = {ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale), ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale)};
    const int32_t nzbins[2] = {zbins[0] * -1, zbins[1] * -1};
    intptr_t      non_zero_count = n_coeffs, eob = -1;
    (void)iscan;

    memset(qcoeff_ptr, 0, n_coeffs * sizeof(*qcoeff_ptr));
    memset(dqcoeff_ptr, 0, n_coeffs * sizeof(*dqcoeff_ptr));

    // Pre-scan pass
    for (intptr_t i = n_coeffs - 1; i >= 0; i--) {
        const int32_t rc    = scan[i];
        const QmVal   wt    = qm_ptr != NULL ? qm_ptr[rc] : (1 << AOM_QM_BITS);
        const int32_t coeff = coeff_ptr[rc] * wt;

        if (coeff < (zbins[rc != 0] * (1 << AOM_QM_BITS)) && coeff > (nzbins[rc != 0] * (1 << AOM_QM_BITS))) {
            non_zero_count--;
        } else {
            break;
        }
    }

    // Quantization pass: All coefficients with index >= zero_flag are
    // skippable. Note: zero_flag can be zero.
    for (intptr_t i = 0; i < non_zero_count; i++) {
        const int32_t rc         = scan[i];
        const int32_t coeff      = coeff_ptr[rc];
        const int     coeff_sign = coeff < 0 ? -1 : 0;
        const int32_t abs_coeff  = (coeff ^ coeff_sign) - coeff_sign;

        const QmVal wt = qm_ptr != NULL ? qm_ptr[rc] : (1 << AOM_QM_BITS);
        if (abs_coeff * wt >= (zbins[rc != 0] << AOM_QM_BITS)) {
            int64_t tmp = clamp(abs_coeff + ROUND_POWER_OF_TWO(round_ptr[rc != 0], log_scale), INT16_MIN, INT16_MAX);
            tmp *= wt;
            int32_t tmp32         = (int32_t)(((((tmp * quant_ptr[rc != 0]) >> 16) + tmp) * quant_shift_ptr[rc != 0]) >>
                                              (16 - log_scale + AOM_QM_BITS)); // quantization
            qcoeff_ptr[rc]        = (tmp32 ^ coeff_sign) - coeff_sign;
            const int32_t iwt     = iqm_ptr != NULL ? iqm_ptr[rc] : (1 << AOM_QM_BITS);
            const int32_t dequant = (dequant_ptr[rc != 0] * iwt + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
            const TranLow abs_dqcoeff = (tmp32 * dequant) >> log_scale;
            dqcoeff_ptr[rc]           = (TranLow)((abs_dqcoeff ^ coeff_sign) - coeff_sign);

            if (tmp32) {
                eob = i;
            }
        }
    }
    *eob_ptr = (uint16_t)(eob + 1);
}

void svt_aom_highbd_quantize_b_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                 const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                 TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr,
                                 const QmVal* iqm_ptr, const int32_t log_scale) {
    intptr_t eob = -1;
    (void)iscan;

    memset(qcoeff_ptr, 0, n_coeffs * sizeof(*qcoeff_ptr));
    memset(dqcoeff_ptr, 0, n_coeffs * sizeof(*dqcoeff_ptr));

    const int32_t zbins[2]  = {ROUND_POWER_OF_TWO(zbin_ptr[0], log_scale), ROUND_POWER_OF_TWO(zbin_ptr[1], log_scale)};
    const int32_t nzbins[2] = {zbins[0] * -1, zbins[1] * -1};
    intptr_t      idx_arr[4096];
    int           idx = 0;
    // Pre-scan pass
    for (intptr_t i = 0; i < n_coeffs; i++) {
        const int32_t rc    = scan[i];
        const QmVal   wt    = qm_ptr != NULL ? qm_ptr[rc] : (1 << AOM_QM_BITS);
        const int32_t coeff = coeff_ptr[rc] * wt;

        // If the coefficient is out of the base ZBIN range, keep it for
        // quantization.
        if (coeff >= (zbins[rc != 0] * (1 << AOM_QM_BITS)) || coeff <= (nzbins[rc != 0] * (1 << AOM_QM_BITS))) {
            idx_arr[idx++] = i;
        }
    }

    // Quantization pass: only process the coefficients selected in
    // pre-scan pass. Note: idx can be zero.
    for (int i = 0; i < idx; i++) {
        const int32_t rc          = scan[idx_arr[i]];
        const int32_t coeff       = coeff_ptr[rc];
        const int     coeff_sign  = coeff < 0 ? -1 : 0;
        const QmVal   wt          = qm_ptr != NULL ? qm_ptr[rc] : (1 << AOM_QM_BITS);
        const QmVal   iwt         = iqm_ptr != NULL ? iqm_ptr[rc] : (1 << AOM_QM_BITS);
        const int32_t abs_coeff   = (coeff ^ coeff_sign) - coeff_sign;
        const int64_t tmp1        = abs_coeff + ROUND_POWER_OF_TWO(round_ptr[rc != 0], log_scale);
        const int64_t tmpw        = tmp1 * wt;
        const int64_t tmp2        = ((tmpw * quant_ptr[rc != 0]) >> 16) + tmpw;
        const int32_t abs_qcoeff  = (int32_t)((tmp2 * quant_shift_ptr[rc != 0]) >> (16 - log_scale + AOM_QM_BITS));
        qcoeff_ptr[rc]            = (TranLow)((abs_qcoeff ^ coeff_sign) - coeff_sign);
        int32_t       dequant     = (dequant_ptr[rc != 0] * iwt + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
        const TranLow abs_dqcoeff = (abs_qcoeff * dequant) >> log_scale;
        dqcoeff_ptr[rc]           = (TranLow)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
        if (abs_qcoeff) {
            eob = idx_arr[i];
        }
    }

    *eob_ptr = (uint16_t)(eob + 1);
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
void svt_av1_highbd_quantize_b_facade(const TranLow* coeff_ptr, intptr_t n_coeffs, const MacroblockPlane* p,
                                      TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, uint16_t* eob_ptr, const ScanOrder* sc,
                                      const QuantParam* qparam) {
    const QmVal* qm_ptr  = qparam->qmatrix;
    const QmVal* iqm_ptr = qparam->iqmatrix;
    if (qm_ptr || iqm_ptr) {
        svt_av1_highbd_quantize_b_qm(coeff_ptr,
                                     n_coeffs,
                                     p->zbin_qtx,
                                     p->round_qtx,
                                     p->quant_qtx,
                                     p->quant_shift_qtx,
                                     qcoeff_ptr,
                                     dqcoeff_ptr,
                                     p->dequant_qtx,
                                     eob_ptr,
                                     sc->scan,
                                     sc->iscan,
                                     qm_ptr,
                                     iqm_ptr,
                                     qparam->log_scale);
    } else {
        svt_aom_highbd_quantize_b(coeff_ptr,
                                  n_coeffs,
                                  p->zbin_qtx,
                                  p->round_qtx,
                                  p->quant_qtx,
                                  p->quant_shift_qtx,
                                  qcoeff_ptr,
                                  dqcoeff_ptr,
                                  p->dequant_qtx,
                                  eob_ptr,
                                  sc->scan,
                                  sc->iscan,
                                  NULL,
                                  NULL,
                                  qparam->log_scale);
    }
    assert(qparam->log_scale <= 2);
}
#endif

static void av1_quantize_b_facade_ii(const TranLow* coeff_ptr, intptr_t n_coeffs, const MacroblockPlane* p,
                                     TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, uint16_t* eob_ptr, const ScanOrder* sc,
                                     const QuantParam* qparam) {
    const QmVal* qm_ptr  = qparam->qmatrix;
    const QmVal* iqm_ptr = qparam->iqmatrix;
    if (qm_ptr || iqm_ptr) {
        svt_av1_quantize_b_qm(coeff_ptr,
                              n_coeffs,
                              p->zbin_qtx,
                              p->round_qtx,
                              p->quant_qtx,
                              p->quant_shift_qtx,
                              qcoeff_ptr,
                              dqcoeff_ptr,
                              p->dequant_qtx,
                              eob_ptr,
                              sc->scan,
                              sc->iscan,
                              qm_ptr,
                              iqm_ptr,
                              qparam->log_scale);
    } else {
        svt_aom_quantize_b(coeff_ptr,
                           n_coeffs,
                           p->zbin_qtx,
                           p->round_qtx,
                           p->quant_qtx,
                           p->quant_shift_qtx,
                           qcoeff_ptr,
                           dqcoeff_ptr,
                           p->dequant_qtx,
                           eob_ptr,
                           sc->scan,
                           sc->iscan,
                           NULL,
                           NULL,
                           qparam->log_scale);
    }
    assert(qparam->log_scale <= 2);
}

static void quantize_fp_helper_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                 const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                 TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr,
                                 const QmVal* iqm_ptr, int log_scale) {
    int       i, eob = -1;
    const int rounding[2] = {ROUND_POWER_OF_TWO(round_ptr[0], log_scale), ROUND_POWER_OF_TWO(round_ptr[1], log_scale)};
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)iscan;

    memset(qcoeff_ptr, 0, n_coeffs * sizeof(*qcoeff_ptr));
    memset(dqcoeff_ptr, 0, n_coeffs * sizeof(*dqcoeff_ptr));

    if (qm_ptr == NULL && iqm_ptr == NULL) {
        for (i = 0; i < n_coeffs; i++) {
            const int     rc         = scan[i];
            const int32_t thresh     = (int32_t)(dequant_ptr[rc != 0]);
            const int     coeff      = coeff_ptr[rc];
            const int     coeff_sign = coeff < 0 ? -1 : 0;
            int64_t       abs_coeff  = (coeff ^ coeff_sign) - coeff_sign;
            int           tmp32      = 0;
            if ((abs_coeff << (1 + log_scale)) >= thresh) {
                abs_coeff = clamp64(abs_coeff + rounding[rc != 0], INT16_MIN, INT16_MAX);
                tmp32     = (int)((abs_coeff * quant_ptr[rc != 0]) >> (16 - log_scale));
                if (tmp32) {
                    qcoeff_ptr[rc]            = (tmp32 ^ coeff_sign) - coeff_sign;
                    const TranLow abs_dqcoeff = (tmp32 * dequant_ptr[rc != 0]) >> log_scale;
                    dqcoeff_ptr[rc]           = (abs_dqcoeff ^ coeff_sign) - coeff_sign;
                }
            }
            if (tmp32) {
                eob = i;
            }
        }
    } else {
        // Quantization pass: All coefficients with index >= zero_flag are
        // skippable. Note: zero_flag can be zero.
        for (i = 0; i < n_coeffs; i++) {
            const int   rc         = scan[i];
            const int   coeff      = coeff_ptr[rc];
            const QmVal wt         = qm_ptr ? qm_ptr[rc] : (1 << AOM_QM_BITS);
            const QmVal iwt        = iqm_ptr ? iqm_ptr[rc] : (1 << AOM_QM_BITS);
            const int   dequant    = (dequant_ptr[rc != 0] * iwt + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
            const int   coeff_sign = coeff < 0 ? -1 : 0;
            int64_t     abs_coeff  = (coeff ^ coeff_sign) - coeff_sign;
            int         tmp32      = 0;
            if (abs_coeff * wt >= (dequant_ptr[rc != 0] << (AOM_QM_BITS - (1 + log_scale)))) {
                abs_coeff += rounding[rc != 0];
                abs_coeff      = clamp64(abs_coeff, INT16_MIN, INT16_MAX);
                tmp32          = (int)((abs_coeff * wt * quant_ptr[rc != 0]) >> (16 - log_scale + AOM_QM_BITS));
                qcoeff_ptr[rc] = (tmp32 ^ coeff_sign) - coeff_sign;
                const TranLow abs_dqcoeff = (tmp32 * dequant) >> log_scale;
                dqcoeff_ptr[rc]           = (abs_dqcoeff ^ coeff_sign) - coeff_sign;
            }

            if (tmp32) {
                eob = i;
            }
        }
    }
    *eob_ptr = eob + 1;
}

void svt_av1_quantize_fp_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                           const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                           TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr, uint16_t* eob_ptr,
                           const int16_t* scan, const int16_t* iscan) {
    quantize_fp_helper_c(coeff_ptr,
                         n_coeffs,
                         zbin_ptr,
                         round_ptr,
                         quant_ptr,
                         quant_shift_ptr,
                         qcoeff_ptr,
                         dqcoeff_ptr,
                         dequant_ptr,
                         eob_ptr,
                         scan,
                         iscan,
                         NULL,
                         NULL,
                         0);
}

void svt_av1_quantize_fp_qm_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                              const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                              TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr, uint16_t* eob_ptr,
                              const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                              int16_t log_scale) {
    quantize_fp_helper_c(coeff_ptr,
                         n_coeffs,
                         zbin_ptr,
                         round_ptr,
                         quant_ptr,
                         quant_shift_ptr,
                         qcoeff_ptr,
                         dqcoeff_ptr,
                         dequant_ptr,
                         eob_ptr,
                         scan,
                         iscan,
                         qm_ptr,
                         iqm_ptr,
                         log_scale);
}

static void highbd_quantize_fp_helper_c(const TranLow* coeff_ptr, intptr_t count, const int16_t* zbin_ptr,
                                        const int16_t* round_ptr, const int16_t* quant_ptr,
                                        const int16_t* quant_shift_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr,
                                        const int16_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan,
                                        const int16_t* iscan, const QmVal* qm_ptr, const QmVal* iqm_ptr,
                                        int16_t log_scale) {
    int       i;
    int       eob   = -1;
    const int shift = 16 - log_scale;
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)iscan;

    if (qm_ptr || iqm_ptr) {
        // Quantization pass: All coefficients with index >= zero_flag are
        // skippable. Note: zero_flag can be zero.
        for (i = 0; i < count; i++) {
            const int     rc         = scan[i];
            const int     coeff      = coeff_ptr[rc];
            const QmVal   wt         = qm_ptr != NULL ? qm_ptr[rc] : (1 << AOM_QM_BITS);
            const QmVal   iwt        = iqm_ptr != NULL ? iqm_ptr[rc] : (1 << AOM_QM_BITS);
            const int     dequant    = (dequant_ptr[rc != 0] * iwt + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
            const int     coeff_sign = coeff < 0 ? -1 : 0;
            const int64_t abs_coeff  = (coeff ^ coeff_sign) - coeff_sign;
            if (abs_coeff * wt >= (dequant_ptr[rc != 0] << (AOM_QM_BITS - (1 + log_scale)))) {
                const int64_t tmp         = abs_coeff + ROUND_POWER_OF_TWO(round_ptr[rc != 0], log_scale);
                const int     abs_qcoeff  = (int)((tmp * quant_ptr[rc != 0] * wt) >> (shift + AOM_QM_BITS));
                qcoeff_ptr[rc]            = (TranLow)((abs_qcoeff ^ coeff_sign) - coeff_sign);
                const TranLow abs_dqcoeff = (abs_qcoeff * dequant) >> log_scale;
                dqcoeff_ptr[rc]           = (TranLow)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
                if (abs_qcoeff) {
                    eob = i;
                }
            } else {
                qcoeff_ptr[rc]  = 0;
                dqcoeff_ptr[rc] = 0;
            }
        }
    } else {
        const int log_scaled_round_arr[2] = {
            ROUND_POWER_OF_TWO(round_ptr[0], log_scale),
            ROUND_POWER_OF_TWO(round_ptr[1], log_scale),
        };
        for (i = 0; i < count; i++) {
            const int rc               = scan[i];
            const int coeff            = coeff_ptr[rc];
            const int rc01             = (rc != 0);
            const int coeff_sign       = coeff < 0 ? -1 : 0;
            const int abs_coeff        = (coeff ^ coeff_sign) - coeff_sign;
            const int log_scaled_round = log_scaled_round_arr[rc01];
            if ((abs_coeff << (1 + log_scale)) >= dequant_ptr[rc01]) {
                const int     quant       = quant_ptr[rc01];
                const int     dequant     = dequant_ptr[rc01];
                const int64_t tmp         = (int64_t)abs_coeff + log_scaled_round;
                const int     abs_qcoeff  = (int)((tmp * quant) >> shift);
                qcoeff_ptr[rc]            = (TranLow)((abs_qcoeff ^ coeff_sign) - coeff_sign);
                const TranLow abs_dqcoeff = (abs_qcoeff * dequant) >> log_scale;
                if (abs_qcoeff) {
                    eob = i;
                }
                dqcoeff_ptr[rc] = (TranLow)((abs_dqcoeff ^ coeff_sign) - coeff_sign);
            } else {
                qcoeff_ptr[rc]  = 0;
                dqcoeff_ptr[rc] = 0;
            }
        }
    }
    *eob_ptr = eob + 1;
}

void svt_av1_highbd_quantize_fp_c(const TranLow* coeff_ptr, intptr_t count, const int16_t* zbin_ptr,
                                  const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                  TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                  uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, int16_t log_scale) {
    highbd_quantize_fp_helper_c(coeff_ptr,
                                count,
                                zbin_ptr,
                                round_ptr,
                                quant_ptr,
                                quant_shift_ptr,
                                qcoeff_ptr,
                                dqcoeff_ptr,
                                dequant_ptr,
                                eob_ptr,
                                scan,
                                iscan,
                                NULL,
                                NULL,
                                log_scale);
}

void svt_av1_quantize_fp_32x32_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                 const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                 TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan) {
    quantize_fp_helper_c(coeff_ptr,
                         n_coeffs,
                         zbin_ptr,
                         round_ptr,
                         quant_ptr,
                         quant_shift_ptr,
                         qcoeff_ptr,
                         dqcoeff_ptr,
                         dequant_ptr,
                         eob_ptr,
                         scan,
                         iscan,
                         NULL,
                         NULL,
                         1);
}

void svt_av1_quantize_fp_64x64_c(const TranLow* coeff_ptr, intptr_t n_coeffs, const int16_t* zbin_ptr,
                                 const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                 TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan) {
    quantize_fp_helper_c(coeff_ptr,
                         n_coeffs,
                         zbin_ptr,
                         round_ptr,
                         quant_ptr,
                         quant_shift_ptr,
                         qcoeff_ptr,
                         dqcoeff_ptr,
                         dequant_ptr,
                         eob_ptr,
                         scan,
                         iscan,
                         NULL,
                         NULL,
                         2);
}

void svt_av1_quantize_fp_facade(const TranLow* coeff_ptr, intptr_t n_coeffs, const MacroblockPlane* p,
                                TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, uint16_t* eob_ptr, const ScanOrder* sc,
                                const QuantParam* qparam) {
    const QmVal* qm_ptr  = qparam->qmatrix;
    const QmVal* iqm_ptr = qparam->iqmatrix;

    if (qm_ptr || iqm_ptr) {
        svt_av1_quantize_fp_qm(coeff_ptr,
                               n_coeffs,
                               p->zbin_qtx,
                               p->round_fp_qtx,
                               p->quant_fp_qtx,
                               p->quant_shift_qtx,
                               qcoeff_ptr,
                               dqcoeff_ptr,
                               p->dequant_qtx,
                               eob_ptr,
                               sc->scan,
                               sc->iscan,
                               qm_ptr,
                               iqm_ptr,
                               qparam->log_scale);
    } else {
        switch (qparam->log_scale) {
        case 0:
            svt_av1_quantize_fp(coeff_ptr,
                                n_coeffs,
                                p->zbin_qtx,
                                p->round_fp_qtx,
                                p->quant_fp_qtx,
                                p->quant_shift_qtx,
                                qcoeff_ptr,
                                dqcoeff_ptr,
                                p->dequant_qtx,
                                eob_ptr,
                                sc->scan,
                                sc->iscan);
            break;
        case 1:
            svt_av1_quantize_fp_32x32(coeff_ptr,
                                      n_coeffs,
                                      p->zbin_qtx,
                                      p->round_fp_qtx,
                                      p->quant_fp_qtx,
                                      p->quant_shift_qtx,
                                      qcoeff_ptr,
                                      dqcoeff_ptr,
                                      p->dequant_qtx,
                                      eob_ptr,
                                      sc->scan,
                                      sc->iscan);
            break;
        case 2:
            svt_av1_quantize_fp_64x64(coeff_ptr,
                                      n_coeffs,
                                      p->zbin_qtx,
                                      p->round_fp_qtx,
                                      p->quant_fp_qtx,
                                      p->quant_shift_qtx,
                                      qcoeff_ptr,
                                      dqcoeff_ptr,
                                      p->dequant_qtx,
                                      eob_ptr,
                                      sc->scan,
                                      sc->iscan);
            break;
        default:
            assert(0);
        }
    }
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
void svt_av1_highbd_quantize_fp_facade(const TranLow* coeff_ptr, intptr_t n_coeffs, const MacroblockPlane* p,
                                       TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, uint16_t* eob_ptr,
                                       const ScanOrder* sc, const QuantParam* qparam) {
    const QmVal* qm_ptr  = qparam->qmatrix;
    const QmVal* iqm_ptr = qparam->iqmatrix;
    if (qm_ptr != NULL && iqm_ptr != NULL) {
        svt_av1_highbd_quantize_fp_qm(coeff_ptr,
                                      n_coeffs,
                                      p->zbin_qtx,
                                      p->round_fp_qtx,
                                      p->quant_fp_qtx,
                                      p->quant_shift_qtx,
                                      qcoeff_ptr,
                                      dqcoeff_ptr,
                                      p->dequant_qtx,
                                      eob_ptr,
                                      sc->scan,
                                      sc->iscan,
                                      qm_ptr,
                                      iqm_ptr,
                                      qparam->log_scale);
    } else {
        svt_av1_highbd_quantize_fp(coeff_ptr,
                                   n_coeffs,
                                   p->zbin_qtx,
                                   p->round_fp_qtx,
                                   p->quant_fp_qtx,
                                   p->quant_shift_qtx,
                                   qcoeff_ptr,
                                   dqcoeff_ptr,
                                   p->dequant_qtx,
                                   eob_ptr,
                                   sc->scan,
                                   sc->iscan,
                                   qparam->log_scale);
    }
}
#endif

void svt_av1_highbd_quantize_fp_qm_c(const TranLow* coeff_ptr, intptr_t count, const int16_t* zbin_ptr,
                                     const int16_t* round_ptr, const int16_t* quant_ptr, const int16_t* quant_shift_ptr,
                                     TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, const int16_t* dequant_ptr,
                                     uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, const QmVal* qm_ptr,
                                     const QmVal* iqm_ptr, int16_t log_scale) {
    highbd_quantize_fp_helper_c(coeff_ptr,
                                count,
                                zbin_ptr,
                                round_ptr,
                                quant_ptr,
                                quant_shift_ptr,
                                qcoeff_ptr,
                                dqcoeff_ptr,
                                dequant_ptr,
                                eob_ptr,
                                scan,
                                iscan,
                                qm_ptr,
                                iqm_ptr,
                                log_scale);
}

static INLINE int get_lower_levels_ctx_general(int is_last, int scan_idx, int bwl, int height, const uint8_t* levels,
                                               int coeff_idx, TxSize tx_size, TxClass tx_class) {
    if (is_last) {
        if (scan_idx == 0) {
            return 0;
        }
        if (scan_idx <= (height << bwl) >> 3) {
            return 1;
        }
        if (scan_idx <= (height << bwl) >> 2) {
            return 2;
        }
        return 3;
    }
    return get_lower_levels_ctx(levels, coeff_idx, bwl, tx_size, tx_class);
}

static INLINE int32_t get_golomb_cost(int32_t abs_qc) {
    if (abs_qc >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
        const int32_t r      = abs_qc - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
        const int32_t length = get_msb(r) + 1;
        return av1_cost_literal(2 * length - 1);
    }
    return 0;
}

static INLINE int get_br_cost(TranLow level, const int* coeff_lps) {
    const int base_range = AOMMIN(level - 1 - NUM_BASE_LEVELS, COEFF_BASE_RANGE);
    return coeff_lps[base_range] + get_golomb_cost(level);
}

static INLINE int get_coeff_cost_general(int is_last, int ci, TranLow abs_qc, int sign, int coeff_ctx, int dc_sign_ctx,
                                         const LvMapCoeffCost* txb_costs, int bwl, TxClass tx_class,
                                         const uint8_t* levels) {
    int cost = 0;
    if (is_last) {
        cost += txb_costs->base_eob_cost[coeff_ctx][AOMMIN(abs_qc, 3) - 1];
    } else {
        cost += txb_costs->base_cost[coeff_ctx][AOMMIN(abs_qc, 3)];
    }
    // All callers invoke this only on the non-zero coeff path, so abs_qc != 0 always.
    if (ci == 0) {
        cost += txb_costs->dc_sign_cost[dc_sign_ctx][sign];
    } else {
        cost += av1_cost_literal(1);
    }
    if (abs_qc > NUM_BASE_LEVELS) {
        int br_ctx;
        if (is_last) {
            br_ctx = get_br_ctx_eob(ci, bwl, tx_class);
        } else {
            br_ctx = get_br_ctx(levels, ci, bwl, tx_class);
        }
        cost += get_br_cost(abs_qc, txb_costs->lps_cost[br_ctx]);
    }
    return cost;
}

void svt_aom_get_block_txb_ctx(PictureControlSet* pcs, ModeDecisionContext* ctx, int32_t plane, NeighborArrayUnit* na,
                               uint32_t x, uint32_t y, BlockSize plane_bsize, TxSize tx_size, int16_t* txb_skip_ctx,
                               int16_t* dc_sign_ctx) {
    TxbCtxCache* c = &ctx->txb_ctx_cache[plane];
    if (c->gen != ctx->txb_ctx_gen || c->na != na || c->x != x || c->y != y || c->tx_size != tx_size ||
        c->bsize != plane_bsize) {
        svt_aom_get_txb_ctx(pcs,
                            plane ? COMPONENT_CHROMA : COMPONENT_LUMA,
                            na,
                            x,
                            y,
                            plane_bsize,
                            tx_size,
                            &c->skip_ctx,
                            &c->dc_sign_ctx);
        c->gen     = ctx->txb_ctx_gen;
        c->na      = na;
        c->x       = x;
        c->y       = y;
        c->tx_size = tx_size;
        c->bsize   = plane_bsize;
    }
#ifndef NDEBUG
    int16_t skip_ctx, dc_ctx;
    svt_aom_get_txb_ctx(
        pcs, plane ? COMPONENT_CHROMA : COMPONENT_LUMA, na, x, y, plane_bsize, tx_size, &skip_ctx, &dc_ctx);
    assert(skip_ctx == c->skip_ctx && dc_ctx == c->dc_sign_ctx);
#endif
    *txb_skip_ctx = c->skip_ctx;
    *dc_sign_ctx  = c->dc_sign_ctx;
}

bool svt_use_qmpsnr(PictureControlSet* pcs, ModeDecisionContext* ctx, int plane, bool tx_search) {
    const QuantizationParams* quant = &pcs->ppcs->frm_hdr.quantization_params;
    // Inter mode/partition/SKIP decisions retain their spatial distortion scale.
    // QM weighting still selects transforms and optimizes their coefficients.
    // A flat channel keeps the existing PSNR path, including spatial SSE and its shortcuts.
    return (pcs->scs->allintra || tx_search) && pcs->scs->static_config.enable_qmpsnr && quant->using_qmatrix &&
        quant->qm[plane] < NUM_QM_LEVELS - 1 && !svt_av1_is_lossless_segment(pcs, ctx->blk_ptr->segment_id);
}

const QmVal* svt_get_qmpsnr_matrix(PictureControlSet* pcs, ModeDecisionContext* ctx, TxSize tx_size, TxType tx_type,
                                   int plane, bool tx_search) {
    if (!svt_use_qmpsnr(pcs, ctx, plane, tx_search) || !IS_2D_TRANSFORM(tx_type)) {
        return NULL;
    }
    const int level = pcs->ppcs->frm_hdr.quantization_params.qm[plane];
    return svt_av1_get_qmpsnr_weights(level, plane, tx_size);
}

// get_coeff_dist(t, d) - get_coeff_dist(t, 0) = d * (d - 2t) << (2 * shift).
// RDCOST() is affine in distortion, so an RD comparison shifted by -dist0 is
// unchanged; this drops dist0 instead of computing and subtracting it back.
static INLINE int64_t get_coeff_dist_diff0(TranLow tcoeff, TranLow dqcoeff, int shift, const QmVal* qm, int ci) {
    if (qm) {
        return svt_qm_coeff_dist(tcoeff, dqcoeff, shift, qm, ci) - svt_qm_coeff_dist(tcoeff, 0, shift, qm, ci);
    }
    const int64_t d = (int64_t)dqcoeff;
    return d * (d - 2 * (int64_t)tcoeff) * ((int64_t)1 << (2 * shift));
}

static INLINE void get_qc_dqc_low(TranLow abs_qc, int sign, int dqv, int shift, TranLow* qc_low, TranLow* dqc_low) {
    TranLow abs_qc_low = abs_qc - 1;
    *qc_low            = (-sign ^ abs_qc_low) + sign;
    assert((sign ? -abs_qc_low : abs_qc_low) == *qc_low);
    TranLow abs_dqc_low = (abs_qc_low * dqv) >> shift;
    *dqc_low            = (-sign ^ abs_dqc_low) + sign;
    assert((sign ? -abs_dqc_low : abs_dqc_low) == *dqc_low);
}

static const int golomb_bits_cost[32] = {0,       512,     512 * 3, 512 * 3, 512 * 5, 512 * 5, 512 * 5, 512 * 5,
                                         512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7, 512 * 7,
                                         512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9,
                                         512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9, 512 * 9};
static const int golomb_cost_diff[32] = {0,       512, 512 * 2, 0, 512 * 2, 0, 0, 0, 512 * 2, 0, 0, 0, 0, 0, 0, 0,
                                         512 * 2, 0,   0,       0, 0,       0, 0, 0, 0,       0, 0, 0, 0, 0, 0, 0};

static INLINE int get_br_cost_with_diff(TranLow level, const int* coeff_lps, int* diff) {
    const int base_range  = AOMMIN(level - 1 - NUM_BASE_LEVELS, COEFF_BASE_RANGE);
    int       golomb_bits = 0;
    if (level <= COEFF_BASE_RANGE + 1 + NUM_BASE_LEVELS) {
        *diff += coeff_lps[base_range + COEFF_BASE_RANGE + 1];
    }

    if (level >= COEFF_BASE_RANGE + 1 + NUM_BASE_LEVELS) {
        int r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
        if (r < 32) {
            golomb_bits = golomb_bits_cost[r];
            *diff += golomb_cost_diff[r];
        } else {
            golomb_bits = get_golomb_cost(level);
            *diff += (r & (r - 1)) == 0 ? 1024 : 0;
        }
    }

    return coeff_lps[base_range] + golomb_bits;
}

static AOM_FORCE_INLINE int get_two_coeff_cost_simple(int ci, TranLow abs_qc, int coeff_ctx,
                                                      const LvMapCoeffCost* txb_costs, int bwl, TxClass tx_class,
                                                      const uint8_t* levels, int* cost_low) {
    // this simple version assumes the coeff's scan_idx is not DC (scan_idx != 0)
    // and not the last (scan_idx != eob - 1)
    assert(ci > 0);
    //assert(abs_qc + 4 < 4);
    int cost = txb_costs->base_cost[coeff_ctx][AOMMIN(abs_qc, 3)];
    int diff = 0;
    if (abs_qc <= 3) {
        diff = txb_costs->base_cost[coeff_ctx][abs_qc + 4];
    }
    // Caller (update_coeff_simple) only invokes this with abs_qc != 0.
    cost += av1_cost_literal(1);
    if (abs_qc > NUM_BASE_LEVELS) {
        const int br_ctx      = get_br_ctx(levels, ci, bwl, tx_class);
        int       brcost_diff = 0;
        cost += get_br_cost_with_diff(abs_qc, txb_costs->lps_cost[br_ctx], &brcost_diff);
        diff += brcost_diff;
    }
    *cost_low = cost - diff;

    return cost;
}

static INLINE int get_coeff_cost_eob(int ci, TranLow abs_qc, int sign, int coeff_ctx, int dc_sign_ctx,
                                     const LvMapCoeffCost* txb_costs, int bwl, TxClass tx_class) {
    int cost = 0;
    cost += txb_costs->base_eob_cost[coeff_ctx][AOMMIN(abs_qc, 3) - 1];
    // Callers only invoke this on the non-zero coeff path, so abs_qc != 0 always.
    if (ci == 0) {
        cost += txb_costs->dc_sign_cost[dc_sign_ctx][sign];
    } else {
        cost += av1_cost_literal(1);
    }
    if (abs_qc > NUM_BASE_LEVELS) {
        const int br_ctx = get_br_ctx_eob(ci, bwl, tx_class);
        cost += get_br_cost(abs_qc, txb_costs->lps_cost[br_ctx]);
    }
    return cost;
}

static INLINE int get_dqv(const int16_t* dequant, int coeff_idx, const QmVal* iqm_ptr) {
    int dqv = dequant[!!coeff_idx];
    if (iqm_ptr != NULL) {
        dqv = ((iqm_ptr[coeff_idx] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
    }
    return dqv;
}

// nz_ctx holds the TX_CLASS_2D contexts of the positions still to be visited; after levels[ci] is set to level, refresh
// the positions whose context reads it. level is passed in rather than reloaded: a wider load spanning the byte just
// stored stalls on store forwarding.
static AOM_FORCE_INLINE void refresh_nz_ctx_2d(int8_t* nz_ctx, const uint8_t* levels, int ci, int level, int bwl,
                                               TxSize tx_size) {
    const int            w   = 1 << bwl;
    const int            s   = w + TX_PAD_HOR;
    const int            col = ci & (w - 1);
    const uint8_t* const c   = levels + get_padded_idx(ci, bwl);
    const int            m0  = AOMMIN(level, 3);
#define L3(o) AOMMIN((int)c[o], 3)
    if (col >= 1) {
        const int mag  = m0 + L3(s - 1) + L3(s) + L3(1) + L3(2 * s - 1);
        nz_ctx[ci - 1] = get_nz_map_ctx_from_stats(mag, ci - 1, bwl, tx_size, TX_CLASS_2D);
        if (col >= 2) {
            const int mag2 = L3(-1) + L3(s - 2) + L3(s - 1) + m0 + L3(2 * s - 2);
            nz_ctx[ci - 2] = get_nz_map_ctx_from_stats(mag2, ci - 2, bwl, tx_size, TX_CLASS_2D);
        }
        if (ci >= w) {
            const int mag3     = L3(-s) + L3(-1) + m0 + L3(1 - s) + L3(s - 1);
            nz_ctx[ci - w - 1] = get_nz_map_ctx_from_stats(mag3, ci - w - 1, bwl, tx_size, TX_CLASS_2D);
        }
    }
    if (ci >= w) {
        const int mag  = L3(1 - s) + m0 + L3(1) + L3(2 - s) + L3(s);
        nz_ctx[ci - w] = get_nz_map_ctx_from_stats(mag, ci - w, bwl, tx_size, TX_CLASS_2D);
        if (ci >= 2 * w) {
            const int mag2     = L3(1 - 2 * s) + L3(-s) + L3(1 - s) + L3(2 - 2 * s) + m0;
            nz_ctx[ci - 2 * w] = get_nz_map_ctx_from_stats(mag2, ci - 2 * w, bwl, tx_size, TX_CLASS_2D);
        }
    }
#undef L3
}

// Accumulates the zero-coefficient rate from si down to the first non-zero coefficient (or si_end - 1); returns
// its scan index. The tight loop keeps the counters in registers.
static AOM_FORCE_INLINE int skip_zero_coeffs_2d(int si, int si_end, const int16_t* scan, const TranLow* qcoeff,
                                                const int8_t* nz_ctx, const LvMapCoeffCost* txb_costs, int* accu_rate) {
    int rate = *accu_rate;
    for (; si >= si_end; --si) {
        const int ci = scan[si];
        if (qcoeff[ci]) {
            break;
        }
        rate += txb_costs->base_cost[nz_ctx[ci]][0];
    }
    *accu_rate = rate;
    return si;
}

static AOM_FORCE_INLINE void update_coeff_eob(int* accu_rate, int64_t* accu_dist, uint16_t* eob, int* nz_num,
                                              int* nz_ci, int si, TxSize tx_size, TxClass tx_class, int bwl, int height,
                                              int dc_sign_ctx, int64_t rdmult, int shift, const int16_t* dequant,
                                              const int16_t* scan, const LvMapEobCost* txb_eob_costs,
                                              const LvMapCoeffCost* txb_costs, const TranLow* tcoeff, TranLow* qcoeff,
                                              TranLow* dqcoeff, uint8_t* levels, int sharpness, const QmVal* iqm_ptr,
                                              int8_t* nz_ctx, const QmVal* qm) {
    assert(si != *eob - 1);
    const int     ci        = scan[si];
    const TranLow qc        = qcoeff[ci];
    const int     coeff_ctx = nz_ctx ? nz_ctx[ci] : get_lower_levels_ctx(levels, ci, bwl, tx_size, tx_class);
    if (qc == 0) {
        *accu_rate += txb_costs->base_cost[coeff_ctx][0];
    } else {
        int           lower_level = 0;
        const TranLow abs_qc      = abs(qc);
        const TranLow tqc         = tcoeff[ci];
        const TranLow dqc         = dqcoeff[ci];
        const int     sign        = (qc < 0) ? 1 : 0;
        int64_t       dist        = get_coeff_dist_diff0(tqc, dqc, shift, qm, ci);
        int           rate        = get_coeff_cost_general(
            0, ci, abs_qc, sign, coeff_ctx, dc_sign_ctx, txb_costs, bwl, tx_class, levels);
        int64_t rd = RDCOST(rdmult, *accu_rate + rate, *accu_dist + dist);

        TranLow qc_low, dqc_low;
        TranLow abs_qc_low;
        int64_t dist_low, rd_low;
        int     rate_low;
        if (abs_qc == 1) {
            abs_qc_low = 0;
            dqc_low = qc_low = 0;
            dist_low         = 0;
            rate_low         = txb_costs->base_cost[coeff_ctx][0];
            rd_low           = RDCOST(rdmult, *accu_rate + rate_low, *accu_dist);
        } else {
            const int dqv = get_dqv(dequant, ci, iqm_ptr);
            get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
            abs_qc_low = abs_qc - 1;
            dist_low   = get_coeff_dist_diff0(tqc, dqc_low, shift, qm, ci);
            rate_low   = get_coeff_cost_general(
                0, ci, abs_qc_low, sign, coeff_ctx, dc_sign_ctx, txb_costs, bwl, tx_class, levels);
            rd_low = RDCOST(rdmult, *accu_rate + rate_low, *accu_dist + dist_low);
        }

        int       lower_level_new_eob = 0;
        const int new_eob             = si + 1;
        int       rate_coeff_eob      = 0;
        int64_t   dist_new_eob        = dist;
        int64_t   rd_new_eob          = INT64_MAX;
        // the eob only moves without sharpness, so only then is the cost of moving it here needed
        if (sharpness == 0) {
            const int coeff_ctx_new_eob = get_lower_levels_ctx_eob(bwl, height, si);
            const int new_eob_cost      = get_eob_cost(new_eob, txb_eob_costs, txb_costs, tx_class);
            rate_coeff_eob              = new_eob_cost +
                get_coeff_cost_eob(ci, abs_qc, sign, coeff_ctx_new_eob, dc_sign_ctx, txb_costs, bwl, tx_class);
            rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_new_eob);

            if (abs_qc_low > 0) {
                const int rate_coeff_eob_low = new_eob_cost +
                    get_coeff_cost_eob(ci, abs_qc_low, sign, coeff_ctx_new_eob, dc_sign_ctx, txb_costs, bwl, tx_class);
                const int64_t dist_new_eob_low = dist_low;
                const int64_t rd_new_eob_low   = RDCOST(rdmult, rate_coeff_eob_low, dist_new_eob_low);
                if (rd_new_eob_low < rd_new_eob) {
                    lower_level_new_eob = 1;
                    rd_new_eob          = rd_new_eob_low;
                    rate_coeff_eob      = rate_coeff_eob_low;
                    dist_new_eob        = dist_new_eob_low;
                }
            }
        }

        if (rd_low < rd) {
            lower_level = 1;
            rd          = rd_low;
            rate        = rate_low;
            dist        = dist_low;
        }

        if (sharpness == 0 && rd_new_eob < rd) {
            for (int ni = 0; ni < *nz_num; ++ni) {
                int last_ci                          = nz_ci[ni];
                levels[get_padded_idx(last_ci, bwl)] = 0;
                qcoeff[last_ci]                      = 0;
                dqcoeff[last_ci]                     = 0;
                if (nz_ctx) {
                    refresh_nz_ctx_2d(nz_ctx, levels, last_ci, 0, bwl, tx_size);
                }
            }
            *eob        = new_eob;
            *nz_num     = 0;
            *accu_rate  = rate_coeff_eob;
            *accu_dist  = dist_new_eob;
            lower_level = lower_level_new_eob;
        } else {
            *accu_rate += rate;
            *accu_dist += dist;
        }

        if (lower_level) {
            qcoeff[ci]                      = qc_low;
            dqcoeff[ci]                     = dqc_low;
            levels[get_padded_idx(ci, bwl)] = AOMMIN(abs_qc_low, INT8_MAX);
            if (nz_ctx) {
                refresh_nz_ctx_2d(nz_ctx, levels, ci, AOMMIN(abs_qc_low, INT8_MAX), bwl, tx_size);
            }
        }
        if (qcoeff[ci]) {
            nz_ci[*nz_num] = ci;
            ++*nz_num;
        }
    }
}

// The scan positions of the next nonzero coefficients from si down, at most max_n of them, found without a branch
// on the coefficients: nz_si[k] is the position of the k-th one, zero_rate[k] the rate of all zero coefficients
// passed before it, zero_rate[n] that of all zero coefficients passed, *end the position after the last one
// visited. zero_cost[ctx] is the rate of a zero coefficient. Returns n.
static NOINLINE int find_nonzero_coeffs_2d(int si, int max_n, const int16_t* scan, const TranLow* qcoeff,
                                           const int8_t* nz_ctx, const int16_t* zero_cost, int* nz_si, int* zero_rate,
                                           int* end) {
    int n    = 0;
    int rate = 0;
    for (; si >= 0 && n < max_n; --si) {
        const int ci      = scan[si];
        const int nonzero = qcoeff[ci] != 0;
        nz_si[n]          = si;
        zero_rate[n]      = rate;
        // masked rather than selected, which keeps the loop free of a branch on the coefficient
        rate += zero_cost[nz_ctx[ci]] & (nonzero - 1);
        n += nonzero;
    }
    zero_rate[n] = rate;
    *end         = si;
    return n;
}

// The eob loop of a TX_CLASS_2D block with cached contexts (update_coeff_eob() from scan position si down while at
// most max_nz_num nonzero coefficients are kept) for as long as it changes nothing; returns the scan position at
// which the loop goes on, with all its state as the loop has it there.
//
// Until a coefficient is lowered or the eob is moved, no level and no context changes. The positions of the next
// nonzero coefficients, as many as the loop can still keep, and the rates of the zero coefficients before each of
// them (base_cost16[0], valid under base_cost16_ok) can therefore be collected up front and stay valid until
// update_coeff_eob() changes something: it then has moved the eob or changed the coefficient it was called for.
static AOM_FORCE_INLINE int update_coeffs_eob_unchanged_2d(
    int* accu_rate, int64_t* accu_dist, uint16_t* eob, int* nz_num, int* nz_ci, int si, int max_nz_num, TxSize tx_size,
    int bwl, int height, int dc_sign_ctx, int64_t rdmult, int shift, const int16_t* dequant, const int16_t* scan,
    const LvMapEobCost* txb_eob_costs, const LvMapCoeffCost* txb_costs, const TranLow* tcoeff, TranLow* qcoeff,
    TranLow* dqcoeff, uint8_t* levels, int sharpness, const QmVal* iqm_ptr, int8_t* nz_ctx, const QmVal* qm) {
    int       nz_si[4];
    int       zero_rate[4 + 1];
    int       end;
    const int n = find_nonzero_coeffs_2d(si,
                                         AOMMIN(max_nz_num + 1 - *nz_num, 4),
                                         scan,
                                         qcoeff,
                                         nz_ctx,
                                         txb_costs->base_cost16[0],
                                         nz_si,
                                         zero_rate,
                                         &end);

    // the zero rates are added as the loop adds them: before the nonzero coefficient they precede
    int added = 0;
    for (int k = 0; k < n; ++k) {
        const int      ci         = scan[nz_si[k]];
        const TranLow  qc         = qcoeff[ci];
        const uint16_t eob_before = *eob;
        *accu_rate += zero_rate[k] - added;
        added = zero_rate[k];
        update_coeff_eob(accu_rate,
                         accu_dist,
                         eob,
                         nz_num,
                         nz_ci,
                         nz_si[k],
                         tx_size,
                         TX_CLASS_2D,
                         bwl,
                         height,
                         dc_sign_ctx,
                         rdmult,
                         shift,
                         dequant,
                         scan,
                         txb_eob_costs,
                         txb_costs,
                         tcoeff,
                         qcoeff,
                         dqcoeff,
                         levels,
                         sharpness,
                         iqm_ptr,
                         nz_ctx,
                         qm);
        if (*eob != eob_before || qcoeff[ci] != qc) {
            return nz_si[k] - 1;
        }
    }
    *accu_rate += zero_rate[n] - added;
    return end;
}

static INLINE void update_coeff_general(int* accu_rate, int64_t* accu_dist, int si, int eob, TxSize tx_size,
                                        TxClass tx_class, int bwl, int height, int64_t rdmult, int shift,
                                        int dc_sign_ctx, const int16_t* dequant, const int16_t* scan,
                                        const LvMapCoeffCost* txb_costs, const TranLow* tcoeff, TranLow* qcoeff,
                                        TranLow* dqcoeff, uint8_t* levels, const QmVal* iqm_ptr, int8_t* nz_ctx,
                                        const QmVal* qm) {
    const int     ci        = scan[si];
    const TranLow qc        = qcoeff[ci];
    const int     is_last   = si == (eob - 1);
    const int     coeff_ctx = get_lower_levels_ctx_general(is_last, si, bwl, height, levels, ci, tx_size, tx_class);
    if (qc == 0) {
        *accu_rate += txb_costs->base_cost[coeff_ctx][0];
    } else {
        const int     sign   = (qc < 0) ? 1 : 0;
        const TranLow abs_qc = abs(qc);
        const TranLow tqc    = tcoeff[ci];
        const TranLow dqc    = dqcoeff[ci];
        const int64_t dist   = get_coeff_dist_diff0(tqc, dqc, shift, qm, ci);
        const int     rate   = get_coeff_cost_general(
            is_last, ci, abs_qc, sign, coeff_ctx, dc_sign_ctx, txb_costs, bwl, tx_class, levels);
        const int64_t rd = RDCOST(rdmult, rate, dist);

        TranLow qc_low, dqc_low;
        TranLow abs_qc_low;
        int64_t dist_low, rd_low;
        int     rate_low;
        if (abs_qc == 1) {
            abs_qc_low = qc_low = dqc_low = 0;
            dist_low                      = 0;
            rate_low                      = txb_costs->base_cost[coeff_ctx][0];
        } else {
            const int dqv = get_dqv(dequant, ci, iqm_ptr);
            get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
            abs_qc_low = abs_qc - 1;
            dist_low   = get_coeff_dist_diff0(tqc, dqc_low, shift, qm, ci);
            rate_low   = get_coeff_cost_general(
                is_last, ci, abs_qc_low, sign, coeff_ctx, dc_sign_ctx, txb_costs, bwl, tx_class, levels);
        }

        rd_low = RDCOST(rdmult, rate_low, dist_low);
        if (rd_low < rd) {
            qcoeff[ci]                      = qc_low;
            dqcoeff[ci]                     = dqc_low;
            levels[get_padded_idx(ci, bwl)] = AOMMIN(abs_qc_low, INT8_MAX);
            if (nz_ctx) {
                refresh_nz_ctx_2d(nz_ctx, levels, ci, AOMMIN(abs_qc_low, INT8_MAX), bwl, tx_size);
            }
            *accu_rate += rate_low;
            *accu_dist += dist_low;
        } else {
            *accu_rate += rate;
            *accu_dist += dist;
        }
    }
}

static AOM_FORCE_INLINE void update_coeff_simple(int* accu_rate, int si, int eob, TxSize tx_size, TxClass tx_class,
                                                 int bwl, int64_t rdmult, int shift, const int16_t* dequant,
                                                 const int16_t* scan, const LvMapCoeffCost* txb_costs,
                                                 const TranLow* tcoeff, TranLow* qcoeff, TranLow* dqcoeff,
                                                 uint8_t* levels, const QmVal* iqm_ptr, int8_t* nz_ctx,
                                                 const QmVal* qm) {
    (void)eob;
    // this simple version assumes the coeff's scan_idx is not DC (scan_idx != 0)
    // and not the last (scan_idx != eob - 1)
    assert(si != eob - 1);
    assert(si > 0);
    const int     ci        = scan[si];
    const TranLow qc        = qcoeff[ci];
    const int     coeff_ctx = nz_ctx ? nz_ctx[ci] : get_lower_levels_ctx(levels, ci, bwl, tx_size, tx_class);
    if (nz_ctx && abs(qc) <= 1) {
        // Same decisions as below for levels 0 and 1, selected without data-dependent branches: zero and one
        // coefficients interleave unpredictably. For a zero coefficient dqcoeff is 0 and lower is never set.
        const int32_t* const base_cost = txb_costs->base_cost[coeff_ctx];
        const TranLow        abs_qc    = abs(qc);
        const TranLow        abs_tqc   = abs(tcoeff[ci]);
        const TranLow        abs_dqc   = abs(dqcoeff[ci]);
        const int            rate      = abs_qc ? base_cost[1] + av1_cost_literal(1) : base_cost[0];
        const int            rate_low  = rate - base_cost[5];
        const int64_t        rd        = RDCOST(rdmult, rate, get_coeff_dist_diff0(abs_tqc, abs_dqc, shift, qm, ci));
        const int64_t        rd_low    = RDCOST(rdmult, rate_low, 0);
        const int            lower     = abs_qc & (abs_dqc >= abs_tqc) & (rd_low < rd);
        *accu_rate += lower ? rate_low : rate;
        if (lower) {
            qcoeff[ci]                      = 0;
            dqcoeff[ci]                     = 0;
            levels[get_padded_idx(ci, bwl)] = 0;
            refresh_nz_ctx_2d(nz_ctx, levels, ci, 0, bwl, tx_size);
        }
        return;
    }
    if (qc == 0) {
        *accu_rate += txb_costs->base_cost[coeff_ctx][0];
    } else {
        const TranLow abs_qc  = abs(qc);
        const TranLow abs_tqc = abs(tcoeff[ci]);
        const TranLow abs_dqc = abs(dqcoeff[ci]);
        if (abs_qc == 1) {
            // Lower candidate is 0: dqv, the dequant multiply and the sign
            // reconstruction are all dead, and get_two_coeff_cost_simple()
            // collapses to two table reads (1 <= NUM_BASE_LEVELS, so no br
            // cost and no get_br_ctx() scan). dist_low is then exactly dist0.
            const int32_t* const base_cost = txb_costs->base_cost[coeff_ctx];
            const int            rate      = base_cost[1] + av1_cost_literal(1);
            if (abs_dqc < abs_tqc) {
                *accu_rate += rate;
                return;
            }
            const int     rate_low = rate - base_cost[5];
            const int64_t rd       = RDCOST(rdmult, rate, get_coeff_dist_diff0(abs_tqc, abs_dqc, shift, qm, ci));
            const int64_t rd_low   = RDCOST(rdmult, rate_low, 0);
            if (rd_low < rd) {
                qcoeff[ci]                      = 0;
                dqcoeff[ci]                     = 0;
                levels[get_padded_idx(ci, bwl)] = 0;
                if (nz_ctx) {
                    refresh_nz_ctx_2d(nz_ctx, levels, ci, 0, bwl, tx_size);
                }
                *accu_rate += rate_low;
            } else {
                *accu_rate += rate;
            }
            return;
        }
        int       rate_low = 0;
        const int rate = get_two_coeff_cost_simple(ci, abs_qc, coeff_ctx, txb_costs, bwl, tx_class, levels, &rate_low);
        if (abs_dqc < abs_tqc) {
            *accu_rate += rate;
            return;
        }

        const int64_t dist = svt_qm_coeff_dist(abs_tqc, abs_dqc, shift, qm, ci);
        const int64_t rd   = RDCOST(rdmult, rate, dist);

        const int     dqv         = get_dqv(dequant, ci, iqm_ptr);
        const TranLow abs_qc_low  = abs_qc - 1;
        const TranLow abs_dqc_low = (abs_qc_low * dqv) >> shift;
        const int64_t dist_low    = svt_qm_coeff_dist(abs_tqc, abs_dqc_low, shift, qm, ci);
        const int64_t rd_low      = RDCOST(rdmult, rate_low, dist_low);

        if (rd_low < rd) {
            const int sign                  = (qc < 0) ? 1 : 0;
            qcoeff[ci]                      = (-sign ^ abs_qc_low) + sign;
            dqcoeff[ci]                     = (-sign ^ abs_dqc_low) + sign;
            levels[get_padded_idx(ci, bwl)] = AOMMIN(abs_qc_low, INT8_MAX);
            if (nz_ctx) {
                refresh_nz_ctx_2d(nz_ctx, levels, ci, AOMMIN(abs_qc_low, INT8_MAX), bwl, tx_size);
            }
            *accu_rate += rate_low;
        } else {
            *accu_rate += rate;
        }
    }
}

#ifdef ARCH_X86_64
// Only dense scan intervals amortize computing a full raster block of deltas.
static int update_simple_2d_batch(int* accu_rate, int si, int si_end, int count, TxSize tx_size, int bwl,
                                  int64_t rdmult, int shift, const int16_t* dequant, const int16_t* scan,
                                  const LvMapCoeffCost* txb_costs, const TranLow* tcoeff, TranLow* qcoeff,
                                  TranLow* dqcoeff, uint8_t* levels, const QmVal* iqm, int8_t* nz_ctx,
                                  const QmVal* qm) {
    int64_t delta[32 * 32];
    assert(count <= 32 * 32);
#if EN_AVX512_SUPPORT
    if (svt_aom_use_avx512) {
        svt_av1_rdoq_deltas_avx512(tcoeff, qcoeff, dqcoeff, qm, iqm, dequant[1], shift, count, delta);
    } else
#endif
    {
        svt_av1_rdoq_deltas_avx2(tcoeff, qcoeff, dqcoeff, qm, iqm, dequant[1], shift, count, delta);
    }
    for (; si >= si_end; --si) {
        const int      ci   = scan[si];
        const int      qc   = qcoeff[ci];
        const int      ctx  = nz_ctx[ci];
        const int32_t* base = txb_costs->base_cost[ctx];
        if (!qc) {
            *accu_rate += base[0];
            continue;
        }
        const int mag = abs(qc);
        int       rate, rate_low;
        if (mag == 1) {
            rate     = base[1] + av1_cost_literal(1);
            rate_low = rate - base[5];
        } else {
            rate = get_two_coeff_cost_simple(ci, mag, ctx, txb_costs, bwl, TX_CLASS_2D, levels, &rate_low);
        }
        // Each rate is rounded separately. The signed shift floors the
        // threshold, retaining the scalar strict inequality, including ties.
        const int64_t threshold = (RDCOST(rdmult, rate_low, 0) - RDCOST(rdmult, rate, 0)) >> RDDIV_BITS;
        if (delta[ci] > threshold) {
            const int low                   = mag - 1;
            const int recon                 = low ? (low * get_dqv(dequant, ci, iqm)) >> shift : 0;
            const int level                 = AOMMIN(low, INT8_MAX);
            qcoeff[ci]                      = qc < 0 ? -low : low;
            dqcoeff[ci]                     = qc < 0 ? -recon : recon;
            levels[get_padded_idx(ci, bwl)] = level;
            refresh_nz_ctx_2d(nz_ctx, levels, ci, level, bwl, tx_size);
            rate = rate_low;
        }
        *accu_rate += rate;
    }
    return si;
}
#endif

#if defined(ARCH_AARCH64)
// get_br_ctx() of a TX_CLASS_2D position other than DC, with the offset of the position's context set computed
// instead of branched on: the positions with a high level are the ones where it varies.
static AOM_FORCE_INLINE int get_br_ctx_2d_ac(const uint8_t* levels, int ci, int bwl) {
    const int row    = ci >> bwl;
    const int col    = ci - (row << bwl);
    const int stride = (1 << bwl) + TX_PAD_HOR;
    const int pos    = row * stride + col;
    const int mag    = levels[pos + 1] + levels[pos + stride] + levels[pos + stride + 1];
    return AOMMIN((mag + 1) >> 1, 6) + 14 - 7 * ((row < 2) & (col < 2));
}

// Levels of the sixteen raster positions from pos on (pos a multiple of 16), which lie in one, two or four rows of
// the padded levels buffer.
static AOM_FORCE_INLINE uint8x16_t load_levels_16(const uint8_t* levels, int pos, int bwl) {
    const uint8_t* const l = levels + get_padded_idx(pos, bwl);
    if (bwl >= 4) {
        return vld1q_u8(l);
    }
    if (bwl == 3) {
        return vcombine_u8(vld1_u8(l), vld1_u8(l + 8 + TX_PAD_HOR));
    }
    // four rows of four levels, each followed by TX_PAD_HOR == 4 bytes of padding
    return vreinterpretq_u8_u32(
        vuzp1q_u32(vreinterpretq_u32_u8(vld1q_u8(l)), vreinterpretq_u32_u8(vld1q_u8(l + 2 * (4 + TX_PAD_HOR)))));
}

// get_dqv() of eight AC positions with the inverse matrix weights w: (w * dqv + 16) >> 5. The caller ensures that
// the result fits 16 bits.
static AOM_FORCE_INLINE uint16x8_t weighted_dqv_8(uint8x8_t w, uint16_t dqv) {
    const uint16x8_t w16 = vmovl_u8(w);
    return vcombine_u16(vrshrn_n_u32(vmull_n_u16(vget_low_u16(w16), dqv), AOM_QM_BITS),
                        vrshrn_n_u32(vmull_high_n_u16(w16, dqv), AOM_QM_BITS));
}

// Flags, among eight coefficients with levels level_low + 1 and dequantizers dqv, those whose next lower level can
// have the smaller distortion. The levels come from the levels buffer, so one at its cap INT8_MAX may stand for a
// higher level; the caller treats those separately.
//
// svt_qm_coeff_dist(coeff, recon) is a non-decreasing function of |coeff - recon|: the square of that difference,
// scaled by 2^shift and the matrix weight, then rounded (nothing in it overflows while the difference is below
// 2^21, which 8- and 10-bit coefficients stay far below). A coefficient is only lowered if |dqc| >= |tqc|, and then
// only if the distortion of |dqc_low| = (level_low * dqv) >> shift, as update_coeff_simple() forms it, is the
// smaller one, which requires ||tqc| - |dqc_low|| < |dqc| - |tqc|. That comparison is the flag; it is false
// whenever |dqc| < |tqc|, its right side being negative then.
//
// All lanes are exact for any coefficient: level_low * dqv is below 2^8 * 2^16, and the differences of two
// magnitudes below 2^31 fit a signed 32-bit lane.
static AOM_FORCE_INLINE uint16x8_t lower_may_gain_8(const TranLow* tcoeff, const TranLow* dqcoeff, uint16x8_t level_low,
                                                    uint16x8_t dqv, int32x4_t neg_shift) {
    const int32x4_t dqc_low0 = vreinterpretq_s32_u32(
        vshlq_u32(vmull_u16(vget_low_u16(level_low), vget_low_u16(dqv)), neg_shift));
    const int32x4_t  dqc_low1 = vreinterpretq_s32_u32(vshlq_u32(vmull_high_u16(level_low, dqv), neg_shift));
    const int32x4_t  tqc0     = vabsq_s32(vld1q_s32(tcoeff));
    const int32x4_t  tqc1     = vabsq_s32(vld1q_s32(tcoeff + 4));
    const int32x4_t  dqc0     = vabsq_s32(vld1q_s32(dqcoeff));
    const int32x4_t  dqc1     = vabsq_s32(vld1q_s32(dqcoeff + 4));
    const uint32x4_t gain0    = vcgtq_s32(vsubq_s32(dqc0, tqc0), vabdq_s32(tqc0, dqc_low0));
    const uint32x4_t gain1    = vcgtq_s32(vsubq_s32(dqc1, tqc1), vabdq_s32(tqc1, dqc_low1));
    return vuzp1q_u16(vreinterpretq_u16_u32(gain0), vreinterpretq_u16_u32(gain1));
}

// Rate of the coefficients with a level of 2 or less at the scan positions [si_end, si_start] (1 <= si_end <=
// si_start) of a TX_CLASS_2D block: base_cost[ctx][level], plus the sign bit of a nonzero one.
//
// The positions are visited in raster order, sixteen at a time; a position is in the scan range iff its iscan
// value is. No scan position up to si_start lies on a later anti-diagonal than scan[si_start], so the rows past
// that anti-diagonal, and a group that starts beyond it, hold no position of the range. A group of a block
// narrower than 16 is two or four whole rows (the height of such a block is a multiple of 16 / width); the contexts
// it reads past the cached rows of nz_ctx belong to positions outside the range and are masked out.
//
// The costs come from the byte planes of base_cost8 (valid under base_cost16_ok), indexed with 32 * level + ctx;
// the contexts of this class are below 32. A group adds at most 2 * 255 to a 16-bit lane of the low-byte sums,
// 2 * 127 to one of the high-byte sums and 1 to a lane of the nonzero count, and a block has at most 64 groups.
//
// With dist_only the pass also examines the nonzero positions of the range for a block whose RD multiplier is 0,
// where a coefficient is lowered iff |dqc| >= |tqc| and the distortion of the lower level is the smaller one:
//  - high_bits (zeroed by the caller) receives one bit per raster position for the positions with a level of 3 or
//    more, whose rate is not summed here;
//  - *suspect tells whether there is a position where the lower level may have the smaller distortion (see
//    lower_may_gain_8()) or whose level is at the cap of the levels buffer. Without one, no coefficient of the
//    range is lowered.
// dqv_ac is the AC dequantizer, weighted per position by iqm_ptr if that is set; the DC position is never in the
// range. The weighted value is kept in 16 bits, which the caller ensures: (255 * dqv_ac + 16) >> 5 <= 65535.
static AOM_FORCE_INLINE int cost_low_levels_2d(int si_start, int si_end, int bwl, int height, const int16_t* scan,
                                               const int16_t* iscan, const LvMapCoeffCost* txb_costs,
                                               const uint8_t* levels, const int8_t* nz_ctx, const bool dist_only,
                                               const TranLow* tcoeff, const TranLow* dqcoeff, const QmVal* iqm_ptr,
                                               int dqv_ac, int shift, uint64_t* high_bits, bool* suspect) {
    static const uint8_t lane_bit[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

    const uint8_t* const base_cost8 = txb_costs->base_cost8;
    const uint8x16x4_t   tbl_lo     = {
        {vld1q_u8(base_cost8), vld1q_u8(base_cost8 + 16), vld1q_u8(base_cost8 + 32), vld1q_u8(base_cost8 + 48)}};
    const uint8x16x2_t tbl_lo2 = {{vld1q_u8(base_cost8 + 64), vld1q_u8(base_cost8 + 80)}};
    const uint8x16x4_t tbl_hi  = {{vld1q_u8(base_cost8 + 128),
                                   vld1q_u8(base_cost8 + 144),
                                   vld1q_u8(base_cost8 + 160),
                                   vld1q_u8(base_cost8 + 176)}};
    const uint8x16x2_t tbl_hi2 = {{vld1q_u8(base_cost8 + 192), vld1q_u8(base_cost8 + 208)}};
    const uint16x8_t   first   = vdupq_n_u16((uint16_t)si_end);
    const uint16x8_t   span    = vdupq_n_u16((uint16_t)(si_start - si_end));
    uint16x8_t         acc_lo  = vdupq_n_u16(0);
    uint16x8_t         acc_hi  = vdupq_n_u16(0);
    uint8x16_t         nz      = vdupq_n_u8(0);

    const int32x4_t  neg_shift = vdupq_n_s32(-shift);
    const uint8x16_t lane_bits = vld1q_u8(lane_bit);
    uint8x16_t       suspects  = vdupq_n_u8(0);

    const int width = 1 << bwl;
    const int last  = scan[si_start];
    const int diag  = (last >> bwl) + (last & (width - 1));
    const int end   = ((AOMMIN(height, diag + 1) << bwl) + 15) & ~15;

    for (int pos = 0; pos < end; pos += 16) {
        // the group's first position is the one on its earliest anti-diagonal
        if ((pos >> bwl) + (pos & (width - 1)) > diag) {
            continue;
        }
        const uint8x16_t lv  = load_levels_16(levels, pos, bwl);
        const uint16x8_t in0 = vcleq_u16(vsubq_u16(vld1q_u16((const uint16_t*)iscan + pos), first), span);
        const uint16x8_t in1 = vcleq_u16(vsubq_u16(vld1q_u16((const uint16_t*)iscan + pos + 8), first), span);
        const uint8x16_t in  = vuzp1q_u8(vreinterpretq_u8_u16(in0), vreinterpretq_u8_u16(in1));
        const uint8x16_t low = vandq_u8(vcleq_u8(lv, vdupq_n_u8(2)), in);

        // 32 * level + ctx for the levels up to 2; whatever a higher level looks up is masked out
        const uint8x16_t idx  = vsliq_n_u8(vreinterpretq_u8_s8(vld1q_s8(nz_ctx + pos)), lv, 5);
        const uint8x16_t idx2 = vsubq_u8(idx, vdupq_n_u8(64));
        const uint8x16_t lo   = vqtbx2q_u8(vqtbl4q_u8(tbl_lo, idx), tbl_lo2, idx2);
        const uint8x16_t hi   = vqtbx2q_u8(vqtbl4q_u8(tbl_hi, idx), tbl_hi2, idx2);

        acc_lo = vpadalq_u8(acc_lo, vandq_u8(lo, low));
        acc_hi = vpadalq_u8(acc_hi, vandq_u8(hi, low));
        // each nonzero level adds 0xff, i.e. -1
        const uint8x16_t nonzero = vtstq_u8(lv, lv);
        nz                       = vaddq_u8(nz, vandq_u8(nonzero, low));

        if (dist_only) {
            const uint8x16_t level_low = vsubq_u8(lv, vdupq_n_u8(1));
            uint16x8_t       dqv0      = vdupq_n_u16((uint16_t)dqv_ac);
            uint16x8_t       dqv1      = dqv0;
            if (iqm_ptr) {
                const uint8x16_t weight = vld1q_u8(iqm_ptr + pos);
                dqv0                    = weighted_dqv_8(vget_low_u8(weight), (uint16_t)dqv_ac);
                dqv1                    = weighted_dqv_8(vget_high_u8(weight), (uint16_t)dqv_ac);
            }
            const uint16x8_t gain0 = lower_may_gain_8(
                tcoeff + pos, dqcoeff + pos, vmovl_u8(vget_low_u8(level_low)), dqv0, neg_shift);
            const uint16x8_t gain1 = lower_may_gain_8(
                tcoeff + pos + 8, dqcoeff + pos + 8, vmovl_high_u8(level_low), dqv1, neg_shift);
            const uint8x16_t gain = vuzp1q_u8(vreinterpretq_u8_u16(gain0), vreinterpretq_u8_u16(gain1));
            // the buffer caps the levels at INT8_MAX, and the level of a zero coefficient was not a level
            const uint8x16_t capped = vceqq_u8(lv, vdupq_n_u8(INT8_MAX));
            suspects                = vorrq_u8(suspects, vandq_u8(vorrq_u8(gain, capped), vandq_u8(nonzero, in)));
            // the positions with a level of 3 or more as a 16-bit mask: each half of the lanes sums to a byte
            const uint8x16_t b1 = vandq_u8(veorq_u8(in, low), lane_bits);
            const uint8x16_t b2 = vpaddq_u8(b1, b1);
            const uint8x16_t b4 = vpaddq_u8(b2, b2);
            const uint64_t   m  = vgetq_lane_u16(vreinterpretq_u16_u8(vpaddq_u8(b4, b4)), 0);
            high_bits[pos >> 6] |= m << (pos & 48);
        }
    }
    if (dist_only) {
        *suspect = vmaxvq_u8(suspects) != 0;
    }
    const int nz_count = vaddlvq_u8(vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(nz))));
    return (int)(vaddlvq_u16(acc_lo) + ((uint32_t)vaddlvq_u16(acc_hi) << 8)) + nz_count * av1_cost_literal(1);
}

// cost_coeffs_if_unchanged_2d() for a block whose RD multiplier is 0, as far as a pass in raster order can tell:
// returns false, with nothing changed, also when it only cannot rule out that a coefficient is lowered.
//
// RDCOST() is 128 times the distortion with that multiplier, so a coefficient is lowered iff |dqc| >= |tqc| and
// svt_qm_coeff_dist() of the lower level is the smaller one, whatever the rates. The pass rules that out for
// almost every block; what is left to add are the rates of the levels of 3 and more, in any order.
static NOINLINE bool cost_coeffs_if_unsuspected_2d(int* accu_rate, int si_start, int si_end, int bwl, int height,
                                                   int shift, int dqv_ac, const int16_t* scan, const int16_t* iscan,
                                                   const LvMapCoeffCost* txb_costs, const TranLow* tcoeff,
                                                   const TranLow* qcoeff, const TranLow* dqcoeff, const uint8_t* levels,
                                                   const QmVal* iqm_ptr, const int8_t* nz_ctx) {
    uint64_t high_bits[32 * 32 / 64] = {0};
    bool     suspect                 = false;

    const int rate_low = cost_low_levels_2d(si_start,
                                            si_end,
                                            bwl,
                                            height,
                                            scan,
                                            iscan,
                                            txb_costs,
                                            levels,
                                            nz_ctx,
                                            true,
                                            tcoeff,
                                            dqcoeff,
                                            iqm_ptr,
                                            dqv_ac,
                                            shift,
                                            high_bits,
                                            &suspect);
    if (suspect) {
        return false;
    }

    // the rates of the levels of 3 and more, as in cost_coeffs_if_unchanged_2d()
    int       rate_high = 0;
    const int words     = ((height << bwl) + 63) >> 6;
    for (int w = 0; w < words; ++w) {
        for (uint64_t m = high_bits[w]; m; m &= m - 1) {
            const int            ci        = (w << 6) + svt_ctzll(m);
            const TranLow        abs_qc    = abs(qcoeff[ci]);
            const int            coeff_ctx = nz_ctx[ci];
            const int32_t* const base_cost = txb_costs->base_cost[coeff_ctx];
            if (abs_qc > COEFF_BASE_RANGE + NUM_BASE_LEVELS + 31) {
                int rate_lower;
                rate_high += get_two_coeff_cost_simple(
                    ci, abs_qc, coeff_ctx, txb_costs, bwl, TX_CLASS_2D, levels, &rate_lower);
            } else {
                const int32_t* const lps        = txb_costs->lps_cost[get_br_ctx_2d_ac(levels, ci, bwl)];
                const int            base_range = AOMMIN(abs_qc - 1 - NUM_BASE_LEVELS, COEFF_BASE_RANGE);
                const int            r          = AOMMAX(abs_qc - COEFF_BASE_RANGE - NUM_BASE_LEVELS, 0);
                rate_high += base_cost[3] + av1_cost_literal(1) + lps[base_range] + golomb_bits_cost[r];
            }
        }
    }

    *accu_rate += rate_high + rate_low;
    return true;
}

// update_coeff_simple() over the scan positions [si_end, si_start] (1 <= si_end <= si_start) of a TX_CLASS_2D block
// with cached contexts, for the usual case that it lowers no coefficient. In that case the rate of those positions
// is added to *accu_rate and true is returned. When some coefficient would be lowered, false is returned with
// nothing changed, and the caller runs the loop itself.
//
// Until a coefficient is lowered no level and no context changes, so every position is decided from the state the
// block has on entry. A coefficient is lowered iff |dqc| >= |tqc| and the lower level has the smaller RD cost.
// When that holds for no position against the entry state, the loop changes nothing, and its rate is the sum of
// the rates of the levels as they are. The order of the tests is then free, which splits the pass into loops
// without data-dependent branches:
//  - one that collects the positions that need the comparison (levels 1 and 2 with |dqc| >= |tqc|) or a range
//    rate (levels 3 and more). The two lists are disjoint and share one buffer, filled from both ends: the range
//    has fewer than 32 * 32 - 1 positions, so the slot written unconditionally at the end of one list is never a
//    kept slot of the other;
//  - one comparison loop per list;
//  - the sum of the rates of the levels up to 2, taken in raster order.
static NOINLINE bool cost_coeffs_if_unchanged_2d(int* accu_rate, int si_start, int si_end, int bwl, int height,
                                                 int64_t rdmult, int shift, const int16_t* dequant, const int16_t* scan,
                                                 const int16_t* iscan, const LvMapCoeffCost* txb_costs,
                                                 const TranLow* tcoeff, const TranLow* qcoeff, const TranLow* dqcoeff,
                                                 const uint8_t* levels, const QmVal* iqm_ptr, const int8_t* nz_ctx,
                                                 const QmVal* qm) {
    // A block whose RD multiplier is 0 is first tried in raster order, which settles almost all of them. The 16-bit
    // dequantizers of that pass hold (255 * dequant[1] + 16) >> 5 for dequant[1] up to 8224.
    if (rdmult == 0 && (!iqm_ptr || dequant[1] <= 8224) &&
        cost_coeffs_if_unsuspected_2d(accu_rate,
                                      si_start,
                                      si_end,
                                      bwl,
                                      height,
                                      shift,
                                      dequant[1],
                                      scan,
                                      iscan,
                                      txb_costs,
                                      tcoeff,
                                      qcoeff,
                                      dqcoeff,
                                      levels,
                                      iqm_ptr,
                                      nz_ctx)) {
        return true;
    }
    uint16_t list[32 * 32];
    int      n_low  = 0;
    int      n_high = 0;
    for (int si = si_start; si >= si_end; --si) {
        const int      ci      = scan[si];
        const uint32_t abs_qc  = abs(qcoeff[ci]);
        const TranLow  abs_tqc = abs(tcoeff[ci]);
        const TranLow  abs_dqc = abs(dqcoeff[ci]);
        list[n_low]            = (uint16_t)ci;
        n_low += (abs_qc - 1 <= 1) & (abs_dqc >= abs_tqc);
        list[32 * 32 - 1 - n_high] = (uint16_t)ci;
        n_high += abs_qc > NUM_BASE_LEVELS;
    }

    // Levels 1 and 2. For level 1 update_coeff_simple() compares the two costs with the distortion of the zero
    // level subtracted from both; RDCOST() is affine in the distortion, so this comparison decides the same. With
    // a matrix that distortion is a term get_coeff_dist_diff0() forms as well; without one it is
    // (|tqc| << shift)^2, and 128 times it fits 64 bits for any |tqc| below 2^26, far above what the transforms
    // produce.
    int lower = 0;
    for (int k = 0; k < n_low; ++k) {
        const int            ci          = list[k];
        const TranLow        abs_qc      = abs(qcoeff[ci]);
        const TranLow        abs_tqc     = abs(tcoeff[ci]);
        const TranLow        abs_dqc     = abs(dqcoeff[ci]);
        const int32_t* const base_cost   = txb_costs->base_cost[nz_ctx[ci]];
        const int            rate        = base_cost[abs_qc] + av1_cost_literal(1);
        const int            rate_low    = rate - base_cost[abs_qc + 4];
        const int            dqv         = get_dqv(dequant, ci, iqm_ptr);
        const TranLow        abs_dqc_low = ((abs_qc - 1) * dqv) >> shift;
        const int64_t        rd          = RDCOST(rdmult, rate, svt_qm_coeff_dist(abs_tqc, abs_dqc, shift, qm, ci));
        const int64_t        rd_low = RDCOST(rdmult, rate_low, svt_qm_coeff_dist(abs_tqc, abs_dqc_low, shift, qm, ci));
        lower |= rd_low < rd;
    }
    if (lower) {
        return false;
    }

    // Levels 3 and more. Up to level 14 + 31, the last one of the Golomb tables, the two rates are those of
    // get_two_coeff_cost_simple() written without its branches on the level: golomb_bits_cost[0] and
    // golomb_cost_diff[0] are 0.
    int rate_high = 0;
    for (int k = 0; k < n_high; ++k) {
        const int            ci        = list[32 * 32 - 1 - k];
        const TranLow        abs_qc    = abs(qcoeff[ci]);
        const TranLow        abs_tqc   = abs(tcoeff[ci]);
        const TranLow        abs_dqc   = abs(dqcoeff[ci]);
        const int            coeff_ctx = nz_ctx[ci];
        const int32_t* const base_cost = txb_costs->base_cost[coeff_ctx];
        int                  rate, rate_low;
        if (abs_qc > COEFF_BASE_RANGE + NUM_BASE_LEVELS + 31) {
            rate = get_two_coeff_cost_simple(ci, abs_qc, coeff_ctx, txb_costs, bwl, TX_CLASS_2D, levels, &rate_low);
        } else {
            const int32_t* const lps        = txb_costs->lps_cost[get_br_ctx_2d_ac(levels, ci, bwl)];
            const int            base_range = AOMMIN(abs_qc - 1 - NUM_BASE_LEVELS, COEFF_BASE_RANGE);
            const int            r          = AOMMAX(abs_qc - COEFF_BASE_RANGE - NUM_BASE_LEVELS, 0);
            rate     = base_cost[3] + av1_cost_literal(1) + lps[base_range] + golomb_bits_cost[r];
            rate_low = rate - (abs_qc == 3 ? base_cost[7] : 0) -
                (abs_qc <= COEFF_BASE_RANGE + 1 + NUM_BASE_LEVELS ? lps[base_range + COEFF_BASE_RANGE + 1] : 0) -
                golomb_cost_diff[r];
        }
        rate_high += rate;
        const int     dqv         = get_dqv(dequant, ci, iqm_ptr);
        const TranLow abs_dqc_low = ((abs_qc - 1) * dqv) >> shift;
        const int64_t rd          = RDCOST(rdmult, rate, svt_qm_coeff_dist(abs_tqc, abs_dqc, shift, qm, ci));
        const int64_t rd_low      = RDCOST(rdmult, rate_low, svt_qm_coeff_dist(abs_tqc, abs_dqc_low, shift, qm, ci));
        lower |= (abs_dqc >= abs_tqc) & (rd_low < rd);
    }
    if (lower) {
        return false;
    }

    *accu_rate += rate_high +
        cost_low_levels_2d(si_start,
                           si_end,
                           bwl,
                           height,
                           scan,
                           iscan,
                           txb_costs,
                           levels,
                           nz_ctx,
                           false,
                           NULL,
                           NULL,
                           NULL,
                           0,
                           0,
                           NULL,
                           NULL);
    return true;
}
#endif // ARCH_AARCH64

static INLINE void update_skip(int* accu_rate, int64_t accu_dist, uint16_t* eob, int nz_num, int* nz_ci, int64_t rdmult,
                               int skip_cost, int non_skip_cost, TranLow* qcoeff, TranLow* dqcoeff, int sharpness) {
    const int64_t rd         = RDCOST(rdmult, *accu_rate + non_skip_cost, accu_dist);
    const int64_t rd_new_eob = RDCOST(rdmult, skip_cost, 0);
    if (sharpness == 0 && rd_new_eob < rd) {
        for (int i = 0; i < nz_num; ++i) {
            const int ci = nz_ci[i];
            qcoeff[ci]   = 0;
            dqcoeff[ci]  = 0;
            // no need to set up levels because this is the last step
            // levels[get_padded_idx(ci, bwl)] = 0;
        }
        *accu_rate = 0;
        *eob       = 0;
    }
}

enum {
    NO_AQ             = 0,
    VARIANCE_AQ       = 1,
    COMPLEXITY_AQ     = 2,
    CYCLIC_REFRESH_AQ = 3,
    AQ_MODE_COUNT // This should always be the last member of the enum
} UENUM1BYTE(AQ_MODE);

enum {
    NO_DELTA_Q   = 0,
    DELTA_Q_ONLY = 1,
    DELTA_Q_LF   = 2,
    DELTAQ_MODE_COUNT // This should always be the last member of the enum
} UENUM1BYTE(DELTAQ_MODE);

// These numbers are empirically obtained.
static const int plane_rd_mult[REF_TYPES][PLANE_TYPES] = {
    {17, 13},
    {16, 10},
};

/*
 * Reduce the number of non-zero quantized coefficients before getting to the main/complex RDOQ stage
 * (it performs an early check of whether to zero out each of the non-zero quantized coefficients,
 * and updates the quantized coeffs if it is determined it can be zeroed out).
 */
static INLINE void update_coeff_eob_fast(uint16_t* eob, int shift, const int16_t* dequant_ptr, const int16_t* scan,
                                         const TranLow* coeff_ptr, TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr) {
    int       eob_out = *eob;
    const int zbin[2] = {dequant_ptr[0] + ROUND_POWER_OF_TWO(dequant_ptr[0] * 70, 7),
                         dequant_ptr[1] + ROUND_POWER_OF_TWO(dequant_ptr[1] * 70, 7)};
    for (int i = *eob - 1; i >= 0; i--) {
        const int rc         = scan[i];
        const int qcoeff     = qcoeff_ptr[rc];
        const int coeff      = coeff_ptr[rc];
        const int coeff_sign = -(coeff < 0);
        int64_t   abs_coeff  = (coeff ^ coeff_sign) - coeff_sign;
        if (((abs_coeff << (1 + shift)) < zbin[rc != 0]) || (qcoeff == 0)) {
            eob_out--;
            qcoeff_ptr[rc]  = 0;
            dqcoeff_ptr[rc] = 0;
        } else {
            break;
        }
    }
    *eob = eob_out;
}

static void svt_fast_optimize_b(const TranLow* coeff_ptr, const MacroblockPlane* p, TranLow* qcoeff_ptr,
                                TranLow* dqcoeff_ptr, uint16_t* eob, TxSize tx_size, TxType tx_type)

{
    const ScanOrder* const scan_order = get_scan_order(tx_size, tx_type);
    const int16_t*         scan       = scan_order->scan;
    const int              shift      = av1_get_tx_scale_tab[tx_size];
    update_coeff_eob_fast(eob, shift, p->dequant_qtx, scan, coeff_ptr, qcoeff_ptr, dqcoeff_ptr);
}

static void svt_av1_optimize_b(PictureControlSet* pcs, ModeDecisionContext* ctx, int16_t txb_skip_context,
                               int16_t dc_sign_context, const TranLow* coeff_ptr, const MacroblockPlane* p,
                               TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, uint16_t* eob, const QuantParam* qparam,
                               TxSize tx_size, TxType tx_type, bool is_inter, uint8_t use_sharpness,
                               uint8_t delta_q_present, uint8_t picture_qp, uint32_t lambda, int plane,
                               bool light_rdoq) {
    const QmVal*           qm         = pcs->scs->static_config.enable_qmpsnr ? qparam->qmatrix : NULL;
    int                    sharpness  = 0; // No Sharpness
    const ScanOrder* const scan_order = get_scan_order(tx_size, tx_type);
    const int16_t*         scan       = scan_order->scan;
    const int              shift      = av1_get_tx_scale_tab[tx_size];
    const PlaneType        plane_type = plane;
    const TxSize           txs_ctx    = get_txsize_entropy_ctx(tx_size);
    const TxClass          tx_class   = tx_type_to_class[tx_type];
    const int              bwl        = get_txb_bwl(tx_size);
    const int              width      = get_txb_wide(tx_size);
    const int              height     = get_txb_high(tx_size);
    assert(width == (1 << bwl));
    assert(txs_ctx < TX_SIZES);
    const LvMapCoeffCost* txb_costs      = &ctx->md_rate_est_ctx->coeff_fac_bits[txs_ctx][plane_type];
    const int             eob_multi_size = txsize_log2_minus4[tx_size];
    const LvMapEobCost*   txb_eob_costs  = &ctx->md_rate_est_ctx->eob_frac_bits[eob_multi_size][plane_type];
    const int             non_skip_cost  = txb_costs->txb_skip_cost[txb_skip_context][0];
    const int             skip_cost      = txb_costs->txb_skip_cost[txb_skip_context][1];
    const int             eob_cost       = get_eob_cost(*eob, txb_eob_costs, txb_costs, tx_class);
    int                   rweight        = 100;
    const int32_t         sharpness_val  = CLIP3(0, 7, pcs->scs->static_config.sharpness);
    const int             rshift         = MAX(2, (int)sharpness_val);
    //sharp-tx is now available on every tune
    //including tune PSNR and SSIM derived based tunes
    if ((use_sharpness || pcs->scs->static_config.sharp_tx == 1) && delta_q_present && plane == 0) {
        int diff = ctx->sb_ptr->qindex - quantizer_to_qindex[picture_qp];
        //Only activate on 2 conditions: diff<0
        //or if the user controlled sharp-tx is active
        if (diff < 0 || pcs->scs->static_config.sharp_tx == 1) {
            sharpness = 1;
            rweight   = 0;
        }
    }

    if (light_rdoq) {
        rweight = 10;
    }

    const int64_t  rdmult = (((((int64_t)lambda * plane_rd_mult[is_inter][plane_type]) * rweight) / 100) + 2) >> rshift;
    uint8_t* const levels = set_levels(ctx->md_levels_buf, width, height);

    if (*eob > 1) {
        svt_av1_txb_init_levels(qcoeff_ptr, width, get_levels_rows(scan, *eob, bwl, height, tx_class), levels);
    }
    DECLARE_ALIGNED(32, int8_t, nz_ctx_buf[32 * 32]);
    int8_t*    nz_ctx       = NULL;
    const bool use_nz_cache = SVT_X86_ONLY_KERNEL_PATHS ||
        svt_av1_get_nz_map_contexts_2d_rows != svt_av1_get_nz_map_contexts_2d_rows_c;
    if (use_nz_cache && tx_class == TX_CLASS_2D && *eob > 8) {
        // the visited positions lie on the anti-diagonals up to that of the last one
        const int last = scan[*eob - 1];
        const int rows = AOMMIN(height, ((last >> bwl) + (last & (width - 1)) + 2) & ~1);
        svt_av1_get_nz_map_contexts_2d_rows(levels, tx_size, rows, nz_ctx_buf);
        nz_ctx = nz_ctx_buf;
    }
    int accu_rate = eob_cost;

    int64_t       accu_dist  = 0;
    int           si         = *eob - 1;
    const int     ci         = scan[si];
    const TranLow qc         = qcoeff_ptr[ci];
    const TranLow abs_qc     = abs(qc);
    const int     sign       = qc < 0;
    const int     max_nz_num = 4;
    int           nz_num     = 1;
    int           nz_ci[5]   = {ci, 0, 0, 0, 0};
    if (abs_qc >= 2) {
        update_coeff_general(&accu_rate,
                             &accu_dist,
                             si,
                             *eob,
                             tx_size,
                             tx_class,
                             bwl,
                             height,
                             rdmult,
                             shift,
                             dc_sign_context,
                             p->dequant_qtx,
                             scan,
                             txb_costs,
                             coeff_ptr,
                             qcoeff_ptr,
                             dqcoeff_ptr,
                             levels,
                             qparam->iqmatrix,
                             nz_ctx,
                             qm);
        --si;
    } else {
        assert(abs_qc == 1);
        const int coeff_ctx = get_lower_levels_ctx_eob(bwl, height, si);
        accu_rate += get_coeff_cost_eob(ci, abs_qc, sign, coeff_ctx, dc_sign_context, txb_costs, bwl, tx_class);

        const TranLow tqc = coeff_ptr[ci];
        const TranLow dqc = dqcoeff_ptr[ci];
        accu_dist += get_coeff_dist_diff0(tqc, dqc, shift, qm, ci);
        --si;
    }
#define UPDATE_COEFF_EOB_LOOP(tx_class_literal, nz_ctx_arg)                                       \
    for (; si >= 0 && nz_num <= max_nz_num; --si) {                                               \
        if (nz_ctx_arg) {                                                                         \
            si = skip_zero_coeffs_2d(si, 0, scan, qcoeff_ptr, nz_ctx_arg, txb_costs, &accu_rate); \
            if (si < 0) {                                                                         \
                break;                                                                            \
            }                                                                                     \
        }                                                                                         \
        update_coeff_eob(&accu_rate,                                                              \
                         &accu_dist,                                                              \
                         eob,                                                                     \
                         &nz_num,                                                                 \
                         nz_ci,                                                                   \
                         si,                                                                      \
                         tx_size,                                                                 \
                         tx_class_literal,                                                        \
                         bwl,                                                                     \
                         height,                                                                  \
                         dc_sign_context,                                                         \
                         rdmult,                                                                  \
                         shift,                                                                   \
                         p->dequant_qtx,                                                          \
                         scan,                                                                    \
                         txb_eob_costs,                                                           \
                         txb_costs,                                                               \
                         coeff_ptr,                                                               \
                         qcoeff_ptr,                                                              \
                         dqcoeff_ptr,                                                             \
                         levels,                                                                  \
                         sharpness,                                                               \
                         qparam->iqmatrix,                                                        \
                         nz_ctx_arg,                                                              \
                         qm);                                                                     \
    }
    switch (tx_class) {
    case TX_CLASS_2D:
        if (nz_ctx) {
            // the positions up to the first change, if there is one; the loop below goes on from there
            if (txb_costs->base_cost16_ok) {
                si = update_coeffs_eob_unchanged_2d(&accu_rate,
                                                    &accu_dist,
                                                    eob,
                                                    &nz_num,
                                                    nz_ci,
                                                    si,
                                                    max_nz_num,
                                                    tx_size,
                                                    bwl,
                                                    height,
                                                    dc_sign_context,
                                                    rdmult,
                                                    shift,
                                                    p->dequant_qtx,
                                                    scan,
                                                    txb_eob_costs,
                                                    txb_costs,
                                                    coeff_ptr,
                                                    qcoeff_ptr,
                                                    dqcoeff_ptr,
                                                    levels,
                                                    sharpness,
                                                    qparam->iqmatrix,
                                                    nz_ctx,
                                                    qm);
            }
            UPDATE_COEFF_EOB_LOOP(TX_CLASS_2D, nz_ctx);
        } else {
            UPDATE_COEFF_EOB_LOOP(TX_CLASS_2D, NULL);
        }
        break;
    case TX_CLASS_HORIZ:
        UPDATE_COEFF_EOB_LOOP(TX_CLASS_HORIZ, NULL);
        break;
    case TX_CLASS_VERT:
        UPDATE_COEFF_EOB_LOOP(TX_CLASS_VERT, NULL);
        break;
#undef UPDATE_COEFF_EOB_LOOP
    default:
        assert(false);
    }

    if (si == -1 && nz_num <= max_nz_num) {
        update_skip(&accu_rate,
                    accu_dist,
                    eob,
                    nz_num,
                    nz_ci,
                    rdmult,
                    skip_cost,
                    non_skip_cost,
                    qcoeff_ptr,
                    dqcoeff_ptr,
                    sharpness);
    }

    // The "simple" RDOQ loop only runs for coeffs below the eob region (needs si >= si_end,
    // and si_end >= 1). When the eob region already consumed everything (si < 1, e.g. eob==1
    // or <= max_nz_num nonzero coeffs) skip the cut-off divide and the loop dispatch entirely.
    if (si >= 1) {
        int si_end = 1; // default: full RDOQ
        if (ctx->rdoq_ctrls.cut_off_num) {
            const int cut_off_coeff = AOMMAX((width * height) >> 7,
                                             (*eob * ctx->rdoq_ctrls.cut_off_num) / ctx->rdoq_ctrls.cut_off_denum);
            si_end                  = AOMMAX(1, *eob - cut_off_coeff);
        }
#define UPDATE_COEFF_SIMPLE_LOOP(tx_class_literal, nz_ctx_arg) \
    for (; si >= si_end; --si) {                               \
        update_coeff_simple(&accu_rate,                        \
                            si,                                \
                            *eob,                              \
                            tx_size,                           \
                            tx_class_literal,                  \
                            bwl,                               \
                            rdmult,                            \
                            shift,                             \
                            p->dequant_qtx,                    \
                            scan,                              \
                            txb_costs,                         \
                            coeff_ptr,                         \
                            qcoeff_ptr,                        \
                            dqcoeff_ptr,                       \
                            levels,                            \
                            qparam->iqmatrix,                  \
                            nz_ctx_arg,                        \
                            qm);                               \
    }
        switch (tx_class) {
        case TX_CLASS_2D:
#ifdef ARCH_X86_64
            if (nz_ctx && svt_aom_use_avx2 && si - si_end + 1 >= AOMMAX(32, width * height / 2)) {
                si = update_simple_2d_batch(&accu_rate,
                                            si,
                                            si_end,
                                            width * height,
                                            tx_size,
                                            bwl,
                                            rdmult,
                                            shift,
                                            p->dequant_qtx,
                                            scan,
                                            txb_costs,
                                            coeff_ptr,
                                            qcoeff_ptr,
                                            dqcoeff_ptr,
                                            levels,
                                            qparam->iqmatrix,
                                            nz_ctx,
                                            qm);
                break;
            }
#endif
            if (nz_ctx) {
#if defined(ARCH_AARCH64)
                // most blocks keep all their coefficients here, and then only the rate is needed
                if (si >= si_end && txb_costs->base_cost16_ok &&
                    cost_coeffs_if_unchanged_2d(&accu_rate,
                                                si,
                                                si_end,
                                                bwl,
                                                height,
                                                rdmult,
                                                shift,
                                                p->dequant_qtx,
                                                scan,
                                                scan_order->iscan,
                                                txb_costs,
                                                coeff_ptr,
                                                qcoeff_ptr,
                                                dqcoeff_ptr,
                                                levels,
                                                qparam->iqmatrix,
                                                nz_ctx,
                                                qm)) {
                    si = si_end - 1;
                    break;
                }
#endif
                UPDATE_COEFF_SIMPLE_LOOP(TX_CLASS_2D, nz_ctx);
            } else {
                UPDATE_COEFF_SIMPLE_LOOP(TX_CLASS_2D, NULL);
            }
            break;
        case TX_CLASS_HORIZ:
            UPDATE_COEFF_SIMPLE_LOOP(TX_CLASS_HORIZ, NULL);
            break;
        case TX_CLASS_VERT:
            UPDATE_COEFF_SIMPLE_LOOP(TX_CLASS_VERT, NULL);
            break;
#undef UPDATE_COEFF_SIMPLE_LOOP
        default:
            assert(false);
        }
    }

    // DC position
    if (si == 0) {
        // no need to update accu_dist because it's not used after this point
        int64_t dummy_dist = 0;
        update_coeff_general(&accu_rate,
                             &dummy_dist,
                             si,
                             *eob,
                             tx_size,
                             tx_class,
                             bwl,
                             height,
                             rdmult,
                             shift,
                             dc_sign_context,
                             p->dequant_qtx,
                             scan,
                             txb_costs,
                             coeff_ptr,
                             qcoeff_ptr,
                             dqcoeff_ptr,
                             levels,
                             qparam->iqmatrix,
                             NULL,
                             qm);
    }
    // a cut-off pass (si_end > 1) does not cost the positions below si_end, so its rate is not the full rate
    ctx->rdoq_rate        = accu_rate;
    ctx->rdoq_rate_qcoeff = si > 0 ? NULL : qcoeff_ptr;
    ctx->rdoq_rate_eob    = *eob;
    ctx->rdoq_rate_key    = get_rdoq_rate_key(tx_size, tx_type, plane_type, txb_skip_context, dc_sign_context);
}

static INLINE TxSize aom_av1_get_adjusted_tx_size(TxSize tx_size) {
    switch (tx_size) {
    case TX_64X64:
    case TX_64X32:
    case TX_32X64:
        return TX_32X32;
    case TX_64X16:
        return TX_32X16;
    case TX_16X64:
        return TX_16X32;
    default:
        return tx_size;
    }
}

void svt_aom_quantize_inv_quantize_light(PictureControlSet* pcs, int32_t* coeff, int32_t* quant_coeff,
                                         int32_t* recon_coeff, uint32_t qindex, TxSize txsize, uint16_t* eob,
                                         uint32_t bit_depth, TxType tx_type) {
    EncodeContext* enc_ctx = pcs->scs->enc_ctx;

    uint32_t q_index = qindex;

    const ScanOrder* const scan_order = get_scan_order(txsize, tx_type);

    const int32_t n_coeffs = av1_get_max_eob(txsize);

    int32_t qmatrix_level = (IS_2D_TRANSFORM(tx_type) && pcs->ppcs->frm_hdr.quantization_params.using_qmatrix)

        ? pcs->ppcs->frm_hdr.quantization_params.qm[PLANE_Y]

        : NUM_QM_LEVELS - 1;

    TxSize adjusted_tx_size = aom_av1_get_adjusted_tx_size(txsize);

    const QmVal* q_matrix = pcs->ppcs->gqmatrix[qmatrix_level][PLANE_Y][adjusted_tx_size];

    const QmVal* iq_matrix = pcs->ppcs->giqmatrix[qmatrix_level][PLANE_Y][adjusted_tx_size];

    if (q_matrix == NULL && iq_matrix == NULL) {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
        if (bit_depth > EB_EIGHT_BIT) {
            svt_aom_highbd_quantize_b((TranLow*)coeff,
                                      n_coeffs,
                                      enc_ctx->quants_bd.y_zbin[q_index],
                                      enc_ctx->quants_bd.y_round[q_index],
                                      enc_ctx->quants_bd.y_quant[q_index],
                                      enc_ctx->quants_bd.y_quant_shift[q_index],
                                      quant_coeff,
                                      (TranLow*)recon_coeff,
                                      enc_ctx->deq_bd.v_dequant_qtx[q_index],
                                      eob,
                                      scan_order->scan,
                                      scan_order->iscan,
                                      q_matrix,
                                      iq_matrix,
                                      av1_get_tx_scale_tab[txsize]);
        } else
#else
        UNUSED(bit_depth);
#endif
        {
            svt_aom_quantize_b((TranLow*)coeff,
                               n_coeffs,
                               enc_ctx->quants_8bit.v_zbin[q_index],
                               enc_ctx->quants_8bit.v_round[q_index],
                               enc_ctx->quants_8bit.v_quant[q_index],
                               enc_ctx->quants_8bit.v_quant_shift[q_index],
                               quant_coeff,
                               (TranLow*)recon_coeff,
                               enc_ctx->deq_8bit.y_dequant_qtx[q_index],
                               eob,
                               scan_order->scan,
                               scan_order->iscan,
                               q_matrix,
                               iq_matrix,
                               av1_get_tx_scale_tab[txsize]);
        }
    } else {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
        if (bit_depth > EB_EIGHT_BIT) {
            svt_av1_highbd_quantize_b_qm((TranLow*)coeff,
                                         n_coeffs,
                                         enc_ctx->quants_bd.y_zbin[q_index],
                                         enc_ctx->quants_bd.y_round[q_index],
                                         enc_ctx->quants_bd.y_quant[q_index],
                                         enc_ctx->quants_bd.y_quant_shift[q_index],
                                         quant_coeff,
                                         (TranLow*)recon_coeff,
                                         enc_ctx->deq_bd.v_dequant_qtx[q_index],
                                         eob,
                                         scan_order->scan,
                                         scan_order->iscan,
                                         q_matrix,
                                         iq_matrix,
                                         av1_get_tx_scale_tab[txsize]);
        } else
#endif
        {
            svt_av1_quantize_b_qm((TranLow*)coeff,
                                  n_coeffs,
                                  enc_ctx->quants_8bit.v_zbin[q_index],
                                  enc_ctx->quants_8bit.v_round[q_index],
                                  enc_ctx->quants_8bit.v_quant[q_index],
                                  enc_ctx->quants_8bit.v_quant_shift[q_index],
                                  quant_coeff,
                                  (TranLow*)recon_coeff,
                                  enc_ctx->deq_8bit.y_dequant_qtx[q_index],
                                  eob,
                                  scan_order->scan,
                                  scan_order->iscan,
                                  q_matrix,
                                  iq_matrix,
                                  av1_get_tx_scale_tab[txsize]);
        }
    }
}

// See av1_get_txb_entropy_context in libaom. Reference: sum |quant_coeff| over the eob coded coeffs
// in scan order, capped at COEFF_CONTEXT_MASK; the caller applies the clamp + DC sign. (The SIMD
// kernels additionally switch to a linear whole-block sum for dense blocks; the C reference stays
// simple and eob-bounded.)
int32_t svt_av1_compute_cul_level_c(const int16_t* const scan, const int32_t* const quant_coeff, int32_t eob,
                                    int32_t n_coeffs) {
    (void)n_coeffs;
    int32_t cul_level = 0;
    for (int32_t c = 0; c < eob; ++c) {
        cul_level += ABS(quant_coeff[scan[c]]);
        if (cul_level >= COEFF_CONTEXT_MASK) {
            break;
        }
    }
    return cul_level;
}

// Retract EOB by removing trailing low-magnitude coefficients separated by zero gaps
// Tracks symbol-count knees at levels 3/6/9/12 and golomb tail at 15+.
static INLINE int32_t ec_shave_est_zero_rate_save(int32_t ref_level, int32_t bit_cost) {
    int32_t save = ((ref_level > 3) + (ref_level > 6) + (ref_level > 9) + (ref_level > 12)) * bit_cost;
    if (ref_level > 14) {
        save += get_golomb_cost(ref_level);
    }
    return save;
}

static INLINE uint16_t shave_coeff(int32_t* quant_buf, int32_t* recon_buf, const int32_t* tcoeff, uint16_t eob,
                                   TxSize tx_size, TxType tx_type, uint32_t lambda, const CoeffShavingCtrls* ctrls,
                                   const QmVal* qm) {
    const int16_t* const scan             = get_scan_order(tx_size, tx_type)->scan;
    const int            level_th         = ctrls->level_threshold;
    const int            gap_th           = ctrls->zero_gap_threshold;
    int                  updated_eob      = (int)eob;
    int                  prev_nz_scan_idx = updated_eob - 2;

    // Two-phase design rationale:
    // 1) Run a cheap structural pass first (gap/level only, no RD math) to retract EOB quickly.
    // 2) Then run the expensive RD-gated pass only on the shortened tail.

    // Phase 1: trailing coeff zeroing by zero-gap criterion.
    while (updated_eob > 1) {
        const int     last_scan_idx = updated_eob - 1;
        const int     last_pos      = scan[last_scan_idx];
        const int32_t val           = quant_buf[last_pos];
        const int32_t abs_val       = (val < 0) ? -val : val;

        // Current trailing coeff is not eligible for shaving.
        // Since phase 2 obeys the same level-threshold rule, we are done.
        if (abs_val > level_th) {
            return (uint16_t)updated_eob;
        }

        while (prev_nz_scan_idx >= 0) {
            const int pos = scan[prev_nz_scan_idx];
            if (quant_buf[pos] != 0) {
                break;
            }
            --prev_nz_scan_idx;
        }

        if (prev_nz_scan_idx < 0) {
            break;
        }

        const int gap = last_scan_idx - prev_nz_scan_idx - 1;
        if (gap < gap_th) {
            break;
        }

        quant_buf[last_pos] = 0;
        recon_buf[last_pos] = 0;

        updated_eob = prev_nz_scan_idx + 1;
        --prev_nz_scan_idx;
    }

    // Nothing more to do if RD shaving is disabled or no trailing coeff remains.
    if (ctrls->rd_zero_strength <= 0 || updated_eob <= 1) {
        return (uint16_t)updated_eob;
    }

    const int     shift         = av1_get_tx_scale_tab[tx_size];
    const int32_t bit_cost      = av1_cost_literal(1);
    const int64_t rd_rate_scale = (int64_t)ctrls->rd_zero_strength;

    // Fast path: only |level| == 1 is eligible.
    if (level_th == 1) {
        while (updated_eob > 1) {
            const int     last_scan_idx = updated_eob - 1;
            const int     last_pos      = scan[last_scan_idx];
            const int32_t val           = quant_buf[last_pos];
            const int32_t abs_val       = (val >= 0) ? val : -val;

            if (abs_val > 1) {
                break;
            }

            const TranLow tqc      = (TranLow)tcoeff[last_pos];
            const TranLow dqc_cur  = (TranLow)recon_buf[last_pos];
            const int64_t dist_cur = svt_qm_coeff_dist(tqc, dqc_cur, shift, qm, last_pos);
            const int64_t dist_new = svt_qm_coeff_dist(tqc, 0, shift, qm, last_pos);

            // For |level| == 1, ec_shave_est_zero_rate_save() contributes 0.
            const int64_t rate_save = (int64_t)bit_cost * rd_rate_scale;

            const int64_t dist_term = (dist_new - dist_cur) * ((int64_t)1 << RDDIV_BITS);
            const int64_t rate_term = ROUND_POWER_OF_TWO(rate_save * lambda, AV1_PROB_COST_SHIFT);
            if (dist_term >= rate_term) {
                break;
            }

            quant_buf[last_pos] = 0;
            recon_buf[last_pos] = 0;

            int next_eob = last_scan_idx;
            while (next_eob > 0 && quant_buf[scan[next_eob - 1]] == 0) {
                --next_eob;
            }
            updated_eob = next_eob;
        }

        return (uint16_t)updated_eob;
    }

    // Generic phase 2 for level_threshold > 1.
    while (updated_eob > 1) {
        const int     last_scan_idx = updated_eob - 1;
        const int     last_pos      = scan[last_scan_idx];
        const int32_t val           = quant_buf[last_pos];
        const int32_t abs_val       = (val >= 0) ? val : -val;

        if (abs_val > level_th) {
            break;
        }

        const int64_t rate_save = (int64_t)(ec_shave_est_zero_rate_save(abs_val, bit_cost) + bit_cost) * rd_rate_scale;

        const TranLow tqc      = (TranLow)tcoeff[last_pos];
        const TranLow dqc_cur  = (TranLow)recon_buf[last_pos];
        const int64_t dist_cur = svt_qm_coeff_dist(tqc, dqc_cur, shift, qm, last_pos);
        const int64_t dist_new = svt_qm_coeff_dist(tqc, 0, shift, qm, last_pos);

        const int64_t dist_term = (dist_new - dist_cur) * ((int64_t)1 << RDDIV_BITS);
        const int64_t rate_term = ROUND_POWER_OF_TWO(rate_save * lambda, AV1_PROB_COST_SHIFT);
        if (dist_term >= rate_term) {
            break;
        }

        quant_buf[last_pos] = 0;
        recon_buf[last_pos] = 0;

        int next_eob = last_scan_idx;
        while (next_eob > 0 && quant_buf[scan[next_eob - 1]] == 0) {
            --next_eob;
        }
        updated_eob = next_eob;
    }

    return (uint16_t)updated_eob;
}

// eob<=1 is a single (possibly zero) DC coefficient whose raw level is |dc|; eob>1 uses the ISA
// kernel (scan/gather for sparse blocks, linear for dense). The clamp + DC sign is applied here
// once, shared by both paths and all ISA variants.
static INLINE uint8_t compute_cul_level_fast(const int16_t* const scan, const int32_t* const quant_coeff,
                                             int32_t n_coeffs, uint16_t* eob) {
    int32_t cul_level = (*eob <= 1) ? abs(quant_coeff[0])
                                    : svt_av1_compute_cul_level(scan, quant_coeff, *eob, n_coeffs);
    cul_level         = AOMMIN(COEFF_CONTEXT_MASK, cul_level);
    set_dc_sign(&cul_level, quant_coeff[0]);
    return (uint8_t)cul_level;
}

// Sequence tables have zero deltas and are shared by concurrent pictures.
// Select AC lanes from one row and DC from another without modifying the tables.
void svt_aom_get_quantizer(const Quants* quants, const Dequants* deq, int plane, int dc_index, int ac_index,
                           int16_t params[7][8], MacroblockPlane* result) {
    assert(plane >= PLANE_Y && plane <= PLANE_V);
    assert(dc_index >= 0 && dc_index < QINDEX_RANGE && ac_index >= 0 && ac_index < QINDEX_RANGE);
    const int16_t* ac[7];
    const int16_t* dc[7];
    if (plane == 0) {
        ac[0] = quants->y_quant[ac_index];
        dc[0] = quants->y_quant[dc_index];
        ac[1] = quants->y_quant_fp[ac_index];
        dc[1] = quants->y_quant_fp[dc_index];
        ac[2] = quants->y_round_fp[ac_index];
        dc[2] = quants->y_round_fp[dc_index];
        ac[3] = quants->y_quant_shift[ac_index];
        dc[3] = quants->y_quant_shift[dc_index];
        ac[4] = quants->y_zbin[ac_index];
        dc[4] = quants->y_zbin[dc_index];
        ac[5] = quants->y_round[ac_index];
        dc[5] = quants->y_round[dc_index];
        ac[6] = deq->y_dequant_qtx[ac_index];
        dc[6] = deq->y_dequant_qtx[dc_index];
    } else if (plane == 1) {
        ac[0] = quants->u_quant[ac_index];
        dc[0] = quants->u_quant[dc_index];
        ac[1] = quants->u_quant_fp[ac_index];
        dc[1] = quants->u_quant_fp[dc_index];
        ac[2] = quants->u_round_fp[ac_index];
        dc[2] = quants->u_round_fp[dc_index];
        ac[3] = quants->u_quant_shift[ac_index];
        dc[3] = quants->u_quant_shift[dc_index];
        ac[4] = quants->u_zbin[ac_index];
        dc[4] = quants->u_zbin[dc_index];
        ac[5] = quants->u_round[ac_index];
        dc[5] = quants->u_round[dc_index];
        ac[6] = deq->u_dequant_qtx[ac_index];
        dc[6] = deq->u_dequant_qtx[dc_index];
    } else {
        ac[0] = quants->v_quant[ac_index];
        dc[0] = quants->v_quant[dc_index];
        ac[1] = quants->v_quant_fp[ac_index];
        dc[1] = quants->v_quant_fp[dc_index];
        ac[2] = quants->v_round_fp[ac_index];
        dc[2] = quants->v_round_fp[dc_index];
        ac[3] = quants->v_quant_shift[ac_index];
        dc[3] = quants->v_quant_shift[dc_index];
        ac[4] = quants->v_zbin[ac_index];
        dc[4] = quants->v_zbin[dc_index];
        ac[5] = quants->v_round[ac_index];
        dc[5] = quants->v_round[dc_index];
        ac[6] = deq->v_dequant_qtx[ac_index];
        dc[6] = deq->v_dequant_qtx[dc_index];
    }
    if (dc_index != ac_index) {
        for (int i = 0; i < 7; ++i) {
            memcpy(params[i], ac[i], sizeof(params[i]));
            params[i][0] = dc[i][0];
            ac[i]        = params[i];
        }
    }
    result->quant_qtx       = ac[0];
    result->quant_fp_qtx    = ac[1];
    result->round_fp_qtx    = ac[2];
    result->quant_shift_qtx = ac[3];
    result->zbin_qtx        = ac[4];
    result->round_qtx       = ac[5];
    result->dequant_qtx     = ac[6];
}

void svt_av1_perform_noise_normalization(MacroblockPlane* p, QuantParam* qparam, TranLow* coeff_ptr,
                                         TranLow* qcoeff_ptr, TranLow* dqcoeff_ptr, TxSize tx_size, TxType tx_type,
                                         uint16_t* eob, PictureControlSet* pcs) {
    const int              shift              = av1_get_tx_scale_tab[tx_size];
    const int              width              = get_txb_wide(tx_size);
    const int              height             = get_txb_high(tx_size);
    const ScanOrder* const scan_order         = get_scan_order(tx_size, tx_type);
    const int16_t*         scan               = scan_order->scan;
    const uint8_t          noisenorm_strength = pcs->scs->static_config.noise_norm_strength;

    // If block is too small, terminate early
    if (width == 4 && height == 4) {
        return;
    }

    // If noisenorm_strength is 0, terminate early
    if (noisenorm_strength < 1) {
        return;
    }

    int     best_si                  = -1;
    int     best_smallest_energy_gap = INT_MAX;
    TranLow best_qc_low;
    TranLow best_dqc_low;
    int     thresh;

    // Determine threshold based on user-configurable noisenorm_strength
    switch (noisenorm_strength) {
    case 1:
        thresh = 9;
        break;
    case 2:
        thresh = 8;
        break;
    case 3:
        thresh = 6;
        break;
    default:
        thresh = 4;
        break;
    }

    if (*eob > 1) {
        // Textured block, boost the most suitable AC coefficient within the EOB range
        for (int si = 1; si < *eob; si++) {
            const int     ci   = scan[si];
            const TranLow tqc  = coeff_ptr[ci];
            const TranLow qc   = qcoeff_ptr[ci];
            const TranLow dqc  = dqcoeff_ptr[ci];
            const int     sign = (tqc < 0) ? 1 : 0;

            // Found candidate coefficient to boost (that's not being rounded up)
            if (dqc != 0 && (abs(tqc) - abs(dqc)) > 0) {
                const int dqv = get_dqv(p->dequant_qtx, ci, qparam->iqmatrix);
                TranLow   qc_low;
                TranLow   dqc_low;

                TranLow abs_qc = (abs(qc) + 1) + 1; // add 1 as get_qc_dqc_low() expects it
                get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);

                // Find energy gap and ratio
                int energy_gap   = abs(dqc_low - tqc);
                int dq_step_size = abs(dqc_low - dqc);
                int ratio        = ((dq_step_size - energy_gap) << 4) / dq_step_size;

                // Found coefficient with smaller energy gap, store it and continue
                // "Energy gain/quant step size" ratio should be at least 6/16 to avoid boosting picked coeffs too much
                // But we'll let users decide the threshold with the parameter
                if (ratio >= thresh) {
                    best_si      = si;
                    best_qc_low  = qc_low;
                    best_dqc_low = dqc_low;
                }
            }
        }
    } else if (*eob == 1) {
        // Flat block, try to revive the most suitable AC coefficient not too far from DC
        for (int si = 1; si < (width * height / 16); si++) {
            const int     ci   = scan[si];
            const TranLow tqc  = coeff_ptr[ci];
            const TranLow dqc  = dqcoeff_ptr[ci];
            const int     sign = (tqc < 0) ? 1 : 0;

            if (dqc == 0 && tqc != 0) {
                // Found candidate coefficient (got quantized to 0)
                const int dqv = get_dqv(p->dequant_qtx, ci, qparam->iqmatrix);
                TranLow   qc_low;
                TranLow   dqc_low;

                TranLow abs_qc = 1 + 1; // add 1 as get_qc_dqc_low() expects it
                get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);

                // Find energy gap and ratio
                int energy_gap   = abs(dqc_low - tqc);
                int dq_step_size = abs(dqc_low - dqc);
                int ratio        = ((dq_step_size - energy_gap) << 4) / dq_step_size;

                // Found coefficient with smaller energy gap, store it and continue
                // "Energy gain/quant step size" ratio should be at least 6/16 to avoid boosting picked coeffs too much
                // But we'll let users decide the threshold with the parameter
                if (ratio >= thresh && energy_gap < best_smallest_energy_gap) {
                    best_smallest_energy_gap = energy_gap;
                    best_si                  = si;
                    best_qc_low              = qc_low;
                    best_dqc_low             = dqc_low;
                }
            }
        }
    }

    if (best_si > 0) {
        int best_ci          = scan[best_si];
        qcoeff_ptr[best_ci]  = best_qc_low;
        dqcoeff_ptr[best_ci] = best_dqc_low;

        *eob = (best_si >= *eob) ? (best_si + 1) : *eob;
    }
}

uint8_t svt_aom_quantize_inv_quantize(PictureControlSet* pcs, ModeDecisionContext* ctx, int32_t* coeff,
                                      int32_t* quant_coeff, int32_t* recon_coeff, uint32_t qindex,
                                      int32_t segmentation_qp_offset, TxSize txsize, uint16_t* eob,
                                      uint32_t component_type, uint32_t bit_depth, TxType tx_type,
                                      int16_t txb_skip_context, int16_t dc_sign_context, PredictionMode pred_mode,
                                      uint32_t lambda, bool is_encode_pass) {
    ctx->rdoq_rate_qcoeff = NULL;

    SequenceControlSet* scs     = pcs->scs;
    EncodeContext*      enc_ctx = scs->enc_ctx;
    int32_t             plane   = component_type == COMPONENT_LUMA ? PLANE_Y
                                                                   : (component_type == COMPONENT_CHROMA_CB ? PLANE_U : PLANE_V);

    int32_t qmatrix_level = (IS_2D_TRANSFORM(tx_type) && pcs->ppcs->frm_hdr.quantization_params.using_qmatrix)
        ? pcs->ppcs->frm_hdr.quantization_params.qm[plane]
        : NUM_QM_LEVELS - 1;

    TxSize          adjusted_tx_size = aom_av1_get_adjusted_tx_size(txsize);
    MacroblockPlane candidate_plane;
    const QmVal*    q_matrix  = pcs->ppcs->gqmatrix[qmatrix_level][plane][adjusted_tx_size];
    const QmVal*    iq_matrix = pcs->ppcs->giqmatrix[qmatrix_level][plane][adjusted_tx_size];
    int32_t         q_index   = pcs->ppcs->frm_hdr.delta_q_params.delta_q_present
        ? qindex
        : pcs->ppcs->frm_hdr.quantization_params.base_q_idx;
    if (segmentation_qp_offset != 0) {
        q_index = CLIP3(0, 255, q_index + segmentation_qp_offset);
    }
    const QuantizationParams* quant_params = &pcs->ppcs->frm_hdr.quantization_params;
    const int                 dc_index     = CLIP3(0, 255, q_index + quant_params->delta_q_dc[plane]);
    const int                 ac_index     = CLIP3(0, 255, q_index + quant_params->delta_q_ac[plane]);
    DECLARE_ALIGNED(16, int16_t, local_quant_params[7][8]);
    svt_aom_get_quantizer(bit_depth == EB_EIGHT_BIT ? &enc_ctx->quants_8bit : &enc_ctx->quants_bd,
                          bit_depth == EB_EIGHT_BIT ? &enc_ctx->deq_8bit : &enc_ctx->deq_bd,
                          plane,
                          dc_index,
                          ac_index,
                          local_quant_params,
                          &candidate_plane);

    const ScanOrder* const scan_order = get_scan_order(txsize, tx_type);

    const int32_t n_coeffs = av1_get_max_eob(txsize);

    QuantParam qparam;

    qparam.log_scale = av1_get_tx_scale_tab[txsize];
    qparam.tx_size   = txsize;
    qparam.qmatrix   = q_matrix;
    qparam.iqmatrix  = iq_matrix;

    bool is_inter = (pred_mode >= NEARESTMV);
    bool perform_rdoq;

    // If rdoq_level is specified in the command line instruction, set perform_rdoq accordingly. RDOQ is off on lossless
    // frames (set_rdoq_controls()).
    perform_rdoq = (ctx->mds_do_rdoq || is_encode_pass) && ctx->rdoq_ctrls.enabled;
    if (!is_encode_pass) {
        if ((ctx->rdoq_ctrls.dct_dct_only && tx_type != DCT_DCT) ||
            (ctx->rdoq_ctrls.skip_uv && component_type != COMPONENT_LUMA)) {
            perform_rdoq = 0;
        }
    }
    if (perform_rdoq) {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
        if ((bit_depth > EB_EIGHT_BIT) || (is_encode_pass && SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline))) {
            svt_av1_highbd_quantize_fp_facade((TranLow*)coeff,
                                              n_coeffs,
                                              &candidate_plane,
                                              quant_coeff,
                                              (TranLow*)recon_coeff,
                                              eob,
                                              scan_order,
                                              &qparam);
        } else
#endif
        {
            svt_av1_quantize_fp_facade((TranLow*)coeff,
                                       n_coeffs,
                                       &candidate_plane,
                                       quant_coeff,
                                       (TranLow*)recon_coeff,
                                       eob,
                                       scan_order,
                                       &qparam);
        }
    } else {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
        if ((bit_depth > EB_EIGHT_BIT) || (is_encode_pass && SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline))) {
            svt_av1_highbd_quantize_b_facade((TranLow*)coeff,
                                             n_coeffs,
                                             &candidate_plane,
                                             quant_coeff,
                                             (TranLow*)recon_coeff,
                                             eob,
                                             scan_order,
                                             &qparam);
        } else
#endif
        {
            av1_quantize_b_facade_ii((TranLow*)coeff,
                                     n_coeffs,
                                     &candidate_plane,
                                     quant_coeff,
                                     (TranLow*)recon_coeff,
                                     eob,
                                     scan_order,
                                     &qparam);
        }
    }
    if (perform_rdoq && *eob != 0) {
        int width  = tx_size_wide[txsize];
        int height = tx_size_high[txsize];
        // eob_perc >= th  <=>  eob*100 >= th*(w*h) for positive integers; avoids a per-TU divide.
        const int eob_scaled = (*eob) * 100;
        const int wh         = width * height;
        if (eob_scaled >= ctx->rdoq_ctrls.eob_th * wh) {
            perform_rdoq = 0;
        }
        if (perform_rdoq && (eob_scaled >= ctx->rdoq_ctrls.eob_fast_th * wh)) {
            svt_fast_optimize_b(
                (TranLow*)coeff, &candidate_plane, quant_coeff, (TranLow*)recon_coeff, eob, txsize, tx_type);
        }
        if (perform_rdoq == 0) {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
            if ((bit_depth > EB_EIGHT_BIT) ||
                (is_encode_pass && SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline))) {
                svt_av1_highbd_quantize_b_facade((TranLow*)coeff,
                                                 n_coeffs,
                                                 &candidate_plane,
                                                 quant_coeff,
                                                 (TranLow*)recon_coeff,
                                                 eob,
                                                 scan_order,
                                                 &qparam);
            } else
#endif
            {
                av1_quantize_b_facade_ii((TranLow*)coeff,
                                         n_coeffs,
                                         &candidate_plane,
                                         quant_coeff,
                                         (TranLow*)recon_coeff,
                                         eob,
                                         scan_order,
                                         &qparam);
            }
        }
    }

    bool light_rdoq = false;

    // have rdoq be lightly performed for blocks with very low dc saturation under certain conditions
    // to prevent cases of color blotching due to aggressive coefficient decimation/reduction
    if (is_encode_pass && tx_type != IDTX && component_type != COMPONENT_LUMA && *eob > 0) {
        const TranLow dc = quant_coeff[0];

        if (dc >= -1 && dc <= 1 && *eob <= (n_coeffs / 16)) {
            light_rdoq = true;
        } else if (dc >= -4 && dc <= 4 && *eob <= 1) {
            light_rdoq = true;
        }
    }

    if (perform_rdoq && *eob != 0) {
        // Perform rdoq
        svt_av1_optimize_b(pcs,
                           ctx,
                           txb_skip_context,
                           dc_sign_context,
                           (TranLow*)coeff,
                           &candidate_plane,
                           quant_coeff,
                           (TranLow*)recon_coeff,
                           eob,
                           &qparam,
                           txsize,
                           tx_type,
                           is_inter,
                           scs->vq_ctrls.sharpness_ctrls.rdoq,
                           pcs->ppcs->frm_hdr.delta_q_params.delta_q_present,
                           pcs->ppcs->picture_qp,
                           lambda,
                           (component_type == COMPONENT_LUMA) ? 0 : 1,
                           light_rdoq);
    }

    // Apply coefficient shaving for luma after all quantization/RDOQ is complete.
    // This catches all luma quantize paths (light PD1, regular TX, encode pass)
    // in a single place.
    if (component_type == COMPONENT_LUMA && ctx->coeff_shaving_ctrls.enabled && *eob > 1) {
        *eob                  = shave_coeff(quant_coeff,
                           recon_coeff,
                           coeff,
                           *eob,
                           txsize,
                           tx_type,
                           lambda,
                           &ctx->coeff_shaving_ctrls,
                           pcs->scs->static_config.enable_qmpsnr ? q_matrix : NULL);
        ctx->rdoq_rate_qcoeff = NULL;
    }

    if (is_encode_pass && *eob != 0 && tx_type != IDTX && (component_type == COMPONENT_LUMA)) {
        svt_av1_perform_noise_normalization(
            &candidate_plane, &qparam, (TranLow*)coeff, quant_coeff, (TranLow*)recon_coeff, txsize, tx_type, eob, pcs);
    }

    if (!ctx->rate_est_ctrls.update_skip_ctx_dc_sign_ctx) {
        return 0;
    }

    // A luma candidate of MD stage 1 or 2 is quantized again at stage 3 before its context level can reach the
    // block: md_stage_3() runs full_loop_core() on every candidate it keeps. Before that the stored level is
    // read only at transform depths above 0, where tx_update_neighbor_arrays() feeds it to the contexts of the
    // next transform block (stages 1 and 2 do not search depths, but some block sizes are forced to depth 1:
    // see get_start_end_tx_depth()). At depth 0 the scan that derives the level is therefore left out.
    if (!is_encode_pass && component_type == COMPONENT_LUMA && ctx->pd_pass == PD_PASS_1 &&
        (ctx->md_stage == MD_STAGE_1 || ctx->md_stage == MD_STAGE_2) && ctx->tx_depth == 0) {
        return 0;
    }
    // Derive cul_level
    return compute_cul_level_fast(scan_order->scan, quant_coeff, n_coeffs, eob);
}

void svt_aom_inv_transform_recon_wrapper(PictureControlSet* pcs, ModeDecisionContext* ctx, uint8_t* pred_buffer,
                                         uint32_t pred_offset, uint32_t pred_stride, uint8_t* rec_buffer,
                                         uint32_t rec_offset, uint32_t rec_stride, int32_t* rec_coeff_buffer,
                                         uint32_t coeff_offset, bool hbd, TxSize txsize, TxType transform_type,
                                         PlaneType component_type, uint32_t eob) {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (hbd) {
        svt_aom_inv_transform_recon(rec_coeff_buffer + coeff_offset,
                                    CONVERT_TO_BYTEPTR(((uint16_t*)pred_buffer) + pred_offset),
                                    pred_stride,
                                    CONVERT_TO_BYTEPTR(((uint16_t*)rec_buffer) + rec_offset),
                                    rec_stride,
                                    txsize,
                                    EB_TEN_BIT,
                                    transform_type,
                                    component_type,
                                    eob,
                                    svt_av1_is_lossless_segment(pcs, ctx->blk_ptr->segment_id));
    } else
#else
    (void)hbd;
#endif
    {
        svt_aom_inv_transform_recon8bit(rec_coeff_buffer + coeff_offset,
                                        pred_buffer + pred_offset,
                                        pred_stride,
                                        rec_buffer + rec_offset,
                                        rec_stride,
                                        txsize,
                                        transform_type,
                                        component_type,
                                        eob,
                                        svt_av1_is_lossless_segment(pcs, ctx->blk_ptr->segment_id));
    }
}

// Computes an EOB-based approximation of chroma coefficient rate.
// Returns true if the approximation was applied; false if full estimation is required.
static bool skip_chroma_rate_est(const ModeDecisionContext* ctx, const ModeDecisionCandidateBuffer* cand_bf,
                                 COMPONENT_TYPE component_type, uint32_t tx_width_uv, uint32_t tx_height_uv,
                                 uint64_t* cb_coeff_bits, uint64_t* cr_coeff_bits) {
    // lvl=1 always uses full estimation; lvl=0 and lvl>=2 use approximation
    if (!(ctx->rate_est_ctrls.coeff_rate_est_lvl >= 2 || ctx->rate_est_ctrls.coeff_rate_est_lvl == 0)) {
        return false;
    }
    const uint64_t th = ((uint64_t)tx_width_uv * tx_height_uv) >> 6;
    if (component_type == COMPONENT_CHROMA || component_type == COMPONENT_CHROMA_CB) {
        if (cand_bf->eob.u[0] < th) {
            *cb_coeff_bits = cand_bf->eob.u[0] ? (3000 + (uint64_t)cand_bf->eob.u[0] * 500) : 0;
        } else if (ctx->rate_est_ctrls.coeff_rate_est_lvl == 0) {
            *cb_coeff_bits = cand_bf->eob.u[0] ? (1500 + (uint64_t)cand_bf->eob.u[0] * 50) : 0;
        } else {
            return false;
        }
    }
    if (component_type == COMPONENT_CHROMA || component_type == COMPONENT_CHROMA_CR) {
        if (cand_bf->eob.v[0] < th) {
            *cr_coeff_bits = cand_bf->eob.v[0] ? (3000 + (uint64_t)cand_bf->eob.v[0] * 500) : 0;
        } else if (ctx->rate_est_ctrls.coeff_rate_est_lvl == 0) {
            *cr_coeff_bits = cand_bf->eob.v[0] ? (1500 + (uint64_t)cand_bf->eob.v[0] * 50) : 0;
        } else {
            return false;
        }
    }
    return true;
}

/*
  tx path for light PD1 chroma
*/
void svt_aom_full_loop_chroma_light_pd1(PictureControlSet* pcs, ModeDecisionContext* ctx,
                                        ModeDecisionCandidateBuffer* cand_bf, EbPictureBufferDesc* input_pic,
                                        uint32_t input_cb_origin_in_index, uint32_t blk_chroma_origin_index,
                                        COMPONENT_TYPE component_type, uint32_t chroma_qindex,
                                        uint64_t cb_full_distortion[DIST_CALC_TOTAL],
                                        uint64_t cr_full_distortion[DIST_CALC_TOTAL], uint64_t* cb_coeff_bits,
                                        uint64_t* cr_coeff_bits) {
    const int    chroma_ss    = ctx->subsampling_x;
    uint32_t     full_lambda  = SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? ctx->full_lambda_md[EB_10_BIT_MD]
                                                                  : ctx->full_lambda_md[EB_8_BIT_MD];
    const TxSize tx_size_uv   = av1_get_max_uv_txsize(ctx->blk_geom->bsize, chroma_ss, chroma_ss);
    const int    tx_width_uv  = tx_size_wide[tx_size_uv];
    const int    tx_height_uv = tx_size_high[tx_size_uv];

    TxCoeffShape pf_shape = ctx->pf_ctrls.pf_shape;
    // If Cb component not detected as complex, can use TX shortcuts
    if (ctx->use_tx_shortcuts_mds3 &&
        (ctx->chroma_complexity == COMPONENT_LUMA || ctx->chroma_complexity == COMPONENT_CHROMA_CR)) {
        pf_shape = N4_SHAPE;
    } else {
        uint8_t use_pfn4_cond = 0;
        if (ctx->lpd1_tx_ctrls.use_uv_shortcuts_on_y_coeffs &&
            (ctx->chroma_complexity == COMPONENT_LUMA || ctx->chroma_complexity == COMPONENT_CHROMA_CR)) {
            const uint16_t th = ((tx_width_uv >> 4) * (tx_height_uv >> 4));
            use_pfn4_cond     = (cand_bf->cnt_nz_coeff < th) || !cand_bf->block_has_coeff ? 1 : 0;
        }
        if (use_pfn4_cond) {
            pf_shape = N4_SHAPE;
        }
    }
    assert(tx_size_uv < TX_SIZES_ALL);
    pf_shape                   = svt_get_qmpsnr_coeff_shape(pcs, ctx, PLANE_U, pf_shape, false);
    const int32_t chroma_shift = (MAX_TX_SCALE - av1_get_tx_scale_tab[tx_size_uv]) * 2;
    uint32_t      bwidth       = tx_width_uv;
    uint32_t      bheight      = tx_height_uv;
    if (pf_shape) {
        bwidth  = MAX((bwidth >> pf_shape), 4);
        bheight = (bheight >> pf_shape);
    }
    bool qmpsnr = svt_use_qmpsnr(pcs, ctx, PLANE_U, false);
    if (qmpsnr) {
        bwidth  = MIN(bwidth, 32);
        bheight = MIN(bheight, 32);
    }
    if (component_type == COMPONENT_CHROMA || component_type == COMPONENT_CHROMA_CB) {
        svt_aom_residual_kernel(input_pic->u_buffer,
                                input_cb_origin_in_index,
                                input_pic->u_stride,
                                cand_bf->pred->u_buffer,
                                blk_chroma_origin_index,
                                cand_bf->pred->u_stride,
                                (int16_t*)cand_bf->residual->u_buffer,
                                blk_chroma_origin_index,
                                cand_bf->residual->u_stride,
                                SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                ctx->blk_geom->bwidth_uv,
                                ctx->blk_geom->bheight_uv);

        // Cb Transform
        svt_aom_estimate_transform(pcs,
                                   ctx,
                                   &(((int16_t*)cand_bf->residual->u_buffer)[blk_chroma_origin_index]),
                                   cand_bf->residual->u_stride,
                                   &(((int32_t*)ctx->tx_coeffs->u_buffer)[0]),
                                   NOT_USED_VALUE,
                                   tx_size_uv,
                                   &ctx->three_quad_energy,
                                   SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
                                   cand_bf->cand->transform_type_uv,
                                   PLANE_TYPE_UV,
                                   pf_shape);
        cand_bf->quant_dc.u[0] = svt_aom_quantize_inv_quantize(
            pcs,
            ctx,
            &(((int32_t*)ctx->tx_coeffs->u_buffer)[0]),
            &(((int32_t*)cand_bf->quant->u_buffer)[0]),
            &(((int32_t*)cand_bf->rec_coeff->u_buffer)[0]),
            chroma_qindex,
            0,
            tx_size_uv,
            &cand_bf->eob.u[0],
            COMPONENT_CHROMA_CB,
            SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
            cand_bf->cand->transform_type_uv,
            0,
            0,
            cand_bf->cand->block_mi.mode,
            full_lambda,
            false);

        svt_aom_picture_full_distortion32_bits_single_facade(
            &(((int32_t*)ctx->tx_coeffs->u_buffer)[0]),
            &(((int32_t*)cand_bf->rec_coeff->u_buffer)[0]),
            qmpsnr ? MIN(tx_width_uv, 32) : tx_width_uv,
            bwidth,
            bheight,
            bwidth,
            bheight,
            cb_full_distortion,
            cand_bf->eob.u[0],
            &(cand_bf->cand->block_mi),
            true, // is_chroma
            pcs->temporal_layer_index,
            pcs->scs->static_config.ac_bias,
            pcs->scs->static_config.tx_bias,
            svt_get_qmpsnr_matrix(pcs, ctx, tx_size_uv, cand_bf->cand->transform_type_uv, 1, false),
            false);

        if (qmpsnr && (tx_width_uv == 64 || tx_height_uv == 64)) {
            cb_full_distortion[0] += ctx->three_quad_energy;
            cb_full_distortion[1] += ctx->three_quad_energy;
        }
        cb_full_distortion[DIST_CALC_RESIDUAL]   = RIGHT_SIGNED_SHIFT(cb_full_distortion[DIST_CALC_RESIDUAL],
                                                                    chroma_shift);
        cb_full_distortion[DIST_CALC_PREDICTION] = RIGHT_SIGNED_SHIFT(cb_full_distortion[DIST_CALC_PREDICTION],
                                                                      chroma_shift);
        cand_bf->u_has_coeff                     = (cand_bf->eob.u[0] > 0);
    }

    pf_shape = ctx->pf_ctrls.pf_shape;
    // If Cr component not detected as complex, can use TX shortcuts
    if (ctx->use_tx_shortcuts_mds3 &&
        (ctx->chroma_complexity == COMPONENT_LUMA || ctx->chroma_complexity == COMPONENT_CHROMA_CB)) {
        pf_shape = N4_SHAPE;
    } else {
        uint8_t use_pfn4_cond = 0;
        if (ctx->lpd1_tx_ctrls.use_uv_shortcuts_on_y_coeffs &&
            (ctx->chroma_complexity == COMPONENT_LUMA || ctx->chroma_complexity == COMPONENT_CHROMA_CB)) {
            const uint16_t th = ((tx_width_uv >> 4) * (tx_height_uv >> 4));
            use_pfn4_cond     = (cand_bf->cnt_nz_coeff < th) || !cand_bf->block_has_coeff ? 1 : 0;
        }
        if (use_pfn4_cond) {
            pf_shape = N4_SHAPE;
        }
    }
    pf_shape = svt_get_qmpsnr_coeff_shape(pcs, ctx, PLANE_V, pf_shape, false);
    bwidth   = tx_width_uv;
    bheight  = tx_height_uv;
    if (pf_shape) {
        bwidth  = MAX((bwidth >> pf_shape), 4);
        bheight = (bheight >> pf_shape);
    }

    qmpsnr = svt_use_qmpsnr(pcs, ctx, PLANE_V, false);
    if (qmpsnr) {
        bwidth  = MIN(bwidth, 32);
        bheight = MIN(bheight, 32);
    }
    if (component_type == COMPONENT_CHROMA || component_type == COMPONENT_CHROMA_CR) {
        //Cr Residual
        svt_aom_residual_kernel(input_pic->v_buffer,
                                input_cb_origin_in_index,
                                input_pic->v_stride,
                                cand_bf->pred->v_buffer,
                                blk_chroma_origin_index,
                                cand_bf->pred->v_stride,
                                (int16_t*)cand_bf->residual->v_buffer,
                                blk_chroma_origin_index,
                                cand_bf->residual->v_stride,
                                SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                ctx->blk_geom->bwidth_uv,
                                ctx->blk_geom->bheight_uv);
        // Cr Transform
        svt_aom_estimate_transform(pcs,
                                   ctx,
                                   &(((int16_t*)cand_bf->residual->v_buffer)[blk_chroma_origin_index]),
                                   cand_bf->residual->v_stride,
                                   &(((int32_t*)ctx->tx_coeffs->v_buffer)[0]),
                                   NOT_USED_VALUE,
                                   tx_size_uv,
                                   &ctx->three_quad_energy,
                                   SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
                                   cand_bf->cand->transform_type_uv,
                                   PLANE_TYPE_UV,
                                   pf_shape);
        cand_bf->quant_dc.v[0] = svt_aom_quantize_inv_quantize(
            pcs,
            ctx,
            &(((int32_t*)ctx->tx_coeffs->v_buffer)[0]),
            &(((int32_t*)cand_bf->quant->v_buffer)[0]),
            &(((int32_t*)cand_bf->rec_coeff->v_buffer)[0]),
            chroma_qindex,
            0,
            tx_size_uv,
            &cand_bf->eob.v[0],
            COMPONENT_CHROMA_CR,
            SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
            cand_bf->cand->transform_type_uv,
            0,
            0,
            cand_bf->cand->block_mi.mode,
            full_lambda,
            false);

        svt_aom_picture_full_distortion32_bits_single_facade(
            &(((int32_t*)ctx->tx_coeffs->v_buffer)[0]),
            &(((int32_t*)cand_bf->rec_coeff->v_buffer)[0]),
            qmpsnr ? MIN(tx_width_uv, 32) : tx_width_uv,
            bwidth,
            bheight,
            bwidth,
            bheight,
            cr_full_distortion,
            cand_bf->eob.v[0],
            &(cand_bf->cand->block_mi),
            true, // is_chroma
            pcs->temporal_layer_index,
            pcs->scs->static_config.ac_bias,
            pcs->scs->static_config.tx_bias,
            svt_get_qmpsnr_matrix(pcs, ctx, tx_size_uv, cand_bf->cand->transform_type_uv, 2, false),
            false);

        if (qmpsnr && (tx_width_uv == 64 || tx_height_uv == 64)) {
            cr_full_distortion[0] += ctx->three_quad_energy;
            cr_full_distortion[1] += ctx->three_quad_energy;
        }
        cr_full_distortion[DIST_CALC_RESIDUAL]   = RIGHT_SIGNED_SHIFT(cr_full_distortion[DIST_CALC_RESIDUAL],
                                                                    chroma_shift);
        cr_full_distortion[DIST_CALC_PREDICTION] = RIGHT_SIGNED_SHIFT(cr_full_distortion[DIST_CALC_PREDICTION],
                                                                      chroma_shift);
        cand_bf->v_has_coeff                     = (cand_bf->eob.v[0] > 0);
    }

    //CHROMA-ONLY
    if (!skip_chroma_rate_est(ctx, cand_bf, component_type, tx_width_uv, tx_height_uv, cb_coeff_bits, cr_coeff_bits)) {
        svt_aom_txb_estimate_coeff_bits(ctx,
                                        0,
                                        NULL,
                                        pcs,
                                        cand_bf,
                                        NOT_USED_VALUE,
                                        0,
                                        cand_bf->quant,
                                        NOT_USED_VALUE,
                                        cand_bf->eob.u[0],
                                        cand_bf->eob.v[0],
                                        NOT_USED_VALUE,
                                        cb_coeff_bits,
                                        cr_coeff_bits,
                                        NOT_USED_VALUE,
                                        tx_size_uv,
                                        NOT_USED_VALUE,
                                        cand_bf->cand->transform_type_uv,
                                        component_type);
    }
}

/****************************************
 ************  Full loop ****************
****************************************/
void svt_aom_full_loop_uv(PictureControlSet* pcs, ModeDecisionContext* ctx, ModeDecisionCandidateBuffer* cand_bf,
                          EbPictureBufferDesc* input_pic, COMPONENT_TYPE component_type, uint32_t chroma_qindex,
                          uint64_t cb_full_distortion[DIST_TOTAL][DIST_CALC_TOTAL],
                          uint64_t cr_full_distortion[DIST_TOTAL][DIST_CALC_TOTAL], uint64_t* cb_coeff_bits,
                          uint64_t* cr_coeff_bits, bool is_full_loop) {
    const int             chroma_ss = ctx->subsampling_x;
    EB_ALIGN(16) uint64_t txb_full_distortion[DIST_TOTAL][3][DIST_CALC_TOTAL];
    const SsimLevel       ssim_level = ctx->tune_ssim_level;
    if (ssim_level > SSIM_LVL_0) {
        assert(ctx->pd_pass == PD_PASS_1);
        assert(ctx->md_stage == MD_STAGE_3);
    }
    const bool residual_only = svt_aom_skip_intra_pred_dist(ctx->pd_pass, cand_bf->cand);
    memset(txb_full_distortion[DIST_SSIM], 0, sizeof(txb_full_distortion[DIST_SSIM]));
    cand_bf->u_has_coeff = 0;
    cand_bf->v_has_coeff = 0;
    int16_t* chroma_residual_ptr;
    uint32_t full_lambda = SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? ctx->full_lambda_md[EB_10_BIT_MD]
                                                             : ctx->full_lambda_md[EB_8_BIT_MD];

    ctx->three_quad_energy = 0;

    const double effective_ac_bias = get_effective_ac_bias(
        pcs->scs->static_config.ac_bias, pcs->slice_type == I_SLICE, pcs->temporal_layer_index);
    const uint8_t tx_depth     = cand_bf->cand->block_mi.tx_depth;
    const TxSize  tx_size      = tx_depth_to_tx_size[tx_depth][ctx->blk_geom->bsize];
    const TxSize  tx_size_uv   = av1_get_max_uv_txsize(ctx->blk_geom->bsize, chroma_ss, chroma_ss);
    const int     tx_width_uv  = tx_size_wide[tx_size_uv];
    const int     tx_height_uv = tx_size_high[tx_size_uv];
    const bool    is_inter = (is_inter_mode(cand_bf->cand->block_mi.mode) || cand_bf->cand->block_mi.use_intrabc) ? true
                                                                                                                  : false;
    const bool    multi_uv = svt_aom_multi_uv_tx(ctx->blk_geom->bsize, chroma_ss);
    const bool    intra_multi_uv = multi_uv && !is_inter;
    const unsigned uv_depth      = multi_uv ? 1 : tx_depth;
    const int32_t  tu_count      = svt_aom_uv_tx_count(ctx->blk_geom->bsize, chroma_ss);
    uint32_t       txb_1d_offset = 0;

    int txb_itr = 0;
    do {
        const uint32_t txb_origin_x         = tx_org[ctx->blk_geom->bsize][is_inter][uv_depth][txb_itr].x;
        const uint32_t txb_origin_y         = tx_org[ctx->blk_geom->bsize][is_inter][uv_depth][txb_itr].y;
        int32_t        cropped_tx_width_uv  = MIN((uint32_t)tx_width_uv,
                                          (pcs->ppcs->aligned_width >> chroma_ss) -
                                              ((ROUND_UV_TO(ctx->blk_org_x + txb_origin_x, chroma_ss)) >> chroma_ss));
        int32_t        cropped_tx_height_uv = MIN((uint32_t)tx_height_uv,
                                           (pcs->ppcs->aligned_height >> chroma_ss) -
                                               ((ROUND_UV_TO(ctx->blk_org_y + txb_origin_y, chroma_ss)) >> chroma_ss));
        uint32_t       tu_cb_origin_index   = (ROUND_UV_TO(txb_origin_x, chroma_ss) +
                                       (ROUND_UV_TO(txb_origin_y, chroma_ss) * cand_bf->residual->u_stride)) >>
            chroma_ss;
        uint32_t tu_cr_origin_index = (ROUND_UV_TO(txb_origin_x, chroma_ss) +
                                       (ROUND_UV_TO(txb_origin_y, chroma_ss) * cand_bf->residual->v_stride)) >>
            chroma_ss;
        TxCoeffShape pf_shape = ctx->pf_ctrls.pf_shape;
        if (ctx->md_stage == MD_STAGE_3 && ctx->use_tx_shortcuts_mds3 && ctx->chroma_complexity == COMPONENT_LUMA) {
            pf_shape = N4_SHAPE;
        }
        // for chroma path, use luma coeff info to make shortcut decisions (available even if MDS1 is skipped)
        else if (ctx->tx_shortcut_ctrls.apply_pf_on_coeffs && ctx->md_stage == MD_STAGE_3 &&
                 ctx->chroma_complexity == COMPONENT_LUMA) {
            uint8_t use_pfn4_cond = 0;

            const uint16_t th = (tx_width_uv >> 4) * (tx_height_uv >> 4);
            use_pfn4_cond     = (cand_bf->cnt_nz_coeff < th) || !cand_bf->block_has_coeff ? 1 : 0;

            if (use_pfn4_cond) {
                pf_shape = N4_SHAPE;
            }
        }
        //    This function replaces the previous Intra Chroma mode if the LM fast
        //    cost is better.
        //    *Note - this might require that we have inv transform in the loop
        if (component_type == COMPONENT_CHROMA_CB || component_type == COMPONENT_CHROMA ||
            component_type == COMPONENT_ALL) {
            const TxCoeffShape cb_pf_shape = svt_get_qmpsnr_coeff_shape(pcs, ctx, PLANE_U, pf_shape, false);
            ctx->cb_txb_skip_context       = 0;
            ctx->cb_dc_sign_context        = 0;
            if (ctx->rate_est_ctrls.update_skip_ctx_dc_sign_ctx) {
                svt_aom_get_block_txb_ctx(pcs,
                                          ctx,
                                          1,
                                          ctx->cb_dc_sign_level_coeff_na,
                                          ROUND_UV_TO(ctx->blk_org_x + txb_origin_x, chroma_ss) >> chroma_ss,
                                          ROUND_UV_TO(ctx->blk_org_y + txb_origin_y, chroma_ss) >> chroma_ss,
                                          ctx->blk_geom->bsize_uv,
                                          tx_size_uv,
                                          &ctx->cb_txb_skip_context,
                                          &ctx->cb_dc_sign_context);
            }
            // Configure the Chroma Residual Ptr

            if (intra_multi_uv) {
                svt_av1_intra_prediction_uv_txb(ctx, pcs, cand_bf, 1, txb_origin_x, txb_origin_y);
                svt_aom_residual_kernel(
                    input_pic->u_buffer,
                    ctx->blk_org_x + txb_origin_x + (ctx->blk_org_y + txb_origin_y) * input_pic->u_stride,
                    input_pic->u_stride,
                    cand_bf->pred->u_buffer,
                    tu_cb_origin_index,
                    cand_bf->pred->u_stride,
                    (int16_t*)cand_bf->residual->u_buffer,
                    tu_cb_origin_index,
                    cand_bf->residual->u_stride,
                    SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                    tx_width_uv,
                    tx_height_uv);
            }
            chroma_residual_ptr = &(((int16_t*)cand_bf->residual->u_buffer)[tu_cb_origin_index]);

            // Cb Transform
            svt_aom_estimate_transform(pcs,
                                       ctx,
                                       chroma_residual_ptr,
                                       cand_bf->residual->u_stride,
                                       &(((int32_t*)ctx->tx_coeffs->u_buffer)[txb_1d_offset]),
                                       NOT_USED_VALUE,
                                       tx_size_uv,
                                       &ctx->three_quad_energy,
                                       SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
                                       cand_bf->cand->transform_type_uv,
                                       PLANE_TYPE_UV,
                                       cb_pf_shape);

            int32_t seg_qp               = pcs->ppcs->frm_hdr.segmentation_params.segmentation_enabled
                              ? pcs->ppcs->frm_hdr.segmentation_params.feature_data[ctx->blk_ptr->segment_id][SEG_LVL_ALT_Q]
                              : 0;
            cand_bf->quant_dc.u[txb_itr] = svt_aom_quantize_inv_quantize(
                pcs,
                ctx,
                &(((int32_t*)ctx->tx_coeffs->u_buffer)[txb_1d_offset]),
                &(((int32_t*)cand_bf->quant->u_buffer)[txb_1d_offset]),
                &(((int32_t*)cand_bf->rec_coeff->u_buffer)[txb_1d_offset]),
                chroma_qindex,
                seg_qp,
                tx_size_uv,
                &cand_bf->eob.u[txb_itr],
                COMPONENT_CHROMA_CB,
                SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
                cand_bf->cand->transform_type_uv,
                ctx->cb_txb_skip_context,
                ctx->cb_dc_sign_context,
                cand_bf->cand->block_mi.mode,
                full_lambda,
                false);

            const bool qmpsnr                    = svt_use_qmpsnr(pcs, ctx, PLANE_U, false);
            uint64_t   psy_dist[DIST_CALC_TOTAL] = {0};
            if ((is_full_loop && ctx->mds_do_spatial_sse) || intra_multi_uv) {
                uint32_t cb_has_coeff = cand_bf->eob.u[txb_itr] > 0;

                if (cb_has_coeff) {
                    svt_aom_inv_transform_recon_wrapper(pcs,
                                                        ctx,
                                                        cand_bf->pred->u_buffer,
                                                        tu_cb_origin_index,
                                                        cand_bf->pred->u_stride,
                                                        cand_bf->recon->u_buffer,
                                                        tu_cb_origin_index,
                                                        cand_bf->recon->u_stride,
                                                        (int32_t*)cand_bf->rec_coeff->u_buffer,
                                                        txb_1d_offset,
                                                        SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                        tx_size_uv,
                                                        cand_bf->cand->transform_type_uv,
                                                        PLANE_TYPE_UV,
                                                        (uint32_t)cand_bf->eob.u[txb_itr]);
                } else {
                    svt_av1_picture_copy_cb(cand_bf->pred,
                                            tu_cb_origin_index,
                                            cand_bf->recon,
                                            tu_cb_origin_index,
                                            tx_width_uv,
                                            tx_height_uv,
                                            SVT_EFFECTIVE_HBD_MD(ctx->hbd_md));
                }

                const uint32_t input_chroma_txb_origin_index =
                    ((ROUND_UV_TO(ctx->blk_org_x + txb_origin_x, chroma_ss)) >> chroma_ss) +
                    ((ROUND_UV_TO(ctx->blk_org_y + txb_origin_y, chroma_ss)) >> chroma_ss) * input_pic->u_stride;
                const int32_t txb_uv_origin_index = (ROUND_UV_TO(txb_origin_x, chroma_ss) +
                                                     (ROUND_UV_TO(txb_origin_y, chroma_ss) *
                                                      cand_bf->quant->u_stride)) >>
                    chroma_ss;

                const bool reuse_pred = !residual_only && !cb_has_coeff &&
                    (uint32_t)txb_uv_origin_index == tu_cb_origin_index;
                if (ssim_level == SSIM_LVL_1 || ssim_level == SSIM_LVL_3) {
                    if (!residual_only && !reuse_pred) {
                        txb_full_distortion[DIST_SSIM][1][DIST_CALC_PREDICTION] =
                            svt_spatial_full_distortion_ssim_kernel(input_pic->u_buffer,
                                                                    input_chroma_txb_origin_index,
                                                                    input_pic->u_stride,
                                                                    cand_bf->pred->u_buffer,
                                                                    txb_uv_origin_index,
                                                                    cand_bf->pred->u_stride,
                                                                    cropped_tx_width_uv,
                                                                    cropped_tx_height_uv,
                                                                    SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                                    effective_ac_bias);
                    }
                    txb_full_distortion[DIST_SSIM][1][DIST_CALC_RESIDUAL] = svt_spatial_full_distortion_ssim_kernel(
                        input_pic->u_buffer,
                        input_chroma_txb_origin_index,
                        input_pic->u_stride,
                        cand_bf->recon->u_buffer,
                        txb_uv_origin_index,
                        cand_bf->recon->u_stride,
                        cropped_tx_width_uv,
                        cropped_tx_height_uv,
                        SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                        effective_ac_bias);

                    svt_aom_scale_ssim_distortion(txb_full_distortion[DIST_SSIM][1], residual_only, reuse_pred);
                }
                txb_full_distortion[DIST_SSD][1][DIST_CALC_PREDICTION] = residual_only || qmpsnr
                    ? 0
                    : svt_spatial_full_distortion_kernel_facade(input_pic->u_buffer,
                                                                input_chroma_txb_origin_index,
                                                                input_pic->u_stride,
                                                                cand_bf->pred->u_buffer,
                                                                txb_uv_origin_index,
                                                                cand_bf->pred->u_stride,
                                                                cropped_tx_width_uv,
                                                                cropped_tx_height_uv,
                                                                SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                                &(cand_bf->cand->block_mi),
                                                                true, // is_chroma
                                                                pcs->temporal_layer_index,
                                                                pcs->scs->static_config.ac_bias,
                                                                pcs->scs->static_config.tx_bias);
                if (!residual_only && effective_ac_bias) {
                    txb_full_distortion[DIST_SSD][1][DIST_CALC_PREDICTION] += get_svt_psy_full_dist_cached(
                        input_pic->u_buffer,
                        input_chroma_txb_origin_index,
                        input_pic->u_stride,
                        cand_bf->pred->u_buffer,
                        txb_uv_origin_index,
                        cand_bf->pred->u_stride,
                        cropped_tx_width_uv,
                        cropped_tx_height_uv,
                        SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                        effective_ac_bias,
                        svt_aom_get_psy_energy_cache(ctx, PLANE_U));
                }

                // With no coefficients, reconstruction is the copied prediction.
                if (reuse_pred) {
                    txb_full_distortion[DIST_SSD][1][DIST_CALC_RESIDUAL] =
                        txb_full_distortion[DIST_SSD][1][DIST_CALC_PREDICTION];
                } else {
                    txb_full_distortion[DIST_SSD][1][DIST_CALC_RESIDUAL] = qmpsnr
                        ? 0
                        : svt_spatial_full_distortion_kernel_facade(input_pic->u_buffer,
                                                                    input_chroma_txb_origin_index,
                                                                    input_pic->u_stride,
                                                                    cand_bf->recon->u_buffer,
                                                                    txb_uv_origin_index,
                                                                    cand_bf->recon->u_stride,
                                                                    cropped_tx_width_uv,
                                                                    cropped_tx_height_uv,
                                                                    SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                                    &(cand_bf->cand->block_mi),
                                                                    true, // is_chroma
                                                                    pcs->temporal_layer_index,
                                                                    pcs->scs->static_config.ac_bias,
                                                                    pcs->scs->static_config.tx_bias);
                    if (effective_ac_bias) {
                        txb_full_distortion[DIST_SSD][1][DIST_CALC_RESIDUAL] += get_svt_psy_full_dist_cached(
                            input_pic->u_buffer,
                            input_chroma_txb_origin_index,
                            input_pic->u_stride,
                            cand_bf->recon->u_buffer,
                            txb_uv_origin_index,
                            cand_bf->recon->u_stride,
                            cropped_tx_width_uv,
                            cropped_tx_height_uv,
                            SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                            effective_ac_bias,
                            svt_aom_get_psy_energy_cache(ctx, PLANE_U));
                    }
                }
                txb_full_distortion[DIST_SSD][1][DIST_CALC_PREDICTION] <<= 4;
                txb_full_distortion[DIST_SSD][1][DIST_CALC_RESIDUAL] <<= 4;

                if (qmpsnr) {
                    psy_dist[0] = txb_full_distortion[DIST_SSD][1][0];
                    psy_dist[1] = txb_full_distortion[DIST_SSD][1][1];
                }
            }
            if (qmpsnr || !((is_full_loop && ctx->mds_do_spatial_sse) || intra_multi_uv)) {
                // *Full Distortion (SSE)
                // *Note - there are known issues with how this distortion metric is currently
                //    calculated.  The amount of scaling between the two arrays is not
                //    equivalent.
                uint32_t bwidth  = tx_width_uv;
                uint32_t bheight = tx_height_uv;
                if (cb_pf_shape) {
                    bwidth  = MAX((bwidth >> cb_pf_shape), 4);
                    bheight = (bheight >> cb_pf_shape);
                }
                if (qmpsnr) {
                    bwidth  = MIN(bwidth, 32);
                    bheight = MIN(bheight, 32);
                }
                svt_aom_picture_full_distortion32_bits_single_facade(
                    &(((int32_t*)ctx->tx_coeffs->u_buffer)[txb_1d_offset]),
                    &(((int32_t*)cand_bf->rec_coeff->u_buffer)[txb_1d_offset]),
                    qmpsnr ? MIN(tx_width_uv, 32) : tx_width_uv,
                    bwidth,
                    bheight,
                    bwidth,
                    bheight,
                    txb_full_distortion[DIST_SSD][1],
                    cand_bf->eob.u[txb_itr],
                    &(cand_bf->cand->block_mi),
                    true, // is_chroma
                    pcs->temporal_layer_index,
                    pcs->scs->static_config.ac_bias,
                    pcs->scs->static_config.tx_bias,
                    svt_get_qmpsnr_matrix(pcs, ctx, tx_size_uv, cand_bf->cand->transform_type_uv, 1, false),
                    residual_only);

                const uint64_t energy = qmpsnr && (tx_width_uv == 64 || tx_height_uv == 64) ? ctx->three_quad_energy
                                                                                            : 0;
                svt_aom_scale_coeff_distortion(
                    txb_full_distortion[DIST_SSD][1], tx_size_uv, energy, psy_dist, residual_only);
            }
            cand_bf->u_has_coeff |= ((cand_bf->eob.u[txb_itr] != 0) << txb_itr);
            cb_full_distortion[DIST_SSIM][DIST_CALC_RESIDUAL] += txb_full_distortion[DIST_SSIM][1][DIST_CALC_RESIDUAL];
            cb_full_distortion[DIST_SSIM][DIST_CALC_PREDICTION] +=
                txb_full_distortion[DIST_SSIM][1][DIST_CALC_PREDICTION];

            cb_full_distortion[DIST_SSD][DIST_CALC_RESIDUAL] += txb_full_distortion[DIST_SSD][1][DIST_CALC_RESIDUAL];
            cb_full_distortion[DIST_SSD][DIST_CALC_PREDICTION] +=
                txb_full_distortion[DIST_SSD][1][DIST_CALC_PREDICTION];
        }

        if (component_type == COMPONENT_CHROMA_CR || component_type == COMPONENT_CHROMA ||
            component_type == COMPONENT_ALL) {
            const TxCoeffShape cr_pf_shape = svt_get_qmpsnr_coeff_shape(pcs, ctx, PLANE_V, pf_shape, false);
            ctx->cr_txb_skip_context       = 0;
            ctx->cr_dc_sign_context        = 0;
            if (ctx->rate_est_ctrls.update_skip_ctx_dc_sign_ctx) {
                svt_aom_get_block_txb_ctx(pcs,
                                          ctx,
                                          2,
                                          ctx->cr_dc_sign_level_coeff_na,
                                          ROUND_UV_TO(ctx->blk_org_x + txb_origin_x, chroma_ss) >> chroma_ss,
                                          ROUND_UV_TO(ctx->blk_org_y + txb_origin_y, chroma_ss) >> chroma_ss,
                                          ctx->blk_geom->bsize_uv,
                                          tx_size_uv,
                                          &ctx->cr_txb_skip_context,
                                          &ctx->cr_dc_sign_context);
            }
            // Configure the Chroma Residual Ptr

            if (intra_multi_uv) {
                svt_av1_intra_prediction_uv_txb(ctx, pcs, cand_bf, 2, txb_origin_x, txb_origin_y);
                svt_aom_residual_kernel(
                    input_pic->v_buffer,
                    ctx->blk_org_x + txb_origin_x + (ctx->blk_org_y + txb_origin_y) * input_pic->v_stride,
                    input_pic->v_stride,
                    cand_bf->pred->v_buffer,
                    tu_cr_origin_index,
                    cand_bf->pred->v_stride,
                    (int16_t*)cand_bf->residual->v_buffer,
                    tu_cr_origin_index,
                    cand_bf->residual->v_stride,
                    SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                    tx_width_uv,
                    tx_height_uv);
            }
            chroma_residual_ptr = &(((int16_t*)cand_bf->residual->v_buffer)[tu_cr_origin_index]);

            // Cr Transform
            svt_aom_estimate_transform(pcs,
                                       ctx,
                                       chroma_residual_ptr,
                                       cand_bf->residual->v_stride,
                                       &(((int32_t*)ctx->tx_coeffs->v_buffer)[txb_1d_offset]),
                                       NOT_USED_VALUE,
                                       tx_size_uv,
                                       &ctx->three_quad_energy,
                                       SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
                                       cand_bf->cand->transform_type_uv,
                                       PLANE_TYPE_UV,
                                       cr_pf_shape);
            int32_t seg_qp               = pcs->ppcs->frm_hdr.segmentation_params.segmentation_enabled
                              ? pcs->ppcs->frm_hdr.segmentation_params.feature_data[ctx->blk_ptr->segment_id][SEG_LVL_ALT_Q]
                              : 0;
            cand_bf->quant_dc.v[txb_itr] = svt_aom_quantize_inv_quantize(
                pcs,
                ctx,
                &(((int32_t*)ctx->tx_coeffs->v_buffer)[txb_1d_offset]),
                &(((int32_t*)cand_bf->quant->v_buffer)[txb_1d_offset]),
                &(((int32_t*)cand_bf->rec_coeff->v_buffer)[txb_1d_offset]),
                chroma_qindex,
                seg_qp,
                tx_size_uv,
                &cand_bf->eob.v[txb_itr],
                COMPONENT_CHROMA_CR,
                SVT_EFFECTIVE_HBD_MD(ctx->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT,
                cand_bf->cand->transform_type_uv,
                ctx->cr_txb_skip_context,
                ctx->cr_dc_sign_context,
                cand_bf->cand->block_mi.mode,
                full_lambda,
                false);
            const bool qmpsnr                    = svt_use_qmpsnr(pcs, ctx, PLANE_V, false);
            uint64_t   psy_dist[DIST_CALC_TOTAL] = {0};
            if ((is_full_loop && ctx->mds_do_spatial_sse) || intra_multi_uv) {
                uint32_t cr_has_coeff = cand_bf->eob.v[txb_itr] > 0;

                if (cr_has_coeff) {
                    svt_aom_inv_transform_recon_wrapper(pcs,
                                                        ctx,
                                                        cand_bf->pred->v_buffer,
                                                        tu_cr_origin_index,
                                                        cand_bf->pred->v_stride,
                                                        cand_bf->recon->v_buffer,
                                                        tu_cr_origin_index,
                                                        cand_bf->recon->v_stride,
                                                        (int32_t*)cand_bf->rec_coeff->v_buffer,
                                                        txb_1d_offset,
                                                        SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                        tx_size_uv,
                                                        cand_bf->cand->transform_type_uv,
                                                        PLANE_TYPE_UV,
                                                        (uint32_t)cand_bf->eob.v[txb_itr]);
                } else {
                    svt_av1_picture_copy_cr(cand_bf->pred,
                                            tu_cr_origin_index,
                                            cand_bf->recon,
                                            tu_cr_origin_index,
                                            tx_width_uv,
                                            tx_height_uv,
                                            SVT_EFFECTIVE_HBD_MD(ctx->hbd_md));
                }
                const uint32_t input_chroma_txb_origin_index =
                    ((ROUND_UV_TO(ctx->blk_org_x + txb_origin_x, chroma_ss)) >> chroma_ss) +
                    ((ROUND_UV_TO(ctx->blk_org_y + txb_origin_y, chroma_ss)) >> chroma_ss) * input_pic->v_stride;
                const int32_t txb_uv_origin_index = (ROUND_UV_TO(txb_origin_x, chroma_ss) +
                                                     (ROUND_UV_TO(txb_origin_y, chroma_ss) *
                                                      cand_bf->quant->v_stride)) >>
                    chroma_ss;

                const bool reuse_pred = !residual_only && !cr_has_coeff &&
                    (uint32_t)txb_uv_origin_index == tu_cr_origin_index;
                if (ssim_level == SSIM_LVL_1 || ssim_level == SSIM_LVL_3) {
                    if (!residual_only && !reuse_pred) {
                        txb_full_distortion[DIST_SSIM][2][DIST_CALC_PREDICTION] =
                            svt_spatial_full_distortion_ssim_kernel(input_pic->v_buffer,
                                                                    input_chroma_txb_origin_index,
                                                                    input_pic->v_stride,
                                                                    cand_bf->pred->v_buffer,
                                                                    txb_uv_origin_index,
                                                                    cand_bf->pred->v_stride,
                                                                    cropped_tx_width_uv,
                                                                    cropped_tx_height_uv,
                                                                    SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                                    effective_ac_bias);
                    }
                    txb_full_distortion[DIST_SSIM][2][DIST_CALC_RESIDUAL] = svt_spatial_full_distortion_ssim_kernel(
                        input_pic->v_buffer,
                        input_chroma_txb_origin_index,
                        input_pic->v_stride,
                        cand_bf->recon->v_buffer,
                        txb_uv_origin_index,
                        cand_bf->recon->v_stride,
                        cropped_tx_width_uv,
                        cropped_tx_height_uv,
                        SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                        effective_ac_bias);

                    svt_aom_scale_ssim_distortion(txb_full_distortion[DIST_SSIM][2], residual_only, reuse_pred);
                }
                txb_full_distortion[DIST_SSD][2][DIST_CALC_PREDICTION] = residual_only || qmpsnr
                    ? 0
                    : svt_spatial_full_distortion_kernel_facade(input_pic->v_buffer,
                                                                input_chroma_txb_origin_index,
                                                                input_pic->v_stride,
                                                                cand_bf->pred->v_buffer,
                                                                txb_uv_origin_index,
                                                                cand_bf->pred->v_stride,
                                                                cropped_tx_width_uv,
                                                                cropped_tx_height_uv,
                                                                SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                                &(cand_bf->cand->block_mi),
                                                                true, // is_chroma
                                                                pcs->temporal_layer_index,
                                                                pcs->scs->static_config.ac_bias,
                                                                pcs->scs->static_config.tx_bias);
                if (!residual_only && effective_ac_bias) {
                    txb_full_distortion[DIST_SSD][2][DIST_CALC_PREDICTION] += get_svt_psy_full_dist_cached(
                        input_pic->v_buffer,
                        input_chroma_txb_origin_index,
                        input_pic->v_stride,
                        cand_bf->pred->v_buffer,
                        txb_uv_origin_index,
                        cand_bf->pred->v_stride,
                        cropped_tx_width_uv,
                        cropped_tx_height_uv,
                        SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                        effective_ac_bias,
                        svt_aom_get_psy_energy_cache(ctx, PLANE_V));
                }

                // With no coefficients, reuse prediction distortion only when its
                // measured region matches the region copied into reconstruction.
                if (reuse_pred) {
                    txb_full_distortion[DIST_SSD][2][DIST_CALC_RESIDUAL] =
                        txb_full_distortion[DIST_SSD][2][DIST_CALC_PREDICTION];
                } else {
                    txb_full_distortion[DIST_SSD][2][DIST_CALC_RESIDUAL] = qmpsnr
                        ? 0
                        : svt_spatial_full_distortion_kernel_facade(input_pic->v_buffer,
                                                                    input_chroma_txb_origin_index,
                                                                    input_pic->v_stride,
                                                                    cand_bf->recon->v_buffer,
                                                                    txb_uv_origin_index,
                                                                    cand_bf->recon->v_stride,
                                                                    cropped_tx_width_uv,
                                                                    cropped_tx_height_uv,
                                                                    SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                                                                    &(cand_bf->cand->block_mi),
                                                                    true, // is_chroma
                                                                    pcs->temporal_layer_index,
                                                                    pcs->scs->static_config.ac_bias,
                                                                    pcs->scs->static_config.tx_bias);
                    if (effective_ac_bias) {
                        txb_full_distortion[DIST_SSD][2][DIST_CALC_RESIDUAL] += get_svt_psy_full_dist_cached(
                            input_pic->v_buffer,
                            input_chroma_txb_origin_index,
                            input_pic->v_stride,
                            cand_bf->recon->v_buffer,
                            txb_uv_origin_index,
                            cand_bf->recon->v_stride,
                            cropped_tx_width_uv,
                            cropped_tx_height_uv,
                            SVT_EFFECTIVE_HBD_MD(ctx->hbd_md),
                            effective_ac_bias,
                            svt_aom_get_psy_energy_cache(ctx, PLANE_V));
                    }
                }
                txb_full_distortion[DIST_SSD][2][DIST_CALC_PREDICTION] <<= 4;
                txb_full_distortion[DIST_SSD][2][DIST_CALC_RESIDUAL] <<= 4;

                if (qmpsnr) {
                    psy_dist[0] = txb_full_distortion[DIST_SSD][2][0];
                    psy_dist[1] = txb_full_distortion[DIST_SSD][2][1];
                }
            }
            if (qmpsnr || !((is_full_loop && ctx->mds_do_spatial_sse) || intra_multi_uv)) {
                // *Full Distortion (SSE)
                // *Note - there are known issues with how this distortion metric is currently
                //    calculated.  The amount of scaling between the two arrays is not
                //    equivalent.
                uint32_t bwidth  = tx_width_uv;
                uint32_t bheight = tx_height_uv;
                if (cr_pf_shape) {
                    bwidth  = MAX((bwidth >> cr_pf_shape), 4);
                    bheight = (bheight >> cr_pf_shape);
                }
                if (qmpsnr) {
                    bwidth  = MIN(bwidth, 32);
                    bheight = MIN(bheight, 32);
                }
                svt_aom_picture_full_distortion32_bits_single_facade(
                    &(((int32_t*)ctx->tx_coeffs->v_buffer)[txb_1d_offset]),
                    &(((int32_t*)cand_bf->rec_coeff->v_buffer)[txb_1d_offset]),
                    qmpsnr ? MIN(tx_width_uv, 32) : tx_width_uv,
                    bwidth,
                    bheight,
                    bwidth,
                    bheight,
                    txb_full_distortion[DIST_SSD][2],
                    cand_bf->eob.v[txb_itr],
                    &(cand_bf->cand->block_mi),
                    true, // is_chroma
                    pcs->temporal_layer_index,
                    pcs->scs->static_config.ac_bias,
                    pcs->scs->static_config.tx_bias,
                    svt_get_qmpsnr_matrix(pcs, ctx, tx_size_uv, cand_bf->cand->transform_type_uv, 2, false),
                    residual_only);

                const uint64_t energy = qmpsnr && (tx_width_uv == 64 || tx_height_uv == 64) ? ctx->three_quad_energy
                                                                                            : 0;
                svt_aom_scale_coeff_distortion(
                    txb_full_distortion[DIST_SSD][2], tx_size_uv, energy, psy_dist, residual_only);
            }
            cand_bf->v_has_coeff |= ((cand_bf->eob.v[txb_itr] != 0) << txb_itr);
            cr_full_distortion[DIST_SSIM][DIST_CALC_RESIDUAL] += txb_full_distortion[DIST_SSIM][2][DIST_CALC_RESIDUAL];
            cr_full_distortion[DIST_SSIM][DIST_CALC_PREDICTION] +=
                txb_full_distortion[DIST_SSIM][2][DIST_CALC_PREDICTION];

            cr_full_distortion[DIST_SSD][DIST_CALC_RESIDUAL] += txb_full_distortion[DIST_SSD][2][DIST_CALC_RESIDUAL];
            cr_full_distortion[DIST_SSD][DIST_CALC_PREDICTION] +=
                txb_full_distortion[DIST_SSD][2][DIST_CALC_PREDICTION];
        }

        const uint32_t txb_origin_index = txb_origin_x + txb_origin_y * cand_bf->quant->y_stride;

        // Reset the Bit Costs
        uint64_t y_txb_coeff_bits  = 0;
        uint64_t cb_txb_coeff_bits = 0;
        uint64_t cr_txb_coeff_bits = 0;

        if (!skip_chroma_rate_est(
                ctx, cand_bf, component_type, tx_width_uv, tx_height_uv, cb_coeff_bits, cr_coeff_bits)) {
            //CHROMA-ONLY
            svt_aom_txb_estimate_coeff_bits(ctx,
                                            0,
                                            NULL,
                                            pcs,
                                            cand_bf,
                                            txb_origin_index,
                                            txb_1d_offset,
                                            cand_bf->quant,
                                            cand_bf->eob.y[txb_itr],
                                            cand_bf->eob.u[txb_itr],
                                            cand_bf->eob.v[txb_itr],
                                            &y_txb_coeff_bits,
                                            &cb_txb_coeff_bits,
                                            &cr_txb_coeff_bits,
                                            tx_size,
                                            tx_size_uv,
                                            cand_bf->cand->transform_type[txb_itr],
                                            cand_bf->cand->transform_type_uv,
                                            component_type);

            *cb_coeff_bits += cb_txb_coeff_bits;
            *cr_coeff_bits += cr_txb_coeff_bits;
        }
        txb_1d_offset += tx_width_uv * tx_height_uv;

        ++txb_itr;
    } while (txb_itr < tu_count);
}

/*
  check if we need to do inverse transform and recon
*/
uint8_t svt_aom_do_md_recon(PictureParentControlSet* pcs, ModeDecisionContext* ctx) {
    const uint8_t encdec_bypass = ctx->bypass_encdec &&
        (ctx->pd_pass == PD_PASS_1); // if enc dec is bypassed MD has to produce the final recon
    const uint8_t need_md_rec_for_intra_pred = !ctx->skip_intra ||
        ctx->inter_intra_comp_ctrls.enabled; // for intra prediction of current frame
    const uint8_t need_md_rec_for_ref = (pcs->is_ref || pcs->scs->static_config.recon_enabled) &&
        encdec_bypass; // for inter prediction of future frame or if recon is being output
    const uint8_t need_md_rec_for_dlf_search  = pcs->dlf_ctrls.enabled; // for DLF levels
    const uint8_t need_md_rec_for_cdef_search = pcs->cdef_search_ctrls.enabled &&
        pcs->cdef_search_ctrls.qp_strength_level != CDEF_QP_STRENGTH_YUV &&
        !pcs->cdef_search_ctrls.use_reference_cdef_fs; // CDEF search levels needing the recon samples
    const uint8_t need_md_rec_for_restoration_search = pcs->enable_restoration; // any resoration search level
    const uint8_t need_md_rec_for_quality            = (pcs->compute_psnr || pcs->compute_ssim) &&
        (ctx->pd_pass == PD_PASS_1); // stat report needs recon samples for metrics
    uint8_t do_recon;
    if (need_md_rec_for_intra_pred || need_md_rec_for_ref || need_md_rec_for_dlf_search ||
        need_md_rec_for_cdef_search || need_md_rec_for_restoration_search || need_md_rec_for_quality) {
        do_recon = 1;
    } else {
        do_recon = 0;
    }

    return do_recon;
}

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

#include "definitions.h"
#include "common_dsp_rtcd.h"

#include "av1_inv_txfm_neon.h"
#include "highbd_inv_txfm_neon.h"
#include "inv_transforms.h"
#include "itx_lbd_neon.h"
#include "mem_neon.h"
#include "transpose_neon.h"

static inline void pack_and_load_buffer_4x4(const int32_t* input, int16x4_t* in) {
    for (int i = 0; i < 4; ++i) {
        in[i] = vmovn_s32(vld1q_s32(input + i * 4));
    }
}

static inline void pack_and_load_buffer_4x8(const int32_t* input, int16x4_t* in) {
    for (int i = 0; i < 8; ++i) {
        in[i] = vmovn_s32(vld1q_s32(input + i * 4));
    }
}

#if CONFIG_ENABLE_HV4
static inline void pack_and_load_buffer_4x16(const int32_t* input, int16x4_t* in) {
    for (int i = 0; i < 16; ++i) {
        in[i] = vmovn_s32(vld1q_s32(input + i * 4));
    }
}
#endif // CONFIG_ENABLE_HV4

static inline void pack_and_load_buffer_8x4(const int32_t* input, int16x4_t* in) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            in[i + j * 4] = vmovn_s32(vld1q_s32(input + i * 8 + j * 4));
        }
    }
}

static inline void pack_and_load_buffer_16x4(const int32_t* input, int16x4_t* in) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            in[i + j * 4] = vmovn_s32(vld1q_s32(input + i * 16 + j * 4));
        }
    }
}

static inline void store_buffer_s16_4x4(const int16x4_t* in, int16_t* out) {
    for (int i = 0; i < 4; ++i) {
        vst1_s16(&out[i * 4], in[i]);
    }
}

static inline void store_buffer_s16_4x8(const int16x4_t* in, int16_t* out) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            vst1_s16(&out[i * 8 + j * 4], in[i + j * 4]);
        }
    }
}

#if CONFIG_ENABLE_HV4
static inline void store_buffer_s16_4x16(const int16x4_t* in, int16_t* out) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            vst1_s16(&out[i * 16 + j * 4], in[i + j * 4]);
        }
    }
}
#endif // CONFIG_ENABLE_HV4

static inline void store_buffer_s16_8x4(const int16x4_t* in, int16_t* out) {
    for (int i = 0; i < 8; ++i) {
        vst1_s16(&out[i * 4], in[i]);
    }
}

static inline void store_buffer_s16_16x4(const int16x4_t* in, int16_t* out) {
    for (int i = 0; i < 16; ++i) {
        vst1_s16(&out[i * 4], in[i]);
    }
}

typedef void (*InvTransformNeon)(const int16x8_t* input, int16x8_t* output);

static const int lowbd_txfm_all_1d_zeros_idx[32] = {
    0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
};

// Last index of the 1, 8, 16 or 32 coefficients needed for each scan extent.
static const int eob_fill[32] = {
    0,  7,  7,  7,  7,  7,  7,  7,  15, 15, 15, 15, 15, 15, 15, 15,
    31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31,
};

// The first 8 scan diagonals cover 36 coefficients. The first 16 cover 136,
// or 100 if the shorter side has only 8 samples.
static inline void get_eobx_eoby_scan_default(int* eobx, int* eoby, TxSize tx_size, int eob) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    assert(w >= 8 && h >= 8);
    const int end16 = AOMMIN(w, h) == 8 ? 100 : 136;
    const int band  = eob <= 1 ? 1 : eob <= 36 ? 8 : eob <= end16 ? 16 : 32;
    *eobx           = AOMMIN(w, band) - 1;
    *eoby           = AOMMIN(h, band) - 1;
}

static inline void get_eobx_eoby_scan_v_identity(int* eobx, int* eoby, TxSize tx_size, int eob) {
    eob -= 1;
    const int txfm_size_row = tx_size_high[tx_size];
    const int eoby_max      = AOMMIN(32, txfm_size_row) - 1;
    *eobx                   = eob / (eoby_max + 1);
    *eoby                   = (eob >= eoby_max) ? eoby_max : eob_fill[eob];
}

static inline void get_eobx_eoby_scan_h_identity(int* eobx, int* eoby, TxSize tx_size, int eob) {
    eob -= 1;
    const int txfm_size_col = tx_size_wide[tx_size];
    const int eobx_max      = AOMMIN(32, txfm_size_col) - 1;
    *eobx                   = (eob >= eobx_max) ? eobx_max : eob_fill[eob];
    const int temp_eoby     = eob / (eobx_max + 1);
    assert(temp_eoby < 32);
    *eoby = eob_fill[temp_eoby];
}

// Narrows a w x h block of coded coefficients (raster, stride w) to int16 and transposes it to dav1d's column-major
// order (stride h), one 8x8 tile at a time; w and h are multiples of 8.
static void pack_transpose(const int32_t* input, int16_t* out, int w, int h) {
    for (int r = 0; r < h; r += 8) {
        for (int c = 0; c < w; c += 8) {
            int16x8_t t[8];
            for (int i = 0; i < 8; i++) {
                const int32_t* p = input + (r + i) * w + c;
                t[i]             = vcombine_s16(vmovn_s32(vld1q_s32(p)), vmovn_s32(vld1q_s32(p + 4)));
            }
            transpose_elems_inplace_s16_8x8(&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7]);
            for (int i = 0; i < 8; i++) {
                vst1q_s16(out + (c + i) * h + r, t[i]);
            }
        }
    }
}

// pack_transpose for a dim x dim DCT_DCT block (dim 16 or 32), writing only what dav1d reads. Its first pass reads
// 8-row strips of the coefficients and skips strips 2, 3 and 4 below a last scan index (eob) of 36, 136 and 300.
// The default scan walks anti-diagonals, so those eobs also confine the nonzero coefficients to r + c < 8, 16 and
// 24: tiles of 8x8 past that band are stored as zeros instead of being loaded and transposed.
static void pack_dct_dct(const int32_t* input, int16_t* out, int dim, int eob) {
    const int band   = eob < 36 ? 0 : eob < 136 ? 1 : eob < 300 ? 2 : dim;
    const int strips = AOMMIN(band + 1, dim >> 3);
    for (int s = 0; s < strips; s++) {
        for (int t = 0; t < dim >> 3; t++) {
            int16x8_t v[8];
            if (s + t <= band) {
                for (int i = 0; i < 8; i++) {
                    const int32_t* p = input + (8 * s + i) * dim + 8 * t;
                    v[i]             = vcombine_s16(vmovn_s32(vld1q_s32(p)), vmovn_s32(vld1q_s32(p + 4)));
                }
                transpose_elems_inplace_s16_8x8(&v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]);
            } else {
                for (int i = 0; i < 8; i++) {
                    v[i] = vdupq_n_s16(0);
                }
            }
            for (int i = 0; i < 8; i++) {
                vst1q_s16(out + (8 * t + i) * dim + 8 * s, v[i]);
            }
        }
    }
}

static void inv_txf_add_4x4_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_4x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

static void inv_txf_add_4x8_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_4x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

#if CONFIG_ENABLE_HV4
static void inv_txf_add_4x16_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_4x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}
#endif // CONFIG_ENABLE_HV4

static void inv_txf_add_8x4_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_8x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

static void inv_txf_add_8x8_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_8x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

static void inv_txf_add_8x16_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_8x16_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

static void inv_txf_add_16x4_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_16x4_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

static void inv_txf_add_16x8_dav1d(int16_t* dqcoeff, uint8_t* dst, int32_t stride, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_ADST:
        svt_dav1d_inv_txfm_add_adst_identity_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_ADST:
        svt_dav1d_inv_txfm_add_identity_adst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case H_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_identity_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    case V_FLIPADST:
        svt_dav1d_inv_txfm_add_identity_flipadst_16x8_8bpc_neon(dst, stride, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

static void inv_txf_add_16x16_dav1d(int16_t* dqcoeff, uint8_t* dst_w, int32_t stride_w, TxType tx_type, int eob) {
    switch (tx_type) {
    case DCT_DCT:
        svt_dav1d_inv_txfm_add_dct_dct_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case DCT_ADST:
        svt_dav1d_inv_txfm_add_adst_dct_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case ADST_DCT:
        svt_dav1d_inv_txfm_add_dct_adst_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case ADST_ADST:
        svt_dav1d_inv_txfm_add_adst_adst_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case DCT_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_dct_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case FLIPADST_DCT:
        svt_dav1d_inv_txfm_add_dct_flipadst_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case FLIPADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_flipadst_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case FLIPADST_ADST:
        svt_dav1d_inv_txfm_add_adst_flipadst_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case ADST_FLIPADST:
        svt_dav1d_inv_txfm_add_flipadst_adst_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case IDTX:
        svt_dav1d_inv_txfm_add_identity_identity_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case H_DCT:
        svt_dav1d_inv_txfm_add_dct_identity_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    case V_DCT:
        svt_dav1d_inv_txfm_add_identity_dct_16x16_8bpc_neon(dst_w, stride_w, dqcoeff, eob);
        break;
    default:
        assert(0);
    }
}

// 1D itx types
typedef enum ATTRIBUTE_PACKED {
    IDCT_1D,
    IADST_1D,
    IFLIPADST_1D = IADST_1D,
    IIDENTITY_1D,
    ITX_TYPES_1D,
} ITX_TYPE_1D;

static const ITX_TYPE_1D vitx_1d_tab[TX_TYPES] = {
    IDCT_1D,
    IADST_1D,
    IDCT_1D,
    IADST_1D,
    IFLIPADST_1D,
    IDCT_1D,
    IFLIPADST_1D,
    IADST_1D,
    IFLIPADST_1D,
    IIDENTITY_1D,
    IDCT_1D,
    IIDENTITY_1D,
    IADST_1D,
    IIDENTITY_1D,
    IFLIPADST_1D,
    IIDENTITY_1D,
};

static const ITX_TYPE_1D hitx_1d_tab[TX_TYPES] = {
    IDCT_1D,
    IDCT_1D,
    IADST_1D,
    IADST_1D,
    IDCT_1D,
    IFLIPADST_1D,
    IFLIPADST_1D,
    IFLIPADST_1D,
    IADST_1D,
    IIDENTITY_1D,
    IIDENTITY_1D,
    IDCT_1D,
    IIDENTITY_1D,
    IADST_1D,
    IIDENTITY_1D,
    IFLIPADST_1D,
};

static inline void lowbd_add_flip_buffer_8xn_neon(int16x8_t* in, uint8_t* output_r, int32_t stride_r, uint8_t* output_w,
                                                  int32_t stride_w, int32_t flipud, const int32_t height) {
    int32_t       j    = flipud ? (height - 1) : 0;
    const int32_t step = flipud ? -1 : 1;
    int16x8_t     temp_output;
    for (int32_t i = 0; i < height; ++i, j += step) {
        temp_output = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(output_r + i * stride_r)));
        temp_output = vaddq_s16(temp_output, in[j]);
        vst1_u8(output_w + i * stride_w, vqmovun_s16(temp_output));
    }
}

static inline uint8x16_t lowbd_get_recon_16x16_neon(const uint8x16_t pred, int16x8_t res0, int16x8_t res1) {
    int16x8_t  temp_output[2];
    uint8x16_t temp_output_8q;
    temp_output[0] = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(pred)));
    temp_output[0] = vaddq_s16(temp_output[0], res0);
    temp_output[1] = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(pred)));
    temp_output[1] = vaddq_s16(temp_output[1], res1);
    temp_output_8q = vcombine_u8(vqmovun_s16(temp_output[0]), vqmovun_s16(temp_output[1]));
    return temp_output_8q;
}

static inline void lowbd_add_flip_buffer_16xn_neon(int16x8_t* in, uint8_t* output_r, int32_t stride_r,
                                                   uint8_t* output_w, int32_t stride_w, int32_t flipud,
                                                   int32_t height) {
    uint8x16_t    temp_output_8q;
    int32_t       j    = flipud ? (height - 1) : 0;
    const int32_t step = flipud ? -1 : 1;
    for (int32_t i = 0; i < height; ++i, j += step) {
        temp_output_8q = vld1q_u8(output_r + i * stride_r);
        temp_output_8q = lowbd_get_recon_16x16_neon(temp_output_8q, in[j], in[j + height]);
        vst1q_u8((output_w + i * stride_w), temp_output_8q);
    }
}

static inline void lowbd_inv_txfm2d_memset_neon(int16x8_t* a, int32_t size, int32_t value) {
    for (int32_t i = 0; i < size; i++) {
        a[i] = vdupq_n_s16((int16_t)value);
    }
}

// Widen before adding, even for a 45 degree rotation. The sum of two inputs can exceed INT16_MAX.
static AOM_FORCE_INLINE void itx_rotate(int16x8_t a, int16x8_t b, int16_t c, int16_t d, int16x8_t* x, int16x8_t* y) {
    int32x4_t x0 = vmull_n_s16(vget_low_s16(a), c);
    int32x4_t x1 = vmull_high_n_s16(a, c);
    int32x4_t y0 = vmull_n_s16(vget_low_s16(a), d);
    int32x4_t y1 = vmull_high_n_s16(a, d);
    x0           = vmlal_n_s16(x0, vget_low_s16(b), d);
    x1           = vmlal_high_n_s16(x1, b, d);
    y0           = vmlsl_n_s16(y0, vget_low_s16(b), c);
    y1           = vmlsl_high_n_s16(y1, b, c);
    *x           = vrshrn_high_n_s32(vrshrn_n_s32(x0, INV_COS_BIT), x1, INV_COS_BIT);
    *y           = vrshrn_high_n_s32(vrshrn_n_s32(y0, INV_COS_BIT), y1, INV_COS_BIT);
}

static AOM_FORCE_INLINE void itx_rotate_pair(int16x8_t* x, int i, int j, int16_t c, int16_t d) {
    itx_rotate(x[i], x[j], c, d, x + i, x + j);
}

// For a single input the Q12 cosine fits in Q15, so one rounded multiply suffices.
static AOM_FORCE_INLINE int16x8_t itx_scale(int16x8_t a, int16_t c) {
    return vqrdmulhq_n_s16(a, c * (1 << (15 - INV_COS_BIT)));
}

static AOM_FORCE_INLINE void itx_start(const int16x8_t* input, int count, int stride, int i, int j, int angle,
                                       int16x8_t* x, int16x8_t* y) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    const int16_t  c = cospi[angle], d = cospi[64 - angle];
    if (i < count && j < count) {
        itx_rotate(input[i * stride], input[j * stride], c, d, x, y);
    } else if (i < count) {
        *x = itx_scale(input[i * stride], c);
        *y = itx_scale(input[i * stride], d);
    } else if (j < count) {
        *x = itx_scale(input[j * stride], d);
        *y = itx_scale(input[j * stride], -c);
    } else {
        *x = *y = vdupq_n_s16(0);
    }
}

static AOM_FORCE_INLINE void itx_sum_diff(int16x8_t* a, int16x8_t* b) {
    const int16x8_t x = *a, y = *b;
    *a = vqaddq_s16(x, y);
    *b = vqsubq_s16(x, y);
}

// The butterfly direction alternates between groups of the same size.
static AOM_FORCE_INLINE void idct_butterflies(int16x8_t* v, int n, int group) {
    for (int base = 0; base < n; base += group) {
        for (int i = 0; i < group / 2; i++) {
            const int a = base + i, b = base + group - 1 - i;
            if (base & group) {
                itx_sum_diff(v + b, v + a);
            } else {
                itx_sum_diff(v + a, v + b);
            }
        }
    }
}

static AOM_FORCE_INLINE void idct_finish(const int16x8_t* even, const int16x8_t* odd, int16x8_t* out, int n) {
    for (int i = 0; i < n; i++) {
        out[i]             = vqaddq_s16(even[i], odd[n - 1 - i]);
        out[2 * n - 1 - i] = vqsubq_s16(even[i], odd[n - 1 - i]);
    }
}

// Apply the half-size IDCT to the even inputs. The odd inputs are in bit-reversed order.
// Read all inputs before storing the result as the 8-bit path can transform in place.
static AOM_FORCE_INLINE void idct4_core(const int16x8_t* in, int16x8_t* out, int count, int stride) {
    int16x8_t even[2], odd[2];
    itx_start(in, count, stride, 0, 2, 32, &even[0], &even[1]);
    itx_start(in, count, stride, 1, 3, 16, &odd[1], &odd[0]);
    idct_finish(even, odd, out, 2);
}

static AOM_FORCE_INLINE void idct8_core(const int16x8_t* in, int16x8_t* out, int count, int stride) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    int16x8_t      even[4], odd[4];
    idct4_core(in, even, (count + 1) / 2, 2 * stride);
    itx_start(in, count, stride, 1, 7, 8, &odd[3], &odd[0]);
    itx_start(in, count, stride, 5, 3, 40, &odd[2], &odd[1]);

    idct_butterflies(odd, 4, 2);
    itx_rotate_pair(odd, 1, 2, -cospi[32], cospi[32]);
    idct_finish(even, odd, out, 4);
}

static AOM_FORCE_INLINE void idct16_core(const int16x8_t* in, int16x8_t* out, int count, int stride) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    int16x8_t      even[8], odd[8];
    idct8_core(in, even, (count + 1) / 2, 2 * stride);
    itx_start(in, count, stride, 1, 15, 4, &odd[7], &odd[0]);
    itx_start(in, count, stride, 9, 7, 36, &odd[6], &odd[1]);
    itx_start(in, count, stride, 5, 11, 20, &odd[5], &odd[2]);
    itx_start(in, count, stride, 13, 3, 52, &odd[4], &odd[3]);

    idct_butterflies(odd, 8, 2);
    itx_rotate_pair(odd, 1, 6, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 2, 5, -cospi[48], -cospi[16]);

    idct_butterflies(odd, 8, 4);
    itx_rotate_pair(odd, 2, 5, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 3, 4, -cospi[32], cospi[32]);
    idct_finish(even, odd, out, 8);
}

static AOM_FORCE_INLINE void idct32_core(const int16x8_t* in, int16x8_t* out, int count, int stride) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    int16x8_t      even[16], odd[16];
    idct16_core(in, even, (count + 1) / 2, 2 * stride);
    itx_start(in, count, stride, 1, 31, 2, &odd[15], &odd[0]);
    itx_start(in, count, stride, 17, 15, 34, &odd[14], &odd[1]);
    itx_start(in, count, stride, 9, 23, 18, &odd[13], &odd[2]);
    itx_start(in, count, stride, 25, 7, 50, &odd[12], &odd[3]);
    itx_start(in, count, stride, 5, 27, 10, &odd[11], &odd[4]);
    itx_start(in, count, stride, 21, 11, 42, &odd[10], &odd[5]);
    itx_start(in, count, stride, 13, 19, 26, &odd[9], &odd[6]);
    itx_start(in, count, stride, 29, 3, 58, &odd[8], &odd[7]);

    idct_butterflies(odd, 16, 2);
    itx_rotate_pair(odd, 1, 14, -cospi[8], cospi[56]);
    itx_rotate_pair(odd, 2, 13, -cospi[56], -cospi[8]);
    itx_rotate_pair(odd, 5, 10, -cospi[40], cospi[24]);
    itx_rotate_pair(odd, 6, 9, -cospi[24], -cospi[40]);

    idct_butterflies(odd, 16, 4);
    itx_rotate_pair(odd, 2, 13, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 3, 12, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 4, 11, -cospi[48], -cospi[16]);
    itx_rotate_pair(odd, 5, 10, -cospi[48], -cospi[16]);

    idct_butterflies(odd, 16, 8);
    itx_rotate_pair(odd, 4, 11, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 5, 10, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 6, 9, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 7, 8, -cospi[32], cospi[32]);
    idct_finish(even, odd, out, 16);
}

static AOM_FORCE_INLINE void idct64_core(const int16x8_t* in, int16x8_t* out, int count, int stride) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    int16x8_t      even[32], odd[32];
    idct32_core(in, even, (count + 1) / 2, 2 * stride);
    itx_start(in, count, stride, 1, 63, 1, &odd[31], &odd[0]);
    itx_start(in, count, stride, 33, 31, 33, &odd[30], &odd[1]);
    itx_start(in, count, stride, 17, 47, 17, &odd[29], &odd[2]);
    itx_start(in, count, stride, 49, 15, 49, &odd[28], &odd[3]);
    itx_start(in, count, stride, 9, 55, 9, &odd[27], &odd[4]);
    itx_start(in, count, stride, 41, 23, 41, &odd[26], &odd[5]);
    itx_start(in, count, stride, 25, 39, 25, &odd[25], &odd[6]);
    itx_start(in, count, stride, 57, 7, 57, &odd[24], &odd[7]);
    itx_start(in, count, stride, 5, 59, 5, &odd[23], &odd[8]);
    itx_start(in, count, stride, 37, 27, 37, &odd[22], &odd[9]);
    itx_start(in, count, stride, 21, 43, 21, &odd[21], &odd[10]);
    itx_start(in, count, stride, 53, 11, 53, &odd[20], &odd[11]);
    itx_start(in, count, stride, 13, 51, 13, &odd[19], &odd[12]);
    itx_start(in, count, stride, 45, 19, 45, &odd[18], &odd[13]);
    itx_start(in, count, stride, 29, 35, 29, &odd[17], &odd[14]);
    itx_start(in, count, stride, 61, 3, 61, &odd[16], &odd[15]);

    idct_butterflies(odd, 32, 2);
    itx_rotate_pair(odd, 1, 30, -cospi[4], cospi[60]);
    itx_rotate_pair(odd, 2, 29, -cospi[60], -cospi[4]);
    itx_rotate_pair(odd, 5, 26, -cospi[36], cospi[28]);
    itx_rotate_pair(odd, 6, 25, -cospi[28], -cospi[36]);
    itx_rotate_pair(odd, 9, 22, -cospi[20], cospi[44]);
    itx_rotate_pair(odd, 10, 21, -cospi[44], -cospi[20]);
    itx_rotate_pair(odd, 13, 18, -cospi[52], cospi[12]);
    itx_rotate_pair(odd, 14, 17, -cospi[12], -cospi[52]);

    idct_butterflies(odd, 32, 4);
    itx_rotate_pair(odd, 2, 29, -cospi[8], cospi[56]);
    itx_rotate_pair(odd, 3, 28, -cospi[8], cospi[56]);
    itx_rotate_pair(odd, 4, 27, -cospi[56], -cospi[8]);
    itx_rotate_pair(odd, 5, 26, -cospi[56], -cospi[8]);
    itx_rotate_pair(odd, 10, 21, -cospi[40], cospi[24]);
    itx_rotate_pair(odd, 11, 20, -cospi[40], cospi[24]);
    itx_rotate_pair(odd, 12, 19, -cospi[24], -cospi[40]);
    itx_rotate_pair(odd, 13, 18, -cospi[24], -cospi[40]);

    idct_butterflies(odd, 32, 8);
    itx_rotate_pair(odd, 4, 27, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 5, 26, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 6, 25, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 7, 24, -cospi[16], cospi[48]);
    itx_rotate_pair(odd, 8, 23, -cospi[48], -cospi[16]);
    itx_rotate_pair(odd, 9, 22, -cospi[48], -cospi[16]);
    itx_rotate_pair(odd, 10, 21, -cospi[48], -cospi[16]);
    itx_rotate_pair(odd, 11, 20, -cospi[48], -cospi[16]);

    idct_butterflies(odd, 32, 16);
    itx_rotate_pair(odd, 8, 23, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 9, 22, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 10, 21, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 11, 20, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 12, 19, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 13, 18, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 14, 17, -cospi[32], cospi[32]);
    itx_rotate_pair(odd, 15, 16, -cospi[32], cospi[32]);
    idct_finish(even, odd, out, 32);
}

// Each ADST stage halves the butterfly group size. Apply the signs after the last rotation.
static AOM_FORCE_INLINE void iadst_butterflies(int16x8_t* x, int half) {
    for (int i = 0; i < half; i++) {
        itx_sum_diff(&x[i], &x[half + i]);
    }
}

static AOM_FORCE_INLINE void iadst8_core(const int16x8_t* in, int16x8_t* out, int count) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    int16x8_t      x[8];
    itx_start(in, count, 1, 7, 0, 4, &x[0], &x[1]);
    itx_start(in, count, 1, 5, 2, 20, &x[2], &x[3]);
    itx_start(in, count, 1, 3, 4, 36, &x[4], &x[5]);
    itx_start(in, count, 1, 1, 6, 52, &x[6], &x[7]);

    iadst_butterflies(x + 0, 4);
    itx_rotate_pair(x, 4, 5, cospi[16], cospi[48]);
    itx_rotate_pair(x, 7, 6, cospi[48], cospi[16]);

    iadst_butterflies(x + 0, 2);
    iadst_butterflies(x + 4, 2);
    itx_rotate_pair(x, 2, 3, cospi[32], cospi[32]);
    itx_rotate_pair(x, 6, 7, cospi[32], cospi[32]);

    out[0] = x[0];
    out[1] = vqnegq_s16(x[4]);
    out[2] = x[6];
    out[3] = vqnegq_s16(x[2]);
    out[4] = x[3];
    out[5] = vqnegq_s16(x[7]);
    out[6] = x[5];
    out[7] = vqnegq_s16(x[1]);
}

static AOM_FORCE_INLINE void iadst16_core(const int16x8_t* in, int16x8_t* out, int count) {
    const int32_t* cospi = cospi_arr(INV_COS_BIT);
    int16x8_t      x[16];
    itx_start(in, count, 1, 15, 0, 2, &x[0], &x[1]);
    itx_start(in, count, 1, 13, 2, 10, &x[2], &x[3]);
    itx_start(in, count, 1, 11, 4, 18, &x[4], &x[5]);
    itx_start(in, count, 1, 9, 6, 26, &x[6], &x[7]);
    itx_start(in, count, 1, 7, 8, 34, &x[8], &x[9]);
    itx_start(in, count, 1, 5, 10, 42, &x[10], &x[11]);
    itx_start(in, count, 1, 3, 12, 50, &x[12], &x[13]);
    itx_start(in, count, 1, 1, 14, 58, &x[14], &x[15]);

    iadst_butterflies(x + 0, 8);
    itx_rotate_pair(x, 8, 9, cospi[8], cospi[56]);
    itx_rotate_pair(x, 10, 11, cospi[40], cospi[24]);
    itx_rotate_pair(x, 13, 12, cospi[56], cospi[8]);
    itx_rotate_pair(x, 15, 14, cospi[24], cospi[40]);

    iadst_butterflies(x + 0, 4);
    iadst_butterflies(x + 8, 4);
    itx_rotate_pair(x, 4, 5, cospi[16], cospi[48]);
    itx_rotate_pair(x, 7, 6, cospi[48], cospi[16]);
    itx_rotate_pair(x, 12, 13, cospi[16], cospi[48]);
    itx_rotate_pair(x, 15, 14, cospi[48], cospi[16]);

    iadst_butterflies(x + 0, 2);
    iadst_butterflies(x + 4, 2);
    iadst_butterflies(x + 8, 2);
    iadst_butterflies(x + 12, 2);
    itx_rotate_pair(x, 2, 3, cospi[32], cospi[32]);
    itx_rotate_pair(x, 6, 7, cospi[32], cospi[32]);
    itx_rotate_pair(x, 10, 11, cospi[32], cospi[32]);
    itx_rotate_pair(x, 14, 15, cospi[32], cospi[32]);

    out[0]  = x[0];
    out[1]  = vqnegq_s16(x[8]);
    out[2]  = x[12];
    out[3]  = vqnegq_s16(x[4]);
    out[4]  = x[6];
    out[5]  = vqnegq_s16(x[14]);
    out[6]  = x[10];
    out[7]  = vqnegq_s16(x[2]);
    out[8]  = x[3];
    out[9]  = vqnegq_s16(x[11]);
    out[10] = x[15];
    out[11] = vqnegq_s16(x[7]);
    out[12] = x[5];
    out[13] = vqnegq_s16(x[13]);
    out[14] = x[9];
    out[15] = vqnegq_s16(x[1]);
}

static void idct8_low1_neon(const int16x8_t* input, int16x8_t* output) {
    const int16x8_t dc = itx_scale(input[0], cospi_arr(INV_COS_BIT)[32]);
    for (int i = 0; i < 8; i++) {
        output[i] = dc;
    }
}

static void idct8_neon(const int16x8_t* input, int16x8_t* output) {
    idct8_core(input, output, 8, 1);
}

static void idct16_low1_neon(const int16x8_t* input, int16x8_t* output) {
    const int16x8_t dc = itx_scale(input[0], cospi_arr(INV_COS_BIT)[32]);
    for (int i = 0; i < 16; i++) {
        output[i] = dc;
    }
}

static void idct16_low8_neon(const int16x8_t* input, int16x8_t* output) {
    idct16_core(input, output, 8, 1);
}

static void idct16_neon(const int16x8_t* input, int16x8_t* output) {
    idct16_core(input, output, 16, 1);
}

static void idct32_low1_neon(const int16x8_t* input, int16x8_t* output) {
    const int16x8_t dc = itx_scale(input[0], cospi_arr(INV_COS_BIT)[32]);
    for (int i = 0; i < 32; i++) {
        output[i] = dc;
    }
}

static void idct32_low8_neon(const int16x8_t* input, int16x8_t* output) {
    idct32_core(input, output, 8, 1);
}

static void idct32_low16_neon(const int16x8_t* input, int16x8_t* output) {
    idct32_core(input, output, 16, 1);
}

static void idct32_neon(const int16x8_t* input, int16x8_t* output) {
    idct32_core(input, output, 32, 1);
}

static void idct64_low1_neon(const int16x8_t* input, int16x8_t* output) {
    const int16x8_t dc = itx_scale(input[0], cospi_arr(INV_COS_BIT)[32]);
    for (int i = 0; i < 64; i++) {
        output[i] = dc;
    }
}

static void idct64_low8_neon(const int16x8_t* input, int16x8_t* output) {
    idct64_core(input, output, 8, 1);
}

static void idct64_low16_neon(const int16x8_t* input, int16x8_t* output) {
    idct64_core(input, output, 16, 1);
}

static void idct64_low32_neon(const int16x8_t* input, int16x8_t* output) {
    idct64_core(input, output, 32, 1);
}

static void iadst8_low1_neon(const int16x8_t* input, int16x8_t* output) {
    iadst8_core(input, output, 1);
}

static void iadst8_neon(const int16x8_t* input, int16x8_t* output) {
    iadst8_core(input, output, 8);
}

static void iadst16_low1_neon(const int16x8_t* input, int16x8_t* output) {
    iadst16_core(input, output, 1);
}

static void iadst16_low8_neon(const int16x8_t* input, int16x8_t* output) {
    iadst16_core(input, output, 8);
}

static void iadst16_neon(const int16x8_t* input, int16x8_t* output) {
    iadst16_core(input, output, 16);
}

static inline void av1_round_shift_array_16_neon(int16x8_t* arr, int32_t size, int32_t bit) {
    assert(!(size % 4));
    if (!bit) {
        return;
    }
    const int16x8_t dup_bits_n_16x8 = vdupq_n_s16((int16_t)(-bit));
    for (int32_t i = 0; i < size; i++) {
        arr[i] = vrshlq_s16(arr[i], dup_bits_n_16x8);
    }
}

static inline void flip_buf_ud_neon(int16x8_t* input, int32_t size) {
    int16x8_t temp[8];
    for (int32_t i = 0; i < size; ++i) {
        temp[i] = input[size - 1 - i];
    }
    for (int32_t i = 0; i < size; ++i) {
        input[i] = temp[i];
    }
}

static inline void load_buffer_32bit_to_16bit_neon(const int32_t* input, int32_t stride, int16x8_t* const a,
                                                   int32_t out_size) {
    for (int32_t i = 0; i < out_size; ++i) {
        a[i] = vcombine_s16(vmovn_s32(vld1q_s32(input)), vmovn_s32(vld1q_s32(input + 4)));
        input += stride;
    }
}

static int16_t sqrt_2_list[TX_SIZES] = {5793, 2 * 4096, 2 * 5793, 4 * 4096, 4 * 5793};

static inline void identity_txfm_round_neon(int16x8_t* input, int16x8_t* output, int32_t txw_idx, int8_t size,
                                            int32_t bit) {
    const int32x4_t dup_bits_n_32x4 = vdupq_n_s32((int32_t)(-bit));
    int16x4_t       scale           = vdup_n_s16(sqrt_2_list[txw_idx]);
    int16x4_t       low_i16, high_i16;
    int32x4_t       low_i32, high_i32;
    for (int32_t i = 0; i < size; i++) {
        int32x4_t temp_out_low  = vmull_s16(vget_low_s16(input[i]), scale);
        int32x4_t temp_out_high = vmull_s16(vget_high_s16(input[i]), scale);
        low_i32                 = vrshlq_s32(vrshrq_n_s32(temp_out_low, 12), dup_bits_n_32x4);
        high_i32                = vrshlq_s32(vrshrq_n_s32(temp_out_high, 12), dup_bits_n_32x4);
        low_i16                 = vqmovn_s32(low_i32);
        high_i16                = vqmovn_s32(high_i32);
        output[i]               = vcombine_s16(low_i16, high_i16);
    }
}

static inline void round_shift_for_rect(int16x8_t* input, int16x8_t* output, int size) {
    const int16_t factor = new_inv_sqrt2 << (15 - new_sqrt2_bits);
    for (int i = 0; i < size; i++) {
        output[i] = vqrdmulhq_n_s16(input[i], factor);
    }
}

// Functions for blocks with eob at DC and within
// topleft 8x8, 16x16, 32x32 corner
static const InvTransformNeon lowbd_txfm_all_1d_zeros_w_arr[TX_SIZES][ITX_TYPES_1D][4] = {
    {
        {NULL, NULL, NULL, NULL},
        {NULL, NULL, NULL, NULL},
        {NULL, NULL, NULL, NULL},
    },
    {{idct8_low1_neon, idct8_neon, NULL, NULL}, {iadst8_low1_neon, iadst8_neon, NULL, NULL}, {NULL, NULL, NULL, NULL}},
    {
        {idct16_low1_neon, idct16_low8_neon, idct16_neon, NULL},
        {iadst16_low1_neon, iadst16_low8_neon, iadst16_neon, NULL},
        {NULL, NULL, NULL, NULL},
    },
    {{idct32_low1_neon, idct32_low8_neon, idct32_low16_neon, idct32_neon},
     {NULL, NULL, NULL, NULL},
     {NULL, NULL, NULL, NULL}},
    {{idct64_low1_neon, idct64_low8_neon, idct64_low16_neon, idct64_low32_neon},
     {NULL, NULL, NULL, NULL},
     {NULL, NULL, NULL, NULL}}};

static inline void lowbd_inv_txfm2d_add_idtx_neon(const int32_t* input, uint8_t* output_r, int32_t stride_r,
                                                  uint8_t* output_w, int32_t stride_w, TxType tx_type, TxSize tx_size,
                                                  int32_t eob) {
    (void)tx_type;
    int16x8_t a[32 * 4];
    int16x8_t b[32 * 4];
    int32_t   eobx, eoby;
    get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
    const int8_t* shift                   = svt_aom_inv_txfm_shift_ls[tx_size];
    const int32_t txw_idx                 = get_txw_idx(tx_size);
    const int32_t txh_idx                 = get_txh_idx(tx_size);
    const int32_t txfm_size_col           = tx_size_wide[tx_size];
    const int32_t txfm_size_row           = tx_size_high[tx_size];
    const int32_t buf_size_w_div8         = txfm_size_col >> 3;
    const int32_t buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
    const int32_t buf_size_nonzero_w_div8 = (eobx + 8) >> 3;
    const int32_t rect_type               = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
    const int32_t input_stride            = AOMMIN(32, txfm_size_col);
    lowbd_inv_txfm2d_memset_neon(&a[0], (txfm_size_col * (txfm_size_row) >> 3), 0);
    lowbd_inv_txfm2d_memset_neon(&b[0], (txfm_size_col * (txfm_size_row) >> 3), 0);
    int32_t temp_b = 0;
    for (int32_t i = 0; i < buf_size_nonzero_h_div8; i++) {
        int16x8_t*     cur_a     = &a[i * txfm_size_col];
        const int32_t* input_row = input + i * input_stride * 8;
        for (int32_t j = 0; j < buf_size_nonzero_w_div8; ++j) {
            int16x8_t* buf0_cur = cur_a + j * 8;
            load_buffer_32bit_to_16bit_neon(input_row + j * 8, input_stride, buf0_cur, 8);
            transpose_arrays_s16_8x8(buf0_cur, buf0_cur);
        }
        if (abs(rect_type) == 1) {
            round_shift_for_rect(cur_a, cur_a, input_stride);
        }
        identity_txfm_round_neon(cur_a, cur_a, txw_idx, buf_size_nonzero_w_div8 << 3, -shift[0]);
        for (int32_t j = 0; j < buf_size_w_div8; ++j) {
            transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
        }
        temp_b += 8;
    }

    for (int32_t j = 0; j < buf_size_w_div8; ++j) {
        identity_txfm_round_neon(&b[j * txfm_size_row], &b[j * txfm_size_row], txh_idx, txfm_size_row, -shift[1]);
    }
    if (txfm_size_col >= 16) {
        for (int32_t i = 0; i < (txfm_size_col >> 4); i++) {
            lowbd_add_flip_buffer_16xn_neon(
                &b[i * txfm_size_row * 2], output_r + 16 * i, stride_r, output_w + 16 * i, stride_w, 0, txfm_size_row);
        }
    } else if (txfm_size_col == 8) {
        lowbd_add_flip_buffer_8xn_neon(b, output_r, stride_r, output_w, stride_w, 0, txfm_size_row);
    }
}

static inline void lowbd_inv_txfm2d_add_v_identity_neon(const int32_t* input, uint8_t* output_r, int32_t stride_r,
                                                        uint8_t* output_w, int32_t stride_w, TxType tx_type,
                                                        TxSize tx_size, int32_t eob) {
    int16x8_t a[16 * 2];
    int16x8_t b[16 * 2];
    int32_t   eobx, eoby, ud_flip, lr_flip;
    get_eobx_eoby_scan_v_identity(&eobx, &eoby, tx_size, eob);
    const int8_t* shift                   = svt_aom_inv_txfm_shift_ls[tx_size];
    const int32_t txw_idx                 = get_txw_idx(tx_size);
    const int32_t txh_idx                 = get_txh_idx(tx_size);
    const int32_t txfm_size_col           = tx_size_wide[tx_size];
    const int32_t txfm_size_row           = tx_size_high[tx_size];
    const int32_t buf_size_w_div8         = txfm_size_col >> 3;
    const int32_t buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
    const int32_t buf_size_nonzero_w_div8 = (eobx + 8) >> 3;
    const int32_t input_stride            = AOMMIN(32, txfm_size_col);
    const int32_t rect_type               = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
    const int32_t fun_idx_x               = lowbd_txfm_all_1d_zeros_idx[eobx];
    lowbd_inv_txfm2d_memset_neon(&b[0], (txfm_size_col * (txfm_size_row) >> 3), 0);
    int32_t                temp_b   = 0;
    const InvTransformNeon row_txfm = lowbd_txfm_all_1d_zeros_w_arr[txw_idx][hitx_1d_tab[tx_type]][fun_idx_x];

    assert(row_txfm != NULL);

    get_flip_cfg(tx_type, &ud_flip, &lr_flip);

    for (int32_t i = 0; i < buf_size_nonzero_h_div8; i++) {
        int16x8_t*     cur_a     = &a[i * txfm_size_col];
        const int32_t* input_row = input + i * input_stride * 8;
        for (int32_t j = 0; j < buf_size_nonzero_w_div8; ++j) {
            int16x8_t* buf0_cur = cur_a + j * 8;
            load_buffer_32bit_to_16bit_neon(input_row + j * 8, input_stride, buf0_cur, 8);
            transpose_arrays_s16_8x8(buf0_cur, buf0_cur);
        }
        if (abs(rect_type) == 1) {
            round_shift_for_rect(cur_a, cur_a, input_stride);
        }
        row_txfm(cur_a, cur_a);
        av1_round_shift_array_16_neon(cur_a, txfm_size_col, -shift[0]);
        if (lr_flip == 1) {
            for (int32_t j = 0; j < buf_size_w_div8; ++j) {
                flip_buf_ud_neon(&cur_a[j * 8], 8);
                transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * (buf_size_w_div8 - 1 - j)]);
            }
            temp_b += 8;
        } else {
            for (int32_t j = 0; j < buf_size_w_div8; ++j) {
                transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
            }
            temp_b += 8;
        }
    }
    for (int32_t j = 0; j < buf_size_w_div8; ++j) {
        identity_txfm_round_neon(&b[j * txfm_size_row], &b[j * txfm_size_row], txh_idx, txfm_size_row, -shift[1]);
    }
    if (txfm_size_col >= 16) {
        for (int32_t i = 0; i < (txfm_size_col >> 4); i++) {
            lowbd_add_flip_buffer_16xn_neon(
                &b[i * txfm_size_row * 2], output_r + 16 * i, stride_r, output_w + 16 * i, stride_w, 0, txfm_size_row);
        }
    } else if (txfm_size_col == 8) {
        lowbd_add_flip_buffer_8xn_neon(b, output_r, stride_r, output_w, stride_w, 0, txfm_size_row);
    }
}

static inline void lowbd_inv_txfm2d_add_h_identity_neon(const int32_t* input, uint8_t* output_r, int32_t stride_r,
                                                        uint8_t* output_w, int32_t stride_w, TxType tx_type,
                                                        TxSize tx_size, int32_t eob) {
    int16x8_t a[16 * 2];
    int16x8_t b[16 * 2];
    int32_t   eobx, eoby, ud_flip, lr_flip;
    get_eobx_eoby_scan_h_identity(&eobx, &eoby, tx_size, eob);
    const int8_t* shift                   = svt_aom_inv_txfm_shift_ls[tx_size];
    const int32_t txw_idx                 = get_txw_idx(tx_size);
    const int32_t txh_idx                 = get_txh_idx(tx_size);
    const int32_t txfm_size_col           = tx_size_wide[tx_size];
    const int32_t txfm_size_row           = tx_size_high[tx_size];
    const int32_t buf_size_w_div8         = txfm_size_col >> 3;
    const int32_t buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
    const int32_t buf_size_nonzero_w_div8 = (eobx + 8) >> 3;
    const int32_t input_stride            = AOMMIN(32, txfm_size_col);
    const int32_t rect_type               = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
    const int32_t fun_idx_y               = lowbd_txfm_all_1d_zeros_idx[eoby];
    lowbd_inv_txfm2d_memset_neon(&a[0], (txfm_size_col * (txfm_size_row) >> 3), 0);
    int32_t                temp_b   = 0;
    const InvTransformNeon col_txfm = lowbd_txfm_all_1d_zeros_w_arr[txh_idx][vitx_1d_tab[tx_type]][fun_idx_y];

    assert(col_txfm != NULL);

    get_flip_cfg(tx_type, &ud_flip, &lr_flip);

    for (int32_t i = 0; i < buf_size_nonzero_h_div8; i++) {
        int16x8_t*     cur_a     = &a[i * txfm_size_col];
        const int32_t* input_row = input + i * input_stride * 8;
        for (int32_t j = 0; j < buf_size_nonzero_w_div8; ++j) {
            int16x8_t* buf0_cur = cur_a + j * 8;
            load_buffer_32bit_to_16bit_neon(input_row + j * 8, input_stride, buf0_cur, 8);
            transpose_arrays_s16_8x8(buf0_cur, buf0_cur);
        }
        if (abs(rect_type) == 1) {
            round_shift_for_rect(cur_a, cur_a, input_stride);
        }
        identity_txfm_round_neon(cur_a, cur_a, txw_idx, buf_size_nonzero_w_div8 << 3, -shift[0]);
        for (int32_t j = 0; j < buf_size_w_div8; ++j) {
            transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
        }
        temp_b += 8;
    }
    for (int32_t j = 0; j < buf_size_w_div8; ++j) {
        col_txfm(&b[j * txfm_size_row], &b[j * txfm_size_row]);
        av1_round_shift_array_16_neon(&b[j * txfm_size_row], txfm_size_row, -shift[1]);
    }
    if (txfm_size_col >= 16) {
        for (int32_t i = 0; i < (txfm_size_col >> 4); i++) {
            lowbd_add_flip_buffer_16xn_neon(&b[i * txfm_size_row * 2],
                                            output_r + 16 * i,
                                            stride_r,
                                            output_w + 16 * i,
                                            stride_w,
                                            ud_flip,
                                            txfm_size_row);
        }
    } else if (txfm_size_col == 8) {
        lowbd_add_flip_buffer_8xn_neon(b, output_r, stride_r, output_w, stride_w, ud_flip, txfm_size_row);
    }
}

static inline void lowbd_inv_txfm2d_add_no_identity_neon(const int32_t* input, uint8_t* output_r, int32_t stride_r,
                                                         uint8_t* output_w, int32_t stride_w, TxType tx_type,
                                                         TxSize tx_size, int32_t eob) {
    int16x8_t a[64 * 8];
    int16x8_t b[64 * 8];
    int32_t   eobx, eoby, ud_flip, lr_flip;
    get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
    const int8_t* shift                   = svt_aom_inv_txfm_shift_ls[tx_size];
    const int32_t txw_idx                 = get_txw_idx(tx_size);
    const int32_t txh_idx                 = get_txh_idx(tx_size);
    const int32_t txfm_size_col           = tx_size_wide[tx_size];
    const int32_t txfm_size_row           = tx_size_high[tx_size];
    const int32_t buf_size_w_div8         = txfm_size_col >> 3;
    const int32_t buf_size_nonzero_h_div8 = (eoby + 8) >> 3;
    const int32_t buf_size_nonzero_w_div8 = (eobx + 8) >> 3;
    const int32_t input_stride            = AOMMIN(32, txfm_size_col);
    const int32_t rect_type               = get_rect_tx_log_ratio(txfm_size_col, txfm_size_row);
    const int32_t fun_idx_x               = lowbd_txfm_all_1d_zeros_idx[eobx];
    const int32_t fun_idx_y               = lowbd_txfm_all_1d_zeros_idx[eoby];
    int32_t       temp_b                  = 0;

    const InvTransformNeon row_txfm = lowbd_txfm_all_1d_zeros_w_arr[txw_idx][hitx_1d_tab[tx_type]][fun_idx_x];
    const InvTransformNeon col_txfm = lowbd_txfm_all_1d_zeros_w_arr[txh_idx][vitx_1d_tab[tx_type]][fun_idx_y];

    assert(col_txfm != NULL);
    assert(row_txfm != NULL);

    get_flip_cfg(tx_type, &ud_flip, &lr_flip);

    for (int32_t i = 0; i < buf_size_nonzero_h_div8; i++) {
        int16x8_t*     cur_a     = &a[i * txfm_size_col];
        const int32_t* input_row = input + i * input_stride * 8;
        for (int32_t j = 0; j < buf_size_nonzero_w_div8; ++j) {
            int16x8_t* buf0_cur = cur_a + j * 8;
            load_buffer_32bit_to_16bit_neon(input_row + j * 8, input_stride, buf0_cur, 8);
            transpose_arrays_s16_8x8(buf0_cur, buf0_cur);
        }

        if (abs(rect_type) == 1) {
            round_shift_for_rect(cur_a, cur_a, input_stride);
        }
        row_txfm(cur_a, cur_a);
        av1_round_shift_array_16_neon(cur_a, txfm_size_col, -shift[0]);
        if (lr_flip == 1) {
            for (int32_t j = 0; j < buf_size_w_div8; ++j) {
                flip_buf_ud_neon(&cur_a[j * 8], 8);
                transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * (buf_size_w_div8 - 1 - j)]);
            }
            temp_b += 8;
        } else {
            for (int32_t j = 0; j < buf_size_w_div8; ++j) {
                transpose_arrays_s16_8x8(&cur_a[j * 8], &b[temp_b + txfm_size_row * j]);
            }
            temp_b += 8;
        }
    }
    for (int32_t j = 0; j < buf_size_w_div8; ++j) {
        col_txfm(&b[j * txfm_size_row], &b[j * txfm_size_row]);
        av1_round_shift_array_16_neon(&b[j * txfm_size_row], txfm_size_row, -shift[1]);
    }

    if (txfm_size_col >= 16) {
        for (int32_t i = 0; i < (txfm_size_col >> 4); i++) {
            lowbd_add_flip_buffer_16xn_neon(&b[i * txfm_size_row * 2],
                                            output_r + 16 * i,
                                            stride_r,
                                            output_w + 16 * i,
                                            stride_w,
                                            ud_flip,
                                            txfm_size_row);
        }
    } else if (txfm_size_col == 8) {
        lowbd_add_flip_buffer_8xn_neon(b, output_r, stride_r, output_w, stride_w, ud_flip, txfm_size_row);
    }
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
int svt_av1_highbd_inv_txfm_try_narrow_neon(const int32_t* input, const uint16_t* pred, int sp, uint16_t* dest, int dp,
                                            TxType tx_type, TxSize tx_size, int eob) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    if (w < 8 || h < 8 || (tx_type != DCT_DCT && (w > 16 || h > 16))) {
        return 0;
    }

    int eobx, eoby;
    get_eobx_eoby_scan_default(&eobx, &eoby, tx_size, eob);
    const int               fx          = lowbd_txfm_all_1d_zeros_idx[eobx];
    const int               fy          = lowbd_txfm_all_1d_zeros_idx[eoby];
    const InvTransformNeon* row_kernels = lowbd_txfm_all_1d_zeros_w_arr[get_txw_idx(tx_size)][hitx_1d_tab[tx_type]];
    const InvTransformNeon  top_txfm    = row_kernels[fx];
    const InvTransformNeon  col_txfm    = lowbd_txfm_all_1d_zeros_w_arr[get_txh_idx(tx_size)][vitx_1d_tab[tx_type]][fy];
    if (!top_txfm || !col_txfm) {
        return 0;
    }
    const int stride   = AOMMIN(32, w);
    const int rows     = (eoby + 8) & ~7;
    const int top_cols = (eobx + 8) & ~7;
    const int rect     = abs(get_rect_tx_log_ratio(w, h)) == 1;
    const int shift    = -svt_aom_inv_txfm_shift_ls[tx_size][0];
    assert(shift >= 1 && shift <= 2 && svt_aom_inv_txfm_shift_ls[tx_size][1] == -4);
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    // Each 1D stage is bounded by the sum of the input magnitudes plus 63 for rounding.
    // See test/benchmarking/verify_inverse_bounds.py.
    int16x8_t columns[32 * 8], out[64];
    unsigned  total = 0;
    for (int i = 0; i < rows; i += 8) {
        // Up through diagonal 15, rows 8..15 use at most eight columns.
        const int              cols     = i == 8 && top_cols == 16 && eob <= 136 ? 8 : top_cols;
        const InvTransformNeon row_txfm = cols == top_cols ? top_txfm : row_kernels[1];
        int16x8_t              in[32];
        uint32x4_t             magnitude[2] = {vdupq_n_u32(0), vdupq_n_u32(0)};
        for (int j = 0; j < cols; j += 8) {
            int16x8_t tile[8];
            for (int y = 0; y < 8; y++) {
                const int32_t*  row = input + (i + y) * stride + j;
                const int16x8_t v   = vqmovn_high_s32(vqmovn_s32(vld1q_s32(row)), vld1q_s32(row + 4));
                tile[y]             = v;
                // A saturated input alone exceeds the bound. Count abs(INT16_MIN) as 32768.
                magnitude[y & 1] = vpadalq_u16(magnitude[y & 1], vreinterpretq_u16_s16(vabsq_s16(v)));
            }
            transpose_arrays_s16_8x8(tile, in + j);
        }
        const unsigned group = vaddvq_u32(vaddq_u32(magnitude[0], magnitude[1]));
        if (group > 32704) {
            return 0;
        }
        total += group;
        if (rect) {
            round_shift_for_rect(in, in, cols);
        }
        row_txfm(in, out);
        av1_round_shift_array_16_neon(out, w, shift);
        for (int j = 0; j < w; j += 8) {
            if (lr_flip) {
                flip_buf_ud_neon(out + j, 8);
            }
            const int col = lr_flip ? w - j - 8 : j;
            transpose_arrays_s16_8x8(out + j, columns + (col >> 3) * rows + i);
        }
    }
    // At most 32 coded rows and a shift of at least 1 give a bound of
    // 30000 + 32 * (63 / 2 + 0.5) + 63 = 31087 for the column transform.
    if (total > (30000u << shift)) {
        return 0;
    }
    for (int j = 0; j < w; j += 8) {
        col_txfm(columns + (j >> 3) * rows, out);
        for (int i = 0; i < h; i++) {
            const int       y = ud_flip ? h - 1 - i : i;
            const int16x8_t p = vreinterpretq_s16_u16(vld1q_u16(pred + i * sp + j));
            // The final shift leaves room to add the 10-bit prediction.
            const int16x8_t sum     = vrsraq_n_s16(p, out[y], 4);
            const int16x8_t clipped = vminq_s16(vmaxq_s16(sum, vdupq_n_s16(0)), vdupq_n_s16(1023));
            vst1q_u16(dest + i * dp + j, vreinterpretq_u16_s16(clipped));
        }
    }
    return 1;
}

#endif

void svt_dav1d_inv_txfm_add_neon(const TranLow* dqcoeff, uint8_t* dst_r, int32_t stride_r, uint8_t* dst_w,
                                 int32_t stride_w, const TxfmParam* txfm_param) {
#if CONFIG_ENABLE_LOSSLESS
#if MOBILE_BUILD
    // MOBILE codes lossless blocks (8-bit 4x4 WHT) with dav1d's kernel in the TX_4X4 case below: the C fallback links
    // every C inverse transform size. Unit-test builds keep it for the other sizes and bit depths the tests drive with
    // lossless set.
#ifdef SVT_AV1_UNIT_TEST_BUILD
    if (txfm_param->lossless && (txfm_param->tx_size != TX_4X4 || txfm_param->bd != EB_EIGHT_BIT)) {
        svt_av1_inv_txfm_add_c(dqcoeff, dst_r, stride_r, dst_w, stride_w, txfm_param);
        return;
    }
#else
    assert(!txfm_param->lossless || txfm_param->tx_size == TX_4X4);
#endif
#else
    if (txfm_param->lossless) {
        svt_av1_inv_txfm_add_c(dqcoeff, dst_r, stride_r, dst_w, stride_w, txfm_param);
        return;
    }
#endif
#endif

    const TxSize tx_size = txfm_param->tx_size;
    DECLARE_ALIGNED(32, int16_t, dqcoeff_16[MAX_TX_SQUARE]);

    if (dst_r != dst_w) {
        switch (txfm_param->tx_size) {
        case TX_4X4:
        case TX_4X8:
        case TX_4X16:
            for (int32_t i = 0; i < tx_size_high[tx_size]; i++) {
                memcpy(dst_w + i * stride_w, dst_r + i * stride_r, 4);
            }
            break;
        case TX_8X4:
        case TX_8X8:
        case TX_8X16:
        case TX_8X32:
            for (int32_t i = 0; i < tx_size_high[tx_size]; i++) {
                vst1_u8(dst_w + i * stride_w, vld1_u8(dst_r + i * stride_r));
            }
            break;
        case TX_16X4:
        case TX_16X8:
        case TX_16X16:
        case TX_16X32:
        case TX_16X64:
            for (int32_t i = 0; i < tx_size_high[tx_size]; i++) {
                vst1q_u8(dst_w + i * stride_w, vld1q_u8(dst_r + i * stride_r));
            }
            break;
        case TX_32X8:
        case TX_32X16:
        case TX_32X32:
        case TX_32X64:
            for (int32_t i = 0; i < tx_size_high[tx_size]; i++) {
                vst1q_u8(dst_w + i * stride_w, vld1q_u8(dst_r + i * stride_r));
                vst1q_u8(dst_w + i * stride_w + 16, vld1q_u8(dst_r + i * stride_r + 16));
            }
            break;
        case TX_64X16:
        case TX_64X32:
        case TX_64X64:
            for (int32_t i = 0; i < tx_size_high[tx_size]; i++) {
                vst1q_u8(dst_w + i * stride_w, vld1q_u8(dst_r + i * stride_r));
                vst1q_u8(dst_w + i * stride_w + 16, vld1q_u8(dst_r + i * stride_r + 16));
                vst1q_u8(dst_w + i * stride_w + 32, vld1q_u8(dst_r + i * stride_r + 32));
                vst1q_u8(dst_w + i * stride_w + 48, vld1q_u8(dst_r + i * stride_r + 48));
            }
            break;
        default:
            assert(0);
        }
    }

    const TxType tx_type = txfm_param->tx_type;
    // dav1d's eob is the last nonzero scan index (0 = DC only); SVT's eob is a count.
    const int eob = txfm_param->eob > 0 ? txfm_param->eob - 1 : 0;

    if (eob == 0 && tx_type == DCT_DCT && !txfm_param->lossless) {
        // DC only: dav1d's dct_dct kernels read just the first coefficient, so the block is not packed.
        dqcoeff_16[0] = (int16_t)dqcoeff[0];
        switch (tx_size) {
        case TX_4X4:
            svt_dav1d_inv_txfm_add_dct_dct_4x4_8bpc_neon(dst_w, stride_w, dqcoeff_16, 0);
            return;
        case TX_8X8:
            svt_dav1d_inv_txfm_add_dct_dct_8x8_8bpc_neon(dst_w, stride_w, dqcoeff_16, 0);
            return;
        case TX_16X16:
            svt_dav1d_inv_txfm_add_dct_dct_16x16_8bpc_neon(dst_w, stride_w, dqcoeff_16, 0);
            return;
        case TX_32X32:
            svt_dav1d_inv_txfm_add_dct_dct_32x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, 0);
            return;
        case TX_64X64:
            svt_dav1d_inv_txfm_add_dct_dct_64x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, 0);
            return;
        default:
            break;
        }
    }
    // Register-array staging for the sizes with a side of 4 (at most 4x16 coefficients).
    int16x4_t in[16];
    int16x4_t out[16];

    switch (txfm_param->tx_size) {
    case TX_32X32:
        if (tx_type == DCT_DCT) {
            pack_dct_dct(dqcoeff, dqcoeff_16, 32, eob);
        } else {
            pack_transpose(dqcoeff, dqcoeff_16, 32, 32);
        }
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        switch (tx_type) {
        case DCT_DCT:
            svt_dav1d_inv_txfm_add_dct_dct_32x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        default:
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
        // Non-DCT at large tx (only IDTX per ext-tx set) is unused in RTC; aom fallback compiled out.
#if MOBILE_BUILD
        // MOBILE (VOD/AVIF) can code IDTX here: dav1d identity kernel, as the x86 path does (normative inverse).
        if (tx_type == IDTX) {
            svt_dav1d_inv_txfm_add_identity_identity_32x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        }
#endif
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_32x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
    case TX_16X16:
        if (tx_type == DCT_DCT) {
            pack_dct_dct(dqcoeff, dqcoeff_16, 16, eob);
        } else {
            pack_transpose(dqcoeff, dqcoeff_16, 16, 16);
        }
        inv_txf_add_16x16_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_8X8:
        pack_transpose(dqcoeff, dqcoeff_16, 8, 8);
        inv_txf_add_8x8_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_4X8:
        pack_and_load_buffer_4x8(dqcoeff, in);
        transpose_s16_4x8(in, out);
        store_buffer_s16_4x8(out, dqcoeff_16);
        inv_txf_add_4x8_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_8X4:
        pack_and_load_buffer_8x4(dqcoeff, in);
        transpose_s16_8x4(in, out);
        store_buffer_s16_8x4(out, dqcoeff_16);
        inv_txf_add_8x4_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_8X16:
        pack_transpose(dqcoeff, dqcoeff_16, 8, 16);
        inv_txf_add_8x16_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_16X8:
        pack_transpose(dqcoeff, dqcoeff_16, 16, 8);
        inv_txf_add_16x8_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_16X32:
        pack_transpose(dqcoeff, dqcoeff_16, 16, 32);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        switch (tx_type) {
        case DCT_DCT:
            svt_dav1d_inv_txfm_add_dct_dct_16x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        default:
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
#if MOBILE_BUILD
        // MOBILE: IDTX via dav1d, see TX_32X32.
        if (tx_type == IDTX) {
            svt_dav1d_inv_txfm_add_identity_identity_16x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        }
#endif
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_16x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
    case TX_32X16:
        pack_transpose(dqcoeff, dqcoeff_16, 32, 16);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        switch (tx_type) {
        case DCT_DCT:
            svt_dav1d_inv_txfm_add_dct_dct_32x16_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        default:
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
#if MOBILE_BUILD
        // MOBILE: IDTX via dav1d, see TX_32X32.
        if (tx_type == IDTX) {
            svt_dav1d_inv_txfm_add_identity_identity_32x16_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        }
#endif
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_32x16_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
    case TX_64X64:
        if (tx_type == DCT_DCT) {
            pack_dct_dct(dqcoeff, dqcoeff_16, 32, eob);
        } else {
            pack_transpose(dqcoeff, dqcoeff_16, 32, 32);
        }
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        if (tx_type == DCT_DCT) {
            svt_dav1d_inv_txfm_add_dct_dct_64x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
        } else {
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_64x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
    case TX_32X64:
        pack_transpose(dqcoeff, dqcoeff_16, 32, 32);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        if (tx_type == DCT_DCT) {
            svt_dav1d_inv_txfm_add_dct_dct_32x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
        } else {
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_32x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
    case TX_64X32:
        pack_transpose(dqcoeff, dqcoeff_16, 32, 32);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        if (tx_type == DCT_DCT) {
            svt_dav1d_inv_txfm_add_dct_dct_64x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
        } else {
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_64x32_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
#if CONFIG_ENABLE_HV4
    case TX_16X64:
        pack_transpose(dqcoeff, dqcoeff_16, 16, 32);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        if (tx_type == DCT_DCT) {
            svt_dav1d_inv_txfm_add_dct_dct_16x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
        } else {
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_16x64_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
#endif // CONFIG_ENABLE_HV4
    case TX_64X16:
        pack_transpose(dqcoeff, dqcoeff_16, 32, 16);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        if (tx_type == DCT_DCT) {
            svt_dav1d_inv_txfm_add_dct_dct_64x16_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
        } else {
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_64x16_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
    case TX_4X4:
        pack_and_load_buffer_4x4(dqcoeff, in);
        transpose_s16_4x4(in, out);
        store_buffer_s16_4x4(out, dqcoeff_16);
#if CONFIG_ENABLE_LOSSLESS && MOBILE_BUILD
        if (txfm_param->lossless) {
            svt_dav1d_inv_txfm_add_wht_wht_4x4_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        }
#endif
        inv_txf_add_4x4_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
    case TX_16X4:
        pack_and_load_buffer_16x4(dqcoeff, in);
        transpose_s16_16x4(in, out);
        store_buffer_s16_16x4(out, dqcoeff_16);
        inv_txf_add_16x4_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
#if CONFIG_ENABLE_HV4
    case TX_4X16:
        pack_and_load_buffer_4x16(dqcoeff, in);
        transpose_s16_4x16(in, out);
        store_buffer_s16_4x16(out, dqcoeff_16);
        inv_txf_add_4x16_dav1d(dqcoeff_16, dst_w, stride_w, tx_type, eob);
        break;
#endif // CONFIG_ENABLE_HV4
    case TX_32X8:
        pack_transpose(dqcoeff, dqcoeff_16, 32, 8);
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
        switch (tx_type) {
        case DCT_DCT:
            svt_dav1d_inv_txfm_add_dct_dct_32x8_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        default:
            svt_av1_lowbd_inv_txfm2d_add_neon(
                dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
        }
#else
#if MOBILE_BUILD
        // MOBILE: IDTX via dav1d, see TX_32X32.
        if (tx_type == IDTX) {
            svt_dav1d_inv_txfm_add_identity_identity_32x8_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
            break;
        }
#endif
        assert(tx_type == DCT_DCT);
        svt_dav1d_inv_txfm_add_dct_dct_32x8_8bpc_neon(dst_w, stride_w, dqcoeff_16, eob);
#endif
        break;
#if CONFIG_ENABLE_NON_DCT_LARGE_TX
    default:
        svt_av1_lowbd_inv_txfm2d_add_neon(
            dqcoeff, dst_r, stride_r, dst_w, stride_w, tx_type, txfm_param->tx_size, txfm_param->eob);
#else
    default:
        // Only TX_8X32 reaches here, and it routes to the aom inverse (compiled out in RTC).
        assert(0);
#endif
    }
}

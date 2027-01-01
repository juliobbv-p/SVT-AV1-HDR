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

// Low-bit-depth (8-bit) forward transforms, int16 intermediates, all tx_types.
// Wholesale-adapted from libaom (av1/encoder/arm/av1_fwd_txfm2d_neon.c). This
// is the comprehensive int16 forward path; sizes are added incrementally and
// each is validated bit-exact vs svt_av1_transform_two_d_*_c (FwdTxfm2dAsmTest).

#include <arm_neon.h>
#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "inv_transforms.h"
#include "transforms.h"
#include "mem_neon.h"
#include "transpose_neon.h"

#define TXFM_COS_BIT_MAX 13
#define TXFM_COS_BIT_MIN 10
#define NEW_SQRT2_BITS 12
// 2^12 * sqrt(2)
#define NEW_SQRT2 5793
// Fractional part of NEW_SQRT2 in Q15 for a rounded doubling multiply.
#define SQRT2_FRAC_Q15 ((NEW_SQRT2 - (1 << NEW_SQRT2_BITS)) << (15 - NEW_SQRT2_BITS))

// cospi constants in Q2.13, indexed [cos_bit - 10] (libaom av1_cospi_arr_q13_data).
static const int16_t fwd_cospi_arr_q13[4][128] = {
    {
        5792, 5792, -5792, -5792, 7568, 3136, -7568, -3136, 8032, 1600, -8032, -1600, 6808, 4552, -6808, -4552,
        8152, 800,  -8152, -800,  7840, 2376, -7840, -2376, 7224, 3864, -7224, -3864, 6336, 5200, -6336, -5200,
        8184, 400,  -8184, -400,  8104, 1200, -8104, -1200, 7944, 1992, -7944, -1992, 7712, 2760, -7712, -2760,
        7408, 3504, -7408, -3504, 7024, 4208, -7024, -4208, 6576, 4880, -6576, -4880, 6072, 5504, -6072, -5504,
        8192, 200,  -8192, -200,  8168, 600,  -8168, -600,  8128, 1000, -8128, -1000, 8072, 1400, -8072, -1400,
        7992, 1792, -7992, -1792, 7896, 2184, -7896, -2184, 7776, 2568, -7776, -2568, 7640, 2952, -7640, -2952,
        7488, 3320, -7488, -3320, 7320, 3680, -7320, -3680, 7128, 4040, -7128, -4040, 6920, 4384, -6920, -4384,
        6696, 4720, -6696, -4720, 6456, 5040, -6456, -5040, 6200, 5352, -6200, -5352, 5936, 5648, -5936, -5648,
    },
    {
        5792, 5792, -5792, -5792, 7568, 3136, -7568, -3136, 8036, 1600, -8036, -1600, 6812, 4552, -6812, -4552,
        8152, 804,  -8152, -804,  7840, 2380, -7840, -2380, 7224, 3860, -7224, -3860, 6332, 5196, -6332, -5196,
        8184, 400,  -8184, -400,  8104, 1204, -8104, -1204, 7948, 1992, -7948, -1992, 7712, 2760, -7712, -2760,
        7404, 3504, -7404, -3504, 7028, 4212, -7028, -4212, 6580, 4880, -6580, -4880, 6068, 5500, -6068, -5500,
        8188, 200,  -8188, -200,  8168, 604,  -8168, -604,  8132, 1004, -8132, -1004, 8072, 1400, -8072, -1400,
        7992, 1796, -7992, -1796, 7896, 2184, -7896, -2184, 7780, 2568, -7780, -2568, 7644, 2948, -7644, -2948,
        7488, 3320, -7488, -3320, 7316, 3684, -7316, -3684, 7128, 4036, -7128, -4036, 6920, 4384, -6920, -4384,
        6696, 4716, -6696, -4716, 6460, 5040, -6460, -5040, 6204, 5352, -6204, -5352, 5932, 5648, -5932, -5648,
    },
    {
        5792, 5792, -5792, -5792, 7568, 3134, -7568, -3134, 8034, 1598, -8034, -1598, 6812, 4552, -6812, -4552,
        8152, 802,  -8152, -802,  7840, 2378, -7840, -2378, 7224, 3862, -7224, -3862, 6332, 5196, -6332, -5196,
        8182, 402,  -8182, -402,  8104, 1202, -8104, -1202, 7946, 1990, -7946, -1990, 7714, 2760, -7714, -2760,
        7406, 3502, -7406, -3502, 7026, 4212, -7026, -4212, 6580, 4880, -6580, -4880, 6070, 5502, -6070, -5502,
        8190, 202,  -8190, -202,  8170, 602,  -8170, -602,  8130, 1002, -8130, -1002, 8072, 1400, -8072, -1400,
        7992, 1794, -7992, -1794, 7896, 2184, -7896, -2184, 7778, 2570, -7778, -2570, 7644, 2948, -7644, -2948,
        7490, 3320, -7490, -3320, 7318, 3684, -7318, -3684, 7128, 4038, -7128, -4038, 6922, 4382, -6922, -4382,
        6698, 4718, -6698, -4718, 6458, 5040, -6458, -5040, 6204, 5350, -6204, -5350, 5934, 5648, -5934, -5648,
    },
    {
        5793, 5793, -5793, -5793, 7568, 3135, -7568, -3135, 8035, 1598, -8035, -1598, 6811, 4551, -6811, -4551,
        8153, 803,  -8153, -803,  7839, 2378, -7839, -2378, 7225, 3862, -7225, -3862, 6333, 5197, -6333, -5197,
        8182, 402,  -8182, -402,  8103, 1202, -8103, -1202, 7946, 1990, -7946, -1990, 7713, 2760, -7713, -2760,
        7405, 3503, -7405, -3503, 7027, 4212, -7027, -4212, 6580, 4880, -6580, -4880, 6070, 5501, -6070, -5501,
        8190, 201,  -8190, -201,  8170, 603,  -8170, -603,  8130, 1003, -8130, -1003, 8071, 1401, -8071, -1401,
        7993, 1795, -7993, -1795, 7895, 2185, -7895, -2185, 7779, 2570, -7779, -2570, 7643, 2948, -7643, -2948,
        7489, 3320, -7489, -3320, 7317, 3683, -7317, -3683, 7128, 4038, -7128, -4038, 6921, 4383, -6921, -4383,
        6698, 4717, -6698, -4717, 6458, 5040, -6458, -5040, 6203, 5351, -6203, -5351, 5933, 5649, -5933, -5649,
    }};

// sinpi constants in Q2.13, indexed [cos_bit - 10] (libaom av1_sinpi_arr_q13_data).
static const int16_t fwd_sinpi_arr_q13[4][4] = {
    {2640, 4968, 6688, 7608}, {2640, 4964, 6688, 7604}, {2642, 4964, 6688, 7606}, {2642, 4964, 6689, 7606}};

static AOM_FORCE_INLINE const int16_t* fwd_cospi_q13(int cos_bit) {
    return fwd_cospi_arr_q13[cos_bit - TXFM_COS_BIT_MIN];
}

static AOM_FORCE_INLINE const int16_t* fwd_sinpi_q13(int cos_bit) {
    return fwd_sinpi_arr_q13[cos_bit - TXFM_COS_BIT_MIN];
}

// ---------------------------------------------------------------------------
// Shared helpers (x4 lane width)
// ---------------------------------------------------------------------------

static AOM_FORCE_INLINE void load_buffer_s16_x4(const int16_t* in, const int stride, int16x4_t* const out,
                                                const int out_size) {
    for (int i = 0; i < out_size; ++i) {
        out[i] = vld1_s16(in);
        in += stride;
    }
}

static AOM_FORCE_INLINE void store_buffer_s16_x4(const int16x4_t* const in, int32_t* const out, const int stride,
                                                 const int out_size) {
    for (int i = 0; i < out_size; ++i) {
        vst1q_s32(out + i * stride, vmovl_s16(in[i]));
    }
}

static AOM_FORCE_INLINE void shift_left_2_s16_x4(const int16x4_t* in, int16x4_t* out, int size) {
    for (int i = 0; i < size; ++i) {
        out[i] = vshl_n_s16(in[i], 2);
    }
}

static AOM_FORCE_INLINE void flip_buf_4_neon(int16x4_t* in, int16x4_t* out, int size) {
    for (int i = 0; i < size; ++i) {
        out[size - i - 1] = in[i];
    }
}

static AOM_FORCE_INLINE void ud_adjust_input_and_stride(int ud_flip, const int16_t** input, uint32_t* stride,
                                                        int out_size) {
    if (ud_flip) {
        *input  = *input + (out_size - 1) * *stride;
        *stride = -*stride;
    }
}

static AOM_FORCE_INLINE int16x4_t round_shift_sqrt2_s16_s16_4x1_neon(int16x4_t a) {
    return vqrshrn_n_s32(vmull_n_s16(a, NEW_SQRT2), NEW_SQRT2_BITS);
}

static AOM_FORCE_INLINE void round_shift_sqrt2_s16_s16_4xn_neon(const int16x4_t* in, int16x4_t* out, int size) {
    for (int i = 0; i < size; ++i) {
        out[i] = round_shift_sqrt2_s16_s16_4x1_neon(in[i]);
    }
}

// ---------------------------------------------------------------------------
// 4x4 1D primitives
// ---------------------------------------------------------------------------

static AOM_FORCE_INLINE void fdct4x4_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    const int16_t*  cospi   = fwd_cospi_q13(cos_bit);
    const int16x4_t cospi16 = vld1_s16(&cospi[4 * 1]);

    int16x4_t in12a = vadd_s16(input[1], input[2]);
    int16x4_t in12s = vsub_s16(input[1], input[2]);
    int16x4_t in03a = vadd_s16(input[0], input[3]);
    int16x4_t in03s = vsub_s16(input[0], input[3]);

    // cospi32 single-product butterfly via vqrdmulh (1 op/output vs widening
    // mull+add+rshrn). Bit-exact: out = (in03a +/- in12a)*cospi32 >> 13, and
    // |in03a|+|in12a| <= ~4080 << 32767 so the int16 sum never saturates.
    const int16x4_t w32 = vdup_n_s16((int16_t)(cospi[4 * 0] * 4)); // Q13 -> Q15
    output[0]           = vqrdmulh_s16(vqadd_s16(in12a, in03a), w32);
    output[2]           = vqrdmulh_s16(vqsub_s16(in03a, in12a), w32);

    // cospi16 two-product butterfly (kept widening: distinct weights).
    int32x4_t u2 = vmull_lane_s16(in12s, cospi16, 1);
    u2           = vmlal_lane_s16(u2, in03s, cospi16, 0);
    int32x4_t u3 = vmull_lane_s16(in03s, cospi16, 1);
    u3           = vmlsl_lane_s16(u3, in12s, cospi16, 0);
    output[1]    = vrshrn_n_s32(u2, TXFM_COS_BIT_MAX);
    output[3]    = vrshrn_n_s32(u3, TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE void fadst4x4_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    int32x4_t       u[6], v[6];
    const int16x4_t sinpi = vld1_s16(fwd_sinpi_q13(cos_bit));
    const int16x4_t u01   = vqadd_s16(input[0], input[1]);

    v[5] = vmull_lane_s16(input[2], sinpi, 2);
    v[0] = vmull_lane_s16(input[1], sinpi, 1);
    v[0] = vmlal_lane_s16(v[0], input[0], sinpi, 0);
    v[1] = vmlal_lane_s16(v[5], input[3], sinpi, 3);
    v[2] = vmull_lane_s16(u01, sinpi, 2);
    v[3] = vmull_lane_s16(input[0], sinpi, 3);
    v[3] = vmlsl_lane_s16(v[3], input[1], sinpi, 0);
    v[4] = vmlsl_lane_s16(v[5], input[3], sinpi, 1);

    u[0] = vaddq_s32(v[0], v[1]);
    u[1] = vmlsl_lane_s16(v[2], input[3], sinpi, 2);
    u[2] = vsubq_s32(v[3], v[4]);
    u[3] = vsubq_s32(u[2], u[0]);
    u[3] = vmlaq_n_s32(u[3], v[5], 3);

    output[0] = vrshrn_n_s32(u[0], TXFM_COS_BIT_MAX);
    output[1] = vrshrn_n_s32(u[1], TXFM_COS_BIT_MAX);
    output[2] = vrshrn_n_s32(u[2], TXFM_COS_BIT_MAX);
    output[3] = vrshrn_n_s32(u[3], TXFM_COS_BIT_MAX);
}

static AOM_FORCE_INLINE void fidentity4x4_neon(const int16x4_t* const input, int16x4_t* const output,
                                               const int cos_bit) {
    (void)cos_bit;
    round_shift_sqrt2_s16_s16_4xn_neon(input, output, 4);
}

// Column wrappers: load 8-bit residual, shift left 2, run 1D.
#define TRANSFORM_COL_4(name)                                                                            \
    static void name##_col_neon(const int16_t* input, int16x4_t* output, uint32_t stride, int cos_bit) { \
        int16x4_t buf0[4];                                                                               \
        load_buffer_s16_x4(input, stride, buf0, 4);                                                      \
        shift_left_2_s16_x4(buf0, buf0, 4);                                                              \
        name##_neon(buf0, output, cos_bit);                                                              \
    }
TRANSFORM_COL_4(fdct4x4)
TRANSFORM_COL_4(fadst4x4)
TRANSFORM_COL_4(fidentity4x4)

// 4x4 forward, 8-bit residual, all tx_types. Mirrors libaom's lowbd 4x4 driver
// but appends a final transpose so the int32 output matches SVT's coefficient
// layout (SVT's 32-bit svt_av1_fwd_txfm2d_4x4_neon transposes before storing).
void svt_lbd_fwd_txfm2d_4x4_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 4);

    int16x4_t buf0[4], buf1[4], rbuf[4];

    // Column (vertical) transform: load + shift-left-2 + 1D.
    switch (tx_type) {
    case DCT_DCT:
    case DCT_ADST:
    case DCT_FLIPADST:
    case V_DCT:
        fdct4x4_col_neon(in, buf0, stride, 13);
        break;
    case ADST_DCT:
    case ADST_ADST:
    case FLIPADST_DCT:
    case FLIPADST_FLIPADST:
    case ADST_FLIPADST:
    case FLIPADST_ADST:
    case V_ADST:
    case V_FLIPADST:
        fadst4x4_col_neon(in, buf0, stride, 13);
        break;
    default:
        fidentity4x4_col_neon(in, buf0, stride, 13);
        break; // IDTX, H_DCT, H_ADST, H_FLIPADST
    }

    transpose_arrays_s16_4x4(buf0, buf1);
    if (lr_flip) {
        flip_buf_4_neon(buf1, buf0, 4);
    }
    const int16x4_t* rin = lr_flip ? buf0 : buf1;

    // Row (horizontal) transform.
    switch (tx_type) {
    case DCT_DCT:
    case ADST_DCT:
    case FLIPADST_DCT:
    case H_DCT:
        fdct4x4_neon(rin, rbuf, 13);
        break;
    case DCT_ADST:
    case ADST_ADST:
    case DCT_FLIPADST:
    case FLIPADST_FLIPADST:
    case ADST_FLIPADST:
    case FLIPADST_ADST:
    case H_ADST:
    case H_FLIPADST:
        fadst4x4_neon(rin, rbuf, 13);
        break;
    default:
        fidentity4x4_neon(rin, rbuf, 13);
        break; // IDTX, V_DCT, V_ADST, V_FLIPADST
    }

    transpose_arrays_s16_4x4(rbuf, buf1);
    store_buffer_s16_x4(buf1, output, 4, 4);
}

// ---------------------------------------------------------------------------
// Shared x8 helpers + butterflies (used by 8x8 and larger)
// ---------------------------------------------------------------------------

static AOM_FORCE_INLINE void load_buffer_s16_x8(const int16_t* in, int stride, int16x8_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vld1q_s16(in + i * stride);
    }
}

static AOM_FORCE_INLINE void store_buffer_s16_x8(const int16x8_t* in, int32_t* out, int stride, int n) {
    for (int i = 0; i < n; ++i) {
        vst1q_s32(out + i * stride + 0, vmovl_s16(vget_low_s16(in[i])));
        vst1q_s32(out + i * stride + 4, vmovl_s16(vget_high_s16(in[i])));
    }
}

static AOM_FORCE_INLINE void shift_left_2_s16_x8(const int16x8_t* in, int16x8_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vshlq_n_s16(in[i], 2);
    }
}

static AOM_FORCE_INLINE void shift_left_1_s16_x8(const int16x8_t* in, int16x8_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vaddq_s16(in[i], in[i]);
    }
}

static AOM_FORCE_INLINE void shift_right_1_round_s16_x8(const int16x8_t* in, int16x8_t* out, int n) {
    const int16x8_t zero = vdupq_n_s16(0);
    for (int i = 0; i < n; ++i) {
        out[i] = vrhaddq_s16(in[i], zero);
    }
}

static AOM_FORCE_INLINE void flip_buf_8_neon(const int16x8_t* in, int16x8_t* out, int size) {
    for (int i = 0; i < size; ++i) {
        out[size - i - 1] = in[i];
    }
}

// out0 = in0*w[l0] + in1*w[l1]; out1 = in0*w[l2] + in1*w[l3], rounded >> 13.
#define butterfly_s16_s32_x8_neon(wvec, l0, l1, l2, l3, in0, in1, out0, out1)    \
    do {                                                                         \
        int32x4_t u0 = vmull_lane_s16(vget_low_s16(in0), wvec, l0);              \
        u0           = vmlal_lane_s16(u0, vget_low_s16(in1), wvec, l1);          \
        int32x4_t u1 = vmull_lane_s16(vget_high_s16(in0), wvec, l0);             \
        u1           = vmlal_lane_s16(u1, vget_high_s16(in1), wvec, l1);         \
        int32x4_t v0 = vmull_lane_s16(vget_low_s16(in0), wvec, l2);              \
        v0           = vmlal_lane_s16(v0, vget_low_s16(in1), wvec, l3);          \
        int32x4_t v1 = vmull_lane_s16(vget_high_s16(in0), wvec, l2);             \
        v1           = vmlal_lane_s16(v1, vget_high_s16(in1), wvec, l3);         \
        *(out0)      = vcombine_s16(vrshrn_n_s32(u0, 13), vrshrn_n_s32(u1, 13)); \
        *(out1)      = vcombine_s16(vrshrn_n_s32(v0, 13), vrshrn_n_s32(v1, 13)); \
    } while (0)

// The 64-point DCT requires a single rounding even with CONFIG_ENABLE_FAST_LBD_TXFM.
#define DEFINE_ROTATION_X8(pattern, l0, l1, l2, l3)                                                           \
    static AOM_FORCE_INLINE void btf_##pattern##_x8(                                                          \
        bool fast, const int16x4_t w, const int16x8_t a, const int16x8_t b, int16x8_t* p, int16x8_t* q) {     \
        if (fast) {                                                                                           \
            const int16x4_t w15 = vshl_n_s16(w, 2);                                                           \
            *p                  = vqaddq_s16(vqrdmulhq_lane_s16(a, w15, l0), vqrdmulhq_lane_s16(b, w15, l1)); \
            *q                  = vqaddq_s16(vqrdmulhq_lane_s16(a, w15, l2), vqrdmulhq_lane_s16(b, w15, l3)); \
        } else {                                                                                              \
            butterfly_s16_s32_x8_neon(w, l0, l1, l2, l3, a, b, p, q);                                         \
        }                                                                                                     \
    }

DEFINE_ROTATION_X8(0112, 0, 1, 1, 2)
DEFINE_ROTATION_X8(0332, 0, 3, 3, 2)
DEFINE_ROTATION_X8(1003, 1, 0, 0, 3)
DEFINE_ROTATION_X8(1223, 1, 2, 2, 3)
#undef DEFINE_ROTATION_X8

// cospi32 single-product butterflies via vqrdmulh (bit-exact when |in0|+|in1|
// <= 32767). w must be cospi32_q13 << 2 (i.e. Q15). Two output patterns:
//   0112: out0 = (in0+in1)*w,  out1 = (in0-in1)*w
//   0332: out0 = (in0-in1)*w,  out1 = -(in0+in1)*w
static AOM_FORCE_INLINE void btf_cospi32_0112_x8(const int16x8_t w, const int16x8_t in0, const int16x8_t in1,
                                                 int16x8_t* out0, int16x8_t* out1) {
    *out0 = vqrdmulhq_s16(vqaddq_s16(in0, in1), w);
    *out1 = vqrdmulhq_s16(vqsubq_s16(in0, in1), w);
}

static AOM_FORCE_INLINE void btf_cospi32_0332_x8(const int16x8_t w, const int16x8_t in0, const int16x8_t in1,
                                                 int16x8_t* out0, int16x8_t* out1) {
    *out0 = vqrdmulhq_s16(vqsubq_s16(in0, in1), w);
    *out1 = vqrdmulhq_s16(vqaddq_s16(in0, in1), vnegq_s16(w));
}

static AOM_FORCE_INLINE void butterfly_dct_pre_s16_x8(const int16x8_t* input, int16x8_t* output, int n) {
    for (int i = 0; i < n / 2; ++i) {
        output[i] = vqaddq_s16(input[i], input[n - i - 1]);
    }
    for (int i = 0; i < n / 2; ++i) {
        output[n / 2 + i] = vqsubq_s16(input[n / 2 - i - 1], input[n / 2 + i]);
    }
}

static AOM_FORCE_INLINE void butterfly_dct_post_s16_x8(const int16x8_t* in0, const int16x8_t* in1, int16x8_t* output,
                                                       int n) {
    for (int i = 0; i < n / 4; ++i) {
        output[i] = vqaddq_s16(in0[i], in1[n / 2 - i - 1]);
    }
    for (int i = 0; i < n / 4; ++i) {
        output[n / 4 + i] = vqsubq_s16(in0[n / 4 - i - 1], in1[n / 4 + i]);
    }
    for (int i = 0; i < n / 4; ++i) {
        output[n / 2 + i] = vqsubq_s16(in0[n - i - 1], in1[n / 2 + i]);
    }
    for (int i = 0; i < n / 4; ++i) {
        output[(3 * n) / 4 + i] = vqaddq_s16(in0[(3 * n) / 4 + i], in1[(3 * n) / 4 - i - 1]);
    }
}

// ---------------------------------------------------------------------------
// 8x8 1D primitives (cospi32 butterflies use vqrdmulh)
// ---------------------------------------------------------------------------

// Use dc_wide when the sum or difference of the eight DC inputs can exceed int16_t.
static AOM_FORCE_INLINE void fdct8x8_impl_neon(const int16x8_t* input, int16x8_t* output, int cos_bit, int dc_wide) {
    const bool      fast       = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t*  cospi      = fwd_cospi_q13(cos_bit);
    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x4_t cospi32    = vget_low_s16(cospi32_16);
    const int16x4_t cospi16    = vget_high_s16(cospi32_16);
    const int16x4_t cospi8     = vget_low_s16(cospi8_24);
    const int16x4_t cospi24    = vget_high_s16(cospi8_24);
    const int16x8_t w32        = vdupq_n_s16((int16_t)(cospi[4 * 0] * 4));

    int16x8_t x1[8];
    butterfly_dct_pre_s16_x8(input, x1, 8);
    int16x8_t x2[8];
    butterfly_dct_pre_s16_x8(x1, x2, 4);
    btf_cospi32_0112_x8(w32, x1[6], x1[5], &x2[6], &x2[5]);

    int16x8_t x3[8];
    if (dc_wide) {
        butterfly_s16_s32_x8_neon(cospi32, 0, 1, 1, 2, x2[0], x2[1], &output[0], &output[4]);
    } else {
        btf_cospi32_0112_x8(w32, x2[0], x2[1], &output[0], &output[4]);
    }
    btf_0112_x8(fast, cospi16, x2[3], x2[2], &output[2], &output[6]);
    butterfly_dct_post_s16_x8(x1 + 4, x2 + 4, x3 + 4, 4);

    btf_0112_x8(fast, cospi8, x3[7], x3[4], &output[1], &output[7]);
    btf_1003_x8(fast, cospi24, x3[6], x3[5], &output[5], &output[3]);
}

static AOM_FORCE_INLINE void fdct8x8_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    fdct8x8_impl_neon(input, output, cos_bit, 0);
}

static AOM_FORCE_INLINE void fadst8x8_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    const bool      fast       = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t*  cospi      = fwd_cospi_q13(cos_bit);
    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi4_12  = vld1q_s16(&cospi[4 * 4]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
    const int16x4_t cospi16    = vget_high_s16(cospi32_16);
    const int16x4_t cospi4     = vget_low_s16(cospi4_12);
    const int16x4_t cospi12    = vget_high_s16(cospi4_12);
    const int16x4_t cospi20    = vget_low_s16(cospi20_28);
    const int16x4_t cospi28    = vget_high_s16(cospi20_28);
    const int16x8_t w32        = vdupq_n_s16((int16_t)(cospi[4 * 0] * 4));

    int16x8_t x2[8];
    btf_cospi32_0332_x8(w32, input[4], input[3], &x2[2], &x2[3]);
    btf_cospi32_0112_x8(w32, input[2], input[5], &x2[7], &x2[6]);

    int16x8_t x3[8];
    x3[0] = vqaddq_s16(input[0], x2[2]);
    x3[1] = vqsubq_s16(x2[3], input[7]);
    x3[2] = vqsubq_s16(input[0], x2[2]);
    x3[3] = vqaddq_s16(input[7], x2[3]);
    x3[4] = vqsubq_s16(x2[6], input[1]);
    x3[5] = vqaddq_s16(input[6], x2[7]);
    x3[6] = vqaddq_s16(input[1], x2[6]);
    x3[7] = vqsubq_s16(input[6], x2[7]);

    btf_0112_x8(fast, cospi16, x3[4], x3[5], &x3[4], &x3[5]);
    btf_0112_x8(fast, cospi16, x3[7], x3[6], &x3[6], &x3[7]);

    int16x8_t x5[8];
    x5[0] = vqaddq_s16(x3[0], x3[4]);
    x5[1] = vqaddq_s16(x3[1], x3[5]);
    x5[2] = vqaddq_s16(x3[2], x3[6]);
    x5[3] = vqsubq_s16(x3[7], x3[3]);
    x5[4] = vqsubq_s16(x3[0], x3[4]);
    x5[5] = vqsubq_s16(x3[1], x3[5]);
    x5[6] = vqsubq_s16(x3[2], x3[6]);
    x5[7] = vqaddq_s16(x3[3], x3[7]);

    btf_0112_x8(fast, cospi4, x5[0], x5[1], &output[7], &output[0]);
    btf_0112_x8(fast, cospi20, x5[2], x5[3], &output[5], &output[2]);
    btf_1003_x8(fast, cospi28, x5[4], x5[5], &output[3], &output[4]);
    btf_0112_x8(fast, cospi12, x5[6], x5[7], &output[6], &output[1]);
}

static AOM_FORCE_INLINE void fidentity8x8_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    (void)cos_bit;
    shift_left_1_s16_x8(input, output, 8);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

static AOM_FORCE_INLINE void shift_right_2_round_s16_x8(const int16x8_t* in, int16x8_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vrshrq_n_s16(in[i], 2);
    }
}

static AOM_FORCE_INLINE int16x8_t round_shift_2sqrt2_x8(int16x8_t a) {
    // The fractional term has the same sign as a, so doubling a can saturate safely.
    return vqaddq_s16(vqaddq_s16(a, a), vqrdmulhq_n_s16(a, 2 * SQRT2_FRAC_Q15));
}

static AOM_FORCE_INLINE void fdct16x16_neon(const int16x8_t* input, int16x8_t* output, int cos_bit, bool fast,
                                            bool dc_wide) {
    const int16_t*  cospi      = fwd_cospi_q13(cos_bit);
    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x8_t cospi4_12  = vld1q_s16(&cospi[4 * 4]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
    const int16x4_t cospi32    = vget_low_s16(cospi32_16);
    const int16x4_t cospi16    = vget_high_s16(cospi32_16);
    const int16x4_t cospi8     = vget_low_s16(cospi8_24);
    const int16x4_t cospi24    = vget_high_s16(cospi8_24);
    const int16x4_t cospi4     = vget_low_s16(cospi4_12);
    const int16x4_t cospi12    = vget_high_s16(cospi4_12);
    const int16x4_t cospi20    = vget_low_s16(cospi20_28);
    const int16x4_t cospi28    = vget_high_s16(cospi20_28);
    const int16x8_t w32        = vdupq_n_s16((int16_t)(cospi[4 * 0] * 4));

    int16x8_t x1[16];
    butterfly_dct_pre_s16_x8(input, x1, 16);
    int16x8_t x2[16];
    butterfly_dct_pre_s16_x8(x1, x2, 8);
    btf_cospi32_0112_x8(w32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_cospi32_0112_x8(w32, x1[12], x1[11], &x2[12], &x2[11]);

    int16x8_t x3[16];
    butterfly_dct_pre_s16_x8(x2, x3, 4);
    btf_cospi32_0112_x8(w32, x2[6], x2[5], &x3[6], &x3[5]);
    butterfly_dct_post_s16_x8(x1 + 8, x2 + 8, x3 + 8, 8);

    int16x8_t x4[16];
    // The row pre-add may require 17 bits.
    if (dc_wide || fast) {
        btf_0112_x8(fast, cospi32, x3[0], x3[1], &output[0], &output[8]);
    } else {
        btf_cospi32_0112_x8(w32, x3[0], x3[1], &output[0], &output[8]);
    }
    btf_0112_x8(fast, cospi16, x3[3], x3[2], &output[4], &output[12]);
    butterfly_dct_post_s16_x8(x2 + 4, x3 + 4, x4 + 4, 4);
    btf_0112_x8(fast, cospi16, x3[14], x3[9], &x4[14], &x4[9]);
    btf_1223_x8(fast, cospi16, x3[13], x3[10], &x4[13], &x4[10]);

    int16x8_t x5[16];
    btf_0112_x8(fast, cospi8, x4[7], x4[4], &output[2], &output[14]);
    btf_1003_x8(fast, cospi24, x4[6], x4[5], &output[10], &output[6]);
    butterfly_dct_post_s16_x8(x3 + 8, x4 + 8, x5 + 8, 4);
    butterfly_dct_post_s16_x8(x3 + 12, x4 + 12, x5 + 12, 4);

    btf_0112_x8(fast, cospi4, x5[15], x5[8], &output[1], &output[15]);
    btf_1003_x8(fast, cospi28, x5[14], x5[9], &output[9], &output[7]);
    btf_0112_x8(fast, cospi20, x5[13], x5[10], &output[5], &output[11]);
    btf_1003_x8(fast, cospi12, x5[12], x5[11], &output[13], &output[3]);
}

static AOM_FORCE_INLINE void fadst16x16_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    const bool      fast       = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t*  cospi      = fwd_cospi_q13(cos_bit);
    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x8_t cospi2_6   = vld1q_s16(&cospi[4 * 8]);
    const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
    const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
    const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
    const int16x4_t cospi16    = vget_high_s16(cospi32_16);
    const int16x4_t cospi8     = vget_low_s16(cospi8_24);
    const int16x4_t cospi24    = vget_high_s16(cospi8_24);
    const int16x4_t cospi2     = vget_low_s16(cospi2_6);
    const int16x4_t cospi6     = vget_high_s16(cospi2_6);
    const int16x4_t cospi10    = vget_low_s16(cospi10_14);
    const int16x4_t cospi14    = vget_high_s16(cospi10_14);
    const int16x4_t cospi18    = vget_low_s16(cospi18_22);
    const int16x4_t cospi22    = vget_high_s16(cospi18_22);
    const int16x4_t cospi26    = vget_low_s16(cospi26_30);
    const int16x4_t cospi30    = vget_high_s16(cospi26_30);
    const int16x8_t w32        = vdupq_n_s16((int16_t)(cospi[4 * 0] * 4));

    // stage 2: cospi32 single-product butterflies (safe: operate on raw coeffs).
    int16x8_t x2[8];
    btf_cospi32_0332_x8(w32, input[8], input[7], &x2[0], &x2[1]);
    btf_cospi32_0112_x8(w32, input[4], input[11], &x2[3], &x2[2]);
    btf_cospi32_0112_x8(w32, input[6], input[9], &x2[5], &x2[4]);
    btf_cospi32_0332_x8(w32, input[10], input[5], &x2[6], &x2[7]);

    int16x8_t x3[16];
    x3[0]  = vqaddq_s16(input[0], x2[0]);
    x3[1]  = vqsubq_s16(x2[1], input[15]);
    x3[2]  = vqsubq_s16(input[0], x2[0]);
    x3[3]  = vqaddq_s16(input[15], x2[1]);
    x3[4]  = vqsubq_s16(x2[2], input[3]);
    x3[5]  = vqaddq_s16(input[12], x2[3]);
    x3[6]  = vqaddq_s16(input[3], x2[2]);
    x3[7]  = vqsubq_s16(input[12], x2[3]);
    x3[8]  = vqsubq_s16(x2[4], input[1]);
    x3[9]  = vqaddq_s16(input[14], x2[5]);
    x3[10] = vqaddq_s16(input[1], x2[4]);
    x3[11] = vqsubq_s16(input[14], x2[5]);
    x3[12] = vqaddq_s16(input[2], x2[6]);
    x3[13] = vqsubq_s16(x2[7], input[13]);
    x3[14] = vqsubq_s16(input[2], x2[6]);
    x3[15] = vqaddq_s16(input[13], x2[7]);

    // stage 4: cospi16 two-product (widening).
    btf_0112_x8(fast, cospi16, x3[4], x3[5], &x3[4], &x3[5]);
    btf_0112_x8(fast, cospi16, x3[7], x3[6], &x3[6], &x3[7]);
    btf_0112_x8(fast, cospi16, x3[12], x3[13], &x3[12], &x3[13]);
    btf_0332_x8(fast, cospi16, x3[14], x3[15], &x3[15], &x3[14]);

    int16x8_t x5[16];
    x5[0]  = vqaddq_s16(x3[0], x3[4]);
    x5[1]  = vqaddq_s16(x3[1], x3[5]);
    x5[2]  = vqaddq_s16(x3[2], x3[6]);
    x5[3]  = vqsubq_s16(x3[7], x3[3]);
    x5[4]  = vqsubq_s16(x3[0], x3[4]);
    x5[5]  = vqsubq_s16(x3[1], x3[5]);
    x5[6]  = vqsubq_s16(x3[2], x3[6]);
    x5[7]  = vqaddq_s16(x3[3], x3[7]);
    x5[8]  = vqaddq_s16(x3[8], x3[12]);
    x5[9]  = vqaddq_s16(x3[9], x3[13]);
    x5[10] = vqsubq_s16(x3[14], x3[10]);
    x5[11] = vqaddq_s16(x3[11], x3[15]);
    x5[12] = vqsubq_s16(x3[8], x3[12]);
    x5[13] = vqsubq_s16(x3[9], x3[13]);
    x5[14] = vqaddq_s16(x3[10], x3[14]);
    x5[15] = vqsubq_s16(x3[11], x3[15]);

    // stage 6: cospi8/24 two-product (widening).
    btf_0112_x8(fast, cospi8, x5[8], x5[9], &x5[8], &x5[9]);
    btf_1003_x8(fast, cospi24, x5[10], x5[11], &x5[10], &x5[11]);
    btf_1003_x8(fast, cospi8, x5[13], x5[12], &x5[13], &x5[12]);
    btf_1003_x8(fast, cospi24, x5[15], x5[14], &x5[14], &x5[15]);

    int16x8_t x7[16];
    x7[0]  = vqaddq_s16(x5[0], x5[8]);
    x7[1]  = vqaddq_s16(x5[1], x5[9]);
    x7[2]  = vqaddq_s16(x5[2], x5[10]);
    x7[3]  = vqaddq_s16(x5[3], x5[11]);
    x7[4]  = vqaddq_s16(x5[4], x5[12]);
    x7[5]  = vqaddq_s16(x5[5], x5[13]);
    x7[6]  = vqaddq_s16(x5[6], x5[14]);
    x7[7]  = vqsubq_s16(x5[15], x5[7]);
    x7[8]  = vqsubq_s16(x5[0], x5[8]);
    x7[9]  = vqsubq_s16(x5[1], x5[9]);
    x7[10] = vqsubq_s16(x5[2], x5[10]);
    x7[11] = vqsubq_s16(x5[3], x5[11]);
    x7[12] = vqsubq_s16(x5[4], x5[12]);
    x7[13] = vqsubq_s16(x5[5], x5[13]);
    x7[14] = vqsubq_s16(x5[6], x5[14]);
    x7[15] = vqaddq_s16(x5[7], x5[15]);

    // stage 8: cospi2/6/10/14/18/22/26/30 two-product (widening).
    btf_0112_x8(fast, cospi2, x7[0], x7[1], &output[15], &output[0]);
    btf_0112_x8(fast, cospi10, x7[2], x7[3], &output[13], &output[2]);
    btf_0112_x8(fast, cospi18, x7[4], x7[5], &output[11], &output[4]);
    btf_0112_x8(fast, cospi26, x7[6], x7[7], &output[9], &output[6]);
    btf_1003_x8(fast, cospi30, x7[8], x7[9], &output[7], &output[8]);
    btf_1003_x8(fast, cospi22, x7[10], x7[11], &output[5], &output[10]);
    btf_1003_x8(fast, cospi14, x7[12], x7[13], &output[3], &output[12]);
    btf_0112_x8(fast, cospi6, x7[14], x7[15], &output[14], &output[1]);
}

static AOM_FORCE_INLINE void fidentity16x16_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    (void)cos_bit;
    for (int i = 0; i < 16; ++i) {
        output[i] = round_shift_2sqrt2_x8(input[i]);
    }
}

// TPL uses 8-bit input. Sixteen shifted residuals of at most 1020 fit in int16_t.
// The partial transform requires a single rounding even in fast transform builds.
static AOM_FORCE_INLINE void tpl_dct16_col8(const uint8_t* src, uint32_t src_stride, const uint8_t* pred,
                                            uint32_t pred_stride, int16x8_t* col, bool partial) {
    int16x8_t in[16];
    for (int r = 0; r < 16; ++r) {
        const uint8x8_t s = vld1_u8(src + r * src_stride);
        const uint8x8_t p = vld1_u8(pred + r * pred_stride);
        in[r]             = vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(s, p)), 2);
    }
    fdct16x16_neon(in, col, 13, CONFIG_ENABLE_FAST_LBD_TXFM && !partial, false);
    shift_right_2_round_s16_x8(col, col, partial ? 4 : 16);
}

// Defer the transpose until TPL picks the best SATD.
uint32_t svt_aom_tpl_dct16_satd_neon(const uint8_t* src, uint32_t src_stride, const uint8_t* pred, uint32_t pred_stride,
                                     int16_t* rows) {
    int16x8_t columns[32];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int i = 0; i < 16; i += 8) {
        int16x8_t col[16];
        tpl_dct16_col8(src + i, src_stride, pred + i, pred_stride, col, false);
        transpose_arrays_s16_8x8(col, columns + i);
        transpose_arrays_s16_8x8(col + 8, columns + 16 + i);
    }

    uint32x4_t sum0 = vdupq_n_u32(0), sum1 = vdupq_n_u32(0);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int i = 0; i < 32; i += 16) {
        int16x8_t out[16];
        fdct16x16_neon(columns + i, out, 12, CONFIG_ENABLE_FAST_LBD_TXFM, true);
        for (int r = 0; r < 16; r += 4) {
            for (int j = 0; j < 4; ++j) {
                vst1q_s16(rows + (i + r + j) * 8, out[r + j]);
            }
            // Row magnitudes are at most 32637. Sum pairs as unsigned values before widening.
            const int16x8_t a = vabaq_s16(vabsq_s16(out[r]), out[r + 1], vdupq_n_s16(0));
            const int16x8_t b = vabaq_s16(vabsq_s16(out[r + 2]), out[r + 3], vdupq_n_s16(0));
            sum0              = vpadalq_u16(sum0, vreinterpretq_u16_s16(a));
            sum1              = vpadalq_u16(sum1, vreinterpretq_u16_s16(b));
        }
    }
    return vaddvq_u32(vaddq_u32(sum0, sum1));
}

void svt_aom_tpl_dct16_coeffs_neon(const int16_t* rows, int32_t* coeff) {
    for (int i = 0; i < 2; i++) {
        int16x8_t rowout[16], ta[8], tb[8];
        for (int r = 0; r < 16; r++) {
            rowout[r] = vld1q_s16(rows + (16 * i + r) * 8);
        }
        transpose_arrays_s16_8x8(rowout + 0, ta);
        transpose_arrays_s16_8x8(rowout + 8, tb);
        for (int r = 0; r < 8; r++) {
            int32_t* o = coeff + (8 * i + r) * 16;
            vst1q_s32(o + 0, vmovl_s16(vget_low_s16(ta[r])));
            vst1q_s32(o + 4, vmovl_s16(vget_high_s16(ta[r])));
            vst1q_s32(o + 8, vmovl_s16(vget_low_s16(tb[r])));
            vst1q_s32(o + 12, vmovl_s16(vget_high_s16(tb[r])));
        }
    }
}

// ---------------------------------------------------------------------------
// 32x32 1D primitives + driver (DCT/IDTX only; no ADST at size >= 32)
// ---------------------------------------------------------------------------

static AOM_FORCE_INLINE void shift_right_4_round_s16_x8(const int16x8_t* in, int16x8_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vrshrq_n_s16(in[i], 4);
    }
}

static AOM_FORCE_INLINE void fdct32_neon(const int16x8_t* input, int16x8_t* output, int cos_bit, bool fast) {
    const int16_t*  cospi      = fwd_cospi_q13(cos_bit);
    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x8_t cospi2_6   = vld1q_s16(&cospi[4 * 8]);
    const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
    const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
    const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);
    const int16x4_t cospi16    = vget_high_s16(cospi32_16);
    const int16x4_t cospi8     = vget_low_s16(cospi8_24);
    const int16x4_t cospi24    = vget_high_s16(cospi8_24);
    const int16x4_t cospi2     = vget_low_s16(cospi2_6);
    const int16x4_t cospi6     = vget_high_s16(cospi2_6);
    const int16x4_t cospi10    = vget_low_s16(cospi10_14);
    const int16x4_t cospi14    = vget_high_s16(cospi10_14);
    const int16x4_t cospi18    = vget_low_s16(cospi18_22);
    const int16x4_t cospi22    = vget_high_s16(cospi18_22);
    const int16x4_t cospi26    = vget_low_s16(cospi26_30);
    const int16x4_t cospi30    = vget_high_s16(cospi26_30);
    const int16x8_t w32        = vdupq_n_s16((int16_t)(cospi[4 * 0] * 4));

    // Reuse the shorter DCT for the even half. The row DC butterfly needs a 17-bit sum.
    int16x8_t split[32], even[16];
    butterfly_dct_pre_s16_x8(input, split, 32);
    const int16x8_t* diff = split + 16;
    int16x8_t        x2[16];
    btf_cospi32_0112_x8(w32, diff[11], diff[4], &x2[11], &x2[4]);
    btf_cospi32_0112_x8(w32, diff[10], diff[5], &x2[10], &x2[5]);
    btf_cospi32_0112_x8(w32, diff[9], diff[6], &x2[9], &x2[6]);
    btf_cospi32_0112_x8(w32, diff[8], diff[7], &x2[8], &x2[7]);
    int16x8_t x3[16];
    butterfly_dct_post_s16_x8(diff, x2, x3, 16);
    int16x8_t x4[16];
    btf_0112_x8(fast, cospi16, x3[13], x3[2], &x4[13], &x4[2]);
    btf_0112_x8(fast, cospi16, x3[12], x3[3], &x4[12], &x4[3]);
    btf_1223_x8(fast, cospi16, x3[11], x3[4], &x4[11], &x4[4]);
    btf_1223_x8(fast, cospi16, x3[10], x3[5], &x4[10], &x4[5]);
    int16x8_t x5[16];
    butterfly_dct_post_s16_x8(x3, x4, x5, 8);
    butterfly_dct_post_s16_x8(x3 + 8, x4 + 8, x5 + 8, 8);
    int16x8_t x6[16];
    btf_0112_x8(fast, cospi8, x5[14], x5[1], &x6[14], &x6[1]);
    btf_1223_x8(fast, cospi8, x5[13], x5[2], &x6[13], &x6[2]);
    btf_1003_x8(fast, cospi24, x5[10], x5[5], &x6[10], &x6[5]);
    btf_0332_x8(fast, cospi24, x5[9], x5[6], &x6[9], &x6[6]);
    int16x8_t x7[16];
    butterfly_dct_post_s16_x8(x5, x6, x7, 4);
    butterfly_dct_post_s16_x8(x5 + 4, x6 + 4, x7 + 4, 4);
    butterfly_dct_post_s16_x8(x5 + 8, x6 + 8, x7 + 8, 4);
    butterfly_dct_post_s16_x8(x5 + 12, x6 + 12, x7 + 12, 4);
    btf_0112_x8(fast, cospi2, x7[15], x7[0], &output[1], &output[31]);
    btf_1003_x8(fast, cospi30, x7[14], x7[1], &output[17], &output[15]);
    btf_0112_x8(fast, cospi18, x7[13], x7[2], &output[9], &output[23]);
    btf_1003_x8(fast, cospi14, x7[12], x7[3], &output[25], &output[7]);
    btf_0112_x8(fast, cospi10, x7[11], x7[4], &output[5], &output[27]);
    btf_1003_x8(fast, cospi22, x7[10], x7[5], &output[21], &output[11]);
    btf_0112_x8(fast, cospi26, x7[9], x7[6], &output[13], &output[19]);
    btf_1003_x8(fast, cospi6, x7[8], x7[7], &output[29], &output[3]);

    fdct16x16_neon(split, even, cos_bit, fast, /*dc_wide=*/true);
    for (int i = 0; i < 16; i++) {
        output[2 * i] = even[i];
    }
}

static AOM_FORCE_INLINE void fdct32x32_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    fdct32_neon(input, output, cos_bit, CONFIG_ENABLE_FAST_LBD_TXFM);
}

static AOM_FORCE_INLINE void fidentity32x32_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    (void)cos_bit;
    shift_left_2_s16_x8(input, output, 32);
}

#define TRANSFORM_COL_32(name)                                                                           \
    static void name##_col_neon(const int16_t* input, int16x8_t* output, uint32_t stride, int cos_bit) { \
        int16x8_t buf0[32];                                                                              \
        load_buffer_s16_x8(input, stride, buf0, 32);                                                     \
        shift_left_2_s16_x8(buf0, buf0, 32);                                                             \
        name##_neon(buf0, output, cos_bit);                                                              \
    }
TRANSFORM_COL_32(fdct32x32)
TRANSFORM_COL_32(fidentity32x32)

// 32x32 forward, 8-bit residual. DCT_DCT/IDTX/V_DCT/H_DCT only. cos_bit 12 both
// passes; shift_left_2 in, shift_right_4 between. Final transpose -> SVT layout.
void svt_lbd_fwd_txfm2d_32x32_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int16x8_t buf0[32], buf1[128];
    for (int i = 0; i < 4; i++) {
        switch (tx_type) {
        case DCT_DCT:
        case V_DCT:
            fdct32x32_col_neon(input + 8 * i, buf0, stride, 12);
            break;
        default:
            fidentity32x32_col_neon(input + 8 * i, buf0, stride, 12);
            break;
        }
        shift_right_4_round_s16_x8(buf0, buf0, 32);
        for (int j = 0; j < 4; j++) {
            transpose_arrays_s16_8x8(buf0 + j * 8, buf1 + j * 32 + 8 * i);
        }
    }

    for (int i = 0; i < 4; i++) {
        const int16x8_t* row_in = buf1 + 32 * i;
        int16x8_t        rowout[32];
        switch (tx_type) {
        case DCT_DCT:
        case H_DCT:
            fdct32x32_neon(row_in, rowout, 12);
            break;
        default:
            fidentity32x32_neon(row_in, rowout, 12);
            break;
        }

        for (int j = 0; j < 4; j++) {
            int16x8_t t[8];
            transpose_arrays_s16_8x8(rowout + j * 8, t);
            store_buffer_s16_x8(t, output + 256 * i + j * 8, 32, 8);
        }
    }
}

// ---------------------------------------------------------------------------
// Rectangular sizes (reuse the 1D kernels + sqrt2 rect scaling)
// ---------------------------------------------------------------------------

static AOM_FORCE_INLINE int16x8_t round_shift_sqrt2_x8(int16x8_t a) {
    // Split 5793 / 4096 into 1 + 13576 / 32768 so only the fractional part needs a rounded multiply.
    return vqaddq_s16(a, vqrdmulhq_n_s16(a, SQRT2_FRAC_Q15));
}

static AOM_FORCE_INLINE void fwd_txfm8x8_neon(const int16x8_t* in, int16x8_t* out, TxType1D t, int cos_bit) {
    if (t == DCT_1D) {
        fdct8x8_neon(in, out, cos_bit);
    } else if (t == IDTX_1D) {
        fidentity8x8_neon(in, out, cos_bit);
    } else {
        fadst8x8_neon(in, out, cos_bit);
    }
}

static AOM_FORCE_INLINE void fwd_txfm16x16_neon(const int16x8_t* in, int16x8_t* out, TxType1D t, int cos_bit) {
    if (t == DCT_1D) {
        fdct16x16_neon(in, out, cos_bit, CONFIG_ENABLE_FAST_LBD_TXFM, true);
    } else if (t == IDTX_1D) {
        fidentity16x16_neon(in, out, cos_bit);
    } else {
        fadst16x16_neon(in, out, cos_bit);
    }
}

static AOM_FORCE_INLINE void small_pass(const int16x8_t* in, int16x8_t* out, int length, TxType1D t, int bits) {
    if (length == 8) {
        fwd_txfm8x8_neon(in, out, t, bits);
    } else {
        fwd_txfm16x16_neon(in, out, t, bits);
    }
}

// Reuse the transposed columns for any type with the same vertical transform.
static AOM_FORCE_INLINE int fwd_small(const int16_t* input, int32_t* output, uint32_t stride, TxType type, int w, int h,
                                      TxColumnCache* cache, int limit) {
    const TxType1D vertical = vtx_tab[type];
    int16_t* const columns  = cache ? cache->columns[vertical] : NULL;
    int16x8_t      mid[32];
    if (cache && (cache->valid_mask & (1u << vertical))) {
        load_buffer_s16_x8(columns, 8, mid, w * h / 8);
    } else {
        ud_adjust_input_and_stride(vertical == FLIPADST_1D, &input, &stride, h);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (int x = 0; x < w; x += 8) {
            int16x8_t in[16], out[16];
            load_buffer_s16_x8(input + x, (int)stride, in, h);
            shift_left_2_s16_x8(in, in, h);
            small_pass(in, out, h, vertical, 13);
            if (w == 8 && h == 8) {
                shift_right_1_round_s16_x8(out, out, h);
            } else {
                shift_right_2_round_s16_x8(out, out, h);
            }
            for (int y = 0; y < h; y += 8) {
                transpose_arrays_s16_8x8(out + y, mid + y / 8 * w + x);
            }
        }
        if (cache) {
            cache->valid_mask |= (uint8_t)(1u << vertical);
            for (int k = 0; k < w * h / 8; ++k) {
                vst1q_s16(columns + 8 * k, mid[k]);
            }
        }
    }

    const TxType1D horizontal = htx_tab[type];
    uint32x4_t     sum0 = vdupq_n_u32(0), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    int            satd = 0;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int y = 0; y < h; y += 8) {
        int16x8_t        flipped[16], out[16];
        const int16x8_t* in = mid + y / 8 * w;
        if (horizontal == FLIPADST_1D) {
            flip_buf_8_neon(in, flipped, w);
            in = flipped;
        }
        small_pass(in, out, w, horizontal, w == 16 && h == 16 ? 12 : 13);
        if (w != h) {
            for (int i = 0; i < w; ++i) {
                out[i] = round_shift_sqrt2_x8(out[i]);
            }
        }
        if (limit >= 0) {
            // Widen the unsigned magnitudes before adding to handle abs(INT16_MIN).
            for (int i = 0; i < w; i += 4) {
                sum0 = vpadalq_u16(sum0, vreinterpretq_u16_s16(vabsq_s16(out[i])));
                sum1 = vpadalq_u16(sum1, vreinterpretq_u16_s16(vabsq_s16(out[i + 1])));
                sum2 = vpadalq_u16(sum2, vreinterpretq_u16_s16(vabsq_s16(out[i + 2])));
                sum3 = vpadalq_u16(sum3, vreinterpretq_u16_s16(vabsq_s16(out[i + 3])));
            }
            if (y + 8 == h) {
                satd = (int)vaddvq_u32(vaddq_u32(vaddq_u32(sum0, sum1), vaddq_u32(sum2, sum3)));
                if (satd > limit) {
                    return satd;
                }
            }
        }
        for (int x = 0; x < w; x += 8) {
            int16x8_t rows[8];
            transpose_arrays_s16_8x8(out + x, rows);
            store_buffer_s16_x8(rows, output + y * w + x, w, 8);
        }
    }
    return satd;
}

int svt_lbd_fwd_txfm2d_8x8_neon(int16_t* input, int32_t* output, uint32_t stride, TxType type, TxColumnCache* cache,
                                int limit) {
    return fwd_small(input, output, stride, type, 8, 8, cache, limit);
}

int svt_lbd_fwd_txfm2d_16x16_neon(int16_t* input, int32_t* output, uint32_t stride, TxType type, TxColumnCache* cache,
                                  int limit) {
    return fwd_small(input, output, stride, type, 16, 16, cache, limit);
}

int svt_lbd_fwd_txfm2d_8x16_neon(int16_t* input, int32_t* output, uint32_t stride, TxType type, TxColumnCache* cache,
                                 int limit) {
    return fwd_small(input, output, stride, type, 8, 16, cache, limit);
}

int svt_lbd_fwd_txfm2d_16x8_neon(int16_t* input, int32_t* output, uint32_t stride, TxType type, TxColumnCache* cache,
                                 int limit) {
    return fwd_small(input, output, stride, type, 16, 8, cache, limit);
}

// No ADST at size 32.
static NOINLINE void fwd_txfm32x32_neon(const int16x8_t* in, int16x8_t* out, TxType1D t, int cos_bit) {
    if (t == DCT_1D) {
        fdct32x32_neon(in, out, cos_bit);
    } else {
        fidentity32x32_neon(in, out, cos_bit);
    }
}

static AOM_FORCE_INLINE void col16_dispatch(const int16_t* in, int stride, int16x8_t* out, TxType t, int cos_bit) {
    int16x8_t s[16];
    load_buffer_s16_x8(in, stride, s, 16);
    shift_left_2_s16_x8(s, s, 16);
    fwd_txfm16x16_neon(s, out, vtx_tab[t], cos_bit);
}

static AOM_FORCE_INLINE void col8_dispatch(const int16_t* in, int stride, int16x8_t* out, TxType t, int cos_bit) {
    int16x8_t s[8];
    load_buffer_s16_x8(in, stride, s, 8);
    shift_left_2_s16_x8(s, s, 8);
    fwd_txfm8x8_neon(s, out, vtx_tab[t], cos_bit);
}

static AOM_FORCE_INLINE void col32_dispatch(const int16_t* in, int stride, int16x8_t* out, TxType t, int cos_bit) {
    int16x8_t s[32];
    load_buffer_s16_x8(in, stride, s, 32);
    shift_left_2_s16_x8(s, s, 32);
    fwd_txfm32x32_neon(s, out, vtx_tab[t], cos_bit);
}

// 8x32 forward, 8-bit. col=32pt(cos12), row=8pt(cos12), no rect scale (1:4).
void svt_lbd_fwd_txfm2d_8x32_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 32);

    int16x8_t buf0[32], buf1[32];
    col32_dispatch(in, (int)stride, buf0, tx_type, 12);
    shift_right_2_round_s16_x8(buf0, buf0, 32);
    for (int j = 0; j < 4; j++) {
        transpose_arrays_s16_8x8(buf0 + 8 * j, buf1 + 8 * j);
    }

    for (int i = 0; i < 4; i++) {
        int16x8_t rin[8];
        if (lr_flip) {
            flip_buf_8_neon(buf1 + 8 * i, rin, 8);
        }
        const int16x8_t* ri = lr_flip ? rin : (buf1 + 8 * i);
        int16x8_t        rout[8];
        if (htx_tab[tx_type] == DCT_1D) {
            // After the column shift the eight-term DC sum can reach 181 times the input magnitude.
            fdct8x8_impl_neon(ri, rout, 12, 1);
        } else {
            fwd_txfm8x8_neon(ri, rout, htx_tab[tx_type], 12);
        }
        int16x8_t t[8];
        transpose_arrays_s16_8x8(rout, t);
        for (int r = 0; r < 8; r++) {
            int32_t* o = output + (8 * i + r) * 8;
            vst1q_s32(o + 0, vmovl_s16(vget_low_s16(t[r])));
            vst1q_s32(o + 4, vmovl_s16(vget_high_s16(t[r])));
        }
    }
}

// 32x8 forward, 8-bit. col=8pt(cos13), row=32pt(cos12), no rect scale (4:1).
void svt_lbd_fwd_txfm2d_32x8_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 8);

    int16x8_t buf0[8], buf1[32];
    for (int i = 0; i < 4; i++) {
        col8_dispatch(in + 8 * i, (int)stride, buf0, tx_type, 13);
        shift_right_2_round_s16_x8(buf0, buf0, 8);
        transpose_arrays_s16_8x8(buf0, buf1 + 8 * i);
    }

    int16x8_t rin[32];
    if (lr_flip) {
        flip_buf_8_neon(buf1, rin, 32);
    }
    const int16x8_t* ri = lr_flip ? rin : buf1;
    int16x8_t        rout[32];
    fwd_txfm32x32_neon(ri, rout, htx_tab[tx_type], 12);

    int16x8_t t[8];
    for (int b = 0; b < 4; b++) {
        transpose_arrays_s16_8x8(rout + 8 * b, t);
        for (int r = 0; r < 8; r++) {
            int32_t* o = output + r * 32 + 8 * b;
            vst1q_s32(o + 0, vmovl_s16(vget_low_s16(t[r])));
            vst1q_s32(o + 4, vmovl_s16(vget_high_s16(t[r])));
        }
    }
}

// 16x32 forward, 8-bit. col=32pt(cos12,>>4), row=16pt(cos13)+sqrt2 rect.
void svt_lbd_fwd_txfm2d_16x32_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 32);

    int16x8_t buf0[32], buf1[64];
    for (int i = 0; i < 2; i++) {
        col32_dispatch(in + 8 * i, (int)stride, buf0, tx_type, 12);
        shift_right_4_round_s16_x8(buf0, buf0, 32);
        for (int j = 0; j < 4; j++) {
            transpose_arrays_s16_8x8(buf0 + 8 * j, buf1 + 16 * j + 8 * i);
        }
    }
    for (int i = 0; i < 4; i++) {
        int16x8_t rin[16];
        if (lr_flip) {
            flip_buf_8_neon(buf1 + 16 * i, rin, 16);
        }
        const int16x8_t* ri = lr_flip ? rin : (buf1 + 16 * i);
        int16x8_t        rout[16];
        fwd_txfm16x16_neon(ri, rout, htx_tab[tx_type], 13);
        for (int r = 0; r < 16; r++) {
            rout[r] = round_shift_sqrt2_x8(rout[r]);
        }
        int16x8_t ta[8], tb[8];
        transpose_arrays_s16_8x8(rout, ta);
        transpose_arrays_s16_8x8(rout + 8, tb);
        for (int r = 0; r < 8; r++) {
            int32_t* o = output + (8 * i + r) * 16;
            vst1q_s32(o + 0, vmovl_s16(vget_low_s16(ta[r])));
            vst1q_s32(o + 4, vmovl_s16(vget_high_s16(ta[r])));
            vst1q_s32(o + 8, vmovl_s16(vget_low_s16(tb[r])));
            vst1q_s32(o + 12, vmovl_s16(vget_high_s16(tb[r])));
        }
    }
}

// 32x16 forward, 8-bit. col=16pt(cos13,>>4), row=32pt(cos13)+sqrt2 rect.
void svt_lbd_fwd_txfm2d_32x16_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 16);

    int16x8_t buf0[16], buf1[64];
    for (int i = 0; i < 4; i++) {
        col16_dispatch(in + 8 * i, (int)stride, buf0, tx_type, 13);
        shift_right_4_round_s16_x8(buf0, buf0, 16);
        for (int j = 0; j < 2; j++) {
            transpose_arrays_s16_8x8(buf0 + 8 * j, buf1 + 32 * j + 8 * i);
        }
    }
    for (int i = 0; i < 2; i++) {
        int16x8_t rin[32];
        if (lr_flip) {
            flip_buf_8_neon(buf1 + 32 * i, rin, 32);
        }
        const int16x8_t* ri = lr_flip ? rin : (buf1 + 32 * i);
        int16x8_t        rout[32];
        fwd_txfm32x32_neon(ri, rout, htx_tab[tx_type], 13);
        for (int r = 0; r < 32; r++) {
            rout[r] = round_shift_sqrt2_x8(rout[r]);
        }
        int16x8_t t[8];
        for (int b = 0; b < 4; b++) {
            transpose_arrays_s16_8x8(rout + 8 * b, t);
            for (int r = 0; r < 8; r++) {
                int32_t* o = output + (8 * i + r) * 32 + 8 * b;
                vst1q_s32(o + 0, vmovl_s16(vget_low_s16(t[r])));
                vst1q_s32(o + 4, vmovl_s16(vget_high_s16(t[r])));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4-wide kernels (int16x4 col 8/16-pt, int16x8 4-pt row) for 4x8/8x4/4x16/16x4
// ---------------------------------------------------------------------------

#define butterfly_s16_s32_x4_neon(wvec, lane0, lane1, lane2, lane3, in0, in1, out0, out1) \
    do {                                                                                  \
        int32x4_t u0 = vmull_lane_s16(in0, wvec, lane0);                                  \
        u0           = vmlal_lane_s16(u0, in1, wvec, lane1);                              \
        int32x4_t v0 = vmull_lane_s16(in0, wvec, lane2);                                  \
        v0           = vmlal_lane_s16(v0, in1, wvec, lane3);                              \
        *out0        = vqrshrn_n_s32(u0, TXFM_COS_BIT_MAX);                               \
        *out1        = vqrshrn_n_s32(v0, TXFM_COS_BIT_MAX);                               \
    } while (0)

static AOM_FORCE_INLINE void shift_left_1_s16_x4(const int16x4_t* in, int16x4_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vshl_n_s16(in[i], 1);
    }
}

static AOM_FORCE_INLINE void round_shift_sqrt2_s16_s16_8xn_neon(const int16x8_t* in, int16x8_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = round_shift_sqrt2_x8(in[i]);
    }
}

static AOM_FORCE_INLINE int16x4_t round_shift_2sqrt2_s16_s16_4x1_neon(int16x4_t a) {
    return vqrshrn_n_s32(vmull_n_s16(a, 2 * NEW_SQRT2), NEW_SQRT2_BITS);
}

static AOM_FORCE_INLINE void round_shift_2sqrt2_s16_s16_4xn_neon(const int16x4_t* in, int16x4_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = round_shift_2sqrt2_s16_s16_4x1_neon(in[i]);
    }
}

#define DEFINE_ROTATION_X4(pattern, l0, l1, l2, l3)                                                        \
    static AOM_FORCE_INLINE void btf_##pattern##_x4(                                                       \
        bool fast, const int16x4_t w, const int16x4_t a, const int16x4_t b, int16x4_t* p, int16x4_t* q) {  \
        if (fast) {                                                                                        \
            const int16x4_t w15 = vshl_n_s16(w, 2);                                                        \
            *p                  = vqadd_s16(vqrdmulh_lane_s16(a, w15, l0), vqrdmulh_lane_s16(b, w15, l1)); \
            *q                  = vqadd_s16(vqrdmulh_lane_s16(a, w15, l2), vqrdmulh_lane_s16(b, w15, l3)); \
        } else {                                                                                           \
            butterfly_s16_s32_x4_neon(w, l0, l1, l2, l3, a, b, p, q);                                      \
        }                                                                                                  \
    }

DEFINE_ROTATION_X4(0112, 0, 1, 1, 2)
DEFINE_ROTATION_X4(0332, 0, 3, 3, 2)
DEFINE_ROTATION_X4(1003, 1, 0, 0, 3)
DEFINE_ROTATION_X4(1223, 1, 2, 2, 3)
#undef DEFINE_ROTATION_X4

static AOM_FORCE_INLINE void butterfly_dct_pre_s16_x4(const int16x4_t* input, int16x4_t* output, int n) {
    for (int i = 0; i < n / 2; ++i) {
        output[i] = vqadd_s16(input[i], input[n - i - 1]);
    }
    for (int i = 0; i < n / 2; ++i) {
        output[n / 2 + i] = vqsub_s16(input[n / 2 - i - 1], input[n / 2 + i]);
    }
}

static AOM_FORCE_INLINE void butterfly_dct_post_s16_x4(const int16x4_t* in0, const int16x4_t* in1, int16x4_t* output,
                                                       int n) {
    for (int i = 0; i < n / 4; ++i) {
        output[i] = vqadd_s16(in0[i], in1[n / 2 - i - 1]);
    }
    for (int i = 0; i < n / 4; ++i) {
        output[n / 4 + i] = vqsub_s16(in0[n / 4 - i - 1], in1[n / 4 + i]);
    }
    for (int i = 0; i < n / 4; ++i) {
        output[n / 2 + i] = vqsub_s16(in0[n - i - 1], in1[n / 2 + i]);
    }
    for (int i = 0; i < n / 4; ++i) {
        output[(3 * n) / 4 + i] = vqadd_s16(in0[(3 * n) / 4 + i], in1[(3 * n) / 4 - i - 1]);
    }
}

static AOM_FORCE_INLINE void fdct8x4_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    const bool     fast  = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t* cospi = fwd_cospi_q13(cos_bit);

    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);

    const int16x4_t cospi32 = vget_low_s16(cospi32_16);
    const int16x4_t cospi16 = vget_high_s16(cospi32_16);

    // stage 1
    int16x8_t x1[4];
    butterfly_dct_pre_s16_x8(input, x1, 4);

    // stage 2
    int16x8_t x2[4];
    btf_0112_x8(fast, cospi32, x1[0], x1[1], &x2[0], &x2[1]);
    btf_0112_x8(fast, cospi16, x1[3], x1[2], &x2[2], &x2[3]);

    // stage 3
    output[0] = x2[0];
    output[1] = x2[2];
    output[2] = x2[1];
    output[3] = x2[3];
}

static AOM_FORCE_INLINE void fadst8x4_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    int32x4_t       u_lo[4], u_hi[4];
    const int16x4_t sinpi = vld1_s16(fwd_sinpi_q13(cos_bit));
    const int16x8_t u01   = vqaddq_s16(input[0], input[1]);

    u_lo[0] = vmull_lane_s16(vget_low_s16(input[1]), sinpi, 1);
    u_hi[0] = vmull_lane_s16(vget_high_s16(input[1]), sinpi, 1);

    u_lo[0] = vmlal_lane_s16(u_lo[0], vget_low_s16(input[0]), sinpi, 0);
    u_hi[0] = vmlal_lane_s16(u_hi[0], vget_high_s16(input[0]), sinpi, 0);

    u_lo[0] = vmlal_lane_s16(u_lo[0], vget_low_s16(input[3]), sinpi, 3);
    u_hi[0] = vmlal_lane_s16(u_hi[0], vget_high_s16(input[3]), sinpi, 3);

    u_lo[0] = vmlal_lane_s16(u_lo[0], vget_low_s16(input[2]), sinpi, 2);
    u_hi[0] = vmlal_lane_s16(u_hi[0], vget_high_s16(input[2]), sinpi, 2);

    u_lo[1] = vmull_lane_s16(vget_low_s16(u01), sinpi, 2);
    u_hi[1] = vmull_lane_s16(vget_high_s16(u01), sinpi, 2);

    u_lo[2] = vmull_lane_s16(vget_low_s16(input[0]), sinpi, 3);
    u_hi[2] = vmull_lane_s16(vget_high_s16(input[0]), sinpi, 3);

    u_lo[2] = vmlsl_lane_s16(u_lo[2], vget_low_s16(input[1]), sinpi, 0);
    u_hi[2] = vmlsl_lane_s16(u_hi[2], vget_high_s16(input[1]), sinpi, 0);

    u_lo[2] = vmlal_lane_s16(u_lo[2], vget_low_s16(input[3]), sinpi, 1);
    u_hi[2] = vmlal_lane_s16(u_hi[2], vget_high_s16(input[3]), sinpi, 1);

    u_lo[2] = vmlsl_lane_s16(u_lo[2], vget_low_s16(input[2]), sinpi, 2);
    u_hi[2] = vmlsl_lane_s16(u_hi[2], vget_high_s16(input[2]), sinpi, 2);

    u_lo[1] = vmlsl_lane_s16(u_lo[1], vget_low_s16(input[3]), sinpi, 2);
    u_hi[1] = vmlsl_lane_s16(u_hi[1], vget_high_s16(input[3]), sinpi, 2);

    u_lo[3] = vsubq_s32(u_lo[2], u_lo[0]);
    u_hi[3] = vsubq_s32(u_hi[2], u_hi[0]);

    const int16x4_t sinpix3 = vmul_n_s16(sinpi, 3);
    u_lo[3]                 = vmlal_lane_s16(u_lo[3], vget_low_s16(input[2]), sinpix3, 2);
    u_hi[3]                 = vmlal_lane_s16(u_hi[3], vget_high_s16(input[2]), sinpix3, 2);

    output[0] = vcombine_s16(vrshrn_n_s32(u_lo[0], TXFM_COS_BIT_MAX), vrshrn_n_s32(u_hi[0], TXFM_COS_BIT_MAX));
    output[1] = vcombine_s16(vrshrn_n_s32(u_lo[1], TXFM_COS_BIT_MAX), vrshrn_n_s32(u_hi[1], TXFM_COS_BIT_MAX));
    output[2] = vcombine_s16(vrshrn_n_s32(u_lo[2], TXFM_COS_BIT_MAX), vrshrn_n_s32(u_hi[2], TXFM_COS_BIT_MAX));
    output[3] = vcombine_s16(vrshrn_n_s32(u_lo[3], TXFM_COS_BIT_MAX), vrshrn_n_s32(u_hi[3], TXFM_COS_BIT_MAX));
}

static AOM_FORCE_INLINE void fidentity8x4_neon(const int16x8_t* const input, int16x8_t* const output,
                                               const int cos_bit) {
    (void)cos_bit;
    round_shift_sqrt2_s16_s16_8xn_neon(input, output, 4);
}

static AOM_FORCE_INLINE void fdct4x8_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    const bool     fast  = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t* cospi = fwd_cospi_q13(cos_bit);

    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);

    const int16x4_t cospi32 = vget_low_s16(cospi32_16);
    const int16x4_t cospi16 = vget_high_s16(cospi32_16);
    const int16x4_t cospi8  = vget_low_s16(cospi8_24);
    const int16x4_t cospi24 = vget_high_s16(cospi8_24);

    // stage 1
    int16x4_t x1[8];
    butterfly_dct_pre_s16_x4(input, x1, 8);

    // stage 2
    int16x4_t x2[8];
    butterfly_dct_pre_s16_x4(x1, x2, 4);
    btf_0112_x4(fast, cospi32, x1[6], x1[5], &x2[6], &x2[5]);

    // stage 3
    int16x4_t x3[8];
    btf_0112_x4(fast, cospi32, x2[0], x2[1], &output[0], &output[4]);
    btf_0112_x4(fast, cospi16, x2[3], x2[2], &output[2], &output[6]);
    butterfly_dct_post_s16_x4(x1 + 4, x2 + 4, x3 + 4, 4);

    // stage 4-5
    btf_0112_x4(fast, cospi8, x3[7], x3[4], &output[1], &output[7]);
    btf_1003_x4(fast, cospi24, x3[6], x3[5], &output[5], &output[3]);
}

static AOM_FORCE_INLINE void fadst4x8_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    const bool     fast  = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t* cospi = fwd_cospi_q13(cos_bit);

    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi4_12  = vld1q_s16(&cospi[4 * 4]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);

    const int16x4_t cospi32 = vget_low_s16(cospi32_16);
    const int16x4_t cospi16 = vget_high_s16(cospi32_16);
    const int16x4_t cospi4  = vget_low_s16(cospi4_12);
    const int16x4_t cospi12 = vget_high_s16(cospi4_12);
    const int16x4_t cospi20 = vget_low_s16(cospi20_28);
    const int16x4_t cospi28 = vget_high_s16(cospi20_28);

    // stage 1-2
    int16x4_t x2[8];
    btf_0332_x4(fast, cospi32, input[4], input[3], &x2[2], &x2[3]);
    btf_0112_x4(fast, cospi32, input[2], input[5], &x2[7], &x2[6]);

    // stage 3
    int16x4_t x3[8];
    x3[0] = vqadd_s16(input[0], x2[2]);
    x3[1] = vqsub_s16(x2[3], input[7]);
    x3[2] = vqsub_s16(input[0], x2[2]);
    x3[3] = vqadd_s16(input[7], x2[3]);
    x3[4] = vqsub_s16(x2[6], input[1]);
    x3[5] = vqadd_s16(input[6], x2[7]);
    x3[6] = vqadd_s16(input[1], x2[6]);
    x3[7] = vqsub_s16(input[6], x2[7]);

    // stage 4
    int16x4_t x4[8];
    btf_0112_x4(fast, cospi16, x3[4], x3[5], &x4[4], &x4[5]);
    btf_0112_x4(fast, cospi16, x3[7], x3[6], &x4[6], &x4[7]);

    // stage 5
    int16x4_t x5[8];
    x5[0] = vqadd_s16(x3[0], x4[4]);
    x5[1] = vqadd_s16(x3[1], x4[5]);
    x5[2] = vqadd_s16(x3[2], x4[6]);
    x5[3] = vqsub_s16(x4[7], x3[3]);
    x5[4] = vqsub_s16(x3[0], x4[4]);
    x5[5] = vqsub_s16(x3[1], x4[5]);
    x5[6] = vqsub_s16(x3[2], x4[6]);
    x5[7] = vqadd_s16(x3[3], x4[7]);

    // stage 6-7
    btf_0112_x4(fast, cospi4, x5[0], x5[1], &output[7], &output[0]);
    btf_0112_x4(fast, cospi20, x5[2], x5[3], &output[5], &output[2]);
    btf_1003_x4(fast, cospi28, x5[4], x5[5], &output[3], &output[4]);
    btf_0112_x4(fast, cospi12, x5[6], x5[7], &output[6], &output[1]);
}

static AOM_FORCE_INLINE void fidentity4x8_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    (void)cos_bit;
    shift_left_1_s16_x4(input, output, 8);
}

// The early DCT16 butterflies add up to eight values of at most 2885 for TPL.
static AOM_FORCE_INLINE void btf_dct32_x4(bool fast, int16x4_t cospi32, int16x4_t a, int16x4_t b, int16x4_t* p,
                                          int16x4_t* q) {
    if (fast) {
        btf_0112_x4(true, cospi32, a, b, p, q);
    } else {
        const int16_t w = (int16_t)(vget_lane_s16(cospi32, 0) * 4);
        *p              = vqrdmulh_n_s16(vadd_s16(a, b), w);
        *q              = vqrdmulh_n_s16(vsub_s16(a, b), w);
    }
}

static AOM_FORCE_INLINE void fdct4x16_neon(const int16x4_t* input, int16x4_t* output, int cos_bit, bool fast) {
    const int16_t* cospi = fwd_cospi_q13(cos_bit);

    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x8_t cospi4_12  = vld1q_s16(&cospi[4 * 4]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);

    const int16x4_t cospi32 = vget_low_s16(cospi32_16);
    const int16x4_t cospi16 = vget_high_s16(cospi32_16);
    const int16x4_t cospi8  = vget_low_s16(cospi8_24);
    const int16x4_t cospi24 = vget_high_s16(cospi8_24);
    const int16x4_t cospi4  = vget_low_s16(cospi4_12);
    const int16x4_t cospi12 = vget_high_s16(cospi4_12);
    const int16x4_t cospi20 = vget_low_s16(cospi20_28);
    const int16x4_t cospi28 = vget_high_s16(cospi20_28);

    // stage 1
    int16x4_t x1[16];
    butterfly_dct_pre_s16_x4(input, x1, 16);

    // stage 2
    int16x4_t x2[16];
    butterfly_dct_pre_s16_x4(x1, x2, 8);
    btf_dct32_x4(fast, cospi32, x1[13], x1[10], &x2[13], &x2[10]);
    btf_dct32_x4(fast, cospi32, x1[12], x1[11], &x2[12], &x2[11]);

    // stage 3
    int16x4_t x3[16];
    butterfly_dct_pre_s16_x4(x2, x3, 4);
    btf_dct32_x4(fast, cospi32, x2[6], x2[5], &x3[6], &x3[5]);
    butterfly_dct_post_s16_x4(x1 + 8, x2 + 8, x3 + 8, 8);

    // stage 4
    int16x4_t x4[16];
    btf_0112_x4(fast, cospi32, x3[0], x3[1], &output[0], &output[8]);
    btf_0112_x4(fast, cospi16, x3[3], x3[2], &output[4], &output[12]);
    butterfly_dct_post_s16_x4(x2 + 4, x3 + 4, x4 + 4, 4);
    btf_0112_x4(fast, cospi16, x3[14], x3[9], &x4[14], &x4[9]);
    btf_1223_x4(fast, cospi16, x3[13], x3[10], &x4[13], &x4[10]);

    // stage 5
    int16x4_t x5[16];
    btf_0112_x4(fast, cospi8, x4[7], x4[4], &output[2], &output[14]);
    btf_1003_x4(fast, cospi24, x4[6], x4[5], &output[10], &output[6]);
    butterfly_dct_post_s16_x4(x3 + 8, x4 + 8, x5 + 8, 4);
    butterfly_dct_post_s16_x4(x3 + 12, x4 + 12, x5 + 12, 4);

    // stage 6-7
    btf_0112_x4(fast, cospi4, x5[15], x5[8], &output[1], &output[15]);
    btf_1003_x4(fast, cospi28, x5[14], x5[9], &output[9], &output[7]);
    btf_0112_x4(fast, cospi20, x5[13], x5[10], &output[5], &output[11]);
    btf_1003_x4(fast, cospi12, x5[12], x5[11], &output[13], &output[3]);
}

// N4 needs only the low 4x4 coefficients.
void svt_av1_fwd_txfm2d_16x16_N4_sub_dct_neon(const uint8_t* src, uint32_t src_stride, const uint8_t* pred,
                                              uint32_t pred_stride, int32_t* coeff) {
    int16x4_t rows[16], out[16];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int i = 0; i < 16; i += 8) {
        int16x8_t col[16];
        tpl_dct16_col8(src + i, src_stride, pred + i, pred_stride, col, true);
        transpose_arrays_s16_8x4(col, rows + i);
    }
    fdct4x16_neon(rows, out, 12, false);
    transpose_elems_inplace_s16_4x4(out, out + 1, out + 2, out + 3);
    for (int y = 0; y < 4; ++y) {
        vst1q_s32(coeff + y * 16, vmovl_s16(out[y]));
        vst1q_s32(coeff + y * 16 + 4, vdupq_n_s32(0));
        vst1q_s32(coeff + y * 16 + 8, vdupq_n_s32(0));
        vst1q_s32(coeff + y * 16 + 12, vdupq_n_s32(0));
    }
}

static AOM_FORCE_INLINE void fadst4x16_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    const bool     fast  = CONFIG_ENABLE_FAST_LBD_TXFM;
    const int16_t* cospi = fwd_cospi_q13(cos_bit);

    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x8_t cospi2_6   = vld1q_s16(&cospi[4 * 8]);
    const int16x8_t cospi10_14 = vld1q_s16(&cospi[4 * 10]);
    const int16x8_t cospi18_22 = vld1q_s16(&cospi[4 * 12]);
    const int16x8_t cospi26_30 = vld1q_s16(&cospi[4 * 14]);

    const int16x4_t cospi32 = vget_low_s16(cospi32_16);
    const int16x4_t cospi16 = vget_high_s16(cospi32_16);
    const int16x4_t cospi8  = vget_low_s16(cospi8_24);
    const int16x4_t cospi24 = vget_high_s16(cospi8_24);
    const int16x4_t cospi2  = vget_low_s16(cospi2_6);
    const int16x4_t cospi6  = vget_high_s16(cospi2_6);
    const int16x4_t cospi10 = vget_low_s16(cospi10_14);
    const int16x4_t cospi14 = vget_high_s16(cospi10_14);
    const int16x4_t cospi18 = vget_low_s16(cospi18_22);
    const int16x4_t cospi22 = vget_high_s16(cospi18_22);
    const int16x4_t cospi26 = vget_low_s16(cospi26_30);
    const int16x4_t cospi30 = vget_high_s16(cospi26_30);

    // stage 2
    int16x4_t x2[8];
    btf_0332_x4(fast, cospi32, input[8], input[7], &x2[0], &x2[1]);
    btf_0112_x4(fast, cospi32, input[4], input[11], &x2[3], &x2[2]);
    btf_0112_x4(fast, cospi32, input[6], input[9], &x2[5], &x2[4]);
    btf_0332_x4(fast, cospi32, input[10], input[5], &x2[6], &x2[7]);

    // stage 3
    int16x4_t x3[16];
    x3[0]  = vqadd_s16(input[0], x2[0]);
    x3[1]  = vqsub_s16(x2[1], input[15]);
    x3[2]  = vqsub_s16(input[0], x2[0]);
    x3[3]  = vqadd_s16(input[15], x2[1]);
    x3[4]  = vqsub_s16(x2[2], input[3]);
    x3[5]  = vqadd_s16(input[12], x2[3]);
    x3[6]  = vqadd_s16(input[3], x2[2]);
    x3[7]  = vqsub_s16(input[12], x2[3]);
    x3[8]  = vqsub_s16(x2[4], input[1]);
    x3[9]  = vqadd_s16(input[14], x2[5]);
    x3[10] = vqadd_s16(input[1], x2[4]);
    x3[11] = vqsub_s16(input[14], x2[5]);
    x3[12] = vqadd_s16(input[2], x2[6]);
    x3[13] = vqsub_s16(x2[7], input[13]);
    x3[14] = vqsub_s16(input[2], x2[6]);
    x3[15] = vqadd_s16(input[13], x2[7]);

    // stage 4
    btf_0112_x4(fast, cospi16, x3[4], x3[5], &x3[4], &x3[5]);
    btf_0112_x4(fast, cospi16, x3[7], x3[6], &x3[6], &x3[7]);
    btf_0112_x4(fast, cospi16, x3[12], x3[13], &x3[12], &x3[13]);
    btf_0332_x4(fast, cospi16, x3[14], x3[15], &x3[15], &x3[14]);

    // stage 5
    int16x4_t x5[16];
    x5[0]  = vqadd_s16(x3[0], x3[4]);
    x5[1]  = vqadd_s16(x3[1], x3[5]);
    x5[2]  = vqadd_s16(x3[2], x3[6]);
    x5[3]  = vqsub_s16(x3[7], x3[3]);
    x5[4]  = vqsub_s16(x3[0], x3[4]);
    x5[5]  = vqsub_s16(x3[1], x3[5]);
    x5[6]  = vqsub_s16(x3[2], x3[6]);
    x5[7]  = vqadd_s16(x3[3], x3[7]);
    x5[8]  = vqadd_s16(x3[8], x3[12]);
    x5[9]  = vqadd_s16(x3[9], x3[13]);
    x5[10] = vqsub_s16(x3[14], x3[10]);
    x5[11] = vqadd_s16(x3[11], x3[15]);
    x5[12] = vqsub_s16(x3[8], x3[12]);
    x5[13] = vqsub_s16(x3[9], x3[13]);
    x5[14] = vqadd_s16(x3[10], x3[14]);
    x5[15] = vqsub_s16(x3[11], x3[15]);

    // stage 6
    btf_0112_x4(fast, cospi8, x5[8], x5[9], &x5[8], &x5[9]);
    btf_1003_x4(fast, cospi24, x5[10], x5[11], &x5[10], &x5[11]);
    btf_1003_x4(fast, cospi8, x5[13], x5[12], &x5[13], &x5[12]);
    btf_1003_x4(fast, cospi24, x5[15], x5[14], &x5[14], &x5[15]);

    // stage 7
    int16x4_t x7[16];
    x7[0]  = vqadd_s16(x5[0], x5[8]);
    x7[1]  = vqadd_s16(x5[1], x5[9]);
    x7[2]  = vqadd_s16(x5[2], x5[10]);
    x7[3]  = vqadd_s16(x5[3], x5[11]);
    x7[4]  = vqadd_s16(x5[4], x5[12]);
    x7[5]  = vqadd_s16(x5[5], x5[13]);
    x7[6]  = vqadd_s16(x5[6], x5[14]);
    x7[7]  = vqsub_s16(x5[15], x5[7]);
    x7[8]  = vqsub_s16(x5[0], x5[8]);
    x7[9]  = vqsub_s16(x5[1], x5[9]);
    x7[10] = vqsub_s16(x5[2], x5[10]);
    x7[11] = vqsub_s16(x5[3], x5[11]);
    x7[12] = vqsub_s16(x5[4], x5[12]);
    x7[13] = vqsub_s16(x5[5], x5[13]);
    x7[14] = vqsub_s16(x5[6], x5[14]);
    x7[15] = vqadd_s16(x5[7], x5[15]);

    // stage 8
    btf_0112_x4(fast, cospi2, x7[0], x7[1], &output[15], &output[0]);
    btf_0112_x4(fast, cospi10, x7[2], x7[3], &output[13], &output[2]);
    btf_0112_x4(fast, cospi18, x7[4], x7[5], &output[11], &output[4]);
    btf_0112_x4(fast, cospi26, x7[6], x7[7], &output[9], &output[6]);
    btf_1003_x4(fast, cospi30, x7[8], x7[9], &output[7], &output[8]);
    btf_1003_x4(fast, cospi22, x7[10], x7[11], &output[5], &output[10]);
    btf_1003_x4(fast, cospi14, x7[12], x7[13], &output[3], &output[12]);
    btf_0112_x4(fast, cospi6, x7[14], x7[15], &output[14], &output[1]);
}

static AOM_FORCE_INLINE void fidentity4x16_neon(const int16x4_t* input, int16x4_t* output, int cos_bit) {
    (void)cos_bit;
    round_shift_2sqrt2_s16_s16_4xn_neon(input, output, 16);
}

static AOM_FORCE_INLINE void shift_right_1_round_s16_x4(const int16x4_t* in, int16x4_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = vrshr_n_s16(in[i], 1);
    }
}

static NOINLINE void fwd_txfm4x8_neon(const int16x4_t* in, int16x4_t* out, TxType1D t, int cos_bit) {
    if (t == DCT_1D) {
        fdct4x8_neon(in, out, cos_bit);
    } else if (t == IDTX_1D) {
        fidentity4x8_neon(in, out, cos_bit);
    } else {
        fadst4x8_neon(in, out, cos_bit);
    }
}

static NOINLINE void fwd_txfm8x4_neon(const int16x8_t* in, int16x8_t* out, TxType1D t, int cos_bit) {
    if (t == DCT_1D) {
        fdct8x4_neon(in, out, cos_bit);
    } else if (t == IDTX_1D) {
        fidentity8x4_neon(in, out, cos_bit);
    } else {
        fadst8x4_neon(in, out, cos_bit);
    }
}

// 4x8 forward, 8-bit. col=8pt int16x4, row=4pt int16x8 + sqrt2 rect.
void svt_lbd_fwd_txfm2d_4x8_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 8);

    int16x4_t buf0[8];
    load_buffer_s16_x4(in, (int)stride, buf0, 8);
    shift_left_2_s16_x4(buf0, buf0, 8);
    fwd_txfm4x8_neon(buf0, buf0, vtx_tab[tx_type], 13);
    shift_right_1_round_s16_x4(buf0, buf0, 8);

    int16x8_t buf1[8];
    transpose_arrays_s16_4x8(buf0, buf1); // int16x4[8] -> int16x8[4]
    int16x8_t rin[4];
    if (lr_flip) {
        flip_buf_8_neon(buf1, rin, 4);
    }
    const int16x8_t* ri = lr_flip ? rin : buf1;
    int16x8_t        rout[4];
    fwd_txfm8x4_neon(ri, rout, htx_tab[tx_type], 13);
    for (int r = 0; r < 4; r++) {
        rout[r] = round_shift_sqrt2_x8(rout[r]);
    }

    int16x4_t t[8];
    transpose_arrays_s16_8x4(rout, t); // int16x8[4] -> int16x4[8]
    for (int h = 0; h < 8; h++) {
        vst1q_s32(output + h * 4, vmovl_s16(t[h]));
    }
}

static NOINLINE void fwd_txfm4x16_neon(const int16x4_t* in, int16x4_t* out, TxType1D t, int cos_bit) {
    if (t == DCT_1D) {
        fdct4x16_neon(in, out, cos_bit, CONFIG_ENABLE_FAST_LBD_TXFM);
    } else if (t == IDTX_1D) {
        fidentity4x16_neon(in, out, cos_bit);
    } else {
        fadst4x16_neon(in, out, cos_bit);
    }
}

// 8x4 forward, 8-bit. col=4pt int16x8, row=8pt int16x4 + sqrt2 rect.
void svt_lbd_fwd_txfm2d_8x4_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 4);

    int16x8_t s[4], buf0[4];
    load_buffer_s16_x8(in, (int)stride, s, 4);
    shift_left_2_s16_x8(s, s, 4);
    fwd_txfm8x4_neon(s, buf0, vtx_tab[tx_type], 13);
    shift_right_1_round_s16_x8(buf0, buf0, 4);

    int16x4_t buf1[8];
    transpose_arrays_s16_8x4(buf0, buf1); // int16x8[4] -> int16x4[8]
    int16x4_t rin[8];
    if (lr_flip) {
        flip_buf_4_neon(buf1, rin, 8);
    }
    const int16x4_t* ri = lr_flip ? rin : buf1;
    int16x4_t        rout[8];
    fwd_txfm4x8_neon(ri, rout, htx_tab[tx_type], 13);
    round_shift_sqrt2_s16_s16_4xn_neon(rout, rout, 8);

    int16x8_t t[4];
    transpose_arrays_s16_4x8(rout, t); // int16x4[8] -> int16x8[4]
    for (int h = 0; h < 4; h++) {
        int32_t* o = output + h * 8;
        vst1q_s32(o + 0, vmovl_s16(vget_low_s16(t[h])));
        vst1q_s32(o + 4, vmovl_s16(vget_high_s16(t[h])));
    }
}

// 4x16 forward, 8-bit. col=16pt int16x4, row=4pt int16x8 (cos12), no rect (1:4).
void svt_lbd_fwd_txfm2d_4x16_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 16);

    int16x4_t buf0[16];
    load_buffer_s16_x4(in, (int)stride, buf0, 16);
    shift_left_2_s16_x4(buf0, buf0, 16);
    fwd_txfm4x16_neon(buf0, buf0, vtx_tab[tx_type], 13);
    shift_right_1_round_s16_x4(buf0, buf0, 16);

    int16x8_t buf1[8];
    transpose_arrays_s16_4x8(buf0, buf1); // buf0[0..7]  -> buf1[0..3]
    transpose_arrays_s16_4x8(buf0 + 8, buf1 + 4); // buf0[8..15] -> buf1[4..7]
    for (int i = 0; i < 2; i++) {
        int16x8_t rin[4];
        if (lr_flip) {
            flip_buf_8_neon(buf1 + 4 * i, rin, 4);
        }
        const int16x8_t* ri = lr_flip ? rin : (buf1 + 4 * i);
        int16x8_t        rout[4];
        fwd_txfm8x4_neon(ri, rout, htx_tab[tx_type], 12);
        int16x4_t t[8];
        transpose_arrays_s16_8x4(rout, t); // int16x8[4] -> int16x4[8]
        for (int h = 0; h < 8; h++) {
            vst1q_s32(output + (8 * i + h) * 4, vmovl_s16(t[h]));
        }
    }
}

// 16x4 forward, 8-bit. col=4pt int16x8 (2 strips), row=16pt int16x4, no rect (4:1).
void svt_lbd_fwd_txfm2d_16x4_neon(int16_t* input, int32_t* output, uint32_t stride, TxType tx_type) {
    int ud_flip, lr_flip;
    get_flip_cfg(tx_type, &ud_flip, &lr_flip);
    const int16_t* in = input;
    ud_adjust_input_and_stride(ud_flip, &in, &stride, 4);

    int16x4_t buf1[16];
    for (int i = 0; i < 2; i++) {
        int16x8_t s[4], buf0[4];
        load_buffer_s16_x8(in + 8 * i, (int)stride, s, 4);
        shift_left_2_s16_x8(s, s, 4);
        fwd_txfm8x4_neon(s, buf0, vtx_tab[tx_type], 13);
        shift_right_1_round_s16_x8(buf0, buf0, 4);
        transpose_arrays_s16_8x4(buf0, buf1 + 8 * i); // int16x8[4] -> int16x4[8]
    }
    int16x4_t rin[16];
    if (lr_flip) {
        flip_buf_4_neon(buf1, rin, 16);
    }
    const int16x4_t* ri = lr_flip ? rin : buf1;
    int16x4_t        rout[16];
    fwd_txfm4x16_neon(ri, rout, htx_tab[tx_type], 13);

    int16x8_t t0[4], t1[4];
    transpose_arrays_s16_4x8(rout, t0); // width-freqs 0..7
    transpose_arrays_s16_4x8(rout + 8, t1); // width-freqs 8..15
    for (int h = 0; h < 4; h++) {
        int32_t* o = output + h * 16;
        vst1q_s32(o + 0, vmovl_s16(vget_low_s16(t0[h])));
        vst1q_s32(o + 4, vmovl_s16(vget_high_s16(t0[h])));
        vst1q_s32(o + 8, vmovl_s16(vget_low_s16(t1[h])));
        vst1q_s32(o + 12, vmovl_s16(vget_high_s16(t1[h])));
    }
}

// ---------------------------------------------------------------------------
// All 64-point DCT intermediates fit in int16_t for input magnitudes up to 724.
static AOM_FORCE_INLINE void fdct8x64_impl(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    int16x8_t split[64];
    butterfly_dct_pre_s16_x8(input, split, 64);
    const int16_t*  cospi      = fwd_cospi_q13(cos_bit);
    const int16x8_t cospi32_16 = vld1q_s16(&cospi[4 * 0]);
    const int16x8_t cospi8_24  = vld1q_s16(&cospi[4 * 2]);
    const int16x8_t cospi4_12  = vld1q_s16(&cospi[4 * 4]);
    const int16x8_t cospi20_28 = vld1q_s16(&cospi[4 * 6]);
    const int16x8_t cospi1_3   = vld1q_s16(&cospi[4 * 16]);
    const int16x8_t cospi5_7   = vld1q_s16(&cospi[4 * 18]);
    const int16x8_t cospi9_11  = vld1q_s16(&cospi[4 * 20]);
    const int16x8_t cospi13_15 = vld1q_s16(&cospi[4 * 22]);
    const int16x8_t cospi17_19 = vld1q_s16(&cospi[4 * 24]);
    const int16x8_t cospi21_23 = vld1q_s16(&cospi[4 * 26]);
    const int16x8_t cospi25_27 = vld1q_s16(&cospi[4 * 28]);
    const int16x8_t cospi29_31 = vld1q_s16(&cospi[4 * 30]);
    const int16x4_t cospi16    = vget_high_s16(cospi32_16);
    const int16x4_t cospi8     = vget_low_s16(cospi8_24);
    const int16x4_t cospi24    = vget_high_s16(cospi8_24);
    const int16x4_t cospi4     = vget_low_s16(cospi4_12);
    const int16x4_t cospi12    = vget_high_s16(cospi4_12);
    const int16x4_t cospi20    = vget_low_s16(cospi20_28);
    const int16x4_t cospi28    = vget_high_s16(cospi20_28);
    const int16x4_t cospi1     = vget_low_s16(cospi1_3);
    const int16x4_t cospi3     = vget_high_s16(cospi1_3);
    const int16x4_t cospi5     = vget_low_s16(cospi5_7);
    const int16x4_t cospi7     = vget_high_s16(cospi5_7);
    const int16x4_t cospi9     = vget_low_s16(cospi9_11);
    const int16x4_t cospi11    = vget_high_s16(cospi9_11);
    const int16x4_t cospi13    = vget_low_s16(cospi13_15);
    const int16x4_t cospi15    = vget_high_s16(cospi13_15);
    const int16x4_t cospi17    = vget_low_s16(cospi17_19);
    const int16x4_t cospi19    = vget_high_s16(cospi17_19);
    const int16x4_t cospi21    = vget_low_s16(cospi21_23);
    const int16x4_t cospi23    = vget_high_s16(cospi21_23);
    const int16x4_t cospi25    = vget_low_s16(cospi25_27);
    const int16x4_t cospi27    = vget_high_s16(cospi25_27);
    const int16x4_t cospi29    = vget_low_s16(cospi29_31);
    const int16x4_t cospi31    = vget_high_s16(cospi29_31);
    const int16x8_t w32        = vdupq_n_s16(cospi[0] * 4);

    const int16x8_t* x1 = split + 32;
    int16x8_t        x2[32];
    // |x1[i] +/- x1[j]| <= 4 * 724. These equal weights need only one rounded multiply.
    btf_cospi32_0112_x8(w32, x1[23], x1[8], &x2[23], &x2[8]);
    btf_cospi32_0112_x8(w32, x1[22], x1[9], &x2[22], &x2[9]);
    btf_cospi32_0112_x8(w32, x1[21], x1[10], &x2[21], &x2[10]);
    btf_cospi32_0112_x8(w32, x1[20], x1[11], &x2[20], &x2[11]);
    btf_cospi32_0112_x8(w32, x1[19], x1[12], &x2[19], &x2[12]);
    btf_cospi32_0112_x8(w32, x1[18], x1[13], &x2[18], &x2[13]);
    btf_cospi32_0112_x8(w32, x1[17], x1[14], &x2[17], &x2[14]);
    btf_cospi32_0112_x8(w32, x1[16], x1[15], &x2[16], &x2[15]);
    int16x8_t x3[32];
    butterfly_dct_post_s16_x8(x1, x2, x3, 32);
    int16x8_t x4[32];
    btf_0112_x8(false, cospi16, x3[27], x3[4], &x4[27], &x4[4]);
    btf_0112_x8(false, cospi16, x3[26], x3[5], &x4[26], &x4[5]);
    btf_0112_x8(false, cospi16, x3[25], x3[6], &x4[25], &x4[6]);
    btf_0112_x8(false, cospi16, x3[24], x3[7], &x4[24], &x4[7]);
    btf_1223_x8(false, cospi16, x3[23], x3[8], &x4[23], &x4[8]);
    btf_1223_x8(false, cospi16, x3[22], x3[9], &x4[22], &x4[9]);
    btf_1223_x8(false, cospi16, x3[21], x3[10], &x4[21], &x4[10]);
    btf_1223_x8(false, cospi16, x3[20], x3[11], &x4[20], &x4[11]);
    int16x8_t x5[32];
    butterfly_dct_post_s16_x8(x3, x4, x5, 16);
    butterfly_dct_post_s16_x8(x3 + 16, x4 + 16, x5 + 16, 16);
    int16x8_t x6[32];
    btf_0112_x8(false, cospi8, x5[29], x5[2], &x6[29], &x6[2]);
    btf_0112_x8(false, cospi8, x5[28], x5[3], &x6[28], &x6[3]);
    btf_1223_x8(false, cospi8, x5[27], x5[4], &x6[27], &x6[4]);
    btf_1223_x8(false, cospi8, x5[26], x5[5], &x6[26], &x6[5]);
    btf_1003_x8(false, cospi24, x5[21], x5[10], &x6[21], &x6[10]);
    btf_1003_x8(false, cospi24, x5[20], x5[11], &x6[20], &x6[11]);
    btf_0332_x8(false, cospi24, x5[19], x5[12], &x6[19], &x6[12]);
    btf_0332_x8(false, cospi24, x5[18], x5[13], &x6[18], &x6[13]);
    int16x8_t x7[32];
    butterfly_dct_post_s16_x8(x5, x6, x7, 8);
    butterfly_dct_post_s16_x8(x5 + 8, x6 + 8, x7 + 8, 8);
    butterfly_dct_post_s16_x8(x5 + 16, x6 + 16, x7 + 16, 8);
    butterfly_dct_post_s16_x8(x5 + 24, x6 + 24, x7 + 24, 8);
    int16x8_t x8[32];
    btf_0112_x8(false, cospi4, x7[30], x7[1], &x8[30], &x8[1]);
    btf_1223_x8(false, cospi4, x7[29], x7[2], &x8[29], &x8[2]);
    btf_1003_x8(false, cospi28, x7[26], x7[5], &x8[26], &x8[5]);
    btf_0332_x8(false, cospi28, x7[25], x7[6], &x8[25], &x8[6]);
    btf_0112_x8(false, cospi20, x7[22], x7[9], &x8[22], &x8[9]);
    btf_1223_x8(false, cospi20, x7[21], x7[10], &x8[21], &x8[10]);
    btf_1003_x8(false, cospi12, x7[18], x7[13], &x8[18], &x8[13]);
    btf_0332_x8(false, cospi12, x7[17], x7[14], &x8[17], &x8[14]);
    int16x8_t x9[32];
    butterfly_dct_post_s16_x8(x7, x8, x9, 4);
    butterfly_dct_post_s16_x8(x7 + 4, x8 + 4, x9 + 4, 4);
    butterfly_dct_post_s16_x8(x7 + 8, x8 + 8, x9 + 8, 4);
    butterfly_dct_post_s16_x8(x7 + 12, x8 + 12, x9 + 12, 4);
    butterfly_dct_post_s16_x8(x7 + 16, x8 + 16, x9 + 16, 4);
    butterfly_dct_post_s16_x8(x7 + 20, x8 + 20, x9 + 20, 4);
    butterfly_dct_post_s16_x8(x7 + 24, x8 + 24, x9 + 24, 4);
    butterfly_dct_post_s16_x8(x7 + 28, x8 + 28, x9 + 28, 4);
    btf_0112_x8(false, cospi1, x9[31], x9[0], &output[1], &output[63]);
    btf_1003_x8(false, cospi31, x9[30], x9[1], &output[33], &output[31]);
    btf_0112_x8(false, cospi17, x9[29], x9[2], &output[17], &output[47]);
    btf_1003_x8(false, cospi15, x9[28], x9[3], &output[49], &output[15]);
    btf_0112_x8(false, cospi9, x9[27], x9[4], &output[9], &output[55]);
    btf_1003_x8(false, cospi23, x9[26], x9[5], &output[41], &output[23]);
    btf_0112_x8(false, cospi25, x9[25], x9[6], &output[25], &output[39]);
    btf_1003_x8(false, cospi7, x9[24], x9[7], &output[57], &output[7]);
    btf_0112_x8(false, cospi5, x9[23], x9[8], &output[5], &output[59]);
    btf_1003_x8(false, cospi27, x9[22], x9[9], &output[37], &output[27]);
    btf_0112_x8(false, cospi21, x9[21], x9[10], &output[21], &output[43]);
    btf_1003_x8(false, cospi11, x9[20], x9[11], &output[53], &output[11]);
    btf_0112_x8(false, cospi13, x9[19], x9[12], &output[13], &output[51]);
    btf_1003_x8(false, cospi19, x9[18], x9[13], &output[45], &output[19]);
    btf_0112_x8(false, cospi29, x9[17], x9[14], &output[29], &output[35]);
    btf_1003_x8(false, cospi3, x9[16], x9[15], &output[61], &output[3]);

    int16x8_t even[32];
    fdct32_neon(split, even, cos_bit, false);
    for (int k = 0; k < 32; k++) {
        output[2 * k] = even[k];
    }
}

static NOINLINE void fdct8x64_neon(const int16x8_t* input, int16x8_t* output, int cos_bit) {
    fdct8x64_impl(input, output, cos_bit);
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
static NOINLINE void fdct8x64_low_neon(const int16x8_t* input, int16x8_t* output, int bit) {
    int16x8_t all[64];
    fdct8x64_impl(input, all, bit);
    // Only the 64x16 row pass (Q12) has no final shift.
    if (bit == 12) {
        for (int k = 0; k < 32; k++) {
            output[k] = all[k];
        }
    } else {
        for (int k = 0; k < 32; k++) {
            output[k] = vrshrq_n_s16(all[k], 2);
        }
    }
}

// Both 64x64 passes shift by two. A spatial comparison needs only the first 32 outputs.
void svt_fdct64_narrow_neon(const int16_t* input, int16_t* output, int bit, bool low_only) {
    int16x8_t transformed[64];
    if (low_only) {
        fdct8x64_low_neon((const int16x8_t*)input, (int16x8_t*)output, bit);
    } else {
        fdct8x64_neon((const int16x8_t*)input, transformed, bit);
        for (int k = 0; k < 64; k++) {
            vst1q_s16(output + 8 * k, vrshrq_n_s16(transformed[k], 2));
        }
    }
}
#endif

// Column pass (cos_bit 13, then round-shift by 2) of the 8-bit 64x64 DCT_DCT. Writes 4-column groups of 64 rows
// (output[(g * 64 + r) * 4 + c]), the layout of the 32-bit kernel.
void svt_lbd_fdct64x64_col_neon(const int16_t* input, uint32_t stride, int32_t* output) {
    int32x4_t* out = (int32x4_t*)output;
    for (int i = 0; i < 8; i++) {
        int16x8_t buf[64];
        for (int r = 0; r < 64; r++) {
            buf[r] = vld1q_s16(input + r * stride + 8 * i);
        }
        fdct8x64_neon(buf, buf, 13);
        for (int r = 0; r < 64; r++) {
            const int16x8_t v         = vrshrq_n_s16(buf[r], 2);
            out[(2 * i) * 64 + r]     = vmovl_s16(vget_low_s16(v));
            out[(2 * i + 1) * 64 + r] = vmovl_s16(vget_high_s16(v));
        }
    }
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH && !CONFIG_ENABLE_FAST_LBD_TXFM
// For residuals up to 127 in magnitude the column output is bounded by 1437 for
// 16x64 and 32x64, 359 for 64x16 and 718 for 64x32. The row pass reaches at most
// 32512 before the final shift and rectangular normalization.
static AOM_FORCE_INLINE void fdct64_rect(const int16_t* input, int32_t* output, uint32_t stride, int w, int h,
                                         bool packed) {
    const int  oh = packed ? MIN(h, 32) : h, ow = packed ? MIN(w, 32) : w;
    const bool scale = w == 32 || h == 32;
    int16x8_t  middle[256], in[64], out[64];
    for (int x = 0; x < w; x += 8) {
        load_buffer_s16_x8(input + x, stride, in, h);
        if (h == 64) {
            if (packed) {
                fdct8x64_low_neon(in, out, 13);
            } else {
                fdct8x64_neon(in, out, 13);
                for (int r = 0; r < oh; r++) {
                    out[r] = vrshrq_n_s16(out[r], 2);
                }
            }
        } else {
            shift_left_2_s16_x8(in, in, h);
            if (h == 32) {
                if (packed) {
                    fdct32_neon(in, out, 12, false);
                } else {
                    fwd_txfm32x32_neon(in, out, DCT_1D, 12);
                }
            } else {
                fwd_txfm16x16_neon(in, out, DCT_1D, 13);
            }
            shift_right_4_round_s16_x8(out, out, h);
        }
        for (int r = 0; r < oh; r += 8) {
            transpose_arrays_s16_8x8(out + r, middle + (r / 8) * w + x);
        }
    }
    for (int y = 0; y < oh; y += 8) {
        const int16x8_t* row = middle + (y / 8) * w;
        if (w == 64) {
            if (packed) {
                fdct8x64_low_neon(row, out, scale ? 11 : 12);
            } else {
                fdct8x64_neon(row, out, scale ? 11 : 12);
            }
        } else if (w == 32) {
            fwd_txfm32x32_neon(row, out, DCT_1D, 11);
        } else {
            fwd_txfm16x16_neon(row, out, DCT_1D, 12);
        }
        for (int x = 0; x < ow; x += 8) {
            int16x8_t tile[8];
            if (scale) {
                for (int k = 0; k < 8; ++k) {
                    out[x + k] = round_shift_sqrt2_x8(packed && w == 64 ? out[x + k] : vrshrq_n_s16(out[x + k], 2));
                }
            }
            transpose_arrays_s16_8x8(out + x, tile);
            for (int k = 0; k < 8; ++k) {
                int32_t* dst = output + (y + k) * ow + x;
                vst1q_s32(dst, vmovl_s16(vget_low_s16(tile[k])));
                vst1q_s32(dst + 4, vmovl_s16(vget_high_s16(tile[k])));
            }
        }
    }
}

void svt_fdct64_rect_neon(const int16_t* input, int32_t* output, uint32_t stride, int w, int h) {
    fdct64_rect(input, output, stride, w, h, false);
}

static AOM_FORCE_INLINE bool try_fdct64_rect(const int16_t* input, int32_t* output, uint32_t stride, int w, int h) {
    if (!residual_rect_fits(input, stride, w, h, 127)) {
        return false;
    }
    fdct64_rect(input, output, stride, w, h, true);
    return true;
}

bool svt_av1_fdct64_rect_packed_neon(const int16_t* input, int32_t* output, uint32_t stride, TxSize size) {
    switch (size) {
    case TX_16X64:
        return try_fdct64_rect(input, output, stride, 16, 64);
    case TX_32X64:
        return try_fdct64_rect(input, output, stride, 32, 64);
    case TX_64X16:
        return try_fdct64_rect(input, output, stride, 64, 16);
    case TX_64X32:
        return try_fdct64_rect(input, output, stride, 64, 32);
    default:
        return false;
    }
}
#endif

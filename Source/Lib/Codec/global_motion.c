/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "global_motion.h"
#include "utility.h"
#include "corner_detect.h"
#include "corner_match.h"
#include "ransac.h"

#include "enc_warped_motion.h"

// Border over which to compute the global motion
#define ERRORADV_BORDER 0

static const double erroradv_tr[]      = {0.65, 0.50, 0.45};
static const double erroradv_prod_tr[] = {20000, 15000, 14000};

int svt_av1_is_enough_erroradvantage(double best_erroradvantage, int params_cost, int erroradv_type) {
    assert(erroradv_type < GM_ERRORADV_TR_TYPES);
    return best_erroradvantage < erroradv_tr[erroradv_type] &&
        best_erroradvantage * params_cost < erroradv_prod_tr[erroradv_type];
}

static void convert_to_params(const double* params, int32_t* model) {
    int i;
    model[0] = (int32_t)floor(params[0] * (1 << GM_TRANS_PREC_BITS) + 0.5);
    model[1] = (int32_t)floor(params[1] * (1 << GM_TRANS_PREC_BITS) + 0.5);
    model[0] = (int32_t)clamp(model[0], GM_TRANS_MIN, GM_TRANS_MAX) * GM_TRANS_DECODE_FACTOR;
    model[1] = (int32_t)clamp(model[1], GM_TRANS_MIN, GM_TRANS_MAX) * GM_TRANS_DECODE_FACTOR;

    for (i = 2; i < 6; ++i) {
        const int diag_value = ((i == 2 || i == 5) ? (1 << GM_ALPHA_PREC_BITS) : 0);
        model[i]             = (int32_t)floor(params[i] * (1 << GM_ALPHA_PREC_BITS) + 0.5);
        model[i]             = (int32_t)clamp(model[i] - diag_value, GM_ALPHA_MIN, GM_ALPHA_MAX);
        model[i]             = (model[i] + diag_value) * GM_ALPHA_DECODE_FACTOR;
    }
}

static INLINE TransformationType get_wmtype(const WarpedMotionParams* gm) {
    if (gm->wmmat[5] == (1 << WARPEDMODEL_PREC_BITS) && !gm->wmmat[4] && gm->wmmat[2] == (1 << WARPEDMODEL_PREC_BITS) &&
        !gm->wmmat[3]) {
        return ((!gm->wmmat[1] && !gm->wmmat[0]) ? IDENTITY : TRANSLATION);
    }
    if (gm->wmmat[2] == gm->wmmat[5] && gm->wmmat[3] == -gm->wmmat[4]) {
        return ROTZOOM;
    } else {
        return AFFINE;
    }
}

void svt_av1_convert_model_to_params(const double* params, WarpedMotionParams* model) {
    convert_to_params(params, model->wmmat);
    model->wmtype  = get_wmtype(model);
    model->invalid = 0;
}

// Adds some offset to a global motion parameter and handles
// all of the necessary precision shifts, clamping, and
// zero-centering.
static int32_t add_param_offset(int param_index, int32_t param_value, int32_t offset) {
    const int scale_vals[2] = {GM_TRANS_PREC_DIFF, GM_ALPHA_PREC_DIFF};
    const int clamp_vals[2] = {GM_TRANS_MAX, GM_ALPHA_MAX};
    // type of param: 0 - translation, 1 - affine
    const int param_type      = (param_index < 2 ? 0 : 1);
    const int is_one_centered = (param_index == 2 || param_index == 5);

    // Make parameter zero-centered and offset the shift that was done to make
    // it compatible with the warped model
    param_value = (param_value - (is_one_centered << WARPEDMODEL_PREC_BITS)) >> scale_vals[param_type];
    // Add desired offset to the rescaled/zero-centered parameter
    param_value += offset;
    // Clamp the parameter so it does not overflow the number of bits allotted
    // to it in the bitstream
    param_value = (int32_t)clamp(param_value, -clamp_vals[param_type], clamp_vals[param_type]);
    // Rescale the parameter to WARPEDMODEL_PRECISION_BITS so it is compatible
    // with the warped motion library
    param_value *= (1 << scale_vals[param_type]);

    // Undo the zero-centering step if necessary
    return param_value + (is_one_centered << WARPEDMODEL_PREC_BITS);
}

static void force_wmtype(WarpedMotionParams* wm, TransformationType wmtype) {
    switch (wmtype) {
    case IDENTITY:
        wm->wmmat[0] = 0;
        wm->wmmat[1] = 0;
        AOM_FALLTHROUGH_INTENDED;
    case TRANSLATION:
        wm->wmmat[2] = 1 << WARPEDMODEL_PREC_BITS;
        wm->wmmat[3] = 0;
        AOM_FALLTHROUGH_INTENDED;
    case ROTZOOM:
        wm->wmmat[4] = -wm->wmmat[3];
        wm->wmmat[5] = wm->wmmat[2];
        AOM_FALLTHROUGH_INTENDED;
    case AFFINE:
        break;
    default:
        assert(0);
    }
    wm->wmtype = wmtype;
}

int64_t svt_av1_refine_integerized_param(GmControls* gm_ctrls, WarpedMotionParams* wm, TransformationType wmtype,
                                         uint8_t* ref, int r_width, int r_height, int r_stride, uint8_t* dst,
                                         int d_width, int d_height, int d_stride, int n_refinements, uint8_t chess_refn,
                                         int64_t best_frame_error, uint32_t pic_sad, int params_cost) {
    static const int max_trans_model_params[TRANS_TYPES] = {0, 2, 4, 6};
    const int        border                              = ERRORADV_BORDER;
    int              i                                   = 0, p;
    int              n_params                            = max_trans_model_params[wmtype];
    int32_t*         param_mat                           = wm->wmmat;
    int64_t          step_error, best_error;
    int32_t          step;
    int32_t*         param;
    int32_t          curr_param;
    int32_t          best_param;

    force_wmtype(wm, wmtype);
    best_error = svt_av1_warp_error(wm,
                                    ref,
                                    r_width,
                                    r_height,
                                    r_stride,
                                    dst + border * d_stride + border,
                                    border,
                                    border,
                                    d_width - 2 * border,
                                    d_height - 2 * border,
                                    d_stride,
                                    0,
                                    0,
                                    chess_refn,
                                    best_frame_error);
    best_error = AOMMIN(best_error, best_frame_error);
    if (gm_ctrls->rfn_early_exit &&
        !svt_av1_is_enough_erroradvantage((double)best_error / pic_sad, params_cost, GM_ERRORADV_TR_1)) {
        return best_error;
    }
    step = 1 << (5 - 1); //initial step=16
    for (i = 0; i < n_refinements; i++, step >>= 1) {
        for (p = 0; p < n_params; ++p) {
            // Skip searches for parameters that are forced to be 0
            param      = param_mat + p;
            curr_param = *param;
            best_param = curr_param;
            // look to the left
            *param     = add_param_offset(p, curr_param, -step);
            step_error = svt_av1_warp_error(wm,
                                            ref,
                                            r_width,
                                            r_height,
                                            r_stride,
                                            dst + border * d_stride + border,
                                            border,
                                            border,
                                            d_width - 2 * border,
                                            d_height - 2 * border,
                                            d_stride,
                                            0,
                                            0,
                                            chess_refn,
                                            best_error);
            if (step_error < best_error) {
                best_error = step_error;
                best_param = *param;
            }

            // look to the right
            *param     = add_param_offset(p, curr_param, step);
            step_error = svt_av1_warp_error(wm,
                                            ref,
                                            r_width,
                                            r_height,
                                            r_stride,
                                            dst + border * d_stride + border,
                                            border,
                                            border,
                                            d_width - 2 * border,
                                            d_height - 2 * border,
                                            d_stride,
                                            0,
                                            0,
                                            chess_refn,
                                            best_error);
            if (step_error < best_error) {
                best_error = step_error;
                best_param = *param;
            }
            *param = best_param;
        }
    }
    force_wmtype(wm, wmtype);
    wm->wmtype = get_wmtype(wm);
    return best_error;
}

// Generate the corresponding points for the current ref frame. The corners of the current frame are input.
// The function will compute the corners of the ref frame and then generate the correspondence points.
static void correspondence_from_corners(GmControls* gm_ctrls, uint8_t* frm_buffer, int frm_width, int frm_height,
                                        int frm_stride, int* frm_corners, int num_frm_corners, uint8_t* ref,
                                        int ref_stride, Correspondence* correspondences, int* num_correspondences) {
    int ref_corners[2 * MAX_CORNERS];

    int num_ref_corners = svt_av1_fast_corner_detect(
        (unsigned char*)ref, frm_width, frm_height, ref_stride, ref_corners, MAX_CORNERS);

    num_ref_corners = num_ref_corners * gm_ctrls->corners / 4;
    num_frm_corners = num_frm_corners * gm_ctrls->corners / 4;

    // find correspondences between the two images
    *num_correspondences = svt_av1_determine_correspondence(frm_buffer,
                                                            (int*)frm_corners,
                                                            num_frm_corners,
                                                            ref,
                                                            (int*)ref_corners,
                                                            num_ref_corners,
                                                            frm_width,
                                                            frm_height,
                                                            frm_stride,
                                                            ref_stride,
                                                            correspondences,
                                                            gm_ctrls->match_sz);
}

static void correspondence_from_mvs(PictureParentControlSet* pcs, Correspondence* correspondences,
                                    int* num_correspondences, uint8_t list_idx, uint8_t ref_idx) {
    const int level = pcs->gm_ctrls.correspondence_method;
    assert(level < CORNERS);
    const int step      = 64 >> level;
    const int min_log2  = svt_aom_me_min_log2_size(pcs->enable_me_8x8, pcs->enable_me_16x16);
    const int log2_size = AOMMAX(6 - level, min_log2);
    const int shift     = pcs->gm_downsample_level == GM_DOWN ? 1 : pcs->gm_downsample_level == GM_DOWN16 ? 2 : 0;
    const int b64_size  = pcs->scs->b64_size;
    const int cols      = (pcs->aligned_width + b64_size - 1) / b64_size;
    const int rows      = (pcs->aligned_height + b64_size - 1) / b64_size;
    assert(pcs->b64_total_count == cols * rows);

    const int ref   = (list_idx ? pcs->pa_me_data->max_l0 : 0) + ref_idx;
    const int mask  = 1 << (4 * list_idx + ref_idx);
    int       count = 0;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const MeSbResults sb    = svt_aom_me_sb(pcs->pa_me_data, row * cols + col);
            const int         x0    = col * b64_size;
            const int         y0    = row * b64_size;
            const int         x_end = AOMMIN(x0 + 64, pcs->aligned_width);
            const int         y_end = AOMMIN(y0 + 64, pcs->aligned_height);
            for (int y = y0; y < y_end; y += step) {
                for (int x = x0; x < x_end; x += step) {
                    const int pu = svt_aom_me_pu_index(x - x0, y - y0, log2_size);
                    if (svt_aom_me_list(sb, pu)->single_ref_mask & mask) {
                        const Mv        mv    = sb.me_mv_array[pu * pcs->pa_me_data->max_refs + ref];
                        Correspondence* match = &correspondences[count++];
                        match->x              = x >> shift;
                        match->y              = y >> shift;
                        match->rx             = (x + mv.x) >> shift;
                        match->ry             = (y + mv.y) >> shift;
                    }
                }
            }
        }
    }
    *num_correspondences = count;
}

// Generate the corresponding points for the current ref frame. The corners of the current frame are input.
// The function will compute the corners of the ref frame and then generate the correspondence points.
void gm_compute_correspondence(PictureParentControlSet* pcs, uint8_t* frm_buffer, int frm_width, int frm_height,
                               int frm_stride, int* frm_corners, int num_frm_corners, uint8_t* ref, int ref_stride,
                               Correspondence* correspondences, int* num_correspondences, uint8_t list_idx,
                               uint8_t ref_idx) {
    if (pcs->gm_ctrls.correspondence_method == CORNERS) {
        correspondence_from_corners(&pcs->gm_ctrls,
                                    frm_buffer,
                                    frm_width,
                                    frm_height,
                                    frm_stride,
                                    frm_corners,
                                    num_frm_corners,
                                    ref,
                                    ref_stride,
                                    correspondences,
                                    num_correspondences);
    } else {
        assert(pcs->gm_ctrls.correspondence_method <= MV_8x8 && pcs->gm_ctrls.correspondence_method >= MV_64x64);
        correspondence_from_mvs(pcs, correspondences, num_correspondences, list_idx, ref_idx);
    }
}

// Take the input correspondences and determine the params for the gm type via ransac
void determine_gm_params(TransformationType type, MotionModel* params_by_motion, int num_motions,
                         Correspondence* correspondences, int num_correspondences) {
    bool mem_alloc_failed;
    svt_aom_ransac(correspondences, num_correspondences, type, params_by_motion, num_motions, &mem_alloc_failed);
}

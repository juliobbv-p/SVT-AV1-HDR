/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include "mcomp.h"
#include "mv.h"
#include "av1_common.h"
#include "coding_unit.h"
#include "block_structures.h"
#include "av1me.h"
#include "aom_dsp_rtcd.h"
#include "rd_cost.h"
#include "filter.h"
#include "inter_prediction.h"

// =============================================================================
//  Subpixel Motion Search: Translational
// =============================================================================
#define INIT_SUBPEL_STEP_SIZE (4)

#if EN_AVX512_SUPPORT
void svt_aom_sub_pixel_variance_cross_half_avx512(const uint8_t* ref, int ref_stride, const uint8_t* src,
                                                  int src_stride, int w, int h, uint32_t var[4], uint32_t sse[4]);
#endif

/*
 * To avoid the penalty for crossing cache-line read, preload the reference
 * area in a small buffer, which is aligned to make sure there won't be crossing
 * cache-line read while reading from this buffer. This reduced the cpu
 * cycles spent on reading ref data in sub-pixel filter functions.
 * TODO: Currently, since sub-pixel search range here is -3 ~ 3, copy 22 rows x
 * 32 cols area that is enough for 16x16 macroblock. Later, for SPLITMV, we
 * could reduce the area.
 */

// Returns the subpel offset used by various subpel variance functions [m]sv[a]f
static INLINE int svt_get_subpel_part(int x) {
    return x & 7;
}

// Gets the address of the ref buffer at subpel location (r, c), rounded to the
// nearest fullpel precision toward - \infty

static INLINE const uint8_t* svt_get_buf_from_mv(const struct svt_buf_2d* buf, const Mv mv) {
    const int offset = (mv.y >> 3) * buf->stride + (mv.x >> 3);
    return &buf->buf[offset];
}

#if defined(ARCH_AARCH64)
// Give the quarter-pel phases separate slots. Other phases can evict them,
// so compare the full horizontal position on lookup.
#define SUBPEL_CACHE_SLOTS 3
#define SUBPEL_CACHE_PAD 4
#define SUBPEL_CACHE_ROWS (64 + 8 + 2 * SUBPEL_CACHE_PAD + 4)
#define SUBPEL_CACHE_STRIDE 72

typedef struct {
    int x; // horizontal position in eighths
    int first_row; // reference row at the start of the buffer
    int valid_start, valid_end; // reference rows already filtered, [valid_start, valid_end)
} SubpelColumn;

typedef struct SubpelFilterCache {
    int          pair_center; // full-pel center in eighths, or INT_MAX
    SubpelColumn columns[SUBPEL_CACHE_SLOTS];
    DECLARE_ALIGNED(16, uint8_t, filtered_rows[SUBPEL_CACHE_SLOTS][SUBPEL_CACHE_ROWS * SUBPEL_CACHE_STRIDE]);
} SubpelFilterCache;

static inline const InterpFilterParams* subpel_search_filter(int subpel_search) {
    switch (subpel_search) {
    case USE_2_TAPS:
        return &av1_interp_filter_params_list[BILINEAR];
    case USE_4_TAPS:
        return &av1_interp_4tap[EIGHTTAP_REGULAR];
    default:
        assert(subpel_search == USE_8_TAPS);
        return &av1_interp_filter_params_list[EIGHTTAP_REGULAR];
    }
}

static INLINE void subpel_filter_rows(const uint8_t* src, int stride, uint8_t* dst, const int16_t* kernel, int w, int h,
                                      bool pair) {
    svt_aom_convolve8_horiz(src, stride, dst, SUBPEL_CACHE_STRIDE, kernel, 16, NULL, -1, w, h);
    if (pair) {
        // The left and right half-pel predictors differ by one column. Overlap the last load
        // to stay within the right predictor.
        svt_aom_convolve8_horiz(src + w - 7, stride, dst + w - 7, SUBPEL_CACHE_STRIDE, kernel, 16, NULL, -1, 8, h);
    }
}

static const uint8_t* subpel_get_filtered_rows(SubpelFilterCache* cache, const struct svt_buf_2d* ref, Mv mv, int w,
                                               int h, const int16_t* kernel_x, int above, int below) {
    const int      row   = mv.y >> 3;
    const int      start = row - above, end = row + h + below;
    const bool     right  = mv.x - 4 == cache->pair_center;
    const int      x      = mv.x - 8 * right;
    const bool     pair   = x + 4 == cache->pair_center;
    const int      slot   = ((x & 7) * SUBPEL_CACHE_SLOTS) >> 3;
    SubpelColumn*  col    = &cache->columns[slot];
    uint8_t* const buf    = cache->filtered_rows[slot];
    const int      stride = ref->stride;
    const uint8_t* src    = ref->buf + (x >> 3);

    // Horizontal kernels can write a final group of four rows.
    if (col->x != x || start < col->first_row || end > col->first_row + SUBPEL_CACHE_ROWS - 4) {
        *col = (SubpelColumn){x, start - SUBPEL_CACHE_PAD, start, end};
        subpel_filter_rows(
            src + start * stride, stride, buf + SUBPEL_CACHE_PAD * SUBPEL_CACHE_STRIDE, kernel_x, w, end - start, pair);
    } else {
        if (start < col->valid_start) {
            subpel_filter_rows(src + start * stride,
                               stride,
                               buf + (start - col->first_row) * SUBPEL_CACHE_STRIDE,
                               kernel_x,
                               w,
                               col->valid_start - start,
                               pair);
            col->valid_start = start;
        }
        if (end > col->valid_end) {
            // Round backwards into known rows to avoid reading below the request.
            const int n     = (end - col->valid_end + 3) & ~3;
            const int first = AOMMAX(end - n, col->valid_start);
            subpel_filter_rows(src + first * stride,
                               stride,
                               buf + (first - col->first_row) * SUBPEL_CACHE_STRIDE,
                               kernel_x,
                               w,
                               end - first,
                               pair);
            col->valid_end = end;
        }
    }
    return buf + (row - col->first_row) * SUBPEL_CACHE_STRIDE + right;
}
#endif

// Each round moves at most twice per axis, or 2 * (4 + 2 + 1) eighths in total.
// Allow two pixels for bilinear filtering and two more for the six-tap filter.
static bool subpel_constant_reference(const SUBPEL_SEARCH_VAR_PARAMS* vp, const SubpelMvLimits* limits, Mv start,
                                      int pad) {
    if (((start.x | start.y) & 7) || start.x - 8 * pad < limits->col_min || start.x + 8 * pad > limits->col_max ||
        start.y - 8 * pad < limits->row_min || start.y + 8 * pad > limits->row_max) {
        return false;
    }
    const svt_buf_2d* ref   = vp->ms_buffers.ref;
    const uint8_t*    top   = svt_get_buf_from_mv(ref, start) - pad * (ref->stride + 1);
    const int         width = vp->w + 2 * pad;
    if (memcmp(top, top + 1, width - 1)) {
        return false;
    }
    for (int y = 1; y < vp->h + 2 * pad; ++y) {
        if (memcmp(top, top + y * ref->stride, width)) {
            return false;
        }
    }
    return true;
}

// Calculates the variance of prediction residue.
static AOM_FORCE_INLINE int svt_upsampled_pref_error(MacroBlockD* xd, const struct AV1Common* const cm, Mv this_mv,
                                                     const SUBPEL_SEARCH_VAR_PARAMS* var_params) {
    if (var_params->constant_reference) {
        return 0;
    }
    const AomVarianceFnPtr*  vfp                = var_params->vfp;
    const SUBPEL_SEARCH_TYPE subpel_search_type = var_params->subpel_search_type;

    const MSBuffers* ms_buffers  = &var_params->ms_buffers;
    const uint8_t*   src         = ms_buffers->src->buf;
    const uint8_t*   ref         = svt_get_buf_from_mv(ms_buffers->ref, this_mv);
    const int        src_stride  = ms_buffers->src->stride;
    const int        ref_stride  = ms_buffers->ref->stride;
    const int        w           = var_params->w;
    const int        h           = var_params->h;
    const int        subpel_x_q3 = svt_get_subpel_part(this_mv.x);
    const int        subpel_y_q3 = svt_get_subpel_part(this_mv.y);
    unsigned int     sse;
#if defined(ARCH_AARCH64)
    if (var_params->horiz_cache) {
        const InterpFilterParams* filter = subpel_search_filter(subpel_search_type);
        const uint8_t*            rows   = ref;
        int                       stride = ref_stride;
        if (subpel_x_q3) {
            const int16_t* kernel_x = av1_get_interp_filter_subpel_kernel(*filter, subpel_x_q3 << 1);
            const int      above    = subpel_y_q3 ? (filter->taps >> 1) - 1 : 0;
            const int      below    = subpel_y_q3 ? filter->taps - 1 - above : 0;
            rows                    = subpel_get_filtered_rows(
                var_params->horiz_cache, ms_buffers->ref, this_mv, w, h, kernel_x, above, below);
            stride = SUBPEL_CACHE_STRIDE;
        }
        if (!subpel_y_q3) {
            return vfp->vf(rows, stride, src, src_stride, &sse);
        }
        const int16_t* kernel_y = av1_get_interp_filter_subpel_kernel(*filter, subpel_y_q3 << 1);
#if HAVE_NEON_DOTPROD
        if (w >= 16 && subpel_search_type == USE_8_TAPS && subpel_y_q3 >= 2 && subpel_y_q3 <= 6 &&
            svt_aom_variance16x16 == svt_aom_variance16x16_neon_dotprod) {
            return svt_aom_variance_vert_6tap_neon_dotprod(rows, stride, src, src_stride, w, h, kernel_y);
        }
#endif
        DECLARE_ALIGNED(16, uint8_t, pred[64 * 64]);
        svt_aom_convolve8_vert(rows, stride, pred, w, NULL, -1, kernel_y, 16, w, h);
        return vfp->vf(pred, w, src, src_stride, &sse);
    }
#endif
    DECLARE_ALIGNED(16, uint8_t, pred[MAX_SB_SQUARE]);
    svt_aom_upsampled_pred(
        xd, cm, xd->mi_row, xd->mi_col, pred, w, h, subpel_x_q3, subpel_y_q3, ref, ref_stride, subpel_search_type);
    return vfp->vf(pred, w, src, src_stride, &sse);
}

// Estimates the variance of prediction residue using bilinear filter for fast
// search.
static INLINE int svt_estimated_pref_error(Mv this_mv, const SUBPEL_SEARCH_VAR_PARAMS* var_params) {
    if (var_params->constant_reference) {
        return 0;
    }
    const AomVarianceFnPtr* vfp = var_params->vfp;

    const MSBuffers* ms_buffers = &var_params->ms_buffers;
    const uint8_t*   src        = ms_buffers->src->buf;
    const uint8_t*   ref        = svt_get_buf_from_mv(ms_buffers->ref, this_mv);
    const int        src_stride = ms_buffers->src->stride;
    const int        ref_stride = ms_buffers->ref->stride;

    const int subpel_x_q3 = svt_get_subpel_part(this_mv.x);
    const int subpel_y_q3 = svt_get_subpel_part(this_mv.y);

    unsigned int sse;
    return vfp->svf(ref, ref_stride, subpel_x_q3, subpel_y_q3, src, src_stride, &sse);
}

// Estimates whether this_mv is better than best_mv. This function incorporates
// both prediction error and residue into account. It is suffixed "fast" because
// it uses bilinear filter to estimate the prediction. pre_mse: precomputed prediction error, or NULL.
static AOM_FORCE_INLINE unsigned int check_better_fast_in_range(Mv this_mv, Mv* best_mv,
                                                                const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                                const svt_mv_cost_param*        mv_cost_params,
                                                                unsigned int* besterr, int* distortion,
                                                                const uint32_t* pre_mse) {
    unsigned int cost;
    int          thismse;
    cost = svt_aom_fp_mv_err_cost(this_mv, mv_cost_params);
    if (mv_cost_params->mv_cost_type == MV_COST_OPT) {
        int64_t bestcost = *distortion + cost;
        if (bestcost > (((int64_t)*besterr * (int64_t)mv_cost_params->early_exit_th) / 1000)) {
            return (uint32_t)bestcost;
        }
    }
    thismse = pre_mse ? (int)*pre_mse : svt_estimated_pref_error(this_mv, var_params);
    cost += thismse;
    uint64_t biased_cost = cost;
    if (var_params->bias_fp && best_mv->x % 8 == 0 && best_mv->y % 8 == 0) {
        biased_cost = ((uint64_t)cost * var_params->bias_fp) / 100;
    }
    if (biased_cost < *besterr) {
        *besterr    = cost;
        *best_mv    = this_mv;
        *distortion = thismse;
    }
    return cost;
}

static INLINE unsigned int svt_check_better_fast(Mv this_mv, Mv* best_mv, const SubpelMvLimits* mv_limits,
                                                 const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                 const svt_mv_cost_param* mv_cost_params, unsigned int* besterr,
                                                 int* distortion) {
    if (svt_av1_is_subpelmv_in_range(mv_limits, this_mv)) {
        return check_better_fast_in_range(this_mv, best_mv, var_params, mv_cost_params, besterr, distortion, NULL);
    }
    return INT_MAX;
}

// Checks whether this_mv is better than best_mv. This function incorporates
// both prediction error and residue into account.
static AOM_FORCE_INLINE unsigned int subpel_cost(Mv this_mv, Mv* best_mv, const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                 const svt_mv_cost_param* mv_cost_params, unsigned int* besterr,
                                                 unsigned int variance) {
    const unsigned int cost        = svt_aom_fp_mv_err_cost(this_mv, mv_cost_params) + variance;
    uint64_t           biased_cost = cost;
    if (var_params->bias_fp && best_mv->x % 8 == 0 && best_mv->y % 8 == 0) {
        biased_cost = ((uint64_t)cost * var_params->bias_fp) / 100;
    }
    if (biased_cost < *besterr) {
        *besterr = cost;
        *best_mv = this_mv;
    }
    return cost;
}

static AOM_FORCE_INLINE unsigned int svt_check_better(MacroBlockD* xd, const struct AV1Common* const cm, Mv this_mv,
                                                      Mv* best_mv, const SubpelMvLimits* mv_limits,
                                                      const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                      const svt_mv_cost_param* mv_cost_params, unsigned int* besterr) {
    if (!svt_av1_is_subpelmv_in_range(mv_limits, this_mv)) {
        return INT_MAX;
    }
    return subpel_cost(
        this_mv, best_mv, var_params, mv_cost_params, besterr, svt_upsampled_pref_error(xd, cm, this_mv, var_params));
}

static INLINE Mv get_best_diag_step(int step_size, unsigned int left_cost, unsigned int right_cost,
                                    unsigned int up_cost, unsigned int down_cost) {
    const Mv diag_step = {
        {left_cost <= right_cost ? -step_size : step_size, up_cost <= down_cost ? -step_size : step_size}};

    return diag_step;
}

static AOM_FORCE_INLINE Mv svt_first_level_check(MacroBlockD* xd, const struct AV1Common* const cm, const Mv this_mv,
                                                 Mv* best_mv, const int hstep, const SubpelMvLimits* mv_limits,
                                                 const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                 const svt_mv_cost_param* mv_cost_params, unsigned int* besterr) {
    const Mv left_mv   = {{this_mv.x - hstep, this_mv.y}};
    const Mv right_mv  = {{this_mv.x + hstep, this_mv.y}};
    const Mv top_mv    = {{this_mv.x, this_mv.y - hstep}};
    const Mv bottom_mv = {{this_mv.x, this_mv.y + hstep}};

#if defined(ARCH_AARCH64) && HAVE_NEON_DOTPROD
    // Preserve the integer MV bias and the order of comparisons.
    SubpelFilterCache* cache = var_params->horiz_cache;
    const bool pair = hstep == 4 && cache && !var_params->constant_reference && !((this_mv.x | this_mv.y) & 7) &&
        var_params->w >= 16 && var_params->subpel_search_type == USE_8_TAPS &&
        svt_aom_variance16x16 == svt_aom_variance16x16_neon_dotprod &&
        svt_av1_is_subpelmv_in_range(mv_limits, left_mv) && svt_av1_is_subpelmv_in_range(mv_limits, right_mv) &&
        svt_av1_is_subpelmv_in_range(mv_limits, top_mv) && svt_av1_is_subpelmv_in_range(mv_limits, bottom_mv);
    if (pair) {
        cache->pair_center = this_mv.x;
    }
#endif

    const unsigned int left = svt_check_better(
        xd, cm, left_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);
    const unsigned int right = svt_check_better(
        xd, cm, right_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);
    unsigned int up, down;
#if defined(ARCH_AARCH64) && HAVE_NEON_DOTPROD
    if (pair) {
        const MSBuffers* ms = &var_params->ms_buffers;
        uint32_t         var[2];
        svt_aom_variance_halfpel_pair_neon_dotprod(svt_get_buf_from_mv(ms->ref, this_mv),
                                                   ms->ref->stride,
                                                   ms->src->buf,
                                                   ms->src->stride,
                                                   var_params->w,
                                                   var_params->h,
                                                   var);
        up   = subpel_cost(top_mv, best_mv, var_params, mv_cost_params, besterr, var[0]);
        down = subpel_cost(bottom_mv, best_mv, var_params, mv_cost_params, besterr, var[1]);
    } else
#endif
    {
        up   = svt_check_better(xd, cm, top_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);
        down = svt_check_better(xd, cm, bottom_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);
    }

    const Mv diag_step = get_best_diag_step(hstep, left, right, up, down);
    const Mv diag_mv   = {{this_mv.x + diag_step.x, this_mv.y + diag_step.y}};

    // Check the diagonal direction with the best mv
    svt_check_better(xd, cm, diag_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);

    return diag_step;
}

// A newer version of second level check that gives better quality.
// TODO(chiyotsai@google.com): evaluate this on subpel_search_types different
// from av1_find_best_sub_pixel_tree
static AOM_FORCE_INLINE void svt_second_level_check_v2(MacroBlockD* xd, const struct AV1Common* const cm,
                                                       const Mv this_mv, Mv diag_step, Mv* best_mv,
                                                       const SubpelMvLimits*           mv_limits,
                                                       const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                       const svt_mv_cost_param* mv_cost_params, unsigned int* besterr) {
    assert(best_mv->y == this_mv.y + diag_step.y || best_mv->x == this_mv.x + diag_step.x);
    if (CHECK_MV_EQUAL(this_mv, *best_mv)) {
        return;
    } else if (this_mv.y == best_mv->y) {
        // Search away from diagonal step since diagonal search did not provide any
        // improvement
        diag_step.y *= -1;
    } else if (this_mv.x == best_mv->x) {
        diag_step.x *= -1;
    }

    const Mv row_bias_mv  = {{best_mv->x, best_mv->y + diag_step.y}};
    const Mv col_bias_mv  = {{best_mv->x + diag_step.x, best_mv->y}};
    const Mv diag_bias_mv = {{best_mv->x + diag_step.x, best_mv->y + diag_step.y}};

    // svt_check_better only lowers *besterr on an improvement, so a drop across
    // the two probes is equivalent to "a better mv was found".
    const unsigned int besterr_before = *besterr;
    svt_check_better(xd, cm, row_bias_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);
    svt_check_better(xd, cm, col_bias_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);

    // Do an additional search if the second iteration gives a better mv
    // cppcheck misses that svt_check_better() writes *besterr through the pointer
    // cppcheck-suppress knownConditionTrueFalse
    if (*besterr < besterr_before) {
        svt_check_better(xd, cm, diag_bias_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr);
    }
}

static INLINE unsigned center_variance(const ModeDecisionContext* ctx, Mv mv,
                                       const SUBPEL_MOTION_SEARCH_PARAMS* params) {
    uint32_t var, sse;
    if (ctx) {
        const int              list = params->list_idx;
        const int              ref  = params->ref_idx;
        const MvReferenceFrame rf   = svt_get_ref_frame_type(list, ref);
        if ((ctx->fp_mvp_valid_mask & (1 << rf)) &&
            mv.as_int == ctx->mvp_array[list][ref][ctx->best_fp_mvp_idx[list][ref]].as_int) {
            return ctx->best_fp_mvp_dist[list][ref];
        }
        if (get_pd0_fullpel_var(ctx, rf, mv, &var, &sse)) {
            return var;
        }
    }
    const SUBPEL_SEARCH_VAR_PARAMS* p  = &params->var_params;
    const MSBuffers*                ms = &p->ms_buffers;
    return p->vfp->vf(svt_get_buf_from_mv(ms->ref, mv), ms->ref->stride, ms->src->buf, ms->src->stride, &sse);
}

static INLINE unsigned center_error(const ModeDecisionContext* ctx, Mv mv, const SUBPEL_MOTION_SEARCH_PARAMS* params,
                                    int* distortion) {
    const unsigned var = center_variance(ctx, mv, params);
    *distortion        = (int)var;
    return var + svt_aom_fp_mv_err_cost(mv, &params->mv_cost_params);
}

// Searches the four cardinal direction for a better mv, then follows up with a
// search in the best quadrant. This uses bilinear filter to speed up the
// calculation.
static AOM_FORCE_INLINE Mv first_level_check_fast(const Mv this_mv, Mv* best_mv, int hstep,
                                                  const SubpelMvLimits*           mv_limits,
                                                  const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                  const svt_mv_cost_param* mv_cost_params, unsigned int* besterr,
                                                  unsigned int orgerr, int* distortion) {
    // Check the four cardinal directions
    const Mv     left_mv   = {{this_mv.x - hstep, this_mv.y}};
    const Mv     right_mv  = {{this_mv.x + hstep, this_mv.y}};
    const Mv     top_mv    = {{this_mv.x, this_mv.y - hstep}};
    const Mv     bottom_mv = {{this_mv.x, this_mv.y + hstep}};
    unsigned int left, right, up, down;
#if EN_AVX512_SUPPORT
    const int w = var_params->w;
    const int h = var_params->h;
    // Half-pel cross around a full-pel centre: all four bilinear errors in one pass
    if (!var_params->constant_reference && svt_aom_use_avx512 && hstep == 4 && !(this_mv.x & 7) && !(this_mv.y & 7) &&
        (w == 16 || w == 32 || w == 64) && h >= 8 && h <= 64 && svt_av1_is_subpelmv_in_range(mv_limits, left_mv) &&
        svt_av1_is_subpelmv_in_range(mv_limits, right_mv) && svt_av1_is_subpelmv_in_range(mv_limits, top_mv) &&
        svt_av1_is_subpelmv_in_range(mv_limits, bottom_mv)) {
        const MSBuffers* ms_buffers = &var_params->ms_buffers;
        uint32_t         var[4], sse[4];
        svt_aom_sub_pixel_variance_cross_half_avx512(svt_get_buf_from_mv(ms_buffers->ref, this_mv),
                                                     ms_buffers->ref->stride,
                                                     ms_buffers->src->buf,
                                                     ms_buffers->src->stride,
                                                     w,
                                                     h,
                                                     var,
                                                     sse);
        left  = check_better_fast_in_range(left_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[0]);
        right = check_better_fast_in_range(right_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[1]);
        up    = check_better_fast_in_range(top_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[2]);
        down = check_better_fast_in_range(bottom_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[3]);
    } else
#endif
#if defined(ARCH_AARCH64) && HAVE_NEON_DOTPROD
        if (!var_params->constant_reference &&
            ((hstep == 4 && !((this_mv.x | this_mv.y) & 7)) || (hstep == 2 && !((this_mv.x | this_mv.y) & 3))) &&
            (var_params->w == 8 || var_params->w == 16 || var_params->w == 32 || var_params->w == 64) &&
            var_params->h <= 64 && svt_aom_variance16x16 == svt_aom_variance16x16_neon_dotprod &&
            svt_av1_is_subpelmv_in_range(mv_limits, left_mv) && svt_av1_is_subpelmv_in_range(mv_limits, right_mv) &&
            svt_av1_is_subpelmv_in_range(mv_limits, top_mv) && svt_av1_is_subpelmv_in_range(mv_limits, bottom_mv)) {
        const MSBuffers* ms_buffers = &var_params->ms_buffers;
        uint32_t         var[4];
        svt_aom_sub_pixel_variance_cross_neon_dotprod(svt_get_buf_from_mv(ms_buffers->ref, this_mv),
                                                      ms_buffers->ref->stride,
                                                      this_mv.x & 7,
                                                      this_mv.y & 7,
                                                      ms_buffers->src->buf,
                                                      ms_buffers->src->stride,
                                                      var_params->w,
                                                      var_params->h,
                                                      var,
                                                      hstep);
        left  = check_better_fast_in_range(left_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[0]);
        right = check_better_fast_in_range(right_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[1]);
        up    = check_better_fast_in_range(top_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[2]);
        down = check_better_fast_in_range(bottom_mv, best_mv, var_params, mv_cost_params, besterr, distortion, &var[3]);
    } else
#endif
    {
        left  = svt_check_better_fast(left_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
        right = svt_check_better_fast(right_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
        up    = svt_check_better_fast(top_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
        down  = svt_check_better_fast(bottom_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
    }

    const Mv diag_step = get_best_diag_step(hstep, left, right, up, down);
    const Mv diag_mv   = {{this_mv.x + diag_step.x, this_mv.y + diag_step.y}};
    if (*besterr >= orgerr) {
        return diag_step;
    }
    // Check the diagonal direction with the best mv
    svt_check_better_fast(diag_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);

    return diag_step;
}

// Performs a following up search after first_level_check_fast is called. This
// performs two extra chess pattern searches in the best quadrant.
static AOM_FORCE_INLINE void second_level_check_fast(const Mv this_mv, const Mv diag_step, Mv* best_mv, int hstep,
                                                     const SubpelMvLimits*           mv_limits,
                                                     const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                     const svt_mv_cost_param* mv_cost_params, unsigned int* besterr,
                                                     int* distortion) {
    assert(diag_step.y == hstep || diag_step.y == -hstep);
    assert(diag_step.x == hstep || diag_step.x == -hstep);
    const int tr = this_mv.y;
    const int tc = this_mv.x;
    const int br = best_mv->y;
    const int bc = best_mv->x;
    if (tr != br && tc != bc) {
        assert(diag_step.x == bc - tc);
        assert(diag_step.y == br - tr);
        const Mv chess_mv_1 = {{bc + diag_step.x, br}};
        const Mv chess_mv_2 = {{bc, br + diag_step.y}};
        svt_check_better_fast(chess_mv_1, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
        svt_check_better_fast(chess_mv_2, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
    } else if (tr == br && tc != bc) {
        assert(diag_step.x == bc - tc);
        // Continue searching in the best direction
        const Mv bottom_long_mv = {{bc + diag_step.x, br + hstep}};
        const Mv top_long_mv    = {{bc + diag_step.x, br - hstep}};
        svt_check_better_fast(bottom_long_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
        svt_check_better_fast(top_long_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);

        // Search in the direction opposite of the best quadrant
        const Mv rev_mv = {{bc, br - diag_step.y}};
        svt_check_better_fast(rev_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
    } else if (tr != br && tc == bc) {
        assert(diag_step.y == br - tr);
        // Continue searching in the best direction
        const Mv right_long_mv = {{bc + hstep, br + diag_step.y}};
        const Mv left_long_mv  = {{bc - hstep, br + diag_step.y}};
        svt_check_better_fast(right_long_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
        svt_check_better_fast(left_long_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);

        // Search in the direction opposite of the best quadrant
        const Mv rev_mv = {{bc - diag_step.x, br}};
        svt_check_better_fast(rev_mv, best_mv, mv_limits, var_params, mv_cost_params, besterr, distortion);
    }
}

// Combines first level check and second level check when applicable. This first
// searches the four cardinal directions, and perform several
// diagonal/chess-pattern searches in the best quadrant.
static AOM_FORCE_INLINE void two_level_checks_fast(const Mv this_mv, Mv* best_mv, int hstep,
                                                   const SubpelMvLimits*           mv_limits,
                                                   const SUBPEL_SEARCH_VAR_PARAMS* var_params,
                                                   const svt_mv_cost_param* mv_cost_params, unsigned int* besterr,
                                                   unsigned int orgerr, int* distortion, int iters) {
    const Mv diag_step = first_level_check_fast(
        this_mv, best_mv, hstep, mv_limits, var_params, mv_cost_params, besterr, orgerr, distortion);
    if (*besterr < orgerr && iters > 1) {
        second_level_check_fast(
            this_mv, diag_step, best_mv, hstep, mv_limits, var_params, mv_cost_params, besterr, distortion);
    }
}

extern const uint8_t svt_aom_eb_av1_var_offs[MAX_SB_SIZE];

int svt_av1_find_best_sub_pixel_tree_pruned(void* ictx, MacroBlockD* xd, const struct AV1Common* const cm,
                                            SUBPEL_MOTION_SEARCH_PARAMS* ms_params, Mv start_mv, Mv* bestmv,
                                            BlockSize bsize) {
    const int                       allow_hp       = ms_params->allow_hp;
    const int                       forced_stop    = ms_params->forced_stop;
    const int                       iters_per_step = ms_params->iters_per_step;
    const SubpelMvLimits*           mv_limits      = &ms_params->mv_limits;
    const svt_mv_cost_param*        mv_cost_params = &ms_params->mv_cost_params;
    const SUBPEL_SEARCH_VAR_PARAMS* var_params     = &ms_params->var_params;
    int                             hstep          = INIT_SUBPEL_STEP_SIZE; // Step size, initialized to 4/8=1/2 pel
    unsigned int                    besterr;
    unsigned int                    org_error;
    int                             distortion_storage = 0;
    int*                            distortion         = &distortion_storage;
    *bestmv                                            = start_mv;

    (void)xd;
    (void)cm;
    besterr = center_error(ictx, *bestmv, ms_params, distortion);
    if (ictx != NULL && ms_params->search_stage == SPEL_ME) {
        ModeDecisionContext* ctx                                 = (ModeDecisionContext*)ictx;
        ctx->fp_me_dist[ms_params->list_idx][ms_params->ref_idx] = besterr;
    }

    const uint32_t th_normalizer = var_params->w * var_params->h * ms_params->abs_th_mult;
    if (!besterr || besterr < th_normalizer) {
        return besterr;
    }
    // How many steps to take. A round of 0 means fullpel search only, 1 means
    // half-pel, and so on.
    const int round = AOMMIN(FULL_PEL - forced_stop, 3 - !allow_hp);

    // If forced_stop is FULL_PEL, return.
    if (!round) {
        return besterr;
    }
    // Exit subpel search if the variance of the full-pel predicted samples is low (i.e. where likely interpolation will not modify the integer samples)
    if (ms_params->pred_variance_th) {
        const MSBuffers*   ms_buffers = &var_params->ms_buffers;
        const uint8_t*     ref        = svt_get_buf_from_mv(ms_buffers->ref, *bestmv);
        unsigned int       sse;
        const unsigned int var = var_params->vfp->vf(ref, ms_buffers->ref->stride, svt_aom_eb_av1_var_offs, 0, &sse);
        int                block_var = ROUND_POWER_OF_TWO(var, eb_num_pels_log2_lookup[bsize]);

        if (block_var < ms_params->pred_variance_th) {
            return besterr;
        }
    }
    // For an exact match on a constant reference only the MV cost can change.
    ms_params->var_params.constant_reference = *distortion == 0 &&
        subpel_constant_reference(var_params, mv_limits, start_mv, 2);
    if (ms_params->skip_diag_refinement >= 4) {
        org_error = 0;
    } else {
        unsigned int demo = ms_params->skip_diag_refinement >= 2
            ? ((var_params->w >= 64 || var_params->h >= 64) ? 2 : 1)
            : 1;
        org_error         = ms_params->skip_diag_refinement ? besterr / demo : INT_MAX;
    }
    for (int iter = 0; iter < round; ++iter) {
        unsigned int prev_besterr = besterr;
        two_level_checks_fast(start_mv,
                              bestmv,
                              hstep,
                              mv_limits,
                              var_params,
                              mv_cost_params,
                              &besterr,
                              org_error,
                              distortion,
                              iters_per_step);
        hstep >>= 1;
        start_mv = *bestmv;
        if (ms_params->skip_diag_refinement && iter < QUARTER_PEL) {
            org_error = MIN(org_error, besterr);
        }
        int32_t deviation = (int32_t)((((int64_t)MAX(besterr, 1) - (int64_t)MAX(prev_besterr, 1)) * 100) /
                                      (int64_t)MAX(prev_besterr, 1));
        if (deviation >= ms_params->round_dev_th) {
            return besterr;
        }
    }
    return besterr;
}

static int find_best_sub_pixel_tree(void* ictx, MacroBlockD* xd, const struct AV1Common* const cm,
                                    SUBPEL_MOTION_SEARCH_PARAMS* ms_params, Mv start_mv, Mv* bestmv, BlockSize bsize);

int svt_av1_find_best_sub_pixel_tree(void* ictx, MacroBlockD* xd, const struct AV1Common* const cm,
                                     SUBPEL_MOTION_SEARCH_PARAMS* ms_params, Mv start_mv, Mv* bestmv, BlockSize bsize) {
    ms_params->var_params.horiz_cache = NULL;
#if defined(ARCH_AARCH64)
    SubpelFilterCache horiz_cache;

    const SUBPEL_SEARCH_VAR_PARAMS* vp = &ms_params->var_params;
    if (svt_aom_upsampled_pred == svt_aom_upsampled_pred_neon && vp->w >= 4 && vp->w <= 64 && vp->h >= 4 &&
        vp->h <= 64) {
        horiz_cache.pair_center = INT_MAX;
        for (int i = 0; i < SUBPEL_CACHE_SLOTS; i++) {
            horiz_cache.columns[i].x = INT_MAX;
        }
        ms_params->var_params.horiz_cache = &horiz_cache;
    }
#endif
    const int ret = find_best_sub_pixel_tree(ictx, xd, cm, ms_params, start_mv, bestmv, bsize);

    ms_params->var_params.horiz_cache = NULL;
    return ret;
}

static int find_best_sub_pixel_tree(void* ictx, MacroBlockD* xd, const struct AV1Common* const cm,
                                    SUBPEL_MOTION_SEARCH_PARAMS* ms_params, Mv start_mv, Mv* bestmv, BlockSize bsize) {
    ModeDecisionContext* ctx            = (ModeDecisionContext*)ictx;
    const int            allow_hp       = ms_params->allow_hp;
    const int            forced_stop    = ms_params->forced_stop;
    const int            iters_per_step = ms_params->iters_per_step;

    svt_mv_cost_param*              mv_cost_params = &ms_params->mv_cost_params;
    const SUBPEL_SEARCH_VAR_PARAMS* var_params     = &ms_params->var_params;
    const SubpelMvLimits*           mv_limits      = &ms_params->mv_limits;

    // How many steps to take. A round of 0 means fullpel search only, 1 means
    // half-pel, and so on.
    int round = AOMMIN(FULL_PEL - forced_stop, 3 - !allow_hp);
    int hstep = INIT_SUBPEL_STEP_SIZE; // Step size, initialized to 4/8=1/2 pel

    unsigned int besterr;
    int          distortion_storage = 0;
    int*         distortion         = &distortion_storage;

    *bestmv = start_mv;
    besterr = center_error(ctx, *bestmv, ms_params, distortion);
    if (ctx != NULL && ms_params->search_stage == SPEL_ME) {
        ctx->fp_me_dist[ms_params->list_idx][ms_params->ref_idx] = besterr;
        if (ctx->pd_pass == PD_PASS_1 && ctx->md_subpel_me_ctrls.mvp_th) {
            unsigned int  best_mvperr  = ctx->best_fp_mvp_dist[ms_params->list_idx][ms_params->ref_idx];
            int           best_mvp_idx = ctx->best_fp_mvp_idx[ms_params->list_idx][ms_params->ref_idx];
            const int     mvp_err      = best_mvperr + 1;
            const int     me_err       = besterr + 1;
            const int32_t deviation    = ((me_err - mvp_err) * 100) / me_err;
            if (deviation >= ctx->md_subpel_me_ctrls.mvp_th) {
                round = 1;
            } else if (ABS(bestmv->x - ctx->mvp_array[ms_params->list_idx][ms_params->ref_idx][best_mvp_idx].x) >
                           ctx->md_subpel_me_ctrls.hp_mv_th ||
                       ABS(bestmv->y - ctx->mvp_array[ms_params->list_idx][ms_params->ref_idx][best_mvp_idx].y) >
                           ctx->md_subpel_me_ctrls.hp_mv_th) {
                round = MIN(round, 2);
            }
        }
    }
    const uint32_t th_normalizer = var_params->w * var_params->h * ms_params->abs_th_mult;
    if (!besterr || besterr < th_normalizer) {
        return besterr;
    }

    // If forced_stop is FULL_PEL, return.
    if (!round) {
        return besterr;
    }
    // Exit subpel search if the variance of the full-pel predicted samples is low (i.e. where likely interpolation will not modify the integer samples)
    if (ms_params->pred_variance_th) {
        const MSBuffers*   ms_buffers = &var_params->ms_buffers;
        const uint8_t*     ref        = svt_get_buf_from_mv(ms_buffers->ref, *bestmv);
        unsigned int       sse;
        const unsigned int var = var_params->vfp->vf(ref, ms_buffers->ref->stride, svt_aom_eb_av1_var_offs, 0, &sse);
        int                block_var = ROUND_POWER_OF_TWO(var, eb_num_pels_log2_lookup[bsize]);

        if (block_var < ms_params->pred_variance_th) {
            return besterr;
        }
    }
    ms_params->var_params.constant_reference = *distortion == 0 &&
        subpel_constant_reference(var_params, mv_limits, start_mv, 4);
    for (int iter = 0; iter < round; ++iter) {
        Mv iter_center_mv = *bestmv;
        Mv diag_step;
        diag_step = svt_first_level_check(
            xd, cm, iter_center_mv, bestmv, hstep, mv_limits, var_params, mv_cost_params, &besterr);

        // Check diagonal sub-pixel position
        if (!CHECK_MV_EQUAL(iter_center_mv, *bestmv) && iters_per_step > 1) {
            svt_second_level_check_v2(
                xd, cm, iter_center_mv, diag_step, bestmv, mv_limits, var_params, mv_cost_params, &besterr);
        }

        hstep >>= 1;
    }

    return besterr;
}

// =============================================================================
//  SVT Functions
// =============================================================================

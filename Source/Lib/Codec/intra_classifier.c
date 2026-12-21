/* SPDX-License-Identifier: BSD-2-Clause */
#include <assert.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "intra_classifier.h"
#include "aom_dsp_rtcd.h"
#include "intra_prediction.h"
#include "inter_prediction.h"
#include "inv_transforms.h"
#include "rd_cost.h"

void svt_aom_intra_sample_grid_c(const uint8_t* src, ptrdiff_t stride, uint8_t* dst, int width, int height, int step,
                                 int phase) {
    assert(step > 0 && phase >= 0 && phase < step);
    for (int y = 0; y < height; y++) {
        const uint8_t* row = src + (y * step + phase) * stride;
        for (int x = 0; x < width; x++) {
            dst[y * width + x] = row[x * step + phase];
        }
    }
}

void svt_aom_intra_gradients_c(const uint8_t* src, ptrdiff_t stride, int width, int height, IntraGradients* gradients) {
    *gradients = (IntraGradients){0};
    for (int y = 0; y < height - 1; y += MAX(1, height / 8)) {
        for (int x = 0; x < width - 1; x++) {
            const int dx = src[y * stride + x + 1] - src[y * stride + x];
            const int dy = src[(y + 1) * stride + x] - src[y * stride + x];
            gradients->xx += dx * dx;
            gradients->xy += dx * dy;
            gradients->yy += dy * dy;
        }
    }
}

void svt_aom_intra_prune_gradients_c(const uint8_t* src, ptrdiff_t stride, int width, int height,
                                     IntraGradients* gradients) {
    assert(width >= 8 && height >= 8);
    *gradients = (IntraGradients){0};
    for (int sample = 0; sample < 4; sample++) {
        const int      y   = MIN(((2 * sample + 1) * height) >> 3, height - 2);
        const int      x   = sample & 1 ? width - 8 : 0;
        const uint8_t* row = src + y * stride + x;
        for (int lane = 0; lane < 7; lane++) {
            const int dx = row[lane + 1] - row[lane];
            const int dy = row[stride + lane] - row[lane];
            gradients->xx += dx * dx;
            gradients->xy += dx * dy;
            gradients->yy += dy * dy;
        }
    }
}

void svt_aom_intra_hog_c(const uint8_t* src, ptrdiff_t stride, int width, int height, uint32_t histogram[8]) {
    for (int i = 0; i < 8; i++) {
        histogram[i] = 0;
    }
    for (int y = 1; y < height - 1; y += MAX(1, height / 8)) {
        for (int x = 1; x < width - 1; x++) {
            const int dx = src[y * stride + x + 1] - src[y * stride + x - 1];
            const int dy = src[(y + 1) * stride + x] - src[(y - 1) * stride + x];
            histogram[svt_aom_intra_hog_bin(dx, dy)] += abs(dx) + abs(dy);
        }
    }
}

void svt_aom_intra_sobel_gradients_c(const uint8_t* src, ptrdiff_t stride, int width, int height,
                                     IntraGradients* gradients, uint32_t histogram[8]) {
    *gradients = (IntraGradients){0};
    for (int i = 0; i < 8; i++) {
        histogram[i] = 0;
    }
    for (int y = 1; y < height - 1; y += MAX(1, height / 8)) {
        const uint8_t* t = src + (y - 1) * stride;
        const uint8_t* m = src + y * stride;
        const uint8_t* b = src + (y + 1) * stride;
        for (int x = 1; x < width - 1; x++) {
            const int dx = (t[x + 1] - t[x - 1] + 2 * (m[x + 1] - m[x - 1]) + b[x + 1] - b[x - 1]) / 4;
            const int dy = (b[x - 1] - t[x - 1] + 2 * (b[x] - t[x]) + b[x + 1] - t[x + 1]) / 4;
            gradients->xx += dx * dx;
            gradients->xy += dx * dy;
            gradients->yy += dy * dy;
            histogram[svt_aom_intra_hog_bin(dx, dy)] += abs(dx) + abs(dy);
        }
    }
}

uint32_t svt_aom_intra_satd_8x8_c(const uint8_t* src, ptrdiff_t src_stride, const uint8_t* pred, ptrdiff_t pred_stride,
                                  int width, int height) {
    assert(width >= 8 && height >= 8 && width % 8 == 0 && height % 8 == 0);
    uint32_t sum = 0;
    for (int y = 0; y < height; y += 8) {
        for (int x = 0; x < width; x += 8) {
            sum += svt_av1_hadamard_satd_8x8(
                src + y * src_stride + x, src_stride, pred + y * pred_stride + x, pred_stride);
        }
    }
    return sum;
}

static INLINE void intra_axis_satd(const uint8_t* src, ptrdiff_t stride, const uint8_t* above, const uint8_t* left,
                                   int width, int height, uint8_t dc, bool include_dc, int size, uint32_t costs[3]) {
    assert(width % size == 0 && height % size == 0);
    uint8_t pred[8 * 8];
    costs[DC_PRED] = costs[V_PRED] = costs[H_PRED] = 0;
    for (int y = 0; y < height; y += size) {
        for (int x = 0; x < width; x += size) {
            const uint8_t* tile = src + y * stride + x;
            if (include_dc) {
                memset(pred, dc, size * size);
                costs[DC_PRED] += size == 8 ? svt_av1_hadamard_satd_8x8(tile, stride, pred, 8)
                                            : svt_av1_hadamard_satd_4x4(tile, stride, pred, 4);
            }
            for (int row = 0; row < size; ++row) {
                memcpy(pred + row * size, above + x, size);
            }
            costs[V_PRED] += size == 8 ? svt_av1_hadamard_satd_8x8(tile, stride, pred, 8)
                                       : svt_av1_hadamard_satd_4x4(tile, stride, pred, 4);
            for (int row = 0; row < size; ++row) {
                memset(pred + row * size, left[y + row], size);
            }
            costs[H_PRED] += size == 8 ? svt_av1_hadamard_satd_8x8(tile, stride, pred, 8)
                                       : svt_av1_hadamard_satd_4x4(tile, stride, pred, 4);
        }
    }
}

void svt_aom_intra_axis_satd_8x8_c(const uint8_t* src, ptrdiff_t stride, const uint8_t* above, const uint8_t* left,
                                   int width, int height, uint8_t dc, bool include_dc, uint32_t costs[3]) {
    intra_axis_satd(src, stride, above, left, width, height, dc, include_dc, 8, costs);
}

void svt_aom_intra_pd0_satd_4x4_c(const uint8_t* src, ptrdiff_t stride, const uint8_t* top, const uint8_t* left,
                                  int width, int height, uint8_t dc, uint32_t costs[7]) {
    assert(width >= 4 && height >= 4 && width <= 32 && height <= 32 && !(width & (width - 1)) &&
           !(height & (height - 1)));
    intra_axis_satd(src, stride, top, left, width, height, dc, true, 4, costs);
    costs[3] = costs[4] = costs[5] = costs[6] = 0;
    const int right = top[width - 1], bottom = left[height - 1], corner = top[-1];
    for (int y = 0; y < height; y += 4) {
        for (int x = 0; x < width; x += 4) {
            uint8_t pred[4][16];
            for (int r = 0; r < 4; r++) {
                const int side = left[y + r], wy = sm_weight_arrays[height + y + r];
                for (int c = 0; c < 4; c++) {
                    const int above = top[x + c], wx = sm_weight_arrays[width + x + c];
                    const int horizontal      = wx * side + (256 - wx) * right;
                    const int vertical        = wy * above + (256 - wy) * bottom;
                    pred[0][r * 4 + c]        = (horizontal + vertical + 256) >> 9;
                    pred[1][r * 4 + c]        = (vertical + 128) >> 8;
                    pred[2][r * 4 + c]        = (horizontal + 128) >> 8;
                    const int distance_left   = abs(above - corner);
                    const int distance_top    = abs(side - corner);
                    const int distance_corner = abs(side + above - 2 * corner);
                    pred[3][r * 4 + c]        = distance_left <= distance_top && distance_left <= distance_corner ? side
                               : distance_top <= distance_corner ? above
                                                                 : corner;
                }
            }
            for (int m = 0; m < 4; m++) {
                costs[3 + m] += svt_av1_hadamard_satd_4x4(src + y * stride + x, stride, pred[m], 4);
            }
        }
    }
}

static uint32_t intra_proxy_satd(const uint8_t* src, const uint8_t* pred, int width, int height) {
    if (width >= 8 && height >= 8) {
        return svt_aom_intra_satd_8x8(src, width, pred, width, width, height);
    }
    const int tile = MIN_TX_SIZE;
    uint32_t  sum  = 0;
    for (int y = 0; y < height; y += tile) {
        for (int x = 0; x < width; x += tile) {
            const int off = y * width + x;
            sum += svt_av1_hadamard_satd_4x4(src + off, width, pred + off, width);
        }
    }
    return sum;
}

// Keep candidates in increasing cost order and preserve ties in injection order
static void insert_intra_candidate(IntraModeCandidate* candidates, int* count, int max_candidates,
                                   IntraModeCandidate candidate) {
    int pos = *count;
    if (pos == max_candidates) {
        if (candidate.cost >= candidates[pos - 1].cost) {
            return;
        }
        --pos;
    } else {
        ++*count;
    }
    while (pos > 0 && candidate.cost < candidates[pos - 1].cost) {
        candidates[pos] = candidates[pos - 1];
        --pos;
    }
    candidates[pos] = candidate;
}

// A strong gradient selects a direction directly. Otherwise require the two largest
// histogram bins to contain at least 60% of the gradient magnitude
static bool get_intra_gradients(const uint8_t* src, ptrdiff_t stride, int width, int height,
                                IntraClassifierMode classifier_mode, IntraGradients* gradients, uint32_t* hog,
                                uint32_t* hog_max) {
    const bool use_sobel = classifier_mode == INTRA_CLASSIFIER_SOBEL;
    if (use_sobel) {
        svt_aom_intra_sobel_gradients(src, stride, width, height, gradients, hog);
    } else {
        svt_aom_intra_gradients(src, stride, width, height, gradients);
    }

    const int64_t trace = gradients->xx + gradients->yy, diff = gradients->xx - gradients->yy;
    if (trace < 64) {
        return false;
    }
    if (2 * (diff * diff + 4LL * gradients->xy * gradients->xy) >= trace * trace) {
        return true;
    }
    if (classifier_mode == INTRA_CLASSIFIER_PD0 || width < 8 || height < 8) {
        return false;
    }
    if (!use_sobel) {
        svt_aom_intra_hog(src, stride, width, height, hog);
    }
    uint32_t total = 0, second = 0;
    for (int i = 0; i < DIRECTIONAL_MODES; ++i) {
        total += hog[i];
        if (hog[i] > *hog_max) {
            second   = *hog_max;
            *hog_max = hog[i];
        } else {
            second = MAX(second, hog[i]);
        }
    }
    return total >= 128 && 100 * (*hog_max + second) >= 60 * total;
}

// Project the gradient tensor onto the Q8 tangent of each directional mode
static unsigned get_angle_delta_mask(const IntraGradients* gradients, const uint32_t* hog, uint32_t hog_max) {
    static const int16_t tangent[DIRECTIONAL_MODES][2] = {
        {0, -256}, {-256, 0}, {181, -181}, {-181, -181}, {-100, -236}, {-236, -100}, {-236, 100}, {100, -236}};
    static const uint8_t normal_bin[DIRECTIONAL_MODES] = {0, 4, 2, 6, 7, 5, 3, 1};
    int64_t              cost[DIRECTIONAL_MODES];
    int64_t              best_cost = INT64_MAX;
    for (int i = 0; i < DIRECTIONAL_MODES; ++i) {
        const int64_t a = tangent[i][0], b = tangent[i][1];
        cost[i]   = (a * a * gradients->xx + 2 * a * b * gradients->xy + b * b * gradients->yy) >> 16;
        best_cost = MIN(best_cost, cost[i]);
    }

    const int64_t threshold = 2 * best_cost + ((gradients->xx + gradients->yy) >> 3);
    unsigned      mask      = 0;
    for (int i = 0; i < DIRECTIONAL_MODES; ++i) {
        if (cost[i] <= threshold && (!hog_max || 4 * hog[normal_bin[i]] >= hog_max)) {
            mask |= 1u << i;
        }
    }
    return mask;
}

// Refine only the two cheapest base angles at M8
static unsigned get_refine_mask(const uint32_t* base_cost) {
    int best = 0, second = 1;
    if (base_cost[second] < base_cost[best]) {
        best   = 1;
        second = 0;
    }
    for (int i = 2; i < DIRECTIONAL_MODES; ++i) {
        if (base_cost[i] < base_cost[best]) {
            second = best;
            best   = i;
        } else if (base_cost[i] < base_cost[second]) {
            second = i;
        }
    }
    return (1u << best) | (1u << second);
}

#define INTRA_GRID_SIZE 32

// Sample at the same phase on the block and its reference edges
static TxSize prepare_intra_grid(const PictureControlSet* pcs, const ModeDecisionContext* ctx, int step, uint8_t* grid,
                                 uint8_t* above, uint8_t* left) {
    const EbPictureBufferDesc* input       = pcs->ppcs->enhanced_pic;
    const uint8_t*             src         = input->y_buffer;
    const ptrdiff_t            stride      = input->y_stride;
    const int                  frame_width = pcs->ppcs->aligned_width, frame_height = pcs->ppcs->aligned_height;
    const int                  x = ctx->blk_org_x, y = ctx->blk_org_y;
    const int                  width = ctx->blk_geom->bwidth, height = ctx->blk_geom->bheight;
    const int                  w = width / step, h = height / step, phase = step - 1;
    assert(w <= INTRA_GRID_SIZE && h <= INTRA_GRID_SIZE);
    if (x + width <= frame_width && y + height <= frame_height) {
        svt_aom_intra_sample_grid(src + y * stride + x, stride, grid, w, h, step, phase);
    } else {
        for (int j = 0; j < h; ++j) {
            const uint8_t* row = src + MIN(y + j * step + phase, frame_height - 1) * stride;
            for (int i = 0; i < w; ++i) {
                grid[j * w + i] = row[MIN(x + i * step + phase, frame_width - 1)];
            }
        }
    }
    above[-1] = left[-1] = x && y ? src[(y - 1) * stride + x - 1] : 128;
    for (int i = 0; i < w + h; ++i) {
        above[i] = y ? src[(y - 1) * stride + MIN(x + i * step + phase, frame_width - 1)] : 127;
        left[i]  = x ? src[MIN(y + i * step + phase, frame_height - 1) * stride + x - 1] : 129;
    }
    for (TxSize tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
        if (tx_size_wide[tx_size] == w && tx_size_high[tx_size] == h) {
            return tx_size;
        }
    }
    assert(0);
    return TX_INVALID;
}

static IntraModeCandidate get_pd0_intra_mode(const uint8_t* grid, uint8_t* above, uint8_t* left, bool have_left,
                                             bool have_top, TxSize tx_size, uint8_t* pred) {
    static const PredictionMode modes[] = {
        DC_PRED, V_PRED, H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, SMOOTH_H_PRED, PAETH_PRED};
    const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
    uint32_t  costs[NELEMENTS(modes)];
    svt_aom_intra_prediction_open_loop_mb(0, DC_PRED, have_left, have_top, tx_size, above, left, pred, w);
    if (w == 4 || h == 4) {
        svt_aom_intra_pd0_satd_4x4(grid, w, above, left, w, h, pred[0], costs);
    } else {
        svt_aom_intra_axis_satd_8x8(grid, w, above, left, w, h, pred[0], true, costs);
        for (int i = 3; i < NELEMENTS(modes); ++i) {
            svt_aom_intra_prediction_open_loop_mb(0, modes[i], have_left, have_top, tx_size, above, left, pred, w);
            costs[i] = intra_proxy_satd(grid, pred, w, h);
        }
    }
    int best = 0;
    for (int i = 1; i < NELEMENTS(modes); ++i) {
        if (costs[i] < costs[best]) {
            best = i;
        }
    }
    return (IntraModeCandidate){1 + costs[best], modes[best], 0, FILTER_INTRA_MODES};
}

int svt_aom_classify_intra_modes(const PictureControlSet* pcs, const ModeDecisionContext* ctx, bool filter_allowed,
                                 IntraClassifierMode classifier_mode, IntraModeCandidate* candidates) {
    const bool pd0            = classifier_mode == INTRA_CLASSIFIER_PD0;
    const int  max_candidates = pd0 ? 1
                                    : MIN(ctx->intra_ctrls.classifier.max_candidates, MAX_INTRA_CLASSIFIER_CANDIDATES);
    if (!max_candidates) {
        return 0;
    }

    // enhanced_pic holds the upper eight bits for 10-bit input
    const EbPictureBufferDesc* input = pcs->ppcs->enhanced_pic;
    const int                  width = ctx->blk_geom->bwidth, height = ctx->blk_geom->bheight;
    const int                  x = ctx->blk_org_x, y = ctx->blk_org_y;
    IntraGradients             gradients;
    uint32_t                   hog[DIRECTIONAL_MODES], hog_max = 0;
    if (!get_intra_gradients(input->y_buffer + y * input->y_stride + x,
                             input->y_stride,
                             MIN(width, pcs->ppcs->aligned_width - x),
                             MIN(height, pcs->ppcs->aligned_height - y),
                             classifier_mode,
                             &gradients,
                             hog,
                             &hog_max)) {
        return 0;
    }

    // Keep the aspect ratio and bound the prediction grid to 32x32
    const int step = MAX(MAX(1, MIN(width, height) / 8), MAX(width, height) / INTRA_GRID_SIZE);
    uint8_t   grid[INTRA_GRID_SIZE * INTRA_GRID_SIZE], pred[INTRA_GRID_SIZE * INTRA_GRID_SIZE];
    // Directional SIMD predictors load masked lanes on both sides of the reference samples
    uint8_t      above_buf[32 + 2 * INTRA_GRID_SIZE + 16] = {0}, left_buf[32 + 2 * INTRA_GRID_SIZE + 16] = {0};
    uint8_t*     above   = above_buf + 32;
    uint8_t*     left    = left_buf + 32;
    const TxSize tx_size = prepare_intra_grid(pcs, ctx, step, grid, above, left);
    if (tx_size == TX_INVALID) {
        return 0;
    }
    if (pd0) {
        candidates[0] = get_pd0_intra_mode(grid, above, left, x > 0, y > 0, tx_size, pred);
        return 1;
    }

    // Reserve DC and Smooth ahead of all measured candidates
    assert(max_candidates >= 3);
    candidates[0] = (IntraModeCandidate){0, DC_PRED, 0, FILTER_INTRA_MODES};
    candidates[1] = (IntraModeCandidate){0, SMOOTH_PRED, 0, FILTER_INTRA_MODES};
    int count     = 2;

    // Scale the native quantizer to eight bits and the syntax cost to the sampled area
    const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
    const int qstep      = svt_aom_get_intra_qstep(ctx->qp_index, pcs->scs->encoder_bit_depth);
    int       rate_shift = AV1_PROB_COST_SHIFT + 3;
    for (int area = width * height; area > w * h; area >>= 1) {
        ++rate_shift;
    }
    IntraModeCosts mode_costs;
    svt_aom_get_intra_mode_costs(pcs, ctx, filter_allowed, &mode_costs);

    uint32_t   axis_cost[3];
    const bool use_axis_cost = w >= 8 && h >= 8;
    if (use_axis_cost) {
        svt_aom_intra_axis_satd_8x8(grid, w, above, left, w, h, 128, false, axis_cost);
    }

    // Narrow rectangular blocks signal an angle delta even when we only test the base angle
    const bool signal_delta = av1_use_angle_delta(ctx->blk_geom->bsize);
    const bool search_delta = width >= 8 && height >= 8;
    const bool refine       = search_delta && classifier_mode == INTRA_CLASSIFIER_HOG_REFINE;
    unsigned   delta_mask   = search_delta ? get_angle_delta_mask(&gradients, hog, hog_max) : 0;
    uint32_t   base_cost[DIRECTIONAL_MODES];
    for (int pass = 0; pass <= refine; ++pass) {
        if (pass) {
            delta_mask &= get_refine_mask(base_cost);
        }
        for (PredictionMode mode = V_PRED; mode < INTRA_MODES; ++mode) {
            const bool directional = av1_is_directional_mode(mode);
            const bool test_delta  = directional && (delta_mask & (1u << (mode - V_PRED)));
            if (mode == SMOOTH_PRED || (pass && !test_delta)) {
                continue;
            }
            const uint32_t mode_rate = mode_costs.mode[mode] + mode_costs.common;
            const int      max_delta = test_delta && (!refine || pass) ? MAX_ANGLE_DELTA : 0;
            for (int delta = -max_delta; delta <= max_delta; ++delta) {
                if (pass && !delta) {
                    continue;
                }
                uint32_t cost;
                if (use_axis_cost && mode <= H_PRED && !delta) {
                    cost = 1 + axis_cost[mode];
                } else {
                    svt_aom_intra_prediction_open_loop_mb(mode_to_angle_map[mode] + ANGLE_STEP * delta,
                                                          mode,
                                                          x > 0,
                                                          y > 0,
                                                          tx_size,
                                                          above,
                                                          left,
                                                          pred,
                                                          w);
                    cost = 1 + intra_proxy_satd(grid, pred, w, h);
                }
                uint32_t rate = mode_rate;
                if (directional && signal_delta) {
                    rate += mode_costs.angle_delta[mode - V_PRED][delta + MAX_ANGLE_DELTA];
                }
                cost += ROUND_POWER_OF_TWO_64((uint64_t)qstep * rate, rate_shift);
                if (refine && !pass && directional) {
                    base_cost[mode - V_PRED] = cost;
                }
                const IntraModeCandidate candidate = {cost, mode, delta, FILTER_INTRA_MODES};
                insert_intra_candidate(candidates, &count, max_candidates, candidate);
            }
        }
    }

    if (filter_allowed) {
        for (FilterIntraMode filter = FILTER_DC_PRED; filter < FILTER_INTRA_MODES; ++filter) {
            svt_av1_filter_intra_predictor(pred, w, tx_size, above, left, filter);
            uint32_t cost = 1 + intra_proxy_satd(grid, pred, w, h);
            cost += ROUND_POWER_OF_TWO_64((uint64_t)qstep * mode_costs.filter[filter], rate_shift);
            const IntraModeCandidate candidate = {cost, DC_PRED, 0, filter};
            insert_intra_candidate(candidates, &count, max_candidates, candidate);
        }
    }
    return count;
}

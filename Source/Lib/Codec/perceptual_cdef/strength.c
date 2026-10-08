/* Direct source-only strength prediction: complete source statistics, query
 * the content response with the frame qindex before adaptive quantization,
 * then fit a legal palette.
 * No reconstruction, inherited strength correction, or CRF lookup is used. */
#include "source_cdef.h"
#include "analysis.h"
#include "content_model.h"
#include "pcs.h"
#include "sequence_control_set.h"
#include "utility.h"
#include <math.h>

static float feature_ratio(double a, double b) {
    return (float)(a / (b > 0 ? b : 1));
}

static float feature_bound(double a) {
    return (float)fmax(-1, fmin(1, a));
}

/* Build the 61-feature input from PA statistics and four source probes per
 * plane. Enhanced pixels are byte proxies even for high-bit-depth input.
 * HF-survival features use the frame qindex before adaptive quantization. */
static void source_features(const PictureParentControlSet* ppcs, int x, int y, int width, int height,
                            float out[SOURCE_CDEF_FEATURES]) {
    const EbPictureBufferDesc* pic       = ppcs->enhanced_pic;
    const int                  visible_w = pic->width - ppcs->scs->max_input_pad_right;
    const int                  visible_h = pic->height - ppcs->scs->max_input_pad_bottom;
    // content_features has already rejected regions outside the visible image
    uint8_t        pixels[4][64], color[4][128];
    const uint8_t* planes[3]  = {pic->y_buffer, pic->u_buffer, pic->v_buffer};
    const int      strides[3] = {pic->y_stride, pic->u_stride, pic->v_stride};
    for (int plane = 0; plane < 3; ++plane) {
        const int chroma = plane != 0;
        const int sx     = chroma ? ppcs->scs->subsampling_x : 0;
        const int sy     = chroma ? ppcs->scs->subsampling_y : 0;
        svt_aom_source_cdef_sample_windows(planes[plane] + (y >> sy) * strides[plane] + (x >> sx),
                                           strides[plane],
                                           MAX(1, width >> sx),
                                           MAX(1, height >> sy),
                                           MAX(1, MIN(width, visible_w - x) >> sx),
                                           MAX(1, MIN(height, visible_h - y) >> sy),
                                           chroma ? (uint8_t*)color + (plane - 1) * 64 : (uint8_t*)pixels,
                                           chroma ? 128 : 64);
    }
    double signals[SOURCE_CDEF_SIGNAL_FIELDS];
    double probes[4][SOURCE_CDEF_PROBE_FIELDS];
    svt_aom_source_cdef_probe_signatures(pixels, color, signals, probes);
    const int              q     = ppcs->base_q_idx_before_aq;
    const SourceCdefRegion r     = svt_aom_source_cdef_collect_region(ppcs, x, y, width, height);
    const double           cells = MAX(1u, r.cells), samples = MAX(1u, r.samples);
    out[0]  = 1;
    out[1]  = feature_ratio(r.fine, r.fine + 32.0);
    out[2]  = feature_ratio(r.coarse, r.coarse + 32.0);
    out[3]  = feature_ratio(r.coarse, r.coarse + 4.0 * r.fine + 1);
    out[4]  = feature_ratio(r.quiet, cells);
    out[5]  = feature_ratio(r.weak, cells);
    out[6]  = feature_ratio(r.peak, cells * r.fine + 1);
    out[7]  = feature_ratio(r.y_sum, 255 * samples);
    out[8]  = feature_ratio(r.weak_gradients, samples);
    out[9]  = feature_ratio(r.distance1, r.distance1 + 16 * samples);
    out[10] = feature_ratio(r.distance4, r.distance4 + 2.0 * r.distance1 + 1);

    const double scale[SOURCE_CDEF_SIGNAL_FIELDS] = {32, 8, 0,  0, 0, 0, 0, 0, 0, 0,  16, 8,
                                                     0,  2, 16, 0, 0, 0, 0, 0, 0, 16, 0,  0};
    for (int j = 0; j < SOURCE_CDEF_SIGNAL_FIELDS; ++j) {
        out[11 + j] = scale[j] ? feature_ratio(signals[j], fabs(signals[j]) + scale[j]) : feature_bound(signals[j]);
    }
    double grain = 0, flat = 0, quiet = 0, weak = 0, min_v = 1e30, max_v = 0, hf = 0;
    for (int j = 0; j < SOURCE_CDEF_PROBE_FIELDS; ++j) {
        double total = 0;
        for (int p = 0; p < 4; ++p) {
            total += probes[p][j];
        }
        const double mean = total / 4;
        out[35 + j]       = j == SOURCE_CDEF_PROBE_VARIANCE ? feature_ratio(mean, mean + 32)
                  : j == SOURCE_CDEF_PROBE_HIGH_VARIANCE    ? feature_ratio(mean, mean + 8)
                                                            : feature_bound(mean);
    }
    for (int p = 0; p < 4; ++p) {
        const double* v = probes[p];
        grain += v[SOURCE_CDEF_PROBE_HIGH_VARIANCE] >= .05 && v[0] <= 8 && v[2] >= .5 && v[3] <= .65 && v[5] <= .25 &&
            v[4] <= .4;
        flat += v[0] < 1;
        quiet += v[0] >= 1 && v[0] <= 4;
        weak += v[0] > 4 && v[0] <= 32;
        min_v = fmin(min_v, v[0]);
        max_v = fmax(max_v, v[0]);
        hf += v[1] / 4;
    }
    out[47] = grain / 4;
    out[48] = flat / 4;
    out[49] = quiet / 4;
    out[50] = weak / 4;
    out[51] = feature_ratio(min_v, min_v + 4);
    out[52] = feature_ratio(max_v, max_v + 32);
    out[53] = feature_ratio(max_v - min_v, max_v + min_v + 1);
    // Estimate high-frequency survival using the frame qindex before adaptive quantization
    const double severity = fmax(1, q) / 32.0;
    out[54]               = feature_ratio(hf, hf + severity * severity);
    out[55]               = out[47] * out[54];
    out[56]               = out[3] * out[48]; /* edges beside smooth support */
    out[57]               = out[11 + SOURCE_CDEF_LOCAL_HOG] * out[35 + SOURCE_CDEF_PROBE_PERIODICITY];
    out[58]               = out[35 + SOURCE_CDEF_PROBE_HIGH_FRACTION] * (1 - out[35 + SOURCE_CDEF_PROBE_COHERENCE]);
    out[59]               = out[11 + SOURCE_CDEF_EXPOSED] * (1 - out[35 + SOURCE_CDEF_PROBE_PERIODICITY]);
    out[60]               = out[11 + SOURCE_CDEF_UV_VARIANCE] * (1 - out[11 + SOURCE_CDEF_UV_COHERENCE]);
}

/* Build 24 pixel-free features from PA's 64/32/16/8-scale variances. Seven
 * fine-variance buckets, adjacent-cell support and quadrant concentration
 * distinguish diffuse texture from activity concentrated near smooth areas.
 * Missing PA data leaves only the constant feature enabled. */
static void content_pa_features(const PictureParentControlSet* pcs, int x, int y, int width, int height,
                                float out[SOURCE_CDEF_PA_FEATURES]) {
    memset(out, 0, SOURCE_CDEF_PA_FEATURES * sizeof(*out));
    out[0] = 1;
    if (!pcs->variance) {
        return;
    }
    uint64_t fine = 0, squared = 0, coarse = 0, middle16 = 0, middle32 = 0;
    unsigned cells = 0, regions = 0, peak = 0, bins[7] = {0};
    unsigned adjacent = 0, together = 0, transitions = 0;
    double   quadrant_span = 0;
    for (int dy = 0; dy < height; dy += 64) {
        for (int dx = 0; dx < width; dx += 64) {
            const double* v          = svt_aom_source_cdef_pa_variance(pcs, x + dx, y + dy);
            const int     rows       = (MIN(64, height - dy) + 7) / 8;
            const int     cols       = (MIN(64, width - dx) + 7) / 8;
            unsigned      support[4] = {0}, population[4] = {0};
            coarse += (unsigned)v[0];
            for (int i = 1; i < 5; ++i) {
                middle32 += (unsigned)v[i];
            }
            for (int i = 5; i < 21; ++i) {
                middle16 += (unsigned)v[i];
            }
            ++regions;
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < cols; ++col) {
                    const unsigned value  = (unsigned)v[21 + 8 * row + col];
                    const int      bucket = !value ? 0
                             : value == 1          ? 1
                             : value <= 4          ? 2
                             : value <= 32         ? 3
                             : value <= 128        ? 4
                             : value <= 512        ? 5
                                                   : 6;
                    ++bins[bucket];
                    ++cells;
                    fine += value;
                    squared += (uint64_t)value * value;
                    peak               = MAX(peak, value);
                    const int quadrant = (row / 4) * 2 + col / 4;
                    support[quadrant] += value > 4;
                    ++population[quadrant];
                    if (row) {
                        const bool previous = (unsigned)v[21 + 8 * (row - 1) + col] > 4;
                        ++adjacent;
                        together += value > 4 && previous;
                        transitions += (value > 4) != previous;
                    }
                    if (col) {
                        const bool previous = (unsigned)v[21 + 8 * row + col - 1] > 4;
                        ++adjacent;
                        together += value > 4 && previous;
                        transitions += (value > 4) != previous;
                    }
                }
            }
            double low = 1, high = 0;
            for (int i = 0; i < 4; ++i) {
                if (!population[i]) {
                    continue;
                }
                const double share = (double)support[i] / population[i];
                low                = fmin(low, share);
                high               = fmax(high, share);
            }
            quadrant_span += high - low;
        }
    }
    const double count = MAX(1u, cells), region_count = MAX(1u, regions);
    const double f = fine / count, c = coarse / region_count;
    const double m16 = middle16 / (16 * region_count), m32 = middle32 / (4 * region_count);
    out[1]  = f / (f + 32);
    out[2]  = c / (c + 32);
    out[3]  = c / (c + 4 * f + 1);
    out[4]  = (bins[0] + bins[1] + bins[2]) / count;
    out[5]  = bins[3] / count;
    out[6]  = (double)peak / (fine + 1);
    out[7]  = bins[0] / count;
    out[8]  = bins[1] / count;
    out[9]  = bins[2] / count;
    out[10] = bins[4] / count;
    out[11] = bins[5] / count;
    out[12] = bins[6] / count;
    out[13] = m16 / (m16 + 32);
    out[14] = m32 / (m32 + 32);
    out[15] = f / (f + m16 + 1);
    out[16] = m16 / (m16 + m32 + 1);
    out[17] = m32 / (m32 + c + 1);
    out[18] = f * f / (squared / count + f * f + 1);
    out[19] = (double)together / MAX(1u, adjacent);
    out[20] = (double)transitions / MAX(1u, adjacent);
    out[21] = quadrant_span / region_count;
    out[22] = out[5] * out[4];
    out[23] = out[3] * out[7];
}

// M8 and M9 use only PA statistics
static void content_features(const PictureParentControlSet* ppcs, const SourceCdefModel* model, int x, int y, int width,
                             int height, float* out) {
    const int visible_w = ppcs->enhanced_pic->width - ppcs->scs->max_input_pad_right;
    const int visible_h = ppcs->enhanced_pic->height - ppcs->scs->max_input_pad_bottom;
    if (x >= visible_w || y >= visible_h) {
        memset(out, 0, model->features * sizeof(*out));
    } else if (model->features == SOURCE_CDEF_PA_FEATURES) {
        content_pa_features(ppcs, x, y, width, height, out);
    } else {
        source_features(ppcs, x, y, width, height, out);
    }
}

/* Find a bracket and interpolation fraction in at least two increasing knots.
 * Clamp qindex to their endpoints. Strength and damping share this interpolator
 * over the finalized frame-qindex range, including fractional CRFs. */
static int content_interval(const uint8_t* knots, int count, int qindex, float* fraction) {
    const int q    = source_cdef_clip(qindex, knots[0], knots[count - 1]);
    int       high = 1;
    while (high < count - 1 && q >= knots[high]) {
        ++high;
    }
    const int low = high - 1;
    *fraction     = (float)(q - knots[low]) / (knots[high] - knots[low]);
    return low;
}

/* Select immutable preset data; presets outside the trained 4..9 range reuse
 * the nearest endpoint, with no separate inference algorithm. */
static const SourceCdefModel* content_model(int preset) {
    return &source_cdef_models[source_cdef_clip(preset, 4, 9) - 4];
}

// Negative feature IDs mark leaves whose left field selects a strength response
static int content_leaf(const SourceCdefModel* model, const SourceCdefContext* context, const float* raw) {
    int node = 0;
    while (model->nodes[node].feature >= 0) {
        const SourceCdefNode* current = &model->nodes[node];
        const int             feature = current->feature;
        const float value = feature < model->features ? raw[feature] : context->global[feature - model->features];
        node              = value <= current->threshold ? current->left : current->right;
    }
    return model->nodes[node].left;
}

/* Prepare immutable frame responses, damping and palette from a fixed survey order */
static int content_prepare(const SourceCdefModel* model, SourceCdefContext* context,
                           const float survey[64][SOURCE_CDEF_FEATURES], int qindex, int width, int height,
                           CdefParams* params) {
    float frame[SOURCE_CDEF_DAMPING_FEATURES] = {0};
    for (int i = 0; i < 64; ++i) {
        // Keep a fixed float accumulation order, independent of workers
        for (int j = 0; j < model->features; ++j) {
            frame[j] += survey[i][j] / 64;
        }
    }
    for (int j = 0; j < SOURCE_CDEF_GLOBALS; ++j) {
        context->global[j]                               = frame[model->global_ids[j]];
        frame[model->features + j]                       = context->global[j];
        const float value                                = frame[model->square_ids[j]];
        frame[model->features + SOURCE_CDEF_GLOBALS + j] = value * value;
    }

    // Phase 2: interpolate each four-channel response once per frame
    assert(model->leaves <= SOURCE_CDEF_MAX_LEAVES);
    int16_t   target[SOURCE_CDEF_MAX_LEAVES][4];
    float     fraction;
    const int low = content_interval(model->qindex, model->knots, qindex, &fraction);
    for (int leaf = 0; leaf < model->leaves; ++leaf) {
        for (int d = 0; d < 4; ++d) {
            const int   offset = (leaf * model->knots + low) * 4 + d;
            const float value  = (1 - fraction) * model->responses[offset] + fraction * model->responses[offset + 4];
            target[leaf][d]    = source_cdef_clip((int)(16 * value + .5f), 0, d & 1 ? 64 : 240);
        }
    }
    const int damp_low         = content_interval(model->damping_qindex, model->damping_knots, qindex, &fraction);
    const int damping_features = model->features + 2 * SOURCE_CDEF_GLOBALS;
    float     damping          = 0;
    for (int j = 0; j < damping_features; ++j) {
        const float coefficient = (1 - fraction) * model->damping[damp_low * damping_features + j] +
            fraction * model->damping[(damp_low + 1) * damping_features + j];
        damping += frame[j] * coefficient;
    }
    params->cdef_damping = source_cdef_clip((int)(damping + .5f), 3, 6);

    // Phase 3: fit a legal palette and map each leaf to its nearest entry
    int16_t sampled[64][4];
    for (int i = 0; i < 64; ++i) {
        memcpy(sampled[i], target[content_leaf(model, context, survey[i])], sizeof(sampled[i]));
    }
    const SourceCdefPalette fit = svt_aom_source_cdef_fit_palette(
        sampled, qindex, width, height, params, model->palette_price);
    if (fit.count > 1) {
        for (int leaf = 0; leaf < model->leaves; ++leaf) {
            context->palette_index[leaf] = (uint8_t)source_cdef_nearest(target[leaf], &fit, NULL);
        }
    }
    return fit.count;
}

// Survey an 8x8 grid using the frame qindex before adaptive quantization
void svt_aom_source_cdef_frame_init(PictureControlSet* pcs) {
    PictureParentControlSet*   ppcs   = pcs->ppcs;
    const EbPictureBufferDesc* pic    = ppcs->enhanced_pic;
    const int                  width  = pic->width - pcs->scs->max_input_pad_right;
    const int                  height = pic->height - pcs->scs->max_input_pad_bottom;
    const int                  qindex = ppcs->base_q_idx_before_aq;
    const SourceCdefModel*     model  = content_model(ppcs->enc_mode);
    SourceCdefContext*         state  = &pcs->source_cdef;

    // Phase 1: complete the fixed 8x8 frame survey before making decisions
    float     survey[64][SOURCE_CDEF_FEATURES];
    const int columns = width / 64, rows = height / 64;
    for (int gy = 0; gy < 8; ++gy) {
        const int y = 64 * ((2 * gy + 1) * rows / 16);
        const int h = MIN(64, ppcs->aligned_height - y);
        for (int gx = 0; gx < 8; ++gx) {
            const int x = 64 * ((2 * gx + 1) * columns / 16);
            content_features(ppcs, model, x, y, MIN(64, ppcs->aligned_width - x), h, survey[8 * gy + gx]);
        }
    }
    ppcs->nb_cdef_strengths = content_prepare(model, state, survey, qindex, width, height, &ppcs->frm_hdr.cdef_params);
}

// Look up the palette entry selected for this region
int svt_aom_source_cdef_model_index(const PictureParentControlSet* ppcs, const SourceCdefContext* state, int x, int y,
                                    int width, int height) {
    float                  values[SOURCE_CDEF_FEATURES];
    const SourceCdefModel* model = content_model(ppcs->enc_mode);
    content_features(ppcs, model, x, y, width, height, values);
    return state->palette_index[content_leaf(model, state, values)];
}

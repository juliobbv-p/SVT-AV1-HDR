/* Fit joint luma and chroma palettes to source strength predictions */
#include "av1_structs.h"
#include "source_cdef.h"
#include <float.h>

/* Snap a Q4 Y-pri/Y-sec/UV-pri/UV-sec component to legal AV1 strengths.
 * Primary levels span 0..15; secondary levels are 0, 1, 2 and 4. */
static INLINE int source_cdef_snap(int value, int component) {
    if (!(component & 1)) {
        return 16 * source_cdef_clip((value + 8) / 16, 0, 15);
    }
    return value < 8 ? 0 : value < 24 ? 16 : value <= 48 ? 32 : 64;
}

/* Quantize a nonempty cluster mean directly from weighted Q4 sums, avoiding
 * an intermediate rounded mean that could change a secondary-strength tie. */
static INLINE int source_cdef_snap_mean(uint64_t sum, uint64_t weight, int component) {
    if (!(component & 1)) {
        return 16 * source_cdef_clip((sum + 8 * weight) / (16 * weight), 0, 15);
    }
    return sum < 8 * weight ? 0 : sum < 24 * weight ? 16 : sum <= 48 * weight ? 32 : 64;
}

static INLINE uint64_t palette_error(const int16_t samples[64][4], const SourceCdefPalette* fit) {
    uint64_t error = 0;
    for (unsigned i = 0; i < 64; ++i) {
        uint32_t distance;
        source_cdef_nearest(samples[i], fit, &distance);
        error += distance;
    }
    return error;
}

/* Assign and accumulate in one pass, without an image-sized label buffer.
 * NULL previous forms the initial cluster; empty clusters retain old centers. */
static INLINE void palette_means(const int16_t samples[64][4], const SourceCdefPalette* previous,
                                 SourceCdefPalette* fit) {
    uint64_t sum[8][4] = {{0}}, weight[8] = {0};
    for (unsigned i = 0; i < 64; ++i) {
        const int label = previous ? source_cdef_nearest(samples[i], previous, NULL) : 0;
        ++weight[label];
        for (int d = 0; d < 4; ++d) {
            sum[label][d] += samples[i][d];
        }
    }
    for (int c = 0; c < fit->count; ++c) {
        if (weight[c]) {
            for (int d = 0; d < 4; ++d) {
                fit->center[c][d] = source_cdef_snap_mean(sum[c][d], weight[c], d);
            }
        }
    }
}

/* Extrapolate population distortion to the frame's CDEF regions, then penalize
 * 12 header bits per Y/UV tuple and bits per regional index. qindex scales
 * the signaling price; quotient/remainder arithmetic keeps integer rounding. */
static double content_rate_cost(const SourceCdefPalette* fit, uint64_t weight, uint64_t regions, int bits, int qindex,
                                double price) {
    const uint64_t numerator  = fit->error * regions;
    const uint64_t distortion = (numerator / weight) * 800 + ((numerator % weight) * 800 + weight / 2) / weight;
    const unsigned gain       = (32 * (64 + qindex) * (64 + qindex) + 12800) / 25600;
    return distortion + price * gain * (qindex * qindex) * (12 * fit->count + regions * bits);
}

/* Lloyd fitting with farthest-point initialization. The direct
 * predictor uses this one method, three iterations and joint squared error. */
static SourceCdefPalette fit_palette(const int16_t samples[64][4], int count) {
    assert(count == 1 || count == 2 || count == 4 || count == 8);
    SourceCdefPalette fit = {0};
    fit.count             = 1;
    palette_means(samples, NULL, &fit);
    while (fit.count < count) {
        uint64_t       largest  = 0;
        const int16_t* selected = NULL;
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t distance;
            source_cdef_nearest(samples[i], &fit, &distance);
            if (!selected || distance > largest) {
                largest  = distance;
                selected = samples[i];
            }
        }
        for (int d = 0; d < 4; ++d) {
            fit.center[fit.count][d] = source_cdef_snap(selected[d], d);
        }
        ++fit.count;
    }
    uint64_t best_error = palette_error(samples, &fit);
    // With one center, assigning and averaging again cannot change the mean
    for (int iteration = 0; count > 1 && iteration < 3; ++iteration) {
        SourceCdefPalette next = fit;
        palette_means(samples, &fit, &next);
        const uint64_t error = palette_error(samples, &next);
        if (error >= best_error) {
            break;
        }
        fit        = next;
        best_error = error;
    }
    fit.error = best_error;
    return fit;
}

// Fit 1, 2, 4 or 8 joint strengths and return the winning Q4 centers
SourceCdefPalette svt_aom_source_cdef_fit_palette(const int16_t samples[64][4], int qindex, int width, int height,
                                                  CdefParams* params, double price) {
    const uint64_t    regions = (uint64_t)((width + 63) / 64) * ((height + 63) / 64);
    double            least   = DBL_MAX;
    SourceCdefPalette best    = {0};
    for (int bits = 0; bits < 4; ++bits) {
        SourceCdefPalette fit = fit_palette(samples, 1 << bits);
        // Match the direct model's distortion scale and count calibration
        fit.error *= 4;
        const double cost = content_rate_cost(&fit, 64, regions, bits, qindex, price);
        if (cost < least) {
            least             = cost;
            best              = fit;
            params->cdef_bits = bits;
        }
    }
    for (int i = 0; i < best.count; ++i) {
        const int16_t* center       = best.center[i];
        params->cdef_y_strength[i]  = 4 * (center[0] / 16) + (center[1] == 64 ? 3 : center[1] / 16);
        params->cdef_uv_strength[i] = 4 * (center[2] / 16) + (center[3] == 64 ? 3 : center[3] / 16);
    }
    return best;
}

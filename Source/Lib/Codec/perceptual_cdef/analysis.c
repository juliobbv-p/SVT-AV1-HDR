/* Bounded source signatures. No reconstructed pixels, metric scores or image
 * identity enter these statistics or early whole-family strength votes. */
#include "analysis.h"
#include "common_dsp_rtcd.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static double signal_ratio(int64_t numerator, int64_t denominator) {
    return (double)numerator / (double)(denominator > 0 ? denominator : 1);
}

/* Center ordinal 0/1 at one/three quarters of the nominal axis. Small regions
 * start at zero; sampling helpers supply any required visible-edge replication. */
static INLINE int source_cdef_probe_origin(int length, int size, int ordinal) {
    const int origin = ((ordinal ? 3 : 1) * length) / 4 - size / 2;
    return source_cdef_clip(origin, 0, (length > size ? length : size) - size);
}

/* Pack four square probes centered on the region's quarter points. Nominal
 * dimensions fix their positions; positive visible dimensions bound reads,
 * with edge replication when a probe extends beyond the visible image. */
void svt_aom_source_cdef_sample_windows(const uint8_t* source, int stride, int nominal_width, int nominal_height,
                                        int width, int height, uint8_t* output, int patch_stride) {
    const int size = 8;
    for (int patch = 0; patch < 4; ++patch) {
        const int x = source_cdef_probe_origin(nominal_width, size, patch & 1);
        const int y = source_cdef_probe_origin(nominal_height, size, patch >> 1);
        if (x + size <= width && y + size <= height) {
            for (int row = 0; row < size; ++row) {
                memcpy(output + patch * patch_stride + row * size, source + (y + row) * stride + x, size);
            }
            continue;
        }
        for (int row = 0; row < size; ++row) {
            const uint8_t* input = source + source_cdef_clip(y + row, 0, height - 1) * stride;
            for (int column = 0; column < size; ++column) {
                output[patch * patch_stride + row * size + column] = input[source_cdef_clip(x + column, 0, width - 1)];
            }
        }
    }
}

typedef struct Continuity {
    int64_t energy, signed_energy, product, denominator, inner_energy, laplacian;
} Continuity;

/* Accumulate adjacent-pixel gradients, their spatial correlation, and interior
 * Laplacian energy from one packed 8x8 probe. out is additive across probes
 * and planes; dx/dy retain the 7x7 stencil for additional signal reductions. */
static void accumulate_continuity(const uint8_t* pixels, int dx[49], int dy[49], Continuity* out) {
    int64_t sum_x = 0, sum_y = 0;
    for (int row = 0; row < 7; ++row) {
        for (int column = 0; column < 7; ++column) {
            const int i = row * 7 + column, p = row * 8 + column;
            dx[i]            = pixels[p + 1] - pixels[p];
            dy[i]            = pixels[p + 8] - pixels[p];
            const int energy = dx[i] * dx[i] + dy[i] * dy[i];
            out->energy += energy;
            sum_x += dx[i];
            sum_y += dy[i];
            if (row < 6 && column < 6) {
                const int center = p + 9;
                const int lap    = 4 * pixels[center] - pixels[center - 8] - pixels[center + 8] - pixels[center - 1] -
                    pixels[center + 1];
                out->inner_energy += energy;
                out->laplacian += lap * lap;
            }
        }
    }
    out->signed_energy += sum_x * sum_x + sum_y * sum_y;
    for (int axis = 0; axis < 2; ++axis) {
        const int* values = axis ? dy : dx;
        for (int row = 0; row < 7; ++row) {
            for (int column = 0; column < 7; ++column) {
                const int i = row * 7 + column, a = values[i];
                if (row) {
                    const int b = values[i - 7];
                    out->product += 2 * a * b;
                    out->denominator += a * a + b * b;
                }
                if (column) {
                    const int b = values[i - 1];
                    out->product += 2 * a * b;
                    out->denominator += a * a + b * b;
                }
            }
        }
    }
}

/* Count quiet pixels beside strong edges in the 6x6 Sobel interior. An optional
 * eight-bin histogram accumulates gradient magnitude by unsigned orientation,
 * distinguishing coherent strokes from texture without a screen-content flag. */
static int sobel_patch(const uint8_t* p, int64_t* histogram) {
    int magnitude[36], exposed = 0;
    for (int row = 0; row < 6; ++row) {
        for (int column = 0; column < 6; ++column) {
            const int i  = row * 8 + column;
            const int gx = p[i + 2] + 2 * p[i + 10] + p[i + 18] - p[i] - 2 * p[i + 8] - p[i + 16];
            const int gy = p[i + 16] + 2 * p[i + 17] + p[i + 18] - p[i] - 2 * p[i + 1] - p[i + 2];
            const int ax = abs(gx), ay = abs(gy);
            magnitude[row * 6 + column] = ax + ay;
            if (histogram) {
                const int major = ax > ay ? ax : ay, minor = ax < ay ? ax : ay;
                int       bin = 256 * minor <= 51 * major ? 0 : 256 * minor <= 171 * major ? 1 : 2;
                if (ax < ay) {
                    bin = 4 - bin;
                }
                if ((gx < 0) != (gy < 0)) {
                    bin = (8 - bin) % 8;
                }
                histogram[bin] += ax + ay;
            }
        }
    }
    for (int row = 0; row < 6; ++row) {
        for (int column = 0; column < 6; ++column) {
            const int i        = row * 6 + column;
            const int neighbor = (row && magnitude[i - 6] >= 64) || (row < 5 && magnitude[i + 6] >= 64) ||
                (column && magnitude[i - 1] >= 64) || (column < 5 && magnitude[i + 1] >= 64);
            exposed += magnitude[i] <= 16 && neighbor;
        }
    }
    return exposed;
}

/* Retain the two largest HOG bins, including equal magnitudes in distinct bins */
static INLINE void update_hog_peaks(int64_t value, int64_t* first, int64_t* second) {
    if (value >= *first) {
        *second = *first;
        *first  = value;
    } else if (value > *second) {
        *second = value;
    }
}

/* Reduce shared probe spectra and Y/U/V gradients into normalized regional
 * signals: activity, orientation, periodicity, edge exposure and color detail.
 * uv stores an 8x8 U probe followed by an 8x8 V probe for each Y probe. */
static void source_signatures(const uint8_t y[4][64], const uint8_t uv[4][128], const SourceCdefCell cells[4],
                              double out[SOURCE_CDEF_SIGNAL_FIELDS]) {
    int64_t    ac = 0, high = 0, peaks = 0, hog[8] = {0}, local_hog = 0, hog_total = 0;
    int64_t    gradient = 0, quiet_gradient = 0, weak_count = 0, weak_curvature = 0, broad = 0;
    int64_t    exposed = 0, uv_sum[2] = {0}, uv_squared[2] = {0}, uv_absolute = 0, uv_signed = 0;
    int        quiet_patch = 0, flat_two = 0, active_patch = 0;
    Continuity luma = {0}, color = {0};
    double     fine_energy[2] = {0}, period_energy[2][2] = {{0}};
    for (int patch = 0; patch < 4; ++patch) {
        const uint8_t*        p      = y[patch];
        const SourceCdefCell* cell   = &cells[patch];
        const int64_t         energy = cell->energy, peak = cell->peak;
        high += cell->high;
        ac += energy;
        peaks += peak;
        quiet_patch += energy <= 4 * 4096;
        flat_two += energy <= 2 * 4096;
        active_patch += energy >= 64 * 4096;
        int dx[49], dy[49];
        accumulate_continuity(p, dx, dy, &luma);
        for (int row = 0; row < 7; ++row) {
            for (int column = 0; column < 7; ++column) {
                const int i = row * 7 + column, g = abs(dx[i]) + abs(dy[i]);
                gradient += g;
                quiet_gradient += g <= 2;
                if (row < 6 && column < 6 && g <= 4) {
                    const int center = (row + 1) * 8 + column + 1;
                    weak_curvature += abs(4 * p[center] - p[center - 8] - p[center + 8] - p[center - 1] -
                                          p[center + 1]);
                    ++weak_count;
                }
            }
        }
        int64_t histogram[8] = {0};
        exposed += sobel_patch(p, histogram);
        int64_t first = 0, second = 0;
        for (int bin = 0; bin < 8; ++bin) {
            const int64_t value = histogram[bin];
            hog[bin] += value;
            hog_total += value;
            update_hog_peaks(value, &first, &second);
        }
        local_hog += first + second;
        for (int row = 0; row < 8; ++row) {
            for (int column = 0; column < 4; ++column) {
                broad += abs(p[row * 8 + column + 4] - p[row * 8 + column]);
            }
        }
        for (int axis = 0; axis < 2; ++axis) {
            fine_energy[axis] += cell->fine[axis];
            for (int which = 0; which < 2; ++which) {
                period_energy[which][axis] += cell->periodic[which][axis];
            }
        }
        int uv_dx[2][49], uv_dy[2][49];
        for (int plane = 0; plane < 2; ++plane) {
            const uint8_t* q = uv[patch] + plane * 64;
            accumulate_continuity(q, uv_dx[plane], uv_dy[plane], &color);
            for (int i = 0; i < 64; ++i) {
                uv_sum[plane] += q[i];
                uv_squared[plane] += q[i] * q[i];
            }
        }
        for (int i = 0; i < 49; ++i) {
            uv_absolute += abs(uv_dx[0][i] * uv_dx[1][i]) + abs(uv_dy[0][i] * uv_dy[1][i]);
            uv_signed += uv_dx[0][i] * uv_dx[1][i] + uv_dy[0][i] * uv_dy[1][i];
        }
    }
    int64_t first = 0, second = 0;
    for (int bin = 0; bin < 8; ++bin) {
        update_hog_peaks(hog[bin], &first, &second);
    }
    double periodic = 0;
    for (int which = 0; which < 2; ++which) {
        for (int axis = 0; axis < 2; ++axis) {
            periodic = fmax(periodic, period_energy[which][axis] / fmax(1, fine_energy[axis]));
        }
    }
    out[SOURCE_CDEF_AC]             = (double)ac / (4 * 4096);
    out[SOURCE_CDEF_HIGH_VARIANCE]  = (double)high / (4 * 4096);
    out[SOURCE_CDEF_HIGH_FRACTION]  = signal_ratio(high, ac);
    out[SOURCE_CDEF_PEAK_FRACTION]  = signal_ratio(peaks, ac);
    out[SOURCE_CDEF_QUIET_PATCH]    = quiet_patch / 4.0;
    out[SOURCE_CDEF_FLAT_TWO]       = flat_two / 4.0;
    out[SOURCE_CDEF_LOCAL_HOG]      = signal_ratio(local_hog, hog_total);
    out[SOURCE_CDEF_GLOBAL_HOG]     = signal_ratio(first + second, hog_total);
    out[SOURCE_CDEF_EXPOSED]        = exposed / 144.0;
    out[SOURCE_CDEF_PERIODIC]       = periodic;
    out[SOURCE_CDEF_BROAD]          = broad / 128.0;
    out[SOURCE_CDEF_GRADIENT]       = gradient / 196.0;
    out[SOURCE_CDEF_QUIET_GRADIENT] = quiet_gradient / 196.0;
    out[SOURCE_CDEF_WEAK_CURVATURE] = signal_ratio(weak_curvature, weak_count);
    out[SOURCE_CDEF_UV_VARIANCE]    = ((double)(256 * uv_squared[0] - uv_sum[0] * uv_sum[0]) +
                                    (double)(256 * uv_squared[1] - uv_sum[1] * uv_sum[1])) /
        (2 * 65536);
    out[SOURCE_CDEF_COHERENCE]           = signal_ratio(luma.signed_energy, 49 * luma.energy);
    out[SOURCE_CDEF_CORRELATION]         = signal_ratio(luma.product, luma.denominator);
    out[SOURCE_CDEF_CURVATURE]           = signal_ratio(luma.laplacian, luma.inner_energy);
    out[SOURCE_CDEF_UV_COHERENCE]        = signal_ratio(color.signed_energy, 49 * color.energy);
    out[SOURCE_CDEF_UV_CURVATURE]        = signal_ratio(color.laplacian, color.inner_energy);
    out[SOURCE_CDEF_UV_AGREEMENT]        = signal_ratio(2 * uv_absolute, color.energy);
    out[SOURCE_CDEF_UV_ENERGY]           = color.energy / 392.0;
    out[SOURCE_CDEF_ACTIVE_PATCH]        = active_patch / 4.0;
    out[SOURCE_CDEF_UV_SIGNED_AGREEMENT] = signal_ratio(2 * uv_signed, color.energy);
}

/* Floor the denominator at one to suppress unstable ratios in low-energy probes */
static double probe_ratio(double numerator, double denominator) {
    return numerator / fmax(1, denominator);
}

/* Measure AC/high-band energy, the largest AC coefficient, and the Sobel
 * structure tensor of an 8x8 byte probe. The caller supplies a zeroed cell;
 * constant probes return zero without running the transform or gradients. */
int svt_aom_source_cdef_cell_c(const uint8_t* source, ptrdiff_t stride, SourceCdefCell* cell) {
    uint8_t       different = 0;
    const uint8_t first     = source[0];

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            different |= (uint8_t)(source[y * stride + x] ^ first);
        }
    }

    if (!different) {
        return 0;
    }

    int16_t pixels[64];
    int32_t coefficients[64];
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            pixels[y * 8 + x] = source[y * stride + x];
        }
    }
    // Use the defined C coefficient layout: dispatched SATD implementations
    // may permute outputs, which is harmless for SATD but not frequency bands
    svt_aom_hadamard_8x8_c(pixels, 8, coefficients);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            if (!(x | y)) {
                continue;
            }
            const int64_t coefficient = coefficients[y * 8 + x], energy = coefficient * coefficient;
            cell->energy += energy;
            if (energy > cell->peak) {
                cell->peak = energy;
            }
            if (x >= 4 || y >= 4) {
                cell->high += energy;
            }
        }
    }

    for (int y = 0; y < 6; ++y) {
        for (int x = 0; x < 6; ++x) {
            const uint8_t* p  = source + y * stride + x;
            const int      dx = p[2] + 2 * p[stride + 2] + p[2 * stride + 2] - p[0] - 2 * p[stride] - p[2 * stride];
            const int      dy = p[2 * stride] + 2 * p[2 * stride + 1] + p[2 * stride + 2] - p[0] - 2 * p[1] - p[2];
            cell->xx += dx * dx;
            cell->yy += dy * dy;
            cell->xy += dx * dy;
        }
    }

    return 1;
}

/* Extend a zeroed source cell with lag-2/lag-4 periodicity and six structure
 * measures: flat/weak differences, sign consistency, reversals, weak continuity
 * and planar energy. These separate faint grain from ramps and repeated lines. */
static void measure_source_probe(const uint8_t* source, ptrdiff_t stride, SourceCdefCell* cell, double* structure) {
    if (!svt_aom_source_cdef_cell(source, stride, cell)) {
        structure[0] = 1;
        return;
    }
    const double difference = (double)(cell->xx - cell->yy), product = (double)cell->xy;
    cell->direction = sqrt(difference * difference + 4 * product * product);
    int gradients[2][56], zero = 0, weak = 0, absolute = 0, signed_sum[2] = {0};
    for (int axis = 0; axis < 2; ++axis) {
        const ptrdiff_t step = axis ? stride : 1, other = axis ? 1 : stride;
        int64_t         fine = 0;
        for (int row = 0; row < 8; ++row) {
            for (int x = 0; x < 7; ++x) {
                const uint8_t* p          = source + row * other + x * step;
                const int      difference = p[step] - p[0];
                fine += difference * difference;
                gradients[axis][row * 7 + x] = difference;
                zero += difference == 0;
                weak += difference != 0 && abs(difference) <= 4;
                absolute += abs(difference);
                signed_sum[axis] += difference;
            }
        }
        cell->fine[axis] = (double)fine / 56;
        for (int which = 0; which < 2; ++which) {
            const int lag      = which ? 4 : 2;
            int64_t   repeated = 0;
            for (int row = 0; row < 8; ++row) {
                for (int x = 0; x < 8 - lag; ++x) {
                    const uint8_t* p          = source + row * other + x * step;
                    const int      difference = p[lag * step] - p[0];
                    repeated += difference * difference;
                }
            }
            cell->periodic[which][axis] = fmax(0, cell->fine[axis] - (double)repeated / (8 * (8 - lag)));
        }
    }
    int reversals = 0, eligible = 0, continuous = 0, possible = 0;
    for (int axis = 0; axis < 2; ++axis) {
        for (int row = 0; row < 8; ++row) {
            for (int x = 0; x < 7; ++x) {
                const int index = row * 7 + x, first_difference = gradients[axis][index];
                if (x) {
                    const int previous = gradients[axis][index - 1];
                    reversals += first_difference * previous < 0;
                    eligible += first_difference != 0 && previous != 0;
                }
                if (row) {
                    const int previous      = gradients[axis][index - 7];
                    const int first_weak    = first_difference != 0 && abs(first_difference) <= 4;
                    const int previous_weak = previous != 0 && abs(previous) <= 4;
                    continuous += first_difference * previous > 0 && first_weak && previous_weak;
                    possible += first_weak || previous_weak;
                }
            }
        }
    }
    int64_t covariance_x = 0, covariance_y = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            covariance_x += source[y * stride + x] * (2 * x - 7);
            covariance_y += source[y * stride + x] * (2 * y - 7);
        }
    }
    const double cx = (double)covariance_x, cy = (double)covariance_y;
    structure[0] = zero / 112.0;
    structure[1] = weak / 112.0;
    structure[2] = probe_ratio(abs(signed_sum[0]) + abs(signed_sum[1]), absolute);
    structure[3] = probe_ratio(reversals, eligible);
    structure[4] = probe_ratio(continuous, possible);
    structure[5] = fmin(1, probe_ratio((cx * cx + cy * cy) / 1344, cell->energy / 64.0));
}

/* Measure each packed probe once, retaining its cell for regional signatures.
 * Walsh energy divided by 4096 gives population variance; remaining fields
 * normalize directionality and periodicity against the same measured energy. */
static void source_probes(const uint8_t source[4][64], double output[4][SOURCE_CDEF_PROBE_FIELDS],
                          SourceCdefCell cells[4]) {
    memset(output, 0, sizeof(double) * 4 * SOURCE_CDEF_PROBE_FIELDS);
    for (int patch = 0; patch < 4; ++patch) {
        SourceCdefCell* cell   = &cells[patch];
        double*         result = output[patch];
        measure_source_probe(source[patch], 8, cell, result + SOURCE_CDEF_PROBE_ZERO_DIFFERENCES);
        result[SOURCE_CDEF_PROBE_VARIANCE]      = cell->energy / 4096.0;
        result[SOURCE_CDEF_PROBE_HIGH_VARIANCE] = cell->high / 4096.0;
        result[SOURCE_CDEF_PROBE_HIGH_FRACTION] = probe_ratio(cell->high, cell->energy);
        result[SOURCE_CDEF_PROBE_COHERENCE]     = probe_ratio(cell->direction, cell->xx + cell->yy);
        result[SOURCE_CDEF_PROBE_PEAK]          = probe_ratio(cell->peak, cell->energy);
        result[SOURCE_CDEF_PROBE_PERIODICITY]   = fmax(
            fmax(probe_ratio(cell->periodic[0][0], cell->fine[0]), probe_ratio(cell->periodic[0][1], cell->fine[1])),
            fmax(probe_ratio(cell->periodic[1][0], cell->fine[0]), probe_ratio(cell->periodic[1][1], cell->fine[1])));
    }
}

/* Produce both per-probe features and regional Y/UV signatures, sharing the
 * luma transforms between them. All inputs are packed eight-bit source proxies;
 * the output depends on pixels alone, with no reconstruction or qindex. */
void svt_aom_source_cdef_probe_signatures(const uint8_t y[4][64], const uint8_t uv[4][128],
                                          double signals[SOURCE_CDEF_SIGNAL_FIELDS],
                                          double probes[4][SOURCE_CDEF_PROBE_FIELDS]) {
    SourceCdefCell cells[4] = {0};
    source_probes(y, probes, cells);
    source_signatures(y, uv, cells, signals);
}

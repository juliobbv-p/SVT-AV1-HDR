/* SPDX-License-Identifier: BSD-2-Clause */
#include "aom_dsp_rtcd.h"
#include "sobel_partition_common.h"

enum { LAYOUT_NORMAL = 1, LAYOUT_RELAXED = 2, LAYOUT_HV_ONLY = 4 };

void svt_aom_sobel_partition_build_c(SobelPartitionMap* map, const uint8_t* src, ptrdiff_t stride, int fw, int fh,
                                     int x0, int y0, int size) {
    assert(fw > 0 && fh > 0);
    sobel_partition_reset_map(map, size);
    const int cells = size / 4;
    for (int cy = 0; cy < cells; ++cy) {
        int32_t row[SOBEL_PARTITION_TERMS] = {0};
        memset(map->prefix[cy + 1][0], 0, sizeof(row));
        for (int cx = 0; cx < cells; ++cx) {
            int32_t cell[SOBEL_PARTITION_TERMS] = {0};
            for (int sy = 0; sy < 4; sy += 2) {
                const int      y = clamp(y0 + 4 * cy + sy, 0, fh - 1);
                const uint8_t* m = src + y * stride;
                const uint8_t* t = src + clamp(y - 1, 0, fh - 1) * stride;
                const uint8_t* b = src + clamp(y + 1, 0, fh - 1) * stride;
                for (int sx = 0; sx < 4; sx += 2) {
                    const int x = clamp(x0 + 4 * cx + sx, 0, fw - 1);
                    {
                        int dx, dy;
                        sobel_gradient(t, m, b, clamp(x - 1, 0, fw - 1), x, clamp(x + 1, 0, fw - 1), &dx, &dy);
                        const int bin = svt_aom_intra_hog_bin(dx, dy);
                        const int ax = dx < 0 ? -dx : dx, ay = dy < 0 ? -dy : dy;
                        cell[XX] += dx * dx;
                        cell[XY] += dx * dy;
                        cell[YY] += dy * dy;
                        cell[HOG + bin] += ax + ay;
                    }
                    cell[XSUM] += (4 * cx + sx) * m[x];
                    cell[YSUM] += (4 * cy + sy) * m[x];
                    cell[SUM] += m[x];
                    cell[SUM2] += m[x] * m[x];
                    ++cell[COUNT];
                }
            }
            sobel_partition_accumulate_cell(map, cy, cx, row, cell);
        }
    }
}

static uint32_t log2_q8(uint64_t value) {
    assert(value);
#if defined(__GNUC__) || defined(__clang__)
    const unsigned exponent = 63u - (unsigned)__builtin_clzll(value);
#else
    unsigned exponent = 0;
    uint64_t tmp      = value;
    while (tmp >>= 1) {
        ++exponent;
    }
#endif
    const uint64_t base = (uint64_t)1 << exponent;
    /* Every caller has value >= 256. Division by this exact power of two
     * is a shift; avoid a runtime integer divide in every region cost. */
    assert(exponent >= 8);
    return 256 * exponent + (uint32_t)((value - base) >> (exponent - 8));
}

static void region_sums(const SobelPartitionMap* map, int x, int y, int w, int h, int64_t s[SOBEL_PARTITION_TERMS]) {
    assert(w >= 4 && h >= 4 && !(x & 3) && !(y & 3) && !(w & 3) && !(h & 3));
    assert(x >= 0 && y >= 0 && x + w <= map->size && y + h <= map->size);
    const int x0 = x / 4, y0 = y / 4, x1 = (x + w) / 4, y1 = (y + h) / 4;
    for (int k = 0; k < SOBEL_PARTITION_TERMS; ++k) {
        s[k] = (int64_t)map->prefix[y1][x1][k] + map->prefix[y0][x0][k] - map->prefix[y0][x1][k] -
            map->prefix[y1][x0][k];
    }
}

typedef struct SobelHistogramPeaks {
    uint32_t total, pair;
} SobelHistogramPeaks;

static SobelHistogramPeaks hog_peaks(const int64_t histogram[8]) {
    uint32_t first = 0, second = 0, total = 0;
    for (int k = 0; k < 8; ++k) {
        const uint32_t value = (uint32_t)histogram[k];
        total += value;
        if (value > first) {
            second = first;
            first  = value;
        } else if (value > second) {
            second = value;
        }
    }
    // Strong orientations can be orthogonal
    return (SobelHistogramPeaks){total, first + second};
}

static uint32_t coherence_q8(int64_t xx, int64_t yy, int64_t xy) {
    const uint64_t trace = xx + yy, delta2 = (xx - yy) * (xx - yy), cross = 4 * xy * xy;
    /* Divide the denominator, avoiding overflow from scaling the numerator. */
    const uint64_t c = (delta2 + cross) / ((trace * trace + 255) / 256 + 1);
    return c > 256 ? 256 : (uint32_t)c;
}

static SobelStructure sobel_structure(const SobelPartitionMap* map, int x, int y, int size) {
    int64_t s[SOBEL_PARTITION_TERMS];
    region_sums(map, x, y, size, size, s);
    const SobelHistogramPeaks peaks = hog_peaks(s + HOG);
    const int64_t             total = peaks.total, pair = peaks.pair;
    const uint64_t            trace        = s[XX] + s[YY];
    uint64_t                  local_energy = 0;
    const int                 cell         = size < 8 ? size : 8;
    for (int yy = y; yy < y + size; yy += cell) {
        for (int xx = x; xx < x + size; xx += cell) {
            int64_t t[SOBEL_PARTITION_TERMS];
            region_sums(map, xx, yy, cell, cell, t);
            local_energy += (uint64_t)(t[XX] + t[YY]) * coherence_q8(t[XX], t[YY], t[XY]);
        }
    }
    const uint64_t concentration = 256 * (uint64_t)s[COUNT] * trace / ((uint64_t)total * total + 1);
    return (SobelStructure){coherence_q8(s[XX], s[YY], s[XY]),
                            (uint16_t)(local_energy / (trace + 1)),
                            (uint16_t)(256 * pair / (total + 1)),
                            (uint16_t)(concentration > 65535 ? 65535 : concentration),
                            (uint32_t)(trace / s[COUNT])};
}

SobelSpatial svt_aom_sobel_partition_spatial(const SobelPartitionMap* map, int x, int y, int size) {
    int64_t s[SOBEL_PARTITION_TERMS];
    region_sums(map, x, y, size, size, s);
    const uint64_t total    = s[XX] + s[YY];
    const int      half     = size / 2;
    uint64_t       weighted = 0, minimum = UINT64_MAX, maximum = 0, energy[4];
    for (int i = 0; i < 4; ++i) {
        int64_t q[SOBEL_PARTITION_TERMS];
        region_sums(map, x + (i & 1) * half, y + (i >> 1) * half, half, half, q);
        energy[i] = q[XX] + q[YY];
        weighted += energy[i] * coherence_q8(q[XX], q[YY], q[XY]);
        if (energy[i] < minimum) {
            minimum = energy[i];
        }
        if (energy[i] > maximum) {
            maximum = energy[i];
        }
    }
    uint32_t quiet = 0;
    for (int i = 0; i < 4; ++i) {
        quiet += 16 * energy[i] < total;
    }
    return (SobelSpatial){(uint16_t)(weighted / (total + 1)),
                          (uint16_t)(1024 * (maximum - minimum) / (total + 1)),
                          (uint16_t)(64 * quiet),
                          (int16_t)(256 * (s[XX] - s[YY]) / (int64_t)(total + 1))};
}

static int confident_sums(const int64_t s[SOBEL_PARTITION_TERMS]) {
    const int64_t trace = s[XX] + s[YY], difference = s[XX] - s[YY];
    /* Normalize activity for the two-pixel sampling lattice. */
    if (trace < 16 * s[COUNT]) {
        return 0;
    }
    if (2 * (difference * difference + 4 * s[XY] * s[XY]) >= trace * trace) {
        return 1;
    }
    const SobelHistogramPeaks peaks = hog_peaks(s + HOG);
    return peaks.total >= 4 * s[COUNT] && 100u * peaks.pair >= 60u * peaks.total;
}

/* Dyadic square regions recur as a parent's children and as independent
 * SQ/NSQ planning nodes. Cache both cost and confidence from one query. */
static int square_index(const SobelPartitionMap* map, int x, int y, int size) {
    const int side = map->size / size;
    return (side * side - 1) / 3 + (y / size) * side + x / size;
}

int svt_aom_sobel_partition_confident(const SobelPartitionMap* map, int x, int y, int size) {
    assert(size >= 4 && size <= map->size && !(size & (size - 1)));
    assert(x >= 0 && y >= 0 && x + size <= map->size && y + size <= map->size);
    if (map->cached_qstep && !(x % size) && !(y % size)) {
        const uint8_t state = map->square_state[square_index(map, x, y, size)];
        if (state >= 2) {
            return state == 3;
        }
    }
    int64_t s[SOBEL_PARTITION_TERMS];
    region_sums(map, x, y, size, size, s);
    return confident_sums(s);
}

/* These descriptors depend only on the source map. A fresh SB invalidates
 * every entry; qstep and coding decisions never enter this cache. */
SobelStructure svt_aom_sobel_partition_structure_cached(SobelPartitionMap* map, int x, int y, int size) {
    assert(size >= 4 && size <= map->size && !(size & (size - 1)));
    assert(x >= 0 && y >= 0 && x + size <= map->size && y + size <= map->size);
    if (size < 8 || x % size || y % size) {
        return sobel_structure(map, x, y, size);
    }
    const int index = square_index(map, x, y, size);
    assert(index >= 0 && index < SOBEL_PARTITION_LAYOUT_NODES);
    if (!map->structure_state[index]) {
        map->structure_cache[index] = sobel_structure(map, x, y, size);
        map->structure_state[index] = 1;
    }
    return map->structure_cache[index];
}

static uint64_t region_cost(SobelPartitionMap* map, int x, int y, int w, int h, int qstep, int* confidence) {
    const int cacheable = w == h && !(x % w) && !(y % h);
    const int index     = cacheable ? square_index(map, x, y, w) : 0;
    if (cacheable && map->square_state[index]) {
        if (confidence) {
            if (map->square_state[index] == 1) {
                int64_t sums[SOBEL_PARTITION_TERMS];
                region_sums(map, x, y, w, h, sums);
                map->square_state[index] = 2 + confident_sums(sums);
            }
            *confidence = map->square_state[index] == 3;
        }
        return map->square_cost[index];
    }
    int64_t s[SOBEL_PARTITION_TERMS];
    region_sums(map, x, y, w, h, s);
    if (confidence) {
        *confidence = confident_sums(s);
    }
    const int64_t n        = s[COUNT];
    int64_t       variance = s[SUM2] - s[SUM] * s[SUM] / n;
    /* Least-squares plane on the actual two-pixel sample lattice. Using the
     * average Sobel derivative instead was biased by the region halo and
     * falsely favored splits on a clean ramp at a frame boundary. */
    const int64_t cx2      = 2 * s[XSUM] - (2 * x + w - 2) * s[SUM];
    const int64_t cy2      = 2 * s[YSUM] - (2 * y + h - 2) * s[SUM];
    const int64_t plane    = 3 * cx2 * cx2 / (n * (w * w - 4)) + 3 * cy2 * cy2 / (n * (h * h - 4));
    variance               = variance > plane ? variance - plane : 0;
    int64_t tensor_penalty = 0, hog_penalty = 0;
    {
        const int64_t trace       = s[XX] + s[YY];
        const int64_t determinant = s[XX] * s[YY] - s[XY] * s[XY];
        tensor_penalty            = determinant > 0 ? 2 * (determinant / (trace + 1)) : 0;
    }
    {
        const SobelHistogramPeaks peaks = hog_peaks(s + HOG);
        const int64_t             mixed = peaks.total - peaks.pair;
        hog_penalty                     = mixed * mixed / (8 * n);
    }
    /* Boundary gradients cannot make a perfectly predictable source plane
     * complex. Bound the extra orientation penalties by unexplained energy. */

    uint64_t residual = variance + (tensor_penalty < variance ? tensor_penalty : variance) +
        (hog_penalty < variance ? hog_penalty : variance);
    const uint64_t noise    = qstep >= 8 ? (uint64_t)(qstep / 8) : 1;
    const uint64_t ratio_q8 = 256 + 256 * residual / (n * noise * noise);
    uint64_t       cost     = 2 * n * (log2_q8(ratio_q8) - 8 * 256) + SOBEL_PARTITION_BLOCK_BITS * 256;

    if (cacheable) {
        map->square_cost[index]  = cost;
        map->square_state[index] = confidence ? 2 + *confidence : 1;
    }
    return cost;
}

static void save_layout_cost(SobelPartitionMap* map, int index, int state, const uint64_t costs[SOBEL_SHAPES]) {
    if (index < 0) {
        return;
    }
    memcpy(map->layout_cost[index], costs, sizeof(map->layout_cost[index]));
    map->layout_state[index] = (uint8_t)state;
}

void svt_aom_sobel_partition_costs(SobelPartitionMap* map, int x, int y, int size, int qstep, unsigned flags,
                                   uint64_t costs[SOBEL_SHAPES]) {
    assert(size >= 4 && size <= map->size && !(size & (size - 1)));
    assert(qstep > 0);
    if (map->cached_qstep != qstep) {
        map->cached_qstep = qstep;
        memset(map->square_state, 0, sizeof(map->square_state));
        memset(map->layout_state, 0, sizeof(map->layout_state));
    }
    const int index = size >= 8 && !(x % size) && !(y % size) ? square_index(map, x, y, size) : -1;
    assert(index < SOBEL_PARTITION_LAYOUT_NODES);
    const int relax_confidence = flags & SOBEL_COST_RELAX_CONFIDENCE;
    const int hv_only          = flags & SOBEL_COST_HV_ONLY;
    const int needed           = relax_confidence ? LAYOUT_RELAXED : LAYOUT_NORMAL;
    const int cached_state     = index >= 0 ? map->layout_state[index] : 0;
    if ((cached_state & needed) && (hv_only || !(cached_state & LAYOUT_HV_ONLY))) {
        memcpy(costs, map->layout_cost[index], sizeof(map->layout_cost[index]));
        return;
    }
    for (int i = 0; i < SOBEL_SHAPES; ++i) {
        costs[i] = UINT64_MAX;
    }
    int confident   = 0;
    costs[SOBEL_SQ] = region_cost(map, x, y, size, size, qstep, size > 4 ? &confident : NULL);
    if (size == 4 || (!confident && !relax_confidence)) {
        save_layout_cost(map, index, LAYOUT_NORMAL, costs);
        return;
    }
    const int      state = confident ? LAYOUT_NORMAL | LAYOUT_RELAXED : LAYOUT_RELAXED;
    const int      h = size / 2, q = size / 4;
    const uint64_t syntax = 256;
    uint64_t       h2[2], v2[2], sq[4];
    for (int i = 0; i < 2; ++i) {
        h2[i] = region_cost(map, x, y + i * h, size, h, qstep, NULL);
        v2[i] = region_cost(map, x + i * h, y, h, size, qstep, NULL);
    }
    costs[SOBEL_H2] = syntax + h2[0] + h2[1];
    costs[SOBEL_V2] = syntax + v2[0] + v2[1];
    if (hv_only) {
        save_layout_cost(map, index, state | LAYOUT_HV_ONLY, costs);
        return;
    }
    for (int i = 0; i < 4; ++i) {
        sq[i] = region_cost(map, x + (i & 1) * h, y + (i >> 1) * h, h, h, qstep, NULL);
    }

    costs[SOBEL_SPLIT] = syntax + sq[0] + sq[1] + sq[2] + sq[3];
    if (size < 16) {
        save_layout_cost(map, index, state, costs);
        return;
    }
    costs[SOBEL_HA] = 2 * syntax + sq[0] + sq[1] + h2[1];
    costs[SOBEL_HB] = 2 * syntax + h2[0] + sq[2] + sq[3];
    costs[SOBEL_VA] = 2 * syntax + sq[0] + sq[2] + v2[1];
    costs[SOBEL_VB] = 2 * syntax + v2[0] + sq[1] + sq[3];
    if (size == 128) {
        save_layout_cost(map, index, state, costs);
        return;
    } /* AV1 excludes H4/V4 at 128. */
    costs[SOBEL_H4] = costs[SOBEL_V4] = 2 * syntax;
    for (int i = 0; i < 4; ++i) {
        costs[SOBEL_H4] += region_cost(map, x, y + i * q, size, q, qstep, NULL);
        costs[SOBEL_V4] += region_cost(map, x + i * q, y, q, size, qstep, NULL);
    }
    save_layout_cost(map, index, state, costs);
}

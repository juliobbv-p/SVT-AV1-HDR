/* SPDX-License-Identifier: BSD-2-Clause */
#include <arm_neon.h>

#include "aom_dsp_rtcd.h"
#include "intra_classifier_neon.h"
#include "sobel_partition_common.h"

// Eight centers on a two-pixel lattice with loads from x - 1 through x + 15
static inline void sobel_row_neon(const uint8_t* t, const uint8_t* m, const uint8_t* b, int16_t* gx, int16_t* gy,
                                  uint16_t* bins) {
    const uint8x8x2_t tl = vld2_u8(t - 1), ml = vld2_u8(m - 1), bl = vld2_u8(b - 1);
    const uint8x8_t   tr = vext_u8(tl.val[0], vdup_n_u8(t[15]), 1);
    const uint8x8_t   mr = vext_u8(ml.val[0], vdup_n_u8(m[15]), 1);
    const uint8x8_t   br = vext_u8(bl.val[0], vdup_n_u8(b[15]), 1);
    int16x8_t         dx = vaddq_s16(vreinterpretq_s16_u16(vsubl_u8(tr, tl.val[0])),
                             vreinterpretq_s16_u16(vsubl_u8(br, bl.val[0])));
    dx                   = vaddq_s16(dx, vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(mr, ml.val[0])), 1));
    int16x8_t dy         = vaddq_s16(vreinterpretq_s16_u16(vsubl_u8(bl.val[0], tl.val[0])),
                             vreinterpretq_s16_u16(vsubl_u8(br, tr)));
    dy                   = vaddq_s16(dy, vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(bl.val[1], tl.val[1])), 1));
    dx                   = intra_sobel_normalize_neon(dx);
    dy                   = intra_sobel_normalize_neon(dy);
    vst1q_s16(gx, dx);
    vst1q_s16(gy, dy);
    vst1q_u16(bins, intra_hog_bin_neon(dx, dy));
}

void svt_aom_sobel_partition_build_neon(SobelPartitionMap* map, const uint8_t* src, ptrdiff_t stride, int fw, int fh,
                                        int x0, int y0, int size) {
    assert(fw > 0 && fh > 0);
    sobel_partition_reset_map(map, size);
    const int cells = size / 4;
    for (int cy = 0; cy < cells; ++cy) {
        int16_t  gx[2][SOBEL_PARTITION_MAX_SIZE / 2], gy[2][SOBEL_PARTITION_MAX_SIZE / 2];
        uint16_t bins[2][SOBEL_PARTITION_MAX_SIZE / 2];
        for (int sy = 0; sy < 4; sy += 2) {
            const int      y = clamp(y0 + 4 * cy + sy, 0, fh - 1);
            const uint8_t* t = src + clamp(y - 1, 0, fh - 1) * stride;
            const uint8_t* m = src + y * stride;
            const uint8_t* b = src + clamp(y + 1, 0, fh - 1) * stride;
            for (int sx = 0; sx < size;) {
                const int x = x0 + sx;
                if (sx + 16 <= size && x >= 1 && x + 16 < fw) {
                    sobel_row_neon(
                        t + x, m + x, b + x, gx[sy / 2] + sx / 2, gy[sy / 2] + sx / 2, bins[sy / 2] + sx / 2);
                    sx += 16;
                } else {
                    const int px = clamp(x, 0, fw - 1);
                    int       dx, dy;
                    sobel_gradient(t, m, b, clamp(px - 1, 0, fw - 1), px, clamp(px + 1, 0, fw - 1), &dx, &dy);
                    gx[sy / 2][sx / 2]   = dx;
                    gy[sy / 2][sx / 2]   = dy;
                    bins[sy / 2][sx / 2] = svt_aom_intra_hog_bin(dx, dy);
                    sx += 2;
                }
            }
        }
        const int      y    = 4 * cy;
        const int      row0 = clamp(y0 + y, 0, fh - 1), row1 = clamp(y0 + y + 2, 0, fh - 1);
        const uint8_t* rows[2]                    = {src + row0 * stride, src + row1 * stride};
        int32_t        row[SOBEL_PARTITION_TERMS] = {0};
        memset(map->prefix[cy + 1][0], 0, sizeof(row));
        for (int cx = 0; cx < cells; ++cx) {
            int32_t   cell[SOBEL_PARTITION_TERMS] = {0};
            const int x                           = 4 * cx;
            const int cols[2]                     = {clamp(x0 + x, 0, fw - 1), clamp(x0 + x + 2, 0, fw - 1)};
            const int a = rows[0][cols[0]], b = rows[0][cols[1]];
            const int c = rows[1][cols[0]], d = rows[1][cols[1]];
            const int sum = a + b + c + d;
            // The second sample in each row and column is two pixels from the first
            cell[SUM]   = sum;
            cell[SUM2]  = a * a + b * b + c * c + d * d;
            cell[XSUM]  = x * sum + 2 * (b + d);
            cell[YSUM]  = y * sum + 2 * (c + d);
            cell[COUNT] = 4;
            for (int sy = 0; sy < 4; sy += 2) {
                for (int sx = 0; sx < 4; sx += 2) {
                    {
                        int dx, dy;
                        dx            = gx[sy / 2][2 * cx + sx / 2];
                        dy            = gy[sy / 2][2 * cx + sx / 2];
                        const int bin = bins[sy / 2][2 * cx + sx / 2];
                        const int ax = dx < 0 ? -dx : dx, ay = dy < 0 ? -dy : dy;
                        cell[XX] += dx * dx;
                        cell[XY] += dx * dy;
                        cell[YY] += dy * dy;
                        cell[HOG + bin] += ax + ay;
                    }
                }
            }
            sobel_partition_accumulate_cell(map, cy, cx, row, cell);
        }
    }
}

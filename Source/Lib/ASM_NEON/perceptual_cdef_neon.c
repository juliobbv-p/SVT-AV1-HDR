/* Source-only CDEF reductions; coefficient bands preserve the trained model */
#include "perceptual_cdef/analysis.h"
#include "common_dsp_rtcd.h"
#include "hadamard_path_neon.h"
#include "transpose_neon.h"
#include <arm_neon.h>

/* Measure an 8x8 byte source cell's AC/high-band/peak energies and Sobel tensor
 * with the same band definitions as C. The caller provides a zeroed cell;
 * constant probes return zero without running butterflies or gradients. */
int svt_aom_source_cdef_cell_neon(const uint8_t* source, ptrdiff_t stride, SourceCdefCell* cell) {
    uint8_t         different   = 0;
    const uint8_t   first       = source[0];
    uint8x8_t       differences = vdup_n_u8(0);
    const uint8x8_t reference   = vdup_n_u8(first);
    for (int y = 0; y < 8; ++y) {
        differences = vorr_u8(differences, veor_u8(vld1_u8(source + y * stride), reference));
    }
    different = vmaxv_u8(differences);

    if (!different) {
        return 0;
    }
    // An eight-bit 8x8 source has |coefficient| <= 64*255, so both
    // butterfly passes fit signed 16 bits, including the unshifted DC term
    int16x8_t rows[8];
    for (int y = 0; y < 8; ++y) {
        rows[y] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(source + y * stride)));
    }
    hadamard_8x8_v_pass_neon(rows);
    transpose_elems_inplace_s16_8x8(rows, rows + 1, rows + 2, rows + 3, rows + 4, rows + 5, rows + 6, rows + 7);
    hadamard_8x8_v_pass_neon(rows);
    // SVT swaps two low-frequency axes relative to the model's Walsh order
    // Both orders have the same high half, AC energy and largest coefficient
    int32x4_t total = vdupq_n_s32(0), high = total, peak = total;
    for (int x = 0; x < 8; ++x) {
        int32x4_t       low   = vmull_s16(vget_low_s16(rows[x]), vget_low_s16(rows[x]));
        const int32x4_t upper = vmull_s16(vget_high_s16(rows[x]), vget_high_s16(rows[x]));
        if (!x) {
            low = vsetq_lane_s32(0, low, 0);
        }
        const int32x4_t combined = vaddq_s32(low, upper);
        total                    = vaddq_s32(total, combined);
        high                     = vaddq_s32(high, x >= 4 ? combined : upper);
        peak                     = vmaxq_s32(peak, vmaxq_s32(low, upper));
    }
    cell->energy = vaddvq_s32(total);
    cell->high   = vaddvq_s32(high);
    cell->peak   = vmaxvq_s32(peak);
    int32x4_t xx = vdupq_n_s32(0), yy = xx, xy = xx;
    int16x8_t above  = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(source)));
    int16x8_t middle = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(source + stride)));
    for (int y = 0; y < 6; ++y) {
        const int16x8_t below = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(source + (y + 2) * stride)));
        const int16x8_t a1 = vextq_s16(above, above, 1), a2 = vextq_s16(above, above, 2);
        const int16x8_t m2 = vextq_s16(middle, middle, 2);
        const int16x8_t b1 = vextq_s16(below, below, 1), b2 = vextq_s16(below, below, 2);
        int16x8_t       dx = vaddq_s16(vaddq_s16(vsubq_s16(a2, above), vsubq_s16(b2, below)),
                                 vshlq_n_s16(vsubq_s16(m2, middle), 1));
        int16x8_t       dy = vaddq_s16(vaddq_s16(vsubq_s16(below, above), vsubq_s16(b2, a2)),
                                 vshlq_n_s16(vsubq_s16(b1, a1), 1));
        // Only six interior columns are visible to the centered 3x3 operator
        dx     = vsetq_lane_s16(0, vsetq_lane_s16(0, dx, 6), 7);
        dy     = vsetq_lane_s16(0, vsetq_lane_s16(0, dy, 6), 7);
        xx     = vmlal_s16(vmlal_s16(xx, vget_low_s16(dx), vget_low_s16(dx)), vget_high_s16(dx), vget_high_s16(dx));
        yy     = vmlal_s16(vmlal_s16(yy, vget_low_s16(dy), vget_low_s16(dy)), vget_high_s16(dy), vget_high_s16(dy));
        xy     = vmlal_s16(vmlal_s16(xy, vget_low_s16(dx), vget_low_s16(dy)), vget_high_s16(dx), vget_high_s16(dy));
        above  = middle;
        middle = below;
    }
    cell->xx = vaddvq_s32(xx);
    cell->yy = vaddvq_s32(yy);
    cell->xy = vaddvq_s32(xy);

    return 1;
}

void svt_aom_source_cdef_accumulate_luma_neon(const uint8_t* source, int stride, int width, int height,
                                              SourceCdefRegion* region) {
    if (width < 12 || height < 6) {
        return;
    }
    const bool detail = width >= 24 && height >= 20;
    uint16x8_t luma = vdupq_n_u16(0), weak = vdupq_n_u16(0);
    uint16x8_t near = vdupq_n_u16(0), far = vdupq_n_u16(0);
    for (int gy = 0; gy < 2; ++gy) {
        for (int gx = 0; gx < 2; ++gx) {
            const int x0 = (2 + (2 * gx + 1) * (width - 12) / 4) & ~1;
            const int y0 = 1 + (2 * gy + 1) * (height - 5) / 4;
            for (int row = 0; row < 4; row += 2) {
                const uint8_t*   p         = source + (y0 + row) * stride + x0;
                const uint8x8_t  center    = vld1_u8(p);
                const uint16x8_t distance1 = vaddl_u8(vabd_u8(center, vld1_u8(p + 1)),
                                                      vabd_u8(center, vld1_u8(p + stride)));
                const uint16x8_t selected  = vandq_u16(vcgeq_u16(distance1, vdupq_n_u16(2)),
                                                      vcleq_u16(distance1, vdupq_n_u16(16)));
                luma                       = vaddw_u8(luma, center);
                weak                       = vaddq_u16(weak, vshrq_n_u16(selected, 15));
                if (detail) {
                    const uint16x8_t distance4 = vaddl_u8(vabd_u8(center, vld1_u8(p + 4)),
                                                          vabd_u8(center, vld1_u8(p + 4 * stride)));
                    near                       = vaddq_u16(near, distance1);
                    far                        = vaddq_u16(far, distance4);
                }
            }
        }
    }
    region->samples += 64;
    region->y_sum += vaddlvq_u16(luma);
    region->weak_gradients += vaddlvq_u16(weak);
    region->distance1 += vaddlvq_u16(near);
    region->distance4 += vaddlvq_u16(far);
}

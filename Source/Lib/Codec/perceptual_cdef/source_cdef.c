/* Shared source reductions and completed-region index handoff */
#include "common_dsp_rtcd.h"
#include "common_utils.h"
#include "pcs.h"
#include "sequence_control_set.h"

#include "utility.h"

// Sample four windows for brightness and weak gradients, adding lag-1 and lag-4 differences on larger regions
void svt_aom_source_cdef_accumulate_luma_c(const uint8_t* source, int stride, int width, int height,
                                           SourceCdefRegion* region) {
    if (width < 12 || height < 6) {
        return;
    }
    uint32_t   y_sum = 0, weak = 0, distance1 = 0, distance4 = 0;
    const bool detail = width >= 24 && height >= 20;
    for (int gy = 0; gy < 2; ++gy) {
        for (int gx = 0; gx < 2; ++gx) {
            const int x0 = (2 + (2 * gx + 1) * (width - 12) / 4) & ~1;
            const int y0 = 1 + (2 * gy + 1) * (height - 5) / 4;
            for (int row = 0; row < 4; row += 2) {
                for (int col = 0; col < 8; ++col) {
                    const uint8_t* p        = source + (y0 + row) * stride + x0 + col;
                    const int      gradient = abs((int)p[1] - p[0]) + abs((int)p[stride] - p[0]);
                    y_sum += p[0];
                    weak += gradient >= 2 && gradient <= 16;
                    if (detail) {
                        distance1 += gradient;
                        distance4 += abs((int)p[4] - p[0]) + abs((int)p[4 * stride] - p[0]);
                    }
                }
            }
        }
    }
    region->samples += 64;
    region->y_sum += y_sum;
    region->weak_gradients += weak;
    region->distance1 += distance1;
    region->distance4 += distance4;
}

// PA runs before resize, so use the unscaled stride and map scaled regions back to it
const double* svt_aom_source_cdef_pa_variance(const PictureParentControlSet* ppcs, int x, int y) {
    const EbPictureBufferDesc* source = ppcs->enhanced_unscaled_pic;
    const EbPictureBufferDesc* coded  = ppcs->enhanced_pic;
    const int                  stride = (source->width + 63) / 64;
    if (source != coded) {
        x = (x + MIN(64, coded->width - x) / 2) * source->width / coded->width;
        y = (y + MIN(64, coded->height - y) / 2) * source->height / coded->height;
    }
    return ppcs->variance[(y / 64) * stride + x / 64];
}

/* Pool PA cells and sparse byte-luma statistics over a 64-aligned coding region,
 * including regions spanning multiple PA superblocks. Variances become rounded
 * means; support counts and pixel sums remain additive for feature normalization. */
SourceCdefRegion svt_aom_source_cdef_collect_region(const PictureParentControlSet* ppcs, int x, int y, int width,
                                                    int height) {
    SourceCdefRegion result = {0};
    if (!ppcs->variance) {
        return result;
    }
    const EbPictureBufferDesc* pic            = ppcs->enhanced_pic;
    const int                  visible_width  = pic->width - ppcs->scs->max_input_pad_right;
    const int                  visible_height = pic->height - ppcs->scs->max_input_pad_bottom;
    unsigned                   regions        = 0;
    for (int dy = 0; dy < height; dy += 64) {
        for (int dx = 0; dx < width; dx += 64) {
            const int     bw = MIN(64, width - dx), bh = MIN(64, height - dy);
            const double* pa = svt_aom_source_cdef_pa_variance(ppcs, x + dx, y + dy);
            // Truncate fractional PA variances to match the model's training inputs
            result.coarse += (unsigned)pa[0];
            for (int row = 0; row < (bh + 7) / 8; ++row) {
                for (int col = 0; col < (bw + 7) / 8; ++col) {
                    const unsigned value = (unsigned)pa[21 + 8 * row + col];
                    result.fine += value;
                    ++result.cells;
                    result.quiet += value <= 4;
                    result.weak += value > 4 && value <= 32;
                    result.peak = MAX(result.peak, value);
                }
            }
            ++regions;
            const int sw = MIN(bw, visible_width - x - dx), sh = MIN(bh, visible_height - y - dy);
            // Enhanced luma is also the upper-eight-bit source proxy for 10-bit input
            const uint8_t* source = pic->y_buffer + (y + dy) * pic->y_stride + x + dx;
            svt_aom_source_cdef_accumulate_luma(source, pic->y_stride, sw, sh, &result);
        }
    }
    if (result.cells) {
        result.fine = (result.fine + result.cells / 2) / result.cells;
    }
    if (regions) {
        result.coarse = (result.coarse + regions / 2) / regions;
    }
    return result;
}

/* Assign source-predicted indices after coding-region geometry is known.
 * Only the top-left owner predicts a 128-pixel region, then propagates its
 * index to the covered 64x64 entries. A single-entry palette needs no inference. */
void svt_aom_source_cdef_sb(PictureControlSet* pcs, int origin_x, int origin_y) {
    if (pcs->ppcs->nb_cdef_strengths == 1) {
        return;
    }
    const PictureParentControlSet* ppcs   = pcs->ppcs;
    const EbPictureBufferDesc*     pic    = ppcs->enhanced_pic;
    const int                      width  = MIN(pic->width, ppcs->aligned_width);
    const int                      height = MIN(pic->height, ppcs->aligned_height);
    const int                      stride = ppcs->av1_cm->mi_stride;
    for (int y = origin_y; y < origin_y + pcs->scs->sb_size && y < height; y += 64) {
        for (int x = origin_x; x < origin_x + pcs->scs->sb_size && x < width; x += 64) {
            MbModeInfo* mbmi = pcs->mi_grid_base[(y >> 2) * stride + (x >> 2)];
            const int   fbc = x >> 6, fbr = y >> 6;
            if (((fbc & 1) && (mbmi->bsize == BLOCK_128X128 || mbmi->bsize == BLOCK_128X64)) ||
                ((fbr & 1) && (mbmi->bsize == BLOCK_128X128 || mbmi->bsize == BLOCK_64X128))) {
                continue;
            }
            const int bw = MAX(64, block_size_wide[mbmi->bsize]), bh = MAX(64, block_size_high[mbmi->bsize]);
            const int rw = MIN(bw, width - x), rh = MIN(bh, height - y);
            const int index = svt_aom_source_cdef_model_index(ppcs, &pcs->source_cdef, x, y, rw, rh);
            for (int dy = 0; dy < bh && y + dy < height; dy += 64) {
                for (int dx = 0; dx < bw && x + dx < width; dx += 64) {
                    pcs->mi_grid_base[((y + dy) >> 2) * stride + ((x + dx) >> 2)]->cdef_strength = index;
                }
            }
        }
    }
}

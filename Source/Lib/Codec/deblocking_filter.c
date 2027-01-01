/*
* Copyright(c) 2019 Intel Corporation
* Copyright (c) 2016, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/

#include <string.h>

#include "deblocking_filter.h"
#include "definitions.h"
#include "utility.h"
#include "pcs.h"
#include "coding_unit.h"
#include "sequence_control_set.h"
#include "reference_object.h"
#include "common_utils.h"
#include "ac_bias.h"
#include "inv_transforms.h"
#include "enc_mode_config.h"

#define DLF_MAX_LVL 4
static const int32_t  inter_frame_multiplier[INPUT_SIZE_COUNT]      = {6017, 6017, 6017, 12034, 12034, 12034, 12034};
static const uint32_t disable_dlf_th[DLF_MAX_LVL][INPUT_SIZE_COUNT] = {{0, 0, 0, 0, 0, 0, 0},
                                                                       {100, 200, 500, 800, 1000, 1000, 1000},
                                                                       {900, 1000, 2000, 3000, 4000, 4000, 4000},
                                                                       {6000, 7000, 8000, 9000, 10000, 10000, 10000}};

static const TxSize txsize_horz_map[TX_SIZES_ALL] = {
    TX_4X4, // TX_4X4
    TX_8X8, // TX_8X8
    TX_16X16, // TX_16X16
    TX_32X32, // TX_32X32
    TX_64X64, // TX_64X64
    TX_4X4, // TX_4X8
    TX_8X8, // TX_8X4
    TX_8X8, // TX_8X16
    TX_16X16, // TX_16X8
    TX_16X16, // TX_16X32
    TX_32X32, // TX_32X16
    TX_32X32, // TX_32X64
    TX_64X64, // TX_64X32
    TX_4X4, // TX_4X16
    TX_16X16, // TX_16X4
    TX_8X8, // TX_8X32
    TX_32X32, // TX_32X8
    TX_16X16, // TX_16X64
    TX_64X64, // TX_64X16
};

static const TxSize txsize_vert_map[TX_SIZES_ALL] = {
    TX_4X4, // TX_4X4
    TX_8X8, // TX_8X8
    TX_16X16, // TX_16X16
    TX_32X32, // TX_32X32
    TX_64X64, // TX_64X64
    TX_8X8, // TX_4X8
    TX_4X4, // TX_8X4
    TX_16X16, // TX_8X16
    TX_8X8, // TX_16X8
    TX_32X32, // TX_16X32
    TX_16X16, // TX_32X16
    TX_64X64, // TX_32X64
    TX_32X32, // TX_64X32
    TX_16X16, // TX_4X16
    TX_4X4, // TX_16X4
    TX_32X32, // TX_8X32
    TX_8X8, // TX_32X8
    TX_64X64, // TX_16X64
    TX_16X16, // TX_64X16
};

/*************************************************************************************************
 * svt_av1_loop_filter_init
 * Initialize the loop filter limits and thresholds
 *************************************************************************************************/
void svt_av1_loop_filter_init(PictureControlSet* pcs) {
    //assert(MB_MODE_COUNT == n_elements(mode_lf_lut));
    LoopFilterInfoN* lfi = &pcs->ppcs->lf_info;
    LoopFilter*      lf  = &pcs->ppcs->frm_hdr.loop_filter_params;
    int32_t          lvl;

    lf->combine_vert_horz_lf = 1;

    // init limits for given sharpness
    svt_aom_update_sharpness(lfi, lf->sharpness_level);

    // init hev threshold const vectors
    for (lvl = 0; lvl <= MAX_LOOP_FILTER; lvl++) {
        memset(lfi->lfthr[lvl].hev_thr, (lvl >> 4), SIMD_WIDTH);
    }
}

//***************************************************************************************************//

// Use unpadded dimensions for superblock origins (AV1 7.14.2).
static INLINE void setup_lpf_plane(MacroblockdPlane* pd, const SequenceControlSet* scs, const EbPictureBufferDesc* src,
                                   int plane, int mi_row, int mi_col) {
    const int sx      = plane ? scs->subsampling_x : 0;
    const int sy      = plane ? scs->subsampling_y : 0;
    const int x       = (mi_col * MI_SIZE) >> sx;
    const int y       = (mi_row * MI_SIZE) >> sy;
    pd->subsampling_x = sx;
    pd->subsampling_y = sy;
    pd->plane_type    = plane ? PLANE_TYPE_UV : PLANE_TYPE_Y;
    pd->is_16bit      = src->bit_depth > EB_EIGHT_BIT || SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline);
    pd->dst.width     = (scs->max_input_luma_width - scs->max_input_pad_right) >> sx;
    pd->dst.height    = (scs->max_input_luma_height - scs->max_input_pad_bottom) >> sy;
    pd->dst.stride    = src->stride[plane];
    pd->dst.buf0      = src->buffer[plane];
    pd->dst.buf       = pd->dst.buf0 + ((y * pd->dst.stride + x) << pd->is_16bit);
}

static INLINE TxSize get_transform_size(const MbModeInfo* const mbmi, const EdgeDir edge_dir, const int32_t plane,
                                        const MacroblockdPlane* plane_ptr, const bool is_skip) {
    assert(mbmi != NULL);

    TxSize tx_size = (plane == COMPONENT_LUMA)
        ? (is_skip ? tx_depth_to_tx_size[0][mbmi->bsize]
                   : tx_depth_to_tx_size[mbmi->block_mi.tx_depth][mbmi->bsize]) // use max_tx_size
        : av1_get_max_uv_txsize(mbmi->bsize, plane_ptr->subsampling_x, plane_ptr->subsampling_y);
    assert(tx_size < TX_SIZES_ALL);

    // since in case of chrominance or non-square transorm need to convert
    // transform size into transform size in particular direction.
    // for vertical edge, filter direction is horizontal, for horizontal
    // edge, filter direction is vertical.
    return (VERT_EDGE == edge_dir) ? txsize_horz_map[tx_size] : txsize_vert_map[tx_size];
}

// Per edge-column (VERT) / edge-row (HORZ) memo of the deblock decision. For a
// fixed edge, the result depends only on (cur, prev) block info once the position
// gates have passed, and the outer loop revisits the same edge on every row/col a
// block spans, so we cache and reuse it there.
typedef struct LpfParamCache {
    const MbModeInfo* cur;
    const MbModeInfo* prev;
    TxSize            ts;
    uint32_t          filter_length;
    uint32_t          level;
} LpfParamCache;

// Return TxSize from get_transform_size(), so it is plane and direction
// awared
static AOM_FORCE_INLINE TxSize set_lpf_parameters(Av1DeblockingParameters* const params, LpfParamCache* const cache,
                                                  const int mode_step, const PictureControlSet* const pcs,
                                                  const EdgeDir edge_dir, const uint32_t x, const uint32_t y,
                                                  const int32_t plane, const MacroblockdPlane* const plane_ptr) {
    // reset to initial values
    params->filter_length = 0;
    params->level         = 0;

    // no deblocking is required
    const uint32_t width  = plane_ptr->dst.width;
    const uint32_t height = plane_ptr->dst.height;
    if (width <= x || height <= y) {
        // just return the smallest transform unit size
        return TX_4X4;
    }

    const uint32_t scale_horz = plane_ptr->subsampling_x;
    const uint32_t scale_vert = plane_ptr->subsampling_y;
    // for sub8x8 block, chroma prediction mode is obtained from the bottom/right
    // mi structure of the co-located 8x8 luma block. so for chroma plane, mi_row
    // and mi_col should map to the bottom/right mi structure, i.e, both mi_row
    // and mi_col should be odd number for chroma plane.

    const int32_t     mi_row = scale_vert | ((y << scale_vert) >> MI_SIZE_LOG2);
    const int32_t     mi_col = scale_horz | ((x << scale_horz) >> MI_SIZE_LOG2);
    const int32_t     offset = mi_row * pcs->mi_stride + mi_col;
    MbModeInfo**      mi     = pcs->mi_grid_base + offset;
    const MbModeInfo* mbmi   = mi[0];
    assert(mbmi != NULL);

    const uint32_t coord = (VERT_EDGE == edge_dir) ? (x) : (y);

    // At the frame's left/top boundary (coord == 0) there is no previous block, so use
    // NULL: this avoids the out-of-bounds neighbor read and falls through to the
    // no-filter path below.
    const MbModeInfo* const mi_prev = coord ? *(mi - mode_step) : NULL;

    // Memo hit: reuse ts and the decision computed for this (mbmi, mi_prev) on an
    // earlier row/col this block spans. Skips get_transform_size, the txb_edge test
    // and the whole level/decision back half (bit-exact: same order, same params).
    if (cache->cur == mbmi && cache->prev == mi_prev) {
        params->filter_length = cache->filter_length;
        params->level         = cache->level;
        return cache->ts;
    }

    const uint8_t segment_id   = mbmi->segment_id;
    const int32_t curr_skipped = mbmi->block_mi.skip && is_inter_block_no_intrabc(mbmi->block_mi.ref_frame[0]);
    const TxSize  ts           = get_transform_size(mbmi, edge_dir, plane, plane_ptr, curr_skipped);
    assert(ts < TX_SIZES_ALL);

    // record the (mbmi, mi_prev) -> ts mapping for this edge column/row up front;
    // filter_length/level are filled in below (0 on the non-filtering paths).
    cache->cur  = mbmi;
    cache->prev = mi_prev;
    cache->ts   = ts;

    // No deblocking at the frame boundary (no previous block) or on a non-TU edge.
    const uint32_t transform_masks = edge_dir == VERT_EDGE ? tx_size_wide[ts] - 1 : tx_size_high[ts] - 1;
    if (mi_prev == NULL || (coord & transform_masks)) {
        cache->filter_length = 0;
        cache->level         = 0;
        return ts;
    }

    FrameHeader*           frm_hdr = &pcs->ppcs->frm_hdr;
    const LoopFilterInfoN* lfi_n   = &pcs->ppcs->lf_info;

    // prepare outer edge parameters. deblock the edge if it's an edge of a TU
    PredictionMode mode = mbmi->block_mi.mode;
    uint32_t       level;
    if (frm_hdr->delta_lf_params.delta_lf_present) {
        level = svt_aom_get_filter_level_delta_lf(
            frm_hdr, edge_dir, plane, pcs->ppcs->curr_delta_lf, segment_id, mode, mbmi->block_mi.ref_frame[0]);
    } else {
        assert(mode < 25);
        level = lfi_n->lvl[plane][segment_id][edge_dir][mbmi->block_mi.ref_frame[0]][mode_lf_lut[mode]];
    }

    // use the current block's level, falling back to the previous
    // block's level when the current block is skipped
    if (!level) {
        if (frm_hdr->delta_lf_params.delta_lf_present) {
            level = svt_aom_get_filter_level_delta_lf(frm_hdr,
                                                      edge_dir,
                                                      plane,
                                                      pcs->ppcs->curr_delta_lf,
                                                      mi_prev->segment_id,
                                                      mi_prev->block_mi.mode,
                                                      mi_prev->block_mi.ref_frame[0]);
        } else {
            const PredictionMode pv_mode = mi_prev->block_mi.mode;
            assert(pv_mode < MB_MODE_COUNT);
            level =
                lfi_n->lvl[plane][mi_prev->segment_id][edge_dir][mi_prev->block_mi.ref_frame[0]][mode_lf_lut[pv_mode]];
        }
    }

    if (level) {
        const BlockSize bsize = get_plane_block_size(mbmi->bsize, plane_ptr->subsampling_x, plane_ptr->subsampling_y);
        assert(bsize < BLOCK_SIZES_ALL);
        const int32_t pv_skip = mi_prev->block_mi.skip && is_inter_block_no_intrabc(mi_prev->block_mi.ref_frame[0]);
        const int32_t prediction_masks = (edge_dir == VERT_EDGE) ? block_size_wide[bsize] - 1
                                                                 : block_size_high[bsize] - 1;
        const int32_t pu_edge          = !(coord & prediction_masks);

        // if the current and the previous blocks are skipped,
        // deblock the edge if the edge belongs to a PU's edge only.
        if (!pv_skip || !curr_skipped || pu_edge) {
            const TxSize pv_ts  = get_transform_size(mi_prev, edge_dir, plane, plane_ptr, pv_skip);
            const TxSize min_ts = AOMMIN(ts, pv_ts);
            if (TX_4X4 >= min_ts) {
                params->filter_length = 4;
            } else {
                params->filter_length = (plane != 0) ? 6 : (TX_8X8 == min_ts) ? 8 : 14;
            }
            params->level = level;
        }
    }

    // memoize for the repeats of this same edge on the rows/cols the block spans
    cache->filter_length = params->filter_length;
    cache->level         = params->level;
    return ts;
}

static INLINE void filter_vert_edge(uint8_t* p, int32_t dst_stride, const Av1DeblockingParameters* params,
                                    const LoopFilterThresh* limits, int32_t plane, bool is_16bit, uint32_t bit_depth) {
    const LoopFilterThresh* const limit = limits + params->level;
    (void)plane;
    switch (params->filter_length) {
    case 4: // apply 4-tap filtering
        if (is_16bit) {
            svt_aom_highbd_lpf_vertical_4(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_vertical_4(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    case 6: // apply 6-tap filter for chroma plane only
        assert(plane != 0);
        if (is_16bit) {
            svt_aom_highbd_lpf_vertical_6(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_vertical_6(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    case 8: // apply 8-tap filtering
        if (is_16bit) {
            svt_aom_highbd_lpf_vertical_8(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_vertical_8(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    case 14: // apply 14-tap filtering
        if (is_16bit) {
            svt_aom_highbd_lpf_vertical_14(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_vertical_14(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    default: // no filtering
        break;
    }
}

static INLINE void filter_horz_edge(uint8_t* p, int32_t dst_stride, const Av1DeblockingParameters* params,
                                    const LoopFilterThresh* limits, int32_t plane, bool is_16bit, uint32_t bit_depth) {
    const LoopFilterThresh* const limit = limits + params->level;
    (void)plane;
    switch (params->filter_length) {
    case 4: // apply 4-tap filtering
        if (is_16bit) {
            svt_aom_highbd_lpf_horizontal_4(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_horizontal_4(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    case 6: // apply 6-tap filtering
        assert(plane != 0);
        if (is_16bit) {
            svt_aom_highbd_lpf_horizontal_6(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_horizontal_6(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    case 8: // apply 8-tap filtering
        if (is_16bit) {
            svt_aom_highbd_lpf_horizontal_8(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_horizontal_8(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    case 14: // apply 14-tap filtering
        if (is_16bit) {
            svt_aom_highbd_lpf_horizontal_14(
                (uint16_t*)p, dst_stride, limit->mblim, limit->lim, limit->hev_thr, bit_depth);
        } else {
            svt_aom_lpf_horizontal_14(p, dst_stride, limit->mblim, limit->lim, limit->hev_thr);
        }
        break;
    default: // no filtering
        break;
    }
}

#if SVT_X86_ONLY_KERNEL_PATHS
// Filters the edges of up to four adjacent 4-px rows at one position (at[i]: segment i has an edge
// here): one quad call when all four are identical, else dual calls for pairs (0,1)/(2,3) of equal length.
static INLINE void filter_vert_group(uint8_t* p, int32_t dst_stride, const Av1DeblockingParameters* params,
                                     const bool* at, const LoopFilterThresh* limits, int32_t plane, bool is_16bit,
                                     uint32_t bit_depth, uint8_t is_16bit_buf) {
    const uint32_t len = params[0].filter_length;
    if (!is_16bit && at[0] && at[1] && at[2] && at[3] && len && params[1].filter_length == len &&
        params[2].filter_length == len && params[3].filter_length == len && params[1].level == params[0].level &&
        params[2].level == params[0].level && params[3].level == params[0].level) {
        const LoopFilterThresh* const l = limits + params[0].level;
        switch (len) {
        case 4:
            svt_aom_lpf_vertical_4_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        case 6:
            svt_aom_lpf_vertical_6_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        case 8:
            svt_aom_lpf_vertical_8_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        default:
            svt_aom_lpf_vertical_14_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        }
        return;
    }
    for (int r = 0; r < 4; r += 2) {
        uint8_t* const p0 = p + ((r * MI_SIZE * dst_stride) << is_16bit_buf);
        uint8_t* const p1 = p + ((((r + 1) * MI_SIZE * dst_stride)) << is_16bit_buf);
        const uint32_t pl = params[r].filter_length;
        if (!is_16bit && at[r] && at[r + 1] && pl && pl == params[r + 1].filter_length) {
            const LoopFilterThresh* const l0 = limits + params[r].level;
            const LoopFilterThresh* const l1 = limits + params[r + 1].level;
            switch (pl) {
            case 4:
                svt_aom_lpf_vertical_4_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            case 6:
                svt_aom_lpf_vertical_6_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            case 8:
                svt_aom_lpf_vertical_8_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            default:
                svt_aom_lpf_vertical_14_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            }
        } else {
            if (at[r]) {
                filter_vert_edge(p0, dst_stride, &params[r], limits, plane, is_16bit, bit_depth);
            }
            if (at[r + 1]) {
                filter_vert_edge(p1, dst_stride, &params[r + 1], limits, plane, is_16bit, bit_depth);
            }
        }
    }
}

// Filters the edges of up to four adjacent 4-px columns at one position (at[i]: segment i has an edge
// here): one quad call when all four are identical, else dual calls for pairs (0,1)/(2,3) of equal length.
static INLINE void filter_horz_group(uint8_t* p, int32_t dst_stride, const Av1DeblockingParameters* params,
                                     const bool* at, const LoopFilterThresh* limits, int32_t plane, bool is_16bit,
                                     uint32_t bit_depth, uint8_t is_16bit_buf) {
    const uint32_t len = params[0].filter_length;
    if (!is_16bit && at[0] && at[1] && at[2] && at[3] && len && params[1].filter_length == len &&
        params[2].filter_length == len && params[3].filter_length == len && params[1].level == params[0].level &&
        params[2].level == params[0].level && params[3].level == params[0].level) {
        const LoopFilterThresh* const l = limits + params[0].level;
        switch (len) {
        case 4:
            svt_aom_lpf_horizontal_4_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        case 6:
            svt_aom_lpf_horizontal_6_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        case 8:
            svt_aom_lpf_horizontal_8_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        default:
            svt_aom_lpf_horizontal_14_quad(p, dst_stride, l->mblim, l->lim, l->hev_thr);
            break;
        }
        return;
    }
    for (int r = 0; r < 4; r += 2) {
        uint8_t* const p0 = p + ((r * MI_SIZE) << is_16bit_buf);
        uint8_t* const p1 = p + ((((r + 1) * MI_SIZE)) << is_16bit_buf);
        const uint32_t pl = params[r].filter_length;
        if (!is_16bit && at[r] && at[r + 1] && pl && pl == params[r + 1].filter_length) {
            const LoopFilterThresh* const l0 = limits + params[r].level;
            const LoopFilterThresh* const l1 = limits + params[r + 1].level;
            switch (pl) {
            case 4:
                svt_aom_lpf_horizontal_4_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            case 6:
                svt_aom_lpf_horizontal_6_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            case 8:
                svt_aom_lpf_horizontal_8_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            default:
                svt_aom_lpf_horizontal_14_dual(
                    p0, dst_stride, l0->mblim, l0->lim, l0->hev_thr, l1->mblim, l1->lim, l1->hev_thr);
                break;
            }
        } else {
            if (at[r]) {
                filter_horz_edge(p0, dst_stride, &params[r], limits, plane, is_16bit, bit_depth);
            }
            if (at[r + 1]) {
                filter_horz_edge(p1, dst_stride, &params[r + 1], limits, plane, is_16bit, bit_depth);
            }
        }
    }
}
#endif

/*************************************************************************************************
* svt_av1_filter_block_plane_vert
* Filter all the vertical edges in the same superblock
*************************************************************************************************/
void svt_av1_filter_block_plane_vert(const PictureControlSet* const pcs, const int32_t plane,
                                     const MacroblockdPlane* const plane_ptr, const uint32_t mi_row,
                                     const uint32_t mi_col) {
    SequenceControlSet* scs = pcs->scs;
    // TODO
    // when loop_filter_mode = 1, dblk is processed in encdec
    // 16 bit dblk for loop_filter_mode = 1 needs to enabled after 16bit encdec is done
    bool           is_16bit   = SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline);
    const uint32_t bit_depth  = SVT_EFFECTIVE_BIT_DEPTH(scs->static_config.encoder_bit_depth);
    const int32_t  row_step   = MI_SIZE >> MI_SIZE_LOG2;
    const uint32_t scale_horz = plane_ptr->subsampling_x;
    const uint32_t scale_vert = plane_ptr->subsampling_y;
    uint8_t* const dst_ptr    = plane_ptr->dst.buf;
    const int32_t  dst_stride = plane_ptr->dst.stride;
    int32_t        y_range    = scs->seq_header.sb_size == BLOCK_128X128 ? (MAX_MIB_SIZE >> scale_vert)
                                                                         : (SB64_MIB_SIZE >> scale_vert);
    int32_t        x_range    = scs->seq_header.sb_size == BLOCK_128X128 ? (MAX_MIB_SIZE >> scale_horz)
                                                                         : (SB64_MIB_SIZE >> scale_horz);

    if (pcs->ppcs->frame_superres_enabled || pcs->ppcs->frame_resize_enabled) {
        // the boundary of last column should use the actual width for frame might be downscaled in
        // super resolution
        const uint32_t       sb_size = (scs->seq_header.sb_size == BLOCK_128X128) ? 128 : 64;
        EbPictureBufferDesc* pic_ptr = pcs->ppcs->enhanced_pic;
        if (mi_col == (pic_ptr->width / sb_size * sb_size) >> MI_SIZE_LOG2) {
            x_range = (((pic_ptr->width) % sb_size) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            if (plane) {
                x_range = ((((pic_ptr->width) % sb_size + scale_horz) >> scale_horz) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            }
        }
        if (mi_row == (pic_ptr->height / sb_size * sb_size) >> MI_SIZE_LOG2) {
            y_range = (((pic_ptr->height) % sb_size) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            if (plane) {
                y_range = ((((pic_ptr->height) % sb_size + scale_vert) >> scale_vert) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            }
        }
    }

    const LoopFilterThresh* const limits = pcs->ppcs->lf_info.lfthr;
    // Per edge-column memo of set_lpf_parameters: the outer y-loop revisits each
    // vertical edge for every row a block spans, but the decision is identical.
    LpfParamCache lpf_cache[MAX_MIB_SIZE];
    for (int32_t i = 0; i < x_range; i++) {
        lpf_cache[i].cur = NULL;
    }

    int mode_step = 1 << scale_horz;
#if SVT_X86_ONLY_KERNEL_PATHS
    // Four 4-px rows are walked together (filter_vert_group); each row still visits its edges left to right and a
    // column is queried in row order, so the memo and filtering order per row are unchanged.
    for (int32_t y = 0; y < y_range; y += 4 * row_step) {
        uint8_t* p_row[4];
        uint32_t curr_y[4];
        int32_t  xc[4];
        for (int r = 0; r < 4; r++) {
            const int32_t yr = y + r * row_step;
            p_row[r]         = dst_ptr + ((yr * MI_SIZE * dst_stride) << plane_ptr->is_16bit);
            curr_y[r]        = ((mi_row * MI_SIZE) >> scale_vert) + yr * MI_SIZE;
            xc[r]            = yr < y_range ? 0 : x_range;
        }
        // xc[] and the next position are updated together so they stay in registers
        for (int32_t x = 0; x < x_range;) {
            const uint32_t          curr_x    = ((mi_col * MI_SIZE) >> scale_horz) + x * MI_SIZE;
            Av1DeblockingParameters params[4] = {{0}};
            TxSize                  tx_size[4];
            bool                    at[4];
            for (int r = 0; r < 4; r++) {
                at[r] = xc[r] == x;
                if (at[r]) {
                    tx_size[r] = set_lpf_parameters(
                        &params[r], &lpf_cache[x], mode_step, pcs, VERT_EDGE, curr_x, curr_y[r], plane, plane_ptr);
                }
            }
            filter_vert_group(p_row[0] + ((x * MI_SIZE) << plane_ptr->is_16bit),
                              dst_stride,
                              params,
                              at,
                              limits,
                              plane,
                              is_16bit,
                              bit_depth,
                              plane_ptr->is_16bit);
            int32_t next = x_range;
            for (int r = 0; r < 4; r++) {
                if (at[r]) {
                    assert(tx_size[r] < TX_SIZES_ALL);
                    xc[r] += eb_tx_size_wide_unit[tx_size[r]];
                }
                next = AOMMIN(next, xc[r]);
            }
            x = next;
        }
    }
#else
    for (int32_t y = 0; y < y_range; y += row_step) {
        uint8_t*       p      = dst_ptr + ((y * MI_SIZE * dst_stride) << plane_ptr->is_16bit);
        const uint32_t curr_y = ((mi_row * MI_SIZE) >> scale_vert) + y * MI_SIZE;
        for (int32_t x = 0; x < x_range;) {
            const uint32_t          curr_x = ((mi_col * MI_SIZE) >> scale_horz) + x * MI_SIZE;
            Av1DeblockingParameters params;
            const TxSize            tx_size = set_lpf_parameters(
                &params, &lpf_cache[x], mode_step, pcs, VERT_EDGE, curr_x, curr_y, plane, plane_ptr);
            filter_vert_edge(p, dst_stride, &params, limits, plane, is_16bit, bit_depth);
            assert(tx_size < TX_SIZES_ALL);
            const uint32_t advance_units = eb_tx_size_wide_unit[tx_size];
            x += advance_units;
            p += ((advance_units * MI_SIZE) << plane_ptr->is_16bit);
        }
    }
#endif
}

/*************************************************************************************************
* svt_av1_filter_block_plane_horz
* Filter all the horizontal edges in the same superblock
*************************************************************************************************/
void svt_av1_filter_block_plane_horz(const PictureControlSet* const pcs, const int32_t plane,
                                     const MacroblockdPlane* const plane_ptr, const uint32_t mi_row,
                                     const uint32_t mi_col) {
    SequenceControlSet* scs = pcs->scs;
    // when loop_filter_mode = 1, dblk is processed in encdec
    // 16 bit dblk for loop_filter_mode = 1 needs to enabled after 16bit encdec is done
    bool           is_16bit   = SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline);
    const uint32_t bit_depth  = SVT_EFFECTIVE_BIT_DEPTH(scs->static_config.encoder_bit_depth);
    const int32_t  col_step   = MI_SIZE >> MI_SIZE_LOG2;
    const uint32_t scale_horz = plane_ptr->subsampling_x;
    const uint32_t scale_vert = plane_ptr->subsampling_y;
    uint8_t* const dst_ptr    = plane_ptr->dst.buf;
    const int32_t  dst_stride = plane_ptr->dst.stride;
    int32_t        y_range    = scs->seq_header.sb_size == BLOCK_128X128 ? (MAX_MIB_SIZE >> scale_vert)
                                                                         : (SB64_MIB_SIZE >> scale_vert);
    int32_t        x_range    = scs->seq_header.sb_size == BLOCK_128X128 ? (MAX_MIB_SIZE >> scale_horz)
                                                                         : (SB64_MIB_SIZE >> scale_horz);

    if (pcs->ppcs->frame_superres_enabled || pcs->ppcs->frame_resize_enabled) {
        // the boundary of last column should use the actual width for frames might be downscaled in
        // super resolution
        const uint32_t       sb_size = (scs->seq_header.sb_size == BLOCK_128X128) ? 128 : 64;
        EbPictureBufferDesc* pic_ptr = pcs->ppcs->enhanced_pic;
        if (mi_col == (pic_ptr->width / sb_size * sb_size) >> MI_SIZE_LOG2) {
            x_range = (((pic_ptr->width) % sb_size) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            if (plane) {
                x_range = ((((pic_ptr->width) % sb_size + scale_horz) >> scale_horz) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            }
        }
        if (mi_row == (pic_ptr->height / sb_size * sb_size) >> MI_SIZE_LOG2) {
            y_range = (((pic_ptr->height) % sb_size) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            if (plane) {
                y_range = ((((pic_ptr->height) % sb_size + scale_vert) >> scale_vert) + MI_SIZE - 1) >> MI_SIZE_LOG2;
            }
        }
    }

    const LoopFilterThresh* const limits = pcs->ppcs->lf_info.lfthr;
    // Per edge-row memo of set_lpf_parameters: the outer x-loop revisits each
    // horizontal edge for every column a block spans, but the decision is identical.
    LpfParamCache lpf_cache[MAX_MIB_SIZE];
    for (int32_t i = 0; i < y_range; i++) {
        lpf_cache[i].cur = NULL;
    }

    int mode_step = pcs->mi_stride << scale_vert;
#if SVT_X86_ONLY_KERNEL_PATHS
    // Four 4-px columns are walked together (filter_horz_group); each column still visits its edges top to bottom
    // and a row is queried in column order, so the memo and filtering order per column are unchanged.
    for (int32_t x = 0; x < x_range; x += 4 * col_step) {
        uint32_t curr_x[4];
        int32_t  yc[4];
        for (int c = 0; c < 4; c++) {
            const int32_t xr = x + c * col_step;
            curr_x[c]        = ((mi_col * MI_SIZE) >> scale_horz) + xr * MI_SIZE;
            yc[c]            = xr < x_range ? 0 : y_range;
        }
        uint8_t* const p_col0 = dst_ptr + ((x * MI_SIZE) << plane_ptr->is_16bit);
        // yc[] and the next position are updated together so they stay in registers
        for (int32_t y = 0; y < y_range;) {
            const uint32_t          curr_y    = ((mi_row * MI_SIZE) >> scale_vert) + y * MI_SIZE;
            Av1DeblockingParameters params[4] = {{0}};
            TxSize                  tx_size[4];
            bool                    at[4];
            for (int c = 0; c < 4; c++) {
                at[c] = yc[c] == y;
                if (at[c]) {
                    tx_size[c] = set_lpf_parameters(
                        &params[c], &lpf_cache[y], mode_step, pcs, HORZ_EDGE, curr_x[c], curr_y, plane, plane_ptr);
                }
            }
            filter_horz_group(p_col0 + ((y * dst_stride * MI_SIZE) << plane_ptr->is_16bit),
                              dst_stride,
                              params,
                              at,
                              limits,
                              plane,
                              is_16bit,
                              bit_depth,
                              plane_ptr->is_16bit);
            int32_t next = y_range;
            for (int c = 0; c < 4; c++) {
                if (at[c]) {
                    assert(tx_size[c] < TX_SIZES_ALL);
                    yc[c] += eb_tx_size_high_unit[tx_size[c]];
                }
                next = AOMMIN(next, yc[c]);
            }
            y = next;
        }
    }
#else
    for (int32_t x = 0; x < x_range; x += col_step) {
        uint8_t*       p      = dst_ptr + ((x * MI_SIZE) << plane_ptr->is_16bit);
        const uint32_t curr_x = ((mi_col * MI_SIZE) >> scale_horz) + x * MI_SIZE;
        for (int32_t y = 0; y < y_range;) {
            const uint32_t          curr_y = ((mi_row * MI_SIZE) >> scale_vert) + y * MI_SIZE;
            Av1DeblockingParameters params;
            const TxSize            tx_size = set_lpf_parameters(
                &params, &lpf_cache[y], mode_step, pcs, HORZ_EDGE, curr_x, curr_y, plane, plane_ptr);
            filter_horz_edge(p, dst_stride, &params, limits, plane, is_16bit, bit_depth);
            assert(tx_size < TX_SIZES_ALL);
            const uint32_t advance_units = eb_tx_size_high_unit[tx_size];
            y += advance_units;
            p += ((advance_units * dst_stride * MI_SIZE) << plane_ptr->is_16bit);
        }
    }
#endif
}

static INLINE bool filter_plane(const LoopFilter* lf, int plane) {
    if (plane == PLANE_Y) {
        return lf->filter_level[0] || lf->filter_level[1];
    }
    return plane == PLANE_U ? lf->filter_level_u : lf->filter_level_v;
}

void svt_aom_loop_filter_sb(EbPictureBufferDesc* frame_buffer, PictureControlSet* pcs, int32_t mi_row, int32_t mi_col,
                            int32_t plane_start, int32_t plane_end, uint8_t last_col) {
    const LoopFilter* lf   = &pcs->ppcs->frm_hdr.loop_filter_params;
    const int         step = pcs->scs->sb_size / MI_SIZE;
    for (int plane = plane_start; plane < plane_end; ++plane) {
        if (!filter_plane(lf, plane)) {
            if (plane == PLANE_Y) {
                break;
            }
            continue;
        }

        MacroblockdPlane pd;
        setup_lpf_plane(&pd, pcs->scs, frame_buffer, plane, mi_row, mi_col);
        svt_av1_filter_block_plane_vert(pcs, plane, &pd, mi_row, mi_col);
        // Wait for the vertical edge shared with the block on the right.
        if (lf->combine_vert_horz_lf && mi_col >= step) {
            MacroblockdPlane prev = pd;
            prev.dst.buf -= (pcs->scs->sb_size >> pd.subsampling_x) << pd.is_16bit;
            svt_av1_filter_block_plane_horz(pcs, plane, &prev, mi_row, mi_col - step);
        }
        if (!lf->combine_vert_horz_lf || last_col) {
            svt_av1_filter_block_plane_horz(pcs, plane, &pd, mi_row, mi_col);
        }
    }
}

/*************************************************************************************************
* svt_av1_lf_recon_needed
* Whether the deblocked recon of this picture is used: as a reference, by the CDEF search, by
* restoration, as recon output or for the stat report. When it is not, applying the selected
* filters to the recon can be skipped. This must only gate that final application, never the
* filter level search, so that it cannot change the bitstream.
*************************************************************************************************/
bool svt_av1_lf_recon_needed(const PictureControlSet* pcs) {
    const PictureParentControlSet* ppcs = pcs->ppcs;
    const SequenceControlSet*      scs  = pcs->scs;
    return (ppcs->cdef_search_ctrls.enabled && ppcs->cdef_search_ctrls.qp_strength_level != CDEF_QP_STRENGTH_YUV &&
            !ppcs->cdef_search_ctrls.use_reference_cdef_fs) ||
        ppcs->enable_restoration || ppcs->is_ref || scs->static_config.recon_enabled || scs->static_config.stat_report;
}

/*************************************************************************************************
* svt_av1_loop_filter_frame
* Apply loop filtering to the frame based on the selected loop filter parameters
*************************************************************************************************/
void svt_av1_loop_filter_frame(EbPictureBufferDesc* frame_buffer, PictureControlSet* pcs, int32_t plane_start,
                               int32_t plane_end) {
    SequenceControlSet* scs                  = pcs->scs;
    uint32_t            pic_width_in_sb      = (pcs->ppcs->aligned_width + scs->sb_size - 1) / scs->sb_size;
    uint32_t            picture_height_in_sb = (pcs->ppcs->aligned_height + scs->sb_size - 1) / scs->sb_size;

    svt_av1_loop_filter_frame_init(&pcs->ppcs->frm_hdr, &pcs->ppcs->lf_info, plane_start, plane_end);
    uint8_t sb_size_log2 = (uint8_t)svt_log2f(scs->sb_size);
    bool    end_of_row_flag;
    for (uint32_t y_sb_index = 0; y_sb_index < picture_height_in_sb; ++y_sb_index) {
        for (uint32_t x_sb_index = 0; x_sb_index < pic_width_in_sb; ++x_sb_index) {
            uint32_t sb_origin_x = x_sb_index << sb_size_log2;
            uint32_t sb_origin_y = y_sb_index << sb_size_log2;

            end_of_row_flag = (x_sb_index == pic_width_in_sb - 1) ? true : false;

            svt_aom_loop_filter_sb(
                frame_buffer, pcs, sb_origin_y >> 2, sb_origin_x >> 2, plane_start, plane_end, end_of_row_flag);
        }
    }
}

uint64_t picture_sse_calculations(PictureControlSet* pcs, EbPictureBufferDesc* recon_ptr, int32_t plane) {
    SequenceControlSet* scs      = pcs->ppcs->scs;
    bool                is_16bit = SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline);
    assert(plane >= PLANE_Y && plane < MAX_PLANES);
    const uint32_t ss_x = scs->subsampling_x;
    const uint32_t ss_y = scs->subsampling_y;

    // svt_spatial_full_distortion_kernel note:
    // intrinsic optimization require width and height in 4 pixel aligned.
    // when scaling is enabled the width and height might be not aligned.
    // here uses aligned_width and aligned_height to avoid wrong sse results.
    // if encoding in non-scaled frame, aligned_width and aligned_height equals
    // frame width and height, it has no effect to original resolution
    const uint16_t input_align_width  = plane ? pcs->ppcs->aligned_width >> ss_x : pcs->ppcs->aligned_width;
    const uint16_t input_align_height = plane ? pcs->ppcs->aligned_height >> ss_y : pcs->ppcs->aligned_height;

    EbSpatialFullDistType spatial_full_dist_type_fun = is_16bit ? svt_full_distortion_kernel16_bits
                                                                : svt_spatial_full_distortion_kernel;
    EbPictureBufferDesc*  input_pic                  = is_16bit ? pcs->input_frame16bit : pcs->ppcs->enhanced_pic;

    return spatial_full_dist_type_fun(input_pic->buffer[plane],
                                      0,
                                      input_pic->stride[plane],
                                      recon_ptr->buffer[plane],
                                      0,
                                      recon_ptr->stride[plane],
                                      input_align_width,
                                      input_align_height);
}

// Back up one stripe for uniform strengths, otherwise the entire plane.
typedef struct LpfSearch {
    EbPictureBufferDesc* recon;
    uint8_t*             pixels;
    uint32_t*            edges;
    bool                 ready;
} LpfSearch;

static EbErrorType prepare_search(PictureControlSet* pcs, DlfContext* ctx, LpfSearch* search) {
    const PictureParentControlSet* ppcs   = pcs->ppcs;
    const FrameHeader*             hdr    = &ppcs->frm_hdr;
    const SequenceControlSet*      scs    = pcs->scs;
    const bool                     highbd = SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline);
    svt_aom_get_recon_pic(pcs, &search->recon, highbd);

    const int  width   = ppcs->aligned_width;
    const int  height  = ppcs->aligned_height;
    const bool uniform = hdr->loop_filter_params.combine_vert_horz_lf &&
        !hdr->loop_filter_params.mode_ref_delta_enabled && !hdr->delta_lf_params.delta_lf_present &&
        !hdr->segmentation_params.segmentation_enabled && !ppcs->frame_superres_enabled &&
        !ppcs->frame_resize_enabled && width == scs->max_input_luma_width - scs->max_input_pad_right &&
        height == scs->max_input_luma_height - scs->max_input_pad_bottom && !(width % 8 || height % 8) &&
        highbd == (search->recon->bit_depth > EB_EIGHT_BIT);
    // Allow one edge per 4x4 block and a count per direction and superblock row.
    const size_t stripe  = (size_t)(width + 16) * (scs->sb_size + 16) << highbd;
    const size_t entries = (size_t)width * height / 8 + 2 * DIVIDE_AND_CEIL(height, scs->sb_size);
    const size_t size    = uniform
           ? stripe + entries * sizeof(uint32_t)
           : ((size_t)ALIGN_POWER_OF_TWO(search->recon->width, 3) * ALIGN_POWER_OF_TWO(search->recon->height, 3)
           << (search->recon->bit_depth > EB_EIGHT_BIT));
    if (ctx->scratch_size < size) {
        EB_FREE_ALIGNED(ctx->scratch);
        ctx->scratch_size = 0;
        EB_MALLOC_ALIGNED(ctx->scratch, size);
        ctx->scratch_size = size;
    }
    search->pixels = ctx->scratch;
    search->edges  = uniform ? (uint32_t*)(ctx->scratch + stripe) : NULL;
    search->ready  = false;
    return EB_ErrorNone;
}

static void copy_lpf_plane(EbPictureBufferDesc* recon, int plane, uint8_t* pixels, bool save) {
    const bool highbd = recon->bit_depth > EB_EIGHT_BIT;
    const int  stride = recon->stride[plane] << highbd;
    const int  width  = (ALIGN_POWER_OF_TWO(recon->width, 3) << highbd) >> (plane && recon->color_format != EB_YUV444);
    const int  height = ALIGN_POWER_OF_TWO(recon->height, 3) >> (plane && recon->color_format < EB_YUV422);
    uint8_t*   row    = recon->buffer[plane];
    for (int y = 0; y < height; y++) {
        if (save) {
            memcpy(pixels, row, width);
        } else {
            memcpy(row, pixels, width);
        }
        row += stride;
        pixels += width;
    }
}

// Only the thresholds change between trials at uniform nonzero strengths.
// Store the stripe offset and use the low four bits for the filter length.
static uint32_t* collect_lpf_edges(const PictureControlSet* pcs, const MacroblockdPlane* pd, int plane, int y0,
                                   int stride, EdgeDir dir, uint32_t* edges) {
    const int sw    = pcs->scs->sb_size >> pd->subsampling_x;
    const int sh    = pcs->scs->sb_size >> pd->subsampling_y;
    const int step  = dir == VERT_EDGE ? 1 << pd->subsampling_x : pcs->mi_stride << pd->subsampling_y;
    uint32_t* count = edges++;
#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
    const bool paired = SVT_EFFECTIVE_IS_16BIT_PIPELINE(pcs->scs->is_16bit_pipeline) &&
        svt_aom_highbd_lpf_horizontal_14 == svt_aom_highbd_lpf_horizontal_14_neon;
#else
    const bool paired = false;
#endif
    const uint32_t step4 = MI_SIZE * (dir == VERT_EDGE ? stride : 1);
    for (int x0 = 0; x0 < pd->dst.width; x0 += sw) {
        const int     nx    = AOMMIN(pd->dst.width - x0, sw) / MI_SIZE;
        const int     ny    = AOMMIN(pd->dst.height - y0, sh) / MI_SIZE;
        const int     outer = dir == VERT_EDGE ? ny : nx;
        const int     inner = dir == VERT_EDGE ? nx : ny;
        LpfParamCache cache[MAX_MIB_SIZE];
        uint32_t*     previous[MAX_MIB_SIZE];
        for (int i = 0; i < inner; i++) {
            cache[i].cur = NULL;
            previous[i]  = NULL;
        }
        for (int j = 0; j < outer; j++) {
            for (int i = 0; i < inner;) {
                const int               x = x0 + MI_SIZE * (dir == VERT_EDGE ? i : j);
                const int               y = y0 + MI_SIZE * (dir == VERT_EDGE ? j : i);
                Av1DeblockingParameters params;
                const TxSize            tx = set_lpf_parameters(&params, &cache[i], step, pcs, dir, x, y, plane, pd);
                if (params.filter_length) {
                    const uint32_t pos = (y - y0) * stride + x;
                    const uint32_t key = (pos << 4) | params.filter_length;
                    // Pair adjacent edges of equal length. Filter lengths are even, so bit 0 is free.
                    // Check the offset to exclude edges left over from earlier rows.
                    if (paired && (j & 1) && previous[i] && *previous[i] + (step4 << 4) == key) {
                        *previous[i] |= 1;
                    } else {
                        if (paired) {
                            previous[i] = edges;
                        }
                        *edges++ = key;
                    }
                }
                i += dir == VERT_EDGE ? eb_tx_size_wide_unit[tx] : eb_tx_size_high_unit[tx];
            }
        }
    }
    *count = (uint32_t)(edges - count - 1);
    return edges;
}

static INLINE const uint32_t* filter_lpf_edges(const uint32_t* edges, uint8_t* stripe, int stride, int plane,
                                               const LoopFilterThresh* limits, int level, bool highbd, int bd,
                                               EdgeDir dir) {
    const uint32_t n = *edges++;
    for (uint32_t i = 0; i < n; i++) {
        Av1DeblockingParameters params;
        params.filter_length = edges[i] & 15;
        params.level         = level;
        uint8_t* dst         = stripe + ((edges[i] >> 4) << highbd);
#if defined(ARCH_AARCH64) && CONFIG_ENABLE_HIGH_BIT_DEPTH
        if (edges[i] & 1) {
            const LoopFilterThresh* l = limits + level;
            svt_aom_highbd_lpf_pair_neon(
                (uint16_t*)dst, stride, edges[i] & 14, dir == VERT_EDGE, l->mblim[0], l->lim[0], l->hev_thr[0], bd);
            continue;
        }
#endif
        if (dir == VERT_EDGE) {
            filter_vert_edge(dst, stride, &params, limits, plane, highbd, bd);
        } else {
            filter_horz_edge(dst, stride, &params, limits, plane, highbd, bd);
        }
    }
    return edges + n;
}

static int64_t score_lpf_stripes(PictureControlSet* pcs, LpfSearch* search, int plane, int level) {
    PictureParentControlSet*  ppcs   = pcs->ppcs;
    const SequenceControlSet* scs    = pcs->scs;
    const bool                highbd = SVT_EFFECTIVE_IS_16BIT_PIPELINE(scs->is_16bit_pipeline);
    const int                 bd     = SVT_EFFECTIVE_BIT_DEPTH(scs->static_config.encoder_bit_depth);
    const int                 sx     = plane ? scs->subsampling_x : 0;
    const int                 sy     = plane ? scs->subsampling_y : 0;
    const int                 width  = ppcs->aligned_width >> sx;
    const int                 height = ppcs->aligned_height >> sy;
    const int                 rows   = scs->sb_size >> sy;
    const int                 stride = width + 16;
    if (!search->ready) {
        svt_av1_loop_filter_frame_init(&ppcs->frm_hdr, &ppcs->lf_info, plane, plane + 1);
        MacroblockdPlane pd;
        pd.subsampling_x = sx;
        pd.subsampling_y = sy;
        pd.dst.width     = width;
        pd.dst.height    = height;
        uint32_t* end    = search->edges;
        for (int y = 0; y < height; y += rows) {
            end = collect_lpf_edges(pcs, &pd, plane, y, stride, VERT_EDGE, end);
            end = collect_lpf_edges(pcs, &pd, plane, y, stride, HORZ_EDGE, end);
        }
        search->ready = true;
    }

    // Finish vertical filtering first. The next horizontal boundary can still change
    // the last six luma rows or two chroma rows of this stripe.
    const int                  halo      = plane ? 4 : 8;
    const int                  pitch     = stride << highbd;
    uint8_t*                   stripe    = search->pixels + halo * pitch;
    const uint32_t*            edges     = search->edges;
    const LoopFilterThresh*    limits    = ppcs->lf_info.lfthr;
    const int                  src_pitch = search->recon->stride[plane] << highbd;
    const uint8_t*             src       = search->recon->buffer[plane];
    const EbPictureBufferDesc* input     = highbd ? pcs->input_frame16bit : ppcs->enhanced_pic;
    EbSpatialFullDistType      sse   = highbd ? svt_full_distortion_kernel16_bits : svt_spatial_full_distortion_kernel;
    int64_t                    error = 0;
    int                        start = 0;
    for (int y = 0; y < height; y += rows) {
        const int end = AOMMIN(y + rows, height);
        for (int i = 0; i < end - y; i++) {
            memcpy(stripe + i * pitch, src, width << highbd);
            src += src_pitch;
        }
        edges            = filter_lpf_edges(edges, stripe, stride, plane, limits, level, highbd, bd, VERT_EDGE);
        edges            = filter_lpf_edges(edges, stripe, stride, plane, limits, level, highbd, bd, HORZ_EDGE);
        const int bottom = end == height ? height : end - halo;
        error += sse(input->buffer[plane],
                     start * input->stride[plane],
                     input->stride[plane],
                     search->pixels,
                     (start - y + halo) * stride,
                     stride,
                     width,
                     bottom - start);
        if (end < height) {
            memcpy(search->pixels, stripe + (rows - halo) * pitch, halo * pitch);
        }
        start = bottom;
    }
    return error;
}

static int64_t try_filter_frame(PictureControlSet* pcs, LpfSearch* search, int plane, int level) {
    LoopFilter* lf = &pcs->ppcs->frm_hdr.loop_filter_params;
    if (plane == 0) {
        lf->filter_level[0] = lf->filter_level[1] = level;
    } else if (plane == 1) {
        lf->filter_level_u = level;
    } else {
        lf->filter_level_v = level;
    }

    if (!level) {
        return picture_sse_calculations(pcs, search->recon, plane);
    }
    if (search->edges) {
        return score_lpf_stripes(pcs, search, plane, level);
    }

    svt_av1_loop_filter_frame(search->recon, pcs, plane, plane + 1);
    const int64_t error = picture_sse_calculations(pcs, search->recon, plane);
    copy_lpf_plane(search->recon, plane, search->pixels, false);
    return error;
}

static int32_t search_filter_level(PictureControlSet* pcs, LpfSearch* search, int plane, const int32_t* last) {
    const int32_t      min_filter_level = 0;
    const int32_t      max_filter_level = MAX_LOOP_FILTER;
    int32_t            filt_direction   = 0;
    const FrameHeader* frm_hdr          = &pcs->ppcs->frm_hdr;
    const int          lvl              = plane ? last[plane + 1] : (last[0] + last[1] + 1) >> 1;
    int32_t            filt_mid         = clamp(lvl, min_filter_level, max_filter_level);
    int32_t            filter_step      = filt_mid < 16 ? 4 : filt_mid / 4;
    int64_t            ss_err[MAX_LOOP_FILTER + 1];
    memset(ss_err, 0xff, sizeof(ss_err));
    if (!search->edges) {
        copy_lpf_plane(search->recon, plane, search->pixels, true);
    } else if (plane != 2) {
        search->ready = false;
    }
    int64_t best_err        = try_filter_frame(pcs, search, plane, filt_mid);
    int32_t filt_best       = filt_mid;
    ss_err[filt_mid]        = best_err;
    int32_t tot_convergence = 0;
    while (filter_step > 0) {
        const int32_t filt_high = AOMMIN(filt_mid + filter_step, max_filter_level);
        const int32_t filt_low  = AOMMAX(filt_mid - filter_step, min_filter_level);

        // Bias against raising loop filter in favor of lowering it.
        int64_t bias = (best_err >> (15 - (filt_mid / 8))) * filter_step;

        // yx, bias less for large block size
        if (frm_hdr->tx_mode != ONLY_4X4) {
            bias >>= 1;
        }

        if (filt_direction <= 0 && filt_low != filt_mid) {
            // Get Low filter error score
            if (ss_err[filt_low] < 0) {
                ss_err[filt_low] = try_filter_frame(pcs, search, plane, filt_low);
            }
            // If value is close to the best so far then bias towards a lower loop
            // filter value.
            if (ss_err[filt_low] < (best_err + bias)) {
                // Was it actually better than the previous best?
                if (ss_err[filt_low] < best_err) {
                    best_err = ss_err[filt_low];
                }
                filt_best = filt_low;
            }
        }

        // Now look at filt_high
        if (filt_direction >= 0 && filt_high != filt_mid) {
            if (ss_err[filt_high] < 0) {
                ss_err[filt_high] = try_filter_frame(pcs, search, plane, filt_high);
            }
            // If value is significantly better than previous best, bias added against
            // raising filter value
            if (ss_err[filt_high] < (best_err - bias)) {
                best_err  = ss_err[filt_high];
                filt_best = filt_high;
            }
        }

        // Half the step distance if the best filter value was the same as last time
        if (filt_best == filt_mid) {
            tot_convergence++;
            if (tot_convergence == pcs->ppcs->dlf_ctrls.early_exit_convergence) {
                filter_step = 0;
            } else {
                filter_step /= 2;
            }
            filt_direction = 0;
        } else {
            filt_direction = (filt_best < filt_mid) ? -1 : 1;
            filt_mid       = filt_best;
        }
    }
    if (plane == 0) {
        pcs->zero_filt_sse = ss_err[0];
        pcs->best_filt_sse = ss_err[filt_best];
    }
    return filt_best;
}

static void me_based_dlf_skip(PictureControlSet* pcs, uint16_t prev_dlf_dist_th, bool* do_y, bool* do_uv) {
    *do_y  = true;
    *do_uv = true;
    if (pcs->slice_type == I_SLICE) {
        return;
    }

    const uint8_t in_res = pcs->ppcs->input_resolution;
    // For flat, mult should be based on update_type since all pics are temporal layer 0
    const int      mult                 = pcs->ppcs->hierarchical_levels ? (pcs->temporal_layer_index + 1)
        : frame_is_boosted(pcs->ppcs)                                    ? 1
        : frame_is_leaf(pcs->ppcs)                                       ? 3
                                                                         : 2;
    const uint32_t use_zero_strength_th = disable_dlf_th[pcs->ppcs->dlf_ctrls.zero_filter_strength_lvl][in_res] * mult;
    if (!use_zero_strength_th) {
        return;
    }

    uint32_t total_me_sad = 0;
    for (uint16_t b64_index = 0; b64_index < pcs->b64_total_count; ++b64_index) {
        total_me_sad += pcs->ppcs->rc_me_distortion[b64_index];
    }
    uint32_t average_me_sad = total_me_sad / pcs->b64_total_count;

    int32_t prev_dlf_dist = 0;
    if (prev_dlf_dist_th) {
        int32_t tot_refs = 0;
        for (uint32_t ref_it = 0; ref_it < pcs->ppcs->tot_ref_frame_types; ++ref_it) {
            MvReferenceFrame ref_pair = pcs->ppcs->ref_frame_type_arr[ref_it];
            MvReferenceFrame rf[2];
            av1_set_ref_frame(rf, ref_pair);

            if (rf[1] == NONE_FRAME) {
                uint8_t            list_idx = get_list_idx(rf[0]);
                uint8_t            ref_idx  = get_ref_frame_idx(rf[0]);
                EbReferenceObject* ref_obj  = pcs->ref_pic_ptr_array[list_idx][ref_idx]->object_ptr;

                if (ref_obj->dlf_dist_dev >= 0 && ref_obj->tmp_layer_idx <= pcs->temporal_layer_index) {
                    prev_dlf_dist += ref_obj->dlf_dist_dev;
                    tot_refs++;
                }
            }
        }
        if (tot_refs) {
            prev_dlf_dist /= tot_refs;
        }
    }

    if (!prev_dlf_dist_th || (prev_dlf_dist < (prev_dlf_dist_th * mult))) {
        if (average_me_sad < use_zero_strength_th) {
            *do_y = false;
        }
        if (average_me_sad < (use_zero_strength_th * 2)) {
            *do_uv = false;
        }
    }
}

/*************************************************************************************************
* svt_av1_pick_filter_level_by_q
* Choose the optimal loop filter levels by qindex
*************************************************************************************************/
void svt_av1_pick_filter_level_by_q(PictureControlSet* pcs, uint8_t qindex, int32_t* filter_level) {
    SequenceControlSet* scs     = pcs->scs;
    FrameHeader*        frm_hdr = &pcs->ppcs->frm_hdr;

    const uint8_t in_res           = pcs->ppcs->input_resolution;
    const int32_t inter_frame_mult = inter_frame_multiplier[in_res];

    int32_t min_ref_filter_level[2] = {MAX_LOOP_FILTER, MAX_LOOP_FILTER};
    int32_t min_ref_filter_level_u  = MAX_LOOP_FILTER;
    int32_t min_ref_filter_level_v  = MAX_LOOP_FILTER;

    for (uint32_t ref_it = 0; ref_it < pcs->ppcs->tot_ref_frame_types; ++ref_it) {
        MvReferenceFrame ref_pair = pcs->ppcs->ref_frame_type_arr[ref_it];
        MvReferenceFrame rf[2];
        av1_set_ref_frame(rf, ref_pair);

        if (rf[1] == NONE_FRAME) {
            uint8_t            list_idx = get_list_idx(rf[0]);
            uint8_t            ref_idx  = get_ref_frame_idx(rf[0]);
            EbReferenceObject* ref_obj  = pcs->ref_pic_ptr_array[list_idx][ref_idx]->object_ptr;

            min_ref_filter_level[0] = MIN(min_ref_filter_level[0], ref_obj->filter_level[0]);
            min_ref_filter_level[1] = MIN(min_ref_filter_level[1], ref_obj->filter_level[1]);
            min_ref_filter_level_u  = MIN(min_ref_filter_level_u, ref_obj->filter_level_u);
            min_ref_filter_level_v  = MIN(min_ref_filter_level_v, ref_obj->filter_level_v);
        }
    }

    const int32_t min_filter_level = 0;
    const int32_t max_filter_level = MAX_LOOP_FILTER; // av1_get_max_filter_level(cpi);
    const int32_t q                = svt_aom_ac_quant_qtx(qindex, 0, (EbBitDepth)scs->static_config.encoder_bit_depth);
    // These values were determined by linear fitting the result of the
    // searched level for 8 bit depth:
    // Keyframes: filt_guess = q * 0.06699 - 1.60817
    // Other frames: filt_guess = q * 0.02295 + 2.48225
    //
    // And high bit depth separately:
    // filt_guess = q * 0.316206 + 3.87252
    int32_t filt_guess;
    switch (scs->static_config.encoder_bit_depth) {
    case EB_EIGHT_BIT:
        filt_guess = (frm_hdr->frame_type == KEY_FRAME) ? ROUND_POWER_OF_TWO(q * 17563 - 421574, 18)
                                                        : ROUND_POWER_OF_TWO(q * inter_frame_mult + 650707, 18);
        break;
    case EB_TEN_BIT:
        filt_guess = ROUND_POWER_OF_TWO(q * 20723 + 4060632, 20);
        break;
    case EB_TWELVE_BIT:
        filt_guess = ROUND_POWER_OF_TWO(q * 20723 + 16242526, 22);
        break;
    default:
        assert(0 &&
               "bit_depth should be EB_EIGHT_BIT, EB_TEN_BIT "
               "or EB_TWELVE_BIT");
        return;
    }
    if (SVT_EFFECTIVE_BIT_DEPTH(scs->static_config.encoder_bit_depth) != EB_EIGHT_BIT &&
        frm_hdr->frame_type == KEY_FRAME) {
        filt_guess -= 4;
    }

    int32_t filt_guess_chroma = filt_guess / 2;
    bool    do_y = true, do_uv = true;
    // Don't use prev_dlf_dist_th b/c deriving the filter strength from QP is mainly used for SB-based DLF and we do not compute the
    // SSE in that path.
    me_based_dlf_skip(pcs, 0, &do_y, &do_uv);
    if (!do_y) {
        filt_guess = 0;
    }
    if (!do_uv) {
        filt_guess_chroma = 0;
    }
    // Force filter_level to 0 if loop-filter is shut for 1 (or many) of the sub-layer reference frame(s)
    filter_level[0] = min_ref_filter_level[0] || frame_is_boosted(pcs->ppcs)
        ? clamp(filt_guess, min_filter_level, max_filter_level)
        : 0;

    filter_level[1] = min_ref_filter_level[1] || frame_is_boosted(pcs->ppcs)
        ? clamp(filt_guess, min_filter_level, max_filter_level)
        : 0;

    filter_level[2] = min_ref_filter_level_u || frame_is_boosted(pcs->ppcs)
        ? clamp(filt_guess_chroma, min_filter_level, max_filter_level)
        : 0;

    filter_level[3] = min_ref_filter_level_v || frame_is_boosted(pcs->ppcs)
        ? clamp(filt_guess_chroma, min_filter_level, max_filter_level)
        : 0;
}

/*************************************************************************************************
* svt_av1_pick_filter_level
* Choose the optimal loop filter levels
*************************************************************************************************/
EbErrorType svt_av1_pick_filter_level(PictureControlSet* pcs, DlfContext* ctx) {
    FrameHeader*             frm_hdr       = &pcs->ppcs->frm_hdr;
    struct LoopFilter* const lf            = &frm_hdr->loop_filter_params;
    const int32_t            sharpness_val = CLIP3(0, 7, pcs->scs->static_config.sharpness);

    LpfPickMethod method = (LpfPickMethod)pcs->ppcs->dlf_ctrls.pick_method;

    lf->sharpness_level = sharpness_val;
    if (frm_hdr->frame_type == KEY_FRAME &&
        (pcs->scs->static_config.tune == TUNE_VQ || pcs->scs->static_config.tune == TUNE_FILM_GRAIN)) {
        lf->sharpness_level = MIN(7, sharpness_val + 2);
    }

    if (pcs->scs->static_config.tune == TUNE_IQ || pcs->scs->static_config.tune == TUNE_MS_SSIM) {
        // Loop filter sharpness levels are highly nonlinear. Visually, lf sharpness 1 is closer to 7 than
        // it is to 0, so in practice let's choose between levels 0, 1 and 7 to keep it simple
        int32_t max_lf_sharpness;

        if (frm_hdr->quantization_params.base_q_idx <= 112) {
            max_lf_sharpness = 7;
        } else if (frm_hdr->quantization_params.base_q_idx <= 160) {
            max_lf_sharpness = 1;
        } else {
            max_lf_sharpness = 0;
        }

        lf->sharpness_level = MIN(lf->sharpness_level, max_lf_sharpness);
    } else {
        // Increasingly reduce lf sharpness the higher the frame qindex to avoid blocking artifacts
        const uint8_t qindex    = frm_hdr->quantization_params.base_q_idx;
        const int32_t reduction = (qindex >= 160) + (qindex >= 200) + (qindex >= 240);
        lf->sharpness_level     = MAX(0, lf->sharpness_level - reduction);
    }
    if (method == LPF_PICK_MINIMAL_LPF) {
        lf->filter_level[0] = lf->filter_level[1] = 0;
    } else if (method >= LPF_PICK_FROM_Q) {
        int32_t filter_level[4];
        svt_av1_pick_filter_level_by_q(pcs, frm_hdr->quantization_params.base_q_idx, filter_level);
        lf->filter_level[0] = filter_level[0];
        lf->filter_level[1] = filter_level[1];
        lf->filter_level_u  = filter_level[2];
        lf->filter_level_v  = filter_level[3];
    } else if (CONFIG_ENABLE_DLF_SEARCH) {
        // RTC uses LPF_PICK_FROM_Q; the full/sub-image DLF search is unreachable and DCE'd.
        assert(ctx);
        if (pcs->ppcs->dlf_ctrls.dlf_avg && pcs->ppcs->tot_ref_frame_types > 0) {
            int32_t tot_ref_filter_level[2] = {0, 0};
            int32_t tot_ref_filter_level_u  = 0;
            int32_t tot_ref_filter_level_v  = 0;

            int32_t tot_refs = 0;

            for (uint32_t ref_it = 0; ref_it < pcs->ppcs->tot_ref_frame_types; ++ref_it) {
                MvReferenceFrame ref_pair = pcs->ppcs->ref_frame_type_arr[ref_it];
                MvReferenceFrame rf[2];
                av1_set_ref_frame(rf, ref_pair);

                if (rf[1] == NONE_FRAME) {
                    uint8_t            list_idx = get_list_idx(rf[0]);
                    uint8_t            ref_idx  = get_ref_frame_idx(rf[0]);
                    EbReferenceObject* ref_obj  = pcs->ref_pic_ptr_array[list_idx][ref_idx]->object_ptr;

                    tot_ref_filter_level[0] += ref_obj->filter_level[0];
                    tot_ref_filter_level[1] += ref_obj->filter_level[1];
                    tot_ref_filter_level_u += ref_obj->filter_level_u;
                    tot_ref_filter_level_v += ref_obj->filter_level_v;

                    tot_refs++;
                }
            }

            lf->filter_level[0] = tot_ref_filter_level[0] / tot_refs;
            lf->filter_level[1] = tot_ref_filter_level[1] / tot_refs;
            lf->filter_level_u  = tot_ref_filter_level_u / tot_refs;
            lf->filter_level_v  = tot_ref_filter_level_v / tot_refs;
        }
        bool do_y = true, do_uv = true;
        me_based_dlf_skip(pcs, pcs->ppcs->dlf_ctrls.prev_dlf_dist_th, &do_y, &do_uv);

        const int32_t last_frame_filter_level[4] = {
            lf->filter_level[0], lf->filter_level[1], lf->filter_level_u, lf->filter_level_v};
        const bool can_inherit = !frame_is_boosted(pcs->ppcs) && pcs->ppcs->tot_ref_frame_types > 0;
        const bool search_y    = !can_inherit || !pcs->ppcs->dlf_ctrls.use_ref_avg_y;
        const bool search_uv   = !can_inherit || !pcs->ppcs->dlf_ctrls.use_ref_avg_uv;
        LpfSearch  search;
        if (do_y && (search_y || (do_uv && search_uv))) {
            EbErrorType err = prepare_search(pcs, ctx, &search);
            if (err != EB_ErrorNone) {
                return err;
            }
        }

        if (!do_y) {
            lf->filter_level[0] = lf->filter_level[1] = 0;
        } else if (search_y) {
            lf->filter_level[0] = lf->filter_level[1] = search_filter_level(pcs, &search, 0, last_frame_filter_level);
        } else if (last_frame_filter_level[0] || last_frame_filter_level[1]) {
            int32_t prev_dlf_dist = 0;
            int32_t tot_refs      = 0;
            for (uint32_t ref_it = 0; ref_it < pcs->ppcs->tot_ref_frame_types; ++ref_it) {
                MvReferenceFrame ref_pair = pcs->ppcs->ref_frame_type_arr[ref_it];
                MvReferenceFrame rf[2];
                av1_set_ref_frame(rf, ref_pair);

                if (rf[1] == NONE_FRAME) {
                    uint8_t            list_idx = get_list_idx(rf[0]);
                    uint8_t            ref_idx  = get_ref_frame_idx(rf[0]);
                    EbReferenceObject* ref_obj  = pcs->ref_pic_ptr_array[list_idx][ref_idx]->object_ptr;

                    if (ref_obj->dlf_dist_dev >= 0) {
                        prev_dlf_dist += ref_obj->dlf_dist_dev;
                        tot_refs++;
                    }
                }
            }
            if (tot_refs) {
                prev_dlf_dist /= tot_refs;
            }

            // If improvement from DLF of ref frames is small, disable DLF for the current frame
            if (tot_refs && prev_dlf_dist < 5) {
                lf->filter_level[0] = lf->filter_level[1] = 0;
            }
        }

        if (!do_uv || (lf->filter_level[0] == 0 && lf->filter_level[1] == 0)) {
            // chroma filtering not allowed if luma filters off
            lf->filter_level_u = 0;
            lf->filter_level_v = 0;
        } else if (search_uv) {
            lf->filter_level_u = search_filter_level(pcs, &search, 1, last_frame_filter_level);
            lf->filter_level_v = search_filter_level(pcs, &search, 2, last_frame_filter_level);
        } else {
            lf->filter_level_u = last_frame_filter_level[2];
            lf->filter_level_v = last_frame_filter_level[3];
        }
    }

    return EB_ErrorNone;
}

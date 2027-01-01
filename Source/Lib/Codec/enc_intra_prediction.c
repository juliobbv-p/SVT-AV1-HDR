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

#include <stdlib.h>
#include <string.h>
#include "enc_intra_prediction.h"
#include "md_process.h"
#include "common_dsp_rtcd.h"
#include "transforms.h"

static int get_filt_type(const MacroBlockD* xd, int plane) {
    const MbModeInfo* above = plane ? xd->chroma_above_mbmi : xd->above_mbmi;
    const MbModeInfo* left  = plane ? xd->chroma_left_mbmi : xd->left_mbmi;
    return (above && svt_aom_is_smooth(&above->block_mi, plane)) || (left && svt_aom_is_smooth(&left->block_mi, plane));
}

// bsize is luma bsize.
// tx_size should be the proper size for the plane (chroma size for UV plane, luma size for Y plane).
// Available pixels of the above, above-right, left and below-left edges of a transform block.
static void get_intra_edge_px(const MacroBlockD* xd, BlockSize bsize, TxSize tx_size, int32_t col_off, int32_t row_off,
                              int32_t plane, int32_t chroma_ss, Part shape, const SeqHeader* seq_header_ptr,
                              int32_t* n_top_px, int32_t* n_topright_px, int32_t* n_left_px, int32_t* n_bottomleft_px) {
    const int ss = plane ? chroma_ss : 0;
    // Chroma covers at least 4x4 samples. Check availability over the corresponding luma area.
    if (ss) {
        if (bsize < BLOCK_8X8) {
            bsize = BLOCK_8X8;
        } else if (bsize == BLOCK_4X16) {
            bsize = BLOCK_8X16;
        } else if (bsize == BLOCK_16X4) {
            bsize = BLOCK_16X8;
        }
    }
    const int  wpx       = block_size_wide[bsize] >> ss;
    const int  hpx       = block_size_high[bsize] >> ss;
    const int  txwpx     = tx_size_wide[tx_size];
    const int  txhpx     = tx_size_high[tx_size];
    const int  x         = col_off << MI_SIZE_LOG2;
    const int  y         = row_off << MI_SIZE_LOG2;
    const int  txw       = eb_tx_size_wide_unit[tx_size];
    const int  txh       = eb_tx_size_high_unit[tx_size];
    const bool have_top  = row_off || (ss ? xd->chroma_up_available : xd->up_available);
    const bool have_left = col_off || (ss ? xd->chroma_left_available : xd->left_available);
    const int  mi_row    = -xd->mb_to_top_edge >> (3 + MI_SIZE_LOG2);
    const int  mi_col    = -xd->mb_to_left_edge >> (3 + MI_SIZE_LOG2);

    const int           xr          = (xd->mb_to_right_edge >> (3 + ss)) + wpx - x - txwpx;
    const int           yd          = (xd->mb_to_bottom_edge >> (3 + ss)) + hpx - y - txhpx;
    const bool          have_right  = xr > 0 && mi_col + ((col_off + txw) << ss) < xd->tile.mi_col_end;
    const bool          have_bottom = yd > 0 && mi_row + ((row_off + txh) << ss) < xd->tile.mi_row_end;
    const PartitionType partition   = from_shape_to_part[shape];
    const BlockSize     sb_size     = seq_header_ptr->sb_size;

    const bool have_top_right = svt_aom_intra_has_top_right(
        sb_size, bsize, mi_row, mi_col, have_top, have_right, partition, tx_size, row_off, col_off, ss, ss);
    const bool have_bottom_left = svt_aom_intra_has_bottom_left(
        sb_size, bsize, mi_row, mi_col, have_bottom, have_left, partition, tx_size, row_off, col_off, ss, ss);

    *n_top_px        = have_top ? CLIP3(0, txwpx, xr + txwpx) : 0;
    *n_topright_px   = have_top_right ? AOMMIN(txwpx, xr) : 0;
    *n_left_px       = have_left ? CLIP3(0, txhpx, yd + txhpx) : 0;
    *n_bottomleft_px = have_bottom_left ? AOMMIN(txhpx, yd) : 0;
}

// Cache each side separately. Two angles may share only the top or only the left edge.
typedef struct DrEdgeParams {
    uint8_t top;
    uint8_t left;
} DrEdgeParams;

static DrEdgeParams dr_edge_params[TX_SIZES_ALL][2][DIRECTIONAL_MODES][2 * MAX_ANGLE_DELTA + 1];

static uint8_t edge_variant(int w, int h, int delta, int type, bool short_edge) {
    const int strength = svt_aom_intra_edge_filter_strength(w, h, delta, type);
    const int upsample = svt_aom_use_intra_edge_upsample(w, h, delta, type);
    assert(strength <= 3 && !(strength && upsample));
    return (short_edge ? INTRA_EDGE_VARIANTS : 0) + (upsample ? 4 : strength);
}

void svt_aom_init_dr_edge_params(void) {
    for (int tx = 0; tx < TX_SIZES_ALL; tx++) {
        const int w = tx_size_wide[tx], h = tx_size_high[tx];
        for (int type = 0; type < 2; type++) {
            for (int m = 0; m < DIRECTIONAL_MODES; m++) {
                for (int d = -MAX_ANGLE_DELTA; d <= MAX_ANGLE_DELTA; d++) {
                    const int     angle = mode_to_angle_map[V_PRED + m] + d * ANGLE_STEP;
                    DrEdgeParams* p     = &dr_edge_params[tx][type][m][d + MAX_ANGLE_DELTA];
                    p->top  = angle < 180 && angle != 90 ? edge_variant(w, h, angle - 90, type, angle > 90) : 0;
                    p->left = angle > 90 && angle != 180 ? edge_variant(h, w, angle - 180, type, angle < 180) : 0;
                }
            }
        }
    }
}

// Repeat the last sample to complete the edge. Use fill if the entire edge is missing.
static INLINE int load_intra_edge(IntraEdge* edge, const uint8_t* src, int count, int length, int fill, int corner,
                                  bool highbd) {
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (highbd) {
        uint16_t* dst = edge->hi + 16;
        dst[-1]       = corner;
        if (count) {
            svt_memcpy(dst, src, count * sizeof(*dst));
        }
        if (count < length) {
            svt_aom_memset16(dst + count, count ? dst[count - 1] : fill, length - count);
        }
        return dst[0];
    }
#else
    (void)highbd;
#endif
    uint8_t* dst = edge->lo + 32;
    dst[-1]      = corner;
    if (count) {
        svt_memcpy(dst, src, count);
    }
    if (count < length) {
        memset(dst + count, count ? dst[count - 1] : fill, length - count);
    }
    return dst[0];
}

static void load_edges(IntraReferences* ref, const uint8_t* top_src, const uint8_t* left_src, int corner, int nt,
                       int nl, int right, int bottom, int width, int height, int depth) {
    const bool highbd = SVT_EFFECTIVE_BIT_DEPTH(depth) > EB_EIGHT_BIT;
    const int  base   = highbd ? 128 << (depth - EB_EIGHT_BIT) : 128;
    if (!nt && !nl) {
        corner = base;
    } else if (!nt || !nl) {
        const uint8_t* src = nt ? top_src : left_src;
        corner             = highbd ? *(const uint16_t*)src : *src;
    }

    const int  top_fill  = nl ? corner : base - 1;
    const int  left_fill = nt ? corner : base + 1;
    const int  top       = load_intra_edge(&ref->raw[0], top_src, nt ? nt + right : 0, width, top_fill, corner, highbd);
    const int  left = load_intra_edge(&ref->raw[1], left_src, nl ? nl + bottom : 0, height, left_fill, corner, highbd);
    const bool smooth         = tx_size_wide[ref->tx_size] + tx_size_high[ref->tx_size] >= 24;
    ref->corner               = smooth ? svt_aom_filtered_intra_corner(left, corner, top) : corner;
    ref->available_samples[0] = nt;
    ref->available_samples[1] = nl;
    ref->depth                = depth;
}

static void load_md_edges(IntraReferences* ref, ModeDecisionContext* ctx, PictureControlSet* pcs, TxSize tx, int plane,
                          bool highbd, bool extend_top, bool extend_left) {
    const NeighborArrayUnit* na;
    if (plane == PLANE_Y) {
        na = highbd ? ctx->luma_recon_na_16bit : ctx->recon_neigh_y;
    } else if (plane == PLANE_U) {
        na = highbd ? ctx->cb_recon_na_16bit : ctx->recon_neigh_cb;
    } else {
        na = highbd ? ctx->cr_recon_na_16bit : ctx->recon_neigh_cr;
    }

    const unsigned x = plane ? ctx->round_origin_x >> ctx->subsampling_x : ctx->blk_org_x;
    const unsigned y = plane ? ctx->round_origin_y >> ctx->subsampling_y : ctx->blk_org_y;
    const int      w = tx_size_wide[tx], h = tx_size_high[tx];
    int            nt, nl, right, bottom;
    get_intra_edge_px(ctx->blk_ptr->av1xd,
                      ctx->blk_geom->bsize,
                      tx,
                      0,
                      0,
                      plane,
                      ctx->subsampling_x,
                      ctx->shape,
                      &pcs->scs->seq_header,
                      &nt,
                      &right,
                      &nl,
                      &bottom);
    int corner = 0;
    if (nt && nl) {
        const unsigned tl = svt_aom_na_topleft_offset(na, x, y);
        corner            = highbd ? ((const uint16_t*)na->top_left_array)[tl] : na->top_left_array[tl];
    }
    ref->tx_size   = tx;
    ref->filt_type = pcs->scs->seq_header.enable_intra_edge_filter && get_filt_type(ctx->blk_ptr->av1xd, plane);
    load_edges(ref,
               na->top_array + (x << highbd),
               na->left_array + (y << highbd),
               corner,
               nt,
               nl,
               extend_top ? AOMMIN(h, right) : 0,
               extend_left ? AOMMIN(w, bottom) : 0,
               w + (extend_top ? h : 0),
               h + (extend_left ? w : 0),
               highbd ? EB_TEN_BIT : EB_EIGHT_BIT);
}

// Preserve unfiltered samples for other modes when caching the edge.
static const IntraEdge* prepare_intra_edge(IntraReferences* ref, IntraEdgeCache* ec, unsigned side, unsigned index) {
    IntraEdge* src = &ref->raw[side];
    if (!index) {
        return src;
    }
    IntraEdge* dst = src;
    if (ec) {
        dst = &ec->filtered[side][index - 1];
        if (ec->ready_mask[side] & (1u << index)) {
            return dst;
        }
        ec->ready_mask[side] |= 1u << index;
    }
    const int  w        = tx_size_wide[ref->tx_size];
    const int  h        = tx_size_high[ref->tx_size];
    const bool extended = index < INTRA_EDGE_VARIANTS;
    const int  extent   = side ? h : w;
    const int  length   = extended ? w + h : extent;
    const int  extra    = length - extent;
    const int  op       = index % INTRA_EDGE_VARIANTS;
    const int  n        = ref->available_samples[side];
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (ref->depth > EB_EIGHT_BIT) {
        const uint16_t* raw  = src->hi + 16;
        uint16_t*       edge = dst->hi + 16;
        edge[-1]             = extended ? raw[-1] : ref->corner;
        if (ec) {
            svt_memcpy(edge, raw, length * sizeof(*raw));
        }
        if (op == 4) {
            svt_av1_upsample_intra_edge_high_c(edge, length, ref->depth);
        } else if (op && n) {
            svt_av1_filter_intra_edge_high(edge - 1, n + 1 + extra, op);
        }
    } else
#endif
    {
        const uint8_t* raw  = src->lo + 32;
        uint8_t*       edge = dst->lo + 32;
        edge[-1]            = extended ? raw[-1] : ref->corner;
        if (ec) {
            svt_memcpy(edge, raw, length);
        }
        if (op == 4) {
            svt_av1_upsample_intra_edge(edge, length);
        } else if (op && n) {
            svt_av1_filter_intra_edge(edge - 1, n + 1 + extra, op);
        }
    }
    return dst;
}

static void predict_from_edges(IntraReferences* ref, IntraEdgeCache* ec, uint8_t* dst, int stride, PredictionMode mode,
                               int delta, FilterIntraMode filter_mode, bool enable_filter) {
    const TxSize tx          = ref->tx_size;
    const bool   directional = av1_is_directional_mode(mode) && filter_mode == FILTER_INTRA_MODES;
    int          angle       = 0;
    DrEdgeParams p           = {0};
    if (directional) {
        angle = mode_to_angle_map[mode] + delta * ANGLE_STEP;
        if (angle <= 90 && !ref->available_samples[0]) {
            angle = 90;
        } else if (angle >= 180 && !ref->available_samples[1]) {
            angle = 180;
        } else if (enable_filter) {
            p = dr_edge_params[tx][ref->filt_type][mode - V_PRED][delta + MAX_ANGLE_DELTA];
        }
    }
    const IntraEdge* above   = prepare_intra_edge(ref, ec, 0, p.top);
    const IntraEdge* left    = prepare_intra_edge(ref, ec, 1, p.left);
    const int        up_top  = p.top % INTRA_EDGE_VARIANTS == 4;
    const int        up_left = p.left % INTRA_EDGE_VARIANTS == 4;
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
    if (ref->depth > EB_EIGHT_BIT) {
        uint16_t*       pixels = (uint16_t*)dst;
        const uint16_t* a      = above->hi + 16;
        const uint16_t* l      = left->hi + 16;
        if (directional) {
            svt_aom_highbd_dr_predictor(pixels, stride, tx, a, l, up_top, up_left, angle, ref->depth);
        } else if (filter_mode != FILTER_INTRA_MODES) {
            svt_aom_highbd_filter_intra_predictor(pixels, stride, tx, a, l, filter_mode, ref->depth);
        } else if (mode == DC_PRED) {
            svt_aom_dc_pred_high[ref->available_samples[1] > 0][ref->available_samples[0] > 0][tx](
                pixels, stride, a, l, ref->depth);
        } else {
            svt_aom_pred_high[mode][tx](pixels, stride, a, l, ref->depth);
        }
        return;
    }
#endif
    const uint8_t* a = above->lo + 32;
    const uint8_t* l = left->lo + 32;
    if (directional) {
        svt_aom_dr_predictor(dst, stride, tx, a, l, up_top, up_left, angle);
    } else if (filter_mode != FILTER_INTRA_MODES) {
        svt_av1_filter_intra_predictor(dst, stride, tx, a, l, filter_mode);
    } else if (mode == DC_PRED) {
        svt_aom_dc_pred[ref->available_samples[1] > 0][ref->available_samples[0] > 0][tx](dst, stride, a, l);
    } else {
        svt_aom_eb_pred[mode][tx](dst, stride, a, l);
    }
}

void svt_av1_predict_intra_block(MacroBlockD* xd, BlockSize bsize, TxSize tx_size, PredictionMode mode,
                                 int32_t angle_delta, int32_t use_palette, PaletteInfo* palette_info,
                                 FilterIntraMode filter_intra_mode, uint8_t* top_neigh_array, uint8_t* left_neigh_array,
                                 EbPictureBufferDesc* recon_buffer, int32_t col_off, int32_t row_off, int32_t plane,
                                 Part shape, uint32_t dst_offset_x, uint32_t dst_offset_y, SeqHeader* seq_header_ptr,
                                 EbBitDepth bit_depth) {
    const int is_16bit = (bit_depth == EB_EIGHT_BIT) ? 0 : 1;

    assert(plane >= PLANE_Y && plane < MAX_PLANES);
    uint8_t* dst = recon_buffer->buffer[plane] +
        ((dst_offset_x + (dst_offset_y)*recon_buffer->stride[plane]) << is_16bit);
    int32_t dst_stride = recon_buffer->stride[plane];

    if (use_palette) {
        const int       ss          = plane && recon_buffer->color_format != EB_YUV444;
        const int       wpx         = AOMMAX(4, block_size_wide[bsize] >> ss);
        const int32_t   txwpx       = tx_size_wide[tx_size];
        const int32_t   txhpx       = tx_size_high[tx_size];
        const int32_t   x           = col_off << MI_SIZE_LOG2;
        const int32_t   y           = row_off << MI_SIZE_LOG2;

        const uint8_t* const  map     = palette_info->color_idx_map;
        const uint16_t* const palette = palette_info->pmi.palette_colors + plane * PALETTE_MAX_SIZE;
        if (is_16bit) {
            uint16_t* dst16 = (uint16_t*)dst;
            for (int r = 0; r < txhpx; ++r) {
                for (int c = 0; c < txwpx; ++c) {
                    dst16[r * dst_stride + c] = palette[map[(r + y) * wpx + c + x]];
                }
            }
        } else {
            for (int r = 0; r < txhpx; ++r) {
                for (int c = 0; c < txwpx; ++c) {
                    dst[r * dst_stride + c] = (uint8_t)palette[map[(r + y) * wpx + c + x]];
                }
            }
        }
        return;
    }
    int32_t n_top_px, n_topright_px, n_left_px, n_bottomleft_px;
    get_intra_edge_px(xd,
                      bsize,
                      tx_size,
                      col_off,
                      row_off,
                      plane,
                      recon_buffer->color_format == EB_YUV444 ? 0 : 1,
                      shape,
                      seq_header_ptr,
                      &n_top_px,
                      &n_topright_px,
                      &n_left_px,
                      &n_bottomleft_px);

    const bool directional = av1_is_directional_mode(mode) && filter_intra_mode == FILTER_INTRA_MODES;
    const int  angle       = directional ? mode_to_angle_map[mode] + angle_delta * ANGLE_STEP : 0;
    const int  w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
    const int  right  = angle && angle < 90 ? h : 0;
    const int  bottom = angle > 180 ? w : 0;
    int        corner = 0;
    if (n_top_px && n_left_px && (directional || mode == PAETH_PRED || filter_intra_mode != FILTER_INTRA_MODES)) {
        corner = is_16bit ? ((const uint16_t*)top_neigh_array)[-1] : top_neigh_array[-1];
    }
    IntraReferences ref;
    ref.tx_size   = tx_size;
    ref.filt_type = directional && seq_header_ptr->enable_intra_edge_filter ? get_filt_type(xd, plane) : 0;
    load_edges(&ref,
               top_neigh_array,
               left_neigh_array,
               corner,
               n_top_px,
               n_left_px,
               AOMMIN(right, n_topright_px),
               AOMMIN(bottom, n_bottomleft_px),
               w + right,
               h + bottom,
               bit_depth);
    predict_from_edges(
        &ref, NULL, dst, dst_stride, mode, angle_delta, filter_intra_mode, seq_header_ptr->enable_intra_edge_filter);
}

// Predict one full-resolution chroma transform. Interior references come from
// this candidate's reconstructed transforms; boundary references come from MD.
void svt_av1_intra_prediction_uv_txb(ModeDecisionContext* ctx, PictureControlSet* pcs,
                                     ModeDecisionCandidateBuffer* cand_bf, unsigned plane, unsigned x, unsigned y) {
    assert(!ctx->subsampling_x && plane > 0 && plane < MAX_PLANES);
    const int          hbd   = !!SVT_EFFECTIVE_HBD_MD(ctx->hbd_md);
    const unsigned     bytes = 1u << hbd;
    const BlockSize    bsize = ctx->blk_geom->bsize;
    const TxSize       tx    = av1_get_max_uv_txsize(bsize, 0, 0);
    const unsigned     w = tx_size_wide[tx], h = tx_size_high[tx];
    NeighborArrayUnit* na                      = plane == 1 ? (hbd ? ctx->cb_recon_na_16bit : ctx->recon_neigh_cb)
                                                            : (hbd ? ctx->cr_recon_na_16bit : ctx->recon_neigh_cr);
    uint16_t           top_storage[2 * 32 + 1] = {0}, left_storage[2 * 32 + 1] = {0};
    uint8_t*           top    = (uint8_t*)top_storage + bytes;
    uint8_t*           left   = (uint8_t*)left_storage + bytes;
    const uint8_t*     rec    = cand_bf->recon->buffer[plane];
    const unsigned     stride = cand_bf->recon->stride[plane];
    if (y) {
        const unsigned n = MIN(2 * w, ctx->blk_geom->bwidth - x);
        memcpy(top, rec + (x + (y - 1) * stride) * bytes, n * bytes);
        for (unsigned i = n; i < 2 * w; ++i) {
            memcpy(top + i * bytes, top + (n - 1) * bytes, bytes);
        }
    } else if (ctx->blk_org_y) {
        memcpy(top, na->top_array + (ctx->blk_org_x + x) * bytes, 2 * w * bytes);
    }
    if (x) {
        // The transform below the left neighbor has not been reconstructed yet.
        for (unsigned i = 0; i < 2 * h; ++i) {
            memcpy(left + i * bytes, rec + (x - 1 + (y + MIN(i, h - 1)) * stride) * bytes, bytes);
        }
    } else if (ctx->blk_org_x) {
        const unsigned sb = pcs->scs->sb_size;
        const unsigned n  = MIN(2 * h, sb - ((ctx->blk_org_y + y) % sb));
        memcpy(left, na->left_array + (ctx->blk_org_y + y) * bytes, n * bytes);
        for (unsigned i = n; i < 2 * h; ++i) {
            memcpy(left + i * bytes, left + (n - 1) * bytes, bytes);
        }
    }
    const uint8_t* tl = NULL;
    if (x && y) {
        tl = rec + (x - 1 + (y - 1) * stride) * bytes;
    } else if (y && ctx->blk_org_x) {
        tl = na->left_array + (ctx->blk_org_y + y - 1) * bytes;
    } else if (x && ctx->blk_org_y) {
        tl = na->top_array + (ctx->blk_org_x + x - 1) * bytes;
    } else if (ctx->blk_org_x && ctx->blk_org_y) {
        tl = na->top_left_array + svt_aom_na_topleft_offset(na, ctx->blk_org_x, ctx->blk_org_y) * bytes;
    }
    if (tl) {
        memcpy(top - bytes, tl, bytes);
        memcpy(left - bytes, tl, bytes);
    }
    svt_av1_predict_intra_block(ctx->blk_ptr->av1xd,
                                bsize,
                                tx,
                                (PredictionMode)cand_bf->cand->block_mi.uv_mode,
                                cand_bf->cand->block_mi.angle_delta[PLANE_TYPE_UV],
                                0,
                                NULL,
                                FILTER_INTRA_MODES,
                                top,
                                left,
                                cand_bf->pred,
                                x >> 2,
                                y >> 2,
                                plane,
                                ctx->shape,
                                x,
                                y,
                                &pcs->scs->seq_header,
                                hbd ? EB_TEN_BIT : EB_EIGHT_BIT);
}

static void predict_md_intra(ModeDecisionContext* ctx, PictureControlSet* pcs, EbPictureBufferDesc* pred, int plane,
                             bool highbd, TxSize tx, PredictionMode mode, int delta, FilterIntraMode filter_mode) {
    IntraReferences ref;
    const int       angle = av1_is_directional_mode(mode) ? mode_to_angle_map[mode] + delta * ANGLE_STEP : 0;
    load_md_edges(&ref, ctx, pcs, tx, plane, highbd, angle && angle < 90, angle > 180);
    predict_from_edges(&ref,
                       NULL,
                       pred->buffer[plane],
                       pred->stride[plane],
                       mode,
                       delta,
                       filter_mode,
                       pcs->scs->seq_header.enable_intra_edge_filter);
}

EbErrorType svt_av1_intra_prediction(uint8_t hbd_md, ModeDecisionContext* ctx, PictureControlSet* pcs,
                                     ModeDecisionCandidateBuffer* cand_bf) {
    SVT_FOLD_HBD_MD(hbd_md);
    const ModeDecisionCandidate* cand   = cand_bf->cand;
    const BlockModeInfo*         mi     = &cand->block_mi;
    const BlockSize              bsize  = ctx->blk_geom->bsize;
    const bool                   highbd = !!hbd_md;
    EbPictureBufferDesc*         pred   = cand_bf->pred;
    if (!ctx->uv_intra_comp_only) {
        cand_bf->dct_dct_key  = 0;
        const TxSize    tx    = tx_depth_to_tx_size[mi->tx_depth][bsize];
        const int       delta = mi->angle_delta[PLANE_TYPE_Y];
        IntraEdgeCache* ec    = &ctx->intra_edge;
        if (cand->palette_info && cand->palette_size[0] > 0) {
            svt_av1_predict_intra_block(ctx->blk_ptr->av1xd,
                                        bsize,
                                        tx,
                                        mi->mode,
                                        delta,
                                        1,
                                        cand->palette_info,
                                        mi->filter_intra_mode,
                                        NULL,
                                        NULL,
                                        pred,
                                        0,
                                        0,
                                        PLANE_Y,
                                        ctx->shape,
                                        0,
                                        0,
                                        &pcs->scs->seq_header,
                                        highbd ? EB_TEN_BIT : EB_EIGHT_BIT);
        } else if (CONFIG_ENABLE_INTRA_EDGE_CACHE && ec->on) {
            if (!ec->valid || ec->ref.tx_size != tx || (ec->ref.depth > EB_EIGHT_BIT) != highbd) {
                load_md_edges(&ec->ref, ctx, pcs, tx, PLANE_Y, highbd, true, true);
                ec->valid         = true;
                ec->ready_mask[0] = ec->ready_mask[1] = 0;
            }
            predict_from_edges(&ec->ref,
                               ec,
                               pred->y_buffer,
                               pred->y_stride,
                               mi->mode,
                               delta,
                               mi->filter_intra_mode,
                               pcs->scs->seq_header.enable_intra_edge_filter);
        } else {
            predict_md_intra(ctx, pcs, pred, PLANE_Y, highbd, tx, mi->mode, delta, mi->filter_intra_mode);
        }
    }
    if (ctx->mds_do_chroma) {
        const TxSize         tx   = svt_aom_multi_uv_tx(bsize, ctx->subsampling_x)
                      ? blocksize_to_txsize[bsize]
                      : av1_get_max_uv_txsize(bsize, ctx->subsampling_x, ctx->subsampling_y);
        const PredictionMode mode = mi->uv_mode == UV_CFL_PRED ? DC_PRED : (PredictionMode)mi->uv_mode;
        for (int plane = PLANE_U; plane < MAX_PLANES; ++plane) {
            predict_md_intra(
                ctx, pcs, pred, plane, highbd, tx, mode, mi->angle_delta[PLANE_TYPE_UV], FILTER_INTRA_MODES);
        }
    }
    return EB_ErrorNone;
}

void svt_aom_precompute_intra_pred_for_inter_intra(PictureControlSet* pcs, ModeDecisionContext* ctx) {
    IntraReferences ref;
    const TxSize    tx = tx_depth_to_tx_size[0][ctx->blk_geom->bsize];
    load_md_edges(&ref, ctx, pcs, tx, PLANE_Y, SVT_EFFECTIVE_HBD_MD(ctx->hbd_md), false, false);
    for (int i = 0; i < INTERINTRA_MODES; ++i) {
        predict_from_edges(&ref,
                           NULL,
                           ctx->intrapred_buf[i],
                           ctx->blk_geom->bwidth,
                           interintra_to_intra_mode[i],
                           0,
                           FILTER_INTRA_MODES,
                           false);
    }
}

EbErrorType svt_aom_update_neighbor_samples_array_open_loop_mb(uint8_t use_top_righ_bottom_left,
                                                               uint8_t update_top_neighbor, uint8_t* above_ref,
                                                               uint8_t* left_ref, EbPictureBufferDesc* input_ptr,
                                                               uint32_t stride, uint32_t src_origin_x,
                                                               uint32_t src_origin_y, uint8_t bwidth, uint8_t bheight) {
    EbErrorType return_error = EB_ErrorNone;

    uint32_t idx;
    uint8_t* src_ptr;
    uint8_t* read_ptr;
    uint32_t count;

    uint32_t width              = input_ptr->width;
    uint32_t height             = input_ptr->height;
    uint32_t block_width_neigh  = use_top_righ_bottom_left ? bwidth << 1 : bwidth;
    uint32_t block_height_neigh = use_top_righ_bottom_left ? bheight << 1 : bheight;
    // Adjust the Source ptr to start at the origin of the block being updated
    src_ptr = input_ptr->y_buffer + (((src_origin_y)*stride) + (src_origin_x));

    //Initialise the Luma Intra Reference Array to the mid range value 128 (for CUs at the picture boundaries)
    EB_MEMSET(above_ref, 127, block_width_neigh + 1);
    EB_MEMSET(left_ref, 129, block_height_neigh + 1);

    // Get the upper left sample
    if (src_origin_x != 0 && src_origin_y != 0) {
        read_ptr   = src_ptr - stride - 1;
        *above_ref = *read_ptr;
        *left_ref  = *read_ptr;
        left_ref++;
        above_ref++;
    } else {
        *above_ref = *left_ref = 128;
        left_ref++;
        above_ref++;
    }
    // Get the left-column
    count = block_width_neigh;
    if (src_origin_x != 0) {
        read_ptr = src_ptr - 1;
        if (src_origin_y == 0) {
            *(left_ref - 1) = *read_ptr;
        }
        count = ((src_origin_y + count) > height) ? count - ((src_origin_y + count) - height) : count;
        for (idx = 0; idx < count; ++idx) {
            *left_ref = *read_ptr;
            read_ptr += stride;
            left_ref++;
        }
        left_ref += (block_width_neigh - count);
        if (use_top_righ_bottom_left) {
            // pading unknown left bottom pixels with value at(-1, -15)
            for (idx = 0; idx < bheight; idx++) {
                *(left_ref - bheight + idx) = *(left_ref - bheight - 1);
            }
        }
    } else if (src_origin_y != 0) {
        count = ((src_origin_y + count) > height) ? count - ((src_origin_y + count) - height) : count;
        EB_MEMSET(left_ref - 1, *(src_ptr - stride), count + 1);
        *(above_ref - 1) = *(src_ptr - stride);
    } else {
        left_ref += count;
    }

    // Get the top-row
    count = block_width_neigh;
    if (src_origin_y != 0) {
        if (update_top_neighbor) {
            read_ptr = src_ptr - stride;
            count    = ((src_origin_x + count) > width) ? count - ((src_origin_x + count) - width) : count;
            svt_memcpy(above_ref, read_ptr, count);
        }
        // pading unknown top right pixels with value at(15, -1)
        if (use_top_righ_bottom_left) {
            if (src_origin_x != 0) {
                for (idx = 0; idx < bwidth; idx++) {
                    *(above_ref + bwidth + idx) = *(above_ref + bwidth - 1);
                }
            }
        }
    } else if (src_origin_x != 0) {
        count = ((src_origin_x + count) > width) ? count - ((src_origin_x + count) - width) : count;
        EB_MEMSET(above_ref - 1, *(left_ref - count), count + 1);
    }

    return return_error;
}

EbErrorType svt_aom_update_neighbor_samples_array_open_loop_mb_recon(uint8_t use_top_righ_bottom_left,
                                                                     uint8_t update_top_neighbor, uint8_t* above_ref,
                                                                     uint8_t* left_ref, uint8_t* recon_ptr,
                                                                     uint32_t stride, uint32_t src_origin_x,
                                                                     uint32_t src_origin_y, uint8_t bwidth,
                                                                     uint8_t bheight, uint32_t width, uint32_t height) {
    EbErrorType return_error = EB_ErrorNone;

    uint32_t idx;
    uint8_t* src_ptr;
    uint8_t* read_ptr;
    uint32_t count;
    uint32_t block_width_neigh  = use_top_righ_bottom_left ? bwidth << 1 : bwidth;
    uint32_t block_height_neigh = use_top_righ_bottom_left ? bheight << 1 : bheight;
    // Adjust the Source ptr to start at the origin of the block being updated
    src_ptr = recon_ptr + (src_origin_y * stride + src_origin_x);

    //Initialise the Luma Intra Reference Array to the mid range value 128 (for CUs at the picture boundaries)
    EB_MEMSET(above_ref, 127, block_width_neigh + 1);
    EB_MEMSET(left_ref, 129, block_height_neigh + 1);
    // Get the upper left sample
    if (src_origin_x != 0 && src_origin_y != 0) {
        read_ptr   = src_ptr - stride - 1;
        *above_ref = *read_ptr;
        *left_ref  = *read_ptr;
        left_ref++;
        above_ref++;
    } else {
        *above_ref = *left_ref = 128;
        left_ref++;
        above_ref++;
    }
    // Get the left-column
    count = block_width_neigh;
    if (src_origin_x != 0) {
        read_ptr = src_ptr - 1;
        if (src_origin_y == 0) {
            *(left_ref - 1) = *read_ptr;
        }
        count = ((src_origin_y + count) > height) ? count - ((src_origin_y + count) - height) : count;
        for (idx = 0; idx < count; ++idx) {
            *left_ref = *read_ptr;
            read_ptr += stride;
            left_ref++;
        }
        left_ref += (block_width_neigh - count);
        // pading unknown left bottom pixels with value at(-1, -15)
        if (use_top_righ_bottom_left) {
            for (idx = 0; idx < bheight; idx++) {
                *(left_ref - bheight + idx) = *(left_ref - bheight - 1);
            }
        }
    } else if (src_origin_y != 0) {
        count = ((src_origin_y + count) > height) ? count - ((src_origin_y + count) - height) : count;
        EB_MEMSET(left_ref - 1, *(src_ptr - stride), count + 1);
        *(above_ref - 1) = *(src_ptr - stride);
    } else {
        left_ref += count;
    }

    // Get the top-row
    count = block_width_neigh;
    if (src_origin_y != 0) {
        if (update_top_neighbor) {
            read_ptr = src_ptr - stride;
            count    = ((src_origin_x + count) > width) ? count - ((src_origin_x + count) - width) : count;
            svt_memcpy(above_ref, read_ptr, count);
        }
        // pading unknown top right pixels with value at(15, -1)
        if (use_top_righ_bottom_left) {
            if (src_origin_x != 0) {
                for (idx = 0; idx < bwidth; idx++) {
                    *(above_ref + bwidth + idx) = *(above_ref + bwidth - 1);
                }
            }
        }
    } else if (src_origin_x != 0) {
        count = ((src_origin_x + count) > width) ? count - ((src_origin_x + count) - width) : count;
        EB_MEMSET(above_ref - 1, *(left_ref - count), count + 1);
    }

    return return_error;
}

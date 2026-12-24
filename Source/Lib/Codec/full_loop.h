/*
* Copyright(c) 2019 Intel Corporation
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/

#ifndef EbFullLoop_h
#define EbFullLoop_h

#include "md_process.h"
#include "common_utils.h"
#include "inv_transforms.h"
#include "transforms.h"
#include "definitions.h"

#ifdef __cplusplus
extern "C" {
#endif

bool         svt_use_qmpsnr(PictureControlSet* pcs, ModeDecisionContext* ctx, int plane, bool tx_search);
const QmVal* svt_get_qmpsnr_matrix(PictureControlSet* pcs, ModeDecisionContext* ctx, TxSize tx_size, TxType tx_type,
                                   int plane, bool tx_search);

// Ordinary intra candidates in PD1 never compare the reconstruction with a forced skip
static INLINE bool svt_aom_skip_intra_pred_dist(PdPass pd_pass, const ModeDecisionCandidate* cand) {
    return pd_pass == PD_PASS_1 && is_intra_mode(cand->block_mi.mode) && !cand->block_mi.use_intrabc;
}

// Partial transforms discard residual energy which spatial SSE measures
// QM-PSNR needs the full coefficient region, including when the quantized EOB is zero
static INLINE TxCoeffShape svt_get_qmpsnr_coeff_shape(PictureControlSet* pcs, ModeDecisionContext* ctx, int plane,
                                                      TxCoeffShape shape, bool tx_search) {
    return svt_use_qmpsnr(pcs, ctx, plane, tx_search) ? DEFAULT_SHAPE : shape;
}

void    svt_aom_full_loop_chroma_light_pd1(PictureControlSet* pcs, ModeDecisionContext* ctx,
                                           ModeDecisionCandidateBuffer* cand_bf, EbPictureBufferDesc* input_pic,
                                           uint32_t input_cb_origin_in_index, uint32_t blk_chroma_origin_index,
                                           COMPONENT_TYPE component_type, uint32_t chroma_qindex,
                                           uint64_t cb_full_distortion[DIST_CALC_TOTAL],
                                           uint64_t cr_full_distortion[DIST_CALC_TOTAL], uint64_t* cb_coeff_bits,
                                           uint64_t* cr_coeff_bits);
void    svt_aom_full_loop_uv(PictureControlSet* pcs, ModeDecisionContext* ctx, ModeDecisionCandidateBuffer* cand_bf,
                             EbPictureBufferDesc* input_pic, COMPONENT_TYPE component_type, uint32_t chroma_qindex,
                             uint64_t cb_full_distortion[DIST_TOTAL][DIST_CALC_TOTAL],
                             uint64_t cr_full_distortion[DIST_TOTAL][DIST_CALC_TOTAL], uint64_t* cb_coeff_bits,
                             uint64_t* cr_coeff_bits, bool is_full_loop);
void    svt_aom_inv_transform_recon_wrapper(PictureControlSet* pcs, ModeDecisionContext* ctx, uint8_t* pred_buffer,
                                            uint32_t pred_offset, uint32_t pred_stride, uint8_t* rec_buffer,
                                            uint32_t rec_offset, uint32_t rec_stride, int32_t* rec_coeff_buffer,
                                            uint32_t coeff_offset, bool hbd, TxSize txsize, TxType transform_type,
                                            PlaneType component_type, uint32_t eob);
uint8_t svt_aom_do_md_recon(PictureParentControlSet* pcs, ModeDecisionContext* ctx);
// svt_aom_get_txb_ctx() of a block-level transform, cached while md_encode_block evaluates the block
void svt_aom_get_block_txb_ctx(PictureControlSet* pcs, ModeDecisionContext* ctx, int32_t plane, NeighborArrayUnit* na,
                               uint32_t x, uint32_t y, BlockSize plane_bsize, TxSize tx_size, int16_t* txb_skip_ctx,
                               int16_t* dc_sign_ctx);

void svt_aom_get_quantizer(const Quants* quants, const Dequants* deq, int plane, int dc_index, int ac_index,
                           int16_t params[7][8], MacroblockPlane* result);

extern const int av1_get_tx_scale_tab[TX_SIZES_ALL];

static INLINE void svt_aom_scale_ssim_distortion(uint64_t* distortion, bool residual_only, bool reuse_pred) {
    distortion[DIST_CALC_RESIDUAL] <<= 4;
    if (residual_only) {
        distortion[DIST_CALC_PREDICTION] = 0;
    } else if (reuse_pred) {
        distortion[DIST_CALC_PREDICTION] = distortion[DIST_CALC_RESIDUAL];
    } else {
        distortion[DIST_CALC_PREDICTION] <<= 4;
    }
}

// Restore discarded transform energy before scaling and add spatial psy distortion afterwards
static INLINE void svt_aom_scale_coeff_distortion(uint64_t* distortion, TxSize tx_size, uint64_t three_quad_energy,
                                                  const uint64_t* psy_dist, bool residual_only) {
    const int shift                = (MAX_TX_SCALE - av1_get_tx_scale_tab[tx_size]) * 2;
    distortion[DIST_CALC_RESIDUAL] = RIGHT_SIGNED_SHIFT(distortion[DIST_CALC_RESIDUAL] + three_quad_energy, shift) +
        psy_dist[DIST_CALC_RESIDUAL];
    if (!residual_only) {
        distortion[DIST_CALC_PREDICTION] = RIGHT_SIGNED_SHIFT(distortion[DIST_CALC_PREDICTION] + three_quad_energy,
                                                              shift) +
            psy_dist[DIST_CALC_PREDICTION];
    }
}

#ifdef __cplusplus
}
#endif
#endif // EbFullLoop_h

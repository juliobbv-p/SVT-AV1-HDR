/*
* Copyright(c) 2019 Intel Corporation
* Copyright (c) 2019, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/

#ifndef EbEntropyCodingProcess_h
#define EbEntropyCodingProcess_h
#include "svt_threads.h"
#include "definitions.h"

#include "sys_resource_manager.h"
#include "pic_buffer_desc.h"
#include "enc_inter_prediction.h"
#include "enc_dec_results.h"
#include "coding_unit.h"
#include "object.h"
#include "pcs.h"
#include "sequence_control_set.h"

/**************************************
 * Enc Dec Context
 **************************************/
typedef struct EntropyCodingContext {
    EbDctor dctor;
    EbFifo* enc_dec_input_fifo_ptr;
    EbFifo* entropy_coding_output_fifo_ptr; // to packetization

    int32_t     coded_area_sb;
    int32_t     coded_area_sb_uv;
    TOKENEXTRA* tok;
    MbModeInfo* mbmi;
    /*!
     * cdef_transmitted[i] is true if CDEF strength for ith CDEF unit in the
     * current superblock has already been read from (decoder) / written to
     * (encoder) the bitstream; and false otherwise.
     * More detail:
     * 1. CDEF strength is transmitted only once per CDEF unit, in the 1st
     * non-skip coding block. So, we need this array to keep track of whether CDEF
     * strengths for the given CDEF units have been transmitted yet or not.
     * 2. Superblock size can be either 128x128 or 64x64, but CDEF unit size is
     * fixed to be 64x64. So, there may be 4 CDEF units within a superblock (if
     * superblock size is 128x128). Hence the array size is 4.
     * 3. In the current implementation, CDEF strength for this CDEF unit is
     * stored in the MB_MODE_INFO of the 1st block in this CDEF unit (inside
     * pcs->mi_grid_base).
     */
    bool cdef_transmitted[4];
    bool avif_row_coding;
    bool cdef_syntax_ready;

    /**
   * \name Default values for the two restoration filters for each plane.
   * Default values for the two restoration filters for each plane.
   * These values are used as reference values when writing the bitstream. That
   * is, we transmit the delta between the actual values in
   * pcs->rst_info[plane].unit_info[runit_idx] and these reference values.
   */
    WienerInfo  wiener_info[MAX_PLANES];
    SgrprojInfo sgrproj_info[MAX_PLANES];
    uint64_t    tot_qindex; // qindex accumulator
    uint32_t    valid_area; // valid area accumulator
    // Pre-allocated buffers for av1_write_coeffs_txb_1d (moved off stack)
    uint8_t levels_buf[TX_PAD_2D];
    DECLARE_ALIGNED(16, int8_t, coeff_contexts[MAX_TX_SQUARE]);
    // Per-coefficient level/sign cache (was a VLA cached_level[eob]/cached_sign[eob] on the
    // stack, which forced a ___chkstk_darwin probe on every call). Persistent here = no probe.
    int16_t cached_level[MAX_TX_SQUARE];
    uint8_t cached_sign[MAX_TX_SQUARE];
} EntropyCodingContext;

static INLINE bool can_pipeline_ec(const SequenceControlSet* scs) {
    return scs->lp > 1 && scs->enc_ctx->recode_loop == DISALLOW_RECODE && scs->static_config.resize_mode == RESIZE_NONE;
}

static INLINE bool svt_aom_use_avif_row_fifos(const SequenceControlSet* scs) {
    return scs->static_config.avif && can_pipeline_ec(scs);
}

// Tile syntax can be ready before the reconstructed reference. The writer waits for both.
static INLINE bool svt_aom_pipeline_ref_ec(const PictureControlSet* pcs) {
#if CONFIG_ENABLE_RESTORATION
    const PictureParentControlSet* ppcs = pcs->ppcs;
    return can_pipeline_ec(pcs->scs) && !pcs->scs->static_config.avif && ppcs->is_ref && ppcs->enable_restoration &&
        !ppcs->frm_hdr.allow_intrabc && !ppcs->frame_superres_enabled && !ppcs->superres_total_recode_loop;
#else
    (void)pcs;
    return false;
#endif
}

static INLINE bool svt_aom_avif_ec_can_overlap(const PictureParentControlSet* ppcs) {
    return !ppcs->frame_superres_enabled && !ppcs->enable_restoration && !ppcs->frm_hdr.allow_intrabc &&
        !ppcs->frm_hdr.coded_lossless;
}

static INLINE void svt_aom_post_ec_result(EbFifo* fifo, EbObjectWrapper* pcs_wrapper, uint16_t tile_index,
                                          uint16_t row_end, bool cdef_syntax_ready) {
    PictureControlSet* pcs = (PictureControlSet*)pcs_wrapper->object_ptr;
    if (svt_aom_use_avif_row_fifos(pcs->scs) || svt_aom_pipeline_ref_ec(pcs)) {
        EntropyTileInfo* tile = pcs->ec_info[tile_index];
        svt_block_on_mutex(pcs->entropy_coding_pic_mutex);
        const bool busy = tile->coded_rows < tile->ready_rows;
        if (row_end) {
            assert(row_end > tile->ready_rows);
            tile->ready_rows = row_end;
        } else {
            tile->filters_done = true;
        }
        svt_release_mutex(pcs->entropy_coding_pic_mutex);
        // The current writer picks up additional rows and filter completion
        if (busy) {
            return;
        }
    }

    EbObjectWrapper* wrapper;
    svt_get_empty_object(fifo, &wrapper);
    RestResults* result       = (RestResults*)wrapper->object_ptr;
    result->pcs_wrapper       = pcs_wrapper;
    result->tile_index        = tile_index;
    result->cdef_syntax_ready = cdef_syntax_ready;
    svt_post_full_object(wrapper);
}

/**************************************
 * Extern Function Declarations
 **************************************/
EbErrorType svt_aom_entropy_coding_context_ctor(EbThreadContext* thread_ctx, const EbEncHandle* enc_handle_ptr,
                                                int index);

void svt_aom_post_ec_tiles(EbFifo* fifo, EbObjectWrapper* pcs_wrapper, bool cdef_syntax_ready);

THREAD_FUNC_RETURN svt_aom_entropy_coding_kernel(void* input_ptr);

#endif // EbEntropyCodingProcess_h

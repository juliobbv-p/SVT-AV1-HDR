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

#ifndef EbMotionEstimationLcuResults_h
#define EbMotionEstimationLcuResults_h

#include "definitions.h"
#include "object.h"
#include "mv.h"
#ifdef __cplusplus
extern "C" {
#endif

#define MAX_PA_ME_MV 7 // Four L0 and three L1 references.
#define MAX_PA_ME_CAND 23 // Seven singles, twelve cross-list pairs and four same-list pairs.
#define SQUARE_PU_COUNT 85

// When a size is disabled, its first index is the number of larger PUs.
static INLINE int svt_aom_me_pu_count(bool enable_8x8, bool enable_16x16) {
    if (!enable_16x16) {
        return RASTER_SCAN_CU_INDEX_16x16_0;
    }
    return enable_8x8 ? SQUARE_PU_COUNT : RASTER_SCAN_CU_INDEX_8x8_0;
}

static INLINE int svt_aom_me_min_log2_size(bool enable_8x8, bool enable_16x16) {
    return enable_8x8 ? 3 : enable_16x16 ? 4 : 5;
}

// ME stores square PUs by size, then in raster order within each 64x64 block.
static INLINE int svt_aom_me_pu_index(unsigned x, unsigned y, int log2_size) {
    static const uint8_t first[] = {
        RASTER_SCAN_CU_INDEX_8x8_0,
        RASTER_SCAN_CU_INDEX_16x16_0,
        RASTER_SCAN_CU_INDEX_32x32_0,
        RASTER_SCAN_CU_INDEX_64x64,
    };
    assert(log2_size >= 3 && log2_size <= 6);
    const int col = (x & 63) >> log2_size;
    const int row = (y & 63) >> log2_size;
    return first[log2_size - 3] + row * (64 >> log2_size) + col;
}

typedef struct MeCandidate {
    uint8_t direction : 2;
    uint8_t ref_idx_l0 : 2; // allows for up to 4 references
    uint8_t ref_idx_l1 : 2;
    uint8_t ref0_list : 1;
    uint8_t ref1_list : 1;
} MeCandidate;

// Bits 0..3 select L0 and bits 4..6 select L1. Without ME_ALL_PAIRS, only LAST + BWD
// is allowed. The last two lists keep that pair and just one of the two single references.
enum { ME_ALL_PAIRS = 1 << MAX_PA_ME_MV, ME_LAST_AND_PAIR = 2 * ME_ALL_PAIRS, ME_BWD_AND_PAIR, ME_LIST_COUNT };

typedef struct MeCandidateList {
    uint8_t          ref_mask;
    uint8_t          single_ref_mask;
    uint8_t          count;
    uint8_t          single_count;
    MeCandidate      candidates[MAX_PA_ME_CAND];
    MvReferenceFrame types[MAX_PA_ME_CAND];
} MeCandidateList;

extern MeCandidateList svt_aom_me_lists[ME_LIST_COUNT];

typedef struct MeSbResults {
    uint16_t* list_index;
    Mv*       me_mv_array; // full-pel, indexed by PU then reference
} MeSbResults;

static INLINE const MeCandidateList* svt_aom_me_list(const MeSbResults sb, uint32_t pu) {
    return &svt_aom_me_lists[sb.list_index[pu]];
}

static INLINE bool svt_aom_me_has_ref(const MeSbResults sb, uint32_t pu, uint8_t list, uint8_t ref) {
    return list < 2 && ref < 4 && (svt_aom_me_list(sb, pu)->ref_mask & (1u << (4 * list + ref)));
}
#ifdef __cplusplus
}
#endif
#endif // EbMotionEstimationLcuResults_h

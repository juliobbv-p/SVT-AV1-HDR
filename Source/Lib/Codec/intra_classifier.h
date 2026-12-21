/* SPDX-License-Identifier: BSD-2-Clause */
#ifndef SVT_INTRA_CLASSIFIER_H
#define SVT_INTRA_CLASSIFIER_H

#include "definitions.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_INTRA_CLASSIFIER_CANDIDATES 32

static INLINE int svt_aom_intra_hog_bin(int dx, int dy) {
    const int ax = dx < 0 ? -dx : dx, ay = dy < 0 ? -dy : dy;
    int       bin;
    if (ay * 5 <= ax) {
        bin = 0;
    } else if (ax * 5 <= ay) {
        bin = 4;
    } else if (ay * 3 <= ax * 2) {
        bin = 1;
    } else if (ax * 3 <= ay * 2) {
        bin = 3;
    } else {
        bin = 2;
    }
    return ((dx < 0) != (dy < 0)) ? (8 - bin) & 7 : bin;
}

// Structure tensor of the sampled eight-bit gradients
typedef struct IntraGradients {
    int32_t xx, xy, yy;
} IntraGradients;

typedef enum IntraClassifierMode {
    INTRA_CLASSIFIER_HOG,
    INTRA_CLASSIFIER_SOBEL,
    INTRA_CLASSIFIER_HOG_REFINE, // Refine angle deltas for the best two base directions
    INTRA_CLASSIFIER_PD0 // Probe seven non-filtered modes using source samples
} IntraClassifierMode;

typedef struct IntraModeCandidate {
    uint32_t        cost;
    PredictionMode  mode;
    int8_t          angle_delta;
    FilterIntraMode filter_intra_mode;
} IntraModeCandidate;

// Luma syntax costs in AV1 Q9 fractional bits
typedef struct IntraModeCosts {
    const int32_t* mode;
    const int32_t (*angle_delta)[2 * MAX_ANGLE_DELTA + 1];
    uint32_t common;
    uint32_t filter[FILTER_INTRA_MODES];
} IntraModeCosts;

struct PictureControlSet;
struct ModeDecisionContext;

// Return a ranked shortlist including DC and Smooth, or zero to use the preset search
// The PD0 probe returns at most one candidate
int svt_aom_classify_intra_modes(const struct PictureControlSet* pcs, const struct ModeDecisionContext* ctx,
                                 bool filter_allowed, IntraClassifierMode classifier_mode,
                                 IntraModeCandidate* candidates);

#ifdef __cplusplus
}
#endif
#endif

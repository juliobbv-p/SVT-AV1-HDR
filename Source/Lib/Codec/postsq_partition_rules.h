/* SPDX-License-Identifier: BSD-2-Clause */
#ifndef SVT_POSTSQ_PARTITION_RULES_H
#define SVT_POSTSQ_PARTITION_RULES_H

#include "definitions.h"
#include "sobel_partition.h"

typedef struct PostSqFeatures {
    int  size, shape, qstep;
    int  global, local, peaks, concentration, energy_q8;
    int  quadrant_coherence, energy_imbalance, quiet_fraction, axis;
    int  proxy_gain_q10, sq_rate_q8, nz_fraction_q8;
    int  local_global_gap, shape_axis;
    bool sq_angular;
} PostSqFeatures;

// Keep a proposed rectangle when the original completed-square score was at least 164
static INLINE bool postsq_nsq(const PostSqFeatures* f) {
    if (f->shape_axis <= 166) {
        if (f->quiet_fraction <= 0) {
            if (f->proxy_gain_q10 <= 257 || f->peaks <= 171) {
                return false;
            }
            if (!f->sq_angular) {
                return f->proxy_gain_q10 > 400 && f->quadrant_coherence > 219;
            }
            return f->shape > SOBEL_V4 && f->local > 240;
        }
        if (f->shape <= SOBEL_V4) {
            return f->shape_axis > 0 && f->size <= 8 && f->concentration > 315 && f->qstep > 97;
        }
        if (f->nz_fraction_q8 <= 52) {
            if (f->quadrant_coherence <= 211) {
                return f->size <= 16 && f->quadrant_coherence > 132;
            }
            return f->energy_q8 <= 91 || f->size <= 16;
        }
        return f->quadrant_coherence > 226 && f->energy_q8 <= 696 && f->size <= 16;
    }
    if (f->quiet_fraction <= 64) {
        if (f->concentration <= 345) {
            if (!f->sq_angular) {
                return f->quadrant_coherence > 226 && (f->local_global_gap > 15 || f->quadrant_coherence > 238);
            }
            return f->global > 220 && f->local_global_gap > 2 && f->local > 240;
        }
        return f->size <= 16 && (f->concentration > 891 || (!f->sq_angular && f->axis <= -236));
    }
    if (f->size <= 16) {
        if (f->concentration <= 701) {
            if (f->energy_q8 <= 1384) {
                return f->concentration > 460 || !f->sq_angular;
            }
            return f->local_global_gap <= 2 && !f->sq_angular;
        }
        return f->energy_q8 <= 1384 || f->local > 249;
    }
    if (f->shape_axis <= 245) {
        return f->sq_rate_q8 <= 94 && f->axis <= -221 && f->energy_q8 <= 65;
    }
    return f->shape <= SOBEL_V4 && (f->shape > SOBEL_V2 || f->local_global_gap <= 0);
}

static INLINE bool postsq_nsq_unsplit(const PostSqFeatures* f) {
    if (f->concentration <= 292) {
        return false;
    }
    if (f->concentration <= 431) {
        if (f->proxy_gain_q10 <= 165) {
            if (f->shape_axis <= 102) {
                return f->shape > SOBEL_V4 && f->quadrant_coherence > 124 && f->shape_axis > -136;
            }
            if (f->local_global_gap <= 2) {
                return !f->sq_angular && f->local > 198;
            }
            return f->quadrant_coherence > 242 || f->local > 157;
        }
        if (f->shape <= SOBEL_V4) {
            if (f->shape_axis <= 35) {
                return false;
            }
            if (f->global <= 230) {
                return f->concentration > 345;
            }
            return f->local_global_gap > 1;
        }
        if (f->local_global_gap <= 4) {
            return f->axis > -203;
        }
        return f->quadrant_coherence > 171 || f->peaks > 124;
    }
    if (f->shape <= SOBEL_H4) {
        if (f->shape_axis <= 88) {
            if (f->proxy_gain_q10 <= 165) {
                return f->energy_imbalance > 877 && f->concentration > 701 && f->quadrant_coherence > 195;
            }
            if (f->proxy_gain_q10 > 459) {
                return true;
            }
            if (f->quadrant_coherence <= 195) {
                return f->shape > SOBEL_V2;
            }
            return f->local_global_gap > 9;
        }
        if (f->concentration <= 701) {
            return f->local_global_gap > 0 || f->nz_fraction_q8 > 24;
        }
        return f->quadrant_coherence > 171 || f->shape > SOBEL_V2 || f->size <= 16;
    }
    if (f->concentration <= 701) {
        if (f->local_global_gap <= 2) {
            if (f->energy_imbalance <= 500) {
                return f->local_global_gap > 0 && f->shape > SOBEL_V4;
            }
            return f->sq_rate_q8 > 94;
        }
        return f->proxy_gain_q10 > 207 || f->shape > SOBEL_V4 || f->axis > 113;
    }
    return f->local_global_gap > 4 || f->concentration > 891 || f->sq_rate_q8 > 58;
}

#endif // SVT_POSTSQ_PARTITION_RULES_H

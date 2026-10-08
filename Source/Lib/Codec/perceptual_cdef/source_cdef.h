/* Shared direct-model state and scalar source reductions */
#ifndef SVT_SOURCE_CDEF_H
#define SVT_SOURCE_CDEF_H

#include "definitions.h"

typedef struct SourceCdefPalette {
    int      count;
    int16_t  center[8][4];
    uint64_t error;
} SourceCdefPalette;

typedef struct SourceCdefRegion {
    unsigned fine, coarse, cells, quiet, weak, peak;
    uint32_t samples, y_sum, weak_gradients, distance1, distance4;
} SourceCdefRegion;

enum { SOURCE_CDEF_MAX_LEAVES = 256 };

/* Prepared once per frame, immutable while coding workers run */
typedef struct SourceCdefContext {
    float   global[10];
    uint8_t palette_index[SOURCE_CDEF_MAX_LEAVES];
} SourceCdefContext;

static INLINE int source_cdef_clip(int value, int low, int high) {
    return value < low ? low : value > high ? high : value;
}

/* Joint squared distance in Q4 strength space. Secondary components carry
 * four times their plane's primary weight; luma carries four times chroma. */
static INLINE uint32_t source_cdef_distance_scalar(const int16_t* a, const int16_t* b) {
    const unsigned weights[4] = {4, 16, 1, 4};
    uint32_t       total      = 0;
    for (int d = 0; d < 4; ++d) {
        const int delta = a[d] - b[d];
        total += weights[d] * delta * delta;
    }
    return total;
}

/* Shared by palette fitting and block index prediction; first center wins ties */
static INLINE int source_cdef_nearest(const int16_t value[4], const SourceCdefPalette* fit, uint32_t* distance) {
    int      best  = 0;
    uint32_t error = UINT32_MAX;
    for (int i = 0; i < fit->count; ++i) {
        const uint32_t trial = source_cdef_distance_scalar(value, fit->center[i]);
        if (trial < error) {
            error = trial;
            best  = i;
        }
    }
    if (distance) {
        *distance = error;
    }
    return best;
}

struct CdefParams;
struct PictureParentControlSet;
struct PictureControlSet;
#ifdef __cplusplus
extern "C" {
#endif
const double*    svt_aom_source_cdef_pa_variance(const struct PictureParentControlSet*, int, int);
SourceCdefRegion svt_aom_source_cdef_collect_region(const struct PictureParentControlSet*, int, int, int, int);
int svt_aom_source_cdef_model_index(const struct PictureParentControlSet*, const SourceCdefContext*, int, int, int,
                                    int);
SourceCdefPalette svt_aom_source_cdef_fit_palette(const int16_t samples[64][4], int, int, int, struct CdefParams*,
                                                  double);
void              svt_aom_source_cdef_frame_init(struct PictureControlSet*);
void              svt_aom_source_cdef_sb(struct PictureControlSet*, int, int);
#ifdef __cplusplus
}
#endif
#endif

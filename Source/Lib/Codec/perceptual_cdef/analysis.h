#ifndef SVT_SOURCE_CDEF_ANALYSIS_H
#define SVT_SOURCE_CDEF_ANALYSIS_H
#include <stdint.h>
#include "source_cdef.h"

/* Integer energies and directional sums shared by scalar and SIMD probes */
typedef struct SourceCdefCell {
    int64_t energy, high, peak, xx, yy, xy;
    double  direction, fine[2], periodic[2][2];
} SourceCdefCell;

typedef enum SourceCdefSignalField {
    SOURCE_CDEF_AC,
    SOURCE_CDEF_HIGH_VARIANCE,
    SOURCE_CDEF_HIGH_FRACTION,
    SOURCE_CDEF_PEAK_FRACTION,
    SOURCE_CDEF_QUIET_PATCH,
    SOURCE_CDEF_FLAT_TWO,
    SOURCE_CDEF_LOCAL_HOG,
    SOURCE_CDEF_GLOBAL_HOG,
    SOURCE_CDEF_EXPOSED,
    SOURCE_CDEF_PERIODIC,
    SOURCE_CDEF_BROAD,
    SOURCE_CDEF_GRADIENT,
    SOURCE_CDEF_QUIET_GRADIENT,
    SOURCE_CDEF_WEAK_CURVATURE,
    SOURCE_CDEF_UV_VARIANCE,
    SOURCE_CDEF_COHERENCE,
    SOURCE_CDEF_CORRELATION,
    SOURCE_CDEF_CURVATURE,
    SOURCE_CDEF_UV_COHERENCE,
    SOURCE_CDEF_UV_CURVATURE,
    SOURCE_CDEF_UV_AGREEMENT,
    SOURCE_CDEF_UV_ENERGY,
    SOURCE_CDEF_ACTIVE_PATCH,
    SOURCE_CDEF_UV_SIGNED_AGREEMENT,
    SOURCE_CDEF_SIGNAL_FIELDS
} SourceCdefSignalField;

typedef enum SourceCdefProbeField {
    SOURCE_CDEF_PROBE_VARIANCE,
    SOURCE_CDEF_PROBE_HIGH_VARIANCE,
    SOURCE_CDEF_PROBE_HIGH_FRACTION,
    SOURCE_CDEF_PROBE_COHERENCE,
    SOURCE_CDEF_PROBE_PEAK,
    SOURCE_CDEF_PROBE_PERIODICITY,
    SOURCE_CDEF_PROBE_ZERO_DIFFERENCES,
    SOURCE_CDEF_PROBE_WEAK_DIFFERENCES,
    SOURCE_CDEF_PROBE_SIGN_CONSISTENCY,
    SOURCE_CDEF_PROBE_REVERSALS,
    SOURCE_CDEF_PROBE_WEAK_CONTINUITY,
    SOURCE_CDEF_PROBE_PLANE,
    SOURCE_CDEF_PROBE_FIELDS
} SourceCdefProbeField;

#ifdef __cplusplus
extern "C" {
#endif

void svt_aom_source_cdef_sample_windows(const uint8_t*, int, int, int, int, int, uint8_t*, int);

/* Four 8x8 source windows per plane; share spectra between both signatures */
void svt_aom_source_cdef_probe_signatures(const uint8_t y[4][64], const uint8_t uv[4][128],
                                          double signals[SOURCE_CDEF_SIGNAL_FIELDS],
                                          double probes[4][SOURCE_CDEF_PROBE_FIELDS]);

#ifdef __cplusplus
}
#endif
#endif

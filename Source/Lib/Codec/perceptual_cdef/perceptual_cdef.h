#ifndef SVT_PERCEPTUAL_CDEF_H
#define SVT_PERCEPTUAL_CDEF_H

#include "definitions.h"

enum { ALT_CDEF_SOURCE_ONLY = 4 };

static INLINE bool svt_aom_use_source_cdef(const EbSvtAv1EncConfiguration* config) {
    return config->alt_cdef == ALT_CDEF_SOURCE_ONLY && config->cdef_level != 0 && !config->lossless;
}

// Reserve search scratch if any frame can use searched CDEF
static INLINE bool svt_aom_cdef_search_possible(const EbSvtAv1EncConfiguration* config) {
    return config->cdef_level != 0 && !svt_aom_use_source_cdef(config);
}

#endif // SVT_PERCEPTUAL_CDEF_H

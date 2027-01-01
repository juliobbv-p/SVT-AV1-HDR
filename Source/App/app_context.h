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

#ifndef EbAppContext_h
#define EbAppContext_h

#include "EbSvtAv1Enc.h"
#include "app_config.h"

// The reader expects one contiguous buffer for all three planes.
typedef struct FrameLayout {
    uint32_t chroma_width;
    size_t   luma_size;
    size_t   chroma_size;
    size_t   size;
} FrameLayout;

static inline FrameLayout frame_layout(const EbConfig* cfg) {
    const EbColorFormat format        = cfg->config.encoder_color_format;
    const unsigned      sx            = format == EB_YUV444 ? 0 : 1;
    const unsigned      sy            = format == EB_YUV444 || format == EB_YUV422 ? 0 : 1;
    const size_t        bytes         = cfg->config.encoder_bit_depth > 8 ? 2 : 1;
    const uint32_t      chroma_height = (cfg->input_padded_height + sy) >> sy;
    FrameLayout         f;
    f.chroma_width = (cfg->input_padded_width + sx) >> sx;
    f.luma_size    = bytes * cfg->input_padded_width * cfg->input_padded_height;
    f.chroma_size  = bytes * f.chroma_width * chroma_height;
    f.size         = f.luma_size + 2 * f.chroma_size;
    return f;
}

/********************************
 * External Function
 ********************************/
bool        read_frame(EbConfig* cfg, uint8_t* data, size_t size);
EbErrorType init_encoder(EbConfig* app_cfg);
EbErrorType de_init_encoder(EbConfig* app_cfg);

#endif // EbAppContext_h

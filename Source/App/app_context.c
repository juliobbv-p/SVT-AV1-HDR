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

/***************************************
 * Includes
 ***************************************/

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#include "EbSvtAv1.h"
#include "app_context.h"
#include "app_config.h"
#include "app_input_y4m.h"
#if DEBUG_ROI
#include <inttypes.h>
#endif

/*************************************
**************************************
*** Helper functions Input / Output **
**************************************
**************************************/

static EbErrorType allocate_input_buffers(EbConfig* app_cfg) {
    EbBufferHeaderType* header = calloc(1, sizeof(*header));
    if (!header) {
        return EB_ErrorInsufficientResources;
    }
    EbSvtIOFormat* input = calloc(1, sizeof(*input));
    const size_t   size  = frame_layout(app_cfg).size;
    if (!input || !size || size > UINT32_MAX) {
        free(input);
        free(header);
        return EB_ErrorInsufficientResources;
    }
    if (app_cfg->buffered_input == -1 && !app_cfg->mmap.enable) {
        input->luma = malloc(size);
        if (!input->luma) {
            free(input);
            free(header);
            return EB_ErrorInsufficientResources;
        }
    }
    header->size               = sizeof(*header);
    header->p_buffer           = (uint8_t*)input;
    header->n_alloc_len        = (uint32_t)size;
    header->pic_type           = EB_AV1_INVALID_PICTURE;
    app_cfg->input_buffer_pool = header;
    return EB_ErrorNone;
}

static EbErrorType allocate_output_recon_buffers(EbConfig* app_cfg) {
    const size_t frame_size = frame_layout(app_cfg).size;

    // Recon Port
    app_cfg->recon_buffer = malloc(sizeof(*app_cfg->recon_buffer));
    if (app_cfg->recon_buffer == NULL) {
        return EB_ErrorInsufficientResources;
    }

    // Initialize Header
    app_cfg->recon_buffer->size     = sizeof(*app_cfg->recon_buffer);
    app_cfg->recon_buffer->p_buffer = NULL;

    if (app_cfg->config.recon_enabled) {
        app_cfg->recon_buffer->p_buffer = (uint8_t*)malloc(frame_size * sizeof(*app_cfg->recon_buffer->p_buffer));
        if (app_cfg->recon_buffer->p_buffer == NULL) {
            free(app_cfg->recon_buffer);
            app_cfg->recon_buffer = NULL;
            return EB_ErrorInsufficientResources;
        }
    }

    app_cfg->recon_buffer->n_alloc_len   = (uint32_t)frame_size;
    app_cfg->recon_buffer->p_app_private = NULL;
    app_cfg->recon_buffer->metadata      = NULL;

    return EB_ErrorNone;
}

// Preserve the Y4M probe on a raw pipe. Only regular files can rewind for another pass.
bool read_frame(EbConfig* cfg, uint8_t* data, size_t size) {
    FILE* input = cfg->input_file;
    if (cfg->y4m_input) {
        read_y4m_frame_delimiter(input, cfg->error_log_file);
    }
    const size_t prefix = cfg->input_probe_size;
    if (prefix) {
        if (prefix > size) {
            return false;
        }
        memcpy(data, cfg->y4m_buf, prefix);
        cfg->input_probe_size = 0;
    }
    if (fread(data + prefix, 1, size - prefix, input) == size - prefix) {
        return true;
    }
    if (cfg->input_file_is_fifo || ferror(input) || fseek(input, 0, SEEK_SET)) {
        return false;
    }
    if (cfg->y4m_input) {
        read_and_skip_y4m_header(input);
        read_y4m_frame_delimiter(input, cfg->error_log_file);
    }
    return fread(data, 1, size, input) == size;
}

static EbErrorType preload_frames_info_ram(EbConfig* app_cfg) {
    const size_t size        = frame_layout(app_cfg).size;
    app_cfg->sequence_buffer = calloc(app_cfg->buffered_input, sizeof(uint8_t*));
    if (!app_cfg->sequence_buffer) {
        return EB_ErrorInsufficientResources;
    }
    for (int32_t i = 0; i < app_cfg->buffered_input; ++i) {
        app_cfg->sequence_buffer[i] = malloc(size);
        if (!app_cfg->sequence_buffer[i]) {
            return EB_ErrorInsufficientResources;
        }
        if (!read_frame(app_cfg, app_cfg->sequence_buffer[i], size)) {
            return EB_Corrupt_Frame;
        }
    }
    return EB_ErrorNone;
}

static int16_t roi_map_weighted_median(const size_t histogram[511], int low, int high, size_t rank) {
    size_t cumulative = 0;
    for (int qp_offset = low; qp_offset <= high; ++qp_offset) {
        cumulative += histogram[qp_offset + 255];
        if (cumulative >= rank) {
            return (int16_t)qp_offset;
        }
    }
    return (int16_t)high;
}

static EbErrorType parse_roi_map_file(EbConfig* app_cfg) {
    enum { MAX_SEGMENTS = 8 };

    FILE* file = app_cfg->roi_map_file;
    if (file == NULL) {
        return EB_ErrorBadParameter;
    }
    const int block_size = app_cfg->config.roi_map_block_size;
    if (block_size != 16 && block_size != 64) {
        fprintf(stderr, "Error: ROI map block size must be 16 or 64\n");
        return EB_ErrorBadParameter;
    }

    // ROI map file format:
    // One ROI event per line. The event is in below format
    // <pic_num> <qp_offset> <qp_offset> ... <qp_offset>\n
    // qp_offset range -255 ~ 255
    EbErrorType      ret         = EB_ErrorNone;
    SvtAv1RoiMap*    roi_map     = calloc(1, sizeof(*app_cfg->roi_map));
    SvtAv1RoiMapEvt* last_evt    = NULL;
    const size_t     map_columns = (app_cfg->config.source_width + block_size - 1) / block_size;
    const size_t     map_rows    = (app_cfg->config.source_height + block_size - 1) / block_size;
    const size_t     map_num     = map_columns * map_rows;
    // Multiplied by 5 because each qp_offset value requires at most 4 chars plus a space.
    // Multiplied by 2 to make some extra space.
    const size_t buf_size = map_num * 5 * 2;
    char*        buf      = malloc(buf_size);
    int16_t*     qp_map   = malloc(sizeof(*qp_map) * map_num);
    if (!roi_map || !buf || !qp_map) {
        ret = EB_ErrorInsufficientResources;
        goto fail;
    }
    roi_map->evt_num  = 0;
    roi_map->evt_list = NULL;
    roi_map->cur_evt  = NULL;
    roi_map->buf      = buf;
    roi_map->qp_map   = qp_map;
    app_cfg->roi_map  = roi_map;

    while (fgets(buf, (int)buf_size, file)) {
        if (strlen(buf) == buf_size - 1) {
            fprintf(stderr, "Warning - May exceed the line length limitation of ROI map file\n");
        }
        if (buf[0] != '\n') {
            char*    p              = buf;
            char*    end            = p;
            uint64_t picture_number = strtoull(p, &end, 10);
            if (end == p) {
                // no new value parsed
                break;
            }
            if (picture_number == ULLONG_MAX) {
                ret = EB_ErrorBadParameter;
                break;
            }

            // allocate a new ROI event
            SvtAv1RoiMapEvt* evt = calloc(1, sizeof(*evt));
            if (!evt) {
                ret = EB_ErrorInsufficientResources;
                goto fail;
            }
            evt->b64_seg_map = malloc(map_num);
            if (!evt->b64_seg_map) {
                free(evt);
                ret = EB_ErrorInsufficientResources;
                goto fail;
            }
            if (roi_map->evt_list != NULL) {
                last_evt->next = evt;
            } else {
                roi_map->evt_list = evt;
            }
            last_evt = evt;

            evt->start_picture_number = picture_number;
            evt->max_seg_id           = -1;

            // Parse all offsets first; maps with more than eight distinct
            // values are reduced to weighted-quantile representatives below.
            size_t i;
            for (i = 0; i < map_num; ++i) {
                p            = end;
                long int val = strtol(p, &end, 10);
                if (end == p) {
                    // no new value parsed
                    break;
                }
                if (val <= 255 && val >= -255) {
                    qp_map[i] = (int16_t)val;
                } else {
                    ret = EB_ErrorBadParameter;
                    fprintf(stderr,
                            "Error: Invalid ROI map file - Invalid qp offset %ld. The expected "
                            "range is between -255 and 255\n",
                            val);
                    break;
                }
            }
            if (i < map_num) {
                ret = EB_ErrorBadParameter;
                fprintf(stderr, "Error: Invalid ROI map file - not enough qp offset within a ROI event\n");
            }
            if (ret != EB_ErrorNone) {
                break;
            }

            size_t histogram[511] = {0};
            for (i = 0; i < map_num; ++i) {
                ++histogram[qp_map[i] + 255];
            }
            int unique_offsets = 0;
            for (int qp_offset = -255; qp_offset <= 255; ++qp_offset) {
                unique_offsets += histogram[qp_offset + 255] != 0;
            }

            int8_t  offset_group[511];
            int16_t group_qp[MAX_SEGMENTS];
            memset(offset_group, -1, sizeof(offset_group));
            const size_t target_group_size = unique_offsets <= MAX_SEGMENTS
                ? 1
                : (map_num + (size_t)MAX_SEGMENTS - 1) / (size_t)MAX_SEGMENTS;
            size_t       group_size        = 0;
            int          group_low         = -255;
            int          group_high        = -255;
            int          group_count       = 0;
            for (int qp_offset = -255; qp_offset <= 255; ++qp_offset) {
                if (histogram[qp_offset + 255] == 0) {
                    continue;
                }
                if (group_size >= target_group_size && group_count < MAX_SEGMENTS - 1) {
                    group_qp[group_count++] = roi_map_weighted_median(
                        histogram, group_low, group_high, (group_size + 1) / 2);
                    group_size = 0;
                }
                if (group_size == 0) {
                    group_low = qp_offset;
                }
                group_high                    = qp_offset;
                offset_group[qp_offset + 255] = (int8_t)group_count;
                group_size += histogram[qp_offset + 255];
            }
            if (group_size > 0) {
                group_qp[group_count++] = roi_map_weighted_median(
                    histogram, group_low, group_high, (group_size + 1) / 2);
            }
            evt->max_seg_id = (int8_t)(group_count - 1);
            for (int group = 0; group < group_count; ++group) {
                evt->seg_qp[group_count - group - 1] = group_qp[group];
            }
            if (evt->seg_qp[0] < 0) {
                fprintf(stderr, "Warning: All qp offsets are negative may result in undecodable bitstream\n");
            }

            // translate the qp offset map provided in the ROI map file to a segment id map.
            for (i = 0; i < map_num; ++i) {
                evt->b64_seg_map[i] = (uint8_t)(group_count - offset_group[qp_map[i] + 255] - 1);
            }

            ++roi_map->evt_num;
#if DEBUG_ROI
            fprintf(stdout,
                    "ROI map event %" PRIu32 ". start picture num %" PRIu64 "\n",
                    roi_map->evt_num,
                    evt->start_picture_number);
            fprintf(stdout, "qp_offset ");
            for (int i = 0; i <= evt->max_seg_id; ++i) {
                fprintf(stdout, "%d ", evt->seg_qp[i]);
            }
            fprintf(stdout, "\n");
            for (size_t row = 0; row < map_rows; ++row) {
                for (size_t column = 0; column < map_columns; ++column) {
                    fprintf(stdout, "%d ", evt->b64_seg_map[row * map_columns + column]);
                }
                fprintf(stdout, "\n");
            }
            fprintf(stdout, "\n");
#endif
        }
    }

    if (roi_map->evt_num == 0 && ret == EB_ErrorNone) {
        // empty roi map file
        ret = EB_ErrorBadParameter;
    }
    return ret;
fail:
    if (last_evt) {
        for (SvtAv1RoiMapEvt* evt = roi_map->evt_list; evt != last_evt;) {
            SvtAv1RoiMapEvt* next = evt->next;
            free(evt->b64_seg_map);
            free(evt);
            evt = next;
        }
    }
    free(qp_map);
    free(buf);
    free(roi_map);
    return ret;
}

static void deallocate_buffers(EbConfig* app_cfg) {
    // Deallocate input buffers
    if (app_cfg->input_buffer_pool) {
        if (app_cfg->buffered_input == -1 && !app_cfg->mmap.enable) {
            EbSvtIOFormat* input_ptr = (EbSvtIOFormat*)app_cfg->input_buffer_pool->p_buffer;
            if (input_ptr) {
                free(input_ptr->luma);
            }
        }
        free(app_cfg->input_buffer_pool->p_buffer);
        free(app_cfg->input_buffer_pool);
    }

    // Deallocate output recon buffers
    if (app_cfg->recon_buffer) {
        free(app_cfg->recon_buffer->p_buffer);
        free(app_cfg->recon_buffer);
    }

    // Deallocate sequence buffer
    if (app_cfg->sequence_buffer) {
        for (int i = 0; i < app_cfg->buffered_input; ++i) {
            free(app_cfg->sequence_buffer[i]);
        }
        free(app_cfg->sequence_buffer);
    }
}

/***************************************
* Functions Implementation
***************************************/

/***********************************
 * Initialize Core & Component
 ***********************************/
EbErrorType init_encoder(EbConfig* app_cfg) {
    // Initialize Port Activity Flags
    app_cfg->output_stream_port_active = APP_PortActive;

    if (app_cfg->roi_map_file != NULL) {
        // Load ROI map data from file
        app_cfg->config.enable_roi_map = true;
        EbErrorType return_error       = parse_roi_map_file(app_cfg);
        if (return_error != EB_ErrorNone) {
            return return_error;
        }
    }

    // Send over all configuration parameters
    // Set the Parameters
    EbErrorType return_error = svt_av1_enc_set_parameter(app_cfg->svt_encoder_handle, &app_cfg->config);

    if (return_error != EB_ErrorNone) {
        return return_error;
    }
    // STEP 5: Init Encoder
    return_error = svt_av1_enc_init(app_cfg->svt_encoder_handle);

    if (return_error != EB_ErrorNone) {
        return return_error;
    }

    ///************************* LIBRARY INIT [END] *********************///

    ///********************** APPLICATION INIT [START] ******************///

    // STEP 6: Allocate input buffers carrying the yuv frames in
    return_error = allocate_input_buffers(app_cfg);

    if (return_error != EB_ErrorNone) {
        return return_error;
    }
    // STEP 7: Allocate output Recon Buffer
    return_error = allocate_output_recon_buffers(app_cfg);

    if (return_error != EB_ErrorNone) {
        return return_error;
    }
    // Allocate the Sequence Buffer
    if (app_cfg->buffered_input != -1) {
        // Preload frames into the ram for a faster yuv access time
        return_error = preload_frames_info_ram(app_cfg);
    } else {
        app_cfg->sequence_buffer = 0;
    }
    ///********************** APPLICATION INIT [END] ******************////////

    return return_error;
}

/***********************************
 * Deinit Components
 ***********************************/
EbErrorType de_init_encoder(EbConfig* app_cfg) {
    EbErrorType return_error = EB_ErrorNone;

    deallocate_buffers(app_cfg);

    // Destruct the component
    svt_av1_enc_deinit_handle(app_cfg->svt_encoder_handle);

    return return_error;
}

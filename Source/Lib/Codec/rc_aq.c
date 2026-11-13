/*
* Copyright(c) 2026 Meta Platforms, Inc. and affiliates.
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/

#include "pcs.h"
#include "sequence_control_set.h"
#include "inv_transforms.h"
#include "me_context.h"
#include "utility.h"

#include "rc_process.h"
#include "resize.h"

// These functions use formulaic calculations to make playing with the
// quantizer tables easier. If necessary they can be replaced by lookup
// tables if and when things settle down in the experimental Bitstream
int32_t svt_av1_convert_qindex_to_q_fp8(int32_t qindex, EbBitDepth bit_depth) {
    // Convert the index to a real Q value (scaled down to match old Q values)
    switch (bit_depth) {
    case EB_EIGHT_BIT:
        return svt_aom_ac_quant_qtx(qindex, 0, bit_depth) << 6; // / 4.0;
    case EB_TEN_BIT:
        return svt_aom_ac_quant_qtx(qindex, 0, bit_depth) << 4; // / 16.0;
    case EB_TWELVE_BIT:
        return svt_aom_ac_quant_qtx(qindex, 0, bit_depth) << 3; // / 64.0;
    default:
        assert(0 && "bit_depth should be EB_EIGHT_BIT, EB_TEN_BIT or EB_TWELVE_BIT");
        return -1;
    }
}

int32_t svt_av1_compute_qdelta_fp(int32_t qstart_fp8, int32_t qtarget_fp8, EbBitDepth bit_depth) {
    int32_t start_index  = MAXQ;
    int32_t target_index = MAXQ;
    int32_t i;

    // Convert the average q value to an index.
    for (i = MINQ; i < MAXQ; ++i) {
        start_index = i;
        if (svt_av1_convert_qindex_to_q_fp8(i, bit_depth) >= qstart_fp8) {
            break;
        }
    }

    // Convert the q target to an index
    for (i = MINQ; i < MAXQ; ++i) {
        target_index = i;
        if (svt_av1_convert_qindex_to_q_fp8(i, bit_depth) >= qtarget_fp8) {
            break;
        }
    }

    return target_index - start_index;
}

#define VAR_BOOST_MAX_PQ_DELTAQ_RANGE 120
#define VAR_BOOST_MAX_PQ_QSTEP_RATIO_BOOST 14
#define VAR_BOOST_MAX_DELTAQ_RANGE 80
#define VAR_BOOST_MAX_QSTEP_RATIO_BOOST 8

#define SUPERBLOCK_SIZE 64
#define SUBBLOCK_SIZE 8
#define SUBBLOCKS_IN_SB_DIM (SUPERBLOCK_SIZE / SUBBLOCK_SIZE)
#define SUBBLOCKS_IN_SB (SUBBLOCKS_IN_SB_DIM * SUBBLOCKS_IN_SB_DIM)
#define SUBBLOCKS_IN_OCTILE (SUBBLOCKS_IN_SB / 8)

// Batcher's odd-even merge sort network for 64 elements: 543 compare-exchanges, the lower index receiving the
// smaller value. Sorting the 64 variances of a superblock with it gives the same ascending values as qsort()
// (values that compare equal are interchangeable) without a call through a comparator per comparison.
// clang-format off
static const uint8_t sort64_network[543][2] = {
    {0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {12, 13}, {14, 15}, {16, 17}, {18, 19},
    {20, 21}, {22, 23}, {24, 25}, {26, 27}, {28, 29}, {30, 31}, {32, 33}, {34, 35}, {36, 37}, {38, 39},
    {40, 41}, {42, 43}, {44, 45}, {46, 47}, {48, 49}, {50, 51}, {52, 53}, {54, 55}, {56, 57}, {58, 59},
    {60, 61}, {62, 63}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {8, 10}, {9, 11}, {12, 14}, {13, 15},
    {16, 18}, {17, 19}, {20, 22}, {21, 23}, {24, 26}, {25, 27}, {28, 30}, {29, 31}, {32, 34}, {33, 35},
    {36, 38}, {37, 39}, {40, 42}, {41, 43}, {44, 46}, {45, 47}, {48, 50}, {49, 51}, {52, 54}, {53, 55},
    {56, 58}, {57, 59}, {60, 62}, {61, 63}, {1, 2}, {5, 6}, {9, 10}, {13, 14}, {17, 18}, {21, 22},
    {25, 26}, {29, 30}, {33, 34}, {37, 38}, {41, 42}, {45, 46}, {49, 50}, {53, 54}, {57, 58}, {61, 62},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}, {8, 12}, {9, 13}, {10, 14}, {11, 15}, {16, 20}, {17, 21},
    {18, 22}, {19, 23}, {24, 28}, {25, 29}, {26, 30}, {27, 31}, {32, 36}, {33, 37}, {34, 38}, {35, 39},
    {40, 44}, {41, 45}, {42, 46}, {43, 47}, {48, 52}, {49, 53}, {50, 54}, {51, 55}, {56, 60}, {57, 61},
    {58, 62}, {59, 63}, {2, 4}, {3, 5}, {10, 12}, {11, 13}, {18, 20}, {19, 21}, {26, 28}, {27, 29},
    {34, 36}, {35, 37}, {42, 44}, {43, 45}, {50, 52}, {51, 53}, {58, 60}, {59, 61}, {1, 2}, {3, 4},
    {5, 6}, {9, 10}, {11, 12}, {13, 14}, {17, 18}, {19, 20}, {21, 22}, {25, 26}, {27, 28}, {29, 30},
    {33, 34}, {35, 36}, {37, 38}, {41, 42}, {43, 44}, {45, 46}, {49, 50}, {51, 52}, {53, 54}, {57, 58},
    {59, 60}, {61, 62}, {0, 8}, {1, 9}, {2, 10}, {3, 11}, {4, 12}, {5, 13}, {6, 14}, {7, 15},
    {16, 24}, {17, 25}, {18, 26}, {19, 27}, {20, 28}, {21, 29}, {22, 30}, {23, 31}, {32, 40}, {33, 41},
    {34, 42}, {35, 43}, {36, 44}, {37, 45}, {38, 46}, {39, 47}, {48, 56}, {49, 57}, {50, 58}, {51, 59},
    {52, 60}, {53, 61}, {54, 62}, {55, 63}, {4, 8}, {5, 9}, {6, 10}, {7, 11}, {20, 24}, {21, 25},
    {22, 26}, {23, 27}, {36, 40}, {37, 41}, {38, 42}, {39, 43}, {52, 56}, {53, 57}, {54, 58}, {55, 59},
    {2, 4}, {3, 5}, {6, 8}, {7, 9}, {10, 12}, {11, 13}, {18, 20}, {19, 21}, {22, 24}, {23, 25},
    {26, 28}, {27, 29}, {34, 36}, {35, 37}, {38, 40}, {39, 41}, {42, 44}, {43, 45}, {50, 52}, {51, 53},
    {54, 56}, {55, 57}, {58, 60}, {59, 61}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12},
    {13, 14}, {17, 18}, {19, 20}, {21, 22}, {23, 24}, {25, 26}, {27, 28}, {29, 30}, {33, 34}, {35, 36},
    {37, 38}, {39, 40}, {41, 42}, {43, 44}, {45, 46}, {49, 50}, {51, 52}, {53, 54}, {55, 56}, {57, 58},
    {59, 60}, {61, 62}, {0, 16}, {1, 17}, {2, 18}, {3, 19}, {4, 20}, {5, 21}, {6, 22}, {7, 23},
    {8, 24}, {9, 25}, {10, 26}, {11, 27}, {12, 28}, {13, 29}, {14, 30}, {15, 31}, {32, 48}, {33, 49},
    {34, 50}, {35, 51}, {36, 52}, {37, 53}, {38, 54}, {39, 55}, {40, 56}, {41, 57}, {42, 58}, {43, 59},
    {44, 60}, {45, 61}, {46, 62}, {47, 63}, {8, 16}, {9, 17}, {10, 18}, {11, 19}, {12, 20}, {13, 21},
    {14, 22}, {15, 23}, {40, 48}, {41, 49}, {42, 50}, {43, 51}, {44, 52}, {45, 53}, {46, 54}, {47, 55},
    {4, 8}, {5, 9}, {6, 10}, {7, 11}, {12, 16}, {13, 17}, {14, 18}, {15, 19}, {20, 24}, {21, 25},
    {22, 26}, {23, 27}, {36, 40}, {37, 41}, {38, 42}, {39, 43}, {44, 48}, {45, 49}, {46, 50}, {47, 51},
    {52, 56}, {53, 57}, {54, 58}, {55, 59}, {2, 4}, {3, 5}, {6, 8}, {7, 9}, {10, 12}, {11, 13},
    {14, 16}, {15, 17}, {18, 20}, {19, 21}, {22, 24}, {23, 25}, {26, 28}, {27, 29}, {34, 36}, {35, 37},
    {38, 40}, {39, 41}, {42, 44}, {43, 45}, {46, 48}, {47, 49}, {50, 52}, {51, 53}, {54, 56}, {55, 57},
    {58, 60}, {59, 61}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}, {13, 14}, {15, 16},
    {17, 18}, {19, 20}, {21, 22}, {23, 24}, {25, 26}, {27, 28}, {29, 30}, {33, 34}, {35, 36}, {37, 38},
    {39, 40}, {41, 42}, {43, 44}, {45, 46}, {47, 48}, {49, 50}, {51, 52}, {53, 54}, {55, 56}, {57, 58},
    {59, 60}, {61, 62}, {0, 32}, {1, 33}, {2, 34}, {3, 35}, {4, 36}, {5, 37}, {6, 38}, {7, 39},
    {8, 40}, {9, 41}, {10, 42}, {11, 43}, {12, 44}, {13, 45}, {14, 46}, {15, 47}, {16, 48}, {17, 49},
    {18, 50}, {19, 51}, {20, 52}, {21, 53}, {22, 54}, {23, 55}, {24, 56}, {25, 57}, {26, 58}, {27, 59},
    {28, 60}, {29, 61}, {30, 62}, {31, 63}, {16, 32}, {17, 33}, {18, 34}, {19, 35}, {20, 36}, {21, 37},
    {22, 38}, {23, 39}, {24, 40}, {25, 41}, {26, 42}, {27, 43}, {28, 44}, {29, 45}, {30, 46}, {31, 47},
    {8, 16}, {9, 17}, {10, 18}, {11, 19}, {12, 20}, {13, 21}, {14, 22}, {15, 23}, {24, 32}, {25, 33},
    {26, 34}, {27, 35}, {28, 36}, {29, 37}, {30, 38}, {31, 39}, {40, 48}, {41, 49}, {42, 50}, {43, 51},
    {44, 52}, {45, 53}, {46, 54}, {47, 55}, {4, 8}, {5, 9}, {6, 10}, {7, 11}, {12, 16}, {13, 17},
    {14, 18}, {15, 19}, {20, 24}, {21, 25}, {22, 26}, {23, 27}, {28, 32}, {29, 33}, {30, 34}, {31, 35},
    {36, 40}, {37, 41}, {38, 42}, {39, 43}, {44, 48}, {45, 49}, {46, 50}, {47, 51}, {52, 56}, {53, 57},
    {54, 58}, {55, 59}, {2, 4}, {3, 5}, {6, 8}, {7, 9}, {10, 12}, {11, 13}, {14, 16}, {15, 17},
    {18, 20}, {19, 21}, {22, 24}, {23, 25}, {26, 28}, {27, 29}, {30, 32}, {31, 33}, {34, 36}, {35, 37},
    {38, 40}, {39, 41}, {42, 44}, {43, 45}, {46, 48}, {47, 49}, {50, 52}, {51, 53}, {54, 56}, {55, 57},
    {58, 60}, {59, 61}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}, {13, 14}, {15, 16},
    {17, 18}, {19, 20}, {21, 22}, {23, 24}, {25, 26}, {27, 28}, {29, 30}, {31, 32}, {33, 34}, {35, 36},
    {37, 38}, {39, 40}, {41, 42}, {43, 44}, {45, 46}, {47, 48}, {49, 50}, {51, 52}, {53, 54}, {55, 56},
    {57, 58}, {59, 60}, {61, 62},
};
// clang-format on

static void sort64_doubles(double* v) {
    for (int c = 0; c < 543; c++) {
        const uint8_t i = sort64_network[c][0], j = sort64_network[c][1];
        const double  a = v[i], b = v[j];
        const bool    swap = b < a;

        v[i] = swap ? b : a;

        v[j] = swap ? a : b;
    }
}

static int av1_get_deltaq_sb_variance_boost(uint8_t base_q_idx, uint64_t mean, double* variances, uint8_t strength,
                                            EbBitDepth bit_depth, uint8_t octile, uint8_t curve) {
    // boost q_index based on empirical visual testing, strength 2
    // variance     qstep_ratio boost (@ base_q_idx 255)
    // 256          1
    // 64           1.330
    // 16           1.769
    // 4            2.354
    // 1            3.132

    // copy sb 8x8 variance values to an array for ordering
    double ordered_variances[64];
    memcpy(&ordered_variances, variances + ME_TIER_ZERO_PU_8x8_0, sizeof(double) * 64);
    sort64_doubles(ordered_variances);

    assert(octile >= 1 && octile <= 8);

    // Sample three 8x8 variance values:
    // - at the specified octile
    // - previous octile
    // - next octile
    // Make sure we use the last subblock in each octile as the
    // representative of the octile.
    int mid_idx = octile * SUBBLOCKS_IN_OCTILE - 1;
    int low_idx = AOMMAX(SUBBLOCKS_IN_OCTILE - 1, mid_idx - SUBBLOCKS_IN_OCTILE);
    int upp_idx = AOMMIN(SUBBLOCKS_IN_SB - 1, mid_idx + SUBBLOCKS_IN_OCTILE);

    // Weigh the three variances in a 1:2:1 ratio.
    // This allows for smoother delta-q transitions among superblocks with
    // mixed-variance features.
    double variance = (ordered_variances[low_idx] + 2 * ordered_variances[mid_idx] + ordered_variances[upp_idx]) / 4;

#if DEBUG_VAR_BOOST
    SVT_INFO("64x64 variance: %f\n", variances[ME_TIER_ZERO_PU_64x64]);
    SVT_INFO("8x8 min %f, 1st oct %f, median %f, max %f\n",
             ordered_variances[0],
             ordered_variances[7],
             ordered_variances[31],
             ordered_variances[63]);
    SVT_INFO("8x8 variances\n");
    double* variances_row = variances + ME_TIER_ZERO_PU_8x8_0;

    for (int row = 0; row < 8; row++) {
        SVT_INFO("%5f %5f %5f %5f %5f %5f %5f %5f\n",
                 variances_row[0],
                 variances_row[1],
                 variances_row[2],
                 variances_row[3],
                 variances_row[4],
                 variances_row[5],
                 variances_row[6],
                 variances_row[7]);
        variances_row += 8;
    }
#endif

    // clip minimum variance to 1 or 0.25 (PQ transfer)
    if (curve == 3) {
        if (variance < 0.25) {
            variance = 0.25;
        }
    } else {
        if (variance < 1) {
            variance = 1;
        }
    }

    // compute a boost based on a fast-growing formula
    // high and medium variance sbs essentially get no boost, while increasingly lower variance sbs get stronger boosts
    assert(strength >= 1 && strength <= 4);
    double       qstep_ratio    = 0;
    const double strengths[]    = {0, 0.4, 0.8, 1.2, 1.8};
    const double strengths_pq[] = {0, 0.65, 1.1, 1.6, 2.5};

    switch (curve) {
    case 1: /* 1: low-medium contrast boosting curve */
        qstep_ratio = 0.25 * strength * (-log2(variance) + 8) + 1;
        break;
    case 2: /* 2: still picture curve, tuned for SSIMULACRA2 performance on CID22 */
        qstep_ratio = 0.15 * strength * (-log2(variance) + 10) + 1;
        break;
    case 3: /* 3: PQ, HDR curve */
        qstep_ratio = pow(1.018, strengths_pq[strength] * (-10 * log2(variance) + 80));
        break;
    default: /* 0: default q step ratio curve */
        qstep_ratio = pow(1.018, strengths[strength] * (-10 * log2(variance) + 80));
        break;
    }

    // PQ curve dark bias adjustment, reduce boost the darker the block
    if (curve == 3 && mean <= 25000) {
        // From 0.25 to 1.0
        double dark_attenuation_ratio = 0.25 + 0.75 * ((mean * mean) / (25000.0 * 25000.0));
        // Check if entire superblock is mixed variance, and don't apply adjustment otherwise
        bool should_protect_block = variances[ME_TIER_ZERO_PU_64x64] > 256;

        if (!should_protect_block) {
            qstep_ratio = ((qstep_ratio - 1) * dark_attenuation_ratio + 1);
        }
    }

    if (curve == 3) {
        qstep_ratio = CLIP3(1, VAR_BOOST_MAX_PQ_QSTEP_RATIO_BOOST, qstep_ratio);
    } else {
        qstep_ratio = CLIP3(1, VAR_BOOST_MAX_QSTEP_RATIO_BOOST, qstep_ratio);
    }

    int32_t base_q   = svt_av1_convert_qindex_to_q_fp8(base_q_idx, bit_depth);
    int32_t target_q = (int32_t)(base_q / qstep_ratio);
    int32_t boost    = 0;

    switch (curve) {
    case 2: /* still picture boost, tuned for SSIMULACRA2 performance on CID22 */
        boost = (int32_t)((base_q_idx + 544) * -svt_av1_compute_qdelta_fp(base_q, target_q, bit_depth) / (255 + 1024));
        break;
    case 3: /* HDR-optimized perceptual curve scaling */
        boost = (int32_t)((base_q_idx + 2000) * -svt_av1_compute_qdelta_fp(base_q, target_q, bit_depth) / (255 + 2000));
        break;
    default: /* curve 0 & 1 boost (default) */
        boost = (int32_t)((base_q_idx + 200) * -svt_av1_compute_qdelta_fp(base_q, target_q, bit_depth) / (255 + 200));
        break;
    }

    int32_t max_range = (curve == 3) ? VAR_BOOST_MAX_PQ_DELTAQ_RANGE : VAR_BOOST_MAX_DELTAQ_RANGE;
    boost             = AOMMIN(max_range, boost);

#if DEBUG_VAR_BOOST
    SVT_INFO("Variance: %f, Strength: %d, Q-step ratio: %f, Boost: %d, Base q: %d, Target q: %d\n",
             variance,
             strength,
             qstep_ratio,
             boost,
             base_q,
             target_q);
#endif

    return boost;
}

void svt_av1_variance_adjust_qp(PictureControlSet* pcs, bool readjust_base_q_idx) {
    PictureParentControlSet* ppcs = pcs->ppcs;
    SequenceControlSet*      scs  = ppcs->scs;

    // Qindex zero must remain lossless, including during an encode-loop recode.
    if (ppcs->frm_hdr.quantization_params.base_q_idx == 0) {
        ppcs->frm_hdr.delta_q_params.delta_q_present = 0;
        for (int sb_addr = 0; sb_addr < pcs->sb_total_count; ++sb_addr) {
            pcs->sb_ptr_array[sb_addr]->qindex = 0;
        }
        return;
    }

    ppcs->frm_hdr.delta_q_params.delta_q_present = 1;

    // super res pictures scaled with different sb count, should use sb_total_count for each picture
    uint16_t sb_cnt = scs->sb_total_count;
    if (ppcs->frame_superres_enabled || ppcs->frame_resize_enabled) {
        sb_cnt = ppcs->b64_total_count;
    }

    uint8_t min_qindex = MAXQ;
    uint8_t max_qindex = MINQ;
    int32_t max_range  = (scs->static_config.variance_boost_curve == 3) ? VAR_BOOST_MAX_PQ_DELTAQ_RANGE
                                                                        : VAR_BOOST_MAX_DELTAQ_RANGE;

#if DEBUG_VAR_BOOST_STATS
    SVT_DEBUG("TPL/CQP SB qindex, frame %llu, temp. level %i\n", pcs->picture_number, pcs->temporal_layer_index);

    for (uint32_t sb_addr = 0; sb_addr < sb_cnt; ++sb_addr) {
        SuperBlock* sb_ptr = pcs->sb_ptr_array[sb_addr];

        SVT_DEBUG("%4d ", sb_ptr->qindex);

        if (pcs->frame_width <= (sb_ptr->org_x + 64)) {
            SVT_DEBUG("\n");
        }
    }
    SVT_DEBUG("VAQ qindex boost, frame %llu, temp. level %i\n", pcs->picture_number, pcs->temporal_layer_index);
#endif
    for (uint32_t sb_addr = 0; sb_addr < sb_cnt; ++sb_addr) {
        SuperBlock* sb_ptr = pcs->sb_ptr_array[sb_addr];

        // adjust deltaq based on sb variance, with lower variance resulting in a lower qindex
        int boost = av1_get_deltaq_sb_variance_boost(ppcs->frm_hdr.quantization_params.base_q_idx,
                                                     ppcs->mean[sb_addr],
                                                     ppcs->variance[sb_addr],
                                                     scs->static_config.variance_boost_strength,
                                                     scs->static_config.encoder_bit_depth,
                                                     scs->static_config.variance_octile,
                                                     scs->static_config.variance_boost_curve);
#if DEBUG_VAR_BOOST_STATS
        SVT_DEBUG("%4d ", boost);

        if (pcs->frame_width <= (sb_ptr->org_x + 64)) {
            SVT_DEBUG("\n");
        }
#endif
        // don't clamp qindex on valid deltaq range yet
        // we'll do it after adjusting frame qp to maximize deltaq frame range
        // Do not introduce lossless superblocks into a lossy frame.
        sb_ptr->qindex = CLIP3(1, MAXQ, sb_ptr->qindex - boost);

        // record last seen min and max qindexes for frame qp readjusting
        min_qindex = AOMMIN(min_qindex, sb_ptr->qindex);
        max_qindex = AOMMAX(max_qindex, sb_ptr->qindex);
    }

    // normalize and clamp frame qindex value to maximize deltaq range
    int range                 = max_qindex - min_qindex;
    range                     = AOMMIN(range, max_range);
    int normalized_base_q_idx = (int)min_qindex + (range >> 1);

#if DEBUG_VAR_BOOST_QP
    SVT_INFO("previous qidx %d, min_qidx %d, max_qidx %d, delta_q_res %d, normalized qidx %d, range %d\n",
             ppcs->frm_hdr.quantization_params.base_q_idx,
             min_qindex,
             max_qindex,
             ppcs->frm_hdr.delta_q_params.delta_q_res,
             normalized_base_q_idx,
             range);
#endif
    if (readjust_base_q_idx) {
        ppcs->frm_hdr.quantization_params.base_q_idx = normalized_base_q_idx;

        ppcs->picture_qp = (uint8_t)CLIP3((int32_t)scs->static_config.min_qp_allowed,
                                          (int32_t)scs->static_config.max_qp_allowed,
                                          (ppcs->frm_hdr.quantization_params.base_q_idx + 2) >> 2);
    }
#if DEBUG_VAR_BOOST_STATS
    SVT_DEBUG(
        "Total CQP/CRF + VAQ qindex, frame %llu, temp. level %i\n", pcs->picture_number, pcs->temporal_layer_index);
#endif

    // normalize sb qindex values
    for (uint32_t sb_addr = 0; sb_addr < sb_cnt; ++sb_addr) {
        SuperBlock* sb_ptr = pcs->sb_ptr_array[sb_addr];

        int offset = (int)sb_ptr->qindex - normalized_base_q_idx;
        offset     = AOMMIN(offset, max_range >> 1);
        offset     = AOMMAX(offset, -max_range >> 1);

        // Do not introduce lossless superblocks into a lossy frame.
        uint8_t normalized_qindex = CLIP3(1, MAXQ, normalized_base_q_idx + offset);
#if DEBUG_VAR_BOOST_STATS
        SVT_DEBUG("%4d ", normalized_qindex);

        if (pcs->frame_width <= (sb_ptr->org_x + 64)) {
            SVT_DEBUG("\n");
        }
#endif

#if DEBUG_VAR_BOOST_QP
        SVT_INFO("  sb %d qindex: previous %d, normalized %d\n", sb_addr, sb_ptr->qindex, normalized_qindex);
#endif
        sb_ptr->qindex = normalized_qindex;
    }
}

#define BOOST_MAX 10

// Returns true if b64_idx is inside the cyclic-refresh band [sb_start, sb_end).
// When sb_start > sb_end the band wraps around the frame: [sb_start, total) U [0, sb_end).
static INLINE int is_in_cr_band(uint32_t b64_idx, uint32_t sb_start, uint32_t sb_end) {
    return (sb_start <= sb_end) ? (b64_idx >= sb_start && b64_idx < sb_end) : (b64_idx >= sb_start || b64_idx < sb_end);
}

// Returns true if the SB is eligible for cyclic-refresh boost:
// 8x8 ME distortion below `dist_reject_thresh` AND ME MV within ±1 full pel.
static INLINE int is_cr_motion_static(PictureParentControlSet* ppcs, uint32_t b64_idx, uint64_t dist_reject_thresh) {
    Mv mv = ppcs->pa_me_data->me_results[b64_idx]->me_mv_array[0];
    return ppcs->me_8x8_distortion[b64_idx] < dist_reject_thresh && ABS(mv.x) <= 1 && ABS(mv.y) <= 1;
}

void svt_aom_cyclic_refresh_setup(PictureParentControlSet* ppcs) {
    CyclicRefresh* cr = &ppcs->cyclic_refresh;

    cr->me_distortion[0] = 0;
    cr->me_distortion[1] = 0;
    cr->me_distortion[2] = 0;

    cr->actual_num_seg1_sbs     = 0;
    cr->actual_num_seg2_sbs     = 0;
    uint64_t seg2_dist          = 0;
    uint64_t avg_me_dist        = ppcs->norm_me_dist;
    uint64_t dist_reject_thresh = avg_me_dist * 2 + 1;
    for (uint32_t b64_idx = 0; b64_idx < ppcs->b64_total_count; ++b64_idx) {
        const int in_cr_range = is_in_cr_band(b64_idx, cr->sb_start, cr->sb_end);
        if (in_cr_range && is_cr_motion_static(ppcs, b64_idx, dist_reject_thresh)) {
            if (ppcs->me_8x8_distortion[b64_idx] < avg_me_dist) {
                seg2_dist += ppcs->me_8x8_distortion[b64_idx];
                cr->me_distortion[2] += ppcs->me_64x64_distortion[b64_idx];
                cr->actual_num_seg2_sbs++;
            } else {
                cr->me_distortion[1] += ppcs->me_64x64_distortion[b64_idx];
                cr->actual_num_seg1_sbs++;
            }
        } else {
            cr->me_distortion[0] += ppcs->me_64x64_distortion[b64_idx];
        }
    }

    int actual_num_seg0_sbs = ppcs->b64_total_count - cr->actual_num_seg1_sbs - cr->actual_num_seg2_sbs;
    cr->me_distortion[0]    = actual_num_seg0_sbs ? cr->me_distortion[0] / actual_num_seg0_sbs : 0;
    cr->me_distortion[1]    = cr->actual_num_seg1_sbs ? cr->me_distortion[1] / cr->actual_num_seg1_sbs : 0;
    cr->me_distortion[2]    = cr->actual_num_seg2_sbs ? cr->me_distortion[2] / cr->actual_num_seg2_sbs : 0;

    // If motion gate rejected ALL SBs in the refresh range, disable CR for this frame
    // to avoid delta_q_present signaling overhead with no actual delta-Q benefit.
    if (cr->actual_num_seg1_sbs + cr->actual_num_seg2_sbs == 0) {
        cr->apply_cyclic_refresh = 0;
        return;
    }
    int rate_boost_fac = cr->rate_boost_fac;
    if (cr->actual_num_seg2_sbs) {
        seg2_dist    = seg2_dist / cr->actual_num_seg2_sbs;
        uint64_t dev = (avg_me_dist - seg2_dist) * 100 / avg_me_dist;
        // Quadratic Scaling; boost = BOOST_MAX * (dev/100)^2
        rate_boost_fac += (int)(BOOST_MAX * dev * dev / (100 * 100));
    }
    cr->rate_ratio_qdelta_seg2 = 0.1 * rate_boost_fac * cr->rate_ratio_qdelta;
}

/******************************************************
 * cyclic_sb_qp_assignment
 * Assign the QP per SB based on the ME statistics
 * used in one pass encoding
 * only works for sb size  = 64
 ******************************************************/
static void cyclic_sb_qp_assignment(PictureControlSet* pcs) {
    PictureParentControlSet* ppcs = pcs->ppcs;
    CyclicRefresh*           cr   = &ppcs->cyclic_refresh;

    ppcs->frm_hdr.delta_q_params.delta_q_present = 1;

    int base_q_idx = ppcs->frm_hdr.quantization_params.base_q_idx;
    // High-motion gate: don't boost SBs with distortion far above average
    // or with large MV (boosting them wastes bits that motion destroys next frame).
    uint64_t dist_reject_thresh = ppcs->norm_me_dist * 2 + 1;
    for (uint32_t b64_idx = 0; b64_idx < ppcs->b64_total_count; ++b64_idx) {
        SuperBlock* sb     = pcs->sb_ptr_array[b64_idx];
        int         offset = 0;
        if (is_in_cr_band(b64_idx, cr->sb_start, cr->sb_end)) {
            if (!is_cr_motion_static(ppcs, b64_idx, dist_reject_thresh)) {
                // Non-static SB (any non-zero MV or high distortion): no boost
                offset = 0;
            } else if (ppcs->me_8x8_distortion[b64_idx] < ppcs->norm_me_dist) {
                offset = cr->qindex_delta[2];
            } else {
                offset = cr->qindex_delta[1];
            }
        }
        sb->qindex = CLIP3(1, MAXQ, base_q_idx + offset);
    }
}

/*
* Derives a qindex per 64x64 using ME distortions (to be used for lambda modulation only; not at Q/Q-1)
*/
void svt_av1_generate_b64_me_qindex_map(PictureControlSet* pcs) {
    static const int min_offset[MAX_TEMPORAL_LAYERS] = {-8, -8, -8, -8, -8, -8};
    static const int max_offset[MAX_TEMPORAL_LAYERS] = {8, 8, 8, 8, 8, 8};

    PictureParentControlSet* ppcs = pcs->ppcs;

    int base_q_idx = ppcs->frm_hdr.quantization_params.base_q_idx;
    int tl_index   = ppcs->temporal_layer_index;
    if (pcs->slice_type != I_SLICE && (min_offset[tl_index] != 0 || max_offset[tl_index] != 0)) {
        int64_t avg_dist = 0;
        int64_t min_dist = INT64_MAX;
        int64_t max_dist = 0;

        for (uint32_t b64_idx = 0; b64_idx < ppcs->b64_total_count; ++b64_idx) {
            avg_dist += ppcs->me_8x8_cost_variance[b64_idx];
            min_dist = AOMMIN(ppcs->me_8x8_cost_variance[b64_idx], min_dist);
            max_dist = AOMMAX(ppcs->me_8x8_cost_variance[b64_idx], max_dist);
        }
        avg_dist /= ppcs->b64_total_count;

        int min_q_idx = AOMMAX(1, base_q_idx - 9 * 4 + 1);
        int max_q_idx = AOMMIN(MAXQ, base_q_idx + 9 * 4 - 1);
        for (uint32_t b64_idx = 0; b64_idx < ppcs->b64_total_count; ++b64_idx) {
            int diff_dist = (int)(ppcs->me_8x8_cost_variance[b64_idx] - avg_dist);
            int offset    = 0;
            if (diff_dist < 0) {
                offset = (int)(min_offset[tl_index] * diff_dist / (min_dist - avg_dist));
            } else if (diff_dist > 0) {
                offset = (int)(max_offset[tl_index] * diff_dist / (max_dist - avg_dist));
            }
            pcs->b64_me_qindex[b64_idx] = CLIP3(min_q_idx, max_q_idx, base_q_idx + offset);
        }
    } else {
        for (uint32_t b64_idx = 0; b64_idx < ppcs->b64_total_count; ++b64_idx) {
            pcs->b64_me_qindex[b64_idx] = base_q_idx;
        }
    }
}

static int svt_av1_get_deltaq_offset(EbBitDepth bit_depth, int qindex, double beta, bool is_intra) {
    assert(beta > 0.0);
    int q = svt_aom_dc_quant_qtx(qindex, 0, bit_depth);
    int newq;
    // use a less aggressive action when lowering the q for non I_slice
    if (!is_intra && beta > 1) {
        newq = (int)rint(q / sqrt(sqrt(beta)));
    } else {
        newq = (int)rint(q / sqrt(beta));
    }
    int orig_qindex = qindex;
    if (newq == q) {
        return 0;
    }
    if (newq < q) {
        while (qindex > MINQ) {
            qindex--;
            q = svt_aom_dc_quant_qtx(qindex, 0, bit_depth);
            if (newq >= q) {
                break;
            }
        }
    } else {
        while (qindex < MAXQ) {
            qindex++;
            q = svt_aom_dc_quant_qtx(qindex, 0, bit_depth);
            if (newq <= q) {
                break;
            }
        }
    }
    return qindex - orig_qindex;
}

static void sb_setup_lambda(PictureControlSet* pcs, SuperBlock* sb_ptr) {
    PictureParentControlSet* ppcs = pcs->ppcs;
    SequenceControlSet*      scs  = ppcs->scs;

    int mi_col = sb_ptr->org_x / 4;
    int mi_row = sb_ptr->org_y / 4;

    int mi_col_sr = coded_to_superres_mi(mi_col, ppcs->superres_denom);
    assert(ppcs->enhanced_unscaled_pic);
    // ALIGN_POWER_OF_TWO(pixels, 3) >> 2 ??
    int mi_cols_sr     = ((ppcs->enhanced_unscaled_pic->width + 15) / 16) << 2;
    int sb_mi_width_sr = coded_to_superres_mi(mi_size_wide[scs->seq_header.sb_size], ppcs->superres_denom);
    int bsize_base     = ppcs->tpl_ctrls.synth_blk_size == 32 ? BLOCK_32X32 : BLOCK_16X16;
    int num_mi_w       = mi_size_wide[bsize_base];
    int num_mi_h       = mi_size_high[bsize_base];
    int num_cols       = (mi_cols_sr + num_mi_w - 1) / num_mi_w;
    int num_rows       = (ppcs->av1_cm->mi_rows + num_mi_h - 1) / num_mi_h;
    int num_bcols      = (sb_mi_width_sr + num_mi_w - 1) / num_mi_w;
    int num_brows      = (mi_size_high[scs->seq_header.sb_size] + num_mi_h - 1) / num_mi_h;

    int row, col;

    int32_t base_block_count = 0;
    double  log_sum          = 0.0;

    for (row = mi_row / num_mi_w; row < num_rows && row < mi_row / num_mi_w + num_brows; ++row) {
        for (col = mi_col_sr / num_mi_h; col < num_cols && col < mi_col_sr / num_mi_h + num_bcols; ++col) {
            int index = row * num_cols + col;
            log_sum += log(ppcs->pa_me_data->tpl_rdmult_scaling_factors[index]);
            ++base_block_count;
        }
    }
    assert(base_block_count > 0);

    EbBitDepth bit_depth   = SVT_EFFECTIVE_HBD_MD(pcs->hbd_md) ? EB_TEN_BIT : EB_EIGHT_BIT;
    double     orig_rdmult = svt_aom_compute_rd_mult(
        pcs, ppcs->frm_hdr.quantization_params.base_q_idx, ppcs->frm_hdr.quantization_params.base_q_idx, bit_depth);
    double new_rdmult = svt_aom_compute_rd_mult(
        pcs, sb_ptr->qindex, svt_aom_get_me_qindex(pcs, sb_ptr, scs->seq_header.sb_size == BLOCK_128X128), bit_depth);
    double scaling_factor = new_rdmult / orig_rdmult;
    //double scale_adj = exp(log(scaling_factor) - log_sum / base_block_count);
    double scale_adj = scaling_factor / exp(log_sum / base_block_count);

    for (row = mi_row / num_mi_w; row < num_rows && row < mi_row / num_mi_w + num_brows; ++row) {
        for (col = mi_col_sr / num_mi_h; col < num_cols && col < mi_col_sr / num_mi_h + num_bcols; ++col) {
            int index                                              = row * num_cols + col;
            ppcs->pa_me_data->tpl_sb_rdmult_scaling_factors[index] = scale_adj *
                ppcs->pa_me_data->tpl_rdmult_scaling_factors[index];
        }
    }
    ppcs->blk_lambda_tuning = true;
}

/******************************************************
 * svt_aom_sb_qp_derivation_tpl_la
 * Calculates the QP per SB based on the tpl statistics
 * used in one pass and second pass of two pass encoding
 ******************************************************/
void svt_aom_sb_qp_derivation_tpl_la(PictureControlSet* pcs) {
    PictureParentControlSet* ppcs = pcs->ppcs;
    SequenceControlSet*      scs  = ppcs->scs;
    if (ppcs->frm_hdr.quantization_params.base_q_idx == 0) {
        return;
    }
    if (ppcs->r0_delta_qp_quant) {
        ppcs->frm_hdr.delta_q_params.delta_q_present = 1;
    }

    // super res pictures scaled with different sb count, should use sb_total_count for each picture
    uint16_t sb_cnt = scs->sb_total_count;
    if (ppcs->frame_superres_enabled || ppcs->frame_resize_enabled) {
        sb_cnt = pcs->sb_total_count;
    }
    if (ppcs->r0_delta_qp_md && ppcs->tpl_is_valid == 1) {
#if DEBUG_VAR_BOOST_STATS
        SVT_DEBUG("TPL qindex boost, frame %llu, temp. level %i\n", pcs->picture_number, pcs->temporal_layer_index);
#endif
        for (uint32_t sb_addr = 0; sb_addr < sb_cnt; ++sb_addr) {
            SuperBlock* sb_ptr = pcs->sb_ptr_array[sb_addr];
            double      beta   = ppcs->pa_me_data->tpl_beta[sb_addr];
            int         offset = svt_av1_get_deltaq_offset(
                scs->static_config.encoder_bit_depth, sb_ptr->qindex, beta, ppcs->slice_type == I_SLICE);
            offset = AOMMIN(offset, 9 * 4 - 1);
            offset = AOMMAX(offset, -9 * 4 + 1);

#if DEBUG_VAR_BOOST_STATS
            SVT_DEBUG("%4d ", -offset);
            if (pcs->frame_width <= (sb_ptr->org_x + 64)) {
                SVT_DEBUG("\n");
            }
#endif
            // read back SB qindex value, and add TPL boost on top
            // q_index 0 is lossless, and is currently not supported in SVT-AV1
            sb_ptr->qindex = CLIP3(1, MAXQ, (int16_t)sb_ptr->qindex + (int16_t)offset);

            sb_setup_lambda(pcs, sb_ptr);
        }
    }
}

/******************************************************
 * svt_av1_normalize_sb_delta_q
 * Adjusts superblock delta q to the most optimal res
 ******************************************************/
void svt_av1_normalize_sb_delta_q(PictureControlSet* pcs) {
    PictureParentControlSet* ppcs        = pcs->ppcs;
    SequenceControlSet*      scs         = ppcs->scs;
    uint8_t                  delta_q_res = ppcs->frm_hdr.delta_q_params.delta_q_res;

    assert(delta_q_res == 2 || delta_q_res == 4 || delta_q_res == 8);

    uint8_t mask              = ~(delta_q_res - 1);
    uint8_t delta_q_remainder = (ppcs->frm_hdr.quantization_params.base_q_idx) & ~mask;
    // Adjustment to push sb qindex toward the nearest multiple of delta_q_res, relative to base_q_idx
    int8_t delta_q_adjustment = (delta_q_res - delta_q_remainder) - (delta_q_res / 2);

    // super res pictures scaled with different sb count, should use sb_total_count for each picture
    uint16_t sb_cnt = scs->sb_total_count;
    if (ppcs->frame_superres_enabled || ppcs->frame_resize_enabled) {
        sb_cnt = ppcs->b64_total_count;
    }
#if DEBUG_VAR_BOOST_STATS
    SVT_LOG("Normalized delta q boost, frame %llu, temp. level %i, new delta_q_res %i\n",
            pcs->picture_number,
            pcs->temporal_layer_index,
            delta_q_res);
#endif
    for (uint32_t sb_addr = 0; sb_addr < sb_cnt; ++sb_addr) {
        SuperBlock* sb_ptr = pcs->sb_ptr_array[sb_addr];
        // Adjust sb_qindex to minimize the difference between its pre- and post-normalization value
        uint8_t adjusted_q_index   = CLIP3(1, MAXQ, sb_ptr->qindex + delta_q_adjustment);
        uint8_t normalized_q_index = (adjusted_q_index & mask) + delta_q_remainder;

        // q_index 0 is lossless, so do not use it when encoding in lossy mode
        sb_ptr->qindex = normalized_q_index == 0 ? delta_q_res : normalized_q_index;
#if DEBUG_VAR_BOOST_STATS
        SVT_LOG("%4d ", sb_ptr->qindex);
        if (pcs->frame_width <= (sb_ptr->org_x + 64)) {
            SVT_LOG("\n");
        }
#endif
    }
}

// Initialize SB qindex values and apply per-SB adjustments (variance boost, TPL, cyclic refresh).
void svt_av1_rc_init_sb_qindex(PictureControlSet* pcs, SequenceControlSet* scs) {
    PictureParentControlSet* ppcs    = pcs->ppcs;
    FrameHeader*             frm_hdr = &ppcs->frm_hdr;

    ppcs->base_q_idx_before_aq              = frm_hdr->quantization_params.base_q_idx;
    frm_hdr->delta_q_params.delta_q_present = 0;

    if (frm_hdr->quantization_params.base_q_idx == 0) {
        for (int sb_addr = 0; sb_addr < pcs->sb_total_count; ++sb_addr) {
            pcs->sb_ptr_array[sb_addr]->qindex = 0;
        }
        return;
    }

    // cyclic refresh is mutually exclusive with other AQ modes and overrides SB qindexes
    // as it is attempted always in CBR mode - make it consistent and not mix with other AQ
    // NOTE: with SB size 128 none of AQ will be used because of this
    if (scs->enc_ctx->rc_cfg.mode == AOM_CBR) {
        if (ppcs->cyclic_refresh.apply_cyclic_refresh) {
            cyclic_sb_qp_assignment(pcs);
        } else {
            for (int sb_addr = 0; sb_addr < pcs->sb_total_count; ++sb_addr) {
                pcs->sb_ptr_array[sb_addr]->qindex = frm_hdr->quantization_params.base_q_idx;
            }
        }
    } else {
        // set initial SB base_q_idx values
        for (int sb_addr = 0; sb_addr < pcs->sb_total_count; ++sb_addr) {
            pcs->sb_ptr_array[sb_addr]->qindex = frm_hdr->quantization_params.base_q_idx;
        }

        // adjust SB qindex based on variance
        if (scs->static_config.enable_variance_boost) {
            svt_av1_variance_adjust_qp(pcs, true);
        }
        // QPM with tpl_la
#if CONFIG_ENABLE_TPL
        if (scs->static_config.aq_mode == 2 && ppcs->tpl_ctrls.enable && ppcs->r0_gen) {
            svt_aom_sb_qp_derivation_tpl_la(pcs);
        }
#endif
    }
}

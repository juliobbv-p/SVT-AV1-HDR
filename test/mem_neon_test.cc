/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code, you can obtain it at
 * https://www.aomedia.org/license/software-license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

// Verifies that the NEON frame-copy kernels (svt_av1_copy_wxh_8bit_neon /
// svt_av1_copy_wxh_16bit_neon) are bit-identical to the C references
// (svt_av1_copy_wxh_8bit_c / svt_av1_copy_wxh_16bit_c) for every block width
// and height, including odd and unit heights. A height of 1 used to underflow
// the halved do/while loops in copy_4xh/copy_8xh/copy_16xh and copy well past
// the end of the destination buffer; an odd height silently dropped the last
// row.

#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "common_dsp_rtcd.h"
#include "random.h"

namespace {

using svt_av1_test_tool::SVTRandom;

typedef void (*Copy8Fn)(uint8_t *, uint32_t, uint8_t *, uint32_t, uint32_t,
                        uint32_t);
typedef void (*Copy16Fn)(uint16_t *, uint32_t, uint16_t *, uint32_t, uint32_t,
                         uint32_t);

const int kMaxHeight = 33;
const int kSrcStride = 96;
// Dst stride is wider than the largest block, so rows never overlap and every
// byte outside the copied block stays a sentinel until some kernel overwrites
// it.
const int kDstStride = 80;

struct CopyEntry {
    int w, h;
};

// Heights of 1 exercise the former counter underflow; odd heights above 1
// exercise the former silent last-row drop; even heights pin the pair path.
const CopyEntry kCopySizes8b[] = {
    {4, 1},   {8, 1},   {16, 1}, {32, 1}, {64, 1},  {4, 2},   {4, 3},
    {8, 3},   {16, 3},  {32, 5}, {64, 7}, {4, 8},   {8, 15},  {16, 17},
    {32, 31}, {64, 16}, {4, 32}, {8, 32}, {16, 32}, {32, 32}, {64, 32},
};

// The 16bit NEON kernel has no 64-wide case (it falls back to a memcpy loop).
const CopyEntry kCopySizes16b[] = {
    {4, 1},
    {8, 1},
    {16, 1},
    {32, 1},
    {4, 2},
    {4, 3},
    {8, 3},
    {16, 3},
    {32, 5},
    {4, 8},
    {8, 15},
    {16, 17},
    {32, 31},
    {4, 32},
    {8, 32},
    {16, 32},
    {32, 32},
};

class MemNeon8bTest : public ::testing::TestWithParam<int> {};

// The 8bit NEON copy must match the C reference row-for-row, and must not
// touch a single byte outside the w x h block.
TEST_P(MemNeon8bTest, MatchesC) {
    const CopyEntry &e = kCopySizes8b[GetParam()];
    SVTRandom rnd(8, false);

    static uint8_t src[kSrcStride * kMaxHeight];
    static uint8_t dst_ref[kDstStride * (kMaxHeight + 2)];
    static uint8_t dst_neon[kDstStride * (kMaxHeight + 2)];

    for (int trial = 0; trial < 16; ++trial) {
        for (size_t i = 0; i < sizeof(src); ++i)
            src[i] = (uint8_t)rnd.random();

        memset(dst_ref, 0xA5, sizeof(dst_ref));
        memset(dst_neon, 0xA5, sizeof(dst_neon));

        const Copy8Fn c = &svt_av1_copy_wxh_8bit_c;
        const Copy8Fn neon = &svt_av1_copy_wxh_8bit_neon;

        c(src, kSrcStride, dst_ref + kDstStride, kDstStride, e.h, e.w);
        neon(src, kSrcStride, dst_neon + kDstStride, kDstStride, e.h, e.w);

        ASSERT_EQ(0, memcmp(dst_ref, dst_neon, sizeof(dst_ref)))
            << e.w << "x" << e.h << " mismatch, trial " << trial;
    }
}

INSTANTIATE_TEST_SUITE_P(MemNeon, MemNeon8bTest,
                         ::testing::Range(0, (int)(sizeof(kCopySizes8b) /
                                                   sizeof(kCopySizes8b[0]))));

class MemNeon16bTest : public ::testing::TestWithParam<int> {};

TEST_P(MemNeon16bTest, MatchesC) {
    const CopyEntry &e = kCopySizes16b[GetParam()];
    SVTRandom rnd(8, false);

    static uint16_t src[kSrcStride * kMaxHeight];
    static uint16_t dst_ref[kDstStride * (kMaxHeight + 2)];
    static uint16_t dst_neon[kDstStride * (kMaxHeight + 2)];

    for (int trial = 0; trial < 16; ++trial) {
        for (size_t i = 0; i < sizeof(src) / sizeof(src[0]); ++i)
            src[i] = (uint16_t)rnd.random();

        memset(dst_ref, 0xA5, sizeof(dst_ref));
        memset(dst_neon, 0xA5, sizeof(dst_neon));

        const Copy16Fn c = &svt_av1_copy_wxh_16bit_c;
        const Copy16Fn neon = &svt_av1_copy_wxh_16bit_neon;

        c(src, kSrcStride, dst_ref + kDstStride, kDstStride, e.h, e.w);
        neon(src, kSrcStride, dst_neon + kDstStride, kDstStride, e.h, e.w);

        ASSERT_EQ(0, memcmp(dst_ref, dst_neon, sizeof(dst_ref)))
            << e.w << "x" << e.h << " mismatch, trial " << trial;
    }
}

INSTANTIATE_TEST_SUITE_P(MemNeon, MemNeon16bTest,
                         ::testing::Range(0, (int)(sizeof(kCopySizes16b) /
                                                   sizeof(kCopySizes16b[0]))));

}  // namespace

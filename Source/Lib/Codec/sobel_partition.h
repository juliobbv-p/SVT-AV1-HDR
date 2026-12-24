/* SPDX-License-Identifier: BSD-2-Clause */
#ifndef SVT_SOBEL_PARTITION_H
#define SVT_SOBEL_PARTITION_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOBEL_PARTITION_MAX_SIZE 128
#define SOBEL_PARTITION_GRID 33
#define SOBEL_PARTITION_TERMS 16
#define SOBEL_PARTITION_NODES 1365

// Sobel partition search limits
enum {
    SOBEL_PARTITION_LAYOUT_NODES = 341,
    SOBEL_PARTITION_CANDIDATES   = 1024,
    SOBEL_PARTITION_WORK_BUDGET  = 384,
    SOBEL_PARTITION_GAIN_MARGIN  = 5,
    SOBEL_PARTITION_BLOCK_BITS   = 8
};

/* Shape order is deliberately mapped explicitly at the encoder boundary. */
enum {
    SOBEL_SQ,
    SOBEL_H2,
    SOBEL_V2,
    SOBEL_H4,
    SOBEL_V4,
    SOBEL_HA,
    SOBEL_HB,
    SOBEL_VA,
    SOBEL_VB,
    SOBEL_SPLIT,
    SOBEL_SHAPES
};

enum {
    SOBEL_PARTITION_HV_MASK  = (1u << SOBEL_H2) | (1u << SOBEL_V2),
    SOBEL_PARTITION_NSQ_MASK = (1u << SOBEL_SPLIT) - 2,
    SOBEL_RECOVER_PARENT     = 1,
    SOBEL_RECOVER_DIFFUSE    = 2
};

enum {
    SOBEL_COST_RELAX_CONFIDENCE = 1 << 0,
    SOBEL_COST_HV_ONLY          = 1 << 1,
};

/* Source descriptors for the completed-square gate. No frame/dataset ID. */
typedef struct SobelSpatial {
    uint16_t quadrant_coherence, energy_imbalance, quiet_fraction;
    int16_t  axis;
} SobelSpatial;

/* Q8 structural descriptions, independent of frame content flags. */
typedef struct SobelStructure {
    uint16_t global, local, peaks, concentration;
    uint32_t energy;
} SobelStructure;

typedef struct SobelPartitionMap {
    int32_t prefix[SOBEL_PARTITION_GRID][SOBEL_PARTITION_GRID][SOBEL_PARTITION_TERMS];
    int     size;
    /* Dyadic parents >=8 in a 128 SB: (16*16*4-1)/3 = 341. */
    uint8_t        layout_state[SOBEL_PARTITION_LAYOUT_NODES];
    uint8_t        structure_state[SOBEL_PARTITION_LAYOUT_NODES];
    SobelStructure structure_cache[SOBEL_PARTITION_LAYOUT_NODES];
    uint64_t       layout_cost[SOBEL_PARTITION_LAYOUT_NODES][SOBEL_SHAPES];
    int            cached_qstep;
    uint64_t       square_cost[SOBEL_PARTITION_NODES];
    uint8_t        square_state[SOBEL_PARTITION_NODES];
} SobelPartitionMap;

SobelSpatial svt_aom_sobel_partition_spatial(const struct SobelPartitionMap* map, int x, int y, int size);

typedef struct SobelPartitionPlan {
    uint16_t shapes[SOBEL_PARTITION_NODES];
    uint8_t  level, ready, has_nsq, nsq_geom_level;
    uint16_t max_shapes;
    uint8_t  recovery_mode;
    int16_t  recovered_index;
    uint16_t min_parent, shape_mask;
    // A planned comparison below this node must survive the coefficient-only
    // sub-depth shortcut. Ordinary partial RD bounds still apply.
    uint8_t           preserve_split[SOBEL_PARTITION_NODES];
    SobelPartitionMap map;
} SobelPartitionPlan;

SobelStructure svt_aom_sobel_partition_structure_cached(SobelPartitionMap* map, int x, int y, int size);

/* Source-only confidence: coherent tensor or two strong orientations. This
 * is a new sampling policy, not an exact cache of the mode classifier. */
int svt_aom_sobel_partition_confident(const SobelPartitionMap* map, int x, int y, int size);

/* Proxy costs use Q8 units and normalized eight-bit AC quantizer steps.
 * H/V-only requests need only square, horizontal and vertical costs. Illegal
 * or confidence-rejected alternatives have UINT64_MAX cost. The fixed
 * signaling penalty is a planning estimate, not actual neighbor-context
 * syntax cost. Final decisions remain full RDO. */
void svt_aom_sobel_partition_costs(SobelPartitionMap* map, int x, int y, int size, int qstep, unsigned flags,
                                   uint64_t costs[SOBEL_SHAPES]);
#ifdef __cplusplus
}
#endif
#endif

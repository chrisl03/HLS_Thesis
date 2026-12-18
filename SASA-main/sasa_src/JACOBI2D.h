#ifndef JACOBI2D_H
#define JACOBI2D_H

// SASA codegen output (COUNT=15, REPEAT=1, ITERATE=256), Spatial_R. HLS port: only the 2 #ifndef below added,
// so a small grid / smaller buffer can be used for cosim (-DGRID_ROWS=60 -DITERATION=8).
#ifndef GRID_ROWS
#define GRID_ROWS 720
#endif
#define GRID_COLS 1024

#define KERNEL_COUNT 15
#define PART_ROWS GRID_ROWS / KERNEL_COUNT

// HLS port, 3-SLR placement (TAPA floorplans SASA's tasks over the SLRs; v++ can only place whole kernels):
// the KERNEL_COUNT groups are split into NUM_CU identical kernels (compute units) of GROUPS_PER_CU groups,
// one CU per SLR (system.cfg). CU c holds groups c*GROUPS_PER_CU .. c*GROUPS_PER_CU+GROUPS_PER_CU-1.
#define NUM_CU 3
#define GROUPS_PER_CU (KERNEL_COUNT / NUM_CU)
#if (KERNEL_COUNT % NUM_CU) != 0
#error "KERNEL_COUNT must be a multiple of NUM_CU"
#endif

#ifndef ITERATION          // buffers are sized for this many iterations (the kernel itself does not use it)
#define ITERATION 256
#endif

#include "ap_int.h"
#include <inttypes.h>
#define DWIDTH 512
#define INTERFACE_WIDTH ap_uint<DWIDTH>
	const int WIDTH_FACTOR = DWIDTH/32;
#define PARA_FACTOR 16

#define STAGE_COUNT 1
#define TOP_APPEND 64
#define BOTTOM_APPEND 65
#define OVERLAP_TOP_OVERHEAD 16320
#define OVERLAP_BOTTOM_OVERHEAD 16575
#define DECRE_TOP_APPEND 64
#define DECRE_BOTTOM_APPEND 65
#define MIDDLE_REGION (GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(ITERATION-1) + TOP_APPEND + BOTTOM_APPEND + 2)
#endif
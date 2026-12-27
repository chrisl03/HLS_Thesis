#ifndef JACOBI2D_H
#define JACOBI2D_H

// SASA codegen output (COUNT=15, REPEAT=1, ITERATE=256, BOARDER=streaming) Spatial_S

#ifndef GRID_ROWS
#define GRID_ROWS 720
#endif
#define GRID_COLS 1024

#define KERNEL_COUNT 15
#define PART_ROWS GRID_ROWS / KERNEL_COUNT

// HLS port, 3-SLR placement compared to TAPA 1 kernel auto placement
// unikernel_top = groups 0..4, unikernel_mid = groups 5..9, unikernel_bot = groups 10..14.
#define NUM_CU 3
#define GROUPS_PER_CU (KERNEL_COUNT / NUM_CU)
#if (KERNEL_COUNT % NUM_CU) != 0 || (KERNEL_COUNT / NUM_CU) != 5
#error "this port is written for KERNEL_COUNT = 15 = 3 kernels x 5 groups"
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
#define OVERLAP_TOP_OVERHEAD 0
#define OVERLAP_BOTTOM_OVERHEAD 0
#define DECRE_TOP_APPEND 64
#define DECRE_BOTTOM_APPEND 65
#define MIDDLE_REGION (GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(ITERATION-1) + TOP_APPEND + BOTTOM_APPEND + 2)
#endif
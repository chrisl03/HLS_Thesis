#ifndef JACOBI2D_H
#define JACOBI2D_H

#ifndef GRID_ROWS          // override with -DGRID_ROWS=48 for a fast cosim
#define GRID_ROWS 720
#endif
#define GRID_COLS 1024

// Hybrid_R: KERNEL_COUNT spatial groups (one per CU / SLR), STAGE_COUNT temporal stages (PEs) per group
#define KERNEL_COUNT 3
#define PART_ROWS GRID_ROWS / KERNEL_COUNT

#define ITERATION 7        // = STAGE_COUNT: one pass per call of the PE loop (the kernel loops over the passes)

#include "ap_int.h"
#include <inttypes.h>
#define DWIDTH 512
#define INTERFACE_WIDTH ap_uint<DWIDTH>
	const int WIDTH_FACTOR = DWIDTH/32;
#define PARA_FACTOR 16

#define STAGE_COUNT 7
#define TOP_APPEND 64
#define BOTTOM_APPEND 65
#define OVERLAP_TOP_OVERHEAD 15936
#define OVERLAP_BOTTOM_OVERHEAD 16185
#define DECRE_TOP_APPEND 64
#define DECRE_BOTTOM_APPEND 65
#define TOTAL_STAGES STAGE_COUNT   // iterations per pass (7): the whole chain is inside the group kernel
#ifndef MAX_ITERS          // largest total_iters the HBM buffers are sized for
#define MAX_ITERS 256
#endif
// buffer = tile + halo for ALL MAX_ITERS iterations (SASA overlap scheme: each pass consumes STAGE_COUNT iterations of halo)
#define MIDDLE_REGION (GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(MAX_ITERS-1) + TOP_APPEND + BOTTOM_APPEND + 2)
#endif
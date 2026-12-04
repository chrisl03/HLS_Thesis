#ifndef JACOBI2D_H
#define JACOBI2D_H

#ifndef GRID_ROWS          // override with -DGRID_ROWS=64 for a fast cosim
#define GRID_ROWS 720
#endif
#define GRID_COLS 1024

#define KERNEL_COUNT 1
#define PART_ROWS GRID_ROWS / KERNEL_COUNT

#define ITERATION 8

#include "ap_int.h"
#include <inttypes.h>
#define DWIDTH 512
#define INTERFACE_WIDTH ap_uint<DWIDTH>
	const int WIDTH_FACTOR = DWIDTH/32;
#define PARA_FACTOR 16

#define STAGE_COUNT 8
#define TOP_APPEND 64
#define BOTTOM_APPEND 65
#define OVERLAP_TOP_OVERHEAD 0
#define OVERLAP_BOTTOM_OVERHEAD 0
#define DECRE_TOP_APPEND 64
#define DECRE_BOTTOM_APPEND 65
// 3-SLR temporal chain: STAGE_COUNT PEs per kernel, NUM_CHAINS kernels in series (SLR0 io kernel + 2 chain kernels)
#ifndef NUM_CHAINS
#define NUM_CHAINS 3
#endif
#define TOTAL_STAGES (STAGE_COUNT*NUM_CHAINS)   // iterations per pass (24)
#ifndef MAX_ITERS          // largest total_iters the HBM buffers are sized for (multiple of STAGE_COUNT)
#define MAX_ITERS 256
#endif
// buffer = grid + halo for ALL MAX_ITERS iterations (SASA overlap scheme: each pass consumes TOTAL_STAGES iterations of halo)
#define MIDDLE_REGION (GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(MAX_ITERS-1) + TOP_APPEND + BOTTOM_APPEND + 2)
#endif
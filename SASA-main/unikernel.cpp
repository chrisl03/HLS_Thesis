// Hybrid_R (SASA codegen COUNT=3, REPEAT=7, BOARDER=overlap), Vitis HLS port, kernel-internal ping-pong.
//   ONE spatial group per kernel: HBM read -> 7 PEs (temporal stages 0..6) -> HBM write, PASS_LOOP / ping-pong.
//   3 groups = 3 CUs of this same kernel (system.cfg: one per SLR, own HBM pair each), no communication between
//   groups: every group reads its own tile (PART_ROWS = 240 rows) + the halo rows of ALL iterations (overlap scheme).
// One pass (round) = STAGE_COUNT (7) iterations. PEs whose stage >= iterations left in the pass forward the data unchanged.
// Classic division (x / (float)5), as in the codegen. Codegen bugs fixed as in our Temporal port: ping-pong (the codegen
//   reads the ORIGINAL source in every round), skipped stages (SKIP_COPY), exact drain counts.
#include <hls_stream.h>
#include "hls_burst_maxi.h"
#include "math.h"
#include "JACOBI2D.h"

static float JACOBI2D_stencil_kernel(float source_0_1, float source_0_0, 
  float source_m1_0, float source_1_0, float source_0_m1)
{
  /*
    ((source(0, 0) + source(0, -1) + source(0, 1) + source(-1, 0) + source(1, 0)) / 5)
  */
  // classic division: generic fdiv core (SASA codegen original), no fdiv_by_5
  return ((source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0) / (float)5);
} // stencil kernel definition

void JACOBI2D_start(hls::stream<INTERFACE_WIDTH>& source, 
  hls::stream<INTERFACE_WIDTH>& product, int iters, int base, int stage_off)
{
  const int stage_num = base + stage_off;   // global stage index 0..TOTAL_STAGES-1
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

  if (stage_num >= iters) {
    // this stage has no iteration left in this pass: forward the GRID unchanged (no shift, no shrink)
    SKIP_COPY: for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS; i++) {
      #pragma HLS pipeline II=1
      product.write(source.read());
    }
  } else {
  for(int iter_idx = 0; iter_idx < ITERATION; iter_idx+= STAGE_COUNT)
  {
    bool skip = iter_idx + stage_num >= iters;
    source_block_m64 = source.read();
    for (int i = 64 + -63; i < 64 + -1; i++) {
      source_stream_m63_to_m2.write(source.read());
    }
    source_block_m1 = source.read();
    source_block_0 = source.read();
    source_block_1 = source.read();
    for (int i = 64 + 2; i < 64 + 64; i++) {
      source_stream_2_to_63.write(source.read());
    }
    source_block_64 = source.read();

    float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
    #pragma HLS array_partition variable=source_0_1 complete dim=0
    #pragma HLS array_partition variable=source_0_0 complete dim=0
    #pragma HLS array_partition variable=source_m1_0 complete dim=0
    #pragma HLS array_partition variable=source_1_0 complete dim=0
    #pragma HLS array_partition variable=source_0_m1 complete dim=0

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters - iter_idx - stage_num - 1); i++) {
      #pragma HLS pipeline II=1

      INTERFACE_WIDTH out_temp;
      COMPUTE_LOOP:
      for (int k = 0; k < PARA_FACTOR; k++) {
        #pragma HLS unroll
        float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
        #pragma HLS array_partition variable=source_0_1 complete dim=0
        #pragma HLS array_partition variable=source_0_0 complete dim=0
        #pragma HLS array_partition variable=source_m1_0 complete dim=0
        #pragma HLS array_partition variable=source_1_0 complete dim=0
        #pragma HLS array_partition variable=source_0_m1 complete dim=0


        unsigned int idx_k = k << 5;

        uint32_t temp_source_0_1 = (k<15)?source_block_0.range(idx_k + 63, idx_k + 32) : source_block_1.range(idx_k + -449, idx_k + -480);
        source_0_1[k] = *((float*)(&temp_source_0_1));
        uint32_t temp_source_0_0 = source_block_0.range(idx_k+31, idx_k);
        source_0_0[k] = *((float*)(&temp_source_0_0));
        uint32_t temp_source_m1_0 = source_block_m64.range(idx_k+31, idx_k);
        source_m1_0[k] = *((float*)(&temp_source_m1_0));
        uint32_t temp_source_1_0 = source_block_64.range(idx_k+31, idx_k);
        source_1_0[k] = *((float*)(&temp_source_1_0));
        uint32_t temp_source_0_m1 = (k<1)?source_block_m1.range(idx_k + 511, idx_k + 480) : source_block_0.range(idx_k + -1, idx_k + -32);
        source_0_m1[k] = *((float*)(&temp_source_0_m1));

        // skip is always false here (skipped stages take the SKIP_COPY branch above): no select mux
        float result = JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
        out_temp.range(idx_k+31, idx_k) = *((uint32_t *)(&result));
      }
      product.write(out_temp);

      source_block_m64 = source_stream_m63_to_m2.read();
      source_stream_m63_to_m2.write(source_block_m1);
      source_block_m1 = source_block_0;
      source_block_0 = source_block_1;
      source_block_1 = source_stream_2_to_63.read();
      source_stream_2_to_63.write(source_block_64);

      source_block_64 = source.read();
    }

    INTERFACE_WIDTH popout_source_stream_m63_to_m2;
    DRAIN_M: for (int d = 0; d < 62; d++) {  // exactly the 62 left (deterministic in RTL)
      popout_source_stream_m63_to_m2 = source_stream_m63_to_m2.read();
    }
    INTERFACE_WIDTH popout_source_stream_2_to_63;
    DRAIN_2: for (int d = 0; d < 62; d++) {  // exactly the 62 left (deterministic in RTL)
      popout_source_stream_2_to_63 = source_stream_2_to_63.read();
    }
  }
  } // active stage
  return;
} // stencil kernel definition

void JACOBI2D_mid(hls::stream<INTERFACE_WIDTH>& source, 
  hls::stream<INTERFACE_WIDTH>& product, int iters, int base, int stage_off)
{
  const int stage_num = base + stage_off;   // global stage index 0..TOTAL_STAGES-1
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

  if (stage_num >= iters) {
    // this stage has no iteration left in this pass: forward the GRID unchanged (no shift, no shrink)
    SKIP_COPY: for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS; i++) {
      #pragma HLS pipeline II=1
      product.write(source.read());
    }
  } else {
  for(int iter_idx = 0; iter_idx < ITERATION; iter_idx+= STAGE_COUNT)
  {
    bool skip = iter_idx + stage_num >= iters;
    source_block_m64 = source.read();
    for (int i = 64 + -63; i < 64 + -1; i++) {
      source_stream_m63_to_m2.write(source.read());
    }
    source_block_m1 = source.read();
    source_block_0 = source.read();
    source_block_1 = source.read();
    for (int i = 64 + 2; i < 64 + 64; i++) {
      source_stream_2_to_63.write(source.read());
    }
    source_block_64 = source.read();

    float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
    #pragma HLS array_partition variable=source_0_1 complete dim=0
    #pragma HLS array_partition variable=source_0_0 complete dim=0
    #pragma HLS array_partition variable=source_m1_0 complete dim=0
    #pragma HLS array_partition variable=source_1_0 complete dim=0
    #pragma HLS array_partition variable=source_0_m1 complete dim=0

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters - iter_idx - stage_num - 1); i++) {
      #pragma HLS pipeline II=1

      INTERFACE_WIDTH out_temp;
      COMPUTE_LOOP:
      for (int k = 0; k < PARA_FACTOR; k++) {
        #pragma HLS unroll
        float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
        #pragma HLS array_partition variable=source_0_1 complete dim=0
        #pragma HLS array_partition variable=source_0_0 complete dim=0
        #pragma HLS array_partition variable=source_m1_0 complete dim=0
        #pragma HLS array_partition variable=source_1_0 complete dim=0
        #pragma HLS array_partition variable=source_0_m1 complete dim=0


        unsigned int idx_k = k << 5;

        uint32_t temp_source_0_1 = (k<15)?source_block_0.range(idx_k + 63, idx_k + 32) : source_block_1.range(idx_k + -449, idx_k + -480);
        source_0_1[k] = *((float*)(&temp_source_0_1));
        uint32_t temp_source_0_0 = source_block_0.range(idx_k+31, idx_k);
        source_0_0[k] = *((float*)(&temp_source_0_0));
        uint32_t temp_source_m1_0 = source_block_m64.range(idx_k+31, idx_k);
        source_m1_0[k] = *((float*)(&temp_source_m1_0));
        uint32_t temp_source_1_0 = source_block_64.range(idx_k+31, idx_k);
        source_1_0[k] = *((float*)(&temp_source_1_0));
        uint32_t temp_source_0_m1 = (k<1)?source_block_m1.range(idx_k + 511, idx_k + 480) : source_block_0.range(idx_k + -1, idx_k + -32);
        source_0_m1[k] = *((float*)(&temp_source_0_m1));

        // skip is always false here (skipped stages take the SKIP_COPY branch above): no select mux
        float result = JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
        out_temp.range(idx_k+31, idx_k) = *((uint32_t *)(&result));
      }
      product.write(out_temp);

      source_block_m64 = source_stream_m63_to_m2.read();
      source_stream_m63_to_m2.write(source_block_m1);
      source_block_m1 = source_block_0;
      source_block_0 = source_block_1;
      source_block_1 = source_stream_2_to_63.read();
      source_stream_2_to_63.write(source_block_64);

      source_block_64 = source.read();
    }

    INTERFACE_WIDTH popout_source_stream_m63_to_m2;
    DRAIN_M: for (int d = 0; d < 62; d++) {  // exactly the 62 left (deterministic in RTL)
      popout_source_stream_m63_to_m2 = source_stream_m63_to_m2.read();
    }
    INTERFACE_WIDTH popout_source_stream_2_to_63;
    DRAIN_2: for (int d = 0; d < 62; d++) {  // exactly the 62 left (deterministic in RTL)
      popout_source_stream_2_to_63 = source_stream_2_to_63.read();
    }
  }
  } // active stage
  return;
} // stencil kernel definition

void JACOBI2D_end(hls::stream<INTERFACE_WIDTH>& source, 
  hls::stream<INTERFACE_WIDTH>& product, int iters, int base, int stage_off)
{
  const int stage_num = base + stage_off;   // global stage index 0..TOTAL_STAGES-1
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

  if (stage_num >= iters) {
    // this stage has no iteration left in this pass: forward the GRID unchanged (no shift, no shrink)
    SKIP_COPY: for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS; i++) {
      #pragma HLS pipeline II=1
      product.write(source.read());
    }
  } else {
  for(int iter_idx = 0; iter_idx < ITERATION; iter_idx+= STAGE_COUNT)
  {
    bool skip = iter_idx + stage_num >= iters;
    source_block_m64 = source.read();
    for (int i = 64 + -63; i < 64 + -1; i++) {
      source_stream_m63_to_m2.write(source.read());
    }
    source_block_m1 = source.read();
    source_block_0 = source.read();
    source_block_1 = source.read();
    for (int i = 64 + 2; i < 64 + 64; i++) {
      source_stream_2_to_63.write(source.read());
    }
    source_block_64 = source.read();

    float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
    #pragma HLS array_partition variable=source_0_1 complete dim=0
    #pragma HLS array_partition variable=source_0_0 complete dim=0
    #pragma HLS array_partition variable=source_m1_0 complete dim=0
    #pragma HLS array_partition variable=source_1_0 complete dim=0
    #pragma HLS array_partition variable=source_0_m1 complete dim=0

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters - iter_idx - stage_num - 1); i++) {
      #pragma HLS pipeline II=1

      INTERFACE_WIDTH out_temp;
      COMPUTE_LOOP:
      for (int k = 0; k < PARA_FACTOR; k++) {
        #pragma HLS unroll
        float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
        #pragma HLS array_partition variable=source_0_1 complete dim=0
        #pragma HLS array_partition variable=source_0_0 complete dim=0
        #pragma HLS array_partition variable=source_m1_0 complete dim=0
        #pragma HLS array_partition variable=source_1_0 complete dim=0
        #pragma HLS array_partition variable=source_0_m1 complete dim=0


        unsigned int idx_k = k << 5;

        uint32_t temp_source_0_1 = (k<15)?source_block_0.range(idx_k + 63, idx_k + 32) : source_block_1.range(idx_k + -449, idx_k + -480);
        source_0_1[k] = *((float*)(&temp_source_0_1));
        uint32_t temp_source_0_0 = source_block_0.range(idx_k+31, idx_k);
        source_0_0[k] = *((float*)(&temp_source_0_0));
        uint32_t temp_source_m1_0 = source_block_m64.range(idx_k+31, idx_k);
        source_m1_0[k] = *((float*)(&temp_source_m1_0));
        uint32_t temp_source_1_0 = source_block_64.range(idx_k+31, idx_k);
        source_1_0[k] = *((float*)(&temp_source_1_0));
        uint32_t temp_source_0_m1 = (k<1)?source_block_m1.range(idx_k + 511, idx_k + 480) : source_block_0.range(idx_k + -1, idx_k + -32);
        source_0_m1[k] = *((float*)(&temp_source_0_m1));

        // skip is always false here (skipped stages take the SKIP_COPY branch above): no select mux
        float result = JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
        out_temp.range(idx_k+31, idx_k) = *((uint32_t *)(&result));
      }
      product.write(out_temp);

      source_block_m64 = source_stream_m63_to_m2.read();
      source_stream_m63_to_m2.write(source_block_m1);
      source_block_m1 = source_block_0;
      source_block_0 = source_block_1;
      source_block_1 = source_stream_2_to_63.read();
      source_stream_2_to_63.write(source_block_64);

      source_block_64 = source.read();
    }

    INTERFACE_WIDTH popout_source_stream_m63_to_m2;
    DRAIN_M: for (int d = 0; d < 62; d++) {  // exactly the 62 left (deterministic in RTL)
      popout_source_stream_m63_to_m2 = source_stream_m63_to_m2.read();
    }
    INTERFACE_WIDTH popout_source_stream_2_to_63;
    DRAIN_2: for (int d = 0; d < 62; d++) {  // exactly the 62 left (deterministic in RTL)
      popout_source_stream_2_to_63 = source_stream_2_to_63.read();
    }
  }
  } // active stage
  return;
} // stencil kernel definition

// one spatial group = 7 temporal stages (codegen: start, 5 x mid, end)
void jacobi_chain(hls::stream<INTERFACE_WIDTH>& source, hls::stream<INTERFACE_WIDTH>& product, int iters, int base)
{
  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> t0, t1, t2, t3, t4, t5;
  #pragma HLS STREAM variable=t0 depth=256
  #pragma HLS STREAM variable=t1 depth=256
  #pragma HLS STREAM variable=t2 depth=256
  #pragma HLS STREAM variable=t3 depth=256
  #pragma HLS STREAM variable=t4 depth=256
  #pragma HLS STREAM variable=t5 depth=256
  JACOBI2D_start(source, t0, iters, base, 0);
  JACOBI2D_mid(t0, t1, iters, base, 1);
  JACOBI2D_mid(t1, t2, iters, base, 2);
  JACOBI2D_mid(t2, t3, iters, base, 3);
  JACOBI2D_mid(t3, t4, iters, base, 4);
  JACOBI2D_mid(t4, t5, iters, base, 5);
  JACOBI2D_end(t5, product, iters, base, 6);
}

// read the pass input from b0 (even pass) or b1 (odd pass) — each loop has ONE fixed bundle
void read_source(INTERFACE_WIDTH* b0, INTERFACE_WIDTH* b1, bool odd, hls::stream<INTERFACE_WIDTH>& k_wr, uint32_t iters){
  const unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters-1) + TOP_APPEND + BOTTOM_APPEND;
  if (!odd) {
    RD_B0: for (unsigned int i=0;i<loop_bound;i++){
      #pragma HLS pipeline II=1
      k_wr.write(b0[i]); }
  } else {
    RD_B1: for (unsigned int i=0;i<loop_bound;i++){
      #pragma HLS pipeline II=1
      k_wr.write(b1[i]); }
  }
}
// words in the stream after the first `s` global stages of a pass that has `rem` iterations left
static unsigned int len_after(unsigned int rem, unsigned int s){
  unsigned int done = (s < rem) ? s : rem;      // stages that actually iterate (the rest forward unchanged)
  return GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(rem - done);
}
// write the pass output (after the 7 PEs) to b1 (even pass) or b0 (odd pass) — each loop has ONE fixed bundle
void write_product(INTERFACE_WIDTH* b0, INTERFACE_WIDTH* b1, bool odd, hls::stream<INTERFACE_WIDTH>& k_rd, uint32_t iters){
  // SASA overlap scheme: output keeps the halo still needed by the remaining passes
  const unsigned int N_out = len_after(iters, TOTAL_STAGES);
  if (!odd) {
    WR_B1: for (unsigned int i=0;i<N_out;i++){
      #pragma HLS pipeline II=1
      b1[i] = k_rd.read(); }
  } else {
    WR_B0: for (unsigned int i=0;i<N_out;i++){
      #pragma HLS pipeline II=1
      b0[i] = k_rd.read(); }
  }
}
// one pass of the group: read -> 7 PEs -> write. SINGLE call site.
static void one_pass(INTERFACE_WIDTH* b0, INTERFACE_WIDTH* b1, bool odd, int iters_this){
  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> k_wr_0, k_rd_0;
  #pragma HLS STREAM variable=k_wr_0 depth=16
  #pragma HLS STREAM variable=k_rd_0 depth=16
  read_source(b0, b1, odd, k_wr_0, iters_this);
  jacobi_chain(k_wr_0, k_rd_0, iters_this, 0);
  write_product(b0, b1, odd, k_rd_0, iters_this);
}

// Group kernel (one .xo, 3 CUs = the 3 spatial groups). Kernel-internal ping-pong, SASA overlap scheme:
// ceil(total_iters/STAGE_COUNT) passes, even: buf0->buf1, odd: buf1->buf0. Pass p has rem = total_iters - 7p iterations
// left; it reads tile+halo(rem) and writes tile+halo(rem-7) (just the tile in the last pass). total_iters: 1..MAX_ITERS.
// Final 240-row tile is at offset 0 of buf1 when `passes` is odd, else of buf0.
void unikernel(INTERFACE_WIDTH* buf0, INTERFACE_WIDTH* buf1, uint32_t total_iters){
  #pragma HLS INTERFACE m_axi port=buf0 bundle=gmem0 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=buf1 bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE s_axilite port=total_iters
  #pragma HLS INTERFACE s_axilite port=return

  unsigned int passes = (total_iters + TOTAL_STAGES - 1) / TOTAL_STAGES;
  PASS_LOOP:
  for (unsigned int p = 0; p < passes; p++){
    unsigned int rem = total_iters - p * TOTAL_STAGES;     // iterations still to do (SASA: iters - i)
    one_pass(buf0, buf1, (p & 1u) != 0u, (int)rem);
  }
}
// unikernel.cpp — Vitis HLS port of the SASA codegen output (TAPA) for JACOBI2D Spatial_S
// (COUNT=15, REPEAT=1, BOARDER=streaming). Generated file: spatial_s15_codegen_tapa/unikernel.cpp.
// Ported 1:1, SASA behaviour kept EXACTLY (also the missing ping-pong, see inter_kernel_*). Changes, all marked "TAPA:":
//   tapa::istream/ostream/stream  -> hls::stream (+ STREAM depth pragma, same depth 3)
//   tapa::mmap / async_mmap       -> m_axi pointer (one bundle per buffer)
//   load_top/center/bot(): every TAPA loop does reads and writes together (try_write/empty/full). Each such loop
//           -> 1 DATAFLOW region of 2 processes, xfer_rd || xfer_wr, same addresses, same counts, same order of
//           the loops (halo exchange loop(s) first, then the main loop); a region returns when all its writes are done
//   tapa::task().invoke(...)      -> #pragma HLS DATAFLOW with the same processes and streams
//   3-SLR: SASA's ONE kernel with a chain of 15 groups -> 3 kernels of 5 groups, one per SLR (system.cfg), because
//          v++ places whole kernels in SLRs (TAPA places tasks):
//            unikernel_top (SLR0): groups 0..4  = top, center x4
//            unikernel_mid (SLR1): groups 5..9  = center x5
//            unikernel_bot (SLR2): groups 10..14 = center x4, bot
//          The 2 links of the chain that cross a kernel boundary (group 4 <-> 5, group 9 <-> 10) are AXI4-Stream
//          ports connected by v++ (stream_connect in system.cfg); to_axis/from_axis only change the type
//          (ap_uint<512> <-> ap_axiu<512,0,0,0>). Each group's code (inter_kernel_* + JACOBI2D) is unchanged.
//   csim only: the processes run as threads (as in TAPA's software simulation) and sread() waits for data.
#include <hls_stream.h>
#include <ap_axi_sdata.h>  // ap_axiu: kernel-to-kernel AXI4-Stream (3-SLR split)
#include "math.h"
#include "JACOBI2D.h"
#ifndef __SYNTHESIS__
#include <thread>      // csim only
#include <functional>  // std::ref
#include <chrono>
#include <cstdio>
#include <cstdlib>
#endif

// TAPA: a stream read blocks until data arrives. In hardware hls::stream::read() blocks too; in Vitis csim a read
// of an empty stream is an error, so csim waits here first (the processes run as threads, see unikernel()).
template<class T> static T sread(hls::stream<T>& s){
#ifndef __SYNTHESIS__
  for (long n = 0; s.empty(); n++) {
    if (n > 60000000L) { fprintf(stderr, "sread: no data for >60 s (deadlock?)\n"); abort(); }
    std::this_thread::sleep_for(std::chrono::microseconds(1));
  }
#endif
  return s.read();
}

static float JACOBI2D_stencil_kernel(float source_0_1, float source_0_0, 
  float source_m1_0, float source_1_0, float source_0_m1)
{
  /*
    ((source(0, 0) + source(0, -1) + source(0, 1) + source(-1, 0) + source(1, 0)) / 5)
  */
  return ((source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0) / (float)5);
} // stencil kernel definition

void JACOBI2D(hls::stream<INTERFACE_WIDTH>& source,      // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& product, int iters)          // TAPA: tapa::ostream
{
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

  for(int iter_idx = iters; iter_idx > 0; iter_idx--)
  {
    source_block_m64 = sread(source);
    for (int i = 64 + -63; i < 64 + -1; i++) {
      source_stream_m63_to_m2 << sread(source);
    }
    source_block_m1 = sread(source);
    source_block_0 = sread(source);
    source_block_1 = sread(source);
    for (int i = 64 + 2; i < 64 + 64; i++) {
      source_stream_2_to_63 << sread(source);
    }
    source_block_64 = sread(source);

    float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR];
    #pragma HLS array_partition variable=source_0_1 complete dim=0
    #pragma HLS array_partition variable=source_0_0 complete dim=0
    #pragma HLS array_partition variable=source_m1_0 complete dim=0
    #pragma HLS array_partition variable=source_1_0 complete dim=0
    #pragma HLS array_partition variable=source_0_m1 complete dim=0

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + 0; i++) {   // Spatial_S codegen: "+ 0" (Spatial_R had + 129*(iter_idx-1))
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

        float result = JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
        out_temp.range(idx_k+31, idx_k) = *((uint32_t *)(&result));
      }
      product.write(out_temp);

      source_block_m64 = source_stream_m63_to_m2.read();
      source_stream_m63_to_m2 << source_block_m1;
      source_block_m1 = source_block_0;
      source_block_0 = source_block_1;
      source_block_1 = source_stream_2_to_63.read();
      source_stream_2_to_63 << source_block_64;

      source_block_64 = sread(source);
    }

    INTERFACE_WIDTH popout_source_stream_m63_to_m2;
    while(!source_stream_m63_to_m2.empty()){
      source_stream_m63_to_m2 >> popout_source_stream_m63_to_m2;
    }
    INTERFACE_WIDTH popout_source_stream_2_to_63;
    while(!source_stream_2_to_63.empty()){
      source_stream_2_to_63 >> popout_source_stream_2_to_63;
    }
  }
  return;
} // stencil kernel definition

// TAPA: each loop of load_top/center/bot below is ONE loop that issues reads of `source` (-> an output stream) and
// writes of `product` (<- an input stream) at the same time and ends when all reads are sent and all writes are
// acknowledged. HLS: the same two jobs as 2 processes of a DATAFLOW region (xfer), which returns only when both are
// done (xfer_wr waits for the write responses), so the next loop starts after this one, as in TAPA.
// xfer / xfer_rd / xfer_wr are templates on an ID only so that EVERY call site is a different function: each TAPA
// loop gets its own hardware with its own fixed streams. With one shared xfer (1st 3-SLR builds) the HLS RTL hung
// at full size (hw_emu 720x1024: after the halo exchange the main loop waited on the exchange streams, deadlock).
template<int ID> static void xfer_rd(INTERFACE_WIDTH* source, hls::stream<INTERFACE_WIDTH>& out, unsigned int rd_begin, unsigned int rd_end)
{
  XFER_RD:
  for (unsigned int k_rd = rd_begin; k_rd < rd_end; k_rd++) {
    #pragma HLS pipeline II=1
    out.write(source[k_rd]);
  }
}

template<int ID> static void xfer_wr(INTERFACE_WIDTH* product, hls::stream<INTERFACE_WIDTH>& in, unsigned int wr_begin, unsigned int wr_end)
{
  XFER_WR:
  for (unsigned int k_wr = wr_begin; k_wr < wr_end; k_wr++) {
    #pragma HLS pipeline II=1
    product[k_wr] = sread(in);
  }
}

// one TAPA loop: reads source[rd_begin, rd_end) -> out, writes product[wr_begin, wr_end) <- in
template<int ID> static void xfer(INTERFACE_WIDTH* source, INTERFACE_WIDTH* product,
  hls::stream<INTERFACE_WIDTH>& out, unsigned int rd_begin, unsigned int rd_end,
  hls::stream<INTERFACE_WIDTH>& in,  unsigned int wr_begin, unsigned int wr_end)
{
  #pragma HLS DATAFLOW
  xfer_rd<ID>(source, out, rd_begin, rd_end);
  xfer_wr<ID>(product, in, wr_begin, wr_end);
}

// first group: sends its last row down (bot_out), receives the first row(+1 word) of group 1 (bot_in), then main loop
void load_top(INTERFACE_WIDTH* source,                   // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_0,            // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters,   // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& bot_out,                 // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& bot_in)                  // TAPA: tapa::istream
{
  unsigned int bot_in_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND + BOTTOM_APPEND) * STAGE_COUNT;
  unsigned int bot_out_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + TOP_APPEND * STAGE_COUNT;
  // TAPA loop 1: k_rd from (G + 64 - 64) to bot_out_bound, k_wr from (G + 64) to bot_in_bound
  xfer<0>(source, product,
       bot_out, (GRID_COLS/WIDTH_FACTOR*PART_ROWS + TOP_APPEND * STAGE_COUNT - TOP_APPEND * STAGE_COUNT), bot_out_bound,
       bot_in,  (GRID_COLS/WIDTH_FACTOR*PART_ROWS + TOP_APPEND * STAGE_COUNT), bot_in_bound);

  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND) * STAGE_COUNT;
  // TAPA main loop: k_rd from 0 to loop_bound, k_wr from (TOP_APPEND + BOTTOM_APPEND) to loop_bound
  xfer<1>(source, product, stream_out_0, 0, loop_bound, stream_in, (TOP_APPEND + BOTTOM_APPEND), loop_bound);
} // load function of async

// middle group: loop 1 = last row down (bot_out) + row from above (top_in); loop 2 = first row(+1 word) up (top_out)
// + row(+1 word) from below (bot_in); then main loop
void load_center(INTERFACE_WIDTH* source,                // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_0,            // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters,   // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& top_in,                  // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& top_out,                 // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& bot_out,                 // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& bot_in)                  // TAPA: tapa::istream
{
  unsigned int top_in_bound = TOP_APPEND * STAGE_COUNT;
  unsigned int top_out_bound = TOP_APPEND * STAGE_COUNT + BOTTOM_APPEND * STAGE_COUNT;
  unsigned int bot_in_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND + BOTTOM_APPEND) * STAGE_COUNT;
  unsigned int bot_out_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + TOP_APPEND * STAGE_COUNT;
  // TAPA loop 1: k_rd from (G + 64 - 64) to bot_out_bound, k_wr from 0 to top_in_bound
  xfer<2>(source, product,
       bot_out, (GRID_COLS/WIDTH_FACTOR*PART_ROWS + TOP_APPEND * STAGE_COUNT - TOP_APPEND * STAGE_COUNT), bot_out_bound,
       top_in,  0, top_in_bound);
  // TAPA loop 2: k_rd from TOP_APPEND to top_out_bound, k_wr from (G + 64) to bot_in_bound
  xfer<3>(source, product,
       top_out, (TOP_APPEND * STAGE_COUNT), top_out_bound,
       bot_in,  (GRID_COLS/WIDTH_FACTOR*PART_ROWS + TOP_APPEND * STAGE_COUNT), bot_in_bound);

  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND) * STAGE_COUNT;
  // TAPA main loop
  xfer<4>(source, product, stream_out_0, 0, loop_bound, stream_in, (TOP_APPEND + BOTTOM_APPEND), loop_bound);
} // load function of async

// last group: sends its first row(+1 word) up (top_out), receives the last row of the group above (top_in), then main loop
void load_bot(INTERFACE_WIDTH* source,                   // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_0,            // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters,   // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& top_in,                  // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& top_out)                 // TAPA: tapa::ostream
{
  unsigned int top_in_bound = TOP_APPEND * STAGE_COUNT;
  unsigned int top_out_bound = TOP_APPEND * STAGE_COUNT + BOTTOM_APPEND * STAGE_COUNT;
  // TAPA loop 1: k_rd from TOP_APPEND to top_out_bound, k_wr from 0 to top_in_bound
  xfer<5>(source, product,
       top_out, (TOP_APPEND * STAGE_COUNT), top_out_bound,
       top_in,  0, top_in_bound);

  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND) * STAGE_COUNT;
  // TAPA main loop
  xfer<6>(source, product, stream_out_0, 0, loop_bound, stream_in, (TOP_APPEND + BOTTOM_APPEND), loop_bound);
} // load function of async

// unchanged from SASA. NOTE: i is always a multiple of STAGE_COUNT, so the if is always true: every pass reads the
// ORIGINAL source and writes product (no ping-pong; the else branch never runs). The halo rows received from the
// neighbours are written into product and never read back. Kept as SASA has it.
void inter_kernel_top(INTERFACE_WIDTH* source,           // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_source,       // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters,   // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& bot_out,
  hls::stream<INTERFACE_WIDTH>& bot_in)
{
  for (int i = 0; i < iters; i+=STAGE_COUNT) {
    if (i % STAGE_COUNT == 0) {
    	load_top(source, product, stream_out_source, stream_in, iters - i, bot_out, bot_in);
    }
    else {
    	load_top(product, source, stream_out_source, stream_in, iters - i, bot_out, bot_in);
    }
  }
}
void inter_kernel_center(INTERFACE_WIDTH* source,        // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_source,       // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters,   // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& top_in,
  hls::stream<INTERFACE_WIDTH>& top_out,
  hls::stream<INTERFACE_WIDTH>& bot_out,
  hls::stream<INTERFACE_WIDTH>& bot_in)
{
  for (int i = 0; i < iters; i+=STAGE_COUNT) {
    if (i % STAGE_COUNT == 0) {
    	load_center(source, product, stream_out_source, stream_in, iters - i, top_in, top_out, bot_out, bot_in);
    }
    else {
    	load_center(product, source, stream_out_source, stream_in, iters - i, top_in, top_out, bot_out, bot_in);
    }
  }
}
void inter_kernel_bot(INTERFACE_WIDTH* source,           // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_source,       // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters,   // TAPA: tapa::istream
  hls::stream<INTERFACE_WIDTH>& top_in,
  hls::stream<INTERFACE_WIDTH>& top_out)
{
  for (int i = 0; i < iters; i+=STAGE_COUNT) {
    if (i % STAGE_COUNT == 0) {
    	load_bot(source, product, stream_out_source, stream_in, iters - i, top_in, top_out);
    }
    else {
    	load_bot(product, source, stream_out_source, stream_in, iters - i, top_in, top_out);
    }
  }
}


// ---------------- 3-SLR split: the kernel-boundary links of the group chain ----------------
// Per pass a group sends 64 words down (bot_out, loop 1) and 65 words up (top_out, loop 2); the kernel does
// iters passes, so a boundary link carries exactly 64*iters (down) or 65*iters (up) words.
// to_axis / from_axis only change the type ap_uint<512> <-> ap_axiu<512,0,0,0> (what v++ stream_connect needs).
typedef ap_axiu<DWIDTH, 0, 0, 0> axis_t;
#define DOWN_PER_PASS (TOP_APPEND * STAGE_COUNT)       // 64 words per pass (bot_out -> top_in)
#define UP_PER_PASS   (BOTTOM_APPEND * STAGE_COUNT)    // 65 words per pass (top_out -> bot_in)

static void to_axis(hls::stream<INTERFACE_WIDTH>& in, hls::stream<axis_t>& out, uint32_t iters, unsigned int per_pass)
{
  uint32_t n = iters * per_pass;
  TO_AXIS:
  for (uint32_t i = 0; i < n; i++) {
    // style=flp (flushable): the default pipeline stalls ALL its stages while a read waits, so the last word of a
    // pass stayed inside the pipeline until the next pass's first word arrived -> the neighbour group waited for
    // it forever (hw_emu 720x1024, N>=2). flp lets the words already read leave while the next read waits.
    #pragma HLS pipeline II=1 style=flp
    axis_t v;
    v.data = sread(in);
    v.keep = -1;
    v.strb = -1;
    v.last = (i == n - 1);
    out.write(v);
  }
}

static void from_axis(hls::stream<axis_t>& in, hls::stream<INTERFACE_WIDTH>& out, uint32_t iters, unsigned int per_pass)
{
  uint32_t n = iters * per_pass;
  FROM_AXIS:
  for (uint32_t i = 0; i < n; i++) {
    #pragma HLS pipeline II=1 style=flp   // flushable, see to_axis
    axis_t v = sread(in);
    out.write(v.data);
  }
}


// groups 0..4 (SLR0): top, center x4. Group 4 talks to group 5 (unikernel_mid) through down_out / up_in.
void unikernel_top(INTERFACE_WIDTH* source_0,               // TAPA: tapa::mmap
  INTERFACE_WIDTH* product_0, INTERFACE_WIDTH* source_1,
  INTERFACE_WIDTH* product_1, INTERFACE_WIDTH* source_2,
  INTERFACE_WIDTH* product_2, INTERFACE_WIDTH* source_3,
  INTERFACE_WIDTH* product_3, INTERFACE_WIDTH* source_4,
  INTERFACE_WIDTH* product_4,
  uint32_t iters,
  hls::stream<axis_t>& down_out,
  hls::stream<axis_t>& up_in)
{
  #pragma HLS INTERFACE m_axi port=source_0  bundle=gmem0 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_0 bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_1  bundle=gmem2 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_1 bundle=gmem3 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_2  bundle=gmem4 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_2 bundle=gmem5 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_3  bundle=gmem6 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_3 bundle=gmem7 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_4  bundle=gmem8 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_4 bundle=gmem9 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE axis port=down_out
  #pragma HLS INTERFACE axis port=up_in
  #pragma HLS INTERFACE s_axilite port=iters
  #pragma HLS INTERFACE s_axilite port=return
  // block-level control: Vitis default ap_ctrl_chain (as the K=4 Spatial_S build that works on the board).
  // ap_ctrl_hs (1st 3-SLR build) hung on the board after the halo exchange, in every group.

  // TAPA: tapa::stream<INTERFACE_WIDTH, 3>
  hls::stream<INTERFACE_WIDTH> k_wr_0;
  hls::stream<INTERFACE_WIDTH> k_rd_0;
  hls::stream<INTERFACE_WIDTH> k_wr_1;
  hls::stream<INTERFACE_WIDTH> k_rd_1;
  hls::stream<INTERFACE_WIDTH> k_wr_2;
  hls::stream<INTERFACE_WIDTH> k_rd_2;
  hls::stream<INTERFACE_WIDTH> k_wr_3;
  hls::stream<INTERFACE_WIDTH> k_rd_3;
  hls::stream<INTERFACE_WIDTH> k_wr_4;
  hls::stream<INTERFACE_WIDTH> k_rd_4;
  hls::stream<INTERFACE_WIDTH> down_0;
  hls::stream<INTERFACE_WIDTH> up_0;
  hls::stream<INTERFACE_WIDTH> down_1;
  hls::stream<INTERFACE_WIDTH> up_1;
  hls::stream<INTERFACE_WIDTH> down_2;
  hls::stream<INTERFACE_WIDTH> up_2;
  hls::stream<INTERFACE_WIDTH> down_3;
  hls::stream<INTERFACE_WIDTH> up_3;
  hls::stream<INTERFACE_WIDTH> x_down;
  hls::stream<INTERFACE_WIDTH> x_up;
  #pragma HLS STREAM variable=k_wr_0 depth=3
  #pragma HLS STREAM variable=k_rd_0 depth=3
  #pragma HLS STREAM variable=k_wr_1 depth=3
  #pragma HLS STREAM variable=k_rd_1 depth=3
  #pragma HLS STREAM variable=k_wr_2 depth=3
  #pragma HLS STREAM variable=k_rd_2 depth=3
  #pragma HLS STREAM variable=k_wr_3 depth=3
  #pragma HLS STREAM variable=k_rd_3 depth=3
  #pragma HLS STREAM variable=k_wr_4 depth=3
  #pragma HLS STREAM variable=k_rd_4 depth=3
  #pragma HLS STREAM variable=down_0 depth=3
  #pragma HLS STREAM variable=up_0 depth=3
  #pragma HLS STREAM variable=down_1 depth=3
  #pragma HLS STREAM variable=up_1 depth=3
  #pragma HLS STREAM variable=down_2 depth=3
  #pragma HLS STREAM variable=up_2 depth=3
  #pragma HLS STREAM variable=down_3 depth=3
  #pragma HLS STREAM variable=up_3 depth=3
  #pragma HLS STREAM variable=x_down depth=3
  #pragma HLS STREAM variable=x_up depth=3

#ifdef __SYNTHESIS__
  #pragma HLS DATAFLOW                                 // TAPA: tapa::task().invoke(...)
  inter_kernel_top(source_0, product_0, k_wr_0, k_rd_0, iters, down_0, up_0);
  JACOBI2D(k_wr_0, k_rd_0, iters);
  inter_kernel_center(source_1, product_1, k_wr_1, k_rd_1, iters, down_0, up_0, down_1, up_1);
  JACOBI2D(k_wr_1, k_rd_1, iters);
  inter_kernel_center(source_2, product_2, k_wr_2, k_rd_2, iters, down_1, up_1, down_2, up_2);
  JACOBI2D(k_wr_2, k_rd_2, iters);
  inter_kernel_center(source_3, product_3, k_wr_3, k_rd_3, iters, down_2, up_2, down_3, up_3);
  JACOBI2D(k_wr_3, k_rd_3, iters);
  inter_kernel_center(source_4, product_4, k_wr_4, k_rd_4, iters, down_3, up_3, x_down, x_up);
  JACOBI2D(k_wr_4, k_rd_4, iters);
  to_axis(x_down, down_out, iters, DOWN_PER_PASS);
  from_axis(up_in, x_up, iters, UP_PER_PASS);
#else
  // csim: the same calls as threads (they talk to each other in both directions, so they must run at the same time)
  std::thread t[12] = {
    std::thread(inter_kernel_top, source_0, product_0, std::ref(k_wr_0), std::ref(k_rd_0), iters, std::ref(down_0), std::ref(up_0)),
    std::thread(JACOBI2D, std::ref(k_wr_0), std::ref(k_rd_0), (int)iters),
    std::thread(inter_kernel_center, source_1, product_1, std::ref(k_wr_1), std::ref(k_rd_1), iters, std::ref(down_0), std::ref(up_0), std::ref(down_1), std::ref(up_1)),
    std::thread(JACOBI2D, std::ref(k_wr_1), std::ref(k_rd_1), (int)iters),
    std::thread(inter_kernel_center, source_2, product_2, std::ref(k_wr_2), std::ref(k_rd_2), iters, std::ref(down_1), std::ref(up_1), std::ref(down_2), std::ref(up_2)),
    std::thread(JACOBI2D, std::ref(k_wr_2), std::ref(k_rd_2), (int)iters),
    std::thread(inter_kernel_center, source_3, product_3, std::ref(k_wr_3), std::ref(k_rd_3), iters, std::ref(down_2), std::ref(up_2), std::ref(down_3), std::ref(up_3)),
    std::thread(JACOBI2D, std::ref(k_wr_3), std::ref(k_rd_3), (int)iters),
    std::thread(inter_kernel_center, source_4, product_4, std::ref(k_wr_4), std::ref(k_rd_4), iters, std::ref(down_3), std::ref(up_3), std::ref(x_down), std::ref(x_up)),
    std::thread(JACOBI2D, std::ref(k_wr_4), std::ref(k_rd_4), (int)iters),
    std::thread(to_axis, std::ref(x_down), std::ref(down_out), iters, DOWN_PER_PASS),
    std::thread(from_axis, std::ref(up_in), std::ref(x_up), iters, UP_PER_PASS) };
  for (auto& x : t) x.join();
#endif
}

// groups 5..9 (SLR1): center x5. Group 5 talks to group 4 through top_in / top_out, group 9 to group 10 through bot_out / bot_in.
void unikernel_mid(INTERFACE_WIDTH* source_0,               // TAPA: tapa::mmap
  INTERFACE_WIDTH* product_0, INTERFACE_WIDTH* source_1,
  INTERFACE_WIDTH* product_1, INTERFACE_WIDTH* source_2,
  INTERFACE_WIDTH* product_2, INTERFACE_WIDTH* source_3,
  INTERFACE_WIDTH* product_3, INTERFACE_WIDTH* source_4,
  INTERFACE_WIDTH* product_4,
  uint32_t iters,
  hls::stream<axis_t>& top_in,
  hls::stream<axis_t>& top_out,
  hls::stream<axis_t>& bot_out,
  hls::stream<axis_t>& bot_in)
{
  #pragma HLS INTERFACE m_axi port=source_0  bundle=gmem0 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_0 bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_1  bundle=gmem2 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_1 bundle=gmem3 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_2  bundle=gmem4 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_2 bundle=gmem5 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_3  bundle=gmem6 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_3 bundle=gmem7 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_4  bundle=gmem8 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_4 bundle=gmem9 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE axis port=top_in
  #pragma HLS INTERFACE axis port=top_out
  #pragma HLS INTERFACE axis port=bot_out
  #pragma HLS INTERFACE axis port=bot_in
  #pragma HLS INTERFACE s_axilite port=iters
  #pragma HLS INTERFACE s_axilite port=return
  // block-level control: Vitis default ap_ctrl_chain (as the K=4 Spatial_S build that works on the board).
  // ap_ctrl_hs (1st 3-SLR build) hung on the board after the halo exchange, in every group.

  // TAPA: tapa::stream<INTERFACE_WIDTH, 3>
  hls::stream<INTERFACE_WIDTH> k_wr_0;
  hls::stream<INTERFACE_WIDTH> k_rd_0;
  hls::stream<INTERFACE_WIDTH> k_wr_1;
  hls::stream<INTERFACE_WIDTH> k_rd_1;
  hls::stream<INTERFACE_WIDTH> k_wr_2;
  hls::stream<INTERFACE_WIDTH> k_rd_2;
  hls::stream<INTERFACE_WIDTH> k_wr_3;
  hls::stream<INTERFACE_WIDTH> k_rd_3;
  hls::stream<INTERFACE_WIDTH> k_wr_4;
  hls::stream<INTERFACE_WIDTH> k_rd_4;
  hls::stream<INTERFACE_WIDTH> down_0;
  hls::stream<INTERFACE_WIDTH> up_0;
  hls::stream<INTERFACE_WIDTH> down_1;
  hls::stream<INTERFACE_WIDTH> up_1;
  hls::stream<INTERFACE_WIDTH> down_2;
  hls::stream<INTERFACE_WIDTH> up_2;
  hls::stream<INTERFACE_WIDTH> down_3;
  hls::stream<INTERFACE_WIDTH> up_3;
  hls::stream<INTERFACE_WIDTH> x_tin;
  hls::stream<INTERFACE_WIDTH> x_tout;
  hls::stream<INTERFACE_WIDTH> x_bout;
  hls::stream<INTERFACE_WIDTH> x_bin;
  #pragma HLS STREAM variable=k_wr_0 depth=3
  #pragma HLS STREAM variable=k_rd_0 depth=3
  #pragma HLS STREAM variable=k_wr_1 depth=3
  #pragma HLS STREAM variable=k_rd_1 depth=3
  #pragma HLS STREAM variable=k_wr_2 depth=3
  #pragma HLS STREAM variable=k_rd_2 depth=3
  #pragma HLS STREAM variable=k_wr_3 depth=3
  #pragma HLS STREAM variable=k_rd_3 depth=3
  #pragma HLS STREAM variable=k_wr_4 depth=3
  #pragma HLS STREAM variable=k_rd_4 depth=3
  #pragma HLS STREAM variable=down_0 depth=3
  #pragma HLS STREAM variable=up_0 depth=3
  #pragma HLS STREAM variable=down_1 depth=3
  #pragma HLS STREAM variable=up_1 depth=3
  #pragma HLS STREAM variable=down_2 depth=3
  #pragma HLS STREAM variable=up_2 depth=3
  #pragma HLS STREAM variable=down_3 depth=3
  #pragma HLS STREAM variable=up_3 depth=3
  #pragma HLS STREAM variable=x_tin depth=3
  #pragma HLS STREAM variable=x_tout depth=3
  #pragma HLS STREAM variable=x_bout depth=3
  #pragma HLS STREAM variable=x_bin depth=3

#ifdef __SYNTHESIS__
  #pragma HLS DATAFLOW                                 // TAPA: tapa::task().invoke(...)
  inter_kernel_center(source_0, product_0, k_wr_0, k_rd_0, iters, x_tin, x_tout, down_0, up_0);
  JACOBI2D(k_wr_0, k_rd_0, iters);
  inter_kernel_center(source_1, product_1, k_wr_1, k_rd_1, iters, down_0, up_0, down_1, up_1);
  JACOBI2D(k_wr_1, k_rd_1, iters);
  inter_kernel_center(source_2, product_2, k_wr_2, k_rd_2, iters, down_1, up_1, down_2, up_2);
  JACOBI2D(k_wr_2, k_rd_2, iters);
  inter_kernel_center(source_3, product_3, k_wr_3, k_rd_3, iters, down_2, up_2, down_3, up_3);
  JACOBI2D(k_wr_3, k_rd_3, iters);
  inter_kernel_center(source_4, product_4, k_wr_4, k_rd_4, iters, down_3, up_3, x_bout, x_bin);
  JACOBI2D(k_wr_4, k_rd_4, iters);
  from_axis(top_in, x_tin, iters, DOWN_PER_PASS);
  to_axis(x_tout, top_out, iters, UP_PER_PASS);
  to_axis(x_bout, bot_out, iters, DOWN_PER_PASS);
  from_axis(bot_in, x_bin, iters, UP_PER_PASS);
#else
  // csim: the same calls as threads (they talk to each other in both directions, so they must run at the same time)
  std::thread t[14] = {
    std::thread(inter_kernel_center, source_0, product_0, std::ref(k_wr_0), std::ref(k_rd_0), iters, std::ref(x_tin), std::ref(x_tout), std::ref(down_0), std::ref(up_0)),
    std::thread(JACOBI2D, std::ref(k_wr_0), std::ref(k_rd_0), (int)iters),
    std::thread(inter_kernel_center, source_1, product_1, std::ref(k_wr_1), std::ref(k_rd_1), iters, std::ref(down_0), std::ref(up_0), std::ref(down_1), std::ref(up_1)),
    std::thread(JACOBI2D, std::ref(k_wr_1), std::ref(k_rd_1), (int)iters),
    std::thread(inter_kernel_center, source_2, product_2, std::ref(k_wr_2), std::ref(k_rd_2), iters, std::ref(down_1), std::ref(up_1), std::ref(down_2), std::ref(up_2)),
    std::thread(JACOBI2D, std::ref(k_wr_2), std::ref(k_rd_2), (int)iters),
    std::thread(inter_kernel_center, source_3, product_3, std::ref(k_wr_3), std::ref(k_rd_3), iters, std::ref(down_2), std::ref(up_2), std::ref(down_3), std::ref(up_3)),
    std::thread(JACOBI2D, std::ref(k_wr_3), std::ref(k_rd_3), (int)iters),
    std::thread(inter_kernel_center, source_4, product_4, std::ref(k_wr_4), std::ref(k_rd_4), iters, std::ref(down_3), std::ref(up_3), std::ref(x_bout), std::ref(x_bin)),
    std::thread(JACOBI2D, std::ref(k_wr_4), std::ref(k_rd_4), (int)iters),
    std::thread(from_axis, std::ref(top_in), std::ref(x_tin), iters, DOWN_PER_PASS),
    std::thread(to_axis, std::ref(x_tout), std::ref(top_out), iters, UP_PER_PASS),
    std::thread(to_axis, std::ref(x_bout), std::ref(bot_out), iters, DOWN_PER_PASS),
    std::thread(from_axis, std::ref(bot_in), std::ref(x_bin), iters, UP_PER_PASS) };
  for (auto& x : t) x.join();
#endif
}

// groups 10..14 (SLR2): center x4, bot. Group 10 talks to group 9 (unikernel_mid) through top_in / top_out.
void unikernel_bot(INTERFACE_WIDTH* source_0,               // TAPA: tapa::mmap
  INTERFACE_WIDTH* product_0, INTERFACE_WIDTH* source_1,
  INTERFACE_WIDTH* product_1, INTERFACE_WIDTH* source_2,
  INTERFACE_WIDTH* product_2, INTERFACE_WIDTH* source_3,
  INTERFACE_WIDTH* product_3, INTERFACE_WIDTH* source_4,
  INTERFACE_WIDTH* product_4,
  uint32_t iters,
  hls::stream<axis_t>& top_in,
  hls::stream<axis_t>& top_out)
{
  #pragma HLS INTERFACE m_axi port=source_0  bundle=gmem0 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_0 bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_1  bundle=gmem2 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_1 bundle=gmem3 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_2  bundle=gmem4 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_2 bundle=gmem5 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_3  bundle=gmem6 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_3 bundle=gmem7 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_4  bundle=gmem8 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_4 bundle=gmem9 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE axis port=top_in
  #pragma HLS INTERFACE axis port=top_out
  #pragma HLS INTERFACE s_axilite port=iters
  #pragma HLS INTERFACE s_axilite port=return
  // block-level control: Vitis default ap_ctrl_chain (as the K=4 Spatial_S build that works on the board).
  // ap_ctrl_hs (1st 3-SLR build) hung on the board after the halo exchange, in every group.

  // TAPA: tapa::stream<INTERFACE_WIDTH, 3>
  hls::stream<INTERFACE_WIDTH> k_wr_0;
  hls::stream<INTERFACE_WIDTH> k_rd_0;
  hls::stream<INTERFACE_WIDTH> k_wr_1;
  hls::stream<INTERFACE_WIDTH> k_rd_1;
  hls::stream<INTERFACE_WIDTH> k_wr_2;
  hls::stream<INTERFACE_WIDTH> k_rd_2;
  hls::stream<INTERFACE_WIDTH> k_wr_3;
  hls::stream<INTERFACE_WIDTH> k_rd_3;
  hls::stream<INTERFACE_WIDTH> k_wr_4;
  hls::stream<INTERFACE_WIDTH> k_rd_4;
  hls::stream<INTERFACE_WIDTH> down_0;
  hls::stream<INTERFACE_WIDTH> up_0;
  hls::stream<INTERFACE_WIDTH> down_1;
  hls::stream<INTERFACE_WIDTH> up_1;
  hls::stream<INTERFACE_WIDTH> down_2;
  hls::stream<INTERFACE_WIDTH> up_2;
  hls::stream<INTERFACE_WIDTH> down_3;
  hls::stream<INTERFACE_WIDTH> up_3;
  hls::stream<INTERFACE_WIDTH> x_tin;
  hls::stream<INTERFACE_WIDTH> x_tout;
  #pragma HLS STREAM variable=k_wr_0 depth=3
  #pragma HLS STREAM variable=k_rd_0 depth=3
  #pragma HLS STREAM variable=k_wr_1 depth=3
  #pragma HLS STREAM variable=k_rd_1 depth=3
  #pragma HLS STREAM variable=k_wr_2 depth=3
  #pragma HLS STREAM variable=k_rd_2 depth=3
  #pragma HLS STREAM variable=k_wr_3 depth=3
  #pragma HLS STREAM variable=k_rd_3 depth=3
  #pragma HLS STREAM variable=k_wr_4 depth=3
  #pragma HLS STREAM variable=k_rd_4 depth=3
  #pragma HLS STREAM variable=down_0 depth=3
  #pragma HLS STREAM variable=up_0 depth=3
  #pragma HLS STREAM variable=down_1 depth=3
  #pragma HLS STREAM variable=up_1 depth=3
  #pragma HLS STREAM variable=down_2 depth=3
  #pragma HLS STREAM variable=up_2 depth=3
  #pragma HLS STREAM variable=down_3 depth=3
  #pragma HLS STREAM variable=up_3 depth=3
  #pragma HLS STREAM variable=x_tin depth=3
  #pragma HLS STREAM variable=x_tout depth=3

#ifdef __SYNTHESIS__
  #pragma HLS DATAFLOW                                 // TAPA: tapa::task().invoke(...)
  inter_kernel_center(source_0, product_0, k_wr_0, k_rd_0, iters, x_tin, x_tout, down_0, up_0);
  JACOBI2D(k_wr_0, k_rd_0, iters);
  inter_kernel_center(source_1, product_1, k_wr_1, k_rd_1, iters, down_0, up_0, down_1, up_1);
  JACOBI2D(k_wr_1, k_rd_1, iters);
  inter_kernel_center(source_2, product_2, k_wr_2, k_rd_2, iters, down_1, up_1, down_2, up_2);
  JACOBI2D(k_wr_2, k_rd_2, iters);
  inter_kernel_center(source_3, product_3, k_wr_3, k_rd_3, iters, down_2, up_2, down_3, up_3);
  JACOBI2D(k_wr_3, k_rd_3, iters);
  inter_kernel_bot(source_4, product_4, k_wr_4, k_rd_4, iters, down_3, up_3);
  JACOBI2D(k_wr_4, k_rd_4, iters);
  from_axis(top_in, x_tin, iters, DOWN_PER_PASS);
  to_axis(x_tout, top_out, iters, UP_PER_PASS);
#else
  // csim: the same calls as threads (they talk to each other in both directions, so they must run at the same time)
  std::thread t[12] = {
    std::thread(inter_kernel_center, source_0, product_0, std::ref(k_wr_0), std::ref(k_rd_0), iters, std::ref(x_tin), std::ref(x_tout), std::ref(down_0), std::ref(up_0)),
    std::thread(JACOBI2D, std::ref(k_wr_0), std::ref(k_rd_0), (int)iters),
    std::thread(inter_kernel_center, source_1, product_1, std::ref(k_wr_1), std::ref(k_rd_1), iters, std::ref(down_0), std::ref(up_0), std::ref(down_1), std::ref(up_1)),
    std::thread(JACOBI2D, std::ref(k_wr_1), std::ref(k_rd_1), (int)iters),
    std::thread(inter_kernel_center, source_2, product_2, std::ref(k_wr_2), std::ref(k_rd_2), iters, std::ref(down_1), std::ref(up_1), std::ref(down_2), std::ref(up_2)),
    std::thread(JACOBI2D, std::ref(k_wr_2), std::ref(k_rd_2), (int)iters),
    std::thread(inter_kernel_center, source_3, product_3, std::ref(k_wr_3), std::ref(k_rd_3), iters, std::ref(down_2), std::ref(up_2), std::ref(down_3), std::ref(up_3)),
    std::thread(JACOBI2D, std::ref(k_wr_3), std::ref(k_rd_3), (int)iters),
    std::thread(inter_kernel_bot, source_4, product_4, std::ref(k_wr_4), std::ref(k_rd_4), iters, std::ref(down_3), std::ref(up_3)),
    std::thread(JACOBI2D, std::ref(k_wr_4), std::ref(k_rd_4), (int)iters),
    std::thread(from_axis, std::ref(top_in), std::ref(x_tin), iters, DOWN_PER_PASS),
    std::thread(to_axis, std::ref(x_tout), std::ref(top_out), iters, UP_PER_PASS) };
  for (auto& x : t) x.join();
#endif
}
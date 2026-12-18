// unikernel.cpp — Vitis HLS port of the SASA codegen output (TAPA) for JACOBI2D Spatial_R
// (COUNT=15, REPEAT=1, BOARDER=overlap). Generated file: spatial_r15_codegen_tapa/unikernel.cpp.
// Ported 1:1, SASA behaviour kept EXACTLY (also the missing ping-pong, see inter_kernel). Changes, all marked "TAPA:":
//   tapa::istream/ostream/stream  -> hls::stream (+ STREAM depth pragma, same depth 3)
//   tapa::mmap / async_mmap       -> m_axi pointer (one bundle per buffer)
//   load(): one TAPA loop doing reads and writes together (try_write/empty/full) -> 2 processes in a DATAFLOW
//           region, load_rd || load_wr, same addresses, same counts, returns when all writes are done
//   tapa::task().invoke(...)      -> #pragma HLS DATAFLOW with the same processes
//   3-SLR: SASA's ONE kernel with 15 groups -> ONE kernel with GROUPS_PER_CU=5 groups, instantiated 3 times
//          (one CU per SLR, system.cfg), because v++ places whole kernels in SLRs (TAPA places tasks).
//          Each group's code (inter_kernel + JACOBI2D) is unchanged.
//   csim only: the processes run as threads (as in TAPA's software simulation) and sread() waits for data.
#include <hls_stream.h>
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
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iter_idx-1); i++) {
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

// TAPA load(): ONE loop that issues the reads (addresses 0 .. loop_bound-1 of source) and the writes
// (addresses TOP_APPEND+BOTTOM_APPEND .. loop_bound-1 of product) at the same time, and returns when every
// write is acknowledged (k_wr_resp == loop_bound).
// HLS: the same two jobs as 2 processes of a DATAFLOW region. The region returns only when both are done
// (load_wr waits for the write responses), so the next pass starts after this one, as in TAPA.
static void load_rd(INTERFACE_WIDTH* source, hls::stream<INTERFACE_WIDTH>& stream_out_0, uint32_t iters)
{
  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters-1) + TOP_APPEND + BOTTOM_APPEND;
  LOAD_RD:
  for (unsigned int k_rd = 0; k_rd < loop_bound; k_rd++) {
    #pragma HLS pipeline II=1
    stream_out_0.write(source[k_rd]);
  }
}

static void load_wr(INTERFACE_WIDTH* product, hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters)
{
  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters-1) + TOP_APPEND + BOTTOM_APPEND;
  LOAD_WR:
  for (unsigned int k_wr = (TOP_APPEND + BOTTOM_APPEND); k_wr < loop_bound; k_wr++) {   // SASA: writes start at 129
    #pragma HLS pipeline II=1
    product[k_wr] = sread(stream_in);
  }
}

void load(INTERFACE_WIDTH* source,                       // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_0,            // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters)   // TAPA: tapa::istream
{
  #pragma HLS DATAFLOW
  load_rd(source, stream_out_0, iters);
  load_wr(product, stream_in, iters);
} // load function of async

void inter_kernel(INTERFACE_WIDTH* source,               // TAPA: tapa::async_mmap&
  INTERFACE_WIDTH* product,                              // TAPA: tapa::async_mmap&
  hls::stream<INTERFACE_WIDTH>& stream_out_source,       // TAPA: tapa::ostream
  hls::stream<INTERFACE_WIDTH>& stream_in, uint32_t iters)   // TAPA: tapa::istream
{
  // unchanged from SASA. NOTE: i is always a multiple of STAGE_COUNT, so the if is always true: every pass reads
  // the ORIGINAL source and writes product (no ping-pong; the else branch never runs). Kept as SASA has it.
  for (int i = 0; i < iters; i+=STAGE_COUNT) {
    if (i % STAGE_COUNT == 0) {
    	load(source, product, stream_out_source, stream_in, iters - i);
    }
    else {
    	load(product, source, stream_out_source, stream_in, iters - i);
    }
  }
}

// the 5 groups of one CU (local index g = 0..4; global group = CU*5 + g, see host.cpp / system.cfg)
void unikernel(INTERFACE_WIDTH* source_0,               // TAPA: tapa::mmap
  INTERFACE_WIDTH* product_0, INTERFACE_WIDTH* source_1,
  INTERFACE_WIDTH* product_1, INTERFACE_WIDTH* source_2,
  INTERFACE_WIDTH* product_2, INTERFACE_WIDTH* source_3,
  INTERFACE_WIDTH* product_3, INTERFACE_WIDTH* source_4,
  INTERFACE_WIDTH* product_4,
  uint32_t iters)
{
  #pragma HLS INTERFACE m_axi port=source_0   bundle=gmem0 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_0  bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_1   bundle=gmem2 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_1  bundle=gmem3 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_2   bundle=gmem4 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_2  bundle=gmem5 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_3   bundle=gmem6 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_3  bundle=gmem7 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=source_4   bundle=gmem8 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_4  bundle=gmem9 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE s_axilite port=iters
  #pragma HLS INTERFACE s_axilite port=return
  // block-level control: ap_ctrl_hs instead of the Vitis default ap_ctrl_chain. With ap_ctrl_chain the kernel
  // waits for ap_continue (written by the XRT scheduler) after ap_done; with ap_ctrl_hs it does not. Test for
  // the extra 1-3 us of the first-started CU at N=1 (data path unchanged).
  #pragma HLS INTERFACE ap_ctrl_hs port=return

  hls::stream<INTERFACE_WIDTH> k_wr_0;                 // TAPA: tapa::stream<INTERFACE_WIDTH, 3>
  hls::stream<INTERFACE_WIDTH> k_rd_0;
  hls::stream<INTERFACE_WIDTH> k_wr_1;
  hls::stream<INTERFACE_WIDTH> k_rd_1;
  hls::stream<INTERFACE_WIDTH> k_wr_2;
  hls::stream<INTERFACE_WIDTH> k_rd_2;
  hls::stream<INTERFACE_WIDTH> k_wr_3;
  hls::stream<INTERFACE_WIDTH> k_rd_3;
  hls::stream<INTERFACE_WIDTH> k_wr_4;
  hls::stream<INTERFACE_WIDTH> k_rd_4;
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

#ifdef __SYNTHESIS__
  #pragma HLS DATAFLOW                                 // TAPA: tapa::task().invoke(...)
  inter_kernel(source_0, product_0, k_wr_0, k_rd_0, iters);
  JACOBI2D(k_wr_0, k_rd_0, iters);
  inter_kernel(source_1, product_1, k_wr_1, k_rd_1, iters);
  JACOBI2D(k_wr_1, k_rd_1, iters);
  inter_kernel(source_2, product_2, k_wr_2, k_rd_2, iters);
  JACOBI2D(k_wr_2, k_rd_2, iters);
  inter_kernel(source_3, product_3, k_wr_3, k_rd_3, iters);
  JACOBI2D(k_wr_3, k_rd_3, iters);
  inter_kernel(source_4, product_4, k_wr_4, k_rd_4, iters);
  JACOBI2D(k_wr_4, k_rd_4, iters);
#else
  // csim: same 10 calls, as threads (inter_kernel and JACOBI2D talk in both directions, so they must run
  // at the same time; Vitis csim would run them one after the other)
  std::thread t[10] = {
    std::thread(inter_kernel, source_0, product_0, std::ref(k_wr_0), std::ref(k_rd_0), iters),
    std::thread(JACOBI2D, std::ref(k_wr_0), std::ref(k_rd_0), (int)iters),
    std::thread(inter_kernel, source_1, product_1, std::ref(k_wr_1), std::ref(k_rd_1), iters),
    std::thread(JACOBI2D, std::ref(k_wr_1), std::ref(k_rd_1), (int)iters),
    std::thread(inter_kernel, source_2, product_2, std::ref(k_wr_2), std::ref(k_rd_2), iters),
    std::thread(JACOBI2D, std::ref(k_wr_2), std::ref(k_rd_2), (int)iters),
    std::thread(inter_kernel, source_3, product_3, std::ref(k_wr_3), std::ref(k_rd_3), iters),
    std::thread(JACOBI2D, std::ref(k_wr_3), std::ref(k_rd_3), (int)iters),
    std::thread(inter_kernel, source_4, product_4, std::ref(k_wr_4), std::ref(k_rd_4), iters),
    std::thread(JACOBI2D, std::ref(k_wr_4), std::ref(k_rd_4), (int)iters) };
  for (auto& x : t) x.join();
#endif
}
// unikernel.cpp — plain Vitis HLS port of the SASA JACOBI2D Temporal design, ITERATE=4.
//   DSL: COUNT:1  REPEAT:4  ITERATE:4  BOARDER:overlap   (720x1024)
//
// This is the TAPA-generated 4-PE temporal chain translated to plain HLS (NO TAPA):
//   * JACOBI2D_start/_mid/_end : copied byte-for-byte from the generated code; only the two
//     stream ports (tapa::istream/ostream -> hls::stream) and the <</>> operators (-> .write()/.read())
//     were changed. The compute, the halo-shrinking MAJOR_LOOP bound and the `skip` identity
//     passthrough are UNCHANGED (the codegen did the halo arithmetic).
//   * JACOBI2D (the chain)     : tapa::task().invoke(start,mid,mid,end) -> an HLS DATAFLOW region.
//   * inter_kernel + load      : since iters == ITERATION == STAGE_COUNT (=4), inter_kernel runs ONE
//     pass (no ping-pong), so load degenerates to a plain burst read + burst write. Translated to
//     hls::burst_maxi (read loop_bound words, write GRID words).
//
// Build with ITERATION=4 and run with iters=4 (the design's native point = Temporal iteration=4).
#include <hls_stream.h>
#include "hls_burst_maxi.h"
#include "math.h"
#include "JACOBI2D.h"

static float JACOBI2D_stencil_kernel(float source_0_1, float source_0_0,
  float source_m1_0, float source_0_m1, float source_1_0)
{
  return ((source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0) / (float)5);
}

// ===================== PE stage 0 (start) =====================
void JACOBI2D_start(hls::stream<INTERFACE_WIDTH>& source,
  hls::stream<INTERFACE_WIDTH>& product, int iters, int stage_num)
{
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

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

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters - iter_idx - stage_num - 1); i++) {
      #pragma HLS pipeline II=1
      INTERFACE_WIDTH out_temp;
      COMPUTE_LOOP:
      for (int k = 0; k < PARA_FACTOR; k++) {
        #pragma HLS unroll
        float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR], source_1_0[PARA_FACTOR];
        #pragma HLS array_partition variable=source_0_1 complete dim=0
        #pragma HLS array_partition variable=source_0_0 complete dim=0
        #pragma HLS array_partition variable=source_m1_0 complete dim=0
        #pragma HLS array_partition variable=source_0_m1 complete dim=0
        #pragma HLS array_partition variable=source_1_0 complete dim=0

        unsigned int idx_k = k << 5;
        uint32_t temp_source_0_1 = (k<15)?source_block_0.range(idx_k + 63, idx_k + 32) : source_block_1.range(idx_k + -449, idx_k + -480);
        source_0_1[k] = *((float*)(&temp_source_0_1));
        uint32_t temp_source_0_0 = source_block_0.range(idx_k+31, idx_k);
        source_0_0[k] = *((float*)(&temp_source_0_0));
        uint32_t temp_source_m1_0 = source_block_m64.range(idx_k+31, idx_k);
        source_m1_0[k] = *((float*)(&temp_source_m1_0));
        uint32_t temp_source_0_m1 = (k<1)?source_block_m1.range(idx_k + 511, idx_k + 480) : source_block_0.range(idx_k + -1, idx_k + -32);
        source_0_m1[k] = *((float*)(&temp_source_0_m1));
        uint32_t temp_source_1_0 = source_block_64.range(idx_k+31, idx_k);
        source_1_0[k] = *((float*)(&temp_source_1_0));

        float result = skip?source_m1_0[k]:JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_0_m1[k], source_1_0[k]);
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

    INTERFACE_WIDTH popout;
    while(!source_stream_m63_to_m2.empty()){ popout = source_stream_m63_to_m2.read(); }
    while(!source_stream_2_to_63.empty()){ popout = source_stream_2_to_63.read(); }
  }
}

// ===================== PE stage middle (mid) =====================
void JACOBI2D_mid(hls::stream<INTERFACE_WIDTH>& source,
  hls::stream<INTERFACE_WIDTH>& product, int iters, int stage_num)
{
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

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

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters - iter_idx - stage_num - 1); i++) {
      #pragma HLS pipeline II=1
      INTERFACE_WIDTH out_temp;
      COMPUTE_LOOP:
      for (int k = 0; k < PARA_FACTOR; k++) {
        #pragma HLS unroll
        float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR], source_1_0[PARA_FACTOR];
        #pragma HLS array_partition variable=source_0_1 complete dim=0
        #pragma HLS array_partition variable=source_0_0 complete dim=0
        #pragma HLS array_partition variable=source_m1_0 complete dim=0
        #pragma HLS array_partition variable=source_0_m1 complete dim=0
        #pragma HLS array_partition variable=source_1_0 complete dim=0

        unsigned int idx_k = k << 5;
        uint32_t temp_source_0_1 = (k<15)?source_block_0.range(idx_k + 63, idx_k + 32) : source_block_1.range(idx_k + -449, idx_k + -480);
        source_0_1[k] = *((float*)(&temp_source_0_1));
        uint32_t temp_source_0_0 = source_block_0.range(idx_k+31, idx_k);
        source_0_0[k] = *((float*)(&temp_source_0_0));
        uint32_t temp_source_m1_0 = source_block_m64.range(idx_k+31, idx_k);
        source_m1_0[k] = *((float*)(&temp_source_m1_0));
        uint32_t temp_source_0_m1 = (k<1)?source_block_m1.range(idx_k + 511, idx_k + 480) : source_block_0.range(idx_k + -1, idx_k + -32);
        source_0_m1[k] = *((float*)(&temp_source_0_m1));
        uint32_t temp_source_1_0 = source_block_64.range(idx_k+31, idx_k);
        source_1_0[k] = *((float*)(&temp_source_1_0));

        float result = skip?source_m1_0[k]:JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_0_m1[k], source_1_0[k]);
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

    INTERFACE_WIDTH popout;
    while(!source_stream_m63_to_m2.empty()){ popout = source_stream_m63_to_m2.read(); }
    while(!source_stream_2_to_63.empty()){ popout = source_stream_2_to_63.read(); }
  }
}

// ===================== PE stage last (end) =====================
void JACOBI2D_end(hls::stream<INTERFACE_WIDTH>& source,
  hls::stream<INTERFACE_WIDTH>& product, int iters, int stage_num)
{
  INTERFACE_WIDTH source_block_m64;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_m63_to_m2;
  INTERFACE_WIDTH source_block_m1;
  INTERFACE_WIDTH source_block_0;
  INTERFACE_WIDTH source_block_1;
  hls::stream<INTERFACE_WIDTH, 63> source_stream_2_to_63;
  INTERFACE_WIDTH source_block_64;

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

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters - iter_idx - stage_num - 1); i++) {
      #pragma HLS pipeline II=1
      INTERFACE_WIDTH out_temp;
      COMPUTE_LOOP:
      for (int k = 0; k < PARA_FACTOR; k++) {
        #pragma HLS unroll
        float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR], source_1_0[PARA_FACTOR];
        #pragma HLS array_partition variable=source_0_1 complete dim=0
        #pragma HLS array_partition variable=source_0_0 complete dim=0
        #pragma HLS array_partition variable=source_m1_0 complete dim=0
        #pragma HLS array_partition variable=source_0_m1 complete dim=0
        #pragma HLS array_partition variable=source_1_0 complete dim=0

        unsigned int idx_k = k << 5;
        uint32_t temp_source_0_1 = (k<15)?source_block_0.range(idx_k + 63, idx_k + 32) : source_block_1.range(idx_k + -449, idx_k + -480);
        source_0_1[k] = *((float*)(&temp_source_0_1));
        uint32_t temp_source_0_0 = source_block_0.range(idx_k+31, idx_k);
        source_0_0[k] = *((float*)(&temp_source_0_0));
        uint32_t temp_source_m1_0 = source_block_m64.range(idx_k+31, idx_k);
        source_m1_0[k] = *((float*)(&temp_source_m1_0));
        uint32_t temp_source_0_m1 = (k<1)?source_block_m1.range(idx_k + 511, idx_k + 480) : source_block_0.range(idx_k + -1, idx_k + -32);
        source_0_m1[k] = *((float*)(&temp_source_0_m1));
        uint32_t temp_source_1_0 = source_block_64.range(idx_k+31, idx_k);
        source_1_0[k] = *((float*)(&temp_source_1_0));

        float result = skip?source_m1_0[k]:JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_0_m1[k], source_1_0[k]);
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

    INTERFACE_WIDTH popout;
    while(!source_stream_m63_to_m2.empty()){ popout = source_stream_m63_to_m2.read(); }
    while(!source_stream_2_to_63.empty()){ popout = source_stream_2_to_63.read(); }
  }
}

// ===================== the temporal chain (DATAFLOW) =====================
// TAPA: tapa::task().invoke(start,mid,mid,end)  ->  plain HLS DATAFLOW region
void jacobi_chain(hls::stream<INTERFACE_WIDTH>& source,
  hls::stream<INTERFACE_WIDTH>& product, int iters)
{
  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> temp_out_0("t0"), temp_out_1("t1"), temp_out_2("t2");
  #pragma HLS STREAM variable=temp_out_0 depth=256
  #pragma HLS STREAM variable=temp_out_1 depth=256
  #pragma HLS STREAM variable=temp_out_2 depth=256
  JACOBI2D_start(source,     temp_out_0, iters, 0);
  JACOBI2D_mid  (temp_out_0, temp_out_1, iters, 1);
  JACOBI2D_mid  (temp_out_1, temp_out_2, iters, 2);
  JACOBI2D_end  (temp_out_2, product,    iters, 3);
}

// ===================== memory engine (single pass, no ping-pong) =====================
// iters==ITERATION==STAGE_COUNT -> inter_kernel runs one pass -> plain burst read + write.
void read_source(hls::burst_maxi<INTERFACE_WIDTH> source, hls::stream<INTERFACE_WIDTH>& k_wr, uint32_t iters)
{
  const unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(iters-1) + TOP_APPEND + BOTTOM_APPEND;
  source.read_request(0, loop_bound);
  for (unsigned int i = 0; i < loop_bound; i++) {
    #pragma HLS pipeline II=1
    k_wr.write(source.read());
  }
}
void write_product(hls::burst_maxi<INTERFACE_WIDTH> product, hls::stream<INTERFACE_WIDTH>& k_rd, uint32_t iters)
{
  const unsigned int N_out = GRID_COLS/WIDTH_FACTOR*PART_ROWS;   // end emits exactly GRID words at iters=ITERATION
  product.write_request(0, N_out);
  for (unsigned int i = 0; i < N_out; i++) {
    #pragma HLS pipeline II=1
    product.write(k_rd.read());
  }
  product.write_response();
}

// ===================== top =====================
void unikernel(hls::burst_maxi<INTERFACE_WIDTH> source_0,
               hls::burst_maxi<INTERFACE_WIDTH> product_0, uint32_t iters)
{
  #pragma HLS INTERFACE m_axi port=source_0  bundle=gmem0 max_read_burst_length=64  num_read_outstanding=8  depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=product_0 bundle=gmem1 max_write_burst_length=64 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE s_axilite port=iters
  #pragma HLS INTERFACE s_axilite port=return

  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> k_wr_0;
  hls::stream<INTERFACE_WIDTH> k_rd_0;
  #pragma HLS STREAM variable=k_wr_0 depth=16
  #pragma HLS STREAM variable=k_rd_0 depth=16
  

  read_source(source_0, k_wr_0, iters);
  jacobi_chain(k_wr_0, k_rd_0, iters);
  write_product(product_0, k_rd_0, iters);
}
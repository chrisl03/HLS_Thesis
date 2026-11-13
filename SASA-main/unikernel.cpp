#include <hls_stream.h>
#include "math.h"
#include "JACOBI2D.h"
#include <tapa.h>

static float JACOBI2D_stencil_kernel(float source_0_1, float source_0_0, 
  float source_m1_0, float source_0_m1, float source_1_0)
{
  /*
    ((source(0, 0) + source(0, -1) + source(0, 1) + source(-1, 0) + source(1, 0)) / 5)
  */
  return ((source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0) / (float)5);
} // stencil kernel definition

void JACOBI2D(tapa::istream<INTERFACE_WIDTH>& source, 
  tapa::ostream<INTERFACE_WIDTH>& product, int iters)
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
    source_block_m64 = source.read();
    for (int i = 64 + -63; i < 64 + -1; i++) {
      source_stream_m63_to_m2 << source.read();
    }
    source_block_m1 = source.read();
    source_block_0 = source.read();
    source_block_1 = source.read();
    for (int i = 64 + 2; i < 64 + 64; i++) {
      source_stream_2_to_63 << source.read();
    }
    source_block_64 = source.read();

    float source_0_1[PARA_FACTOR], source_0_0[PARA_FACTOR], source_m1_0[PARA_FACTOR], source_0_m1[PARA_FACTOR], source_1_0[PARA_FACTOR];
    #pragma HLS array_partition variable=source_0_1 complete dim=0
    #pragma HLS array_partition variable=source_0_0 complete dim=0
    #pragma HLS array_partition variable=source_m1_0 complete dim=0
    #pragma HLS array_partition variable=source_0_m1 complete dim=0
    #pragma HLS array_partition variable=source_1_0 complete dim=0

    MAJOR_LOOP:
    for (int i = 0; i < GRID_COLS/WIDTH_FACTOR*PART_ROWS + 0; i++) {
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

        float result = JACOBI2D_stencil_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_0_m1[k], source_1_0[k]);
        out_temp.range(idx_k+31, idx_k) = *((uint32_t *)(&result));
      }
      product.write(out_temp);

      source_block_m64 = source_stream_m63_to_m2.read();
      source_stream_m63_to_m2 << source_block_m1;
      source_block_m1 = source_block_0;
      source_block_0 = source_block_1;
      source_block_1 = source_stream_2_to_63.read();
      source_stream_2_to_63 << source_block_64;

      source_block_64 = source.read();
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


void load(tapa::async_mmap<INTERFACE_WIDTH>& source, 
  tapa::async_mmap<INTERFACE_WIDTH>& product, 
  tapa::ostream<INTERFACE_WIDTH>& stream_out_0, 
  tapa::istream<INTERFACE_WIDTH>& stream_in, uint32_t iters)
{

  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND) * STAGE_COUNT;
  for (int k_wr_req = (TOP_APPEND + BOTTOM_APPEND), k_wr_resp = (TOP_APPEND + BOTTOM_APPEND), k_rd_req = 0, k_rd_resp = 0; k_rd_resp < loop_bound || k_wr_resp < loop_bound; ) {
    if (k_rd_req < loop_bound && source.read_addr.try_write(k_rd_req)){
    	k_rd_req++;
    }
    if (k_rd_resp < loop_bound && !source.read_data.empty() && !stream_out_0.full()) {
    	INTERFACE_WIDTH temp = source.read_data.read(nullptr);
    	stream_out_0.write(temp);
    	k_rd_resp++;
    }

    if (k_wr_req < loop_bound && !product.write_addr.full() && !product.write_data.full() && !stream_in.empty()) {
    	product.write_addr.write(k_wr_req);
    	product.write_data.write(stream_in.read());
    	k_wr_req++;
    }
    if (!product.write_resp.empty()) {
    	k_wr_resp += (unsigned int)(product.write_resp.read()) + 1;
    }
  }
} // load function of async

void load(tapa::async_mmap<INTERFACE_WIDTH>& source, 
  tapa::async_mmap<INTERFACE_WIDTH>& product, 
  tapa::ostream<INTERFACE_WIDTH>& stream_out_0, 
  tapa::istream<INTERFACE_WIDTH>& stream_in, uint32_t iters)
{

  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND) * STAGE_COUNT;
  for (int k_wr_req = (TOP_APPEND + BOTTOM_APPEND), k_wr_resp = (TOP_APPEND + BOTTOM_APPEND), k_rd_req = 0, k_rd_resp = 0; k_rd_resp < loop_bound || k_wr_resp < loop_bound; ) {
    if (k_rd_req < loop_bound && source.read_addr.try_write(k_rd_req)){
    	k_rd_req++;
    }
    if (k_rd_resp < loop_bound && !source.read_data.empty() && !stream_out_0.full()) {
    	INTERFACE_WIDTH temp = source.read_data.read(nullptr);
    	stream_out_0.write(temp);
    	k_rd_resp++;
    }

    if (k_wr_req < loop_bound && !product.write_addr.full() && !product.write_data.full() && !stream_in.empty()) {
    	product.write_addr.write(k_wr_req);
    	product.write_data.write(stream_in.read());
    	k_wr_req++;
    }
    if (!product.write_resp.empty()) {
    	k_wr_resp += (unsigned int)(product.write_resp.read()) + 1;
    }
  }
} // load function of async

void load(tapa::async_mmap<INTERFACE_WIDTH>& source, 
  tapa::async_mmap<INTERFACE_WIDTH>& product, 
  tapa::ostream<INTERFACE_WIDTH>& stream_out_0, 
  tapa::istream<INTERFACE_WIDTH>& stream_in, uint32_t iters)
{

  unsigned int loop_bound = GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND) * STAGE_COUNT;
  for (int k_wr_req = (TOP_APPEND + BOTTOM_APPEND), k_wr_resp = (TOP_APPEND + BOTTOM_APPEND), k_rd_req = 0, k_rd_resp = 0; k_rd_resp < loop_bound || k_wr_resp < loop_bound; ) {
    if (k_rd_req < loop_bound && source.read_addr.try_write(k_rd_req)){
    	k_rd_req++;
    }
    if (k_rd_resp < loop_bound && !source.read_data.empty() && !stream_out_0.full()) {
    	INTERFACE_WIDTH temp = source.read_data.read(nullptr);
    	stream_out_0.write(temp);
    	k_rd_resp++;
    }

    if (k_wr_req < loop_bound && !product.write_addr.full() && !product.write_data.full() && !stream_in.empty()) {
    	product.write_addr.write(k_wr_req);
    	product.write_data.write(stream_in.read());
    	k_wr_req++;
    }
    if (!product.write_resp.empty()) {
    	k_wr_resp += (unsigned int)(product.write_resp.read()) + 1;
    }
  }
} // load function of async

void inter_kernel_top(tapa::async_mmap<INTERFACE_WIDTH>& source, 
  tapa::async_mmap<INTERFACE_WIDTH>& product, 
  tapa::ostream<INTERFACE_WIDTH>& stream_out_source, 
  tapa::istream<INTERFACE_WIDTH>& stream_in, uint32_t iters, 
  tapa::ostream<INTERFACE_WIDTH>& bot_out, 
  tapa::istream<INTERFACE_WIDTH>& bot_in)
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
void inter_kernel_center(tapa::async_mmap<INTERFACE_WIDTH>& source, 
  tapa::async_mmap<INTERFACE_WIDTH>& product, 
  tapa::ostream<INTERFACE_WIDTH>& stream_out_source, 
  tapa::istream<INTERFACE_WIDTH>& stream_in, uint32_t iters, 
  tapa::istream<INTERFACE_WIDTH>& top_in, 
  tapa::ostream<INTERFACE_WIDTH>& top_out, 
  tapa::ostream<INTERFACE_WIDTH>& bot_out, 
  tapa::istream<INTERFACE_WIDTH>& bot_in)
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
void inter_kernel_bot(tapa::async_mmap<INTERFACE_WIDTH>& source, 
  tapa::async_mmap<INTERFACE_WIDTH>& product, 
  tapa::ostream<INTERFACE_WIDTH>& stream_out_source, 
  tapa::istream<INTERFACE_WIDTH>& stream_in, uint32_t iters, 
  tapa::istream<INTERFACE_WIDTH>& top_in, 
  tapa::ostream<INTERFACE_WIDTH>& top_out)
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

void unikernel(tapa::mmap<INTERFACE_WIDTH> source_0, 
  tapa::mmap<INTERFACE_WIDTH> product_0, uint32_t iters)
{
  tapa::stream<INTERFACE_WIDTH, 3> k_wr_0;
  tapa::stream<INTERFACE_WIDTH, 3> k_rd_0;
  tapa::task()
  	.invoke(inter_kernel, source_0, product_0, k_wr_0, k_rd_0, iters)
  	.invoke(JACOBI2D, k_wr_0, k_rd_0, iters)
  ;
}

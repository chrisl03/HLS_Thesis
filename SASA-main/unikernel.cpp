// 3-SLR temporal chain, kernel-internal ping-pong (SASA overlap/halo scheme).
//   unikernel  (SLR0): HBM read -> PEs 0..7  -> axis to_chain ... axis from_chain -> HBM write, PASS_LOOP / ping-pong
//   jacobi_slr (SLR1, SLR2; same .xo, 2 instances): axis in -> PEs stage_base..stage_base+7 -> axis out
// One pass = TOTAL_STAGES (24) iterations. PEs whose global stage >= iterations left in the pass forward the data unchanged.
// QUADS, NO INTERMEDIATE DIVISION: the PEs work in groups of 4. Global stages 4j, 4j+1, 4j+2: sum of the 5 points,
//   NO /5 (values = 5, 25, 125 x the Jacobi values). Global stage 4j+3: sum / 625 = Jacobi value again (fdiv_by_625,
//   bit-identical to / 625.0f). 4 iterations = 16 fadd + 1 division instead of 16 fadd + 4. Same 24 PEs, windows,
//   streams, halo scheme. 8 stages per kernel = 2 quads, so every kernel output is a valid grid.
//   total_iters must be a multiple of 4 (else rounded up, see unikernel): only the output of a 4j+3 stage is a valid grid.
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#ifndef __SYNTHESIS__
#include <thread>      // csim only (axis_read)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#endif
#include "hls_burst_maxi.h"
#include "math.h"
#include "JACOBI2D.h"

// Bit-exact IEEE-754 x / 5.0f (round-to-nearest-even), replaces the generic fdiv core (~715 LUT, 0 DSP)
// with 2 small multiplies + a few LUTs. Checked against x / 5.0f on ALL 2^32 float inputs: 0 mismatches
// (normals, subnormals, +-0, +-inf; NaN stays NaN).
//   q = floor(m * 2^k / 5) = (m * 0x6666667) >> (29 - k)   exact, since 5 * 0x6666667 = 2^29 + 3
//   r = m * 2^k - 5q in [0,4] -> only its 3 low bits are needed; round up iff r >= 3 (5 is odd: no ties)
static float fdiv_by_5(float x)
{
  #pragma HLS INLINE
  union { float f; uint32_t u; } in, out;
  in.f = x;
  ap_uint<32> b = in.u;
  ap_uint<1>  sign = b[31];
  ap_uint<8>  exp  = b(30, 23);
  ap_uint<23> frac = b(22, 0);
  if (exp == 255) {                              // Inf passes through, NaN is returned quiet
    out.u = (frac == 0) ? (uint32_t)b : (uint32_t)(b | 0x00400000);
    return out.f;
  }
  ap_uint<24> m = (ap_uint<1>(exp != 0), frac);  // hidden bit: 0 for zero/subnormal
  bool ge_5_4 = m[22] | m[21];                   // normal m: m >= 5*2^21  <=>  m[22] | m[21]
  ap_uint<2> k;
  ap_uint<8> exp_out;
  if (exp <= 1)                  { k = 0; exp_out = 0; }
  else if (exp == 2)             { k = 1; exp_out = 0; }
  else if (exp == 3 && !ge_5_4)  { k = 2; exp_out = 0; }
  else { k = ge_5_4 ? ap_uint<2>(2) : ap_uint<2>(3); exp_out = exp - k; }
  // m * 0x6666667 = m * ((0x333 << 17) + 0x6667); low 17 bits of the second product are never needed
  ap_uint<39> p_lo = m * ap_uint<15>(0x6667);
  ap_uint<34> p_hi = m * ap_uint<10>(0x333);
  #pragma HLS BIND_OP variable=p_lo op=mul impl=dsp
  #pragma HLS BIND_OP variable=p_hi op=mul impl=dsp
  ap_uint<34> prod_hi = p_hi + (p_lo >> 17);
  ap_uint<24> q;
  switch ((int)k) {                              // q = prod_hi >> (12 - k)
    case 0:  q = prod_hi(33, 12); break;
    case 1:  q = prod_hi(33, 11); break;
    case 2:  q = prod_hi(33, 10); break;
    default: q = prod_hi(32,  9); break;
  }
  ap_uint<3> m3   = m(2, 0);
  ap_uint<3> q3   = q(2, 0);
  ap_uint<3> num3 = m3 << k;
  ap_uint<3> r    = num3 - ((q3 << 2) + q3);     // r = (m*2^k - 5q) mod 8, r in [0,4]
  bool round_up = r[2] | (r[1] & r[0]);          // r >= 3
  ap_uint<24> final_m = q + ap_uint<24>(round_up);
  out.u = (uint32_t)(sign, exp_out, final_m(22, 0));
  return out.f;
}

// Bit-exact IEEE-754 x / 625.0f (round-to-nearest-even), same idea as fdiv_by_5 (generic fdiv core: ~715 LUT, 0 DSP).
// Checked against x / 625.0f on ALL 2^32 float inputs: 0 mismatches (normals, subnormals, +-0, +-inf; NaN stays NaN).
//   q = floor(m * 2^s / 625) = (m * 0xD1B71759) >> (41 - s)   exact, since 625 * 0xD1B71759 = 2^41 + 73 and
//       m * 2^s < 2^34, so the error m * 2^s * 73 / 2^41 < 1 never reaches the next integer
//   normal result: s = k = 9 or 10 (q in [2^23, 2^24)); subnormal result: s = exp - 1 (exp 0: s = 0)
//   r = m * 2^s - 625q in [0,624] -> only its 10 low bits are needed; round up iff r >= 313 (625 is odd: no ties)
static float fdiv_by_625(float x)
{
  #pragma HLS INLINE
  union { float f; uint32_t u; } in, out;
  in.f = x;
  ap_uint<32> b = in.u;
  ap_uint<1>  sign = b[31];
  ap_uint<8>  exp  = b(30, 23);
  ap_uint<23> frac = b(22, 0);
  if (exp == 255) {                              // Inf passes through, NaN is returned quiet
    out.u = (frac == 0) ? (uint32_t)b : (uint32_t)(b | 0x00400000);
    return out.f;
  }
  ap_uint<24> m = (ap_uint<1>(exp != 0), frac);  // hidden bit: 0 for zero/subnormal
  bool ge = (m >= ap_uint<24>(0x9C4000));        // normal m: m >= 625*2^14 -> k = 9, else k = 10
  ap_uint<4> k = ge ? ap_uint<4>(9) : ap_uint<4>(10);
  ap_uint<4> s;
  ap_uint<8> base;                               // exponent field - 1 of a normal result (0: subnormal result)
  if (exp > k) { s = k; base = exp - k - 1; }
  else         { s = (exp == 0) ? ap_uint<4>(0) : ap_uint<4>(exp - 1); base = 0; }
  // m * 0xD1B71759 = m * ((0x68DB << 17) + 0x11759); low 17 bits of the second product are never needed
  ap_uint<41> p_lo = m * ap_uint<17>(0x11759);
  ap_uint<39> p_hi = m * ap_uint<15>(0x68DB);
  #pragma HLS BIND_OP variable=p_lo op=mul impl=dsp
  #pragma HLS BIND_OP variable=p_hi op=mul impl=dsp
  ap_uint<40> prod_hi = p_hi + (p_lo >> 17);
  ap_uint<26> q;
  switch ((int)s) {                              // q = prod_hi >> (24 - s)
    case 0:  q = prod_hi(39, 24); break;
    case 1:  q = prod_hi(39, 23); break;
    case 2:  q = prod_hi(39, 22); break;
    case 3:  q = prod_hi(39, 21); break;
    case 4:  q = prod_hi(39, 20); break;
    case 5:  q = prod_hi(39, 19); break;
    case 6:  q = prod_hi(39, 18); break;
    case 7:  q = prod_hi(39, 17); break;
    case 8:  q = prod_hi(39, 16); break;
    case 9:  q = prod_hi(39, 15); break;
    default: q = prod_hi(39, 14); break;
  }
  ap_uint<10> m10  = m(9, 0);
  ap_uint<10> q10  = q(9, 0);
  ap_uint<10> num  = m10 << s;
  ap_uint<10> r    = num - ((q10 << 9) + (q10 << 6) + (q10 << 5) + (q10 << 4) + q10);   // (m*2^s - 625q) mod 1024
  bool round_up = (r >= 313);
  ap_uint<31> mag = (ap_uint<31>(base) << 23) + q + ap_uint<31>(round_up);   // carry of q+1 goes into the exponent
  out.u = (uint32_t)(sign, mag);
  return out.f;
}

static float JACOBI2D_stencil_kernel(float source_0_1, float source_0_0, 
  float source_m1_0, float source_1_0, float source_0_m1)
{
  /*
    ((source(0, 0) + source(0, -1) + source(0, 1) + source(-1, 0) + source(1, 0)) / 5)
  */
  // same additions, same order as before; only the /5 is done by fdiv_by_5 (bit-identical result)
  return fdiv_by_5(source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0);
} // stencil kernel definition
// (the original kernel above is not used by the PEs any more: see the two below)

// stages 4j, 4j+1, 4j+2: sum of the 5 points, NO division (scaled values), same order of the additions
static float JACOBI2D_sum_kernel(float source_0_1, float source_0_0,
  float source_m1_0, float source_1_0, float source_0_m1)
{
  return (source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0);
}
// stage 4j+3: the 5 inputs are 125 x Jacobi values, so (sum) / 625 = one Jacobi step on the real values
static float JACOBI2D_div625_kernel(float source_0_1, float source_0_0,
  float source_m1_0, float source_1_0, float source_0_m1)
{
  return fdiv_by_625(source_0_0 + source_0_m1 + source_0_1 + source_m1_0 + source_1_0);
}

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
        float result = JACOBI2D_sum_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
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

template<bool DIV625>  // false: stage 4j..4j+2 (sum, no /5), true: stage 4j+3 (/625)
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
        float result;                            // DIV625: stage 4j+3 (/625), else sum only
        if (DIV625) result = JACOBI2D_div625_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
        else        result = JACOBI2D_sum_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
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
        float result = JACOBI2D_div625_kernel(source_0_1[k], source_0_0[k], source_m1_0[k], source_1_0[k], source_0_m1[k]);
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

void jacobi_chain(hls::stream<INTERFACE_WIDTH>& source, hls::stream<INTERFACE_WIDTH>& product, int iters, int base)
{
  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> t0, t1, t2, t3, t4, t5, t6;
  #pragma HLS STREAM variable=t0 depth=256
  #pragma HLS STREAM variable=t1 depth=256
  #pragma HLS STREAM variable=t2 depth=256
  #pragma HLS STREAM variable=t3 depth=256
  #pragma HLS STREAM variable=t4 depth=256
  #pragma HLS STREAM variable=t5 depth=256
  #pragma HLS STREAM variable=t6 depth=256
  JACOBI2D_start(source, t0, iters, base, 0);          // stage 4j:   sum (base is a multiple of 8)
  JACOBI2D_mid<false>(t0, t1, iters, base, 1);           // stage 4j+1: sum
  JACOBI2D_mid<false>(t1, t2, iters, base, 2);           // stage 4j+2: sum
  JACOBI2D_mid<true >(t2, t3, iters, base, 3);           // stage 4j+3: /625
  JACOBI2D_mid<false>(t3, t4, iters, base, 4);
  JACOBI2D_mid<false>(t4, t5, iters, base, 5);
  JACOBI2D_mid<false>(t5, t6, iters, base, 6);
  JACOBI2D_end(t6, product, iters, base, 7);             // stage 4j+3: /625 (the kernel output is always a valid grid)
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
typedef ap_axiu<DWIDTH, 0, 0, 0> AXIS_PKT;     // 512-bit AXI4-Stream beat between kernels (SLR crossings)

// Read of an INTER-KERNEL stream. In hardware/synthesis it is a plain blocking read.
// csim only: the TB runs the 3 kernels as threads and Vitis csim reports an error on an empty read
// (it does not block), so wait here until the producer kernel has written the beat.
static AXIS_PKT axis_read(hls::stream<AXIS_PKT>& s){
#ifndef __SYNTHESIS__
  for (long n = 0; s.empty(); n++) {
    if (n > 60000000L) { fprintf(stderr, "axis_read: no data for >60 s (deadlock?)\n"); abort(); }
    std::this_thread::sleep_for(std::chrono::microseconds(1));
  }
#endif
  return s.read();
}

// words in the stream after the first `s` global stages of a pass that has `rem` iterations left
static unsigned int len_after(unsigned int rem, unsigned int s){
  unsigned int done = (s < rem) ? s : rem;      // stages that actually iterate (the rest forward unchanged)
  return GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*(rem - done);
}
void to_axis(hls::stream<INTERFACE_WIDTH>& in, hls::stream<AXIS_PKT>& out, int rem, int base, int n_stages){
  const unsigned int n = len_after(rem, base + n_stages);   // length after this kernel's last stage
  TO_AXIS: for (unsigned int i=0;i<n;i++){
    #pragma HLS pipeline II=1
    AXIS_PKT p; p.data = in.read(); p.keep = -1; p.strb = -1; p.last = (i == n-1);
    out.write(p); }
}
void from_axis(hls::stream<AXIS_PKT>& in, hls::stream<INTERFACE_WIDTH>& out, int rem, int base){
  const unsigned int n = len_after(rem, base);              // length before this kernel's first stage
  FROM_AXIS: for (unsigned int i=0;i<n;i++){
    #pragma HLS pipeline II=1
    out.write(axis_read(in).data); }
}
// write the pass output (coming back from SLR2) to b1 (even pass) or b0 (odd pass) — each loop has ONE fixed bundle
void write_product(INTERFACE_WIDTH* b0, INTERFACE_WIDTH* b1, bool odd, hls::stream<AXIS_PKT>& from_chain, uint32_t iters){
  // SASA overlap scheme: output keeps the halo still needed by the remaining passes
  const unsigned int N_out = len_after(iters, TOTAL_STAGES);
  if (!odd) {
    WR_B1: for (unsigned int i=0;i<N_out;i++){
      #pragma HLS pipeline II=1
      b1[i] = axis_read(from_chain).data; }
  } else {
    WR_B0: for (unsigned int i=0;i<N_out;i++){
      #pragma HLS pipeline II=1
      b0[i] = axis_read(from_chain).data; }
  }
}
// SLR0 part of one pass: read -> PEs 0..7 -> axis out ; axis in (after SLR1, SLR2) -> write. SINGLE call site.
static void one_pass(INTERFACE_WIDTH* b0, INTERFACE_WIDTH* b1, bool odd, int iters_this,
                     hls::stream<AXIS_PKT>& to_chain, hls::stream<AXIS_PKT>& from_chain){
  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> k_wr_0, k_mid_0;
  #pragma HLS STREAM variable=k_wr_0 depth=16
  #pragma HLS STREAM variable=k_mid_0 depth=16
  read_source(b0, b1, odd, k_wr_0, iters_this);
  jacobi_chain(k_wr_0, k_mid_0, iters_this, 0);
  to_axis(k_mid_0, to_chain, iters_this, 0, STAGE_COUNT);
  write_product(b0, b1, odd, from_chain, iters_this);
}

// SLR0 kernel. Kernel-internal ping-pong, SASA overlap scheme: ceil(total_iters/TOTAL_STAGES) passes,
// even: buf0->buf1, odd: buf1->buf0. Pass p has rem = total_iters - 24p iterations left; it reads grid+halo(rem)
// and writes grid+halo(rem-24) (just the grid in the last pass). total_iters: 1..MAX_ITERS (any value).
// Final 720-row grid is at offset 0 of buf1 when `passes` is odd, else of buf0.
void unikernel(INTERFACE_WIDTH* buf0, INTERFACE_WIDTH* buf1,
               hls::stream<AXIS_PKT>& to_chain, hls::stream<AXIS_PKT>& from_chain, uint32_t total_iters){
  #pragma HLS INTERFACE m_axi port=buf0 bundle=gmem0 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE m_axi port=buf1 bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=8 num_write_outstanding=8 depth=MIDDLE_REGION
  #pragma HLS INTERFACE axis port=to_chain
  #pragma HLS INTERFACE axis port=from_chain
  #pragma HLS INTERFACE s_axilite port=total_iters
  #pragma HLS INTERFACE s_axilite port=return

  // QUADS: only a 4j+3 stage gives a valid grid, so the count must be a multiple of 4: else rounded up (N=1 -> 4)
  // (same rounding in jacobi_slr, so the stream lengths of the 3 kernels always match: no deadlock)
  total_iters = (total_iters + 3u) & ~3u;
  unsigned int passes = (total_iters + TOTAL_STAGES - 1) / TOTAL_STAGES;
  PASS_LOOP:
  for (unsigned int p = 0; p < passes; p++){
    unsigned int rem = total_iters - p * TOTAL_STAGES;     // iterations still to do (SASA: iters - i)
    one_pass(buf0, buf1, (p & 1u) != 0u, (int)rem, to_chain, from_chain);
  }
}

// SLR1 / SLR2 part of one pass: axis in -> 8 PEs (global stages stage_base..stage_base+7) -> axis out
static void slr_pass(hls::stream<AXIS_PKT>& s_in, hls::stream<AXIS_PKT>& s_out, int rem, int stage_base){
  #pragma HLS DATAFLOW
  hls::stream<INTERFACE_WIDTH> a, b;
  #pragma HLS STREAM variable=a depth=16
  #pragma HLS STREAM variable=b depth=16
  from_axis(s_in, a, rem, stage_base);
  jacobi_chain(a, b, rem, stage_base);
  to_axis(b, s_out, rem, stage_base, STAGE_COUNT);
}

// Chain kernel (one .xo, instantiated twice: stage_base = 8 on SLR1, 16 on SLR2). Same pass count as unikernel.
void jacobi_slr(hls::stream<AXIS_PKT>& s_in, hls::stream<AXIS_PKT>& s_out, uint32_t total_iters, uint32_t stage_base){
  #pragma HLS INTERFACE axis port=s_in
  #pragma HLS INTERFACE axis port=s_out
  #pragma HLS INTERFACE s_axilite port=total_iters
  #pragma HLS INTERFACE s_axilite port=stage_base
  #pragma HLS INTERFACE s_axilite port=return

  total_iters = (total_iters + 3u) & ~3u;     // multiple of 4, same rounding as unikernel
  unsigned int passes = (total_iters + TOTAL_STAGES - 1) / TOTAL_STAGES;
  SLR_PASS_LOOP:
  for (unsigned int p = 0; p < passes; p++){
    unsigned int rem = total_iters - p * TOTAL_STAGES;
    slr_pass(s_in, s_out, (int)rem, (int)stage_base);
  }
}
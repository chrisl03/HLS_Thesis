// sasa_csim_tb.cpp — csim/cosim testbench of the HLS port of SASA's Spatial_R codegen (15 groups = 3 CUs x 5 groups).
// Build flags: -DTOTAL_ITERS=<N> (default 5); -DGRID_ROWS=60 -DITERATION=8 (same flags on kernel AND TB) for a
//              fast small-grid cosim; -DSTRICT_BITEXACT: demand bit-identical results (no unsafe_math).
//
// The port keeps SASA's behaviour EXACTLY, so the TB checks the kernel against what SASA's code does
// (model below), NOT against N Jacobi iterations:
//   SASA's inter_kernel never swaps source/product (i % STAGE_COUNT == 0 is always true), so EVERY pass reads the
//   original source_k and writes product_k from address 129 (TOP_APPEND+BOTTOM_APPEND) on. The pass with rem
//   iterations left writes G + 129*(rem-1) words, G = PART_ROWS*64. Output word j of a pass is the stencil around
//   source word j+64, written at address j+129. So at the end:
//     product_k[t] = stencil(source_k, centre word t-65)   for 129 <= t < 129 + G + 129*(N-1)   (pass 0 wrote it)
//     product_k[t] = initial value                         elsewhere (never written)
//     source_k     = unchanged
//   i.e. the result is ONE Jacobi iteration whatever N is. The TB also prints how far that is from N real
//   iterations (0 for N=1, large for N>1): this is SASA's bug, kept on purpose.
// Data: source_k = rows k*PART_ROWS.. of one global field (what Spatial_R part k needs), product_k = a marker.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "JACOBI2D.h"
#if GROUPS_PER_CU != 5
#error "this TB calls unikernel with 5 groups per call"
#endif

#ifndef TOTAL_ITERS
#define TOTAL_ITERS 5
#endif

void unikernel(INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, uint32_t iters);

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline float field(int r, int c){ return (float)(((r*GRID_COLS + c) % 997)) * 0.01f; }
static const float MARK = -7.0f;                               // product_k initial value (never a stencil result here)

int main(){
  const int    BPR = GRID_COLS / WIDTH_FACTOR;                 // 64 words per row
  const size_t NW  = MIDDLE_REGION;                            // words per buffer
  const int    K   = KERNEL_COUNT;
  const int    PR  = GRID_ROWS / KERNEL_COUNT;                 // rows per group
  const int    G   = GRID_COLS/WIDTH_FACTOR*PART_ROWS;         // words of one part
  const int    APP = TOP_APPEND + BOTTOM_APPEND;               // 129
  const unsigned N = TOTAL_ITERS;
  const size_t WR_END = (size_t)APP + G + (size_t)APP*(N-1);   // first address NOT written

  printf("SASA SPATIAL_R (HLS port) TB | grid %dx%d | %d groups x %d rows | iters=%u | buffer=%zu words\n",
         GRID_ROWS, GRID_COLS, K, PR, N, NW);
  if (N < 1 || N > ITERATION || WR_END > NW) { printf("BAD GEOMETRY: need 1 <= iters <= ITERATION=%d\nTB FAILED\n", ITERATION); return 1; }

  std::vector<std::vector<INTERFACE_WIDTH>> src(K, std::vector<INTERFACE_WIDTH>(NW)), prd(K, std::vector<INTERFACE_WIDTH>(NW));
  for (int k = 0; k < K; k++) for (size_t t = 0; t < NW; t++){
    INTERFACE_WIDTH a = 0, b = 0; int r = k*PR + (int)(t / BPR), bc = (int)(t % BPR);
    for (int l = 0; l < 16; l++){ set_lane(a, l, field(r, bc*16 + l)); set_lane(b, l, MARK); }
    src[k][t] = a; prd[k][t] = b;
  }
  std::vector<std::vector<INTERFACE_WIDTH>> src0 = src;      // copy of the input

  // the 3 CUs (on the FPGA they run at the same time; groups never exchange data, so calling them one after
  // the other gives the same result)
  for (int c = 0; c < NUM_CU; c++){ const int b = c*GROUPS_PER_CU;
    unikernel(src[b+0].data(), prd[b+0].data(), src[b+1].data(), prd[b+1].data(), src[b+2].data(), prd[b+2].data(), src[b+3].data(), prd[b+3].data(), src[b+4].data(), prd[b+4].data(), N); }

#ifdef STRICT_BITEXACT
  const double TOL = 0.0;
#else
  const double TOL = 1e-2;     // -unsafe_math_optimizations may reorder the float adds in the RTL
#endif
  bool ok = true;
  const long W = GRID_COLS;
  for (int k = 0; k < K; k++){
    // flat float view of the input of group k (row-major, 16 floats per word)
    std::vector<float> s((size_t)NW*16);
    for (size_t t = 0; t < NW; t++) for (int l = 0; l < 16; l++) s[t*16 + l] = get_lane(src0[k][t], l);
    size_t src_changed = 0, bad_written = 0, bad_untouched = 0; double mx = 0;
    for (size_t t = 0; t < NW; t++){
      if (src[k][t] != src0[k][t]) src_changed++;
      for (int l = 0; l < 16; l++){
        float hw = get_lane(prd[k][t], l);
        if (t >= (size_t)APP && t < WR_END){
          long i = (long)(t - 65)*16 + l;                       // centre cell
          float ref = (s[i] + s[i-1] + s[i+1] + s[i-W] + s[i+W]) / (float)5;   // same order as the PE
          double e = std::fabs((double)hw - (double)ref); mx = std::max(mx, e);
          if (TOL == 0.0 ? (hw != ref) : (e >= TOL)) bad_written++;
        } else if (hw != MARK) bad_untouched++;
      }
    }
    bool gk = (src_changed == 0) && (bad_written == 0) && (bad_untouched == 0);
    ok &= gk;
    printf("  group %d: [%s] product[%d..%zu) = 1 stencil step of source: %zu bad cells (max|err| %.3e) | rest untouched: %s | source unchanged: %s\n",
           k, gk ? "PASS" : "FAIL", APP, WR_END, bad_written, mx, bad_untouched ? "NO" : "yes", src_changed ? "NO" : "yes");

    // information only: distance from N REAL Jacobi iterations (interior rows of group 0's buffer)
    if (k == 0){
      const long R = (long)(NW / BPR);
      std::vector<float> g(s.begin(), s.begin() + (size_t)R*W), gn(g.size());
      for (unsigned it = 0; it < N; it++){
        for (long i = 0; i < (long)g.size(); i++){
          long r = i / W; if (r == 0 || r == R-1){ gn[i] = g[i]; continue; }
          gn[i] = (g[i] + g[i-1] + g[i+1] + g[i-W] + g[i+W]) / 5.0f;
        }
        g.swap(gn);
      }
      double d = 0;
      for (size_t t = APP; t < WR_END; t++) for (int l = 0; l < 16; l++){
        long i = (long)(t - 65)*16 + l, r = i / W;
        if (r >= (long)N + 1 && r < R - (long)N - 1) d = std::max(d, std::fabs((double)get_lane(prd[k][t], l) - (double)g[i]));
      }
      printf("  (info) group 0 vs %u REAL Jacobi iterations: max|diff| = %.3e  %s\n", N, d,
             N == 1 ? "(N=1: should be ~0)" : "(N>1: SASA's code does only 1 iteration, kept as in SASA)");
    }
  }
  printf("\n%s\n", ok ? "SASA SPATIAL_R TB PASSED — the HLS port does exactly what SASA's code does, no deadlock"
                      : "SASA SPATIAL_R TB FAILED");
  return ok ? 0 : 1;
}
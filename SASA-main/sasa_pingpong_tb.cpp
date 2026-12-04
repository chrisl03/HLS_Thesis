// sasa_pingpong_tb.cpp — csim/cosim testbench for the kernel-internal ping-pong unikernel.
//
// Verifies (a) the multi-pass recirculation produces CORRECT Jacobi values (golden compare on the
// deep interior) and (b) no deadlock (runs to completion in csim; FIFO depths in cosim).
//
// total_iters = TOTAL_ITERS (default 16 = 2 passes of STAGE_COUNT). The kernel recirculates
// ceil(TOTAL_ITERS/STAGE_COUNT) passes, alternating buf0<->buf1. Result ends in buf1 if the
// pass count is odd, else buf0. Golden = TOTAL_ITERS plain 2D Jacobi sweeps on the same field;
// compared on the deep interior (margin clears the per-pass halo + col-wrap contamination).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include "JACOBI2D.h"
#include "hls_burst_maxi.h"

#ifndef TOTAL_ITERS
#define TOTAL_ITERS 16
#endif

void unikernel(INTERFACE_WIDTH* buf0, INTERFACE_WIDTH* buf1, uint32_t total_iters);

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline float field(int r, int c){ return (float)(((r*GRID_COLS + c) % 997)) * 0.01f; }

int main(){
  const int    BPR  = GRID_COLS / WIDTH_FACTOR;      // 64
  const size_t NW   = MIDDLE_REGION;
  const int    OROWS= PART_ROWS;                      // 720
  const int    RIN  = (int)(NW / BPR);
  const int    W    = GRID_COLS;
  const unsigned total = TOTAL_ITERS;
  const unsigned passes = (total + STAGE_COUNT - 1) / STAGE_COUNT;

  printf("PINGPONG TB | grid %dx%d | STAGE_COUNT=%d | total_iters=%u | passes=%u\n",
         GRID_ROWS, GRID_COLS, STAGE_COUNT, total, passes);

  std::vector<INTERFACE_WIDTH> b0(NW), b1(NW);
  for (size_t t=0;t<NW;t++){
    INTERFACE_WIDTH w=0; int r=(int)(t/BPR), bc=(int)(t%BPR);
    for (int k=0;k<16;k++) set_lane(w,k, field(r, bc*16+k));
    b0[t]=w; b1[t]=w;                                 // both filled so halo is defined
  }

  unikernel(b0.data(), b1.data(), total);

  // result buffer: buf1 if passes odd, else buf0
  const std::vector<INTERFACE_WIDTH>& res = (passes & 1u) ? b1 : b0;

  // golden: `total` plain 2D Jacobi sweeps (clamped boundary) on the same field
  std::vector<float> g((size_t)RIN*W), gn((size_t)RIN*W);
  for (int r=0;r<RIN;r++) for (int c=0;c<W;c++) g[(size_t)r*W+c]=field(r,c);
  for (unsigned it=0; it<total; it++){
    for (int r=0;r<RIN;r++) for (int c=0;c<W;c++){
      if (r==0||r==RIN-1||c==0||c==W-1){ gn[(size_t)r*W+c]=g[(size_t)r*W+c]; continue; }
      gn[(size_t)r*W+c]=(g[(size_t)r*W+c]+g[(size_t)r*W+c-1]+g[(size_t)r*W+c+1]
                        +g[(size_t)(r-1)*W+c]+g[(size_t)(r+1)*W+c])/5.0f;
    }
    g.swap(gn);
  }

  // read kernel result into 2D
  std::vector<float> out((size_t)OROWS*W);
  for (int o=0;o<OROWS;o++) for (int bc=0;bc<BPR;bc++) for (int k=0;k<16;k++)
    out[(size_t)o*W + bc*16+k] = get_lane(res[(size_t)o*BPR+bc], k);

  // offset scan + deep-interior compare (margin clears total-iter halo + col wrap)
  const int M = (int)total + 8;
  int best_off=-1; double best_mean=1e30, best_max=0;
  for (int off=0; off+OROWS<=RIN; off++){
    double sum=0,mx=0; size_t n=0;
    for (int o=M;o<OROWS-M;o++) for (int c=M;c<W-M;c++){
      double e=std::fabs((double)out[(size_t)o*W+c]-(double)g[(size_t)(o+off)*W+c]);
      sum+=e; mx=std::max(mx,e); n++;
    }
    if (n){ double mean=sum/(double)n; if (mean<best_mean){best_mean=mean;best_max=mx;best_off=off;} }
  }

  const double TOL = 1e-2;
  bool ok = (best_off >= 0) && (best_max < TOL);   // best_off<0 => nothing compared => FAIL
  printf("best offset=%d (expect ~%u)  mean|err|=%.3e  max|err|=%.3e  (tol %.0e)\n",
         best_off, total, best_mean, best_max, TOL);
  printf("samples @off=%d: ", best_off);
  for (int s=0;s<3;s++){ int o=150+s*150,c=250+s*150; printf("(r%d,c%d HW=%.4f G=%.4f) ",o,c,out[(size_t)o*W+c],g[(size_t)(o+best_off)*W+c]); }
  printf("\n%s\n", ok ? "PINGPONG TB PASSED — correct multi-pass values, no deadlock"
                       : "PINGPONG TB FAILED");
  return ok ? 0 : 1;
}
// sasa_csim_tb.cpp — csim/cosim testbench of the Hybrid_R group kernel (3 groups = 3 calls of the same top).
//
// Global grid of GRID_ROWS rows, split in KERNEL_COUNT tiles of PART_ROWS rows. Group k reads its tile plus the
// halo rows of all N iterations (overlap scheme, no communication between groups). With N iterations, output row o
// of a buffer is input row o+N, so the host fills buffer row j of group k with GLOBAL row k*PART_ROWS - N + j
// (rows above row 0 / below the grid come from the same field = the extra rows a real application would pad with).
// Golden: N Jacobi sweeps on the extended global field (row-major neighbours, like the streaming PE; only its
// first/last row fixed, >= N rows away from every compared cell). Checks the WHOLE tile of every group.
// Build flags: -DTOTAL_ITERS=<N> (1..MAX_ITERS); -DGRID_ROWS=48 -DMAX_ITERS=<M> for a small grid (cosim).
// Each call of unikernel is one cosim transaction (3 transactions). -DTB_GROUP=<k>: run and check only group k
// (1 transaction, faster cosim; group 1 has real halo rows on both sides). -DSTRICT_BITEXACT (kernel synthesized
// WITHOUT -unsafe_math_optimizations): the tile must be BIT-IDENTICAL to the golden (same order of the 5 adds, / 5).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include "JACOBI2D.h"

#ifndef TOTAL_ITERS
#define TOTAL_ITERS 16
#endif

void unikernel(INTERFACE_WIDTH* buf0, INTERFACE_WIDTH* buf1, uint32_t total_iters);

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline float field(long r, int c){ long v = (r*GRID_COLS + c) % 997; if (v < 0) v += 997; return (float)v * 0.01f; }

int main(){
  const int    BPR  = GRID_COLS / WIDTH_FACTOR;      // 64 words per row
  const size_t NW   = MIDDLE_REGION;
  const int    PR   = PART_ROWS;                      // 240 rows per group
  const int    K    = KERNEL_COUNT;
  const int    RIN  = (int)(NW / BPR);                // full rows in a buffer
  const int    W    = GRID_COLS;
  const int    N    = TOTAL_ITERS;
  const unsigned passes = (N + TOTAL_STAGES - 1) / TOTAL_STAGES;
  printf("HYBRID_R TB | grid %dx%d | %d groups x %d rows | %d stages/pass | N=%d | passes=%u\n",
         GRID_ROWS, GRID_COLS, K, PR, TOTAL_STAGES, N, passes);
  bool geom_ok = (N >= 1) && (N <= MAX_ITERS) && (PR + 2*N <= RIN);

  // extended global field: index e = global row + N, e in [0, L)
  const int L = (K-1)*PR + RIN;
  std::vector<float> g((size_t)L*W), gn((size_t)L*W);
  for (int e=0;e<L;e++) for (int c=0;c<W;c++) g[(size_t)e*W+c]=field(e - N, c);

  // the 3 groups: fill, run (one top call each), keep the result
  std::vector<std::vector<INTERFACE_WIDTH>> res(K);
#ifdef TB_GROUP
  const int KLO = TB_GROUP, KHI = TB_GROUP + 1;
#else
  const int KLO = 0, KHI = K;
#endif
  for (int k=KLO;k<KHI;k++){
    std::vector<INTERFACE_WIDTH> b0(NW), b1(NW);
    for (size_t t=0;t<NW;t++){
      INTERFACE_WIDTH w=0; int j=(int)(t/BPR), bc=(int)(t%BPR);
      for (int l=0;l<16;l++) set_lane(w,l, field((long)k*PR - N + j, bc*16+l));
      b0[t]=w; b1[t]=w;                               // both filled so the halo is defined
    }
    unikernel(b0.data(), b1.data(), (uint32_t)N);
    res[k] = (passes & 1u) ? b1 : b0;
  }

  // golden: N sweeps on the extended field
  for (int it=0; it<N; it++){
    for (int e=0;e<L;e++) for (int c=0;c<W;c++){
      size_t i=(size_t)e*W+c;
      if (e==0||e==L-1){ gn[i]=g[i]; continue; }
      gn[i]=(g[i]+g[i-1]+g[i+1]+g[i-W]+g[i+W])/5.0f;
    }
    g.swap(gn);
  }

  // compare the WHOLE tile of every group: output row o of group k == golden global row k*PR + o (index + N)
  double mx=0, sum=0; size_t n=0;
  if (geom_ok) for (int k=KLO;k<KHI;k++){
    double mk=0;
    for (int o=0;o<PR;o++) for (int c=0;c<W;c++){
      float hw = get_lane(res[k][(size_t)o*BPR + c/16], c%16);
      double e = std::fabs((double)hw - (double)g[(size_t)(k*PR + o + N)*W + c]);
      sum+=e; mk=std::max(mk,e); n++;
    }
    printf("  group %d: rows [%d,%d) of the grid | max|err|=%.3e\n", k, k*PR, (k+1)*PR, mk);
    mx=std::max(mx,mk);
  }
#ifdef STRICT_BITEXACT
  const double TOL = 0.0;                            // bit-exact: every cell must be identical
  bool ok = geom_ok && n>0 && mx == 0.0;
#else
  const double TOL = 1e-2;                           // -unsafe_math_optimizations may reorder the float adds in RTL
  bool ok = geom_ok && n>0 && mx < TOL;
#endif
  printf("grid: %zu cells | mean|err|=%.3e max|err|=%.3e (tol %.0e)%s\n", n, n? sum/(double)n : 0.0, mx, TOL,
         geom_ok ? "" : "  [BAD GEOMETRY: need 1 <= TOTAL_ITERS <= MAX_ITERS]");
  printf("\n%s\n", ok ? "HYBRID_R TB PASSED" : "HYBRID_R TB FAILED");
  return ok ? 0 : 1;
}
// sasa_csim_tb.cpp — testbench of the 3-SLR temporal chain: unikernel (SLR0) + 2 x jacobi_slr (SLR1, SLR2).
//
// Three modes (one file, chosen with a -D flag on the TB cflags):
//
//   (default)     SYSTEM csim. The three kernels run CONCURRENTLY as std::threads connected by hls::streams,
//                 exactly like the stream_connect lines of system.cfg (unikernel.to_chain -> slr_1 -> slr_2 ->
//                 unikernel.from_chain). Link with -pthread. csim only (cosim needs ONE top call).
//
//   -DCOSIM_IO    top = unikernel. Single thread, cosim-able. The TB first computes, with a pure C reference
//                 (jacobi_chain x3, no top-function call), what SLR1/SLR2 would send back in every pass and
//                 pre-fills from_chain with it. Then ONE call of unikernel. Checks: to_chain beats == reference
//                 (within STREAM_TOL per lane), final grid == Jacobi golden (whole grid), all streams consumed.
//
//   -DCOSIM_SLR   top = jacobi_slr (stage_base 8 = the SLR1 instance). Single thread, cosim-able. Pre-fills
//                 s_in with the reference output of stages 0..7, ONE call, checks s_out == reference output of
//                 stages 8..15 (within STREAM_TOL per lane) and that s_in was fully consumed.
//
// In all modes the C reference / system result is also compared with the CPU Jacobi golden on the WHOLE grid.
// Build flags: -DTOTAL_ITERS=<N> (1..MAX_ITERS); -DGRID_ROWS=64 -DMAX_ITERS=<M> for a small grid.
// One pass = TOTAL_STAGES (24) iterations. Result ends in buf1 if the pass count is odd, else in buf0.
// Vitis HLS hls::stream is thread-safe by default in csim (unless HLS_STREAM_THREAD_UNSAFE is defined).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include "JACOBI2D.h"
#if !defined(COSIM_IO) && !defined(COSIM_SLR)
#include <thread>
#endif

#ifndef TOTAL_ITERS
#define TOTAL_ITERS 16
#endif

typedef ap_axiu<DWIDTH, 0, 0, 0> AXIS_PKT;
void unikernel(INTERFACE_WIDTH* buf0, INTERFACE_WIDTH* buf1,
               hls::stream<AXIS_PKT>& to_chain, hls::stream<AXIS_PKT>& from_chain, uint32_t total_iters);
void jacobi_slr(hls::stream<AXIS_PKT>& s_in, hls::stream<AXIS_PKT>& s_out, uint32_t total_iters, uint32_t stage_base);
void jacobi_chain(hls::stream<INTERFACE_WIDTH>& source, hls::stream<INTERFACE_WIDTH>& product, int iters, int base);

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline float field(int r, int c){ return (float)(((r*GRID_COLS + c) % 997)) * 0.01f; }

typedef std::vector<INTERFACE_WIDTH> Words;

// run 8 PEs (global stages base..base+7) of a pass with `rem` iterations left, in C, on a word vector
static Words chain_ref(const Words& in, int rem, int base){
  hls::stream<INTERFACE_WIDTH> a, b;
  for (size_t i=0;i<in.size();i++) a.write(in[i]);
  jacobi_chain(a, b, rem, base);
  Words out; while (!b.empty()) out.push_back(b.read());
  return out;
}
static void push_axis(hls::stream<AXIS_PKT>& s, const Words& w){
  for (size_t i=0;i<w.size();i++){ AXIS_PKT p; p.data=w[i]; p.keep=-1; p.strb=-1; p.last=(i+1==w.size()); s.write(p); }
}
// compare the beats left in an output stream with the expected words.
// NOT bit-exact: the build uses config_compile -unsafe_math_optimizations, so the RTL may add the 5 terms in
// a different order than C => last-bit float differences. A beat counts as wrong if any lane differs by more
// than STREAM_TOL; the number of bit-identical beats and the max |difference| are printed for information.
// -DSTRICT_BITEXACT (used when the kernel is synthesized WITHOUT -unsafe_math_optimizations): every beat must
// be bit-identical to the C reference, no tolerance at all.
static const double STREAM_TOL = 1e-3;
static size_t check_axis(hls::stream<AXIS_PKT>& s, const Words& exp, const char* name){
  size_t bad=0, n=0, exact=0; double mx=0;
  while (!s.empty()){
    AXIS_PKT p=s.read();
    if (n<exp.size()){
      if (p.data==exp[n]) exact++;
      bool beat_bad=false;
      for (int k=0;k<16;k++){ double d=std::fabs((double)get_lane(p.data,k)-(double)get_lane(exp[n],k)); if (!(d<=STREAM_TOL)) beat_bad=true; if (d>mx) mx=d; }
#ifdef STRICT_BITEXACT
      beat_bad = (p.data != exp[n]);
#endif
      if (beat_bad) bad++;
    } else bad++;
    n++;
  }
  if (n!=exp.size()) { printf("ERROR: %s carried %zu beats, expected %zu\n", name, n, exp.size()); bad++; }
#ifdef STRICT_BITEXACT
  printf("%s [STRICT bit-exact]: %zu beats (expected %zu) | max|diff|=%.3e | %zu beats NOT bit-identical\n",
         name, n, exp.size(), mx, bad);
#else
  printf("%s: %zu beats (expected %zu) | max|diff|=%.3e | %zu beats over tol %.0e | %zu beats bit-identical\n",
         name, n, exp.size(), mx, bad, STREAM_TOL, exact);
#endif
  return bad;
}

int main(){
  const int    BPR  = GRID_COLS / WIDTH_FACTOR;      // 64
  const size_t NW   = MIDDLE_REGION;
  const int    OROWS= PART_ROWS;                      // 720
  const int    RIN  = (int)(NW / BPR);
  const int    W    = GRID_COLS;
  const unsigned total = TOTAL_ITERS;
  const unsigned passes = (total + TOTAL_STAGES - 1) / TOTAL_STAGES;
#if defined(COSIM_IO)
  const char* mode = "COSIM_IO (top=unikernel)";
#elif defined(COSIM_SLR)
  const char* mode = "COSIM_SLR (top=jacobi_slr, stage_base=8)";
#else
  const char* mode = "SYSTEM (3 kernels as threads)";
#endif
  printf("3-SLR TB [%s] | grid %dx%d | %d PEs x %d kernels = %d stages/pass | total_iters=%u | passes=%u\n",
         mode, GRID_ROWS, GRID_COLS, STAGE_COUNT, NUM_CHAINS, TOTAL_STAGES, total, passes);
  bool geom_ok = (total >= 1) && (total <= MAX_ITERS) && (OROWS + 2*(int)total <= RIN);

  Words b0(NW), b1(NW);
  for (size_t t=0;t<NW;t++){
    INTERFACE_WIDTH w=0; int r=(int)(t/BPR), bc=(int)(t%BPR);
    for (int k=0;k<16;k++) set_lane(w,k, field(r, bc*16+k));
    b0[t]=w; b1[t]=w;                                 // both filled so halo is defined
  }
  size_t stream_errors = 0;

#if defined(COSIM_IO) || defined(COSIM_SLR)
  // ---- pure C reference of all passes (same ping-pong as the kernel), recording every inter-kernel stream ----
  Words r0 = b0, r1 = b1;
  Words exp_to_chain, exp_slr1_out, exp_from_chain;     // all passes concatenated
  for (unsigned p=0; p<passes; p++){
    const int rem = (int)(total - p*TOTAL_STAGES);
    Words& src = (p & 1u) ? r1 : r0;
    Words& dst = (p & 1u) ? r0 : r1;
    Words in(src.begin(), src.begin() + (GRID_COLS/WIDTH_FACTOR*PART_ROWS + (TOP_APPEND+BOTTOM_APPEND)*rem));
    Words s0 = chain_ref(in, rem, 0);                  // SLR0 stages 0..7
    Words s1 = chain_ref(s0, rem, 1*STAGE_COUNT);      // SLR1 stages 8..15
    Words s2 = chain_ref(s1, rem, 2*STAGE_COUNT);      // SLR2 stages 16..23
    exp_to_chain.insert(exp_to_chain.end(), s0.begin(), s0.end());
    exp_slr1_out.insert(exp_slr1_out.end(), s1.begin(), s1.end());
    exp_from_chain.insert(exp_from_chain.end(), s2.begin(), s2.end());
    for (size_t i=0;i<s2.size();i++) dst[i]=s2[i];      // write-back (ping-pong)
  }
#endif

#if defined(COSIM_IO)
  hls::stream<AXIS_PKT> to_chain("to_chain"), from_chain("from_chain");
  push_axis(from_chain, exp_from_chain);               // what SLR2 would return, all passes
  unikernel(b0.data(), b1.data(), to_chain, from_chain, total);   // the ONE top call
  stream_errors += check_axis(to_chain, exp_to_chain, "to_chain (unikernel -> SLR1)");
  if (!from_chain.empty()) { printf("ERROR: from_chain not fully consumed\n"); stream_errors++; }
  const Words& res = (passes & 1u) ? b1 : b0;
#elif defined(COSIM_SLR)
  hls::stream<AXIS_PKT> s_in("s_in"), s_out("s_out");
  push_axis(s_in, exp_to_chain);                       // what SLR0 sends, all passes
  jacobi_slr(s_in, s_out, total, 1*STAGE_COUNT);       // the ONE top call
  stream_errors += check_axis(s_out, exp_slr1_out, "s_out (SLR1 -> SLR2)");
  if (!s_in.empty()) { printf("ERROR: s_in not fully consumed\n"); stream_errors++; }
  const Words& res = (passes & 1u) ? r1 : r0;          // grid check below validates the C reference
#else
  // the three kernels, started together (consumers first, like the host does)
  hls::stream<AXIS_PKT> s01("io->slr1"), s12("slr1->slr2"), s20("slr2->io");
  std::thread k1([&]{ jacobi_slr(s01, s12, total, 1*STAGE_COUNT); });   // SLR1: stages 8..15
  std::thread k2([&]{ jacobi_slr(s12, s20, total, 2*STAGE_COUNT); });   // SLR2: stages 16..23
  unikernel(b0.data(), b1.data(), s01, s20, total);                     // SLR0: HBM + stages 0..7
  k1.join(); k2.join();
  if (!(s01.empty() && s12.empty() && s20.empty())) { printf("ERROR: beats left in the inter-kernel streams\n"); stream_errors++; }
  const Words& res = (passes & 1u) ? b1 : b0;
#endif

  // golden: `total` Jacobi sweeps on the same field
  std::vector<float> g((size_t)RIN*W), gn((size_t)RIN*W);
  for (int r=0;r<RIN;r++) for (int c=0;c<W;c++) g[(size_t)r*W+c]=field(r,c);
  for (unsigned it=0; it<total; it++){
    for (int r=0;r<RIN;r++) for (int c=0;c<W;c++){
      // row-major neighbours (same definition as the streaming kernel): left of col 0 is the last cell of
      // the previous row, right of col 1023 is the first cell of the next row. Only the first/last BUFFER
      // rows stay fixed; they are >= N rows away from every compared output cell.
      if (r==0||r==RIN-1){ gn[(size_t)r*W+c]=g[(size_t)r*W+c]; continue; }
      gn[(size_t)r*W+c]=(g[(size_t)r*W+c]+g[(size_t)r*W+c-1]+g[(size_t)r*W+c+1]
                        +g[(size_t)(r-1)*W+c]+g[(size_t)(r+1)*W+c])/5.0f;
    }
    g.swap(gn);
  }

  // compare the WHOLE output grid: output row o == golden row o+N (each iteration shifts 1 row)
  const int r0_ = 0, r1_ = OROWS, c0 = 0, c1 = W;
  double sum=0, mx=0; size_t n=0;
  if (geom_ok) for (int o=r0_;o<r1_;o++) for (int c=c0;c<c1;c++){
    float hw = get_lane(res[(size_t)o*BPR + c/16], c%16);
    double e=std::fabs((double)hw-(double)g[(size_t)(o+total)*W+c]);
    sum+=e; mx=std::max(mx,e); n++;
  }
  const double TOL = 1e-2;
  bool ok = geom_ok && (stream_errors == 0) && (n > 0) && (mx < TOL);
  printf("grid: rows[%d,%d) cols[%d,%d) = %zu cells | offset=%u | mean|err|=%.3e  max|err|=%.3e  (tol %.0e)%s\n",
         r0_, r1_, c0, c1, n, total, n? sum/(double)n : 0.0, mx, TOL, geom_ok? "" : "  [BAD GEOMETRY: need 1 <= TOTAL_ITERS <= MAX_ITERS]");
  if (n){ int o=(r0_+r1_)/2, c=(c0+c1)/2;
    printf("sample (r%d,c%d): HW=%.5f G=%.5f\n", o, c, get_lane(res[(size_t)o*BPR + c/16], c%16), g[(size_t)(o+total)*W+c]); }
  printf("\n%s\n", ok ? "3-SLR TB PASSED" : "3-SLR TB FAILED");
  return ok ? 0 : 1;
}
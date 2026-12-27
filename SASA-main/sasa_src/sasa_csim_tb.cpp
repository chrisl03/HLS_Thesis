// sasa_csim_tb.cpp — csim/cosim testbench of the HLS port of SASA's Spatial_S codegen, COUNT=15, 3-SLR split:
//   unikernel_top = groups 0..4, unikernel_mid = groups 5..9, unikernel_bot = groups 10..14, linked by AXI4-Stream.
// Build flags: -DTOTAL_ITERS=<N> (default 5); -DGRID_ROWS=60 -DITERATION=8 (same flags on kernel AND TB) for a
//              fast small-grid cosim; -DSTRICT_BITEXACT: demand bit-identical results (no unsafe_math);
//              -DTB_CU=0|1|2 : test ONLY that kernel (unikernel_top|mid|bot) -> this is what cosim runs. The halo
//                rows its neighbour kernels would send are known in advance (they are rows of the neighbours'
//                source, the same in every pass), so the TB pre-fills its input streams with them and checks what
//                it sends on its output streams;
//              no TB_CU (default) : the 3 kernels together, as threads linked by streams (= the xclbin). csim only.
//
// The port keeps SASA's behaviour EXACTLY, so the TB checks the kernel against what SASA's code does
// (model below), NOT against N Jacobi iterations. G = PART_ROWS*64 words, buffer = [top halo 64][own part G][bottom 65].
// Every pass of group k (inter_kernel_* never swaps source/product, so every pass reads the ORIGINAL source_k):
//   1. halo exchange: sends source_k[G..G+64) (last row) down and source_k[64..129) (first row + 1 word) up;
//      what comes from above is written to product_k[0..64), what comes from below to product_k[G+64..G+129)
//   2. main loop: product_k[129 + j] = stencil(source_k, centre word 64 + j), j = 0..G-1
//      (this overwrites the bottom halo written in 1.)
// So at the end, for any N >= 1:
//   product_k[0..64)      = source_{k-1}[G..G+64)  (k >= 1, bit-exact copy)   | k = 0: initial value
//   product_k[64..129)    = initial value (never written)
//   product_k[129..G+129) = stencil(source_k, centre word t-65)
//   product_k[G+129..)    = initial value
//   source_k              = unchanged
//   kernel-boundary streams: N x (64 words down) and N x (65 words up), all consumed
//   i.e. the result is ONE Jacobi iteration whatever N is; the exchanged halos are never used.
// Data: source_k word t = row k*PART_ROWS + t/64 of one global field + 16*k (the +16*k tag makes the rows that
//       come from the neighbour distinguishable from the group's own rows), product_k = a marker.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include "JACOBI2D.h"
#ifndef TB_CU
#include <thread>
#include <functional>
#endif

#ifndef TOTAL_ITERS
#define TOTAL_ITERS 5
#endif

typedef ap_axiu<DWIDTH, 0, 0, 0> axis_t;
typedef hls::stream<axis_t> S;
#define BUFS INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, \
             INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*, INTERFACE_WIDTH*
void unikernel_top(BUFS, uint32_t iters, S& down_out, S& up_in);
void unikernel_mid(BUFS, uint32_t iters, S& top_in, S& top_out, S& bot_out, S& bot_in);
void unikernel_bot(BUFS, uint32_t iters, S& top_in, S& top_out);

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline uint32_t get_bits(const INTERFACE_WIDTH& w, int k){ return (uint32_t)w.range(k*32+31,k*32); }
static inline float field(int r, int c){ return (float)(((r*GRID_COLS + c) % 997)) * 0.01f; }
static const float MARK = -7.0f;                               // product_k initial value (never a result here)

typedef std::vector<std::vector<INTERFACE_WIDTH>> Bufs;
static const int G   = GRID_COLS/WIDTH_FACTOR*PART_ROWS;       // words of one part
static const int APP = TOP_APPEND + BOTTOM_APPEND;             // 129

// fill a stream with N copies of src[a..a+n) (what the neighbour kernel sends)
static void prefill(S& s, const std::vector<INTERFACE_WIDTH>& src, int a, int n, unsigned N){
  for (unsigned p = 0; p < N; p++) for (int i = 0; i < n; i++){ axis_t v; v.data = src[a + i]; v.keep = -1; v.strb = -1; v.last = 0; s.write(v); }
}
// check that a stream holds exactly N copies of src[a..a+n), last only on the final word
static bool check_out(const char* name, S& s, const std::vector<INTERFACE_WIDTH>& src, int a, int n, unsigned N){
  size_t cnt = 0, bad = 0, badlast = 0;
  while (!s.empty()){
    axis_t v = s.read();
    if (cnt < (size_t)n*N && v.data != src[a + (int)(cnt % n)]) bad++;
    if ((int)v.last != (cnt == (size_t)n*N - 1 ? 1 : 0)) badlast++;
    cnt++;
  }
  bool ok = (cnt == (size_t)n*N) && bad == 0 && badlast == 0;
  printf("  stream %-8s: [%s] %zu words (expected %u x %d), %zu wrong, last flag %s\n", name, ok ? "PASS" : "FAIL",
         cnt, N, n, bad, badlast ? "WRONG" : "ok");
  return ok;
}
static bool check_drained(const char* name, S& s){
  size_t left = 0; while (!s.empty()){ s.read(); left++; }
  printf("  stream %-8s: [%s] %s\n", name, left ? "FAIL" : "PASS", left ? "NOT fully consumed" : "fully consumed");
  return left == 0;
}

// the model above, for group k (src = inputs of all groups, prd = product_k after the run)
static bool check_group(int k, const Bufs& src0, const Bufs& src, const std::vector<INTERFACE_WIDTH>& prd, unsigned N){
  const size_t NW = MIDDLE_REGION; const long W = GRID_COLS; const size_t WR_END = (size_t)APP + G;
#ifdef STRICT_BITEXACT
  const double TOL = 0.0;
#else
  const double TOL = 1e-2;     // -unsafe_math_optimizations may reorder the float adds in the RTL
#endif
  std::vector<float> s((size_t)NW*16);
  for (size_t t = 0; t < NW; t++) for (int l = 0; l < 16; l++) s[t*16 + l] = get_lane(src0[k][t], l);
  size_t src_changed = 0, bad_written = 0, bad_halo = 0, bad_untouched = 0; double mx = 0;
  for (size_t t = 0; t < NW; t++){
    if (src[k][t] != src0[k][t]) src_changed++;
    for (int l = 0; l < 16; l++){
      float hw = get_lane(prd[t], l);
      if (t < (size_t)TOP_APPEND && k >= 1){                    // top halo, received from group k-1
        if (get_bits(prd[t], l) != get_bits(src0[k-1][G + t], l)) bad_halo++;
      } else if (t >= (size_t)APP && t < WR_END){
        long i = (long)(t - 65)*16 + l;                         // centre cell
        float ref = (s[i] + s[i-1] + s[i+1] + s[i-W] + s[i+W]) / (float)5;   // same order as the PE
        double e = std::fabs((double)hw - (double)ref); mx = std::max(mx, e);
        if (TOL == 0.0 ? (hw != ref) : (e >= TOL)) bad_written++;
      } else if (hw != MARK) bad_untouched++;
    }
  }
  bool ok = (src_changed == 0) && (bad_written == 0) && (bad_halo == 0) && (bad_untouched == 0);
  char halo[48];
  if (k == 0) snprintf(halo, sizeof halo, "n/a (first group)");
  else        snprintf(halo, sizeof halo, "from group %d: %s", k - 1, bad_halo ? "NO" : "yes");
  printf("  group %2d: [%s] product[%d..%zu) = 1 stencil step: %zu bad cells (max|err| %.3e) | top halo %s | rest untouched: %s | source unchanged: %s\n",
         k, ok ? "PASS" : "FAIL", APP, WR_END, bad_written, mx, halo, bad_untouched ? "NO" : "yes", src_changed ? "NO" : "yes");

  if (k == 0){   // information only: distance from N REAL Jacobi iterations (interior rows of group 0's buffer)
    const long R = (long)(NW / (GRID_COLS / WIDTH_FACTOR));
    std::vector<float> g(s.begin(), s.begin() + (size_t)R*W), gn(g.size());
    for (unsigned it = 0; it < N; it++){
      for (long i = 0; i < (long)g.size(); i++){
        long r = i / W; if (r == 0 || r == R-1){ gn[i] = g[i]; continue; }
        gn[i] = (g[i] + g[i-1] + g[i+1] + g[i-W] + g[i+W]) / 5.0f;
      }
      g.swap(gn);
    }
    double d = 0; size_t nc = 0;
    for (size_t t = APP; t < WR_END; t++) for (int l = 0; l < 16; l++){
      long i = (long)(t - 65)*16 + l, r = i / W;
      if (r >= (long)N + 1 && r < R - (long)N - 1){ d = std::max(d, std::fabs((double)get_lane(prd[t], l) - (double)g[i])); nc++; }
    }
    if (nc == 0) printf("  (info) group 0 vs %u REAL Jacobi iterations: n/a (no own row is %u rows away from the edges)\n", N, N + 1);
    else printf("  (info) group 0 vs %u REAL Jacobi iterations: max|diff| = %.3e  %s\n", N, d,
                N == 1 ? "(N=1: should be ~0)" : "(N>1: SASA's code does only 1 iteration, kept as in SASA)");
  }
  return ok;
}

int main(){
  const int    BPR = GRID_COLS / WIDTH_FACTOR;                 // 64 words per row
  const size_t NW  = MIDDLE_REGION;                            // words per buffer
  const int    K   = KERNEL_COUNT;
  const int    PR  = GRID_ROWS / KERNEL_COUNT;                 // rows per group
  const unsigned N = TOTAL_ITERS;
  const int    GPC = GROUPS_PER_CU;
#ifdef TB_CU
  const char* mode = TB_CU == 0 ? "ONLY unikernel_top (groups 0..4)" : TB_CU == 1 ? "ONLY unikernel_mid (groups 5..9)"
                                                                       : "ONLY unikernel_bot (groups 10..14)";
#else
  const char* mode = "the 3 kernels together (15 groups)";
#endif
  printf("SASA SPATIAL_S 3-SLR (HLS port) TB | grid %dx%d | %d groups x %d rows | iters=%u | buffer=%zu words | %s\n",
         GRID_ROWS, GRID_COLS, K, PR, N, NW, mode);
  if (N < 1 || (size_t)APP + G > NW) { printf("BAD GEOMETRY\nTB FAILED\n"); return 1; }

  Bufs src(K, std::vector<INTERFACE_WIDTH>(NW)), prd(K, std::vector<INTERFACE_WIDTH>(NW));
  for (int k = 0; k < K; k++) for (size_t t = 0; t < NW; t++){
    INTERFACE_WIDTH a = 0, b = 0; int r = k*PR + (int)(t / BPR), bc = (int)(t % BPR);
    for (int l = 0; l < 16; l++){ set_lane(a, l, field(r, bc*16 + l) + 16.0f*k); set_lane(b, l, MARK); }
    src[k][t] = a; prd[k][t] = b;
  }
  const Bufs src0 = src;                                       // copy of the input
#define B10(c) src[(c)*5+0].data(), prd[(c)*5+0].data(), src[(c)*5+1].data(), prd[(c)*5+1].data(), \
               src[(c)*5+2].data(), prd[(c)*5+2].data(), src[(c)*5+3].data(), prd[(c)*5+3].data(), \
               src[(c)*5+4].data(), prd[(c)*5+4].data()

  bool ok = true;
  int k_first = 0, k_last = K - 1;
#ifdef TB_CU
  k_first = TB_CU * GPC; k_last = k_first + GPC - 1;
  S s_in_top, s_out_top, s_out_bot, s_in_bot;                  // the links to the neighbour kernels
  if (TB_CU > 0)       prefill(s_in_top, src0[k_first - 1], G, TOP_APPEND, N);        // last row of group k_first-1
  if (TB_CU < NUM_CU-1) prefill(s_in_bot, src0[k_last + 1], TOP_APPEND, BOTTOM_APPEND, N); // first row+1 of group k_last+1
#if TB_CU == 0
  unikernel_top(B10(0), N, s_out_bot, s_in_bot);
#elif TB_CU == 1
  unikernel_mid(B10(1), N, s_in_top, s_out_top, s_out_bot, s_in_bot);
#else
  unikernel_bot(B10(2), N, s_in_top, s_out_top);
#endif
  for (int k = k_first; k <= k_last; k++) ok &= check_group(k, src0, src, prd[k], N);
  if (TB_CU > 0){        ok &= check_drained("top_in", s_in_top);
                         ok &= check_out("top_out", s_out_top, src0[k_first], TOP_APPEND, BOTTOM_APPEND, N); }
  if (TB_CU < NUM_CU-1){ ok &= check_out(TB_CU == 0 ? "down_out" : "bot_out", s_out_bot, src0[k_last], G, TOP_APPEND, N);
                         ok &= check_drained(TB_CU == 0 ? "up_in" : "bot_in", s_in_bot); }
#else
  S d45, u54, d910, u109;   // as stream_connect in system.cfg
  std::thread t[3] = {
    std::thread(unikernel_top, B10(0), N, std::ref(d45), std::ref(u54)),
    std::thread(unikernel_mid, B10(1), N, std::ref(d45), std::ref(u54), std::ref(d910), std::ref(u109)),
    std::thread(unikernel_bot, B10(2), N, std::ref(d910), std::ref(u109)) };
  for (auto& x : t) x.join();
  for (int k = k_first; k <= k_last; k++) ok &= check_group(k, src0, src, prd[k], N);
  ok &= check_drained("4->5", d45); ok &= check_drained("5->4", u54);
  ok &= check_drained("9->10", d910); ok &= check_drained("10->9", u109);
#endif
  printf("\n%s\n", ok ? "SASA SPATIAL_S TB PASSED — the HLS port does exactly what SASA's code does, no deadlock"
                      : "SASA SPATIAL_S TB FAILED");
  return ok ? 0 : 1;
}
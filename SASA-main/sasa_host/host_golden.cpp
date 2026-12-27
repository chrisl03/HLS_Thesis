// host_golden.cpp — HARDWARE check of the HLS port of SASA's Spatial_S codegen (COUNT=15, 3-SLR split:
// unikernel_top = groups 0..4, unikernel_mid = 5..9, unikernel_bot = 10..14, linked by AXI4-Stream).
// Group k = group k % 5 of kernel k / 5. All 3 kernels are started for every run.
//
// The port keeps SASA's behaviour exactly, so the check is "the FPGA does what SASA's code does".
// G = PART_ROWS*64 words, buffer = [top halo 64][own part G][bottom halo 65]. Every pass of group k reads the
// ORIGINAL source_k (no ping-pong): halo exchange with the neighbours (top halo -> product_k[0..64), bottom halo
// -> product_k[G+64..G+129)), then main loop product_k[129 + j] = stencil(source_k, centre word 64 + j).
// At the end, for any N:
//   product_k[0..64)      = source_{k-1}[G..G+64)  (k >= 1, bit-exact)   | k = 0: what the host wrote
//   product_k[129..G+129) = stencil(source_k, centre word t-65)          (overwrites the bottom halo)
//   product_k[t]          = what the host wrote                          elsewhere
//   source_k              = unchanged
//   = ONE Jacobi iteration, whatever N is; the exchanged halos are never used. The program also prints the
//   distance from N REAL iterations (information: 0 for N=1, large for N>1 = SASA's bug, kept on purpose).
// Data: source_k word t = row k*PART_ROWS + t/64 of one global field + 16*k (tag: the rows from the neighbour
//       are distinguishable from the group's own rows), product_k = marker -7.0.
//
// Usage:  ./golden.exe <xclbin> [device_id]
#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "JACOBI2D.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline float field(int r, int c){ return (float)(((r*GRID_COLS + c) % 997)) * 0.01f; }
static const float MARK = -7.0f;

int main(int argc, char** argv){
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id = (argc > 2) ? std::atoi(argv[2]) : 0;

  const int    K   = KERNEL_COUNT;
  const int    BPR = GRID_COLS / WIDTH_FACTOR;     // 64 words per row
  const size_t NW  = MIDDLE_REGION;
  const int    PR  = GRID_ROWS / KERNEL_COUNT;     // 180
  const int    G   = GRID_COLS/WIDTH_FACTOR*PART_ROWS;
  const int    APP = TOP_APPEND + BOTTOM_APPEND;   // 129
  const long   W   = GRID_COLS;
  const size_t WR_END = (size_t)APP + G;           // first address NOT written by the main loop
  const size_t nbytes = NW * (DWIDTH/8);

  printf("SASA SPATIAL_S (HLS port, 3 SLR) HARDWARE CHECK | grid %dx%d | %d groups x %d rows = %d kernels x %d | buffer=%zu words\n",
         GRID_ROWS, GRID_COLS, K, PR, NUM_CU, GROUPS_PER_CU, NW);

  xrt::device device(device_id);
  std::cout << "Device[" << device_id << "]: " << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);
  const char* KNAME[NUM_CU] = { "unikernel_top", "unikernel_mid", "unikernel_bot" };
  std::vector<xrt::kernel> kr; std::vector<xrt::run> rn;
  for (int c = 0; c < NUM_CU; c++) kr.emplace_back(device, uuid, KNAME[c]);
  std::vector<xrt::bo> bo; std::vector<INTERFACE_WIDTH*> p;     // a = 2k: source_k, a = 2k+1: product_k (group k)
  for (int a = 0; a < 2*K; a++){
    const int k = a / 2, c = k / GROUPS_PER_CU, g = k % GROUPS_PER_CU;
    bo.emplace_back(device, nbytes, kr[c].group_id(2*g + a % 2)); p.push_back(bo[a].map<INTERFACE_WIDTH*>());
  }
  for (int c = 0; c < NUM_CU; c++){
    rn.emplace_back(kr[c]);
    for (int g = 0; g < GROUPS_PER_CU; g++){
      const int k = c*GROUPS_PER_CU + g;
      rn[c].set_arg(2*g, bo[2*k]);
      rn[c].set_arg(2*g + 1, bo[2*k + 1]);
    }
  }

  // input of every group (flat floats) for the model
  std::vector<std::vector<float>> s(K, std::vector<float>(NW*16));
  for (int k = 0; k < K; k++) for (size_t t = 0; t < NW; t++) for (int l = 0; l < 16; l++)
    s[k][t*16 + l] = field(k*PR + (int)(t / BPR), (int)(t % BPR)*16 + l) + 16.0f*k;

  const unsigned NLIST[] = {1, 4, 16, 64, 256};
  bool all_ok = true;
  for (unsigned N : NLIST){
    for (int k = 0; k < K; k++){
      for (size_t t = 0; t < NW; t++){
        INTERFACE_WIDTH a = 0, b = 0;
        for (int l = 0; l < 16; l++){ set_lane(a, l, s[k][t*16 + l]); set_lane(b, l, MARK); }
        p[2*k][t] = a; p[2*k+1][t] = b;
      }
      bo[2*k].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      bo[2*k+1].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    for (int c = 0; c < NUM_CU; c++) rn[c].set_arg(2*GROUPS_PER_CU, N);   // arg 10 = iters
    for (int c = 0; c < NUM_CU; c++) rn[c].start();
    for (int c = 0; c < NUM_CU; c++) rn[c].wait();

    bool okN = true;
    printf("  N=%3u:\n", N);
    for (int k = 0; k < K; k++){
      bo[2*k].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      bo[2*k+1].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    }
    for (int k = 0; k < K; k++){
      size_t src_changed = 0, bad_written = 0, bad_halo = 0, bad_untouched = 0; double mx = 0;
      for (size_t t = 0; t < NW; t++) for (int l = 0; l < 16; l++){
        if (get_lane(p[2*k][t], l) != s[k][t*16 + l]) src_changed++;
        float hw = get_lane(p[2*k+1][t], l);
        if (t < (size_t)TOP_APPEND && k >= 1){                  // top halo, received from group k-1
          if (hw != s[k-1][((size_t)G + t)*16 + l]) bad_halo++;
        } else if (t >= (size_t)APP && t < WR_END){
          long i = (long)(t - 65)*16 + l;
          float ref = (s[k][i] + s[k][i-1] + s[k][i+1] + s[k][i-W] + s[k][i+W]) / (float)5;   // same order as the PE
          double e = std::fabs((double)hw - (double)ref); mx = std::max(mx, e);
          if (e >= 1e-2) bad_written++;
        } else if (hw != MARK) bad_untouched++;
      }
      bool gk = (src_changed == 0) && (bad_written == 0) && (bad_halo == 0) && (bad_untouched == 0);
      okN &= gk;
      char halo[48];
      if (k == 0) snprintf(halo, sizeof halo, "n/a (first group)");
      else        snprintf(halo, sizeof halo, "from group %d: %s", k - 1, bad_halo ? "NO" : "yes");
      printf("    group %d: [%s] product[%d..%zu) = 1 stencil step: %zu bad (max|err| %.3e) | top halo %s | rest untouched: %s | source unchanged: %s\n",
             k, gk ? "PASS" : "FAIL", APP, WR_END, bad_written, mx, halo, bad_untouched ? "NO" : "yes", src_changed ? "NO" : "yes");
    }
    // information: group 0 vs N REAL Jacobi iterations (interior rows of its buffer)
    {
      const long R = (long)(NW / BPR);
      std::vector<float> g(s[0].begin(), s[0].begin() + (size_t)R*W), gn(g.size());
      for (unsigned it = 0; it < N; it++){
        for (long i = 0; i < (long)g.size(); i++){
          long r = i / W; if (r == 0 || r == R-1){ gn[i] = g[i]; continue; }
          gn[i] = (g[i] + g[i-1] + g[i+1] + g[i-W] + g[i+W]) / 5.0f;
        }
        g.swap(gn);
      }
      double d = 0; size_t nc = 0;            // nc = compared cells (0 when N is so large that no own row is far enough from the edges)
      for (size_t t = APP; t < WR_END; t++) for (int l = 0; l < 16; l++){
        long i = (long)(t - 65)*16 + l, r = i / W;
        if (r >= (long)N + 1 && r < R - (long)N - 1){ d = std::max(d, std::fabs((double)get_lane(p[1][t], l) - (double)g[i])); nc++; }
      }
      if (nc == 0) printf("    (info) group 0 vs %u REAL Jacobi iterations: n/a (no own row is %u rows away from the edges)\n", N, N + 1);
      else printf("    (info) group 0 vs %u REAL Jacobi iterations: max|diff| = %.3e %s\n", N, d,
             N == 1 ? "(N=1: ~0)" : "(N>1: SASA's code does only 1 iteration)");
    }
    all_ok &= okN;
  }
  printf("\n==== %s ====\n", all_ok ? "HARDWARE == SASA's CODE (N = 1/4/16/64/256)" : "HARDWARE CHECK FAILED");
  return all_ok ? 0 : 2;
}
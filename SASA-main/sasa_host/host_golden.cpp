// host_golden.cpp — HARDWARE correctness check of the Hybrid_R design (SASA COUNT=3, REPEAT=4, overlap).
//
// 3 groups = 3 CUs (unikernel_1/_2/_3), each one 240-row tile + the halo rows of all N iterations, 4 PEs, on-device
// ping-pong (ceil(N/4) passes; result in buf1 if the pass count is odd, else in buf0). No communication between groups.
//
// For N = 1, 4, 8, 16, 64, 256 (1, 1, 2, 4, 16, 64 passes):
//   1. fill BOTH buffers of group k with GLOBAL rows k*240 - N + j (j = buffer row), non-harmonic sawtooth field
//      (with N iterations, output row o is input row o+N)
//   2. run the 3 CUs once with total_iters = N
//   3. CPU golden = N Jacobi sweeps on the same global field (row-major neighbours, like the streaming stencil;
//      its first/last row fixed, more than 256 rows away from every compared cell)
//   4. compare output row o of group k with golden global row k*240 + o: the WHOLE 720 x 1024 grid, for every N.
//
// Usage:  ./golden.exe <xclbin> [device_id]
#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <unistd.h>
#include "JACOBI2D.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>

static inline void set_lane(INTERFACE_WIDTH& w, int k, float f){ uint32_t b; std::memcpy(&b,&f,4); w.range(k*32+31,k*32)=b; }
static inline float get_lane(const INTERFACE_WIDTH& w, int k){ uint32_t b=(uint32_t)w.range(k*32+31,k*32); float f; std::memcpy(&f,&b,4); return f; }
static inline float field(long r, int c){ long v = (r*GRID_COLS + c) % 997; if (v < 0) v += 997; return (float)v * 0.01f; }

int main(int argc, char** argv){
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id = (argc > 2) ? std::atoi(argv[2]) : 0;

  const int    BPR   = GRID_COLS / WIDTH_FACTOR;     // 64 words per row
  const size_t NW    = MIDDLE_REGION;                // words per buffer (tile + halo)
  const int    PR    = PART_ROWS;                    // 240 rows per group
  const int    K     = KERNEL_COUNT;
  const int    RIN   = (int)(NW / BPR);              // full rows in a buffer
  const int    W     = GRID_COLS;
  const size_t nbytes= NW * (DWIDTH/8);

  printf("HYBRID_R GOLDEN (hardware) | grid %dx%d | %d groups x %d rows | %d stages/pass | buffer=%zu words\n",
         GRID_ROWS, GRID_COLS, K, PR, TOTAL_STAGES, NW);

  xrt::device device(device_id);
  std::cout << "Device[" << device_id << "]: " << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);
  const char* CU[3] = { "unikernel:{unikernel_1}", "unikernel:{unikernel_2}", "unikernel:{unikernel_3}" };
  std::vector<xrt::kernel> kr; std::vector<xrt::run> rn; std::vector<xrt::bo> bo; std::vector<INTERFACE_WIDTH*> p;
  for (int k = 0; k < K; k++){
    kr.emplace_back(device, uuid, CU[k]);
    for (int s = 0; s < 2; s++){ bo.emplace_back(device, nbytes, kr[k].group_id(s)); p.push_back(bo.back().map<INTERFACE_WIDTH*>()); }
    rn.emplace_back(kr[k]);
    rn[k].set_arg(0, bo[2*k]);
    rn[k].set_arg(1, bo[2*k+1]);
  }

  // CPU golden: ONE sweep up to 256 on global rows [-MAX_ITERS, (K-1)*PR + RIN), snapshots at the N of NLIST
  const unsigned NLIST[] = {1, 4, 8, 16, 64, 256};
  const int NT = 6;
  const int G0 = MAX_ITERS;                          // array index = global row + G0
  const int L  = G0 + (K-1)*PR + RIN;
  std::vector<float> g((size_t)L*W), gn((size_t)L*W);
  std::vector<std::vector<float>> snap(NT);
  for (int e=0;e<L;e++) for (int c=0;c<W;c++) g[(size_t)e*W+c]=field(e - G0, c);
  int si = 0;
  for (unsigned it=1; it<=NLIST[NT-1]; it++){
    for (int e=0;e<L;e++) for (int c=0;c<W;c++){
      size_t i=(size_t)e*W+c;
      if (e==0||e==L-1){ gn[i]=g[i]; continue; }
      gn[i]=(g[i]+g[i-1]+g[i+1]+g[i-W]+g[i+W])/5.0f;
    }
    g.swap(gn);
    if (si<NT && it==NLIST[si]) { snap[si]=g; si++; }
  }

  bool all_ok = true;
  for (int t=0; t<NT; t++){
    const unsigned N = NLIST[t];
    const unsigned P = (N + TOTAL_STAGES - 1) / TOTAL_STAGES;
    if (N < 1 || N > MAX_ITERS || PR + 2*(int)N > RIN) {
      printf("  [SKIP] N=%u not supported by this build (needs 1 <= N <= MAX_ITERS=%d)\n", N, MAX_ITERS);
      all_ok = false; continue;
    }
    // 1. fill both buffers of every group with its tile + halo, push to HBM
    for (int k=0;k<K;k++){
      for (size_t w=0; w<NW; w++){
        INTERFACE_WIDTH v=0; int j=(int)(w/BPR), bc=(int)(w%BPR);
        for (int l=0;l<16;l++) set_lane(v,l, field((long)k*PR - (long)N + j, bc*16+l));
        p[2*k][w]=v; p[2*k+1][w]=v;
      }
      bo[2*k].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      bo[2*k+1].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    // 2. one launch of the 3 CUs = all P passes on-device
    for (int k=0;k<K;k++) rn[k].set_arg(2, N);
    for (int k=0;k<K;k++) rn[k].start();
    for (int k=0;k<K;k++) rn[k].wait();
    usleep(2000);

    // 3./4. read the buffer that holds the final pass, compare every group's whole tile
    const std::vector<float>& G = snap[t];
    double sum=0, mx=0; size_t n=0;
    for (int k=0;k<K;k++){
      auto& rbo = (P & 1u) ? bo[2*k+1] : bo[2*k];
      auto* rp  = (P & 1u) ? p[2*k+1]  : p[2*k];
      rbo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      for (int o=0; o<PR; o++) for (int c=0; c<W; c++){
        float hw = get_lane(rp[(size_t)o*BPR + c/16], c%16);
        double e = std::fabs((double)hw - (double)G[(size_t)(k*PR + o + G0)*W + c]);
        sum+=e; mx=std::max(mx,e); n++;
      }
    }
    const double TOL = 1e-2;
    bool ok = (n > 0) && (mx < TOL);
    all_ok &= ok;
    printf("  [%s] N=%3u (%2u passes, result in buf%d) | 3 groups, rows [0,%d) cols [0,%d) = %zu cells | mean|err|=%.3e max|err|=%.3e\n",
           ok?"PASS":"FAIL", N, P, (P&1u)?1:0, K*PR, W, n, n? sum/(double)n : 0.0, mx);
  }
  printf("\n==== %s ====\n", all_ok ? "HYBRID_R HARDWARE GOLDEN PASSED (1/4/8/16/64/256)" : "HYBRID_R HARDWARE GOLDEN FAILED");
  return all_ok ? 0 : 2;
}
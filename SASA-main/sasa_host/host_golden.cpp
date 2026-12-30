// host_golden.cpp — HARDWARE correctness check of the 3-SLR temporal chain (24 PEs, on-device ping-pong).
// QUADS: 24 PEs in groups of 4, no intermediate division: stages 4j..4j+2 = sum of the 5 points (no /5),
//        stage 4j+3 = sum / 625 (fdiv_by_625). 4 iterations = 16 fadd + 1 division. N must be a multiple of 4.
//
// Kernels: unikernel (SLR0: HBM, ping-pong, PEs 0..7) -> jacobi_slr_1 (SLR1: PEs 8..15) -> jacobi_slr_2
// (SLR2: PEs 16..23) -> back to unikernel, via AXI4-Stream (system.cfg stream_connect). ONE launch of the
// three kernels does ceil(N/24) passes, alternating buf0->buf1 / buf1->buf0. Result ends in buf1 if the
// pass count is odd, else in buf0.
//
// For N = 4, 8, 16, 64, 256 (1, 1, 1, 3, 11 passes):
//   1. fill BOTH buffers with a non-harmonic sawtooth field (real data, not zeros)
//   2. run the three kernels once with total_iters = N
//   3. CPU golden = N Jacobi sweeps on the same field
//   4. compare kernel output row o with golden row o+N (each iteration shifts by 1 row)
//
// SASA overlap scheme: the buffers hold grid + halo for MAX_ITERS iterations, every pass keeps the halo
// the next passes need. The golden uses the same row-major neighbour definition as the streaming stencil,
// so the WHOLE 720 x 1024 output grid is compared, for every N.
//
// Usage:  ./golden.exe <xclbin> [device_id]
#include <iostream>
#include <vector>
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
static inline float field(int r, int c){ return (float)(((r*GRID_COLS + c) % 997)) * 0.01f; }

int main(int argc, char** argv){
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id = (argc > 2) ? std::atoi(argv[2]) : 0;

  const int    BPR   = GRID_COLS / WIDTH_FACTOR;     // 64 words per row
  const size_t NW    = MIDDLE_REGION;                // words per buffer (grid + halo)
  const int    OROWS = PART_ROWS;                    // 720 output rows
  const int    RIN   = (int)(NW / BPR);              // 736 full rows in a buffer
  const int    W     = GRID_COLS;
  const size_t nbytes= NW * (DWIDTH/8);

  printf("3-SLR PP GOLDEN (hardware) | grid %dx%d | %d stages/pass | buffer=%zu words (%zu bytes)\n",
         GRID_ROWS, GRID_COLS, TOTAL_STAGES, NW, nbytes);

  xrt::device device(device_id);
  std::cout << "Device[" << device_id << "]: " << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);
  auto krnl = xrt::kernel(device, uuid, "unikernel");
  auto bo0 = xrt::bo(device, nbytes, krnl.group_id(0));
  auto bo1 = xrt::bo(device, nbytes, krnl.group_id(1));
  auto p0 = bo0.map<INTERFACE_WIDTH*>();
  auto p1 = bo1.map<INTERFACE_WIDTH*>();
  auto kc1  = xrt::kernel(device, uuid, "jacobi_slr:{jacobi_slr_1}");   // SLR1
  auto kc2  = xrt::kernel(device, uuid, "jacobi_slr:{jacobi_slr_2}");   // SLR2
  auto run = xrt::run(krnl);
  auto rc1 = xrt::run(kc1);
  auto rc2 = xrt::run(kc2);
  run.set_arg(0, bo0);                       // args 2,3 of unikernel are AXI streams: not set by the host
  run.set_arg(1, bo1);
  rc1.set_arg(3, (unsigned)(1*STAGE_COUNT)); // stage_base: SLR1 = stages 8..15
  rc2.set_arg(3, (unsigned)(2*STAGE_COUNT)); //             SLR2 = stages 16..23

  // CPU golden: sweep once up to 256, keep snapshots at 4, 8, 16, 64, 256 (QUADS: multiples of 4 only)
  const unsigned NLIST[] = {4, 8, 16, 64, 256};
  const int NT = 5;
  std::vector<float> g((size_t)RIN*W), gn((size_t)RIN*W);
  std::vector<std::vector<float>> snap(NT);
  for (int r=0;r<RIN;r++) for (int c=0;c<W;c++) g[(size_t)r*W+c]=field(r,c);
  int si = 0;
  for (unsigned it=1; it<=256; it++){
    for (int r=0;r<RIN;r++) for (int c=0;c<W;c++){
      size_t i=(size_t)r*W+c;
      // row-major neighbours, same definition as the streaming kernel (left of col 0 = end of previous
      // row, right of col 1023 = start of next row). Only first/last buffer rows stay fixed.
      if (r==0||r==RIN-1){ gn[i]=g[i]; continue; }
      gn[i]=(g[i]+g[i-1]+g[i+1]+g[i-W]+g[i+W])/5.0f;
    }
    g.swap(gn);
    if (si<NT && it==NLIST[si]) { snap[si]=g; si++; }
  }

  bool all_ok = true;
  for (int t=0; t<NT; t++){
    const unsigned N = NLIST[t];
    const unsigned P = (N + TOTAL_STAGES - 1) / TOTAL_STAGES;

    // 1. fill both buffers with the field, push to HBM
    for (size_t w=0; w<NW; w++){
      INTERFACE_WIDTH v=0; int r=(int)(w/BPR), bc=(int)(w%BPR);
      for (int k=0;k<16;k++) set_lane(v,k, field(r, bc*16+k));
      p0[w]=v; p1[w]=v;
    }
    bo0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo1.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    // 2. one launch of the 3 kernels = all P passes on-device (consumers started first)
    run.set_arg(4, N); rc1.set_arg(2, N); rc2.set_arg(2, N);
    rc1.start(); rc2.start(); run.start();
    run.wait(); rc2.wait(); rc1.wait();
    usleep(2000);

    // 3. read the buffer that holds the final pass
    auto& rbo = (P & 1u) ? bo1 : bo0;
    auto* rp  = (P & 1u) ? p1  : p0;
    rbo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    // 4. compare on the verified window, golden row = o + N
    const int r0 = 0, r1 = OROWS;          // WHOLE output grid: all 720 rows ...
    const int c0 = 0, c1 = W;              // ... and all 1024 columns
    if (N < 1 || N > MAX_ITERS || OROWS + 2*(int)N > RIN) {
      printf("  [SKIP] N=%u not supported by this build (needs 1 <= N <= MAX_ITERS=%d)\n", N, MAX_ITERS);
      all_ok = false; continue;
    }
    const std::vector<float>& G = snap[t];
    double sum=0, mx=0; size_t n=0;
    if (r1 > r0 && c1 > c0){
      for (int o=r0; o<r1; o++) for (int c=c0; c<c1; c++){
        float hw = get_lane(rp[(size_t)o*BPR + c/16], c%16);
        double e = std::fabs((double)hw - (double)G[(size_t)(o+N)*W + c]);
        sum+=e; mx=std::max(mx,e); n++;
      }
    }
    const double TOL = 1e-2;
    bool ok = (n > 0) && (mx < TOL);
    all_ok &= ok;
    printf("  [%s] N=%3u (%2u passes, result in buf%d) | window rows [%d,%d) cols [%d,%d) = %zu cells | mean|err|=%.3e max|err|=%.3e\n",
           ok?"PASS":"FAIL", N, P, (P&1u)?1:0, r0, r1, c0, c1, n, n? sum/(double)n : 0.0, mx);
    if (n){
      int o=(r0+r1)/2, c=(c0+c1)/2;
      printf("         sample (row %d, col %d): HW=%.6f  golden=%.6f\n",
             o, c, get_lane(rp[(size_t)o*BPR + c/16], c%16), G[(size_t)(o+N)*W + c]);
    }
  }
  printf("\n==== %s ====\n", all_ok ? "3-SLR PING-PONG HARDWARE GOLDEN PASSED (4/8/16/64/256)" : "PING-PONG HARDWARE GOLDEN FAILED");
  return all_ok ? 0 : 2;
}
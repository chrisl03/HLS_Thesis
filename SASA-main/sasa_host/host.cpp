// host.cpp — throughput sweep of the 3-SLR temporal chain (24 PEs, on-device ping-pong).
// QUADS: 24 PEs in groups of 4, no intermediate division: stages 4j..4j+2 = sum of the 5 points (no /5),
//        stage 4j+3 = sum / 625 (fdiv_by_625). 4 iterations = 16 fadd + 1 division. N must be a multiple of 4.
//
// unikernel (SLR0) + jacobi_slr_1 (SLR1) + jacobi_slr_2 (SLR2), connected by AXI4-Stream. ONE launch of the
// three kernels performs all ceil(total_iters/24) passes internally (buf0<->buf1), no per-pass host work.
// Timed: from starting the 3 kernels until all 3 have finished.
//
// Throughput = GRID_ROWS*GRID_COLS*total_iters / time. Data is zeros (timing is data-independent);
// correctness is checked separately by host_golden.cpp.
//
// Usage:  ./sasa_host.exe <xclbin> [device_id] [bench_iters] [N]   (N given: run only that iteration count)
//         QUADS: an N that is not a multiple of 4 is rounded up by the kernels (and counted that way here)
#include <iostream>
#include <vector>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <unistd.h>
#include "JACOBI2D.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>

int main(int argc, char** argv) {
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id] [bench_iters] [N]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id   = (argc > 2) ? std::atoi(argv[2]) : 0;
  const unsigned bench_iters = (argc > 3) ? std::atoi(argv[3]) : 20;
  const unsigned WARMUP      = 2;
  using clk = std::chrono::high_resolution_clock;

  const unsigned STAGE  = STAGE_COUNT;
  const size_t   NW     = MIDDLE_REGION;
  const size_t   nbytes = NW * (DWIDTH / 8);

  printf("JACOBI2D 3-SLR ping-pong bench | grid %dx%d | %d stages/pass | MIDDLE_REGION=%zu words | bench=%u\n",
         GRID_ROWS, GRID_COLS, TOTAL_STAGES, NW, bench_iters);

  xrt::device device(device_id);
  std::cout << "Device[" << device_id << "]: " << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);
  auto krnl = xrt::kernel(device, uuid, "unikernel");

  auto bo0 = xrt::bo(device, nbytes, krnl.group_id(0));
  auto bo1 = xrt::bo(device, nbytes, krnl.group_id(1));
  { auto a = bo0.map<INTERFACE_WIDTH*>(); auto b = bo1.map<INTERFACE_WIDTH*>();
    for (size_t i = 0; i < NW; i++) { a[i] = 0; b[i] = 0; } }
  bo0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo1.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto kc1 = xrt::kernel(device, uuid, "jacobi_slr:{jacobi_slr_1}");   // SLR1
  auto kc2 = xrt::kernel(device, uuid, "jacobi_slr:{jacobi_slr_2}");   // SLR2
  auto run = xrt::run(krnl);
  auto rc1 = xrt::run(kc1);
  auto rc2 = xrt::run(kc2);
  run.set_arg(0, bo0);                       // args 2,3 of unikernel are AXI streams: not set by the host
  run.set_arg(1, bo1);
  rc1.set_arg(3, (unsigned)(1*STAGE_COUNT)); // stage_base SLR1
  rc2.set_arg(3, (unsigned)(2*STAGE_COUNT)); // stage_base SLR2

  auto run_one = [&](unsigned N)->double {
    run.set_arg(4, N); rc1.set_arg(2, N); rc2.set_arg(2, N);
    auto t0 = clk::now();
    rc1.start(); rc2.start(); run.start();
    run.wait(); rc2.wait(); rc1.wait();
    auto t1 = clk::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  std::vector<unsigned> ITER_LIST = { 4, 8, 16, 64, 256 };      // SASA figure points (1/4/16/64/256) + 8; QUADS: no 1
  if (argc > 4) ITER_LIST = { (unsigned)std::atoi(argv[4]) };     // optional 4th arg: only this N

  printf("\n==== ping-pong throughput (one launch per N, avg of %u) ====\n", bench_iters);
  printf("  iter | passes |   avg ms   |  best ms   | GCells/s(avg) | GCells/s(best)\n");
  printf("  -----+--------+------------+------------+---------------+---------------\n");
  for (unsigned N : ITER_LIST) {
    if (N % 4u) { unsigned R4 = (N + 3u) & ~3u; printf("  (N=%u is not a multiple of 4: the kernels do %u iterations)\n", N, R4); N = R4; }   // QUADS
    for (unsigned w = 0; w < WARMUP; ++w) run_one(N);
    std::vector<double> ms; ms.reserve(bench_iters);
    for (unsigned i = 0; i < bench_iters; ++i) ms.push_back(run_one(N));
    double avg = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    double best= *std::min_element(ms.begin(), ms.end());
    double cells = (double)GRID_ROWS * (double)GRID_COLS * (double)N;
    unsigned passes = (N + TOTAL_STAGES - 1) / TOTAL_STAGES;
    printf("  %4u | %6u | %10.4f | %10.4f | %13.3f | %13.3f\n",
           N, passes, avg, best, cells/(avg/1e3)/1e9, cells/(best/1e3)/1e9);
  }
  std::cout << "\nProgram end" << std::endl;
  return 0;
}
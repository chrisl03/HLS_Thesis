// host.cpp — throughput sweep for the kernel-internal ping-pong unikernel (built by `make host`).
//
// unikernel(buf0, buf1, total_iters): ONE launch performs all ceil(total_iters/STAGE_COUNT)
// recirculation passes internally (buf0<->buf1 alternation). So each measured run is a single
// kernel launch with NO per-pass host overhead — this is the faithful measurement that can
// reveal whether throughput rises at high iteration counts (the paper's 256 uplift).
//
// Throughput = GRID_ROWS*GRID_COLS*total_iters / kernel_time.  Data is zeros (timing is
// data-independent / HBM-bound); correctness is proven separately by the cosim golden TB.
//
// Usage:  ./sasa_host.exe <xclbin> [device_id] [bench_iters]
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
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id] [bench_iters]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id   = (argc > 2) ? std::atoi(argv[2]) : 0;
  const unsigned bench_iters = (argc > 3) ? std::atoi(argv[3]) : 20;
  const unsigned WARMUP      = 2;
  using clk = std::chrono::high_resolution_clock;

  const unsigned STAGE  = STAGE_COUNT;
  const size_t   NW     = MIDDLE_REGION;
  const size_t   nbytes = NW * (DWIDTH / 8);

  printf("JACOBI2D ping-pong bench | grid %dx%d | STAGE_COUNT=%u | MIDDLE_REGION=%zu words | bench=%u\n",
         GRID_ROWS, GRID_COLS, STAGE, NW, bench_iters);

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

  auto run = xrt::run(krnl);
  run.set_arg(0, bo0);
  run.set_arg(1, bo1);

  auto run_one = [&](unsigned N)->double {
    run.set_arg(2, N);
    auto t0 = clk::now(); run.start(); run.wait(); auto t1 = clk::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  const unsigned ITER_LIST[] = { STAGE, 2*STAGE, 8*STAGE, 32*STAGE }; // 8, 16, 64, 256

  printf("\n==== ping-pong throughput (one launch per N, avg of %u) ====\n", bench_iters);
  printf("  iter | passes |   avg ms   |  best ms   | GCells/s(avg) | GCells/s(best)\n");
  printf("  -----+--------+------------+------------+---------------+---------------\n");
  for (unsigned N : ITER_LIST) {
    for (unsigned w = 0; w < WARMUP; ++w) run_one(N);
    std::vector<double> ms; ms.reserve(bench_iters);
    for (unsigned i = 0; i < bench_iters; ++i) ms.push_back(run_one(N));
    double avg = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    double best= *std::min_element(ms.begin(), ms.end());
    double cells = (double)GRID_ROWS * (double)GRID_COLS * (double)N;
    unsigned passes = (N + STAGE - 1) / STAGE;
    printf("  %4u | %6u | %10.4f | %10.4f | %13.3f | %13.3f\n",
           N, passes, avg, best, cells/(avg/1e3)/1e9, cells/(best/1e3)/1e9);
  }
  std::cout << "\nProgram end" << std::endl;
  return 0;
}
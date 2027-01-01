// host.cpp — throughput sweep of the Hybrid_R design (SASA COUNT=3, REPEAT=7, overlap): 3 groups x 7 PEs.
//
// unikernel_1 / _2 / _3 = the 3 spatial groups (3 CUs of the same kernel, one per SLR, own HBM pair each, no
// communication between them). ONE launch of each CU performs all ceil(total_iters/7) passes internally (buf0<->buf1).
// Timed: from starting the 3 CUs until all 3 have finished.
//
// Throughput = GRID_ROWS*GRID_COLS*total_iters / time. Data is zeros (timing is data-independent);
// correctness is checked separately by host_golden.cpp.
//
// Usage:  ./sasa_host.exe <xclbin> [device_id] [bench_iters] [N] [par]
//         N given: run only that iteration count; "par": the 3 start() calls are made from 3 threads released together
#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <thread>
#include <atomic>
#include "JACOBI2D.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>

int main(int argc, char** argv) {
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id] [bench_iters] [N] [par]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id   = (argc > 2) ? std::atoi(argv[2]) : 0;
  const unsigned bench_iters = (argc > 3) ? std::atoi(argv[3]) : 20;
  const bool     PAR         = (argc > 5) && std::string(argv[5]) == "par";
  const unsigned WARMUP      = 2;
  const int      K           = KERNEL_COUNT;
  using clk = std::chrono::high_resolution_clock;

  const size_t NW     = MIDDLE_REGION;
  const size_t nbytes = NW * (DWIDTH / 8);
  printf("JACOBI2D Hybrid_R bench | grid %dx%d | %d groups x %d rows | %d stages/pass | MIDDLE_REGION=%zu words | bench=%u%s\n",
         GRID_ROWS, GRID_COLS, K, (int)(PART_ROWS), TOTAL_STAGES, NW, bench_iters, PAR ? " | par" : "");

  xrt::device device(device_id);
  std::cout << "Device[" << device_id << "]: " << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);

  const char* CU[3] = { "unikernel:{unikernel_1}", "unikernel:{unikernel_2}", "unikernel:{unikernel_3}" };
  std::vector<xrt::kernel> kr; std::vector<xrt::run> rn; std::vector<xrt::bo> bo;   // bo[2k], bo[2k+1]: group k
  for (int k = 0; k < K; k++) {
    kr.emplace_back(device, uuid, CU[k]);
    for (int s = 0; s < 2; s++) {
      bo.emplace_back(device, nbytes, kr[k].group_id(s));              // this CU's port -> its HBM channel
      auto p = bo.back().map<INTERFACE_WIDTH*>();
      for (size_t i = 0; i < NW; i++) p[i] = 0;
      bo.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    rn.emplace_back(kr[k]);
    rn[k].set_arg(0, bo[2*k]);
    rn[k].set_arg(1, bo[2*k + 1]);
  }

  auto run_one = [&](unsigned N)->double {
    for (int k = 0; k < K; k++) rn[k].set_arg(2, N);
    auto t0 = clk::now();
    if (PAR) {
      std::atomic<int> ready(0); std::atomic<bool> go(false);
      std::vector<std::thread> th;
      for (int k = 0; k < K; k++)
        th.emplace_back([&, k]{ ready++; while (!go.load(std::memory_order_acquire)) {} rn[k].start(); });
      while (ready.load() < K) {}
      t0 = clk::now();
      go.store(true, std::memory_order_release);
      for (auto& t : th) t.join();
    } else {
      for (int k = 0; k < K; k++) rn[k].start();
    }
    for (int k = 0; k < K; k++) rn[k].wait();
    auto t1 = clk::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  std::vector<unsigned> ITER_LIST = { 1, 4, 8, 16, 64, 256 };   // SASA figure points (1/4/16/64/256) + 8
  if (argc > 4) ITER_LIST = { (unsigned)std::atoi(argv[4]) };     // optional 4th arg: only this N

  printf("\n==== Hybrid_R throughput (one launch of the %d CUs per N, avg of %u) ====\n", K, bench_iters);
  printf("  iter | passes |   avg ms   |  best ms   | GCells/s(avg) | GCells/s(best)\n");
  printf("  -----+--------+------------+------------+---------------+---------------\n");
  for (unsigned N : ITER_LIST) {
    if (N < 1 || N > MAX_ITERS) { printf("  %4u | skipped: needs 1 <= N <= MAX_ITERS=%d\n", N, MAX_ITERS); continue; }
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
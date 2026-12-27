// host.cpp — XRT port of SASA's generated host.cpp (Spatial_S, COUNT=15) + an iteration sweep.
//
// SASA's host (TAPA): 30 buffers of MIDDLE_REGION words (source_k / product_k, k = 0..14), all ZERO, one
// tapa::invoke(unikernel, ..., iter = ITERATION), prints the kernel time. No correctness check.
// 3-SLR port: the chain of 15 groups is 3 kernels of 5 groups, one per SLR: unikernel_top (groups 0..4),
// unikernel_mid (5..9), unikernel_bot (10..14), linked by AXI4-Stream (system.cfg). Group k is group g = k % 5
// of kernel k / 5. Same 30 zero buffers on their HBM channels (system.cfg).
// One measurement = start the 3 kernels, wait for all 3. Throughput = GRID_ROWS*GRID_COLS*N / time.
// The 3 kernels exchange halo rows, so they only finish if ALL 3 are started (no "only1" test here).
// Correctness (= "does what SASA's code does") is checked separately by host_golden.cpp.
//
// Usage:  ./sasa_host.exe <xclbin> [device_id] [bench_iters] [N] [rev|par]
//         N given: run only that iteration count; "rev": start the kernels in reverse order (unikernel_bot first);
//         "par": the 3 start() calls are made from 3 threads released at the same moment (instead of one after the other)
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
  if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id] [bench_iters] [N]\n"; return 1; }
  const std::string xclbin_path = argv[1];
  const unsigned device_id   = (argc > 2) ? std::atoi(argv[2]) : 0;
  const unsigned bench_iters = (argc > 3) ? std::atoi(argv[3]) : 20;
  const unsigned WARMUP      = 2;
  const bool     REV         = (argc > 5) && std::string(argv[5]) == "rev";   // start order: bot, mid, top
  const int      NSTART      = NUM_CU;                                        // all 3 kernels are always started
  const bool     PAR         = (argc > 5) && std::string(argv[5]) == "par";   // start the 3 kernels from parallel threads
  using clk = std::chrono::high_resolution_clock;

  const size_t NW     = MIDDLE_REGION;
  const size_t nbytes = NW * (DWIDTH / 8);
  printf("midle_region = %d\n", MIDDLE_REGION);                 // as SASA's host prints it
  printf("JACOBI2D Spatial_S (SASA codegen, HLS port, 3 SLR) bench | grid %dx%d | %d groups = %d kernels x %d | buffers for ITERATION=%d | bench=%u\n",
         GRID_ROWS, GRID_COLS, KERNEL_COUNT, NUM_CU, GROUPS_PER_CU, ITERATION, bench_iters);
  printf("kernel start order: %s\n", PAR ? "all 3 from parallel threads (par)"
                                     : REV ? "unikernel_bot, unikernel_mid, unikernel_top (rev)" : "unikernel_top, unikernel_mid, unikernel_bot");

  xrt::device device(device_id);
  std::cout << "Device[" << device_id << "]: " << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);

  // per kernel: args 0..9 = source_0, product_0, ..., source_4, product_4 (its 5 groups) ; arg 10 = iters ;
  // then its AXI4-Stream ports (connected by v++, not set by the host)
  const char* KNAME[NUM_CU] = { "unikernel_top", "unikernel_mid", "unikernel_bot" };
  std::vector<xrt::kernel> kr; std::vector<xrt::run> rn; std::vector<xrt::bo> bo;   // bo[2k], bo[2k+1]: group k
  for (int c = 0; c < NUM_CU; c++) kr.emplace_back(device, uuid, KNAME[c]);
  for (int k = 0; k < KERNEL_COUNT; k++) {
    const int c = k / GROUPS_PER_CU, g = k % GROUPS_PER_CU;
    for (int s = 0; s < 2; s++) {
      bo.emplace_back(device, nbytes, kr[c].group_id(2*g + s));   // this kernel's port -> its HBM channel
      auto p = bo.back().map<INTERFACE_WIDTH*>();
      for (size_t i = 0; i < NW; i++) p[i] = 0;                    // SASA: vector<INTERFACE_WIDTH>(MIDDLE_REGION) = zeros
      bo.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
  }
  for (int c = 0; c < NUM_CU; c++) {
    rn.emplace_back(kr[c]);
    for (int g = 0; g < GROUPS_PER_CU; g++) {
      const int k = c*GROUPS_PER_CU + g;
      rn[c].set_arg(2*g, bo[2*k]);
      rn[c].set_arg(2*g + 1, bo[2*k + 1]);
    }
  }

  auto run_one = [&](unsigned N)->double {
    for (int c = 0; c < NUM_CU; c++) rn[c].set_arg(2*GROUPS_PER_CU, N);
    auto t0 = clk::now();
    if (PAR) {
      // 3 threads wait on one flag; when it is set they all call start() at (almost) the same time
      std::atomic<int> ready(0); std::atomic<bool> go(false);
      std::vector<std::thread> th;
      for (int c = 0; c < NUM_CU; c++)
        th.emplace_back([&, c]{ ready++; while (!go.load(std::memory_order_acquire)) {} rn[c].start(); });
      while (ready.load() < NUM_CU) {}
      t0 = clk::now();                                              // time from the release of the threads
      go.store(true, std::memory_order_release);
      for (auto& t : th) t.join();
    } else {
      for (int i = 0; i < NSTART; i++) rn[REV ? NUM_CU - 1 - i : i].start();
    }
    for (int c = 0; c < NSTART; c++) rn[c].wait();
    auto t1 = clk::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  std::vector<unsigned> ITER_LIST = { 1, 4, 16, 64, 256 };         // SASA figure points
  if (argc > 4) ITER_LIST = { (unsigned)std::atoi(argv[4]) };     // optional 4th arg: only this N

  printf("\n==== Spatial_S throughput (one launch of the %d kernels per N, avg of %u) ====\n", NUM_CU, bench_iters);
  printf("  iter |   avg ms   |  best ms   | GCells/s(avg) | GCells/s(best)\n");
  printf("  -----+------------+------------+---------------+---------------\n");
  for (unsigned N : ITER_LIST) {
    if (N < 1 || N > ITERATION) { printf("  %4u | skipped: needs 1 <= N <= ITERATION=%d\n", N, ITERATION); continue; }
    for (unsigned w = 0; w < WARMUP; ++w) run_one(N);
    std::vector<double> ms; ms.reserve(bench_iters);
    for (unsigned i = 0; i < bench_iters; ++i) ms.push_back(run_one(N));
    double avg = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    double best= *std::min_element(ms.begin(), ms.end());
    double cells = (double)GRID_ROWS * (double)GRID_COLS * (double)N;
    
    printf("  %4u | %10.4f | %10.4f | %13.3f | %13.3f\n", N, avg, best, cells/(avg/1e3)/1e9, cells/(best/1e3)/1e9);
  }
  std::cout << "\nProgram end" << std::endl;
  return 0;
}
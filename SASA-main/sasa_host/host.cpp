// host.cpp — XRT host for the SASA JACOBI2D single-PE (unikernel), 720x1024.
//
// Benchmark methodology mirrors your SODA host (FPGA_SODA::run_benchmark) so the SODA-vs-SASA
// comparison is apples-to-apples:
//   * kernel-only timing boundaries: run.start() -> run.wait()  (no copy-in/out in the timed region)
//   * a few warmup runs first (not counted)
//   * average over N runs, plus best (min) for the sustained number
//   * throughput reported in GCells/s = GRID_ROWS * GRID_COLS * ITERATION / kernel_time
//
// Usage:  ./sasa_host.exe <xclbin> [device_id] [bench_iters]
//   device_id   : default 0
//   bench_iters : number of timed kernel runs, default 1   (e.g. ... 0 50  -> 50 runs, like SODA)
#include <iostream>
#include <vector>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <unistd.h>
#include "math.h"
#include "JACOBI2D.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <xclbin> [device_id] [bench_iters]\n";
    return 1;
  }
  const std::string xclbin_path = argv[1];
  const unsigned device_id   = (argc > 2) ? std::atoi(argv[2]) : 0;
  const unsigned bench_iters = (argc > 3) ? std::atoi(argv[3]) : 1;
  const unsigned WARMUP      = 2;

  using clock = std::chrono::high_resolution_clock;

  // ---- sizes --------------------------------------------------------------
  const size_t   N      = MIDDLE_REGION;            // words of ap_uint<512>
  const size_t   nbytes = N * (DWIDTH / 8);         // 64 bytes / word
  const uint32_t iter   = ITERATION;                // kernel's temporal-iteration arg
  printf("JACOBI2D | grid %dx%d | MIDDLE_REGION=%zu words (%zu bytes) | ITERATION=%u | bench_iters=%u\n",
         GRID_ROWS, GRID_COLS, N, nbytes, iter, bench_iters);

  // ---- device / kernel ----------------------------------------------------
  xrt::device device(device_id);
  std::cout << "Programming device[" << device_id << "]: "
            << device.get_info<xrt::info::device::name>() << std::endl;
  auto uuid = device.load_xclbin(xclbin_path);
  auto krnl = xrt::kernel(device, uuid, "unikernel");

  // ---- buffers (arg0 = source_0, arg1 = product_0, arg2 = iters) ----------
  auto bo_source  = xrt::bo(device, nbytes, krnl.group_id(0));
  auto bo_product = xrt::bo(device, nbytes, krnl.group_id(1));
  auto source_0   = bo_source.map<INTERFACE_WIDTH*>();
  auto product_0  = bo_product.map<INTERFACE_WIDTH*>();

  for (size_t i = 0; i < N; i++) { source_0[i] = 0; product_0[i] = 0; }
  bo_source.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_product.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  // reuse one run object (same as FPGA_SODA)
  auto run = xrt::run(krnl);
  run.set_arg(0, bo_source);
  run.set_arg(1, bo_product);
  run.set_arg(2, iter);

  // ---- warmup (not counted) ----------------------------------------------
  for (unsigned i = 0; i < WARMUP; ++i) { run.start(); run.wait(); }

  // ---- benchmark: kernel-only, N runs ------------------------------------
  std::vector<double> ms;
  ms.reserve(bench_iters);
  for (unsigned i = 0; i < bench_iters; ++i) {
    auto t0 = clock::now();
    run.start();
    run.wait();
    auto t1 = clock::now();
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  // ---- stats + throughput -------------------------------------------------
  double avg_ms  = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
  double best_ms = *std::min_element(ms.begin(), ms.end());
  double cells   = (double)GRID_ROWS * (double)GRID_COLS * (double)iter;
  double g_avg   = cells / (avg_ms  / 1e3) / 1e9;
  double g_best  = cells / (best_ms / 1e3) / 1e9;

  printf("\n==== JACOBI2D kernel-only benchmark (%u runs) ====\n", bench_iters);
  printf("  avg  : %.4f ms   -> %.3f GCells/s\n", avg_ms,  g_avg);
  printf("  best : %.4f ms   -> %.3f GCells/s\n", best_ms, g_best);
  printf("  (%.0f cells x %u iter)\n", (double)GRID_ROWS * GRID_COLS, iter);

  // ---- read result back (write-drain first, OUTSIDE timing) ---------------
  usleep(2000);
  bo_product.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  std::cout << "Program end" << std::endl;
  return 0;
}
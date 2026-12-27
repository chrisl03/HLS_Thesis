# run_hls.tcl — Vitis HLS port of SASA's Spatial_S codegen (COUNT=15, 3 kernels x 5 groups, 1 per SLR,
# linked by AXI4-Stream): csim + csynth + cosim.
#
# The TB (sasa_csim_tb.cpp) checks that the port does EXACTLY what SASA's code does (every pass: halo exchange
# with the neighbour groups, then reads the original source_k and writes product_k from address 129 on; top halo
# of product_k = last row of source_{k-1}), plus "rest untouched", "source unchanged" and the kernel-boundary
# streams (right number of words, right data, all consumed). It also prints the distance from N real Jacobi
# iterations (information only).
#
#  1. hls_project_full        : csim only, real size 720x1024, ITERATION=256, N=4: the 3 kernels TOGETHER
#                               (threads linked by streams, = the xclbin).
#  2. hls_project_io_unikernel_top/mid/bot : csim + csynth + cosim of ONE kernel each (-DTB_CU=0/1/2), 60x1024
#                               grid (4 rows per group), ITERATION=8, N=5. The TB feeds the kernel's input streams
#                               with what the neighbour kernel would send (rows of its source, known in advance) and
#                               checks what it sends. Tolerance 1e-2 (-unsafe_math_optimizations may reorder the adds).
#  3. hls_project_io_strict   : unikernel_mid (it has all 4 kinds of link) as 2., synthesized WITHOUT
#                               -unsafe_math_optimizations and checked BIT-EXACT (no tolerance).
#
#  csim: the processes of a kernel run as threads (see unikernel.cpp) -> -pthread.
#  pre_tcl.tcl (the same config_* commands the v++ build uses through hls.cfg) is sourced in every solution.
#
#  Run all:        vitis_hls -f run_hls.tcl 2>&1 | tee run_hls.log          (= full io io_strict)
#  Run only some:  vitis_hls -f run_hls.tcl -tclargs io 2>&1 | tee run_hls.log
#  A failing cosim does not stop the script: the next project still runs.
#  Check: grep -E "running|=====|SASA SPATIAL_S|group|stream|CSim done|co-simulation finished|FAILED|ERROR" run_hls.log

# strict=1: same pre_tcl.tcl commands EXCEPT -unsafe_math_optimizations, so the RTL must add the floats in
# exactly the C order => the TB (-DSTRICT_BITEXACT) demands bit-identical results.
proc make_solution {top {strict 0}} {
  open_solution -flow_target vitis -reset $top
  set_part {xcu55c-fsvh2892-2L-e}
  create_clock -period 4.444 -name default
  set f [open ./pre_tcl.tcl]; set lines [split [read $f] "\n"]; close $f
  foreach line $lines {
    if {$strict && [string match "*unsafe_math*" $line]} { puts "run_hls.tcl: STRICT, skipping: $line"; continue }
    if {[string trim $line] ne ""} { eval $line }
  }
}

# keep only known step names from argv (this vitis_hls passes "-f run_hls.tcl" in argv too)
set STEPS {}
foreach a $argv { if {[lsearch -exact {full io io_strict} $a] >= 0} { lappend STEPS $a } }
if {[llength $STEPS] == 0} { set STEPS {full io io_strict} }
puts "run_hls.tcl: running $STEPS"
set F2 "-std=c++14 -Isasa_src -DGRID_ROWS=60 -DITERATION=8"

# ---------------- 1. real size csim, the 3 kernels together ----------------
if {[lsearch $STEPS full] >= 0} {
puts "run_hls.tcl: ===== hls_project_full (3 kernels together) ====="
open_project -reset hls_project_full
set F1 "-std=c++14 -Isasa_src"
add_files     sasa_src/unikernel.cpp    -cflags "$F1"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F1 -DTOTAL_ITERS=4"
set_top unikernel_top
make_solution unikernel_top
csim_design -ldflags "-pthread"
close_project
}

# ---------------- 2. small grid, one kernel each: csim + csynth + cosim ----------------
if {[lsearch $STEPS io] >= 0} {
foreach {cu top} {0 unikernel_top 1 unikernel_mid 2 unikernel_bot} {
  puts "run_hls.tcl: ===== hls_project_io_$top (TB_CU=$cu) ====="
  open_project -reset hls_project_io_$top
  add_files     sasa_src/unikernel.cpp    -cflags "$F2"
  add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=5 -DTB_CU=$cu"
  set_top $top
  make_solution $top
  csim_design -ldflags "-pthread"
  csynth_design
  if {[catch {cosim_design -ldflags "-pthread"} e]} { puts "run_hls.tcl: cosim of $top FAILED ($e)" }
  close_project
}
}

# ---------------- 3. small grid, no unsafe math, bit-exact (unikernel_mid) ----------------
if {[lsearch $STEPS io_strict] >= 0} {
puts "run_hls.tcl: ===== hls_project_io_strict (unikernel_mid, TB_CU=1) ====="
open_project -reset hls_project_io_strict
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=5 -DTB_CU=1 -DSTRICT_BITEXACT"
set_top unikernel_mid
make_solution unikernel_mid 1
csim_design -ldflags "-pthread"
csynth_design
if {[catch {cosim_design -ldflags "-pthread"} e]} { puts "run_hls.tcl: STRICT cosim of unikernel_mid FAILED ($e)" }
close_project
}

exit
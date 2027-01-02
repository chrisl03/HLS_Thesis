# run_hls.tcl — Hybrid_R (SASA COUNT=3, REPEAT=4, overlap): 3 groups = 3 CUs of ONE kernel (unikernel), 4 PEs each.
#
#  1. hls_project_hr_sys    : csim only, full 720x1024 grid, N=14 -> 4 passes (4, 4, 4, 2: the "skip" path of the PEs is
#                             exercised too), all 3 groups (3 calls of unikernel), whole grid vs the Jacobi golden.
#  2. hls_project_hr        : small 24x1024 grid (3 x 8 rows), MAX_ITERS=16, N=9 -> 3 passes (4, 4, 1), group 1 only
#                             (-DTB_GROUP=1, real halo on both sides, 1 cosim transaction): csim + csynth + cosim,
#                             within 1e-2 (-unsafe_math_optimizations lets the RTL reorder the float adds).
#  3. hls_project_hr_strict : same as 2. but synthesized WITHOUT -unsafe_math_optimizations and checked BIT-EXACT.
#
#  pre_tcl.tcl (the same config_* commands the v++ build uses through hls.cfg) is sourced in every solution.
#  Run all:        vitis_hls -f run_hls.tcl 2>&1 | tee run_hls.log       (= sys cosim cosim_strict)
#  Run only some:  vitis_hls -f run_hls.tcl -tclargs cosim_strict          (any of: sys cosim cosim_strict)
#  Check: grep -E "running|HYBRID_R TB|group|grid:|co-simulation finished|FAILED|ERROR" run_hls.log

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

# keep only the known step names: without -tclargs, $argv holds "-f run_hls.tcl" (=> nothing would run)
set KNOWN {sys cosim cosim_strict}
set STEPS {}
foreach a $argv { if {[lsearch $KNOWN $a] >= 0} { lappend STEPS $a } }
if {[llength $STEPS] == 0} { set STEPS $KNOWN }
puts "run_hls.tcl: running $STEPS"
set F2 "-std=c++14 -Isasa_src -DGRID_ROWS=24 -DMAX_ITERS=16"

# ---------------- 1. full grid csim, 3 groups ----------------
if {[lsearch $STEPS sys] >= 0} {
open_project -reset hls_project_hr_sys
add_files     sasa_src/unikernel.cpp    -cflags "-std=c++14 -Isasa_src"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "-std=c++14 -Isasa_src -DTOTAL_ITERS=14"
set_top unikernel
make_solution unikernel
csim_design
close_project
}

# ---------------- 2. small grid: csim + csynth + cosim ----------------
if {[lsearch $STEPS cosim] >= 0} {
open_project -reset hls_project_hr
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=9 -DTB_GROUP=1"
set_top unikernel
make_solution unikernel
csim_design
csynth_design
if {[catch {cosim_design} e]} { puts "run_hls.tcl: cosim of unikernel FAILED ($e)" }
close_project
}

# ---------------- 3. same, no unsafe math, bit-exact ----------------
if {[lsearch $STEPS cosim_strict] >= 0} {
open_project -reset hls_project_hr_strict
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=9 -DTB_GROUP=1 -DSTRICT_BITEXACT"
set_top unikernel
make_solution unikernel 1
csim_design
csynth_design
if {[catch {cosim_design} e]} { puts "run_hls.tcl: STRICT cosim of unikernel FAILED ($e)" }
close_project
}

exit
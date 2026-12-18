# run_hls.tcl — Vitis HLS port of SASA's Spatial_R codegen (COUNT=15, 3 CUs x 5 groups, 1 per SLR): csim + csynth + cosim.
#
# The TB (sasa_csim_tb.cpp) calls unikernel once and checks that the port does EXACTLY what SASA's code does
# (every pass reads the original source_k, writes product_k from address 129 on), plus "rest untouched" and
# "source unchanged". It also prints the distance from N real Jacobi iterations (information only).
#
#  1. hls_project_full      : csim only, real size 720x1024, buffers for ITERATION=256, N=4.
#  2. hls_project_io        : csim + csynth + cosim, 60x1024 grid (4 rows per group), ITERATION=8, N=5.
#                             Tolerance 1e-2 (-unsafe_math_optimizations lets the RTL reorder the float adds).
#  3. hls_project_io_strict : same as 2. but synthesized WITHOUT -unsafe_math_optimizations and checked
#                             BIT-EXACT (no tolerance).
#
#  The TB calls the 5-group kernel 3 times (the 3 CUs). csim: the 10 processes of a call (5 x inter_kernel + 5 x JACOBI2D) run as threads (see unikernel.cpp) -> -pthread.
#  pre_tcl.tcl (the same config_* commands the v++ build uses through hls.cfg) is sourced in every solution.
#
#  Run all:        vitis_hls -f run_hls.tcl 2>&1 | tee run_hls.log          (= full io io_strict)
#  Run only some:  vitis_hls -f run_hls.tcl -tclargs io_strict 2>&1 | tee run_hls.log
#  A failing cosim does not stop the script: the next project still runs.
#  Check: grep -E "running|SASA SPATIAL_R|group|CSim done|co-simulation finished|FAILED|ERROR" run_hls.log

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

# ---------------- 1. real size csim ----------------
if {[lsearch $STEPS full] >= 0} {
open_project -reset hls_project_full
set F1 "-std=c++14 -Isasa_src"
add_files     sasa_src/unikernel.cpp    -cflags "$F1"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F1 -DTOTAL_ITERS=4"
set_top unikernel
make_solution unikernel
csim_design -ldflags "-pthread"
close_project
}

# ---------------- 2. small grid: csim + csynth + cosim ----------------
if {[lsearch $STEPS io] >= 0} {
open_project -reset hls_project_io
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=5"
set_top unikernel
make_solution unikernel
csim_design -ldflags "-pthread"
csynth_design
if {[catch {cosim_design -ldflags "-pthread"} e]} { puts "run_hls.tcl: cosim of unikernel FAILED ($e)" }
close_project
}

# ---------------- 3. small grid, no unsafe math, bit-exact ----------------
if {[lsearch $STEPS io_strict] >= 0} {
open_project -reset hls_project_io_strict
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=5 -DSTRICT_BITEXACT"
set_top unikernel
make_solution unikernel 1
csim_design -ldflags "-pthread"
csynth_design
if {[catch {cosim_design -ldflags "-pthread"} e]} { puts "run_hls.tcl: STRICT cosim of unikernel FAILED ($e)" }
close_project
}

exit
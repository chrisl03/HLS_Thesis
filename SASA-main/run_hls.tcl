# run_hls.tcl — 3-SLR temporal chain, QUADS of PEs (stages 4j..4j+2: sum without /5, stage 4j+3: /625): csim + csynth + cosim.
#
# A Vitis HLS project has ONE top, so the work is split in three projects (all from the same sources):
#
#  1. hls_project_3slr : SYSTEM csim. unikernel + 2 x jacobi_slr run as threads (like system.cfg).
#                        64x1024 grid, N=64 -> 3 passes of 24 (24, 24, 16). csim only (the system has 3 tops).
#  2. hls_project_io   : top = unikernel (SLR0).  csim + csynth + cosim  (TB mode -DCOSIM_IO)
#  3. hls_project_slr  : top = jacobi_slr (SLR1/2). csim + csynth + cosim (TB mode -DCOSIM_SLR)
#
#  Projects 2 and 3: 16x1024 grid, N=36 -> 2 passes of 24 (pass 2 has 12 iterations left => the "skip" path of
#  the PEs is exercised too), MAX_ITERS=40. QUADS: N must be a MULTIPLE OF 4 (only a 4j+3 stage gives a valid grid; other N are rounded up). The TB pre-fills the input stream with what the other kernels would
#  send (computed by a pure C reference), makes ONE top call, and checks the output stream (per lane, within
#  1e-3: -unsafe_math_optimizations lets the RTL reorder the float adds) plus the whole grid against the
#  Jacobi golden. cosim therefore checks the RTL of each kernel, including its
#  ping-pong / dataflow / axis handshakes.
#
#  pre_tcl.tcl (the same config_* commands the v++ build uses through hls.cfg) is sourced in every solution.
#
#  4./5. hls_project_io_strict / hls_project_slr_strict: same as 2./3. but synthesized WITHOUT
#        -unsafe_math_optimizations and checked BIT-EXACT (no tolerance). Proves that any difference seen in
#        2./3. comes only from the reordering of the float additions, not from a logic error.
#
#  Run all:        vitis_hls -f run_hls.tcl > run_hls.log 2>&1 &      (= sys io slr io_strict slr_strict)
#  Run only some:  vitis_hls -f run_hls.tcl -tclargs io_strict        (any of: sys io slr io_strict slr_strict)
#  A failing cosim does not stop the script: the next project still runs.
#  Check: grep -E "running|3-SLR TB|beats|grid:|CSim done|co-simulation finished|FAILED|ERROR" run_hls.log

# strict=1: same pre_tcl.tcl commands EXCEPT -unsafe_math_optimizations, so the RTL must add the floats in
# exactly the C order => the TB (-DSTRICT_BITEXACT) demands bit-identical streams.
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
set KNOWN {sys io slr io_strict slr_strict}
set STEPS {}
foreach a $argv { if {[lsearch $KNOWN $a] >= 0} { lappend STEPS $a } }
if {[llength $STEPS] == 0} { set STEPS $KNOWN }
puts "run_hls.tcl: running $STEPS"
set F2 "-std=c++14 -Isasa_src -DGRID_ROWS=16 -DMAX_ITERS=40"

# ---------------- 1. system csim (threads) ----------------
if {[lsearch $STEPS sys] >= 0} {
open_project -reset hls_project_3slr
set F1 "-std=c++14 -Isasa_src -DGRID_ROWS=64 -DMAX_ITERS=64"
add_files     sasa_src/unikernel.cpp    -cflags "$F1"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F1 -DTOTAL_ITERS=64"
set_top unikernel
make_solution unikernel
csim_design -ldflags "-pthread"
close_project
}

# ---------------- 2. unikernel (SLR0): csim + csynth + cosim ----------------
if {[lsearch $STEPS io] >= 0} {
open_project -reset hls_project_io
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=36 -DCOSIM_IO"
set_top unikernel
make_solution unikernel
csim_design
csynth_design
if {[catch {cosim_design} e]} { puts "run_hls.tcl: cosim of unikernel FAILED ($e)" }
close_project
}

# ---------------- 3. jacobi_slr (SLR1/SLR2): csim + csynth + cosim ----------------
if {[lsearch $STEPS slr] >= 0} {
open_project -reset hls_project_slr
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=36 -DCOSIM_SLR"
set_top jacobi_slr
make_solution jacobi_slr
csim_design
csynth_design
if {[catch {cosim_design} e]} { puts "run_hls.tcl: cosim of jacobi_slr FAILED ($e)" }
close_project
}

# ---------------- 4. unikernel, no unsafe math, bit-exact ----------------
if {[lsearch $STEPS io_strict] >= 0} {
open_project -reset hls_project_io_strict
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=36 -DCOSIM_IO -DSTRICT_BITEXACT"
set_top unikernel
make_solution unikernel 1
csim_design
csynth_design
if {[catch {cosim_design} e]} { puts "run_hls.tcl: STRICT cosim of unikernel FAILED ($e)" }
close_project
}

# ---------------- 5. jacobi_slr, no unsafe math, bit-exact ----------------
if {[lsearch $STEPS slr_strict] >= 0} {
open_project -reset hls_project_slr_strict
add_files     sasa_src/unikernel.cpp    -cflags "$F2"
add_files -tb sasa_src/sasa_csim_tb.cpp -cflags "$F2 -DTOTAL_ITERS=36 -DCOSIM_SLR -DSTRICT_BITEXACT"
set_top jacobi_slr
make_solution jacobi_slr 1
csim_design
csynth_design
if {[catch {cosim_design} e]} { puts "run_hls.tcl: STRICT cosim of jacobi_slr FAILED ($e)" }
close_project
}

exit
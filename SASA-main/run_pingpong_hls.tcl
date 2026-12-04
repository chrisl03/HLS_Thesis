# run_pingpong_hls.tcl — csim (correctness) + csynth (synthesizable?) + cosim (RTL no-deadlock)
# for the kernel-internal ping-pong unikernel. No hardware / no bitstream.
# total_iters = 16 (2 passes) is the minimal test of the recirculation + buffer swap.
open_project -reset pingpong_hls
add_files unikernel.cpp        -cflags "-std=c++14 -I. -DALLOW_EMPTY_HLS_STREAM_READS"
add_files -tb sasa_pingpong_tb.cpp -cflags "-std=c++14 -I. -DTOTAL_ITERS=8"
set_top unikernel
open_solution -flow_target vitis -reset "unikernel"
set_part {xcu55c-fsvh2892-2L-e}
create_clock -period 4.444 -name default
config_compile -unsafe_math_optimizations
csim_design
csynth_design
cosim_design -trace_level all
exit
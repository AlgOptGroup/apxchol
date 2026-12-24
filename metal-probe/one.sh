#!/bin/bash
# One build per process, so one failure cannot affect the next. Kernels are new text every time.
set -u; cd "$(dirname "$0")"; mkdir -p out
clang++ -std=c++20 -O1 -fobjc-arc slow_pipeline.mm -framework Metal -framework Foundation -framework CoreGraphics -o slow_pipeline || exit 1
{ sw_vers; sysctl hw.memsize hw.ncpu hw.model; } | tee out/machine.txt
began=$(date '+%Y-%m-%d %H:%M:%S')
run(){ # label, checks, size
 printf '%-14s ' "$1"; MTL_DEBUG_LAYER=$2 MTL_SHADER_VALIDATION=$2 ./slow_pipeline 0 "$3" 1 1 2>&1 | grep "^size"; }
{ for again in 1 2 3;do for size in 3 8 10 11 12 13 14 16 20;do run checks-on 1 $size;done;run checks-on 1 3;done
  for again in 1 2;do for size in 60 90 100 110 120 150 200 400;do run checks-off 0 $size;done;run checks-off 0 60;done; } | tee out/one.txt
log show --start "$began" --style compact --info --debug --predicate 'process == "slow_pipeline" AND (eventMessage CONTAINS "Timeout" OR sender CONTAINS "Paravirt")' >out/system.log 2>&1
grep -oE "Code=[0-9]+ .*" out/system.log | cut -c1-250 | sort | uniq -c | head
exit 0

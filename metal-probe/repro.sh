#!/bin/bash
# Standalone: how long may a pipeline build take before it fails?
set -u; cd "$(dirname "$0")"; mkdir -p out
clang++ -std=c++20 -O1 -fobjc-arc slow_pipeline.mm -framework Metal -framework Foundation -framework CoreGraphics -o slow_pipeline || exit 1
{ sw_vers; sysctl hw.memsize hw.ncpu hw.model; } | tee out/machine.txt
began=$(date '+%Y-%m-%d %H:%M:%S')
echo "== validation on"; MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./slow_pipeline 25 3 1.2 16 2>&1 | tee out/on.txt
echo "== validation off"; ./slow_pipeline 25 60 1.25 14 2>&1 | tee out/off.txt
log show --start "$began" --style compact --info --debug --predicate 'process == "slow_pipeline" AND (eventMessage CONTAINS "Timeout" OR eventMessage CONTAINS "pipeline state" OR sender CONTAINS "Paravirt")' >out/system.log 2>&1
grep -E "Timeout|pipeline state" out/system.log | cut -c1-240 | head -40
ls ~/Library/Logs/DiagnosticReports /Library/Logs/DiagnosticReports 2>/dev/null | grep -c gpuRestart
exit 0

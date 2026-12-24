#!/bin/bash
# Where do the 10 seconds come from? Times the driver's request, samples CPU, reads kernel state.
set -u; cd "$(dirname "$0")"; mkdir -p out
clang++ -std=c++20 -O1 -fobjc-arc timed_pipeline.mm -framework Metal -framework Foundation -framework CoreGraphics -o timed || exit 1
{ sw_vers; csrutil status; sysctl hw.model kern.osversion; sysctl -a | grep -iE "gpu"; } > out/machine.txt 2>&1
ioreg -lw0 -r -c AppleParavirtGPU > out/ioreg.txt 2>&1
sudo -n dtrace -l 2>out/dtrace.err | grep -iE "gpu" > out/dtrace-probes.txt; wc -l out/dtrace-probes.txt
kextstat 2>/dev/null | grep -iE "gpu" > out/kexts.txt
began=$(date '+%Y-%m-%d %H:%M:%S')
for size in 3 10 13 16 20 25 30 3 20; do
  MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./timed 0 $size 1 1 >out/t.txt 2>&1 & p=$!
  if [ $size = 20 ]; then
    for i in $(seq 1 40); do kill -0 $p 2>/dev/null || break; echo "$(date +%s) $(ps -Ao pid,time,%cpu,comm | grep -E 'timed|MTLCompiler' | grep -v grep | awk '{print $2,$3,$4}' | sed 's|/.*/||' | tr '\n' ';')"; perl -e 'select undef,undef,undef,0.5'; [ $i = 14 ] && sample $p 1 -file out/sample-$p.txt >/dev/null 2>&1; done >> out/cpu.txt
  fi
  wait $p; grep -E "^(size|hook)" out/t.txt
done | tee out/trace.txt
log show --start "$began" --style compact --info --debug --predicate '(process == "timed" AND (eventMessage CONTAINS "imeout" OR sender CONTAINS "Paravirt")) OR (process == "kernel" AND (eventMessage CONTAINS[c] "gpu" OR sender CONTAINS[c] "gpu"))' > out/system.log 2>&1
for f in $(ls -t /Library/Logs/DiagnosticReports/*.gpuRestart 2>/dev/null | head -4); do cp $f out/; done
# Guest kernel, for reading the watchdog
k=$(find /System/Volumes/Preboot -name kernelcache 2>/dev/null | head -1); sudo -n cp "$k" out/kernelcache.im4p && sudo chmod 644 out/kernelcache.im4p; ls -la out
exit 0

#!/bin/bash
# Build all setup kernels again and again with shader validation. Save Apple's logs when one fails.
set -u; cd "$(dirname "$0")"; mkdir -p out
clang++ -std=c++20 -O1 -fobjc-arc -mmacosx-version-min=15.0 -I../src probe.mm -framework Metal -framework Foundation -framework CoreGraphics -o probe || exit 1
{ sw_vers; sysctl hw.memsize hw.ncpu hw.model; system_profiler SPDisplaysDataType; } | tee out/machine.txt
export MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1
end=$((SECONDS+${1:-1500})); i=0; failed=0
while (( SECONDS < end && failed < 3 ));do
 i=$((i+1)); began=$(date '+%Y-%m-%d %H:%M:%S')
 ( while :;do printf '%s ' "$(date +%T)"; ps -axo rss=,comm= | awk '/MTLCompilerService/{n++;s+=$1}END{printf "services %d KiB %d ",n,s}'; vm_stat | awk '/Pages free|occupied by compressor/{printf "%s ",$NF}END{print ""}'; sleep .5;done ) >out/mem.txt 2>/dev/null & m=$!
 ./probe $((RANDOM*32768+RANDOM+1000000)) >out/last.txt 2>&1; rc=$?; kill $m; wait $m 2>/dev/null
 echo "round $i rc $rc $(awk '/^factor_tail/{print "factor_tail",$5,"s"} /pipeline/{s+=$3+$5}END{print "all",s,"s"}' out/last.txt | tr '\n' ' ') peak KiB $(awk '{if($5>x)x=$5}END{print x}' out/mem.txt)"
 if [[ $rc != 0 ]];then
  failed=$((failed+1)); d=out/fail-$i; mkdir -p "$d"; cp out/last.txt out/mem.txt "$d/"; grep -E "NIL|retry" out/last.txt
  sleep 5
  log show --start "$began" --style compact --info --debug --predicate 'process CONTAINS[c] "MTLCompiler" OR eventMessage CONTAINS[c] "MTLCompiler" OR process == "probe" OR eventMessage CONTAINS[c] "memorystatus" OR eventMessage CONTAINS[c] "jetsam"' >"$d/system.log" 2>&1
  find ~/Library/Logs/DiagnosticReports /Library/Logs/DiagnosticReports -newer probe -type f -exec cp {} "$d/" \; 2>/dev/null
  ls -la "$d"; grep -iE "crash|exit|kill|jetsam|interrupt|timeout|timed out|error" "$d/system.log" | tail -30 | cut -c1-300
 fi
done
echo "rounds $i failed $failed"

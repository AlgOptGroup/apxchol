#!/bin/bash
# Reproduce the failure, then collect what Apple asks for. Only the encrypted package leaves the machine.
set -u; cd "$(dirname "$0")"; mkdir -p out work
clang++ -std=c++20 -O1 -fobjc-arc slow_pipeline.mm -framework Metal -framework Foundation -framework CoreGraphics -o slow_pipeline || exit 1
{ sw_vers; date; } | tee out/run.txt
for size in 20 30 40; do
  MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./slow_pipeline 0 $size 1 1 2>&1 | grep "^size" | tee -a out/run.txt
done
grep -q NIL out/run.txt || { echo "not reproduced" | tee -a out/run.txt; exit 1; }
date | tee -a out/run.txt
sudo -n sysdiagnose -u -b -f "$PWD/work" -A sysdiagnose_metal > work/log.txt 2>&1; echo "sysdiagnose rc $?" | tee -a out/run.txt
sudo -n chown -R "$(id -un)" work; ls -la work | tee -a out/run.txt
f=$(ls work/*.tar.gz | head -1); [ -n "$f" ] || { tail -20 work/log.txt; exit 1; }
shasum -a 256 "$f" | tee -a out/run.txt
openssl rand -hex 32 > work/key
openssl enc -aes-256-ctr -pbkdf2 -pass file:work/key -in "$f" -out out/sysdiagnose.enc &&
openssl pkeyutl -encrypt -pubin -inkey public.pem -in work/key -out out/key.enc
ls -la out

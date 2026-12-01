#!/bin/bash
# compile.sh <tag> <ctag> <graph> [mixc.py options]: compile $GROOT_WORK/<tag>/quantized with overlays into
# $GROOT_WORK/<tag>/<ctag>/persistent (retained/*.elf, contract.json) and count simulated cycles (mla-msim --dry-run).
set -eu
. "$(dirname "$0")/env.sh"
tag=$1; c=$2; g=$3; shift 3
. "$HERE/graphs.sh"
w=$R/$tag/$c; mkdir "$w"; cd "$w"
"$PY" -u "$HERE/mixc.py" "$R/$tag/quantized/$n" "$n" "$w/persistent" "$@" > compile.log 2>&1 || {
  echo "COMPILE FAILED"; grep -v -E 'tensorflow|cuda|TF-TRT|rebuild Tensor' compile.log | tail -25; exit 1; }
case " $* " in *" --dump-grid "*) echo "GRID_DONE $tag"; exit 0 ;; esac
elf=$(ls "$w"/persistent/retained/*.elf)
mla-msim --dry-run --limit=20000000 "$elf" > msim.log 2>&1 || true
grep -E 'Total clock|Stall' msim.log || true
echo "COMPILE_DONE $tag/$c"

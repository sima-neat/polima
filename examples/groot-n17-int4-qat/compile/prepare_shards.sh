#!/bin/bash
# prepare_shards.sh [R6 shards, default "dit_00_03"]: for the eight DiT shards
#   1. quantize with recipe R6 (listed shards) or R7 (the others)      -> $GROOT_WORK/r6_|r7_<shard>/quantized
#   2. dump the INT8 grid of every static conv                          -> .../grid.npz
#   3. GPTQ the static convs to INT4 on that grid (GPU, harness/)       -> .../q4.npz
set -u
. "$(dirname "$0")/env.sh"
R6=" ${1-dit_00_03} "
rc() { if [[ "$R6" == *" $1 "* ]]; then echo r6; else echo r7; fi; }
for g in $SHARDS; do p=$(rc $g); [ -d "$R/${p}_$g/quantized" ] && continue; throttle
  ( bash "$HERE/quantize.sh" ${p}_$g ${p^^} $g > "$R/${p}_$g.q.out" 2>&1; echo "$g $(tail -1 "$R/${p}_$g.q.out")" ) & done; wait
for g in $SHARDS; do p=$(rc $g); [ -f "$R/${p}_$g/grid.npz" ] && continue; throttle
  ( bash "$HERE/compile.sh" ${p}_$g grid $g --dump-grid "$R/${p}_$g/grid.npz" > "$R/${p}_$g.grid.out" 2>&1; echo "$g $(tail -1 "$R/${p}_$g.grid.out")" ) & done; wait
i=0; for g in $SHARDS; do p=$(rc $g); roles=$([ $p = r7 ] && echo f1,q,k,v || echo f1)
  [ -f "$R/${p}_$g/q4.npz" ] || ( cd "$HERE/../harness" && "$TORCH_PYTHON" grid_gptq.py $i "$R/${p}_$g/grid.npz" "$R/${p}_$g/q4.npz" $roles \
    > "$R/${p}_$g.gptq.out" 2>&1; echo "$g $(tail -1 "$R/${p}_$g.gptq.out")" )
  i=$((i + 1)); done
echo PREPARE_DONE

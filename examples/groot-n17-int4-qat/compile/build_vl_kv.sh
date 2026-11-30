#!/bin/bash
# build_vl_kv.sh <alpha> <tag>: SmoothQuant across the VL-prep -> K/V edge at this alpha (smooth_kv.py), then build
# VL-prep (all convs dynamic + front-end equalization) and the 16 K/V producers (all convs dynamic); stage them in
# $GROOT_WORK/stage_<tag>/{support_elf/vl_prep,kv_elf/dit_XX_YY_text|image}.{elf,contract.json} with smooth_s.npy.
set -u
. "$(dirname "$0")/env.sh"
a=${1:?alpha}; t=${2:?tag}
"$TORCH_PYTHON" "$HERE/smooth_kv.py" "$R/smooth_$t" "$a" | head -1
export SMOOTH_DIR=$R/smooth_$t CAL_DIR=$R/smooth_$t/cal
( MIXQ_SMOOTH=1 bash "$HERE/quantize.sh" ${t}vl R0 vl_prep > "$R/${t}vl.q.out" 2>&1 \
    && bash "$HERE/compile.sh" ${t}vl c0 vl_prep > "$R/${t}vl.c0.out" 2>&1 ) &
for g in $KV_GRAPHS; do throttle
  ( bash "$HERE/quantize.sh" ${t}kv_$g R0 $g > "$R/${t}kv_$g.q.out" 2>&1 \
      && bash "$HERE/compile.sh" ${t}kv_$g c0 $g > "$R/${t}kv_$g.c0.out" 2>&1 ) &
done; wait
S=$R/stage_$t; rm -rf "${R:?}/stage_${t:?}"; mkdir -p "$S/kv_elf" "$S/support_elf"
for g in $KV_GRAPHS; do d=$R/${t}kv_$g/c0/persistent
  cp "$d"/retained/*.elf "$S/kv_elf/$g.elf"; cp "$d/contract.json" "$S/kv_elf/$g.contract.json"
  cp "$d/output_map.json" "$S/kv_elf/$g.output_map.json"; done
d=$R/${t}vl/c0/persistent; cp "$d"/retained/*.elf "$S/support_elf/vl_prep.elf"; cp "$d/contract.json" "$S/support_elf/vl_prep.contract.json"
cp "$SMOOTH_DIR/smooth_s.npy" "$S/"
(cd "$S" && sha256sum kv_elf/*.elf support_elf/*.elf > SHA256SUMS)
echo "BUILD_VL_KV_DONE $S"

#!/bin/bash
# quantize.sh <tag> <recipe> <graph> [cal npz]: quantize one graph (mixq.py) into $GROOT_WORK/<tag>/quantized.
# Calibration defaults to ${CAL_DIR:-$GROOT_WORK/cal}/<graph name>.cal.npz (K/V producers: kv.cal.npz).
set -eu
. "$(dirname "$0")/env.sh"
tag=$1; recipe=$2; g=$3
. "$HERE/graphs.sh"
case "$g" in *_text|*_image) dcal=kv ;; *) dcal=$n ;; esac
cal=${4:-${CAL_DIR:-$R/cal}/$dcal.cal.npz}
[ "$recipe" = int8 ] && ref=none
w=$R/$tag; mkdir "$w"; cd "$w"
"$PY" -u "$HERE/mixq.py" "$recipe" "$onnx" "$cal" "$w/quantized" "$ref" > quant.log 2>&1 || { echo "QUANT FAILED"; tail -30 quant.log; exit 1; }
echo "QUANTIZE_DONE $tag"

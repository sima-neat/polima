#!/bin/bash
# reference.sh: all-INT8 quantization of the eight DiT shards, for their node names
# ($GROOT_WORK/ref/dit_XX_YY_core.sima.json). Skip if $GROOT_GRAPHS already holds dit_XX_YY_core.sima.json.
set -u
. "$(dirname "$0")/env.sh"
mkdir -p "$R/ref"
for g in $SHARDS; do
  throttle
  ( bash "$HERE/quantize.sh" ref_$g int8 $g > "$R/ref_$g.out" 2>&1 \
      && cp "$R/ref_$g/quantized/${g}_core/${g}_core.sima.json" "$R/ref/"; tail -1 "$R/ref_$g.out" ) &
done; wait
echo REFERENCE_DONE

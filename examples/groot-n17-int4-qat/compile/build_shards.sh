#!/bin/bash
# build_shards.sh <tag> <qat dir|none> [bits=4] [R6 shards, default "dit_00_03"]: compile the eight DiT shards from
# prepare_shards.sh's quantized graphs with the weight codes of <qat dir> (harness/qat.py) and an exact GELU table;
# stage them in $GROOT_WORK/stage_<tag>/kv_elf/dit_XX_YY_core.{elf,contract.json}.
#   bits 4: static convs INT4 on the dumped grid, dynamic convs INT4 with per-row steps
#   bits 8: the same with INT8 codes (qat.py --bits 8); <qat dir> none = the front end's own INT8 weights
set -u
. "$(dirname "$0")/env.sh"
c=${1:?tag}; Q=${2:?qat dir or none}; bits=${3:-4}; R6=" ${4-dit_00_03} "
for g in $SHARDS; do
  if [[ "$R6" == *" $g "* ]]; then p=r6; sr=f1; dr=q,k,v,o,f2; else p=r7; sr=f1,q,k,v; dr=o,f2; fi
  if [ "$Q" = none ]; then w=()
  elif [ "$bits" = 4 ]; then w=(--int4 "$Q/$g.static.npz" --roles $sr --dyn-int4 "$Q/$g.dyn.npz" --dyn-roles $dr)
  else w=(--int8-static "$Q/$g.static.npz" --roles $sr --int8-dyn "$Q/$g.dyn.npz" --dyn-roles $dr); fi
  rm -rf "${R:?}/${p:?}_${g:?}/${c:?}"; throttle
  ( bash "$HERE/compile.sh" ${p}_$g $c $g --gelu-table --gelu-ideal "${w[@]}" > "$R/${p}_$g.$c.out" 2>&1 ) &
done; wait
S=$R/stage_$c; rm -rf "${R:?}/stage_${c:?}"; mkdir -p "$S/kv_elf"
for g in $SHARDS; do if [[ "$R6" == *" $g "* ]]; then p=r6; else p=r7; fi
  echo "$g $p $(grep -h 'Total clock' "$R/${p}_$g/$c/msim.log" 2>/dev/null) $(tail -1 "$R/${p}_$g.$c.out" | cut -c1-60)"
  cp "$R/${p}_$g/$c"/persistent/retained/*.elf "$S/kv_elf/${g}_core.elf"
  cp "$R/${p}_$g/$c/persistent/contract.json" "$S/kv_elf/${g}_core.contract.json"; done
(cd "$S" && sha256sum kv_elf/*.elf > SHA256SUMS)
echo "BUILD_SHARDS_DONE $S"

#!/bin/bash
# run.sh <name> <shard stage|-> <vl/kv stage|-> [obs]: measure one ELF set on the DevKit with bfrun.
#
# The set is the delivered BF16 package with its DiT shards replaced by <shard stage> (build_shards.sh) and its
# VL-prep + K/V producers replaced by <vl/kv stage> (build_vl_kv.sh); "-" keeps the delivered graphs.
#   timing    20 requests after 2 warm-ups, 2 jobs in flight; the fixture request vs its FP32 expectation
#   fixture   the 32 seeded fixture requests ($GROOT_WORK/board32, harness/board_inputs.py) vs the float model
#   obs       (optional) 64 observations x 4 seeds, post-VL features injected ($GROOT_WORK/board_obs,
#             harness/board_obs.py) vs the float model
# bfrun is compiled on the DevKit on first use (needs g++ and the MLArt headers <simaai/gst-api.h> under
# $DEVKIT_MLART_INCLUDE). Measurements hold $DEVKIT_LOCK (default /tmp/polima-bench.lock) on the DevKit.
# Results: $GROOT_WORK/results/<name>/{timing,fixture,obs}/ and summary.txt.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/../config.sh"
name=${1:?name}; SH=${2:?shard stage or -}; VK=${3:?vl/kv stage or -}; OBS=${4:-}
W=${GROOT_WORK:?}; D=${DEVKIT_DIR:?}; SET=$W/sets/$name; OUT=$W/results/$name
LOCK=${DEVKIT_LOCK:-/tmp/polima-bench.lock}; INC=${DEVKIT_MLART_INCLUDE:-/usr/include}
ssh_() { ssh $DEVKIT_SSH_OPTS "$DEVKIT" "$@"; }

# 1. assemble the set and its runner catalog (host)
rm -rf "${W:?}/sets/${name:?}"; mkdir -p "$SET/kv_elf" "$SET/support_elf"
cp "$GROOT_DELIVERED"/support_elf/{state_enc,action_in,action_out}.elf "$SET/support_elf/"
if [ "$SH" = - ]; then cp "$GROOT_DELIVERED"/kv_elf/dit_*_core.elf "$SET/kv_elf/"; else cp "$SH"/kv_elf/dit_*_core.* "$SET/kv_elf/"; fi
if [ "$VK" = - ]; then cp "$GROOT_DELIVERED"/kv_elf/dit_*_{text,image}.elf "$SET/kv_elf/"; cp "$GROOT_DELIVERED/support_elf/vl_prep.elf" "$SET/support_elf/"
else cp "$VK"/kv_elf/dit_*_{text,image}.* "$SET/kv_elf/"; cp "$VK"/support_elf/vl_prep.* "$SET/support_elf/"; fi
"$TORCH_PYTHON" "$HERE/make_catalog.py" "$SET" "$GROOT_DELIVERED/catalog.json" "$SET/catalog.json" | tail -1
if [ -n "$OBS" ]; then   # post-VL features in the units this set's K/V producers expect
  "$TORCH_PYTHON" - "$W/board_obs/feats_raw.f32" "$VK/smooth_s.npy" "$SET/feats_obs.f32" <<'PY'
import sys, os, numpy as np
f = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 144, 2048)
s = np.load(sys.argv[2]).astype(np.float32) if os.path.exists(sys.argv[2]) else np.ones(2048, np.float32)
(f / s[None, None, :]).astype(np.float32).tofile(sys.argv[3])
PY
fi

# 2. copy runner, inputs, delivered data and the set (DevKit)
ssh_ "mkdir -p $D/bfrun $D/sets $D/inputs/fixture $D/inputs/obs $D/delivered"
ssh_ "test -f $D/delivered/data/fixtures/chain.npz" || tar -C "$GROOT_DELIVERED" -cf - data | ssh_ "tar -C $D/delivered -xf -"
tar -C "$HERE" -cf - bfrun.cpp plan.py compare_request.py compare_fixture.py compare_obs.py | ssh_ "tar -C $D/bfrun -xf -"
tar -C "$W/board32" -cf - multi.f32 teacher.npy | ssh_ "tar -C $D/inputs/fixture -xf -"
[ -z "$OBS" ] || tar -C "$W/board_obs" -cf - multi_obs.f32 teacher_obs.npy | ssh_ "tar -C $D/inputs/obs -xf -"
ssh_ "rm -rf ${D:?}/sets/${name:?}"; tar -C "$W/sets" -cf - "$name" | ssh_ "tar -C $D/sets -xf -"
ssh_ "cd $D/bfrun && { [ bfrun -nt bfrun.cpp ] || g++ -std=c++20 -O2 -mcpu=cortex-a65 -fno-fast-math -ffp-contract=off -I$INC bfrun.cpp -lMLArt -o bfrun; }"

# 3. measure (DevKit, under the bench lock)
mkdir -p "$OUT"
ssh_ "cd $D/bfrun && python3 plan.py ../sets/$name/catalog.json ../sets/$name ../delivered/data plan_$name | tail -1 \
  && exec 9>>$LOCK && flock 9 && rm -rf out_$name && mkdir -p out_$name/run out_$name/obs \
  && ./bfrun plan_$name/plan.txt plan_$name out_$name/run 2 20 2 ../inputs/fixture/multi.f32 2>&1 | grep -E 'COMPLETE|ERROR' \
  && python3 compare_request.py out_$name/run plan_$name && python3 compare_fixture.py out_$name/run ../inputs/fixture \
  && if [ -n '$OBS' ]; then ./bfrun plan_$name/plan.txt plan_$name out_$name/obs 1 2 2 ../inputs/obs/multi_obs.f32 ../sets/$name/feats_obs.f32 2>&1 \
       | grep -E 'COMPLETE|ERROR' && python3 compare_obs.py out_$name/obs ../inputs/obs; fi" | tee "$OUT/summary.txt"
ssh_ "cd $D/bfrun/out_$name && tar cf - run/bfrun.json run/actions_multi.f32 run/actions_last.f32 \$(ls obs/actions_multi.f32 2>/dev/null)" | tar -C "$OUT" -xf -
echo "RUN_DONE $OUT"

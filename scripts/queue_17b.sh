#!/usr/bin/env bash
# research/log.md section 17B: TMFI-Net's released DHF1K weights re-scored on DHF1K val under the rules of 12C and 12D.
# The maps are the one GPU job; scoring and comparisons follow in order. Resumable. Stops if SAFETY_STOP.txt exists,
# a step fails, or the reproduction check fails (then no comparison is computed until the gap is explained).
# Usage: bash scripts/queue_17b.sh > runs/review/tmfi/queue_17b.log 2>&1
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
stop() { [ -f SAFETY_STOP.txt ] && { echo "$(date -Is) SAFETY_STOP present; queue stops"; exit 2; }; }
run() { stop; echo "$(date -Is) $*"; "$@" || { echo "$(date -Is) FAILED: $*"; exit 3; }; }
cmp() { [ -f $3 ] || $PY scripts/compare.py $1 $2 --out ${3%.txt}.json > $3; }
O=runs/review/tmfi; mkdir -p $O
W=D:/Research/baselines/weights/tmfi/best_DHF1K.pth
MAPS=D:/Research/baselines/tmfi_val/maps

# 1. Maps (GPU): the released test procedure on val 601-700, all frames (third-party model code: isolated mode).
run $PY -I -u scripts/tmfi_net.py maps --weights $W --root D:/DHF1K --videos 601-700 --batch 8 --out-dir $MAPS \
    > $O/maps.log 2>&1
$PY -c "
import os, sys
d = '$MAPS'
v = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))
n = sum(len([f for f in os.listdir(os.path.join(d, x)) if f.endswith('.png')]) for x in v)
print(f'maps: {len(v)} videos, {n} frames')
sys.exit(0 if len(v) == 100 else 1)" || { echo "$(date -Is) maps incomplete; queue stops"; exit 3; }
echo "$(date -Is) 17B maps done"

# 2. As released (sigma 0), all six metrics; reproduction check against the published val CC 0.554 (+-0.01).
[ -f $O/tmfi_val_sigma0_all.json ] || run $PY -u scripts/evaluate.py --maps $MAPS --split val --metrics all \
    --out $O/tmfi_val_sigma0_all.json > $O/tmfi_val_sigma0_all.log 2>&1
$PY -c "
import json, sys
cc = json.load(open('$O/tmfi_val_sigma0_all.json'))['mean']['cc']
print(f'reproduction check: val CC {cc:.4f}, published 0.554, gap {cc - 0.554:+.4f}', 'PASS' if abs(cc - 0.554) <= 0.01 else 'FAIL')
sys.exit(0 if abs(cc - 0.554) <= 0.01 else 4)" | tee $O/reproduction_check.txt
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "$(date -Is) reproduction check failed; queue stops before any comparison"; exit 4; }

# 3. Blur grid (rule of 12C): CC, NSS, SIM, KLD at sigma 4-24; best val CC selects sigma (ties: the smaller sigma).
for s in 4 8 12 16 24; do
  [ -f $O/tmfi_val_sigma$s.json ] || run $PY -u scripts/evaluate.py --maps $MAPS --split val --metrics cc,nss,sim,kld \
      --sigma $s --out $O/tmfi_val_sigma$s.json > $O/tmfi_val_sigma$s.log 2>&1
done
SB=$($PY -c "
import json
r = {0: json.load(open('$O/tmfi_val_sigma0_all.json'))['mean']['cc']}
r.update({s: json.load(open(f'$O/tmfi_val_sigma{s}.json'))['mean']['cc'] for s in (4, 8, 12, 16, 24)})
print(max(r, key=lambda s: (round(r[s], 4), -s)))")
echo "$(date -Is) TMFI-Net best sigma (12C rule): $SB"; echo $SB > $O/tmfi_best_sigma.txt
if [ "$SB" = "0" ]; then
  [ -f $O/tmfi_val_best_all.json ] || cp $O/tmfi_val_sigma0_all.json $O/tmfi_val_best_all.json
else
  [ -f $O/tmfi_val_best_all.json ] || run $PY -u scripts/evaluate.py --maps $MAPS --split val --metrics all \
      --sigma $SB --out $O/tmfi_val_best_all.json > $O/tmfi_val_best_all.log 2>&1
fi

# 4. Offline comparison (rule of 12C): every SURGE-D val result against TMFI-Net at its best sigma (and as released).
declare -A A=( [vitl_s0]=runs/final/val_single_s0.json [vitl_s1]=runs/review/val_single_l_s1.json
               [vitl_s2]=runs/review/val_single_l_s2.json [vitl_ens3]=runs/final/val_ens3.json
               [vitg_s0]=runs/vitg/val_single_s0.json [vitg_s1]=runs/review/val_single_g_s1.json
               [vitg_s2]=runs/review/val_single_g_s2.json [vitg_ens3]=runs/vitg/val_ens3.json )
for k in vitl_s0 vitl_s1 vitl_s2 vitl_ens3 vitg_s0 vitg_s1 vitg_s2 vitg_ens3; do
  cmp ${A[$k]} $O/tmfi_val_best_all.json $O/cmp_${k}_vs_tmfi_best.txt
  cmp ${A[$k]} $O/tmfi_val_sigma0_all.json $O/cmp_${k}_vs_tmfi.txt
done
echo "$(date -Is) 17B offline compared"

# 5. Identical protocol (rule of 12D): every 10th val frame; causal SURGE-D against TMFI-Net (primary: causal ViT-g
#    ensemble against TMFI-Net at its best sigma).
[ -f $O/tmfi_val_step10_best.json ] || run $PY -u scripts/evaluate.py --maps $MAPS --split val --metrics all \
    --frame-step 10 --sigma $SB --out $O/tmfi_val_step10_best.json > $O/tmfi_val_step10_best.log 2>&1
[ -f $O/tmfi_val_step10_sigma0.json ] || run $PY -u scripts/evaluate.py --maps $MAPS --split val --metrics all \
    --frame-step 10 --out $O/tmfi_val_step10_sigma0.json > $O/tmfi_val_step10_sigma0.log 2>&1
for tag in g l; do
  for x in ens3 s0 s1 s2; do
    cmp runs/review/causal_${tag}_val_$x.json $O/tmfi_val_step10_best.json $O/cmp_causal_${tag}_${x}_vs_tmfi_best.txt
    cmp runs/review/causal_${tag}_val_$x.json $O/tmfi_val_step10_sigma0.json $O/cmp_causal_${tag}_${x}_vs_tmfi.txt
  done
done
echo "$(date -Is) 17B done"

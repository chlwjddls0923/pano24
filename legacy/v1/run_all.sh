#!/bin/bash
# usage: run_all.sh OUTDIR
out=$1; mkdir -p $out
run() { i=$1; s=$(date +%s.%N); python3 stitch.py --images sets/t$i/public/images --out $out/t$i.png --debug > $out/t$i.log 2>&1; e=$(date +%s.%N); echo "$(echo "$e - $s" | bc)" > $out/t$i.time; python3 score.py --set sets/t$i --pred $out/t$i.png --json $out/t$i.json > /dev/null 2>&1; }
for p in "01 02" "03 04" "05 06" "07 08" "09 10"; do set -- $p; run $1 & run $2 & wait; done
python3 - $out <<'P'
import json,sys
o=sys.argv[1]; S=[]
for i in range(1,11):
    r=json.load(open(f'{o}/t{i:02d}.json')); t=float(open(f'{o}/t{i:02d}.time').read())
    S.append(r['score']); print(f"t{i:02d} psnr {r['psnr']:.2f} lpips {r['lpips']:.4f} tilt {r['tilt_deg']:.2f} score {r['score']:.2f} time {t:.0f}s")
print('mean', round(sum(S)/len(S),2))
P

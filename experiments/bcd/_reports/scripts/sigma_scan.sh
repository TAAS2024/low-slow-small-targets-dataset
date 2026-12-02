#!/bin/bash
# σ 参数扫描：找管线内低频/高频分离的最优 σ 系数
set -u
BCD="/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/experiments/bcd"
export BCD_HALO_FIX=1
cd "$BCD" || exit 1
echo "=== sigma scan start $(date '+%T') ==="
for s in 0.5 1.0 1.5 2.0; do
    tag="scan_${s}"
    rm -rf "$BCD/_$tag"
    echo "--- sigma=$s $(date '+%T') ---"
    BCD_HALO_SIGMA="$s" python3 -u harness.py --out "_$tag" --n 8 --seed 0 \
        > "/tmp/${tag}_gen.log" 2>&1
    echo "  gen rc=$?"
    python3 -u diag_halo_detail.py --dir "_$tag" --out "/tmp/${tag}_diag.json" \
        > "/tmp/${tag}_diag.log" 2>&1
    echo "  diag rc=$?"
done
echo "=== scan done $(date '+%T') ==="
python3 - <<'PY'
import json
from pathlib import Path
base = json.load(open('/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/experiments/bcd/out_halo/detail_out_D.json'))['summary']
ks = ['ring_noise_drop','ring_noise_f','ring_lapvar_ratio','ring_sat_shift','ring_val_shift','ring_green_shift','ring_delta']
print(f"{'sigma':>6s} " + " ".join(f"{k.replace('ring_',''):>14s}" for k in ks))
print(f"{'before':>6s} " + " ".join(f"{base[k]['mean']:14.3f}" for k in ks))
for s in ['0.5','1.0','1.5','2.0']:
    p = Path(f'/tmp/scan_{s}_diag.json')
    if not p.exists():
        continue
    d = json.load(open(p))['summary']
    print(f"{s:>6s} " + " ".join(f"{d[k]['mean']:14.3f}" for k in ks))
PY

#!/bin/bash
# 管线内 halo patch 的 A/B 对照：同口径 diag，16 样本 × (BCD_HALO_FIX=0 / =1)
set -u
cd "/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/experiments/bcd" || exit 1
echo "=== smoke A/B start $(date '+%H:%M:%S') ==="

# A. 未修复（对照组）
rm -rf _smoke_before
echo "--- A: BCD_HALO_FIX=0 ($(date '+%H:%M:%S')) ---"
BCD_HALO_FIX=0 python3 -u harness.py --out _smoke_before --n 16 --seed 0 \
    > /tmp/v10_smoke_before_gen.log 2>&1
echo "  gen rc=$?  samples=$(ls _smoke_before/samples 2>/dev/null | wc -l)"
python3 -u diag_halo_detail.py --dir _smoke_before --out /tmp/v10_smoke_before_diag.json \
    > /tmp/v10_smoke_before_diag.log 2>&1
echo "  diag rc=$?"

# B. 修复组（开 DEBUG 以便核对 band 是否落到每个样本）
rm -rf _smoke_after
echo "--- B: BCD_HALO_FIX=1 + DEBUG ($(date '+%H:%M:%S')) ---"
BCD_HALO_FIX=1 BCD_HALO_DEBUG=1 python3 -u harness.py --out _smoke_after --n 16 --seed 0 \
    > /tmp/v10_smoke_after_gen.log 2>&1
echo "  gen rc=$?  samples=$(ls _smoke_after/samples 2>/dev/null | wc -l)"
echo "  halo-debug 行数: $(grep -c 'halo-debug' /tmp/v10_smoke_after_gen.log)"
python3 -u diag_halo_detail.py --dir _smoke_after --out /tmp/v10_smoke_after_diag.json \
    > /tmp/v10_smoke_after_diag.log 2>&1
echo "  diag rc=$?"

# C. 汇总对照
python3 - <<'PY'
import json, statistics as st
def load(p, tag):
    s = json.load(open(p))
    rows = s['rows']
    out = {}
    for k in ['ring_noise_f','ring_noise_drop','ring_lapvar_ratio',
              'ring_sat_shift','ring_val_shift','ring_green_shift','ring_delta',
              'outer_noise_f','outer_lapvar_ratio']:
        v = [r[k] for r in rows]
        out[k] = (st.mean(v), st.median(v))
    return out
A = load('/tmp/v10_smoke_before_diag.json','before')
B = load('/tmp/v10_smoke_after_diag.json','after')
print(f"{'metric':<20}{'before_mean':>12}{'before_med':>12}{'after_mean':>12}{'after_med':>12}{'ratio_med':>11}")
for k in A:
    am, amd = A[k]; bm, bmd = B[k]
    r = (bmd/amd) if amd else float('nan')
    print(f"{k:<20}{am:>12.2f}{amd:>12.2f}{bm:>12.2f}{bmd:>12.2f}{r:>11.3f}")
PY
echo "=== smoke A/B done $(date '+%H:%M:%S') ==="

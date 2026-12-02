#!/bin/bash
# STAGE2：A/B 对照结束后跑 HARD 变体 → 自动择优 → 直接接 v10 全链重跑
# 调用方式：setsid nohup bash /tmp/run_stage2.sh >/dev/null 2>&1 &
set -u
BCD="/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/experiments/bcd"
cd "$BCD" || { echo "cd failed"; exit 1; }
MASTER=/tmp/v10_stage2.log
STAGE="$BCD/_reports/v10_stage.txt"
STATUS="$BCD/_reports/v10_status.txt"
say(){ echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$MASTER" | tee "$STAGE"; }
note(){ echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$STATUS"; }
rm -f /tmp/v10_halo_env.sh

say "STAGE2 就绪，等待 A/B 对照（/tmp/smoke_ab.sh）结束"
while pgrep -f "smoke_ab.sh" >/dev/null 2>&1; do sleep 20; done
say "A/B 已结束，结果："
tail -30 /tmp/smoke_ab.log 2>/dev/null >> "$MASTER" || true

# ── C 组：mask 外一律取原背景 ──
say "=== C 组实验：BCD_HALO_HARD=1 (n=16) ==="
rm -rf _smoke_hard
BCD_HALO_FIX=1 BCD_HALO_HARD=1 python3 -u harness.py --out _smoke_hard --n 16 --seed 0 \
    > /tmp/v10_smoke_hard_gen.log 2>&1
say "  gen rc=$?  samples=$(ls _smoke_hard/samples 2>/dev/null | wc -l)"
python3 -u diag_halo_detail.py --dir _smoke_hard --out /tmp/v10_smoke_hard_diag.json \
    > /tmp/v10_smoke_hard_diag.log 2>&1
say "  diag rc=$?"

# ── 三方对比 + 自动择优 ──
python3 - <<'PY' 2>&1 | tee -a "$MASTER" | tee "$STAGE"
import json, statistics as st, pathlib
FILES = {'A_no_fix':'/tmp/v10_smoke_before_diag.json',
         'B_softfix':'/tmp/v10_smoke_after_diag.json',
         'C_hardfix':'/tmp/v10_smoke_hard_diag.json'}
KEYS = ['ring_noise_f','ring_noise_drop','ring_lapvar_ratio','ring_sat_shift',
        'ring_val_shift','ring_delta','outer_noise_f','outer_lapvar_ratio']
data = {}
for tag, p in FILES.items():
    try:
        rows = json.load(open(p))['rows']
        data[tag] = {k: st.median([r[k] for r in rows]) for k in KEYS}
    except Exception as e:
        data[tag] = None
        print(f'{tag}: 读取失败 {e}')
print(f"{'metric(median)':<20}" + ''.join(f'{t:>13}' for t in FILES))
for k in KEYS:
    line = f'{k:<20}'
    for t in FILES:
        d = data[t]
        line += f"{d[k]:>13.2f}" if d else f"{'NA':>13}"
    print(line)
A, B, C = data['A_no_fix'], data['B_softfix'], data['C_hardfix']
env = 'export BCD_HALO_FIX=1\nexport BCD_HALO_SIGMA=1.0\n'
if A and B and C:
    print(f"\nring/outer 噪声比  A={A['ring_noise_f']/A['outer_noise_f']:.2f} "
          f"B={B['ring_noise_f']/B['outer_noise_f']:.2f} "
          f"C={C['ring_noise_f']/C['outer_noise_f']:.2f}")
    ok = (C['ring_lapvar_ratio'] < B['ring_lapvar_ratio']*0.5) and \
         (C['ring_noise_f'] < B['ring_noise_f']*0.6)
    print('→ 自动采用：', 'HARD（mask 外纯背景）' if ok else 'SOFT（σ=1.0 低频/高频分离）')
    if ok:
        env += 'export BCD_HALO_HARD=1\n'
else:
    print('→ 数据不全，回退 SOFT')
pathlib.Path('/tmp/v10_halo_env.sh').write_text(env)
print('已写入 /tmp/v10_halo_env.sh:')
print(env.strip())
PY

if [ ! -s /tmp/v10_halo_env.sh ]; then
    say "!! 自动判定失败，回退 SOFT"
    printf 'export BCD_HALO_FIX=1\nexport BCD_HALO_SIGMA=1.0\n' > /tmp/v10_halo_env.sh
fi
cat /tmp/v10_halo_env.sh | tee -a "$MASTER" | tee "$STAGE"

# ── 全链重跑 ──
# shellcheck disable=SC1091
source /tmp/v10_halo_env.sh
say "=== v10 全链 core 开始 ==="
note "PHASE core 开始 $(date '+%F %H:%M:%S')"
bash "$BCD/run_v9.sh" core >> "$MASTER" 2>&1
rc_core=$?
say "core 结束 rc=$rc_core"
note "PHASE core 结束 rc=$rc_core $(date '+%H:%M:%S')"

say "=== v10 全链 loop 开始 ==="
note "PHASE loop 开始 $(date '+%F %H:%M:%S')"
bash "$BCD/run_v9.sh" loop >> "$MASTER" 2>&1
rc_loop=$?
say "loop 结束 rc=$rc_loop"

python3 -u repair_manifests.py >> "$MASTER" 2>&1 || true
fails=$(grep -c $'\tfail' STATUS_v9.tsv 2>/dev/null || echo 0)
say "STATUS_v9.tsv fail 行数 = $fails"
note "=== 全链结束 $(date '+%F %H:%M:%S')  core_rc=$rc_core loop_rc=$rc_loop fails=$fails ==="
note "详细日志：/tmp/v10_stage2.log  分步：/tmp/v9_*.log"
say "ALL DONE"

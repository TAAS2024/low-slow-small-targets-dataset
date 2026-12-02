#!/bin/bash
# ============================================================================
# rerun_v10.sh — halo（融合带灰绿糊块）修复后的全链重跑
#   BCD_HALO_FIX=1（默认即开）→ 重跑 core + loop，论文统一到修复后口径
#   步骤：停 v9 → 留档 v9 产物 → smoke 验证 patch 生效 → core → loop → manifest 修复
#   日志：/tmp/v10_rerun.log   状态表：$BCD/_reports/v10_status.txt
# ============================================================================
set -u
export BCD_HALO_FIX=1

PROJ="/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构"
BCD="$PROJ/experiments/bcd"
ARC="$BCD/_v9_prehalofix"
MASTER="/tmp/v10_rerun.log"
DESK="$BCD/_reports/v10_status.txt"
STAGE_FILE="$BCD/_reports/v10_stage.txt"

say()  { echo "[$(date '+%F %T')] $*" | tee -a "$MASTER"; }
stage(){ printf "%s  @ %s\n" "$*" "$(date '+%F %T')" > "$STAGE_FILE"; note "$*"; }
note() { printf "%s\n" "$*" >> "$DESK"; }

: > "$MASTER"
: > "$DESK"
note "=== v10 全链重跑（halo 修复后，BCD_HALO_FIX=1）==="
note "启动：$(date '+%F %T')"
note "详细日志：$MASTER"
note ""

# ── STEP 0：停止 v9 调度器与正在跑的 B_A2（修复前口径，不再需要）──────────
stage "STEP 0/5  停止 v9 调度器与运行中的 B_A2"
say "=== STEP 0 停止 v9 调度器与运行中的 B_A2 ==="
pkill -f "run_v9.sh"     2>/dev/null || true
sleep 3
pkill -f "loop_driver.py" 2>/dev/null || true
sleep 10
pkill -9 -f "loop_driver.py" 2>/dev/null || true
sleep 5
for i in $(seq 1 40); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -n "${used:-}" ] && [ "$used" -lt 1200 ]; then break; fi
    say "  等待 GPU 释放… used=${used:-?}MB"
    sleep 10
done
say "  GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1)"
say "  残留进程: $(pgrep -fa 'loop_driver|run_v9' | wc -l)"

# ── STEP 1：留档 v9 修复前全部产物 ─────────────────────────────────────────
stage "STEP 1/5  留档 v9 修复前产物 -> _v9_prehalofix/"
say "=== STEP 1 留档 v9 修复前产物 ==="
mkdir -p "$ARC"
cd "$BCD" || { say "cd $BCD 失败，中止"; exit 1; }
n_mv=0
for d in out_D out_D_eval out_E1_full out_E1_paste out_E1_fusion out_E3_lora out_E3_nolora \
         out_E4_both out_E4_depth out_E4_seg out_fusion_e1e4 out_E5_fixed out_E5_indep \
         out_E6_N1 out_E6_N2 out_E6_N3 out_E2 out_downstream \
         out_B_A1 out_B_A2 out_B_A3 \
         out_aggregate_sentinel out_aggregate2_sentinel out_figs_sentinel \
         out_paper_sentinel out_paper2_sentinel; do
    if [ -e "$d" ]; then mv "$d" "$ARC/" && n_mv=$((n_mv + 1)); fi
done
cp -f STATUS_v9.tsv "$ARC/" 2>/dev/null || true
cp -f /tmp/v9_all.log  "$ARC/v9_all.log.bak" 2>/dev/null || true
cp -f "$PROJ/·重点节点总结笔记/论文写作/0-works-v9.docx" "$ARC/" 2>/dev/null || true
: > /tmp/v9_all.log
printf "phase\tstep\tname\tstatus\tt0\tt1\tdur_s\n" > "$BCD/STATUS_v9.tsv"
say "  已留档 $n_mv 个产物目录；STATUS/日志/论文 docx 已备份"
say "  注：out_D_halofix（离线修复版）保留原位作对照"

# ── STEP 2：smoke 验证管线内 patch 真的生效 ───────────────────────────────
stage "STEP 2/5  Smoke 验证管线内 halo patch（16 样本）"
say "=== STEP 2 Smoke 验证管线内 patch ==="
rm -rf "$BCD/_smoke_halofix"
python3 -u harness.py --out _smoke_halofix --n 16 --seed 0 > /tmp/v10_smoke_gen.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then
    say "  ✗ SMOKE 生成失败 rc=$rc（日志 /tmp/v10_smoke_gen.log）→ 中止，不浪费 6.5h"
    tail -25 /tmp/v10_smoke_gen.log | sed 's/^/    | /' | tee -a "$MASTER"
    note "RESULT: 中止 —— SMOKE 生成失败 rc=$rc"
    exit 1
fi
python3 -u diag_halo_detail.py --dir _smoke_halofix --out /tmp/v10_smoke_diag.json \
    > /tmp/v10_smoke_diag.log 2>&1
# 判据：主看 lapvar_ratio（基线 1147，修复后实测 420~610，间隔清晰）
#      辅看 noise_drop（基线 -14.66，修复后 -11.9~-12.9）
read -r lap drop <<< "$(python3 -c "
import json
s = json.load(open('/tmp/v10_smoke_diag.json'))['summary']
print(f\"{s['ring_lapvar_ratio']['mean']:.3f} {s['ring_noise_drop']['mean']:.3f}\")" 2>/dev/null || echo "nan nan")"
say "  smoke: lapvar_ratio=$lap (基线 1147, 阈值<700)  noise_drop=$drop (基线 -14.66, 阈值>-14.5)"
ok=$(python3 -c "
try:
    lap=float('$lap'); drop=float('$drop')
    print(1 if (lap==lap and lap<700) and (drop==drop and drop>-14.5) else 0)
except Exception:
    print(0)" 2>/dev/null || echo 0)
if [ "$ok" != "1" ]; then
    say "  ✗ SMOKE 判定未通过（疑似 patch 未生效）→ 中止"
    note "RESULT: 中止 —— SMOKE 未通过 lapvar_ratio=$lap / noise_drop=$drop"
    note "         诊断日志：/tmp/v10_smoke_diag.log  样本目录：$BCD/_smoke_halofix"
    exit 1
fi
say "  ✓ SMOKE 通过（lapvar 1147→$lap, noise_drop -14.66→$drop）"

# ── STEP 3：重跑 core ─────────────────────────────────────────────────────
stage "STEP 3/5  重跑 core（D + E1/E3/E4/E5/E6 + 评测 + 汇总 + 论文回填）"
say "=== STEP 3 重跑 core ==="
bash "$BCD/run_v9.sh" core >> "$MASTER" 2>&1
rc_core=$?
say "  core 结束 rc=$rc_core"

# ── STEP 4：重跑 loop ─────────────────────────────────────────────────────
stage "STEP 4/5  重跑 loop（B_A1/A2/A3 + 汇总 + paper2）"
say "=== STEP 4 重跑 loop ==="
bash "$BCD/run_v9.sh" loop >> "$MASTER" 2>&1
rc_loop=$?
say "  loop 结束 rc=$rc_loop"

# ── STEP 5：manifest 修复 + 收尾 ──────────────────────────────────────────
stage "STEP 5/5  manifest 修复与收尾"
say "=== STEP 5 manifest 修复 ==="
cd "$BCD" || true
python3 -u repair_manifests.py >> "$MASTER" 2>&1 || say "  repair_manifests 非零退出（非致命）"

nfail=$(grep -c "	fail" "$BCD/STATUS_v9.tsv" 2>/dev/null || echo 0)
say "================ v10 全链重跑结束 ================"
say "  core rc=$rc_core   loop rc=$rc_loop   失败步骤数=$nfail"
say "  BCD_HALO_FIX=$BCD_HALO_FIX"
say "  分步日志：/tmp/v9_*.log    总日志：$MASTER    状态表：$BCD/STATUS_v9.tsv"

note ""
note "RESULT: 结束 @ $(date '+%F %T')"
note "  core rc=$rc_core   loop rc=$rc_loop   失败步骤 $nfail"
note "  smoke ring_noise_drop=$drop（基线 -14.66）"
note "  产物：out_D / out_D_eval / out_E1_* / out_E3_* / out_E4_* / out_E5_* / out_E6_* / out_B_*"
note "  论文：·重点节点总结笔记/论文写作/0-works-v9.docx（已用 v10 数据重生成）"
note "  修复前留档：experiments/bcd/_v9_prehalofix/"
note "  状态表：experiments/bcd/STATUS_v9.tsv"

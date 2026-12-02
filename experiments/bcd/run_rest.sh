#!/usr/bin/env bash
# ============================================================================
# run_rest.sh — 补跑被 WSL 重启中断的剩余步骤
# ----------------------------------------------------------------------------
# 背景：2026-09-28 05:06 WSL 重启，杀掉了 run_all_cb.sh（当时已完成 01-12），
#       以及 after_chain.sh / mon.sh。剩余 13-16 步 + 尾段从未执行。
#
# 本脚本只跑剩余部分，不重复已完成步骤：
#   13 E6_N3          best-of-N=3（原目录只有 9/40，先隔离重跑）
#   14 B_A1_openloop  闭环 open-loop 基线
#   15 B_A2_rejection 拒绝重采样
#   16 B_A3_fullloop  全闭环 + 课程
#   T1 eval_downstream 下游 YOLOv8x 召回 proxy
#   T2 aggregate_results 结果汇总
#
# 用法:  bash run_rest.sh          （nohup + setsid 后台）
#        tail -f /tmp/cb_rest.log
# ============================================================================
set -u
cd "$(dirname "$0")" || exit 1

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MASTER=/tmp/cb_rest.log
STATUS="$PWD/STATUS.tsv"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$MASTER"; }

STEP=12
run() {
    local name="$1"; shift
    local out="$1"; shift
    STEP=$((STEP + 1))
    local tag; tag=$(printf "%02d" "$STEP")

    if [ -f "$out/metrics.json" ] || [ -f "$out/curve.json" ]; then
        say "SKIP  [$tag] $name  (已有产物)"
        printf "%s\t%s\tskip\t\t\t0\n" "$tag" "$name" >> "$STATUS"
        return 0
    fi

    local log="/tmp/cb_rest_${tag}_${name}.log"
    say "START [$tag] $name  ->  $out"
    say "      cmd: python3 -u $*"
    local t0 t1 rc
    t0=$(date +%s)
    ( python3 -u "$@" ) > "$log" 2>&1
    rc=$?
    t1=$(date +%s)

    if [ $rc -eq 0 ]; then
        say "OK    [$tag] $name  ($((t1 - t0))s)"
        printf "%s\t%s\tok\t%s\t%s\t%s\n" "$tag" "$name" "$t0" "$t1" "$((t1 - t0))" >> "$STATUS"
    else
        say "FAIL  [$tag] $name  rc=$rc  ($((t1 - t0))s)  log=$log"
        printf "%s\t%s\tfail(rc=%s)\t%s\t%s\t%s\n" "$tag" "$name" "$rc" "$t0" "$t1" "$((t1 - t0))" >> "$STATUS"
        tail -20 "$log" | sed 's/^/      | /' | tee -a "$MASTER"
    fi
    sleep 20
}

say "================ 剩余步骤补跑开始 ================"
say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ' ')"

# ── 隔离被中断的 E6_N3 残留（driver 不清理输出目录，必须手工挪走）──
if [ -d out_E6_N3 ] && [ ! -f out_E6_N3/metrics.json ]; then
    mv out_E6_N3 "out_E6_N3_partial_$(date '+%Y%m%d_%H%M%S')"
    say "MOVE  残留 out_E6_N3 -> 已隔离"
fi

# ────────────────────────── 剩余 C 组 ──────────────────────────
run E6_N3 out_E6_N3 ablation_driver.py --exp E6 --n 40 --out out_E6_N3 --n-cand 3

# ────────────────────────── B 组：闭环学习曲线 ──────────────────────────
run B_A1_openloop   out_B_A1 loop_driver.py --arm A1 --cycles 4 --per-cycle 60 --out out_B_A1
run B_A2_rejection  out_B_A2 loop_driver.py --arm A2 --cycles 4 --per-cycle 60 --out out_B_A2
run B_A3_fullloop   out_B_A3 loop_driver.py --arm A3 --cycles 4 --per-cycle 60 --out out_B_A3

# ────────────────────────── 尾段：下游评测 + 汇总 ──────────────────────────
say "GPU 任务结束，释放设备 ..."
sleep 120

say "START [T1] downstream  ->  out_downstream"
t0=$(date +%s)
python3 -u eval_downstream.py \
    --dirs out_D,out_E1_full,out_E1_paste,out_E3_lora,out_E3_nolora \
    --out out_downstream --conf 0.25 --batch 8 --fpr \
    > /tmp/cb_rest_T1_downstream.log 2>&1
rc=$?; t1=$(date +%s)
if [ $rc -eq 0 ]; then
    say "OK    [T1] downstream  ($((t1 - t0))s)"
    printf "T1\tdownstream\tok\t%s\t%s\t%s\n" "$t0" "$t1" "$((t1 - t0))" >> "$STATUS"
else
    say "FAIL  [T1] downstream  rc=$rc  log=/tmp/cb_rest_T1_downstream.log"
    printf "T1\tdownstream\tfail(rc=%s)\t%s\t%s\t%s\n" "$rc" "$t0" "$t1" "$((t1 - t0))" >> "$STATUS"
    tail -20 /tmp/cb_rest_T1_downstream.log | sed 's/^/      | /' | tee -a "$MASTER"
fi

say "START [T2] aggregate  ->  RESULTS.md"
python3 -u aggregate_results.py > /tmp/cb_rest_T2_aggregate.log 2>&1 \
    && say "OK    [T2] aggregate" \
    || say "FAIL  [T2] aggregate  log=/tmp/cb_rest_T2_aggregate.log"

say "================ 全部完成 ================"
cat "$STATUS" | tee -a "$MASTER"
echo "REST_CHAIN_DONE" >> "$MASTER"

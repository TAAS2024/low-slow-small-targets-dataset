#!/usr/bin/env bash
# ============================================================================
# run_v9.sh — D1 修复后的全量实验重跑（论文 v9 的数据源）
# ----------------------------------------------------------------------------
# 背景：v8 及之前所有已归档数字，都是在 ControlNet 管线类装错的配置下产出的
#       （txt2img StableDiffusionControlNetPipeline 被当 img2img 用 →
#        control_image 与 strength 被 **kwargs 静默吞掉，depth/seg 条件从未
#        被消费，每次从纯噪声整块重画）。诊断见 experiments/step_sweep/README.md。
#       v8 产物已整体移入 _v8_prework/ 留档，本脚本重新产出同名 out_* 目录，
#       下游 aggregate_results.py / eval_*.py / make_paper_figs.py 无需改动。
#
# 阶段（可分段执行，全部可重入）
#   core     E4 → E1 → E3 → E5 → E6 → D(300) + 评测 + 汇总 + 论文数据回填
#   loop     B 组闭环学习曲线（最贵，放最后）
#   dataset  200 组 × 10 帧 数据集
#   all      以上全部（默认）
#
# 用法
#   setsid nohup bash run_v9.sh all >/dev/null 2>&1 < /dev/null &
#   tail -f /tmp/v9_all.log          # 总进度
#   cat STATUS_v9.tsv                # 每步状态
# ============================================================================
set -u
cd "$(dirname "$0")" || exit 1
BASH_DIR="$PWD"
PROJ="$(cd ../.. && pwd)"

PHASE="${1:-all}"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

MASTER=/tmp/v9_all.log
STATUS="$BASH_DIR/STATUS_v9.tsv"
[ -f "$STATUS" ] || printf "phase\tstep\tname\tstatus\tt0\tt1\tdur_s\n" > "$STATUS"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$MASTER"; }

done_already() {   # 已有 metrics.json / curve.json 且非 --force 时跳过
    local out="${BASH_DIR}/$1"
    [ "${FORCE:-0}" = "1" ] && return 1
    [ -f "$out/metrics.json" ] && return 0
    [ -f "$out/curve.json" ] && return 0
    [ -f "$out/timing.json" ] && return 0   # D 主基准的产物标志（harness.py 不写 metrics.json）
    return 1
}

STEP=0
run() {            # run <name> <out_rel> <args...>
    local name="$1"; shift
    local out="$1"; shift
    STEP=$((STEP + 1))
    local tag; tag=$(printf "%02d" "$STEP")
    if done_already "$out"; then
        say "SKIP  [$tag] $name  (已有 $out/metrics.json)"
        printf "%s\t%s\t%s\tskip\t\t\t0\n" "$CURPHASE" "$tag" "$name" >> "$STATUS"
        return 0
    fi
    local log="/tmp/v9_${tag}_${name}.log"
    say "START [$tag] $name -> $out"
    say "      cmd: (cd $RUN_CWD) python3 -u $*"
    local t0 t1 rc
    t0=$(date +%s)
    ( cd "$RUN_CWD" && python3 -u "$@" ) > "$log" 2>&1
    rc=$?
    t1=$(date +%s)
    if [ $rc -eq 0 ]; then
        say "OK    [$tag] $name  ($((t1 - t0))s)"
        printf "%s\t%s\t%s\tok\t%s\t%s\t%s\n" "$CURPHASE" "$tag" "$name" "$t0" "$t1" "$((t1 - t0))" >> "$STATUS"
    else
        say "FAIL  [$tag] $name  rc=$rc  ($((t1 - t0))s)  log=$log"
        printf "%s\t%s\t%s\tfail(rc=%s)\t%s\t%s\t%s\n" "$CURPHASE" "$tag" "$name" "$rc" "$t0" "$t1" "$((t1 - t0))" >> "$STATUS"
        tail -20 "$log" | sed 's/^/      | /' | tee -a "$MASTER"
    fi
    sleep 20   # 等设备真正释放
}

RUN_CWD="$BASH_DIR"; CURPHASE=core

# ══════════════════════════════════════════════════════════════════════════
# core —— 论文 §4 的直接数据来源
# ══════════════════════════════════════════════════════════════════════════
if [ "$PHASE" = "all" ] || [ "$PHASE" = "core" ]; then
say "================ PHASE core 开始 (force=${FORCE:-0}) ================"
say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ' ')"

# ── E4 条件维度：D1 的重灾区，优先跑 ──
run E4_both  out_E4_both  ablation_driver.py --exp E4 --n 100 --out out_E4_both  --cond both
run E4_depth out_E4_depth ablation_driver.py --exp E4 --n 100 --out out_E4_depth --cond depth
run E4_seg   out_E4_seg   ablation_driver.py --exp E4 --n 100 --out out_E4_seg   --cond seg

# ── E1 标记注入 + ControlNet 重绘 vs 硬粘贴 ──
run E1_full  out_E1_full  ablation_driver.py --exp E1 --n 150 --out out_E1_full  --cond full
run E1_paste out_E1_paste ablation_driver.py --exp E1 --n 150 --out out_E1_paste --cond paste

# ── E3 无人机域适配（LoRA 合并 vs 不合并，须独立进程）──
run E3_lora   out_E3_lora   ablation_driver.py --exp E3 --n 100 --out out_E3_lora
run E3_nolora out_E3_nolora ablation_driver.py --exp E3 --n 100 --out out_E3_nolora --no-lora

# ── E5 轨迹外观一致性 ──
run E5_fixed out_E5_fixed ablation_driver.py --exp E5 --groups 8 --points 8 --out out_E5_fixed --mode fixed
run E5_indep out_E5_indep ablation_driver.py --exp E5 --groups 8 --points 8 --out out_E5_indep --mode indep

# ── E6 best-of-N 拒绝采样 ──
run E6_N1 out_E6_N1 ablation_driver.py --exp E6 --n 40 --out out_E6_N1 --n-cand 1
run E6_N2 out_E6_N2 ablation_driver.py --exp E6 --n 40 --out out_E6_N2 --n-cand 2
run E6_N3 out_E6_N3 ablation_driver.py --exp E6 --n 40 --out out_E6_N3 --n-cand 3

# ── D 主基准 300 对 ──
run D out_D harness.py --out out_D --n 300 --seed 0

# ── 评测（复用既有评测器，不重新发明指标）──
run_in() { local cwd="$1"; shift; RUN_CWD="$cwd"; run "$@"; RUN_CWD="$BASH_DIR"; }

run_in "$PROJ/experiments/new test" D_eval out_D_eval          evaluator.py --input ../bcd/out_D --output ../bcd/out_D_eval
run E1_fusion   out_E1_fusion   eval_fusion.py   --dirs out_E1_full,out_E1_paste --pair out_E1_full:out_E1_paste --out out_E1_fusion
run E4_fusion   out_fusion_e1e4 eval_fusion.py   --dirs out_E4_both,out_E4_depth,out_E4_seg --pair out_E4_both:out_E4_depth,out_E4_both:out_E4_seg --out out_fusion_e1e4
run downstream  out_downstream  eval_downstream.py --dirs out_D,out_E1_full,out_E1_paste,out_E3_lora,out_E3_nolora,out_E4_both,out_E4_depth,out_E4_seg --conf 0.25 --batch 8 --fpr --expect-n out_D:300,out_E1_full:150,out_E1_paste:150,out_E3_lora:100,out_E3_nolora:100,out_E4_both:100,out_E4_depth:100,out_E4_seg:100

# E2 验证强度（纯 CPU，读 D + E1 的产物）
run E2_verif out_E2 ablation_driver.py --exp E2 --out out_E2 --sources out_D,out_E1_full,out_E1_paste

# ── 汇总 + 图例 + 论文回填 ──
run aggregate out_aggregate_sentinel aggregate_results.py
run figs      out_figs_sentinel      make_paper_figs.py
run paper     out_paper_sentinel     make_paper_v9.py

say "================ PHASE core 完成 ================"
fi

# ══════════════════════════════════════════════════════════════════════════
# loop —— B 组闭环学习曲线（3 arm × 4 cycle × 60 对，最贵）
# ══════════════════════════════════════════════════════════════════════════
if [ "$PHASE" = "all" ] || [ "$PHASE" = "loop" ]; then
CURPHASE=loop
say "================ PHASE loop 开始 ================"
run B_A1_openloop  out_B_A1 loop_driver.py --arm A1 --cycles 4 --per-cycle 60 --out out_B_A1
run B_A2_rejection out_B_A2 loop_driver.py --arm A2 --cycles 4 --per-cycle 60 --out out_B_A2
run B_A3_fullloop  out_B_A3 loop_driver.py --arm A3 --cycles 4 --per-cycle 60 --out out_B_A3
run aggregate2 out_aggregate2_sentinel aggregate_results.py
run paper2     out_paper2_sentinel     make_paper_v9.py
say "================ PHASE loop 完成 ================"
fi

# ══════════════════════════════════════════════════════════════════════════
# dataset —— 200 组 × 10 帧 可用数据集
# ══════════════════════════════════════════════════════════════════════════
if [ "$PHASE" = "all" ] || [ "$PHASE" = "dataset" ]; then
CURPHASE=dataset
say "================ PHASE dataset 开始 ================"
RUN_CWD="$PROJ/experiments/dataset_v9"
run dataset_lss out_dataset_lss_sentinel run_groups.py --groups 200 --frames 10 --seed 2026
RUN_CWD="$BASH_DIR"
say "================ PHASE dataset 完成 ================"
fi

say "================ 全部完成（phase=$PHASE）================"
cat "$STATUS" | tee -a "$MASTER"

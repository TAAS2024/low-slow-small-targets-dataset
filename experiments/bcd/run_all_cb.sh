#!/usr/bin/env bash
# ============================================================================
# run_all_cb.sh — C 组因子消融 + B 组闭环学习曲线 全量串联执行
# ----------------------------------------------------------------------------
# 设计要点
#   1. 单卡串行（RTX 4060 Laptop 8 GB）——绝不并行，避免显存悬崖
#   2. 每一步独立进程 + 独立日志，失败不中断整条链（记录到 STATUS.tsv）
#   3. 整体可重入：已存在且非空的 *_log 结果目录默认跳过（--force 覆盖）
#   4. nohup + setsid 启动，会话结束/终端关闭不会杀进程
#
# 用法
#   bash run_all_cb.sh            # 断点续跑
#   bash run_all_cb.sh --force    # 全部重跑
#   tail -f /tmp/cb_all.log       # 观察
#   cat STATUS.tsv                # 查看每步状态
# ============================================================================
set -u
cd "$(dirname "$0")" || exit 1

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MASTER=/tmp/cb_all.log
STATUS="$PWD/STATUS.tsv"
[ -f "$STATUS" ] || printf "step\tname\tstatus\tt0\tt1\tdur_s\n" > "$STATUS"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$MASTER"; }

# 若输出目录已有实质产物则跳过
done_already() {
    local out="$1"
    [ "$FORCE" = "1" ] && return 1
    [ -d "$out" ] && [ -f "$out/metrics.json" ] && return 0
    [ -d "$out" ] && [ -f "$out/curve.json" ] && return 0
    return 1
}

STEP=0
run() {
    local name="$1"; shift
    local out="$1"; shift
    STEP=$((STEP + 1))
    local tag
    tag=$(printf "%02d" "$STEP")

    if done_already "$out"; then
        say "SKIP  [$tag] $name  (已有 $out/metrics.json)"
        printf "%s\t%s\tskip\t\t\t0\n" "$tag" "$name" >> "$STATUS"
        return 0
    fi

    local log="/tmp/cb_${tag}_${name}.log"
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
        tail -15 "$log" | sed 's/^/      | /' | tee -a "$MASTER"
    fi
    # 每步之间清一次显存碎片（进程已退出，此处仅等待设备真正释放）
    sleep 20
}

say "================ C 组 + B 组 全量执行开始 (force=$FORCE) ================"
say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ' ')"

# ────────────────────────── C 组：因子消融 ──────────────────────────
# E1 标记注入 + ControlNet 重绘（配对：同背景/点位/外观种子）
run E1_full  out_E1_full   ablation_driver.py --exp E1 --n 150 --out out_E1_full  --cond full
run E1_paste out_E1_paste  ablation_driver.py --exp E1 --n 150 --out out_E1_paste --cond paste

# E2 验证强度（纯 CPU，聚合已有结果，不占 GPU）
run E2_verif out_E2        ablation_driver.py --exp E2      --out out_E2

# E3 无人机域适配（LoRA 合并 vs 不合并 —— 必须独立进程）
run E3_lora   out_E3_lora   ablation_driver.py --exp E3 --n 100 --out out_E3_lora
run E3_nolora out_E3_nolora ablation_driver.py --exp E3 --n 100 --out out_E3_nolora --no-lora

# E4 条件维度（depth+seg / depth-only / seg-only）
run E4_both  out_E4_both  ablation_driver.py --exp E4 --n 100 --out out_E4_both  --cond both
run E4_depth out_E4_depth ablation_driver.py --exp E4 --n 100 --out out_E4_depth --cond depth
run E4_seg   out_E4_seg   ablation_driver.py --exp E4 --n 100 --out out_E4_seg   --cond seg

# E5 轨迹一致性（组内固定外观种子 vs 组内独立种子）
run E5_fixed out_E5_fixed ablation_driver.py --exp E5 --groups 8 --points 8 --out out_E5_fixed --mode fixed
run E5_indep out_E5_indep ablation_driver.py --exp E5 --groups 8 --points 8 --out out_E5_indep --mode indep

# E6 best-of-N 拒绝采样的 yield / 时间成本
run E6_N1 out_E6_N1 ablation_driver.py --exp E6 --n 40 --out out_E6_N1 --n-cand 1
run E6_N2 out_E6_N2 ablation_driver.py --exp E6 --n 40 --out out_E6_N2 --n-cand 2
run E6_N3 out_E6_N3 ablation_driver.py --exp E6 --n 40 --out out_E6_N3 --n-cand 3

# ────────────────────────── B 组：闭环学习曲线 ──────────────────────────
run B_A1_openloop   out_B_A1 loop_driver.py --arm A1 --cycles 4 --per-cycle 60 --out out_B_A1
run B_A2_rejection  out_B_A2 loop_driver.py --arm A2 --cycles 4 --per-cycle 60 --out out_B_A2
run B_A3_fullloop   out_B_A3 loop_driver.py --arm A3 --cycles 4 --per-cycle 60 --out out_B_A3

say "================ 全部完成 ================"
cat "$STATUS" | tee -a "$MASTER"

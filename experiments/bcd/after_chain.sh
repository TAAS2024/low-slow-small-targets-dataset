#!/bin/bash
# after_chain.sh —— 等 run_all_cb.sh 全部完成 → 自动跑下游评测 → 自动汇总
# 用法: setsid nohup bash after_chain.sh >/dev/null 2>&1 < /dev/null &
LOG=/tmp/after_chain.log
cd "/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/experiments/bcd" || exit 1

echo "[$(date '+%F %T')] after_chain 启动，等待 run_all_cb.sh 完成 ..." >> "$LOG"

# 最多等 30 小时
for i in $(seq 1 3600); do
  if grep -q "全部完成" /tmp/cb_all.log 2>/dev/null; then
    echo "[$(date '+%F %T')] 检测到『全部完成』标记" >> "$LOG"
    break
  fi
  if ! pgrep -f run_all_cb.sh > /dev/null; then
    echo "[$(date '+%F %T')] ⚠ run_all_cb.sh 进程已不在（可能异常退出），仍继续收尾" >> "$LOG"
    break
  fi
  sleep 30
done

echo "[$(date '+%F %T')] 等待设备释放 120s ..." >> "$LOG"
sleep 120

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "[$(date '+%F %T')] === 下游评测开始 ===" >> "$LOG"
python3 -u eval_downstream.py \
  --dirs out_D,out_E1_full,out_E1_paste,out_E3_lora,out_E3_nolora \
  --conf 0.25 --batch 8 --fpr >> "$LOG" 2>&1
echo "[$(date '+%F %T')] === 下游评测结束 (exit=$?) ===" >> "$LOG"

echo "[$(date '+%F %T')] === 汇总开始 ===" >> "$LOG"
python3 -u aggregate_results.py >> "$LOG" 2>&1
echo "[$(date '+%F %T')] === 汇总结束 (exit=$?) ===" >> "$LOG"
echo "AFTER_CHAIN_DONE" >> "$LOG"

# downstream — 下游检测效用实验

回应导师 Major 1（缺下游检测实验）与「Validator 无效」质疑。

完整方案见 `·重点节点总结笔记/论文修改第二轮/下游检测实验执行方案-2026-11-20.md`。

## 硬约束

- **数据全部在 D 盘**。WSL 根分区配额 20 GB，任何数据/run 都不许落进去。
- D 盘可用约 17 GB，合成中间产物必须边生成边删（`synth.py` 已内置）。
- 主机内存 7 GB，`/dev/shm` 3.9 G，训练缓存上限 700 MB。

## 快速开始

```bash
cd scripts

# 1. 抽真实帧（按序列切分，跳过无目标帧）
python extract_real.py --split train --frames 15 --out ../data/real
python extract_real.py --split val   --every 8  --out ../data/splits/val_real
python extract_real.py --split test  --every 12 --out ../data/test/antiuav_rgbt_test

# 2. 用真实尺寸分位数反推合成 distance
python fit_size_plan.py --real ../data/real/manifest.json --out ../data/splits/size_plan.json

# 3. 污染查重（必须为 0 才能继续）
python contamination_check.py --build-cache
python contamination_check.py --test-dir ../data/test --out ../data/splits/contamination_report.md

# 4. 合成（断点续跑，DISTANCES 用第 2 步输出的数组）
python synth.py --arm a2_cdff     --n 2400 --distances '<上一步>' --resume
python synth.py --arm a2_nofilter --n 2400 --distances '<上一步>' --resume
python synth.py --arm a1_copypaste --n 2400

# 5. 拼臂
python build_arm.py --all

# 6. 训练（mosaic 强制 0）
python train_arm.py --arm A0 --seed 0

# 7. 评测与统计
python fppi_eval.py --weights ../runs/A2_s0/weights/best.pt \
    --test-dir ../data/test/antiuav_rgbt_test --tag A2_s0_antiuav
python compare_stats.py --all --pair A2:A0,A2:A1,A2:A2nf --subset antiuav
```

## 臂

| 臂 | 数据 | 回答 |
|:--|:--|:--|
| A0 | 2,400 真实 | 基线 |
| A1 | + 2,400 Copy-Paste | 增益是否只是「图变多了」 |
| A2 | + 2,400 CDFF | 主张臂 |
| A2nf | + 2,400 CDFF（验证器关） | **验证器有没有用** |
| A3 | + 2,400 AeroGen | 与 SOTA 可比 |
| A2_25 / A2_50 | + 600 / 1,200 CDFF | 合成比例扫描 |

## 红线

1. 污染查重不为 0 不许合成。
2. `mosaic=0.0` 所有臂一致，不许单臂调参。
3. 配对 bootstrap 的 CI 跨 0 只能写 `no measurable difference`。
4. `n_gt_small < 30` 时 AP_S 报 N/A，不许用伪指标。
5. A3/A4 复现失败必须明写，不许伪装已对比。
6. 闭环接受样本不得用于评估同族检测器（S9 循环论证）。

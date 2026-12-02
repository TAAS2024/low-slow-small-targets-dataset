# CDFF-final.docx 数据诚信审计

- **审计对象**：`·重点节点总结笔记/论文写作/CDFF-final.docx`（2 668 033 B，mtime 2026-10-30 16:19，md5 `0d45cd715e5cb9249c2ac88c366e507a`，233 段 / 8 表 / 4 图）
- **对照基线**：`CDFF_Neurocomputing_v20.docx`（229 段 / 8 表 / 4 图）
- **证据源**：GitHub `TAAS2024/low-slow-small-targets-dataset` 裸 clone，HEAD = `29a88dd`（= origin/main）
- **审计日期**：2026-10-30
- **方法**：`paper-number-provenance-audit`；所有数字由独立脚本从产物 JSON 重算，**不复用仓库内任何审计脚本的结论**

---

## 一、结论

**GitHub 里的说法与实验数据证据相符，实验不是伪造的。**

- 全文 8 张表格、正文全部标量、全部派生聚合值，均可从仓库产物独立复算到论文所写精度；
- 数字词表对撞（把全部产物 JSON 叶子值展开成 52 950 个候选串）扫描正文 722 个数字 token，**未命中 76 个中 58 个是参考文献标识、18 个人工查证后全部落地**（地址 2、硬件型号 3、配置常量 2、已复算派生值 7、算术闭合 4）→ **零个凭空数字**；
- 仓库自带 `audit_tables_v20.py` 49 项断言全过，S7 三态单测全过。

**但有 3 处散文陈述与自身数据方向相反，必须改稿**（数字对、话讲错，属诚信审计的第一号失败模式）：

| # | 位置 | 严重度 |
|---|---|---|
| 1 | §5 讨论段「rejects close to four of every five」——实为 40.8%，夸大 2 倍 | 🔴 必改 |
| 2 | §4.5.2「the dual arm is worst on BGE」——最差的是 seg-only，且 dual 显著优于 seg | 🔴 必改 |
| 3 | §4.5.1 三重方向反向（把 p=0.95 的零结果说成「removes」；BGE 下降说成「does not improve」；LCR 当亮度不连续的证据） | 🔴 必改 |

另有 1 处口径缺陷（Table B1 的「Median」是上中位序统计量）+ 3 处排版/一致性小瑕，见第四、五节。

---

## 二、版本差异：数字集合零新增

先证「本次修订没有引入任何新数字」，再谈复算。

| 项 | 结果 |
|---|---|
| 表格逐格对比（8 表 / 63 格） | **完全相同**；唯一差异 T7 表头 `R_aerial` → `Raerial`（下标格式） |
| 正文数字 token 集合 | 1171 → 1159；唯一新增 `2024`（出现在 GitHub URL）；删除的 13 个 token 全是公式编号 `3–16`（移入 OMML，python-docx 提不到） |
| 占位符扫描 | `[TBC]`/TODO/TBD/XXX/??/PENDING 全为 0 |
| 修订痕迹 | `<w:ins>`/`<w:del>`/`commentReference` 全为 0，无 comments.xml |
| 正文实质改动 | 21 hunk，全部为作者单位改写、§3 引导段与图 1 图注重写、`R_aerial`→`R`+下标格式、公式编号进 OMML |

> **推论**：CDFF-final 的全部实验数字与已审计的 v20 逐 token 相同，因此的 v20 复算结论直接继承。

---

## 三、分层复算结果

### 层 A：生成器幂等性 —— ⚠ 无法执行（保留判定）

论文目录下**无 `CDFF-final.docx` 的生成脚本**（无 `build_final.py`）。

缓解证据：数字集合与 v20 完全一致；而 v17 审计已证明生成链幂等（229 段 + 291 格零差异，见 `v17-数据诚信审计-2026-10-24.md`）。故判为**继承有效、本次不可重验**。

### 层 B：产物 → 表格（逐样本复算）

| 表 | 产物 | 复算方式 | 结果 |
|---|---|---|---|
| Table 2 吞吐 | `out_D/timing.json`（300 条） | 逐条统计 | ✓ mean 14.576→14.58、median 14.565→14.57、min 12.37、max 18.30 |
| Table 3 主评测 | `out_D_eval/results.json`（300 samples） | **先证明从 300 samples 复算值 == `summary.json` 字段**（证明读对了文件），再用自算值对论文 | ✓ 全对 |
| Table 4 双条件融合 | `out_E1_fusion/fusion.json` | 配对重算 | ✓ 全对 |
| Table 5 消融 | `out_E3_*/out_E4_*/metrics.json` | summary 级核对 | ✓ 数值全对（⚠ 无逐样本 `results.json`，见第六节） |
| Table 6 闭环 | `out_B_A*/curve.json` | 逐轮重算 + 时间派生 | ✓ 全对 |
| Table 7 / B1 下游 | `out_downstream/downstream.json` | 逐样本重算 8 臂均值/中位 | ✓ 8 行均值全对（⚠ 中位口径见第五节） |
| Table 8 / B2 解析器 | `experiments/llm_eval/results.json` | 分字段/分子集重算 | ✓ 全对 |
| 附录 A.2 背景池 | 外部数据 | 内部算术闭合 | ✓ 四条独立恒等式同时成立 |

**Table 3 细节（全部独立复算通过）**

- E_pos `1.226 ± 0.448 px`，范围 [0.228, 5.708] ✓（总体标准差口径，非样本 stdev）
- E_scale `0.028 ± 0.021`，[0.010, 0.208] ✓
- IoU `0.706 ± 0.126`，[0.377, 0.959] ✓
- IoU ≥ 0.5：282/300 = **94.0%** ✓；E_pos < 1 px：88/300 = **29.3%** ✓；E_scale ≤ 3%：184/300 = **61.3%** ✓
- 跨模态 IoU 300/300，全部 `assumed=True`（构造性，非测量——论文已如实声明）
- BRISQUE `20.55`（中位 14.64），[-11.16, 102.03]，通过率 265/300 = **88.3%** ✓
- 条件熵：横向 3.305 / 纵向 3.296 / 尺度 2.497 bits ✓（照 10 bins + log2 实现重算，与 summary 逐位一致）
- 唯一条件元组 300/300 ✓

**Table 6 细节**

- A1：0.583 / 0.583 / 0.567 / 0.567（`yield_per_attempt`），240 尝试 / 138 接受，gen 4269 s ✓
- A2：0.750 / 0.667 / 0.717 / 0.733（`acceptance_over_targets`），720 / 172，gen 12 854 s ✓
- A3：同 A2 四值，704 / 172，gen 14 596 s ✓
- 每次尝试 20.73 vs 17.85 s → +16.1% ✓；总时长 +13.5% ✓；尝试数 −2.2% ✓
- A1 失败码 `S9_UNDETECTABLE` 72 / 总拒绝 102 = **70.6% ≈ 71%** ✓

**Table 8 细节**

- 五字段：scene_type 95 / 0.979 / 0.821 / +0.158；time_of_day 92 / 1.000 / 0.804 / +0.196；weather 91 / 0.967 / 0.868 / +0.099；camera_position 94 / 1.000 / 0.862 / +0.138；action 95 / 0.979 / 0.895 / +0.084 ✓
- 完整 schema 0.930 / 0.570 / **+0.360** ✓；invalid_rate（llm = tpl）= 0.0（300 pooled completions）✓
- 字段级均值 0.9850 / 0.8500 ✓；子集 joint：paraphrase_en 0.9867 vs 0.5867 ✓、paraphrase_cn 0.980 vs 0.760 ✓
- 子集样本数 20+20+20+15+15+10 = 100 ✓

### 层 C：派生聚合值

| 论断 | 论文值 | 复算值 | 判定 |
|---|---|---|---|
| 小于 40 px 组 vs 其余（各 150） | IoU 0.670 vs 0.742；scale 4.2% vs 1.5%；pos 1.26 vs 1.19 px | 同 | ✓ |
| Pearson r(pos, target_px) | −0.043 | −0.0428 | ✓ |
| pos > 0.5 px 占比 | 98.0% | 98.0% | ✓ |
| 五相位 pos 极差 | 0.097（1.186–1.283） | 同；IoU 0.692–0.714 | ✓ |
| 分场景 BRISQUE 最好/最差 | forest 14.53 / pure_sky 34.47 | 同；9 类 n 合计 300 | ✓ |
| 位移占对角线 | 0.080% | 1.226 / hypot(1280,853) = 0.0797% | ✓ |
| E5 轨迹余弦 | 0.545 ± 0.184 vs 0.136 ± 0.106，「roughly fourfold」 | 0.5448/0.1842 vs 0.1356/0.1056；比值 4.02 | ✓ |
| E6 best-of-N | 0.9234 → 0.9574 → 0.9707；+3.4 / +1.3 点 | 0.0340 / 0.0133 | ✓ |
| 附录 A.2 池 | 九类合计 37 852；37 540/37 852 = 99.2%；7.54% | 四条恒等式全部闭合 | ✓（算术层） |

### 层 D：§4.4 三态链（302 池）

> 踩坑记录：初版按 `sample_id` 去重得 weak=266（错），因为两条难例的 sample_id 同为 `a0149`。改为按下标计数后全部对上。

n = 302，weak 267（88.4%）、strong 161（53.3%）、both 158、union 270、Jaccard **0.5852 → 0.585** ✓
链拒绝 141（46.7%）✓、标量单独拒绝 35 ✓、同时拒绝 32 / 一致率 0.6291 ✓、267 中被链再拒 **109（40.8%）** ✓
300-only 口径 265 / 161 / 158 / Jaccard **0.590** ✓
池构成 `out_D` 300 + `out_E1_full` 1 + `out_E1_paste` 1 ✓（两条 a0149 的 BRISQUE 分别 −3.36 / −3.37，证明是两个不同成图，非重复计数）

### 层 E：阈值 vs 代码（附录 A.3 抽验）

`brisque_thr = 45.0` ✓｜`iou_thr = 0.5`、`conf_thr = 0.25` ✓｜`cross_modal_iou_thr = 0.95` ✓｜`dval = clip(d/200, 0.15, 0.7)` ✓｜`nu ~ U(0.12,0.88)`、`nv ~ U(0.10,0.68)` ✓｜`cnet_scales = (0.85, 0.85)`、`blend_strength = 0.65` ✓｜N = 15 × s = 0.65 → floor = **9 执行步** ✓｜`feather_px = 12`、`pad_ratio = 2.5` ✓｜`fp = max(2, min(12, round(0.05·actual_px)))`、`sigma = max(0.8, fp/2.5)` ✓｜融合带 `soft_mask > 0.002` ✓｜buffer threshold 50 ✓

### 层 F：数字词表对撞

产物 JSON 全部叶子值按 0–4 位舍入展开 = 52 950 个候选串 → 命中正文 646 个不同数字串，**未命中 76 个**：

- **58 个属参考文献**（arXiv ID、DOI、页码、年份）
- **18 个需人工复核**，逐个查证后全部落地：作者地址 2、硬件型号/driver 3、配置常量 2、派生比率 4（29.3 / 61.3 / 53.3 / −2.2，均已复算通过）、p 值 2（已复算）、Pearson r 1（已复算）、池分类计数 1（算术闭合）、背景污染率 2（算术闭合）

> **结论：不存在任何凭空数字。**

### 层 G：仓库自带审计（裸 clone，非本地工作区）

- `audit_tables_v20.py` → **49 通过 / 0 失败**
- `validator/v7_consistency/test_s7_tristate.py` → **ALL PASSED**
- README §8 头条数字与论文 §4.3 / §4.4 / Table 3 逐项一致（1.226±0.448、0.028±0.021、0.706±0.126、94.0%、20.55、88.3%、14.58 s、267/161/158、Jaccard 0.585、300-only 0.590）

---

## 四、不一致项（必改）

### 🔴 1. §5 讨论段残留被撤回的旧数字，措辞夸大 2 倍

段落 [136]：

> "Stage-wise validation … holds as a screening claim: it **rejects close to four of every five** composites that a calibrated perceptual threshold accepts"

| 论文值 | 复算值 | 差因 |
|---|---|---|
| close to **four of every five**（≈80%） | 109 / 267 = **40.8%**（两个五分之一） | 疑似被撤回的旧值 79.8%（213/267）在散文改写中的残留 |

**孤例证据**：摘要、§4.4、§6 结论全部正确写 40.8%，只有 §5 这一句错。§4.4 已明确写出 "Two figures from earlier drafts are withdrawn: 79.8% (213 of 267) and 81.5% (246 of 302)"。

**处置**：改为 "rejects two of every five composites"，或直接写 40.8%。

### 🔴 2. §4.5.2 称「dual 臂 BGE 最差」，与数据方向相反

段落 [125]：

> "the dual arm is **worst** on boundary-gradient excess (2.286 against 2.114 for depth-only and 2.316 for segmentation-only; paired Wilcoxon p = 1.1e-05 and p = 0.006)"

| 项 | 论文值 | 复算值 | 判定 |
|---|---|---|---|
| dual BGE | 2.286 | 2.2858 | ✓ 数值对 |
| depth-only | 2.114 | 2.1136 | ✓ |
| segmentation-only | 2.316 | 2.3164 | ✓ |
| 「dual 最差」 | 最差 = dual | **最差 = seg-only（2.3164 > 2.2858 > 2.1136）** | ✗ 方向反 |
| dual vs seg 配对差 | （暗示 dual 更差） | **Δ = −0.0306，p = 5.95e-03 → dual 显著优于 seg** | ✗ 方向反 |

BGE 为 lower-is-better。诚实表述应为：**dual 显著差于 depth-only（Δ +0.172，p = 1.1e-05），但显著优于 seg-only（Δ −0.031，p = 0.006）**。

同段后文「furthest from unity on LCR (1.302 against 1.268 and 1.258)」是**正确**的（|0.302| > |0.268| > |0.258|），但正文没给 LCR 的 p 值（0.76 与 0.027），读者会误以为两处都显著。

### 🔴 3. §4.5.1 机制叙述与其自身数据三项反向

段落 [120]（三个数字全对，三个结论全错）：

> "Repainting moves the local contrast ratio from 1.655 to 1.338 and the ring-band luminance jump from 0.247 to 0.243 (paired Wilcoxon p = 4.9e-05 and **p = 0.95**): hard pasting leaves a foreground-background luminance discontinuity that depth-guided repainting **removes**"

| 子句 | 数据事实 | 判定 |
|---|---|---|
| (a) RLJ 0.247→0.243，**p = 0.95** | 零结果 | ✗ 被叙述成 "removes the luminance discontinuity" |
| (b) "The gradient measure **does not improve** (2.253 to 2.153, p = 0.96)" | 均值下降 0.100（4.4%），BGE 越低越好 → **有改善但不显著** | ✗ 措辞反 |
| (c) "leaving a **marginally stronger** residual edge" | 2.153 < 2.253 → **更弱** | ✗ 方向反 |
| (d) 把 LCR（局部对比度比）当作「亮度不连续」的证据 | LCR 与 RLJ 是不同量；RLJ 才是亮度跳变 | ✗ 概念混淆 |

**真正显著区分两臂的只有 LCR**（p = 4.9e-05）。结论段 [142] 亦复述 "hard pasting leaves a luminance discontinuity (LCR 1.655 to 1.338)"，同样把 LCR 当亮度不连续的证据。

---

## 五、口径与排版问题

### 🟡 4. Table B1「Median best IoU」实为上中位序统计量

`experiments/bcd/eval_downstream.py:179`：

```python
iou_best_median = round(sv[n // 2], 4)
```

偶数 n 时 `sv[n//2]` 是上中位序统计量，不是中位数。

| 臂 | 真中位 | 代码值 | 偏差 |
|---|---|---|---|
| out_D | 0.8054 | 0.8055 | +0.0001 |
| E1_full | 0.8188 | 0.8223 | +0.0035 |
| E4_depth | 0.7551 | 0.7623 | +0.0072 |

**交叉印证**：§4.3 正文引 0.805（真中位）、Table B1 引 0.806（上中位）——两个不同值来自同一底层数据，恰好互证该口径缺陷。

**影响**：8 行全部同向偏移 +0.003~+0.007，**不改变任何臂间比较结论**（所有臂同法计算）。

**处置二选一**：① 改代码为真中位并重算表 B1；② 列名改 "Upper median best IoU"，表注说明定义（现有表注只提舍入，未定义统计量）。

### 🟢 5. 摘要 `Generating Generating` 重复词（排版缺陷）

### 🟢 6. 数据可用性声明与摘要自相矛盾

摘要已给出 GitHub URL（"is available at https://github.com/TAAS2024/…"），而 "Data and Code Availability" 写 "will be released at a public repository **on acceptance** … available from the corresponding author on reasonable request in the interim"。仓库现已 public → 应改为已发布。

### 🟢 7. 产物侧缺陷（不影响论文）

`out_D_eval/summary.json` 的 `by_time_of_day` 只有 afternoon / dusk / night **三个**相位（缺 dawn / morning）。论文用的是全部五相位且数值正确 → 是产物 summary 的缺陷，不是论文问题。建议修 summary 生成器。

---

## 六、无法验证项（保留判定，不计为造假证据）

| # | 缺口 | 影响 | 缓解 |
|---|---|---|---|
| 1 | `CDFF-final.docx` 无生成脚本 | 层 A 幂等性无法执行 | 数字集合与 v20 逐 token 一致；v17 已证生成链幂等 |
| 2 | `out_E3_*/` `out_E4_*/` 只有 `metrics.json`，无逐样本 `results.json` | Table 5 只能追到 summary，不能追到原始记录 | 四臂几何值完全相同（IoU 0.7064 / Epos 1.252）是**真实且自洽**的：BRISQUE 各异（20.55/20.55/20.56/20.55）证明是分别评测，几何相同源于「坐标/尺度/标记几何在生成模型上游已确定」 |
| 3 | `experiments/llm_eval/runs.jsonl` 不在仓库 | 「three independent passes / 300 completions」无法重建 | `replication.run_stubs` 三条记录 timestamp 各异、latency_mean 各异（0.9849/0.9852/1.1015）→ 确为三次真实调用；但 accuracy 三次完全相同（sd = 0.0），即 temperature 0.1 下模型完全稳定，**未提供方差**。论文未声称方差，不构成错误 |
| 4 | 背景池 37 852 张不在仓库 | Table 2 / 附录 A.2 无法外部复算 | 四条独立闭合恒等式同时成立（九类求和、99.2%、37 559−19、+304/+8），伪造数字同时满足四条的概率极低 |
| 5 | 历史遗留（上轮已记录，未处理） | Web 端零验证器调用；`batch_results.json` 缺失；`dataset_v9` 路径不传 `expected_px` | 不影响论文数字 |

---

## 七、审计脚本（已归档）

`experiments/bcd/_reports/scripts/`

- `independent_recompute.py` — Table 3（样本级全量）+ Table 7 → **70 / 75 通过**，5 项失败全因 `out_E3/E4` 缺 `results.json`，非数据不符
- `independent_recompute2.py` — Table 4、§4.5.1 等同性、§4.5.2 边界指标、Table 6、§4.6 时间派生、A1 失败码，含**派生论断探针**（"dual 最差" 断言 → ✗）
- `independent_recompute3.py` — Table 8、Table 2 吞吐、§4.4 302 池 → **42 / 42 通过**
- `number_sweep.py` — 数字词表对撞筛子

运行方式：

```bash
cd <repo>/experiments/bcd && python3 _reports/scripts/independent_recompute.py
python3 _reports/scripts/independent_recompute3.py <repo>
```

---

## 八、对外可承担的判定

> 全文 8 张表格与正文数字**全部可溯源，无凭空数字，实验非伪造**；外部审稿人 clone 仓库后可按本文档逐项复现。
> 但论文有 **3 处派生陈述与数据方向相反**（§5 的 40.8% 写成「五分之四」、§4.5.2 的「dual 最差」、§4.5.1 的三重反向），必须在投稿前改正——它们不影响底层数据的真实性，但会直接损害可信度。

# CDFF — 低慢小目标合成数据集生成框架

[English](README.md) | 中文

面向低慢小（LSS）空中目标的**合成数据生成框架**：生成器 + 独立验证器 + 闭环反馈。
每个样本的目标位置、尺度与标注框在渲染之前就已确定，渲染之后可被独立验证。

> **命名说明**：本框架论文名为 **CASF — Condition-driven Auditable Synthesis Framework**。`CDFF`（Closed-loop Data Flywheel Framework）是内部代码代号，目录名、模块名、manifest 字段继续沿用，以保证历史实验产物仍可解读。

配套论文：*CASF — Condition-driven Auditable Synthesis Framework for Controllable LSS Aerial Target Dataset Synthesis*（撰写中，目标期刊 Big Data Research）。

---

## 1. 问题

低慢小目标——小型多旋翼、系留风筝、浮空器、气球——在 200 m 处约占 18 像素、500 m 处约占 7 像素（0.3 m 目标），雷达截面小、声学与热特征弱，真实数据极难采集。用扩散模型批量生成训练数据看似直接，实际有两个障碍：

**无法无人值守地控制几何。** 布局条件模型需要逐样本手工准备条件图；提示词条件给不出可信的坐标与尺度。生成器不知道目标该落在哪、该多大，标注框也就无从谈起。

**无法判断哪些样本该留下。** 感知指标（BRISQUE、ImageReward 等）在成图上计算，与检测器需要的几何一致性解耦：一张图可以很逼真，却违反透视或尺度。

CDFF 把这两件事当作同一个问题处理：把一张普通背景照片转成几何已声明、且事后可验证的样本。

---

## 2. 架构

```
┌──────────────────────────────────────────────────────────────┐
│                       GENERATOR（生成端）                      │
│  M1 语义解析 → M2 背景检索 → M3 深度/可供性提取 → M4 marker 注入 │
│  → M5 LoRA 合成 + ControlNet 条件重绘 → M6 RGB→伪红外        │
└───────────────────────────────┬──────────────────────────────┘
                                │ 像素对齐 RGB–IR 对 + 标注框
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                       VALIDATOR（验证端）                      │
│  V1–V5 输入与生成中拦截       V6–V9 输出审查                    │
└───────────────────────────────┬──────────────────────────────┘
                                │ 结构化失败码（S6_BLUR / S8_POSITION_JUMP …）
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                     CLOSED LOOP（闭环）                        │
│  失败码 → 组件路由 → FailureBuffer → 增量微调 → 权重替换          │
└──────────────────────────────────────────────────────────────┘
```

**生成端**从背景图自身推导空间条件，不做人工布局。单目相对深度给出插入深度，规则化可供性图给出语义条件，marker 注入把两者写进 ControlNet 的 depth/seg 条件图。目标 footprint 由声明距离经解析式直接给出，不从深度估计里读取——正因为它是解析的，事后才能拿实际落位去核对。

**验证端**与生成端完全解耦，任何模块不给自己打分。九个阶段逐步检查，通过则短路继续，失败则返回命名阶段的失败码。

**闭环**按失败码把样本路由到产生它的模块，三范式分别为 Pass→Train、Fail→Fix→Contrast、Rank→Align。

---

## 3. 代码结构

```
.
├── lss_paths.py                    # 资产路径解析（唯一真源）
├── app/
│   ├── web_app.py                  # Flask 入口
│   ├── llm_parser.py               # M1 语义解析 → 结构化 schema
│   ├── background_searcher.py      # M2 背景检索（四层降级）
│   └── condition_generator_v7.py   # M3 深度/可供性 + 逐帧编排
├── generator/
│   ├── lora_inpainter_v7.py        # M4/M5 LoRA 合成 + ControlNet 重绘
│   ├── lora_loader.py              # LoRA 加载 / 检视 / 合并（kohya 格式）
│   ├── gap_condition.py            # 缺口条件化渲染
│   └── rgb2ir_converter.py         # M6 RGB→伪红外
├── validator/                      # V1–V9
│   ├── v1_json_validator.py
│   ├── v2_transformer_validator.py
│   ├── v2_bg_gate.py               # 背景闸（消融臂用）
│   ├── v3_controlnet_validator.py
│   ├── v4_lora_validator.py
│   ├── v4_raw_gate.py              # 原始图闸（消融臂用）
│   ├── v5_ir_validator.py
│   ├── v6_quality/                 # 感知质量 + IR 信号
│   ├── v7_consistency/             # 尺寸 / 光照 / IR 框 / 跨模态
│   │   └── test_s7_tristate.py     # 回归：PASS/FAIL/SKIP 不许混为一谈
│   ├── hdu/                        # 硬例挖掘：特征 / 效用 / 选择器 / 判别器
│   ├── v8_trajectory_validator.py
│   └── v9_detection_validator.py
├── loop/
│   ├── validator_pipeline.py       # S6→S9 短路串联
│   ├── failure_buffer.py           # 失败缓冲 + 阈值触发
│   ├── trainable_classifier.py     # 范式 A 可训练分类器
│   ├── router.py                   # 失败码 → 修复动作
│   ├── retry_policy.py             # 按 (stage, 距离档) 的 Beta 后验重试
│   ├── param_controller.py         # π 重分配
│   ├── fine_tuner.py               # 增量微调适配器
│   ├── weight_swap.py              # 适配器热切换（file_hash 防串档）
│   ├── heldout_guard.py            # 留出集守门，拦截 reward hacking
│   └── ratchet.py                  # θ 棘轮 + θmax 标定
├── training/                       # 目标 LoRA：配方 + 训练脚本 + 说明
│   ├── train_lora.py               # diffusers+PEFT 训练器，导出 kohya 键
│   ├── README.md                   # 已发布权重元数据里记录的配方
│   └── configs/
│       ├── lora_sd15_drn3.yaml     # train_lora.py 的配置
│       └── kohya_sd15_drn3.toml    # sd-scripts 原配方
├── preprocessing/                  # 数据集构建（纯 CPU）
│   ├── prepare_background_pool.py  # 实拍图 → 九类背景池 + JSONL
│   └── prepare_lora_dataset.py     # 目标图 → kohya 训练目录
├── notebooks/
│   ├── 01_quickstart.ipynb         # 由 build_quickstart.py 生成
│   ├── build_quickstart.py
│   └── smoke_run.py                # 无权重执行全部单元
├── tests/
│   ├── test_lora_loader.py         # 键名映射 + 合并数值自检
│   ├── test_geometry_lss.py        # 框/尺度几何，无需权重
│   ├── test_reallocate_modes.py    # π 重分配
│   ├── test_closed_loop_parts.py   # 路由 / 重试 / 热切换 / 棘轮
│   └── test_a4_gate_retry.py       # 闸门与重试的交互
├── experiments/                    # 复现脚本与汇总结果
│   ├── bcd/                        # 闭环、消融与融合扫描
│   ├── downstream/                 # 检测器训练与逐臂评估
│   ├── chapter4_evaluator/         # 生成对的独立分析执行器
│   ├── llm_eval/                   # LLM 解析器 vs 模板解析器
│   ├── step_sweep/                 # 重绘质量步数扫描（D1–D8）
│   ├── dataset_v9/                 # 数据集构建记录，200 组 × 10 帧
│   └── dataset_v10/                # 闭环数据集 v10
├── THIRD_PARTY_LICENSES.md         # 第三方许可清单及其影响
└── NOTICE                          # 署名，含底模许可声明
```

---

## 4. 论文 ↔ 代码对应

| 论文模块 | 文件 | 入口 |
|---|---|---|
| M1 语义解析 | `app/llm_parser.py` | `parse_to_dual_json()` |
| M2 背景检索 | `app/background_searcher.py` | `search_background()` |
| M3 深度/可供性提取 | `app/condition_generator_v7.py` | `extract_depth_matched()` / `heuristic_segment()` |
| M4 marker 注入 + LoRA 合成 | `generator/lora_inpainter_v7.py` | `LoraInpainterV7._generate()` |
| M5 ControlNet 重绘 | `generator/lora_inpainter_v7.py` | `LoraInpainterV7.inpaint()` |
| M6 RGB→伪红外 | `generator/rgb2ir_converter.py` | `rgb_to_whitehot()` |

| 验证阶段 | 文件 | 检查数 | 失败码 |
|---|---|---|---|
| V1 JSON 结构 | `validator/v1_json_validator.py` | 6 | `A1_*` |
| V2 Transformer | `validator/v2_transformer_validator.py` | 6 | `A2_*` |
| V3 ControlNet 条件 | `validator/v3_controlnet_validator.py` | 4 | `A3_*` |
| V4 LoRA 采样 | `validator/v4_lora_validator.py` | 3 | `A4_*` |
| V5 红外通道 | `validator/v5_ir_validator.py` | 3 | `A5_*` |
| V6 感知质量 | `validator/v6_quality/quality_validator.py` | 3 | `S6_*` |
| V7 一致性 | `validator/v7_consistency/consistency_validator.py` | 4 | `S7_*` |
| V8 轨迹物理 | `validator/v8_trajectory_validator.py` | 4 | `S8_*` |
| V9 检测 | `validator/v9_detection_validator.py` | 3 | `S9_*` |

闭环组件：`failure_buffer.py`（缓冲与阈值）、`validator_pipeline.py`（短路串联）、`trainable_classifier.py`（范式 A）。

| 闭环环节 | 文件 | 作用 |
|---|---|---|
| 失败路由 | `loop/router.py` | 失败码 → 修复动作 |
| 重试策略 | `loop/retry_policy.py` | 按 (stage, 距离档) 的 Beta 后验决定重采样 |
| 参数控制 | `loop/param_controller.py` | π 重分配 |
| 增量微调 | `loop/fine_tuner.py` | 在已接受批次上微调目标适配器 |
| 适配器热切换 | `loop/weight_swap.py` | 切换生效适配器，以 `file_hash` 防串档 |
| 留出集守门 | `loop/heldout_guard.py` | 拦截在留出集上过拟合代理指标的轮次 |
| θ 棘轮 | `loop/ratchet.py` | 单调阈值调度与 θmax 标定 |
| 缺口条件化 | `generator/gap_condition.py` | 按显式覆盖缺口条件渲染 |
| 硬例挖掘 | `validator/hdu/` | 特征 / 效用 / 选择器 / 判别器 |
| 消融闸门 | `validator/v2_bg_gate.py`、`validator/v4_raw_gate.py` | 各消融臂使用的背景闸与原始图闸 |

V7 的每个维度只有三种状态——`PASS`、`FAIL`、`SKIP`，而 `SKIP` 不是通过：没有可用输入的维度记为 `SKIP` 并排除在判定之外，一个维度都没评估的样本判 `SKIP` 而不是接受。`python validator/v7_consistency/test_s7_tristate.py` 不需要任何模型权重就能校验这条约定。

---

## 5. 安装

```bash
git clone https://github.com/TAAS2024/low-slow-small-targets-dataset.git
cd low-slow-small-targets-dataset
pip install -r requirements.txt
```

依赖装在 `requirements.txt` 里（PyTorch 走 +cu124 wheel）。验证器、审计脚本、预处理脚本与 `tests/` 纯 CPU 即可；生成需要 GPU，论文中的单帧耗时在单张 8 GB 显卡上测得。`ultralytics` **默认不安装**——V9 属可选项，且其许可为 AGPL-3.0（见 §11）。

---

## 6. 模型与资产

仓库不含权重与图片，需自行下载或准备。全部路径由 `lss_paths.py` 解析，设置 `LSS_PROJECT_ROOT` 指向资产所在目录即可。

| 资产 | 默认路径 | 获取 | 许可 |
|---|---|---|---|
| SD 1.5 底模 | `0-model/stable-diffusion-v1-5` | `hf download sd-legacy/stable-diffusion-v1-5 --local-dir <path>` | CreativeML OpenRAIL-M |
| ControlNet depth | `0-model/sd-controlnet-depth` | `hf download lllyasviel/sd-controlnet-depth --local-dir <path>` | OpenRAIL |
| ControlNet seg | `0-model/sd-controlnet-seg` | `hf download lllyasviel/sd-controlnet-seg --local-dir <path>` | OpenRAIL |
| MiDaS 深度权重 | HF 缓存 | `hf download lllyasviel/Annotators --include "dpt_hybrid-midas-501f0c75.pt"` | MIT（MiDaS 本体） |
| CLIP ViT-B/32 | HF 缓存 | `hf download openai/clip-vit-base-patch32` | MIT |
| YOLOv8x（仅 V9） | `0-model/yolov8x.pt` | `python -c "from ultralytics import YOLO; YOLO('yolov8x.pt')"` | **AGPL-3.0** |
| 目标 LoRA | `2-Lora training/best_models/*.safetensors` | 自己训练，见 `training/README.md` | 继承 OpenRAIL-M |

前三个必须是 diffusers 目录快照（代码对它们调 `from_pretrained`），不是单文件 `.safetensors`。MiDaS 与 CLIP 两项按 repo id 加载，必须落在 HuggingFace 缓存里，指向本地目录无效。国内可设 `HF_ENDPOINT=https://hf-mirror.com`。

**背景池**：论文使用九类共 37,852 张实拍背景（`airfield` / `coastal` / `desert` / `forest` / `industrial` / `mountain` / `pure_sky` / `rural` / `urban`），本仓库不含。自备时跑 `preprocessing/prepare_background_pool.py`：它按类建目录、统一裁成 16:9，并写出检索器要读的 `_metadata.jsonl`（时段 / 天气，用于四层降级匹配）。数量不设下限，几十张即可跑通流程，细节见 `preprocessing/README.md`。

**目标 LoRA**：本仓库按设计不附带任何 LoRA——论文的主张是换用任意目标 LoRA 都能生成，因此把它作为可替换扩展点。需要 SD 1.5 架构的 kohya 格式 LoRA（`lora_unet_*` 键），路径在 `lss_paths.LORA_PATH`，改一行即可指向自己的权重。合并只作用于 UNet，text encoder 分支默认跳过。用 `python generator/lora_loader.py <权重>` 可先体检：键数、rank/alpha、UNet 与 text encoder 各覆盖多少模块、元数据里记录的许可。要自己训一个，见 `training/README.md`。

---

## 7. 使用

```bash
# 检查资产是否就位
python lss_paths.py

# Web 界面
cd app && cp .env.example .env   # 填 API Key
python web_app.py                # → http://127.0.0.1:5000

# 单独调用验证器
python validator/v6_quality/quality_validator.py IMG.png --ir IR.png
python validator/v7_consistency/consistency_validator.py IMG.png --ir IR.png --gt gt.json
python validator/v7_consistency/consistency_validator.py IMG.png --expected-px 60 --gt gt.json
python validator/v7_consistency/consistency_validator.py IMG.png --gt gt.json --physical-fallback
python validator/v8_trajectory_validator.py traj.json
python validator/v9_detection_validator.py IMG.png --gt bboxes.json --model yolov8x.pt

# 复算论文全部表格（新克隆 51 条断言 51 通过；本地有背景池时 53 条——背景池本身不随仓库分发）
python experiments/bcd/_reports/scripts/audit_tables_v20.py

# LoRA：体检 → 训练
python generator/lora_loader.py path/to/adapter.safetensors
python generator/lora_loader.py path/to/adapter.safetensors --json
python training/train_lora.py --print-config                 # 只解析配置，不用 GPU
python training/train_lora.py --config training/configs/lora_sd15_drn3.yaml \
    --set data.image_dir="$LSS_PROJECT_ROOT/0-database/kohya_dataset/10_drn3_uav"

# 数据准备（纯 CPU）
python preprocessing/prepare_background_pool.py --src ~/photos --labels labels.jsonl
python preprocessing/prepare_lora_dataset.py --src ~/drones \
    --out "$LSS_PROJECT_ROOT/0-database/kohya_dataset" --class-name drn3_uav

# 不需要权重的自检
python tests/test_lora_loader.py
python validator/v7_consistency/test_s7_tristate.py
python notebooks/smoke_run.py                                 # 执行 Notebook 全部单元
```

`loop/validator_pipeline.py` 是库不是脚本，用法为：

```python
from loop.validator_pipeline import ValidatorPipeline, build_sample_from_geometry

pipe = ValidatorPipeline(s0, s1, s2, s3)
result = pipe.validate({
    "id": "s001",
    "rgb": rgb_ndarray, "ir": ir_ndarray,
    "rgb_bbox": [cx, cy, w, h],      # 归一化
    "ir_bbox":  [cx, cy, w, h],      # 归一化
    "expected_px": 60,               # 声明的目标宽度，给了才计算 E_scale
    "gt_bboxes": [[x1, y1, x2, y2]], # 像素
})
```

`build_sample_from_geometry()` 从生成端把这条链接上：`app/condition_generator_v7.py` 的两个入口都会返回 `geometry` 列表（逐帧记录 `bbox_px`、`bbox_norm`、`expected_px`、`realised_px`、`scale_err`），realised 框和声明尺寸不再死在生成函数的局部作用域里：

```python
out = generate_with_lora(bg_path, spec)      # 或 focus_reposition(...)
for geo in out["geometry"]:
    sample = build_sample_from_geometry(geo, rgb=frame_rgb, ir=ir_rgb)
    result = pipe.validate(sample)
    print(geo["scale_err"], result.s1["scale_err"])   # 构造上必然相等
```

两套 bbox 约定不同：`rgb_bbox` / `ir_bbox` 归一化 `[cx, cy, w, h]`，`gt_bboxes` 像素 `[x1, y1, x2, y2]`。像素对换算宽度时，`build_sample_from_geometry` 用 `x2 - x1 + 1`，`experiments/bcd/adapters.py` 用 `x2 - x1`——这 1 px 差异是故意留的，后者才是产出论文数字那条路径。

---

## 8. 结果

**本仓库公开的是代码，以及论文最终版本的汇总表。** 117 个逐样本张量（`.npz`）、各臂中间产物（`experiments/bcd/out_*`）、37,852 张背景图库、以及微调后的 LoRA 适配器均不随仓库分发；下列每张表都由 `experiments/` 里的脚本在用作者本地数据重跑时复现。

### 8.1 下游检测，五 seed（s0-s4）

`experiments/downstream/eval_v2/multiseed_session_last_s01234_p0final_anti.json`（Anti-UAV 测试集，域内）与 `experiments/downstream/eval_dut/multiseed_session_last_s01234_p0final_dut.json`（DUT Anti-UAV，跨域）。每臂在同样的 2,286 张真实帧上追加 600 张合成样本，YOLOv8n 训练 60 epoch、640 px、取最后一轮。

| 臂 | Anti-UAV AP50 | DUT AP50 |
|:--|:--|:--|
| A0（仅真实） | 0.9060 +/- 0.0077 | 0.2191 +/- 0.0217 |
| A1（CASF 直贴） | 0.9340 | 0.3776 +/- 0.0200 |
| A2（CASF，种子敏感重试） | 0.9393 | 0.3734 |
| A2nf（不重试） | 0.9402 | 0.3628 +/- 0.0253 |
| A2GR（缺口条件重渲） | 0.9394 +/- 0.0048 | 0.3289 +/- 0.0246 |

| 对比 | 域内（pp） | 跨域（pp） | 判决 |
|:--|:--|:--|:--|
| A1 - A0 | +2.80，boot [1.02, 4.96] | +15.85，boot [11.63, 20.23] | 两域提升 |
| A2 - A0 | +3.33 | +15.42 | 两域提升 |
| A2 - A2nf | -0.09 n.s. | +1.06，boot [0.30, 1.81]，t [-2.50, 4.62] | 不显著（H6 未成立） |
| A2 - A1 | +0.53 n.s. | -0.42 n.s. | 打平 |
| A2GR - A2nf | -0.08 n.s. | -3.39，t [-5.02, -1.76] | 跨域退化 |

### 8.2 对照臂（三 seed）与尺寸分档

`eval_*/multiseed_session_last_s012_final_*` 与 `eval_*/multiseed_session_last_s012_p2_*`。

图 3 与图 4 的逐档数字记录在 `eval_dut/strata_bdr_core.md`、`strata_final.md`、`strata_a2gr_s01234.md` 与 `strata_p1.md` 里；最后一份承载 `Atgt - A1` 与 `A1 - A1rand` 两行，每个文件开头都写明生成命令、分档定义和它喂给论文的哪几行。背后的逐样本张量与各臂运行产物不随仓库分发，所以这些表是可溯源的产物，而不是复现配方。

| 臂 | Anti-UAV AP50 | DUT AP50 |
|:--|:--|:--|
| A0dup（双份真实，无合成） | 0.9044 | 0.1892 |
| Atgt（强制 tiny，短边 4-16 px） | 0.9211 | 0.3110 |
| A1rand（随机背景与位置） | 0.9272 | 0.4484 +/- 0.0392 |
| Asd（原生 SD 重绘，无门控） | 0.9400 | 0.3032 +/- 0.0079 |

跨域尺寸分档（`strata_bdr_core.md`、`strata_final.md`、`strata_a2gr_s01234.md`；单位为百分点；tiny < 16 px，small 16-24，medium 24-32，large > 32）：

| 对比 | tiny | small | medium | large |
|:--|--:|--:|--:|--:|
| A1 - A0 | +29.2 | +4.7 | -3.5 | -14.8 |
| A2 - A0 | +30.7 | +6.4 | +0.4 | -16.2 |
| A2GR - A2nf | -13.70 | +9.26 | +13.75 | +11.86 |
| Atgt - A1 | +3.94 | -9.76 | -25.19 | -18.48 |
| A1 - A1rand | +0.1 | +0.57 | -4.15 | -26.5 |

A1 与 A2 的提升几乎全部走 tiny 档；缺口条件臂用小、中、大档换回了 tiny 档的损失；A1rand 跨域反超 A1，因为它把短边采样到 96 px，而规划器上限只有 35 px，DUT 恰恰有 27% 的框大于 32 px。

### 8.3 生成成本

`experiments/bcd/_reports/compare_v4.md`：每臂 240 个目标点，seed 0，p 为对 G0 的双比例 z 检验。

| 臂 | 门 | 重试 | 尝试 | 接受 | 产率 | 每接受样本 GPU-s |
|:--|:--|:--|--:|--:|--:|--:|
| G0 | - | - | 240 | 121 | 0.504 | 37.7 |
| G-R | - | 均匀 + 重分配 | 442 | 165 | 0.373 | 55.8 |
| G-RU | - | 同上 | 449 | 162 | 0.361 | 48.3 |
| G-GR | 是 | 仅种子敏感失败 | 398 | 189 | 0.475 | 46.5 |
| G-GRs | 是 | 自适应 tau | 319 | 170 | 0.533 | 33.0 |
| G-G | 是 | - | 240 | 143 | 0.596 | 29.2 |

只有 G-G 相对 G0 显著（产率 +9.2 pp、成本 -23%，p = 0.0435）。对质量失败重试是无效的：BRISQUE 背景门在渲染前就已判定，63 次重试救回 0 次，所以路由规则是「门在前，只对种子敏感失败重试」。

**证据支持什么、不支持什么。** 这些测量刻画的是**生成过程**——目标是否落在指定的位置与尺度上、缺陷样本是否被拦下、闭环的成本是多少。它们并不构成检测精度的普遍收益。跨域收益是分档特定的，缺口条件臂在 tiny 档退化，预注册假设 H3（A1 >= A1rand）与 H6（A2 跨域优于 A2nf）均未成立，正文照实报告。

---

## 9. 已知限制

- **尺度按声明值检查，物理投影默认关闭。** 生成端按声明距离的解析式（Eq. 3）定尺寸，V7 拿 realised 框和同一个声明值比（`check_alignment` + `expected_px`）。物理投影这条路——机型真实尺寸 + 60° FOV 反推——仍留在文件里但只是可选项（`physical_fallback=True`、`--physical-fallback`），它与 1/d 落位几何差约一个数量级，不能当门禁用。没有输入的维度记为 `SKIP`，绝不当通过。`alignment_tolerance` 默认 0.50 是产出论文通过率的运行时配置，收紧即改变那些数字。
- 论文描述的三路失败缓冲分流与「批次通过率低于 10% 时阈值回退」属于设计约束，代码实现了缓冲本体与分级短路，未实现分流调度与回退。
- V9 使用 COCO 预训练的 YOLOv8x，其类别表不含无人机，因此只作为下游显著性代理，不构成检测精度证据。
- 闭环改变的是采样预算，不是生成器本身。四轮运行里被容量 50 / 30 / 20 把着的参数更新通路从未触达，闭环真正换到的是 §8.3 里的产率与成本差：G-G 在 240 点里完成 143 个，G0 是 121 个，单接受样本成本 29.2 GPU-s 对 37.7 GPU-s。对质量失败做重试没有用，因为给定背景的 BRISQUE 判决在渲染前就已定死。
- 跨域收益是分档特定的。A1 与 A2 把 tiny 档顶高 29.2 和 30.7 pp，但在大于 32 px 的档上分别丢 14.8 和 16.2 pp，所以 DUT 的总体数字不能读成全面提升。
- 缺口条件臂把小、中、大档提升 9.3、13.8、11.9 pp，代价是 tiny 档掉 13.7 pp；重渲块与真实块的外观差距仍然很大（真伪判别 AUC 0.99），这是最可能的原因。

## 10. 引用

```bibtex
@article{li_casf,
  title  = {CASF: A Condition-driven Auditable Synthesis Framework for
            Controllable Low-Slow-Small Aerial Target Dataset Synthesis},
  author = {Li, Qingming and Zhang, Yanxin and Zhu, Zhongpan and He, Bin},
  note   = {Manuscript in preparation; target venue Big Data Research}
}
```

## 11. 许可

**本仓库的源码是 MIT，但整个项目不是 MIT。** 模型权重、模型衍生权重以及一个可选依赖各自另有许可，`LICENSE` 里的 MIT 文本不会覆盖它们中的任何条款。

| 组成 | 许可 | 是否随仓库分发 |
|---|---|---|
| 我们写的源码（`app/`、`generator/`、`validator/`、`loop/`、`training/`、`preprocessing/`、`notebooks/`、`tests/`、`experiments/`） | **MIT** | 是 |
| Stable Diffusion v1.5 底模 | **CreativeML OpenRAIL-M** | 否，自行下载 |
| ControlNet depth / seg | **OpenRAIL** | 否，自行下载 |
| 用本仓库训练的 LoRA 适配器、以及由它合并出的 checkpoint | **CreativeML OpenRAIL-M（继承）** | 否 |
| MiDaS、CLIP | MIT | 否，自行下载 |
| Ultralytics YOLOv8（可选，V9 用） | **AGPL-3.0** | 否，默认不安装 |
| 背景池、无人机原图、评测集图片 | 各自原始来源的条款 | 否 |

### 底模许可如何向下传导

- LoRA 适配器是底模的**衍生作品**。我们的适配器训在 SD 1.5 上，因此它本身、以及由它合并出的任何 checkpoint，都继续受 CreativeML OpenRAIL-M 约束，包括其 Attachment A 的**使用限制**；分发这些权重时必须一并附上该许可与使用限制。
- CreativeML OpenRAIL-M 允许商用，但**附带上述使用限制**，它不是 MIT 式的无条件授权。不得把适配器标为 MIT 或 Apache-2.0，也不得把整个项目说成「完全 MIT」。
- 如果换用**非商用**底模（研究专用、CC-BY-NC 等），则全部衍生权重——包括适配器——同样只能非商用。MIT 只覆盖代码，改变不了权重的许可。
- ControlNet 两个分支也是 OpenRAIL，因此 SD 1.5 + ControlNet 组成的管线继承两者中更严格的一套，而两者同属 OpenRAIL-M 家族。

### AGPL 边界

V9（`validator/v9_detection_validator.py`）与下游评估脚本只在调用方显式传入检测器路径时**惰性导入** `ultralytics`，且该包在 `requirements.txt` 里是注释状态。使用本仓库源码本身不会让你落入 AGPL；但**把 `ultralytics` 一起打包分发**的产品会，且 AGPL 第 13 条把网络服务视为分发。需要规避时传入任何带 `.predict()` 的对象（例如 Apache-2.0 的 DETR/RT-DETR 权重）即可。

完整清单、各库条款与决策表见 `THIRD_PARTY_LICENSES.md`；署名与底模声明见 `NOTICE`。

### 底模引用

> Runway ML / Stability AI，*Stable Diffusion v1.5*，CreativeML OpenRAIL-M。
> Zhang, Rao & Agrawala，*Adding Conditional Control to Text-to-Image Diffusion Models*（ControlNet），对应 depth 与 segmentation 两个分支。

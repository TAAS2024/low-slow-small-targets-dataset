# CDFF — Closed-loop Data Flywheel Framework for LSS Target Dataset Generation

English | [中文](README_CN.md)

A synthetic data generation framework for low-slow-small (LSS) aerial targets, built on a generator and an independent validator wired into a closed feedback loop. Every sample has its target position, scale and bounding box fixed before rendering, and verified afterwards by an independent validator.

> **Naming note.** The framework is documented as **CASF — Condition-driven Auditable Synthesis Framework**. `CDFF` (Closed-loop Data Flywheel Framework) is the internal code name and is kept in directory names, module names and manifest fields so that existing experiment outputs remain interpretable.

Paper: *CASF — Condition-driven Auditable Synthesis Framework for Controllable LSS Aerial Target Dataset Synthesis* (manuscript in preparation; target venue: Big Data Research).

---

## 1. The problem

Low-slow-small targets — small multi-rotors, tethered kites, aerostats, balloons — subtend about 18 pixels at 200 m and about 7 pixels at 500 m for a 0.3 m target. Minimal radar cross-section, weak acoustic emission and faint thermal signature make real data expensive to collect. Generating training data with diffusion models looks like a shortcut, until two obstacles appear.

**Geometry cannot be controlled unattended.** Layout-conditioned models need a hand-prepared condition map per sample; prompt conditioning gives no trustworthy coordinates or scale. The generator does not know where the target should land or how large it should be, so there is no box to record.

**There is no criterion for which samples to keep.** Perceptual metrics (BRISQUE, ImageReward) are computed on the finished composite and remain decoupled from the geometric consistency a detector needs: an image can be photorealistic and still violate perspective or scale.

CDFF treats these as one problem: turn an ordinary background photograph into a sample whose geometry is declared up front and can be checked afterwards.

---

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        GENERATOR                              │
│  M1 parse → M2 retrieve → M3 depth/affordance → M4 markers    │
│  → M5 LoRA + ControlNet repaint → M6 pseudo-IR                │
└───────────────────────────────┬──────────────────────────────┘
                                │ pixel-aligned RGB–IR pair + box
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                        VALIDATOR                              │
│  V1–V5 input and in-generation gates   V6–V9 output review    │
└───────────────────────────────┬──────────────────────────────┘
                                │ structured failure codes
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                      CLOSED LOOP                              │
│  code → component router → FailureBuffer → update → swap      │
└──────────────────────────────────────────────────────────────┘
```

The generator derives spatial conditioning from the background itself. Monocular relative depth assigns insertion depth, a rule-based affordance map supplies the semantic condition, and marker injection writes both into the ControlNet condition maps. The target footprint is fixed analytically from the declared stand-off range rather than read from the depth estimate — precisely because it is analytic, the realised box can be scored against it later.

The validator is decoupled so that no module scores its own output. Nine stages run in order, short-circuiting on success and returning a code naming the stage that failed.

The loop routes failures back to the module that produced them, under three paradigms: Pass→Train, Fail→Fix→Contrast, Rank→Align.

---

## 3. Repository layout

```
.
├── lss_paths.py                    # asset path resolution (single source)
├── app/
│   ├── web_app.py                  # Flask entry point
│   ├── llm_parser.py               # M1 scene description → schema
│   ├── background_searcher.py      # M2 retrieval, four-tier fallback
│   └── condition_generator_v7.py   # M3 priors + per-frame orchestration
├── generator/
│   ├── lora_inpainter_v7.py        # M4/M5 LoRA synthesis + repaint
│   ├── lora_loader.py              # LoRA load / inspect / merge (kohya format)
│   ├── gap_condition.py            # coverage-gap conditioned rendering
│   └── rgb2ir_converter.py         # M6 RGB → pseudo-IR
├── validator/                      # V1–V9
│   ├── v1_json_validator.py
│   ├── v2_transformer_validator.py
│   ├── v2_bg_gate.py               # background gate (ablation arms)
│   ├── v3_controlnet_validator.py
│   ├── v4_lora_validator.py
│   ├── v4_raw_gate.py              # raw-image gate (ablation arms)
│   ├── v5_ir_validator.py
│   ├── v6_quality/                 # perceptual quality + IR signal
│   ├── v7_consistency/             # size / lighting / IR box / cross-modal
│   │   └── test_s7_tristate.py     # regression: PASS/FAIL/SKIP must not blur
│   ├── hdu/                        # hard-example mining: features/utility/selector/critic
│   ├── v8_trajectory_validator.py
│   └── v9_detection_validator.py
├── loop/
│   ├── validator_pipeline.py       # S6→S9 short-circuit chain
│   ├── failure_buffer.py           # buffer and threshold trigger
│   ├── trainable_classifier.py     # paradigm A classifier
│   ├── router.py                   # failure code → repair action
│   ├── retry_policy.py             # Beta posterior per (stage, distance band)
│   ├── param_controller.py         # π re-allocation
│   ├── fine_tuner.py               # incremental adapter fine-tuning
│   ├── weight_swap.py              # adapter hot-swap, file_hash guarded
│   ├── heldout_guard.py            # reward-hacking guard on the held-out set
│   └── ratchet.py                  # θ ratchet + θmax calibration
├── training/                       # target LoRA: recipe + trainer + notes
│   ├── train_lora.py               # diffusers+PEFT trainer, exports kohya keys
│   ├── README.md                   # recipe as recorded in the released adapter
│   └── configs/
│       ├── lora_sd15_drn3.yaml     # config for train_lora.py
│       └── kohya_sd15_drn3.toml    # the sd-scripts recipe (original path)
├── preprocessing/                  # dataset construction, CPU only
│   ├── prepare_background_pool.py  # photos → nine-category pool + JSONL
│   └── prepare_lora_dataset.py     # images → kohya training directory
├── notebooks/
│   ├── 01_quickstart.ipynb         # generated by build_quickstart.py
│   ├── build_quickstart.py
│   └── smoke_run.py                # executes every cell without weights
├── tests/
│   ├── test_lora_loader.py         # key translation + merge numerics
│   ├── test_geometry_lss.py        # box/scale geometry, no weights needed
│   ├── test_reallocate_modes.py    # π re-allocation
│   ├── test_closed_loop_parts.py   # router / retry / swap / ratchet
│   └── test_a4_gate_retry.py       # gate + retry interaction
├── experiments/                    # reproduction scripts and summaries
│   ├── bcd/                        # closed loop, ablations, fusion sweeps
│   ├── downstream/                 # detector training and per-arm evaluation
│   ├── chapter4_evaluator/         # standalone analysis of generated pairs
│   ├── llm_eval/                   # LLM parser vs template parser
│   ├── step_sweep/                 # repaint-quality sweep (D1–D8)
│   ├── dataset_v9/                 # dataset build record, 200 groups × 10 frames
│   └── dataset_v10/                # closed-loop dataset v10
├── THIRD_PARTY_LICENSES.md         # every third-party licence and its effect
└── NOTICE                          # attribution, incl. the base-model licence
```

---

## 4. Paper ↔ code

| Paper module | File | Entry point |
|---|---|---|
| M1 scene parsing | `app/llm_parser.py` | `parse_to_dual_json()` |
| M2 background retrieval | `app/background_searcher.py` | `search_background()` |
| M3 depth / affordance | `app/condition_generator_v7.py` | `extract_depth_matched()` / `heuristic_segment()` |
| M4 marker injection + LoRA | `generator/lora_inpainter_v7.py` | `LoraInpainterV7._generate()` |
| M5 ControlNet repaint | `generator/lora_inpainter_v7.py` | `LoraInpainterV7.inpaint()` |
| M6 RGB → pseudo-IR | `generator/rgb2ir_converter.py` | `rgb_to_whitehot()` |
| target adapter (training) | `training/train_lora.py` | `python training/train_lora.py --config training/configs/lora_sd15_drn3.yaml` |
| adapter merge | `generator/lora_loader.py` | `merge_lora_into_unet()` |
| dataset construction | `preprocessing/*.py` | see `preprocessing/README.md` |

| Stage | File | Checks | Failure code |
|---|---|---|---|
| V1 JSON structure | `validator/v1_json_validator.py` | 6 | `A1_*` |
| V2 Transformer | `validator/v2_transformer_validator.py` | 6 | `A2_*` |
| V3 ControlNet condition | `validator/v3_controlnet_validator.py` | 4 | `A3_*` |
| V4 LoRA sampling | `validator/v4_lora_validator.py` | 3 | `A4_*` |
| V5 infrared channel | `validator/v5_ir_validator.py` | 3 | `A5_*` |
| V6 perceptual quality | `validator/v6_quality/quality_validator.py` | 3 | `S6_*` |
| V7 consistency | `validator/v7_consistency/consistency_validator.py` | 4 | `S7_*` |
| V8 trajectory physics | `validator/v8_trajectory_validator.py` | 4 | `S8_*` |
| V9 detection | `validator/v9_detection_validator.py` | 3 | `S9_*` |

Loop components: `failure_buffer.py` (accumulation and threshold), `validator_pipeline.py` (short-circuit chain), `trainable_classifier.py` (paradigm A).

| Loop stage | File | Role |
|---|---|---|
| failure routing | `loop/router.py` | maps a failure code to a repair action |
| retry policy | `loop/retry_policy.py` | Beta posterior per (stage, distance band) |
| parameter control | `loop/param_controller.py` | π re-allocation over generation parameters |
| incremental tuning | `loop/fine_tuner.py` | fine-tunes the target adapter on the accepted batch |
| adapter hot-swap | `loop/weight_swap.py` | swaps the active adapter, guarded by `file_hash` |
| held-out guard | `loop/heldout_guard.py` | rejects cycles that overfit a proxy metric on the held-out set |
| θ ratchet | `loop/ratchet.py` | monotone threshold schedule and θmax calibration |
| gap conditioning | `generator/gap_condition.py` | renders against an explicit coverage-gap condition |
| hard-case mining | `validator/hdu/` | hard-example mining: features, utility, selector, critic |
| ablation gates | `validator/v2_bg_gate.py`, `validator/v4_raw_gate.py` | background gate / raw-image gate used by the ablation arms |

V7 reports each dimension in one of three states — `PASS`, `FAIL`, `SKIP` — and the last one is not a pass: a dimension with no usable input is recorded as `SKIP` and excluded from the verdict, and a sample with no evaluated dimension at all is `SKIP` rather than accepted. `python validator/v7_consistency/test_s7_tristate.py` checks this without any model weights.

---

## 5. Installation

```bash
git clone https://github.com/TAAS2024/low-slow-small-targets-dataset.git
cd low-slow-small-targets-dataset
pip install -r requirements.txt          # PyTorch: use the +cu124 wheel for GPU
```

CPU-only is enough for the validators, the auditors, the preprocessing scripts and
`tests/`. Generation needs a GPU: the per-pair timing reported in the paper was
measured on a single 8 GB card. `ultralytics` is **not** installed by default —
V9 is optional and its licence is AGPL-3.0 (see §11).

---

## 6. Models and assets

Weights and images are not distributed with this repository. All paths resolve through `lss_paths.py`; point `LSS_PROJECT_ROOT` at the directory holding them.

| Asset | Default path | How to obtain | Licence |
|---|---|---|---|
| SD 1.5 base | `0-model/stable-diffusion-v1-5` | `hf download sd-legacy/stable-diffusion-v1-5 --local-dir <path>` | CreativeML OpenRAIL-M |
| ControlNet depth | `0-model/sd-controlnet-depth` | `hf download lllyasviel/sd-controlnet-depth --local-dir <path>` | OpenRAIL |
| ControlNet seg | `0-model/sd-controlnet-seg` | `hf download lllyasviel/sd-controlnet-seg --local-dir <path>` | OpenRAIL |
| MiDaS weights | HF cache | `hf download lllyasviel/Annotators --include "dpt_hybrid-midas-501f0c75.pt"` | MIT (MiDaS) |
| CLIP ViT-B/32 | HF cache | `hf download openai/clip-vit-base-patch32` | MIT |
| YOLOv8x (V9 only) | `0-model/yolov8x.pt` | `python -c "from ultralytics import YOLO; YOLO('yolov8x.pt')"` | **AGPL-3.0** |
| Target LoRA | `2-Lora training/best_models/*.safetensors` | train it — `training/README.md` | inherits OpenRAIL-M |

The first three must be diffusers directory snapshots, since the code calls `from_pretrained` on them; a single `.safetensors` file will not work. MiDaS and CLIP are loaded by repository id, so they have to land in the HuggingFace cache — pointing at a local directory is ignored. Set `HF_ENDPOINT=https://hf-mirror.com` where applicable.

**Background pool.** The paper uses 37,852 photographs across nine categories (`airfield` / `coastal` / `desert` / `forest` / `industrial` / `mountain` / `pure_sky` / `rural` / `urban`), none of which ship here. To supply your own, run `preprocessing/prepare_background_pool.py` — it writes one directory per category with 16:9 photographs and the `_metadata.jsonl` the retriever reads for its four-tier fallback. There is no minimum count; a few dozen images exercise the pipeline. See `preprocessing/README.md`.

**Target LoRA.** Deliberately not bundled: the paper's claim is that any target LoRA can be substituted, so this is an extension point rather than a fixed asset. Provide a kohya-format adapter on the SD 1.5 architecture (`lora_unet_*` keys) and edit `lss_paths.LORA_PATH`; `generator/lora_loader.py` merges the UNet branch only, and `python generator/lora_loader.py <adapter>` tells you what an adapter contains before you run the pipeline. To train one, see `training/README.md`.


---

## 7. Usage

```bash
# verify assets resolve
python lss_paths.py

# web interface
cd app && cp .env.example .env   # add your API key
python web_app.py                # → http://127.0.0.1:5000

# individual validators
python validator/v6_quality/quality_validator.py IMG.png --ir IR.png
python validator/v7_consistency/consistency_validator.py IMG.png --ir IR.png --gt gt.json
python validator/v7_consistency/consistency_validator.py IMG.png --expected-px 60 --gt gt.json
python validator/v7_consistency/consistency_validator.py IMG.png --gt gt.json --physical-fallback
python validator/v8_trajectory_validator.py traj.json
python validator/v9_detection_validator.py IMG.png --gt bboxes.json --model yolov8x.pt

# The per-sample table audit (audit_tables_v20.py) needs the 117 per-sample tensors, which are not
# redistributed; see experiments/bcd/_reports/README.md for how it runs on the authors' machine.

# LoRA: inspect an adapter, then train one
python generator/lora_loader.py path/to/adapter.safetensors
python generator/lora_loader.py path/to/adapter.safetensors --json
python training/train_lora.py --print-config                 # resolve the YAML, no GPU
python training/train_lora.py --config training/configs/lora_sd15_drn3.yaml \
    --set data.image_dir="$LSS_PROJECT_ROOT/0-database/kohya_dataset/10_drn3_uav"

# data preparation (CPU only)
python preprocessing/prepare_background_pool.py --src ~/photos --labels labels.jsonl
python preprocessing/prepare_lora_dataset.py --src ~/drones \
    --out "$LSS_PROJECT_ROOT/0-database/kohya_dataset" --class-name drn3_uav

# self-checks that need no weights
python tests/test_lora_loader.py
python validator/v7_consistency/test_s7_tristate.py
python notebooks/smoke_run.py                                 # executes every notebook cell
```

`loop/validator_pipeline.py` is a library, not a script:

```python
from loop.validator_pipeline import ValidatorPipeline, build_sample_from_geometry

pipe = ValidatorPipeline(s0, s1, s2, s3)
result = pipe.validate({
    "id": "s001",
    "rgb": rgb_ndarray, "ir": ir_ndarray,
    "rgb_bbox": [cx, cy, w, h],      # normalised
    "ir_bbox":  [cx, cy, w, h],      # normalised
    "expected_px": 60,               # declared target width → enables E_scale
    "gt_bboxes": [[x1, y1, x2, y2]], # pixels
})
```

`build_sample_from_geometry()` closes the loop from the generator side: both entry
points of `app/condition_generator_v7.py` return a `geometry` list (one record per
frame, carrying `bbox_px`, `bbox_norm`, `expected_px`, `realised_px`, `scale_err`),
so the realised box and the declared footprint reach the validator instead of dying
in the generator's local scope:

```python
out = generate_with_lora(bg_path, spec)      # or focus_reposition(...)
for geo in out["geometry"]:
    sample = build_sample_from_geometry(geo, rgb=frame_rgb, ir=ir_rgb)
    result = pipe.validate(sample)
    print(geo["scale_err"], result.s1["scale_err"])   # identical by construction
```

Two box conventions coexist: `rgb_bbox` and `ir_bbox` are normalised `[cx, cy, w, h]`, while `gt_bboxes` are pixel `[x1, y1, x2, y2]`. Width from a pixel pair is `x2 - x1 + 1` in `build_sample_from_geometry` and `x2 - x1` in `experiments/bcd/adapters.py` — a 1 px difference kept deliberately, because the latter is the path that produced the reported figures.

---

## 8. Results

**What is published here is the code plus the summary tables of the final paper version.** The 117 per-sample tensors (`.npz`), the per-arm intermediate runs (`experiments/bcd/out_*`), the 37,852-image background pool and the fine-tuned LoRA adapter are not redistributed; every table below is regenerated by the scripts in `experiments/` from data that stays on the authors' machine.

### 8.1 Downstream detection, five seeds (s0-s4)

`experiments/downstream/eval_v2/multiseed_session_last_s01234_p0final_anti.json` (Anti-UAV test, in-domain) and `experiments/downstream/eval_dut/multiseed_session_last_s01234_p0final_dut.json` (DUT Anti-UAV, cross-domain). Each arm adds 600 synthetic samples to the same 2,286 real frames and trains YOLOv8n for 60 epochs at 640 px, taking the last checkpoint.

| Arm | Anti-UAV AP50 | DUT AP50 |
|:--|:--|:--|
| A0 (real only) | 0.9060 +/- 0.0077 | 0.2191 +/- 0.0217 |
| A1 (CASF copy-paste) | 0.9340 | 0.3776 +/- 0.0200 |
| A2 (CASF, seed-sensitive retry) | 0.9393 | 0.3734 |
| A2nf (no retry) | 0.9402 | 0.3628 +/- 0.0253 |
| A2GR (coverage-gap re-render) | 0.9394 +/- 0.0048 | 0.3289 +/- 0.0246 |

| Contrast | In-domain (pp) | Cross-domain (pp) | Verdict |
|:--|:--|:--|:--|
| A1 - A0 | +2.80, boot [1.02, 4.96] | +15.85, boot [11.63, 20.23] | improves both |
| A2 - A0 | +3.33 | +15.42 | improves both |
| A2 - A2nf | -0.09 n.s. | +1.06, boot [0.30, 1.81], t [-2.50, 4.62] | n.s. (H6 not supported) |
| A2 - A1 | +0.53 n.s. | -0.42 n.s. | tie |
| A2GR - A2nf | -0.08 n.s. | -3.39, t [-5.02, -1.76] | degrades cross-domain |

### 8.2 Controls (three seeds) and size strata

`eval_*/multiseed_session_last_s012_final_*` and `eval_*/multiseed_session_last_s012_p2_*`.

The per-bin numbers behind Fig. 3 and Fig. 4 live in `eval_dut/strata_bdr_core.md`, `strata_final.md`, `strata_a2gr_s01234.md` and `strata_p1.md`; the last one carries the `Atgt - A1` and `A1 - A1rand` rows, and each file opens with the command, the bin definition and the paper rows it feeds. The per-sample tensors and per-arm runs behind them are not redistributed, so these tables are the traceable artefact rather than a reproduction recipe.

| Arm | Anti-UAV AP50 | DUT AP50 |
|:--|:--|:--|
| A0dup (2x real, no synthetic) | 0.9044 | 0.1892 |
| Atgt (tiny-forced, short side 4-16 px) | 0.9211 | 0.3110 |
| A1rand (random background and position) | 0.9272 | 0.4484 +/- 0.0392 |
| Asd (vanilla SD inpaint, no gate) | 0.9400 | 0.3032 +/- 0.0079 |

Cross-domain size strata (`strata_bdr_core.md`, `strata_final.md`, `strata_a2gr_s01234.md`; percentage points; tiny < 16 px, small 16-24, medium 24-32, large > 32):

| Contrast | tiny | small | medium | large |
|:--|--:|--:|--:|--:|
| A1 - A0 | +29.2 | +4.7 | -3.5 | -14.8 |
| A2 - A0 | +30.7 | +6.4 | +0.4 | -16.2 |
| A2GR - A2nf | -13.70 | +9.26 | +13.75 | +11.86 |
| Atgt - A1 | +3.94 | -9.76 | -25.19 | -18.48 |
| A1 - A1rand | +0.1 | +0.57 | -4.15 | -26.5 |

A1 and A2 transfer almost entirely through the tiny band; the coverage-gap arm recovers small, medium and large at the price of tiny; A1rand beats A1 cross-domain because it samples short sides up to 96 px while the planner caps them at 35 px, and DUT has 27% of its boxes above 32 px.

### 8.3 Generation cost

`experiments/bcd/_reports/compare_v4.md`: 240 target points per arm, seed 0, p is a two-proportion z-test against G0.

| Arm | Gate | Retry | Attempts | Accepted | Yield | GPU-s per accepted |
|:--|:--|:--|--:|--:|--:|--:|
| G0 | - | - | 240 | 121 | 0.504 | 37.7 |
| G-R | - | uniform + re-allocation | 442 | 165 | 0.373 | 55.8 |
| G-RU | - | same | 449 | 162 | 0.361 | 48.3 |
| G-GR | yes | seed-sensitive only | 398 | 189 | 0.475 | 46.5 |
| G-GRs | yes | adaptive tau | 319 | 170 | 0.533 | 33.0 |
| G-G | yes | - | 240 | 143 | 0.596 | 29.2 |

Only G-G clears G0 significantly (+9.2 pp yield, -23% cost, p = 0.0435). Retrying quality failures is worthless: the BRISQUE background gate is decided before rendering and recovers 0 of 63, so the routing rule is gate first and retry only seed-sensitive failures.

**What the evidence does and does not support.** These measurements characterise the generation process: whether the target lands at the requested position and scale, whether defective samples are caught, and what the loop costs. They do not establish a general gain in detection accuracy. The cross-domain gain is size-specific, the coverage-gap arm degrades the tiny band, and the pre-registered hypotheses H3 (A1 >= A1rand) and H6 (A2 > A2nf cross-domain) are not supported and are reported as such.

---

## 9. Known limitations

- **Scale is checked against the declared value, and the physical projection is off by default.** The generator fixes the footprint analytically from the declared range (Eq. 3), and V7 compares the realised box against that same declared value (`check_alignment`, `expected_px`). The alternative physical projection — real airframe dimensions and a 60° FOV — is still in the file as an opt-in only (`physical_fallback=True`, `--physical-fallback`); it differs from the 1/d placement geometry by roughly an order of magnitude, so it is not usable as a gate. A dimension with no input is recorded as `SKIP`, never as a pass. The `alignment_tolerance` default of 0.50 is the runtime configuration that produced the reported acceptance figures; tightening it changes those numbers.
- The three-way failure-buffer routing and the "threshold rollback when batch acceptance drops below 10%" rule are design constraints. The buffer itself and stage-wise short-circuiting are implemented; the routing scheduler and rollback are not.
- V9 uses a COCO-pretrained YOLOv8x, whose class list contains no aerial target. It serves as a downstream saliency proxy, not as evidence of detection accuracy.
- The closed loop adapts the sampling budget, not the generator. Within the four-cycle runs the parameter-update paths, gated by buffer capacities of 50, 30 and 20, were never reached, so what the loop buys is the yield and cost gap in §8.3: G-G completes 143 of 240 points against 121 for G0, at 29.2 rather than 37.7 GPU-s per accepted sample. Retrying quality failures does not help, because the BRISQUE verdict for a given background is decided before rendering.
- The cross-domain gain is size-specific. A1 and A2 move the tiny band by +29.2 and +30.7 pp but lose 14.8 and 16.2 pp above 32 px, so the aggregate DUT number is not a uniform improvement.
- The coverage-gap arm improves small, medium and large by 9.3, 13.8 and 11.9 pp at a cost of 13.7 pp on tiny, and the appearance gap between re-rendered and real patches stays large (real-versus-synthetic AUC 0.99), which is the likely cause.

## 10. Citation

```bibtex
@article{li_casf,
  title  = {CASF: A Condition-driven Auditable Synthesis Framework for
            Controllable Low-Slow-Small Aerial Target Dataset Synthesis},
  author = {Li, Qingming and Zhang, Yanxin and Zhu, Zhongpan and He, Bin},
  note   = {Manuscript in preparation; target venue Big Data Research}
}
```

## 11. License

**The source code in this repository is MIT. The project as a whole is not.**
Model weights, model derivatives and one optional dependency carry other
licences, and no part of those terms is overridden by the MIT text in `LICENSE`.

| Component | Licence | Redistributed here? |
|---|---|---|
| our source code (`app/`, `generator/`, `validator/`, `loop/`, `training/`, `preprocessing/`, `notebooks/`, `tests/`, `experiments/`) | **MIT** | yes |
| Stable Diffusion v1.5 base model | **CreativeML OpenRAIL-M** | no — downloaded |
| ControlNet depth / seg | **OpenRAIL** | no — downloaded |
| any LoRA adapter trained here, and any checkpoint merged from it | **CreativeML OpenRAIL-M (inherited)** | no |
| MiDaS, CLIP | MIT | no — downloaded |
| Ultralytics YOLOv8 (optional, V9) | **AGPL-3.0** | no — not installed by default |
| background pool, drone source images, benchmark images | original sources' terms | no |

### Inheriting the base model's licence

- A LoRA adapter is a **derivative** of the base model. Ours is trained on SD 1.5,
  so the adapter — and any checkpoint merged with it — stays under CreativeML
  OpenRAIL-M, including its Attachment A use-based restrictions. Ship that
  licence and those restrictions with the weights.
- CreativeML OpenRAIL-M permits commercial use *subject to those restrictions*; it
  is not a public-domain or MIT-style grant. Do not describe the adapter as MIT
  or Apache-2.0, and do not describe the project as "fully MIT".
- If you substitute a **non-commercial** backbone (research-only, CC-BY-NC, …),
  then every derived weight — adapter included — is likewise non-commercial. The
  MIT code licence cannot change a weight's licence.
- The ControlNet branches are OpenRAIL as well, so a pipeline combining SD 1.5 +
  ControlNet inherits the stricter of the two, and both are OpenRAIL-M-family.

### The AGPL boundary

V9 (`validator/v9_detection_validator.py`) and the downstream evaluator import
`ultralytics` lazily, only when a detector path is supplied, and the package is
commented out of `requirements.txt`. Using this repository's source does not
by itself put you under AGPL — but a *distributed product* that bundles
`ultralytics` does, and AGPL §13 counts network use as distribution. Pass any
object with a `.predict()` method, e.g. an Apache-2.0 DETR/RT-DETR checkpoint, to
stay clear of it.

Full inventory, per-library terms and a decision table: `THIRD_PARTY_LICENSES.md`.
Attribution and the base-model statement: `NOTICE`.

### Citation of the base model

> Runway ML / Stability AI, *Stable Diffusion v1.5*, CreativeML OpenRAIL-M.
> Zhang, Rao & Agrawala, *Adding Conditional Control to Text-to-Image Diffusion
> Models* (ControlNet), for the depth and segmentation branches.


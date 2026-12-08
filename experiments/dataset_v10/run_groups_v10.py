#!/usr/bin/env python3
"""低慢小 RGB-IR 检查集 v10（新一轮架构升级后）。

与 dataset_v9/run_groups.py 的组/帧格式完全一致（groups/gXXXX/frames/fNN_*.png + meta.json），
新增：
  · V4 原图闸门（RawGate）注入第 1 帧的 LoRA 生成：碎片/非无人机原图有界重抽（--no-rawgate 关闭）
  · 每个距离档用 param_state.json 里闭环学到的重绘强度（--param-state；缺省 0.65 = V23）
  · 适配器可换：环境变量 LSS_LORA_PATH 或 --adapter（闭环续训后通过守门的版本）
  · 每帧过一遍 V 管线（θ0 判定），失败码写进 meta；每组一张 10 帧拼图 contact.jpg
  · 全集 index.html 方便肉眼检查

用法：
  python3 run_groups_v10.py --groups 10 --frames 10 --seed 2026 --out dataset_check_v10
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
V9 = HERE.parent / "dataset_v9"
BCD = HERE.parent / "bcd"
for p in (str(V9), str(BCD)):
    if p not in sys.path:
        sys.path.insert(0, p)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=10)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(HERE / "dataset_check_v10"))
    ap.add_argument("--adapter", default=None, help="覆盖 LoRA（默认 lss_paths.LORA_PATH）")
    ap.add_argument("--param-state", default=None, help="闭环 param_state.json")
    ap.add_argument("--no-rawgate", action="store_true")
    return ap.parse_args()


A = parse()
if A.adapter:                     # 必须在 import lss_paths / inpainter 之前
    os.environ["LSS_LORA_PATH"] = str(Path(A.adapter).resolve())

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import run_groups as V9G  # noqa: E402
import loop_driver as LD  # noqa: E402
from harness import load_engine, POOL  # noqa: E402
from adapters import to_validator_sample  # noqa: E402
import lss_paths  # noqa: E402
from loop.weight_swap import file_hash  # noqa: E402

STRENGTH_DEFAULT = 0.65


def strength_for(dist: float, ps: dict | None) -> float:
    if not ps:
        return STRENGTH_DEFAULT
    from loop.param_controller import STRENGTH_LADDER
    table = {float(k): STRENGTH_LADDER[int(i)] for k, i in (ps.get("strength_idx") or {}).items()}
    if not table:
        return STRENGTH_DEFAULT
    near = min(table, key=lambda d: abs(d - dist))
    return min(STRENGTH_DEFAULT, table[near])


def gen_group(engine, gi, item, out_root, n_frames, rng, ps):
    sid = 910000 + gi
    gdir = out_root / "groups" / f"g{gi:04d}"
    (gdir / "frames").mkdir(parents=True, exist_ok=True)
    pts = V9G.walk_points(item["walk"], rng, n_frames, item["norm_u"], item["norm_v"],
                          float(item["distance"]))
    scene_spec = {"time_of_day": item["time_of_day"], "weather": item["weather"],
                  "scene_type": item["scene"], "drone_type": "Pocket_UAV",
                  "trajectory": [{"t": 0, "action": item["walk"], "distance": pts[0][2],
                                  "norm_u": pts[0][0], "norm_v": pts[0][1]}]}
    s0 = strength_for(pts[0][2], ps)

    engine.override_gen_seed = item["gen_seed"]
    engine.override_blend_seed = item["gen_seed"] + 100_000
    t0 = time.time()
    engine.cg.generate_with_lora(item["background"], scene_spec, session_id=sid,
                                 gen_steps=20, blend_steps=15, blend_strength=s0,
                                 cnet_scales=(0.85, 0.85), use_lora=True, skip_cnet=False)
    base_sec = time.time() - t0
    cap0 = dict(engine.captured)
    for kind in V9G.BG_KINDS:
        src = V9G.SRC_DIR / f"session_{sid}_{kind}.png"
        if src.exists():
            (gdir / f"{kind}.png").write_bytes(src.read_bytes())
    for kind in ("drone_raw",):
        src = V9G.SRC_DIR / f"session_{sid}_{kind}_0.png"
        if src.exists():
            (gdir / "frames" / "f00_raw.png").write_bytes(src.read_bytes())
    rgba_src = V9G.SRC_DIR / f"session_{sid}_drone_rgba_0.png"
    if not rgba_src.exists():
        raise RuntimeError("基线帧未产出 drone_rgba")

    frames = [{"frame": 0, "path": "full_pipeline", "nu": pts[0][0], "nv": pts[0][1],
               "distance": pts[0][2], "blend_strength": s0,
               "target_px_expected": int(np.clip(3600.0 / pts[0][2], 12, 96)),
               "gen_seed": cap0.get("gen_seed_used", cap0.get("gen_seed")),
               "raw_gate_log": cap0.get("raw_gate_log"),
               "actual_px": cap0.get("actual_px"),
               "bbox": V9G.bbox_from_mask(cap0.get("drone_mask")), "sec": round(base_sec, 2),
               "files": V9G.copy_frame(sid, 0, gdir)}]

    store: dict = {}
    if getattr(engine.inp, "_v10_capture", None) is None:
        V9G.install_reposition_capture(engine.inp, store)
        engine.inp._v10_capture = store
    store = engine.inp._v10_capture
    for k in range(1, n_frames):
        u, v, d = pts[k]
        sk = strength_for(d, ps)
        t0 = time.time()
        engine.cg.focus_reposition(item["background"], str(rgba_src), scene_spec,
                                   drone_pos_x=u * 100.0, drone_pos_y=v * 100.0,
                                   drone_scale=V9G.scale_from_distance(d), session_id=sid,
                                   frame_index=k, blend_steps=15, blend_strength=sk,
                                   cnet_scales=(0.85, 0.85), use_lora=True, skip_cnet=False)
        frames.append({"frame": k, "path": "focus_frrm", "nu": u, "nv": v, "distance": d,
                       "blend_strength": sk,
                       "target_px_expected": int(np.clip(3600.0 / d, 12, 96)),
                       "actual_px": store.get("actual_px"),
                       "bbox": V9G.bbox_from_mask(store.get("drone_mask")),
                       "sec": round(time.time() - t0, 2), "files": V9G.copy_frame(sid, k, gdir)})
    return gdir, frames, base_sec


def validate_frames(pipe, gdir, frames):
    for f in frames:
        if not f.get("bbox") or "final_rgb" not in f["files"]:
            f.update(passed=False, failure_code="NO_BBOX", stage="V1")
            continue
        e = {"sample_id": f"{gdir.name}_f{f['frame']:02d}", "rgb": f["files"]["final_rgb"],
             "ir": f["files"].get("ir"), "bbox": f["bbox"], "target_px": f["target_px_expected"],
             "distance": f["distance"]}
        r = pipe.validate(to_validator_sample(e, gdir))
        f["passed"] = bool(r.passed)
        f["failure_code"] = r.failure_code
        f["stage"] = LD.stage_of(r.failure_code)
        rgb = np.array(Image.open(gdir / e["rgb"]).convert("RGB"))
        f["brisque"] = round(float(LD.brisque_score(rgb)), 2)


def contact_sheet(gdir, frames, dst):
    tiles = []
    for f in frames:
        p = gdir / f["files"].get("final_rgb", "")
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        dr = ImageDraw.Draw(im)
        if f.get("bbox"):
            x1, y1, x2, y2 = f["bbox"]
            col = (0, 255, 0) if f.get("passed") else (255, 40, 40)
            dr.rectangle([x1 - 4, y1 - 4, x2 + 4, y2 + 4], outline=col, width=3)
            # 放大插图
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            s = max(x2 - x1, y2 - y1, 24) * 1.6
            crop = im.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s))).resize((200, 200), Image.NEAREST)
            im.paste(crop, (im.width - 204, 4))
            dr.rectangle([im.width - 205, 3, im.width - 3, 205], outline=col, width=2)
        lab = f"f{f['frame']:02d} d={f['distance']:.0f} s={f['blend_strength']} {f.get('stage','?')}"
        dr.rectangle([0, 0, 9 * len(lab), 22], fill=(0, 0, 0))
        dr.text((4, 4), lab, fill=(255, 255, 255))
        tiles.append(im.resize((im.width // 2, im.height // 2)))
    if not tiles:
        return
    w, h = tiles[0].size
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    sheet.save(dst, quality=88)


def write_index(out_root, metas):
    rows = []
    for m in metas:
        if not m:
            continue
        rows.append(f"<h3>{m['group_id']} · {m['scene']}/{m['time_of_day']}/{m['weather']} · walk={m['walk']} "
                    f"· V通过 {m['v_pass']}/{m['n_frames']} · raw_gate 重抽 {m['raw_gate_retries']}</h3>"
                    f"<img src='groups/{m['group_id']}/contact.jpg' style='max-width:100%'>"
                    + (f"<br><img src='groups/{m['group_id']}/frames/f00_raw.png' height=160> LoRA 原图"
                       if (out_root / 'groups' / m['group_id'] / 'frames' / 'f00_raw.png').exists() else ""))
    (out_root / "index.html").write_text(
        "<meta charset=utf-8><body style='background:#222;color:#ddd;font-family:sans-serif'>"
        "<h2>检查集 v10（绿框=V 通过，红框=未通过；右上角为目标放大）</h2>" + "\n".join(rows),
        encoding="utf-8")


def main():
    out_root = Path(A.out)
    out_root.mkdir(parents=True, exist_ok=True)
    ps = json.loads(Path(A.param_state).read_text()) if A.param_state else None
    items = V9G.plan_groups(A.groups, A.seed, A.frames)
    print(f"[v10] {A.groups}×{A.frames} → {out_root}  adapter={lss_paths.LORA_PATH}", flush=True)

    engine = load_engine()
    if not A.no_rawgate:
        sys.path.insert(0, str(lss_paths.PROJECT_ROOT / "0-workspace" / "validator"))
        from v4_raw_gate import RawGate
        engine.inp.raw_gate = RawGate.from_pretrained()
        engine.inp.raw_gate_tries = 4
    pipe = LD.build_pipeline()
    rng = random.Random(A.seed + 7)
    metas, t_all = [], time.time()
    adapter_hash = file_hash(lss_paths.LORA_PATH)
    for i, it in enumerate(items):
        t0 = time.time()
        try:
            gdir, frames, base_sec = gen_group(engine, i, it, out_root, A.frames, rng, ps)
            validate_frames(pipe, gdir, frames)
            contact_sheet(gdir, frames, gdir / "contact.jpg")
            rg = frames[0].get("raw_gate_log") or []
            m = {"group_id": f"g{i:04d}", "scene": it["scene"], "time_of_day": it["time_of_day"],
                 "weather": it["weather"], "walk": it["walk"],
                 "background": str(Path(it["background"]).relative_to(POOL)),
                 "adapter": str(lss_paths.LORA_PATH), "adapter_hash": adapter_hash,
                 "raw_gate": not A.no_rawgate, "raw_gate_retries": max(0, len(rg) - 1),
                 "param_state": A.param_state, "identity_seed": it["gen_seed"],
                 "n_frames": len(frames), "v_pass": sum(f["passed"] for f in frames),
                 "stage_hist": dict(Counter(f["stage"] for f in frames)),
                 "baseline_sec": round(base_sec, 2), "frames": frames}
            (gdir / "meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str))
            metas.append(m)
            print(f"[g{i:04d}] {it['scene']}/{it['walk']} V {m['v_pass']}/{len(frames)} "
                  f"rawgate_retry={m['raw_gate_retries']} {time.time()-t0:.0f}s", flush=True)
        except Exception:
            metas.append(None)
            print(f"[g{i:04d}] FAILED\n{traceback.format_exc()}", flush=True)
    ok = [m for m in metas if m]
    summ = {"n_groups": len(ok), "n_frames": sum(m["n_frames"] for m in ok),
            "v_pass": sum(m["v_pass"] for m in ok),
            "stage_hist": dict(sum((Counter(m["stage_hist"]) for m in ok), Counter())),
            "raw_gate_retries": sum(m["raw_gate_retries"] for m in ok),
            "adapter": str(lss_paths.LORA_PATH), "adapter_hash": adapter_hash,
            "param_state": A.param_state, "total_h": round((time.time() - t_all) / 3600, 2)}
    (out_root / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    write_index(out_root, metas)
    print(f"[v10] done {summ}", flush=True)


if __name__ == "__main__":
    main()

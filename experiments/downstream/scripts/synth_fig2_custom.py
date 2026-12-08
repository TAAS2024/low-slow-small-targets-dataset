#!/usr/bin/env python3
"""synth_fig2_custom.py — 用指定背景图生成 Fig. 2 示例样本（与 synth_pool.py 同一管线 + 同一 V θ0）
=====================================================================================
2026-12-07 新增。原因：curated_backgrounds 里没有「非明亮光 + 有天气」的 forest 背景，
Fig. 2(a) 旧样本 d0094 (forest/fog/night) 画面与标签不符。Tiger 提供了一张
forest / rain / morning 背景，这里用它按 synth_pool.py 的同一流程生成：
  harness.generate_batch → to_validator_sample → pipe.validate(θ0)
输出写到 data/syn/pool_fig2/（独立 manifest，不混入下游实验用的 pool）。

用法
  python synth_fig2_custom.py --bg "<png>" --scene forest --weather rain --tod morning \
      --distance 75 --nu 0.70 --nv 0.22 --seeds 3 --tag a
"""
from __future__ import annotations

import argparse, json, os, shutil, sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path("/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构")
WS = ROOT / "0-workspace"
BCD = WS / "experiments" / "bcd"
DOWN = WS / "experiments" / "downstream"
sys.path.insert(0, str(BCD)); sys.path.insert(0, str(WS))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--weather", required=True)
    ap.add_argument("--tod", required=True)
    ap.add_argument("--distance", type=float, default=75)
    ap.add_argument("--positions", default="0.70,0.22")   # "nu,nv;nu,nv;..."
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--gen-seed", type=int, default=None)   # 锁定外观（复现某一样本，只改位置）
    ap.add_argument("--keep", action="store_true")          # 保留 manifest 中已有样本
    ap.add_argument("--out", default=str(DOWN / "data" / "syn" / "pool_fig2"))
    a = ap.parse_args()

    import numpy as np
    from PIL import Image
    import harness, loop_driver as LD
    from adapters import to_validator_sample

    out = Path(a.out); raw = out / "_raw"
    for d in (out / "images", out / "labels", raw):
        d.mkdir(parents=True, exist_ok=True)
    man_p = out / "manifest.json"
    idx = {r["sample_id"]: r for r in json.loads(man_p.read_text())["samples"]} if man_p.exists() else {}

    engine = harness.load_engine()
    if a.gen_seed is not None:
        engine.override_gen_seed = a.gen_seed   # blend_seed 自动 = gen_seed + 100000，与原样本一致
    pipe = LD.build_pipeline(); theta0 = pipe.get_thresholds(); rgbq = pipe.s0.rgb

    items = []
    for pi, pos in enumerate(a.positions.split(";")):
        nu, nv = [float(x) for x in pos.split(",")]
        for k in range(a.seeds):
            items.append({"sample_id": f"f2{a.tag}_{pi}{k}", "scene": a.scene, "background": a.bg,
                          "time_of_day": a.tod, "weather": a.weather, "distance": a.distance,
                          "action": "hover", "norm_u": nu, "norm_v": nv,
                          "trajectory": [{"t": 0, "action": "hover", "distance": a.distance,
                                          "norm_u": nu, "norm_v": nv}]})

    ents = harness.generate_batch(engine, items, raw, flush_every=len(items), start_session=480000)
    by_id = {it["sample_id"]: it for it in items}
    for e in ents:
        sid = e["sample_id"]
        if not e.get("bbox") or not e.get("rgb"):
            print("[fig2] no bbox", sid); continue
        s = to_validator_sample(e, raw); r = pipe.validate(s)
        H, W = s["rgb"].shape[:2]
        bgp = raw / "samples" / sid / "bg.png"
        bg_bq = round(float(rgbq.brisque_score(np.array(Image.open(bgp).convert("RGB")))), 2) if bgp.exists() else None
        with Image.open(raw / e["rgb"]) as im:
            im.convert("RGB").save(out / "images" / f"{sid}.jpg", "JPEG", quality=92)
        x0, y0, x1, y1 = [float(v) for v in e["bbox"]]; w, h = x1 - x0, y1 - y0
        (out / "labels" / f"{sid}.txt").write_text(
            f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {w / W:.6f} {h / H:.6f}\n")
        it = by_id[sid]
        idx[sid] = {"sample_id": sid, "image": f"images/{sid}.jpg", "W": W, "H": H,
                    "scene": e.get("scene"), "weather": e.get("weather"), "time_of_day": e.get("time_of_day"),
                    "distance": e.get("distance"), "target_px": e.get("target_px"),
                    "bbox_px": [round(v, 2) for v in (x0, y0, x1, y1)],
                    "short_640": round(min(w, h) * 640.0 / max(W, H), 2),
                    "passed": bool(r.passed), "failure_code": r.failure_code,
                    "stage": LD.stage_of(r.failure_code), "bg_brisque": bg_bq,
                    "gate_ok": (bg_bq is not None and bg_bq <= theta0["brisque_thr"] - 1.0),
                    "background": it["background"], "gen_seed": e.get("gen_seed"),
                    "nu": it["norm_u"], "nv": it["norm_v"]}
        print("[fig2]", sid, idx[sid]["stage"], idx[sid]["short_640"], r.failure_code, flush=True)
        shutil.rmtree(raw / "samples" / sid, ignore_errors=True)
    man_p.write_text(json.dumps({"theta0": theta0, "note": "Fig.2 custom-background samples; same pipeline as synth_pool.py",
                                 "samples": sorted(idx.values(), key=lambda r: r["sample_id"])}, indent=1))
    shutil.rmtree(raw / "samples", ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

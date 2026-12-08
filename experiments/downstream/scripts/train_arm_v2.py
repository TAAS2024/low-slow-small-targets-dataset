#!/usr/bin/env python3
"""[v2 2026-12-03: arms_v2 / runs_v2 / 60 ep / val=val_real 子集] 单臂训练：YOLOv8n/s，mosaic 强制关闭，等预算。

关键约束
--------
1. **mosaic 必须 0.0**。合成目标中位约 37 px（1024 画布），mosaic 拼四宫格会把
   小目标拼碎/压到 320 以下，A0 与 A2 都会受害但受害程度不同，直接破坏等预算
   对照。所有臂统一关闭。
2. 同一 seed 下 aug 参数完全一致，只允许数据来源不同。
3. 训练输出只留 best.pt / last.pt / results.csv，其余删掉（D 盘 17 GB 紧）。

用法
----
  python train_arm.py --arm A2 --seed 0
  python train_arm.py --arm A0 --seed 0 --model yolov8s.pt --batch 8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_VERBOSE", "0")

ROOT = Path("/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构")
DOWN = ROOT / "0-workspace" / "experiments" / "downstream"
WEIGHTS = ROOT / "0-model"


def find_weight(name: str) -> str:
    """优先用 0-model 里的本地权重，避免联网下载。"""
    cand = list(WEIGHTS.rglob(name))
    if cand:
        return str(cand[0])
    print(f"[warn] 0-model 里没有 {name}，交给 ultralytics 自行解析")
    return name


def stage_shm(arm: str) -> Path | None:
    """把图片与标签拷到 /dev/shm，绕开 drvfs 小文件随机读。空间不够返回 None。"""
    shm = Path("/dev/shm") / f"lss_{arm}"
    src_imgs = DOWN / "data"
    total = 0
    for txt in (DOWN / "arms" / arm).glob("train*.txt"):
        for line in txt.read_text().split():
            p = Path(line)
            if p.exists():
                total += p.stat().st_size
    free = shutil.disk_usage("/dev/shm").free
    if total * 1.15 > free:
        print(f"[shm] 需要 {total / 1e9:.2f} GB, 可用 {free / 1e9:.2f} GB -> 跳过")
        return None
    print(f"[shm] 拷贝 {total / 1e9:.2f} GB 到 {shm}")
    if shm.exists():
        shutil.rmtree(shm)
    (shm / "images").mkdir(parents=True)
    (shm / "labels").mkdir(parents=True)
    for txt in (DOWN / "arms" / arm).glob("train*.txt"):
        src_list = txt.read_text().split()
        dst_lines = []
        for line in src_list:
            p = Path(line)
            if not p.exists():
                continue
            tgt = shm / "images" / p.name
            if not tgt.exists():
                shutil.copy2(p, tgt)
            tab = p.parent.parent / "labels" / (p.stem + ".txt")
            if tab.exists():
                shutil.copy2(tab, shm / "labels" / tab.name)
            dst_lines.append(str(tgt))
        (shm / (txt.stem + ".txt")).write_text("\n".join(dst_lines) + "\n")
    return shm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shm", action="store_true", help="训练集预拷到 /dev/shm")
    ap.add_argument("--arms-root", default="", help="默认 seed0→arms_v2，seedN→arms_v2_sN")
    a = ap.parse_args()

    root = Path(a.arms_root) if a.arms_root else (DOWN / ("arms_v2" if a.seed == 0 else f"arms_v2_s{a.seed}"))
    arm_dir = root / a.arm
    yaml_path = arm_dir / "data.yaml"
    if not yaml_path.exists():
        print(f"[FATAL] {yaml_path} 不存在，先跑 build_arm.py", file=sys.stderr)
        return 1

    if a.shm:
        shm = stage_shm(a.arm)
        if shm:
            alt = arm_dir / "data_shm.yaml"
            alt.write_text(
                f"path: {shm}\ntrain: {shm}/train.txt\nval: {arm_dir / 'val.txt'}\n"
                "nc: 1\nnames: ['drone']\n")
            yaml_path = alt
            print(f"[shm] 用 {alt}")

    from ultralytics import YOLO

    run_name = f"{a.arm}_s{a.seed}"
    print(f"[train] {run_name} | {a.model} imgsz={a.imgsz} bs={a.batch} "
          f"ep={a.epochs} mosaic=0")
    model = YOLO(find_weight(a.model))
    model.train(
        data=str(yaml_path),
        imgsz=a.imgsz,
        epochs=a.epochs,
        batch=a.batch,
        patience=a.patience,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3,
        mosaic=0.0,          # ← 硬性：小目标不能被拼碎
        close_mosaic=0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        seed=a.seed,
        deterministic=True,
        workers=a.workers,
        project=str(DOWN / "runs_v2"),
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=False,
        save=True,
        val=True,
    )

    # 瘦身：只留 best/last/results.csv
    rd = DOWN / "runs_v2" / run_name
    for p in rd.iterdir():
        if p.is_file() and p.name not in {"results.csv", "args.yaml"}:
            if p.suffix == ".pt" and p.stem in {"best", "last"}:
                continue
            try:
                p.unlink()
            except OSError:
                pass
        elif p.is_dir() and p.name in {"val", "train"}:
            shutil.rmtree(p, ignore_errors=True)

    best = rd / "weights" / "best.pt"
    print(f"\n[OK] {run_name} -> {best}")
    if best.exists():
        print(json.dumps({"arm": a.arm, "seed": a.seed, "best": str(best)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

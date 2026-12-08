#!/usr/bin/env python3
"""从 AntiUAV_rgbt_300 的 visible.mp4 抽帧，产出 YOLO 格式真实训练集与同库测试集。

设计要点
--------
1. **按序列切分，绝不按帧切分**：一个视频的全部抽帧只出现在训练或测试之一。
2. 抽帧位置在设计上是等间隔 + 随机抖动，避免总取到首帧（首帧框常被裁边）。
3. `exist==0` 的帧跳过（该帧无目标），不生成空标签文件污染负样本统计。
4. 标签直接由 json 的 gt_rect 归一化得到，不做任何平滑或插值。

用法
----
  python extract_real.py --split train --frames 15 --out ../data/real
  python extract_real.py --split test  --every 12 --out ../data/test/antiuav_rgbt_test
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

DB = Path("/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/0-database/AntiUAV_rgbt_300")

VIDEO_EXT = ".mp4"


def read_meta(video_dir: Path) -> tuple[list[int], list[list[int]]]:
    """返回 (exist, gt_rect)。gt_rect 为 [x, y, w, h] 像素坐标。"""
    js = video_dir / "visible.json"
    if not js.exists():
        return [], []
    d = json.loads(js.read_text())
    return d.get("exist", []), d.get("gt_rect", [])


def count_frames(video: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-count_packets", "-show_entries", "stream=nb_read_packets",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def probe_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    try:
        w, h = out.stdout.strip().split(",")[:2]
        return int(w), int(h)
    except ValueError:
        return 0, 0


def grab_frame(video: Path, frame_idx: int, dst: Path, width: int, height: int) -> bool:
    """用 ffmpeg 精确抽单帧。先按原始分辨率抽，再交给训练时的 imgsz 统一缩放。"""
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-i", str(video),
        "-vf", f"select=eq(n\\,{frame_idx})",
        "-vsync", "0", "-frames:v", "1",
        "-q:v", "2",
        str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def grab_frames_seq(video: Path, frames: list[int], img_dir: Path, prefix: str) -> set[int]:
    """cv2 顺序解码，命中帧号即写 JPEG（质量 95）。返回成功写出的帧号集合。"""
    import cv2
    want, got = set(frames), set()
    if not want:
        return got
    last = max(want)
    cap = cv2.VideoCapture(str(video))
    i = 0
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok and cv2.imwrite(str(img_dir / f"{prefix}_f{i:05d}.jpg"), fr,
                                  [cv2.IMWRITE_JPEG_QUALITY, 95]):
                got.add(i)
        i += 1
    cap.release()
    return got


def to_yolo(rect: list[int], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in rect[:4]]
    cx = (x + w / 2.0) / width
    cy = (y + h / 2.0) / height
    return (min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy)),
            min(1.0, max(0.0, w / width)), min(1.0, max(0.0, h / height)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--frames", type=int, default=15, help="每个视频抽帧数（train 模式）")
    ap.add_argument("--every", type=int, default=0, help="等间隔抽帧步长（>0 时覆盖 --frames）")
    ap.add_argument("--out", required=True, help="输出目录，内含 images/ 与 labels/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-videos", type=int, default=0, help=">0 时只处理前 N 个视频（调试）")
    args = ap.parse_args()

    src = DB / args.split
    videos = sorted(p for p in src.iterdir() if (p / "visible.mp4").exists())
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if not videos:
        print(f"[FATAL] {src} 下没有 visible.mp4", file=sys.stderr)
        return 1

    out = Path(args.out).resolve()
    img_dir, lbl_dir = out / "images", out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    index: list[dict] = []
    n_written = n_skipped = 0

    for vi, vdir in enumerate(videos):
        video = vdir / "visible.mp4"
        exist, rects = read_meta(vdir)
        nf = count_frames(video)
        if nf == 0:
            print(f"  [skip] {vdir.name}: ffprobe 读不到帧数")
            continue
        w, h = probe_size(video)
        if not w or not h:
            print(f"  [skip] {vdir.name}: 读不到分辨率")
            continue

        # 目标帧号：避开首尾 5%，等间隔铺开
        lo, hi = int(nf * 0.05), int(nf * 0.95)
        span = max(1, hi - lo)
        if args.every > 0:
            picks = list(range(lo, hi, args.every))
        else:
            step = span / args.frames
            picks = [lo + int(step * (k + 0.5)) + rng.randint(-3, 3) for k in range(args.frames)]
            picks = [min(hi - 1, max(lo, p)) for p in picks]

        # 2026-12-03：一次顺序解码取全部目标帧（原实现每帧一次 ffmpeg select，
        # --every 模式下是 O(帧数²)，测试集要跑十几个小时）。帧号语义不变。
        want = sorted({fi for fi in picks
                       if fi < len(exist) and exist[fi] == 1 and fi < len(rects)
                       and len(rects[fi]) >= 4 and rects[fi][2] > 0 and rects[fi][3] > 0})
        n_skipped += len(picks) - len(want)
        got = grab_frames_seq(video, want, img_dir, vdir.name)
        for fi in want:
            stem = f"{vdir.name}_f{fi:05d}"
            dst_img = img_dir / f"{stem}.jpg"
            if fi not in got:
                n_skipped += 1
                continue
            cx, cy, bw, bh = to_yolo(rects[fi], w, h)
            (lbl_dir / f"{stem}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            index.append({
                "stem": stem, "video": vdir.name, "frame": fi,
                "src_w": w, "src_h": h,
                "bbox_px": [float(v) for v in rects[fi][:4]],
                "bbox_norm": [cx, cy, bw, bh],
            })
            n_written += 1

        if (vi + 1) % 20 == 0:
            print(f"  ... {vi + 1}/{len(videos)} 视频, 已写 {n_written} 张")

    manifest = out / "manifest.json"
    manifest.write_text(json.dumps({
        "source": str(src),
        "split": args.split,
        "n_videos": len(videos),
        "n_images": n_written,
        "n_skipped_frames": n_skipped,
        "images": index,
    }, indent=1))

    sizes = [min(r["bbox_px"][2], r["bbox_px"][3]) for r in index]
    if sizes:
        sizes.sort()
        p = lambda q: sizes[int(len(sizes) * q)]
        print(f"\n[OK] {n_written} 张 -> {out}")
        print(f"     视频 {len(videos)} 个, 跳过帧 {n_skipped}")
        print(f"     目标短边 px: min {sizes[0]:.0f} / p25 {p(.25):.0f} / "
              f"中位 {p(.5):.0f} / p75 {p(.75):.0f} / max {sizes[-1]:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

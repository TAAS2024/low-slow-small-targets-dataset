#!/usr/bin/env python3
"""背景池 × 测试集 污染查重：pHash(64bit) + 颜色直方图 χ² 双阈值。

为什么这一步不能跳
------------------
若某个测试帧同时躺在 CDFF 的背景池里，合成器就把测试域信息灌进了生成器，
A2 的增益会变成数据泄漏的伪影。审稿人一旦查到这条，整篇实验作废。

判定规则
--------
1. pHash Hamming ≤ 6 → 疑似同图（缩放/重压缩/轻微裁剪仍会命中）
2. 同时直方图 χ² 距离 ≤ 0.10 → 确认
   （只过 1 不过 2 的记为 low_confidence，人工过一遍）

用法
----
  python contamination_check.py --build-cache
  python contamination_check.py --test-dir ../data/test --out ../data/splits/contamination_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

POOL = Path("/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/1-background-pool/curated_backgrounds")
CACHE = Path(__file__).resolve().parent.parent / "data" / "splits" / "_pool_phash.npz"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 16-bit popcount 查表，把 64bit XOR 拆 4 段求和
_POP = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,) uint64, b: (M,) uint64 -> (N, M) uint8。"""
    x = np.bitwise_xor(a[:, None], b[None, :])
    out = np.zeros(x.shape, dtype=np.uint8)
    for k in range(4):
        out += _POP[((x >> np.uint64(16 * k)) & np.uint64(0xFFFF)).astype(np.uint16)]
    return out


def phash(path: Path) -> np.uint64 | None:
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(im)[:8, :8].flatten()
    med = np.median(d[1:])  # 跳过 DC
    bits = (d[1:] > med).astype(np.uint64)
    v = np.uint64(0)
    for b in bits:
        v = (v << np.uint64(1)) | b
    return v


def hist(path: Path) -> np.ndarray | None:
    import cv2
    im = cv2.imread(str(path))
    if im is None:
        return None
    h = cv2.calcHist([im], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).flatten()
    s = h.sum()
    return h / s if s else None


def chi2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N, 512), b: (M, 512) -> (N, M) χ² 距离（对称化）。"""
    num = (a[:, None, :] - b[None, :, :]) ** 2
    den = a[:, None, :] + b[None, :, :] + 1e-9
    return (num / den).sum(axis=2) / 2.0


def build_cache(limit: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    files = sorted(p for p in POOL.rglob("*") if p.suffix.lower() in IMG_EXT)
    if limit:
        files = files[:limit]
    hs, hh, names = [], [], []
    for i, p in enumerate(files):
        a, b = phash(p), hist(p)
        if a is None or b is None:
            continue
        hs.append(a)
        hh.append(b)
        names.append(str(p.relative_to(POOL)))
        if (i + 1) % 5000 == 0:
            print(f"  缓存 {i + 1}/{len(files)}", flush=True)
    H = np.array(hs, dtype=np.uint64)
    G = np.array(hh, dtype=np.float32)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, phash=H, hist=G, names=np.array(names))
    print(f"[OK] 缓存 {len(names)} 张 -> {CACHE}")
    return H, G, names


def load_cache():
    if not CACHE.exists():
        print("[FATAL] 没有缓存，先跑 --build-cache", file=sys.stderr)
        sys.exit(1)
    z = np.load(CACHE, allow_pickle=True)
    return z["phash"], z["hist"], [str(x) for x in z["names"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--test-dir", default="")
    ap.add_argument("--hamming", type=int, default=6)
    ap.add_argument("--chi2", type=float, default=0.10)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.build_cache:
        build_cache(a.limit)
        if not a.test_dir:
            return 0

    if not a.test_dir:
        ap.error("需要 --test-dir 或 --build-cache")
    PH, GH, names = load_cache()

    test_dir = Path(a.test_dir)
    tfiles = sorted(p for p in test_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
    print(f"背景池 {len(names)} 张 × 测试 {len(tfiles)} 张 = "
          f"{len(names) * len(tfiles) / 1e6:.1f}M 次比较")

    confirmed, low = [], []
    for i, p in enumerate(tfiles):
        a1, b1 = phash(p), hist(p)
        if a1 is None or b1 is None:
            continue
        d = hamming(np.array([a1], dtype=np.uint64), PH)[0]
        hit = np.where(d <= a.hamming)[0]
        if hit.size:
            c = chi2(b1[None, :], GH[hit])[0]
            for j, cv in zip(hit, c):
                rec = {"test": str(p.relative_to(test_dir)), "pool": names[j],
                       "hamming": int(d[j]), "chi2": round(float(cv), 4)}
                (confirmed if cv <= a.chi2 else low).append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(tfiles)}", flush=True)

    lines = ["# 背景池污染查重报告", "",
             f"- 背景池：{len(names)} 张",
             f"- 测试集：{len(tfiles)} 张（{test_dir}）",
             f"- 阈值：pHash Hamming ≤ {a.hamming} 且 直方图 χ² ≤ {a.chi2}",
             "", f"## 确认污染：{len(confirmed)} 项", ""]
    for r in confirmed:
        lines.append(f"- `{r['test']}` ← `{r['pool']}` (ham={r['hamming']}, χ²={r['chi2']})")
    lines += ["", f"## 低置信（需人工过）：{len(low)} 项", ""]
    for r in low[:200]:
        lines.append(f"- `{r['test']}` ~ `{r['pool']}` (ham={r['hamming']}, χ²={r['chi2']})")

    txt = "\n".join(lines) + "\n"
    print(txt[:2000])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)
        print(f"[OK] -> {a.out}")
    return 0 if not confirmed else 2


if __name__ == "__main__":
    sys.exit(main())

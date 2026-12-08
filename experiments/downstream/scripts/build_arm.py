#!/usr/bin/env python3
"""把各来源的 manifest 拼成等预算实验臂（零文件复制，用 txt 列表指向原图）。

为什么用 train.txt 列表而不是复制
--------------------------------
A0/A1/A2/A2nf/A3 五个臂共用同一批 2,400 张真实图。复制 5 份 = 5×，
D 盘只剩 17 GB，且 ultralytics 完全支持 `train: <path>.txt`（每行一个绝对路径）。

等预算对齐
----------
`--match-size` 打开时，合成臂按**真实臂的目标短边尺寸分位数**做分层重采样，
使两臂的尺寸分布逐档对齐。审稿人问「增益是不是因为合成目标更大」时，
这张表就是答案。

用法
----
  python build_arm.py --all
  python build_arm.py --arm A2 --syn a2_cdff --n-syn 2400
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

DOWN = Path(__file__).resolve().parent.parent
DATA = DOWN / "data"
ARMS = DOWN / "arms"


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    d = json.loads(path.read_text())
    return d.get("images", d.get("samples", []))


def sid(r: dict) -> str:
    """extract_real 用 stem，synth 用 sample_id，统一取。"""
    return r.get("sample_id") or r.get("stem") or ""


def short_px(r: dict) -> float:
    if r.get("short_px"):
        return float(r["short_px"])
    bb = r.get("bbox_px")
    if bb:
        return min(bb[2], bb[3])
    return 0.0


def imgs_dir(origin: str) -> Path:
    return DATA / origin / "images"


def stratify(samples: list[dict], n: int, seed: int, bins: int = 6) -> list[dict]:
    """按尺寸档分层重采样到 n 条，尽量保持各档比例。"""
    if not samples or n >= len(samples):
        return samples[:n]
    rng = random.Random(seed)
    vals = sorted(x for x in (short_px(r) for r in samples) if x > 0)
    cuts = [vals[min(len(vals) - 1, int(len(vals) * k / bins))] for k in range(1, bins)]
    buckets: list[list[dict]] = [[] for _ in range(bins)]
    for r in samples:
        v = short_px(r)
        k = sum(1 for c in cuts if v > c)
        buckets[min(k, bins - 1)].append(r)

    out = []
    for b in buckets:
        take = max(1, round(n * len(b) / len(samples)))
        out.extend(rng.sample(b, min(take, len(b))))
    rng.shuffle(out)
    return out[:n]


def write_list(path: Path, rows: list[dict], origin: str) -> int:
    base = imgs_dir(origin)
    lines = []
    for r in rows:
        s = sid(r)
        if not s:
            continue
        p = base / f"{s}.jpg"
        if p.exists():
            lines.append(str(p))
    path.write_text("\n".join(lines) + "\n")
    return len(lines)


def size_table(rows: list[dict]) -> dict:
    v = sorted(x for x in (short_px(r) for r in rows) if x > 0)
    if not v:
        return {}
    q = lambda f: round(v[min(len(v) - 1, int(len(v) * f))], 1)
    return {"n": len(v), "min": round(v[0], 1), "p25": q(.25),
            "median": q(.5), "p75": q(.75), "max": round(v[-1], 1)}


def build_one(name: str, syn_origin: str | None, n_syn: int, seed: int,
              match_size: bool) -> dict:
    real = load(DATA / "real" / "manifest.json")
    if not real:
        print(f"[SKIP] {name}: 没有 real/manifest.json", file=sys.stderr)
        return {}

    arm_dir = ARMS / name
    arm_dir.mkdir(parents=True, exist_ok=True)

    rows_real = real
    rows_syn: list[dict] = []
    if syn_origin and n_syn > 0:
        pool = load(DATA / "syn" / syn_origin / "manifest.json")
        if not pool:
            print(f"[SKIP] {name}: 没有 syn/{syn_origin}/manifest.json", file=sys.stderr)
            return {}
        rows_syn = stratify(pool, n_syn, seed) if match_size else pool[:n_syn]

    n1 = write_list(arm_dir / "train_real.txt", rows_real, "real")
    n2 = write_list(arm_dir / "train_syn.txt", rows_syn, f"syn/{syn_origin}") if rows_syn else 0

    (arm_dir / "train.txt").write_text(
        (arm_dir / "train_real.txt").read_text() +
        ((arm_dir / "train_syn.txt").read_text() if n2 else ""))
    val_src = DATA / "test" / "antiuav_rgbt_test"
    nv = write_list(arm_dir / "val.txt", load(val_src / "manifest.json"), "test/antiuav_rgbt_test")

    yaml = (f"path: {DOWN}\n"
            f"train: {arm_dir / 'train.txt'}\n"
            f"val: {arm_dir / 'val.txt'}\n"
            "nc: 1\n"
            "names: ['drone']\n")
    (arm_dir / "data.yaml").write_text(yaml)

    meta = {"arm": name, "n_real": n1, "n_syn": n2, "n_total": n1 + n2,
            "n_val": nv, "syn_origin": syn_origin,
            "size_real": size_table(rows_real), "size_syn": size_table(rows_syn)}
    (arm_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[OK] {name}: real {n1} + syn {n2} = {n1 + n2}, val {nv}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arm", default="")
    ap.add_argument("--syn", default="")
    ap.add_argument("--n-syn", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-match-size", action="store_true")
    a = ap.parse_args()

    match = not a.no_match_size
    plan = {
        "A0": (None, 0),
        "A1": ("a1_copypaste", 2400),
        "A2": ("a2_cdff", 2400),
        "A2nf": ("a2_nofilter", 2400),
        "A3": ("a3_aerogen", 2400),
        "A2_25": ("a2_cdff", 600),
        "A2_50": ("a2_cdff", 1200),
    }

    if a.arm:
        r = build_one(a.arm, a.syn or None, a.n_syn, a.seed, match)
        return 0 if r else 1

    metas = []
    for name, (syn, n) in (plan.items() if a.all else []):
        r = build_one(name, syn, n, a.seed, match)
        if r:
            metas.append(r)
    (DOWN / "arms" / "summary.json").write_text(json.dumps(metas, indent=2))
    print(f"\n[OK] {len(metas)} 个臂 -> {ARMS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

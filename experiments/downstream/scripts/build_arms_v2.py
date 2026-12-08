#!/usr/bin/env python3
"""build_arms_v2.py — M0 下游臂（2026-12-03，取代 build_arm.py 用于 M0）
========================================================================
与 build_arm.py 的区别（两处都是会被审稿人抓的硬伤）：
1. **val 用 splits/val_real，不用测试集**。旧版 val.txt 指向 test/antiuav_rgbt_test，
   而 ultralytics 用 val 选 best.pt → 测试集参与了模型选择（选择泄漏）。
2. 合成臂全部从**同一个合成池**（synth_pool.py）中抽，唯一变量是选择规则：
     A0    真实 only
     A2nf  + 池中随机 N（校验器关）
     A2    + V 通过中随机 N
     A2g   + (V2 背景闸门 ∧ V 通过) 中随机 N   （A4 架构的产出口径）
   N 对所有合成臂相同（等预算），且按 imgsz=640 尺度的目标短边**分层对齐到 A2nf**
   的尺寸分布（默认开），排除「增益来自目标更大/更小」的解释。

用法
----
  python build_arms_v2.py --n-syn 600 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DOWN = Path(__file__).resolve().parent.parent
DATA = DOWN / "data"
ARMS = DOWN / "arms_v2"


def real_rows(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    rows = d.get("images", d.get("samples", []))
    out = []
    for r in rows:
        img = path.parent / "images" / f"{r['stem']}.jpg"
        if img.exists():
            s640 = min(r["bbox_px"][2], r["bbox_px"][3]) * 640.0 / max(r["src_w"], r["src_h"])
            out.append({"path": str(img), "short_640": s640, "video": r["video"]})
    return out


def size_bin(v: float) -> int:
    edges = (12, 16, 20, 25, 32)
    return sum(v > e for e in edges)


def match_to(ref: list[dict], cand: list[dict], n: int, rng: random.Random) -> list[dict]:
    """从 cand 中抽 n 条，使尺寸档比例与 ref 一致（不够的档用相邻档补）。"""
    by = defaultdict(list)
    for r in cand:
        by[size_bin(r["short_640"])].append(r)
    for v in by.values():
        rng.shuffle(v)
    ref_cnt = defaultdict(int)
    for r in ref:
        ref_cnt[size_bin(r["short_640"])] += 1
    want = {b: round(n * c / len(ref)) for b, c in ref_cnt.items()}
    out, short = [], 0
    for b in sorted(want):
        take = by[b][:want[b]]
        by[b] = by[b][want[b]:]
        out.extend(take)
        short += want[b] - len(take)
    rest = [r for b in sorted(by) for r in by[b]]
    rng.shuffle(rest)
    out.extend(rest[:max(0, n - len(out))])
    return out[:n]


def table(rows: list[dict]) -> dict:
    v = sorted(r["short_640"] for r in rows)
    if not v:
        return {}
    q = lambda f: round(v[min(len(v) - 1, int(len(v) * f))], 1)
    return {"n": len(v), "p10": q(.1), "p25": q(.25), "median": q(.5), "p75": q(.75), "p90": q(.9)}


def write_arm(name: str, real: list[dict], syn: list[dict], val_list: Path, meta_extra: dict) -> dict:
    d = ARMS / name
    d.mkdir(parents=True, exist_ok=True)
    lines = [r["path"] for r in real] + [r["path"] for r in syn]
    (d / "train.txt").write_text("\n".join(lines) + "\n")
    (d / "data.yaml").write_text(f"path: {DOWN}\ntrain: {d / 'train.txt'}\nval: {val_list}\n"
                                 "nc: 1\nnames: ['drone']\n")
    meta = {"arm": name, "n_real": len(real), "n_syn": len(syn),
            "size_real": table(real), "size_syn": table(syn), **meta_extra}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[OK] {name}: real {len(real)} + syn {len(syn)}  syn size {meta['size_syn']}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-syn", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", default=str(DATA / "syn" / "pool"))
    ap.add_argument("--out", default="", help="输出根目录；默认 seed0→arms_v2，seedN→arms_v2_sN（防覆盖 s0）")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    global ARMS
    ARMS = Path(a.out) if a.out else (DOWN / ("arms_v2" if a.seed == 0 else f"arms_v2_s{a.seed}"))

    real = real_rows(DATA / "real" / "manifest.json")
    # 训练期 val 只用于选 best.pt：每 4 帧取 1（约 480 张），省每 epoch 的验证时间
    val_rows = real_rows(DATA / "splits" / "val_real" / "manifest.json")[::4]
    ARMS.mkdir(parents=True, exist_ok=True)
    val_list = ARMS / "val.txt"
    val_list.write_text("\n".join(r["path"] for r in val_rows) + "\n")

    pool_dir = Path(a.pool)
    pm = json.loads((pool_dir / "manifest.json").read_text())["samples"]
    pool = [{**r, "path": str(pool_dir / r["image"])} for r in pm if (pool_dir / r["image"]).exists()]
    sel = {
        "A2nf": pool,
        "A2": [r for r in pool if r["passed"]],
        "A2g": [r for r in pool if r["passed"] and r["gate_ok"]],
    }
    n = min(a.n_syn, *(len(v) for v in sel.values()))
    if n < a.n_syn:
        print(f"[warn] 池不够：n_syn {a.n_syn} → {n}（各选择 {[len(v) for v in sel.values()]}）")

    metas = [write_arm("A0", real, [], val_list, {})]
    ref = rng.sample(pool, len(pool))          # 尺寸对齐的参照 = 池整体（生成器原始分布）
    for j, (name, cand) in enumerate(sel.items()):
        # 注意不能用 hash(name)：str 哈希每个进程随机，臂会不可复现
        syn = match_to(ref, cand, n, random.Random(a.seed * 1000 + j))
        stage_mix = defaultdict(int)
        for r in syn:
            stage_mix[r["stage"]] += 1
        metas.append(write_arm(name, real, syn, val_list,
                               {"selection": name, "pool_size": len(cand),
                                "syn_stage_mix": dict(stage_mix)}))
    (ARMS / "summary.json").write_text(json.dumps({"n_syn": n, "n_val": len(val_rows),
                                                   "arms": metas}, indent=1))
    print(f"[OK] {len(metas)} arms → {ARMS}  val={len(val_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

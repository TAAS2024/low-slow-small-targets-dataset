#!/usr/bin/env python3
"""build_arms_ext.py — 20 号笔记外部对照 / 可控性臂建臂（2026-12-05）

  A1rand : A1 的 train.txt，a1_cp/X.jpg → a1_rand/X.jpg（同 sample_id、同前景；背景/位置/尺寸随机）
  Atgt   : A1 的 train.txt，a1_cp/X.jpg → a_tgt/X.jpg（同背景同中心，尺寸全部投到 tiny 档）
  Asd    : A1 的 train.txt，a1_cp/X.jpg → a_sd/X.jpg（vanilla SD1.5 inpaint，随机框）
  A0dup  : A0 + 600 张真实图副本（数据量对照）。ultralytics 的 label cache 按路径去重，
           同一路径重复写不生效 → 物理复制到 data/syn/a0dup/s{seed}/，文件名加 dup 前缀。
所有臂与 A1 共享真实部分、val、seed → 唯一变量是合成部分。
用法：python build_arms_ext.py --arms A1rand,Atgt,A0dup --seeds 0,1,2
"""
import argparse
import json
import random
import shutil
from pathlib import Path

DOWN = Path(__file__).resolve().parent.parent
SYN = DOWN / "data" / "syn"
SWAP = {"A1rand": "a1_rand", "Atgt": "a_tgt", "Asd": "a_sd"}


def root_of(s: int) -> Path:
    return DOWN / ("arms_v2" if s == 0 else f"arms_v2_s{s}")


def write_arm(root: Path, name: str, ref: str, lines: list, meta: dict) -> None:
    d = root / name; d.mkdir(exist_ok=True)
    (d / "train.txt").write_text("\n".join(lines) + "\n")
    y = (root / ref / "data.yaml").read_text().replace(str(root / ref / "train.txt"), str(d / "train.txt"))
    assert str(d / "train.txt") in y
    (d / "data.yaml").write_text(y)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A1rand,Atgt,A0dup")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    cp = str(SYN / "a1_cp" / "images") + "/"
    for s in [int(x) for x in a.seeds.split(",")]:
        root = root_of(s)
        a1 = (root / "A1" / "train.txt").read_text().split()
        for arm in a.arms.split(","):
            if arm in SWAP:
                src = SYN / SWAP[arm]
                out, n = [], 0
                for ln in a1:
                    if ln.startswith(cp):
                        p = src / "images" / Path(ln).name
                        assert p.exists() and (src / "labels" / (p.stem + ".txt")).exists(), p
                        out.append(str(p)); n += 1
                    else:
                        out.append(ln)
                assert n == 600, (arm, s, n)
                write_arm(root, arm, "A1", out, {"arm": arm, "paired_with": "A1", "n_syn": n, "pool": str(src),
                                                 "n_total": len(out)})
            elif arm == "A0dup":
                real = (root / "A0" / "train.txt").read_text().split()
                pick = random.Random(1000 + s).sample(real, 600)
                dd = SYN / "a0dup" / f"s{s}"
                (dd / "images").mkdir(parents=True, exist_ok=True); (dd / "labels").mkdir(parents=True, exist_ok=True)
                extra = []
                for k, p in enumerate(pick):
                    p = Path(p); stem = f"dup{k:03d}_{p.stem}"
                    ti = dd / "images" / f"{stem}{p.suffix}"
                    if not ti.exists():
                        shutil.copy2(p, ti)
                    shutil.copy2(p.parent.parent / "labels" / f"{p.stem}.txt", dd / "labels" / f"{stem}.txt")
                    extra.append(str(ti))
                write_arm(root, "A0dup", "A0", real + extra, {"arm": "A0dup", "n_real": len(real), "n_dup": 600,
                                                             "note": "数据量对照：600 张真实图物理副本"})
                n = 600
            else:
                raise SystemExit(f"unknown arm {arm}")
            print(f"[OK] seed{s} {arm}: syn/dup {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

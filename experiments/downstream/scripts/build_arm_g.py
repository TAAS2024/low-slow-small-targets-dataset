#!/usr/bin/env python3
"""build_arm_g.py — A2G 臂：与 A2nf 同 seed 同 600 个 sample_id，图像换成 CDFF-G 重渲染（12-05）

配对设计：背景、无人机外观、真实部分、val 完全相同；唯一变量 = 渲染是否被缺口条件化。
用法：python build_arm_g.py --seeds 0,1,2 [--pool-g data/syn/pool_g] [--name A2G]
"""
import argparse
import json
from pathlib import Path

DOWN = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--pool-g", default=str(DOWN / "data" / "syn" / "pool_g"))
    ap.add_argument("--name", default="A2G")
    a = ap.parse_args()
    pg = Path(a.pool_g)
    src_pool = str(DOWN / "data" / "syn" / "pool" / "images") + "/"
    for s in [int(x) for x in a.seeds.split(",")]:
        root = DOWN / ("arms_v2" if s == 0 else f"arms_v2_s{s}")
        nf = root / "A2nf"
        lines = (nf / "train.txt").read_text().split()
        out, nsyn = [], 0
        for ln in lines:
            if ln.startswith(src_pool):
                p = pg / "images" / Path(ln).name
                assert p.exists() and (pg / "labels" / (p.stem + ".txt")).exists(), p
                out.append(str(p)); nsyn += 1
            else:
                out.append(ln)
        d = root / a.name; d.mkdir(exist_ok=True)
        (d / "train.txt").write_text("\n".join(out) + "\n")
        y = (nf / "data.yaml").read_text().replace(str(nf / "train.txt"), str(d / "train.txt"))
        assert str(d / "train.txt") in y
        (d / "data.yaml").write_text(y)
        (d / "meta.json").write_text(json.dumps({"arm": a.name, "paired_with": "A2nf", "n_syn": nsyn,
                                                 "pool": str(pg), "n_total": len(out)}, indent=1))
        print(f"[OK] seed{s} {a.name}: syn {nsyn} / total {len(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

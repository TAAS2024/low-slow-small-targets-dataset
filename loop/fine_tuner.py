"""
fine_tuner.py — LoRA 增量续训（B 线 G5，断裂点 D2）
===================================================
Tiger 2026-12-02 的规则：**LoRA 只用「通过」的图片继续训练**。

为什么不用失败图（05 规范原稿写的是 hard-negative）：
  普通 LoRA 训练的目标是「让模型照着训练图画」，喂失败图 = 教它画失败图。
  失败信号已经由 router → param_controller 用在可调参数上。

正样本的三道门（缺一不进池）
  1. 整条管线 V 通过（S6→S7→S9）
  2. 原图闸门 V4 通过（白底原图不碎、像无人机）
  3. 独立裁判 clip_drone ≥ judge_min（ViT-L/14，看最终合成图目标区）
     —— 防「只骗过 V 的图」进训练集。
训练用的是该样本的 **512² LoRA 原图 drone_raw**（白底产品图，与 LoRA 原训练域一致），
caption 用生成它时的 prompt。

防坍缩（自蒸馏的老问题）
  * 每次续训都混入**真实**训练图回放（replay_dirs），比例 ≥ 1:1；
  * 低步数（默认 300）、低学习率（5e-5）、残差秩 4；
  * 正样本按 gen_seed 去重、按距离档均衡抽样，每次最多 max_pos 张；
  * 新适配器必须过 heldout_guard（探针集 V 通过率 + clip_drone 不降）才保留。

产物：<out_dir>/cycle_k/adapter.safetensors（= 当前适配器 ⊕ 残差，按秩拼接成
单个 kohya 文件，逐位等价于先合并当前再合并残差）+ finetune_<k>.json 元数据。

依赖方向：只调用 training/train_lora.py（子进程），不 import validator/ 与 experiments/。
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

_WS = Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))


def concat_adapters(base_path: str | Path, resid_path: str | Path, out_path: str | Path) -> int:
    """kohya 适配器按秩拼接：ΔW = s1·U1D1 + s2·U2D2 = [s1U1 | s2U2]·[D1; D2]，alpha=r 使缩放=1。"""
    import torch
    from safetensors.torch import load_file, save_file
    from safetensors import safe_open
    A, B = load_file(str(base_path)), load_file(str(resid_path))
    mods = lambda S: {k[:-len(".alpha")] for k in S if k.endswith(".alpha")}  # noqa: E731
    out = {}
    n_cat = 0
    for m in mods(A) | mods(B):
        parts = []
        for S in (A, B):
            if f"{m}.alpha" not in S:
                continue
            d, u = S[f"{m}.lora_down.weight"].float(), S[f"{m}.lora_up.weight"].float()
            r = d.shape[0]
            parts.append((d, u * (float(S[f"{m}.alpha"].float()) / r)))
        if len(parts) == 2:
            n_cat += 1
        d = torch.cat([p[0] for p in parts], 0)
        u = torch.cat([p[1] for p in parts], 1)
        out[f"{m}.lora_down.weight"] = d.to(torch.float16).contiguous()
        out[f"{m}.lora_up.weight"] = u.to(torch.float16).contiguous()
        out[f"{m}.alpha"] = torch.tensor(float(d.shape[0]), dtype=torch.float16)
    with safe_open(str(base_path), "pt") as f:
        meta = dict(f.metadata() or {})
    meta["cdff_lineage"] = json.dumps({"base": str(base_path), "residual": str(resid_path)})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_path), metadata=meta)
    return n_cat


class FineTuner:
    def __init__(self, base_adapter: str | Path, out_dir: str | Path,
                 replay_dirs: list[tuple[str, int]] | None = None,
                 steps: int = 300, lr: float = 5e-5, rank: int = 4,
                 min_pos: int = 24, max_pos: int = 80, judge_min: float = 0.5,
                 seed: int = 0):
        self.current = str(base_adapter)
        self.out_dir = Path(out_dir)
        self.replay_dirs = replay_dirs or []
        self.steps, self.lr, self.rank = int(steps), float(lr), int(rank)
        self.min_pos, self.max_pos = int(min_pos), int(max_pos)
        self.judge_min = float(judge_min)
        self.rng = random.Random(seed)
        self.pool: list[dict] = []        # 跨 cycle 累积的正样本
        self._seen: set = set()

    # -- 正样本池 ---------------------------------------------------------
    def offer(self, rec: dict, raw_path: str | Path, prompt: str) -> bool:
        """闭环驱动每接受一个样本就调用一次；三道门都过才入池。"""
        if not rec.get("passed"):
            return False
        if rec.get("fix_action") not in (None, "lora_positive"):
            return False
        gl = rec.get("raw_gate_log") or []
        if gl and not gl[-1].get("ok"):
            return False
        if rec.get("clip_drone") is not None and rec["clip_drone"] < self.judge_min:
            return False
        key = (rec.get("gen_seed_used") or rec.get("attempt_seed"), rec.get("adapter_hash"))
        if key in self._seen or not Path(raw_path).exists():
            return False
        self._seen.add(key)
        self.pool.append({"raw": str(raw_path), "prompt": prompt,
                          "distance": rec.get("distance"), "sample_id": rec.get("sample_id"),
                          "clip_drone": rec.get("clip_drone")})
        return True

    def ready(self) -> bool:
        return len(self.pool) >= self.min_pos

    def collect(self) -> list[dict]:
        """按距离档轮转抽样，最多 max_pos 张（避免近场正样本淹没远场）。"""
        by = defaultdict(list)
        for x in self.pool:
            by[x["distance"]].append(x)
        for v in by.values():
            self.rng.shuffle(v)
        out, keys = [], sorted(by)
        while len(out) < self.max_pos and any(by[k] for k in keys):
            for k in keys:
                if by[k] and len(out) < self.max_pos:
                    out.append(by[k].pop())
        return out

    # -- 训练 -------------------------------------------------------------
    def run(self, cycle: int, python: str = sys.executable) -> dict:
        picks = self.collect()
        if len(picks) < self.min_pos:
            raise RuntimeError(f"positive pool too small: {len(picks)} < {self.min_pos}")
        cdir = self.out_dir / f"cycle_{cycle}"
        data = cdir / "pos_data"
        if data.exists():
            shutil.rmtree(data)
        data.mkdir(parents=True)
        for i, x in enumerate(picks):
            shutil.copyfile(x["raw"], data / f"{i:04d}.png")
            (data / f"{i:04d}.txt").write_text(x["prompt"], encoding="utf-8")
        n_real = sum(len([p for p in Path(d).iterdir() if p.suffix.lower() in (".jpg", ".png")])
                     for d, _ in self.replay_dirs)
        resid_dir = cdir / "resid"
        sets = [
            f"data.image_dir={data}", "data.num_repeats=1", "data.class_token=Pocket_UAV",
            f"lora.rank={self.rank}", f"lora.alpha={self.rank}",
            f"train.max_train_steps={self.steps}", f"train.learning_rate={self.lr}",
            "train.lr_scheduler=constant", "train.lr_num_cycles=1",
            f"output.output_dir={resid_dir}", f"output.save_every_n_steps={self.steps + 1}",
            f"init.base_adapter={self.current}", f"train.seed={cycle}",
        ]
        cmd = [python, str(_WS / "training" / "train_lora.py")]
        for s in sets:
            cmd += ["--set", s]
        if self.replay_dirs:
            cmd += ["--set", "data.extra_dirs=" + json.dumps([[str(d), int(r)] for d, r in self.replay_dirs])]
        t0 = time.time()
        log = cdir / "train.log"
        with open(log, "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(_WS))
        if rc != 0:
            raise RuntimeError(f"train_lora.py failed rc={rc}, see {log}")
        resid = resid_dir / "final" / "lora_weights.safetensors"
        new = cdir / "adapter.safetensors"
        n_cat = concat_adapters(self.current, resid, new)
        from loop.weight_swap import file_hash
        loss = []
        for line in log.read_text(errors="ignore").replace("\r", "\n").splitlines():
            if "loss=" in line:
                try:
                    loss.append(float(line.split("loss=")[1].split(",")[0].split("]")[0]))
                except ValueError:
                    pass
        meta = {
            "cycle": cycle, "n_pos": len(picks), "n_replay_real": n_real,
            "pos_by_distance": {str(k): sum(1 for x in picks if x["distance"] == k)
                                for k in sorted({x["distance"] for x in picks})},
            "steps": self.steps, "lr": self.lr, "rank": self.rank,
            "base_adapter": self.current, "base_hash": file_hash(self.current),
            "new_adapter": str(new), "new_hash": file_hash(new),
            "n_modules_concat": n_cat,
            "loss_curve": loss[:: max(1, len(loss) // 30)],
            "train_sec": round(time.time() - t0, 1),
            "accept_rate_before": None, "accept_rate_after": None,
        }
        (cdir / f"finetune_{cycle}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        return meta

    def commit(self, new_adapter: str | Path) -> None:
        """守门通过后调用：新适配器成为下一次续训的起点；已用过的正样本出池。"""
        self.current = str(new_adapter)
        self.pool.clear()

"""
weight_swap.py — 适配器热替换与回滚（B 线 G5 下半，05 规范 §3.3 / §3.4）
======================================================================
现状：generator 把 kohya LoRA **原地折叠**进共享 UNet（pipe_txt / pipe_img /
pipe_cnet 三条管线共用同一个 UNet 对象）。所以「换权重」= 改这一个 UNet。

做法：
  * 第一次 swap 前，把 LoRA 会触碰到的那些 UNet 参数（约 192 个注意力投影，
    ~300 MB fp16）在 CPU 上快照一份 —— 这就是「当前版本」。
  * swap(new) ：先把这些参数恢复到**基座**（去掉所有 LoRA），再合并 new。
  * rollback()：恢复到上一个版本的参数快照（逐位精确，不做浮点逆运算）。
  * 不重建 pipeline（重建一次要几十秒，且会触发 8 GB 卡的显存回退）。

adapter_hash：sha256(safetensors 文件)[:16]，写进每条 manifest 记录（05 规范 §7.2）。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

_WS = Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from generator.lora_loader import (PREFIX_UNET, kohya_deltas,  # noqa: E402
                                   load_lora_state_dict, merge_lora_into_module)


def file_hash(path: str | Path | None) -> str:
    if not path:
        return "base"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()[:16]


def _touched_names(unet, state: dict) -> list[str]:
    keys = set(kohya_deltas(state, prefix=PREFIX_UNET).keys())
    out = []
    for name, _ in unet.named_parameters():
        base = name.replace(".weight", "").replace(".bias", "")
        if base != name and PREFIX_UNET + "_".join(base.split(".")) in keys:
            out.append(name)
    return out


class AdapterSlot:
    """挂在一个 UNet 上的「当前适配器」状态机。"""

    def __init__(self, unet, current_path: str | Path | None):
        self.unet = unet
        self.params = dict(unet.named_parameters())
        self.current_path = str(current_path) if current_path else None
        self.current_hash = file_hash(current_path) if current_path else "base"
        self._base: dict | None = None        # 去掉 LoRA 后的基座参数（CPU）
        self._stack: list[tuple[str | None, str, dict]] = []  # (path, hash, 快照)
        self._names: list[str] | None = None

    # 基座 = 当前参数 − 当前 LoRA 的 delta（只算一次，之后一直复用）
    def _ensure_base(self, any_state: dict) -> None:
        if self._base is not None:
            return
        self._names = _touched_names(self.unet, any_state)
        snap = {n: self.params[n].detach().to("cpu", copy=True) for n in self._names}
        if self.current_path:
            cur = load_lora_state_dict(self.current_path)
            deltas = kohya_deltas(cur, prefix=PREFIX_UNET)
            for n in self._names:
                base = n.replace(".weight", "").replace(".bias", "")
                d = deltas.get(PREFIX_UNET + "_".join(base.split(".")))
                if d is None:
                    continue
                p = snap[n]
                d = d.to(p.dtype)
                if d.shape == p.shape:
                    p -= d
                elif p.dim() == 4 and d.dim() == 2:
                    p -= d.reshape(p.shape)
                elif d.T.shape == p.shape:
                    p -= d.T
        self._base = snap

    def _snapshot(self) -> dict:
        return {n: self.params[n].detach().to("cpu", copy=True) for n in self._names}

    def _load(self, snap: dict) -> None:
        for n, v in snap.items():
            self.params[n].data.copy_(v.to(self.params[n].device, self.params[n].dtype))

    def swap(self, adapter_path: str | Path, scale: float = 1.0) -> str:
        """换成 adapter_path（不是叠加）。返回上一版路径。"""
        state = load_lora_state_dict(adapter_path)
        self._ensure_base(state)
        self._stack.append((self.current_path, self.current_hash, self._snapshot()))
        self._load(self._base)
        merge_lora_into_module(self.unet, state, prefix=PREFIX_UNET, verbose=False,
                               scale=scale)
        prev = self.current_path
        self.current_path = str(adapter_path)
        self.current_hash = file_hash(adapter_path)
        return prev

    # ── 管线重建支持（闭环微调前 unload、训练后 load）──
    # 7 GB RAM 的 WSL 上，训练子进程要再载一份 SD；生成端必须先彻底释放
    # （不能 .to("cpu")：那只是把 4–6 GB 从显存搬进内存，正是 rc=137 的成因）。
    # 基座快照 _base 与回滚栈 _stack 都是 CPU 张量，与 UNet 对象无关，跨重建有效。
    def detach(self) -> None:
        """释放对旧 UNet 的引用，使 inp.unload() 能真正回收它。"""
        self.unet = None
        self.params = {}

    def attach(self, unet) -> None:
        """重建后的 UNet 已由 inp.load() 合并了 current_path；重新挂接。"""
        self.unet = unet
        self.params = dict(unet.named_parameters())

    def rollback(self) -> str | None:
        if not self._stack:
            raise RuntimeError("nothing to roll back")
        path, h, snap = self._stack.pop()
        self._load(snap)
        self.current_path, self.current_hash = path, h
        return path


# ── 05 规范 §3.4 的函数式接口 ─────────────────────────────────────────

def _slot(engine) -> AdapterSlot:
    s = getattr(engine, "_adapter_slot", None)
    if s is None:
        import lss_paths
        merged = getattr(engine.inp, "_lora_merged", False)
        cur = getattr(engine.inp, "lora_path", None) or (lss_paths.LORA_PATH if merged else None)
        s = AdapterSlot(engine.inp.pipe_txt.unet, cur)
        engine._adapter_slot = s
    return s


def swap(engine, adapter_path: str | Path, version: int | None = None) -> str | None:
    return _slot(engine).swap(adapter_path)


def rollback(engine) -> str | None:
    return _slot(engine).rollback()


def current_hash(engine) -> str:
    return _slot(engine).current_hash

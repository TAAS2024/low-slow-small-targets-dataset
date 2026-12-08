#!/usr/bin/env python3
"""B/C 线闭环部件单元测试（CPU，不加载任何大模型）。05 规范 §9。"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "loop"))

from loop import router                                   # noqa: E402
from loop.router import FixAction, route, stage_of        # noqa: E402
from loop.heldout_guard import HeldoutGuard, CycleStat, GuardVerdict  # noqa: E402
from loop.ratchet import Ratchet, calibrate_theta_max     # noqa: E402
from loop import param_controller as PC                   # noqa: E402
from loop.fine_tuner import FineTuner, concat_adapters    # noqa: E402
from loop.weight_swap import AdapterSlot                  # noqa: E402

REAL_CODES = {
    "S6_RGB_LOW_QUALITY(brisque=73.3>45.0)": "V6",
    "S9_UNDETECTABLE (1/1 GT missed, IoU thr=0.5)": "V9",
    "lighting(KL=8.383)": "V7",
    "size(rel_err=0.6)": "V7",
    "A4_COLOR_CAST": "V4",
    "S4_RAW_NOT_DRONE(p=0.31)": "V4",
    "S8_POSITION_JUMP": "V8",
    "S1_SCHEMA": "V1",
}


# ── router ────────────────────────────────────────────────────────────
def test_router_real_codes_normalise():
    for c, st in REAL_CODES.items():
        assert stage_of(c) == st, c
    assert stage_of(None) == "PASS" and stage_of("PASS") == "PASS"


def test_router_s9_is_none_unless_large_target():
    c = "S9_UNDETECTABLE (1/1 GT missed)"
    assert route(c) == FixAction.NONE
    assert route(c, {"target_px": 20}) == FixAction.NONE
    assert route(c, {"target_px": 96}) == FixAction.PARAM


def test_router_unknown_and_pass():
    assert route("weird_code") == FixAction.NONE
    assert route(None) == FixAction.LORA_POSITIVE
    assert route("S6_RGB_LOW_QUALITY(x)") == FixAction.PARAM
    assert route("S6_RGB_LOW_QUALITY(x)", {"bg_brisque": 60}, bg_quality_thr=45) == FixAction.BACKGROUND
    assert route("lighting(KL=9)") == FixAction.CONDITION


def test_loop_driver_failure_mode_counts_real_codes():
    """回归：旧实现对真实码恒为 0（mode=failure 退化成均匀）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ld", WS / "experiments" / "bcd" / "loop_driver.py")
    ld = importlib.util.module_from_spec(spec); spec.loader.exec_module(ld)
    w = ld.uniform_weights()
    near, far = ld.STRATA[0], ld.STRATA[-1]
    hist = {near: {"S6_RGB_LOW_QUALITY(brisque=80>45)": 10}, far: {"S9_UNDETECTABLE (1/1)": 10}}
    out = ld.reallocate(w, {near: (0, 10), far: (0, 10)}, mode="failure", fail_hist=hist)
    assert out[near] > out[far] * 1.5


# ── heldout guard ─────────────────────────────────────────────────────
def _g(vin0, vh0, c0, vin1, vh1, c1):
    g = HeldoutGuard(delta=0.05, window=1, clip_eps=0.03)
    g.add(CycleStat(0, vin0, vh0, c0)); g.add(CycleStat(1, vin1, vh1, c1))
    return g.judge().verdict


def test_guard_three_verdicts():
    assert _g(.5, .5, .6, .6, .55, .62) == GuardVerdict.SAFE
    assert _g(.5, .5, .6, .6, .45, .50) == GuardVerdict.HACKING
    assert _g(.5, .5, .6, .52, .51, .60) == GuardVerdict.NEUTRAL
    assert _g(.5, .5, .6, .40, .45, .55) == GuardVerdict.REGRESS


def test_guard_boundaries_and_rollback_rule():
    assert _g(.5, .5, .6, .55, .5, .6) == GuardVerdict.NEUTRAL       # 恰好 δ 不算上升
    assert _g(.5, .5, .6, .56, .5, .6) == GuardVerdict.SAFE
    assert HeldoutGuard.must_rollback(type("D", (), {"verdict": GuardVerdict.HACKING})())
    assert not HeldoutGuard.must_rollback(type("D", (), {"verdict": GuardVerdict.SAFE})())


def test_guard_probe_is_not_in_phi():
    """探针记录不进 Φ：closed_loop_driver 只用 round 记录(r0)更新 π。静态检查源码。"""
    src = (WS / "experiments" / "bcd" / "closed_loop_driver.py").read_text()
    phi = src.split("# ⑦ Φ")[1].split("res[\"sec\"]")[0]
    assert "pr" not in phi.replace("per_stratum", "").replace("passed", "").replace("print", "")


# ── ratchet ───────────────────────────────────────────────────────────
T0 = {"brisque_thr": 45.0, "conf_thr": 0.25}
TM = {"brisque_thr": 40.0, "conf_thr": 0.30}


def test_ratchet_schedule_monotone():
    r = Ratchet(T0, TM, k1=1, k2=3)
    seq = [r.step(k, 0.6 if k else None) for k in range(6)]
    b = [s["brisque_thr"] for s in seq]; c = [s["conf_thr"] for s in seq]
    assert b == sorted(b, reverse=True) and c == sorted(c)
    assert b[0] == 45.0 and b[-1] == 40.0 and abs(b[2] - 42.5) < 1e-9


def test_ratchet_collapse_guard_and_stall():
    r = Ratchet(T0, TM, k1=0, k2=2)
    r.step(0, None); r.step(1, 0.5); t2 = r.step(2, 0.05)          # 崩溃 → 回退
    assert r.history[-1]["event"] == "collapse_rollback"
    assert t2["brisque_thr"] >= 42.5
    r.step(3, 0.05)
    assert r.stalled


def test_ratchet_rejects_looser_max():
    with pytest.raises(ValueError):
        Ratchet(T0, {"brisque_thr": 50.0, "conf_thr": 0.3})


def test_calibrate_theta_max():
    sc = [{"brisque": b} for b in range(10, 46)]
    tm = calibrate_theta_max(sc, {"brisque_thr": 45.0}, floor_rate=0.05)
    assert 10 < tm["brisque_thr"] < 45


# ── param controller ──────────────────────────────────────────────────
def test_param_controller_lowers_and_reverts():
    s = PC.ParamState()
    recs = [{"distance": 30, "fix_action": "param"}] * 5 + [{"distance": 30, "fix_action": "lora_positive"}] * 5 \
        + [{"distance": 180, "fix_action": "none"}] * 10
    PC.update(s, recs, [30, 180])
    assert s.strength(30) == PC.STRENGTH_LADDER[1] and s.strength(180) == PC.STRENGTH_LADDER[0]
    worse = [{"distance": 30, "fix_action": "param"}] * 9 + [{"distance": 30, "fix_action": "lora_positive"}]
    PC.update(s, worse, [30, 180])
    assert s.strength(30) == PC.STRENGTH_LADDER[0]          # 撤销


def test_param_controller_bg_exclude_and_no_enhance_knobs():
    s = PC.ParamState()
    PC.update(s, [{"distance": 30, "fix_action": "background", "background": "x.jpg"}], [30])
    assert s.bg_exclude == ["x.jpg"]
    assert max(PC.STRENGTH_LADDER) == 0.65                # 不允许超过 V23 默认（不加强重绘）


# ── fine tuner ────────────────────────────────────────────────────────
def _kohya(path, mods, r, alpha, seed):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)
    st = {}
    for m, (o, i) in mods.items():
        st[f"{m}.lora_down.weight"] = torch.randn(r, i, generator=g).half()
        st[f"{m}.lora_up.weight"] = torch.randn(o, r, generator=g).half()
        st[f"{m}.alpha"] = torch.tensor(float(alpha)).half()
    save_file(st, str(path))


def test_concat_adapters_equals_sum():
    from generator.lora_loader import kohya_deltas, load_lora_state_dict
    with tempfile.TemporaryDirectory() as d:
        mods = {"lora_unet_a_to_q": (16, 12), "lora_unet_b_to_k": (8, 8)}
        _kohya(f"{d}/a.safetensors", mods, 8, 4, 0)
        _kohya(f"{d}/b.safetensors", {"lora_unet_a_to_q": (16, 12)}, 4, 4, 1)
        concat_adapters(f"{d}/a.safetensors", f"{d}/b.safetensors", f"{d}/c.safetensors")
        A, B, C = (kohya_deltas(load_lora_state_dict(f"{d}/{x}.safetensors")) for x in "abc")
        assert torch.allclose(C["lora_unet_a_to_q"], A["lora_unet_a_to_q"] + B["lora_unet_a_to_q"], atol=2e-2, rtol=2e-2)
        assert torch.allclose(C["lora_unet_b_to_k"], A["lora_unet_b_to_k"], atol=2e-2, rtol=2e-2)


def test_finetuner_gates():
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "r.png"; raw.write_bytes(b"x")
        ft = FineTuner("base.safetensors", d, min_pos=2)
        assert not ft.ready()                                                      # 空池不触发
        assert not ft.offer({"passed": False}, raw, "p")                           # 失败样本不进
        assert not ft.offer({"passed": True, "fix_action": "none"}, raw, "p")     # 非正样本动作
        assert not ft.offer({"passed": True, "clip_drone": 0.1}, raw, "p")         # 裁判不通过
        assert not ft.offer({"passed": True, "raw_gate_log": [{"ok": False}]}, raw, "p")
        assert ft.offer({"passed": True, "gen_seed_used": 1, "distance": 30, "clip_drone": .9}, raw, "p")
        assert not ft.offer({"passed": True, "gen_seed_used": 1, "distance": 30}, raw, "p")  # 去重
        assert ft.offer({"passed": True, "gen_seed_used": 2, "distance": 180}, raw, "p")
        assert ft.ready() and len(ft.collect()) == 2


# ── weight swap ───────────────────────────────────────────────────────
class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Module(); self.a.to_q = torch.nn.Linear(12, 16, bias=False)
        self.b = torch.nn.Module(); self.b.to_k = torch.nn.Linear(8, 8, bias=False)


def test_weight_swap_roundtrip():
    from generator.lora_loader import merge_lora_into_unet
    with tempfile.TemporaryDirectory() as d:
        mods = {"lora_unet_a_to_q": (16, 12), "lora_unet_b_to_k": (8, 8)}
        _kohya(f"{d}/v0.safetensors", mods, 8, 4, 0); _kohya(f"{d}/v1.safetensors", mods, 8, 4, 1); _kohya(f"{d}/v2.safetensors", mods, 8, 4, 2)
        m = _Tiny().half()
        base = {n: p.detach().clone() for n, p in m.named_parameters()}
        merge_lora_into_unet(m, f"{d}/v0.safetensors", verbose=False)
        v0 = {n: p.detach().clone() for n, p in m.named_parameters()}
        slot = AdapterSlot(m, f"{d}/v0.safetensors")
        slot.swap(f"{d}/v1.safetensors")
        ref = _Tiny().half(); ref.load_state_dict(base); merge_lora_into_unet(ref, f"{d}/v1.safetensors", verbose=False)
        for (n, p), (_, q) in zip(m.named_parameters(), ref.named_parameters()):
            assert torch.allclose(p, q, atol=5e-2), n                     # ① 用的是新权重（非叠加）
        h1 = slot.current_hash
        slot.swap(f"{d}/v2.safetensors"); slot.rollback()
        assert slot.current_hash == h1                                     # ③ 连续 swap 不泄漏
        slot.rollback()
        for n, p in m.named_parameters():
            assert torch.equal(p, v0[n]), n                                # ② 逐位还原


def test_weight_swap_survives_pipeline_rebuild():
    """闭环微调前 inp.unload()、训练后 inp.load() 重建 UNet（12-02 修 rc=137）：
    detach/attach 之后 swap 与 rollback 仍须作用在**新** UNet 上、逐位正确。"""
    from generator.lora_loader import merge_lora_into_unet
    with tempfile.TemporaryDirectory() as d:
        mods = {"lora_unet_a_to_q": (16, 12), "lora_unet_b_to_k": (8, 8)}
        _kohya(f"{d}/v0.safetensors", mods, 8, 4, 0); _kohya(f"{d}/v1.safetensors", mods, 8, 4, 1)
        base = _Tiny().half(); base_sd = {n: p.detach().clone() for n, p in base.named_parameters()}
        m = _Tiny().half(); m.load_state_dict(base_sd)
        merge_lora_into_unet(m, f"{d}/v0.safetensors", verbose=False)
        slot = AdapterSlot(m, f"{d}/v0.safetensors")
        slot.swap(f"{d}/v1.safetensors"); slot.rollback()                  # 建好 _base 快照
        slot.detach(); del m                                               # 模拟 unload
        assert slot.unet is None and slot.params == {}
        m2 = _Tiny().half(); m2.load_state_dict(base_sd)                   # 模拟 load(lora_path=v0)
        merge_lora_into_unet(m2, f"{d}/v0.safetensors", verbose=False)
        v0 = {n: p.detach().clone() for n, p in m2.named_parameters()}
        slot.attach(m2)
        slot.swap(f"{d}/v1.safetensors")
        ref = _Tiny().half(); ref.load_state_dict(base_sd); merge_lora_into_unet(ref, f"{d}/v1.safetensors", verbose=False)
        for (n, p), (_, q) in zip(m2.named_parameters(), ref.named_parameters()):
            assert torch.allclose(p, q, atol=5e-2), n                      # 新 UNet 上换权重正确
        slot.rollback()
        for n, p in m2.named_parameters():
            assert torch.equal(p, v0[n]), n                                # 新 UNet 上逐位回滚


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

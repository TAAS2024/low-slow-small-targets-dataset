"""
v4_raw_gate.py — V4 适配器原图闸门（把 V4 真正接进运行管线，断裂点 D4）
=====================================================================
诊断依据（experiments/bcd/_reports/lora_diag/out_B_A1_stages.png）：
  LoRA 的 512² 原图就有一部分「不像」—— 画面里混入手机/圆筒等杂物、
  白色长条机臂、像飞机机翼的外形；rembg 会把杂物一起抠出来贴进场景。
  这些在合成之后已无法补救，而在原图阶段判掉只需重跑一次 txt2img（~2 s）。

两项检查（短路求值，码前缀 S4_ → stage_of() 规范化为 V4）
  1. S4_RAW_FRAGMENTED  rembg 前景最大连通域占比 < frag_min（混入杂物）
                        或前景面积占画布比例超出 [area_min, area_max]
  2. S4_RAW_NOT_DRONE   CLIP ViT-B/32 零样本 P(drone) < clip_min
                        （对照类：飞机 / 鸟 / 手机 / 玩具车 / 文字 / 风筝 / 气球）

注意独立性：held-out guard 用的是 CLIP ViT-L/14、且只看**最终合成图**的目标区；
本闸门用 ViT-B/32、只看**白底原图**。二者同族但输入与模型不同，报告里须如实写明。

本模块属于 validator/：不 import loop/ 或 experiments/（05 规范 §2）。
生成端不 import 本模块 —— 由实验层构造好后作为 callable 注入
LoraInpainterV7.raw_gate（生成端看不到判据实现）。
"""
from __future__ import annotations

import numpy as np

LABELS = [
    ("drone", "a product photo of a small quadcopter drone with four propellers"),
    ("airplane", "a product photo of an airplane"),
    ("bird", "a photo of a bird"),
    ("phone", "a photo of a smartphone"),
    ("toy", "a photo of a toy car"),
    ("text", "a picture of text and logos"),
    ("kite", "a photo of a kite"),
    ("balloon", "a photo of a balloon"),
]


class RawGate:
    def __init__(self, clip_model=None, clip_processor=None, device: str = "cuda",
                 clip_min: float = 0.60, frag_min: float = 0.90,
                 area_min: float = 0.04, area_max: float = 0.75):
        self.model, self.proc = clip_model, clip_processor
        self.device = device
        self.clip_min, self.frag_min = float(clip_min), float(frag_min)
        self.area_min, self.area_max = float(area_min), float(area_max)
        self._text = None
        self.stats = {"calls": 0, "fail": {}}

    @classmethod
    def from_pretrained(cls, name: str = "openai/clip-vit-base-patch32", **kw):
        from transformers import CLIPModel, CLIPProcessor
        import torch
        dev = kw.pop("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if dev.startswith("cuda") else torch.float32
        # 常驻 CPU，判定时临时上卡（见 HeldoutJudge 的显存说明）
        m = CLIPModel.from_pretrained(name, dtype=dtype, local_files_only=True).eval()
        return cls(m, CLIPProcessor.from_pretrained(name, local_files_only=True),
                   device=dev, **kw)

    # -- 1. 形状 / 杂物 --------------------------------------------------
    def check_shape(self, rgba) -> tuple[bool, str | None, dict]:
        import cv2
        a = np.asarray(rgba)
        if a.ndim != 3 or a.shape[-1] != 4:
            return False, "S4_RAW_EMPTY(no alpha)", {}
        m = (a[..., 3] > 64).astype(np.uint8)
        area = float(m.mean())
        if m.sum() == 0:
            return False, "S4_RAW_EMPTY", {"area": 0.0}
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        sizes = st[1:, cv2.CC_STAT_AREA]
        frag = float(sizes.max() / max(1, sizes.sum()))
        info = {"area": round(area, 4), "largest_cc": round(frag, 4), "n_cc": int(n - 1)}
        if frag < self.frag_min:
            return False, f"S4_RAW_FRAGMENTED(largest_cc={frag:.2f})", info
        if not (self.area_min <= area <= self.area_max):
            return False, f"S4_RAW_FRAGMENTED(area={area:.2f})", info
        return True, None, info

    # -- 2. 像不像无人机 -------------------------------------------------
    def clip_drone(self, img_rgb) -> float:
        import torch
        from PIL import Image
        if self.model is None:
            return 1.0
        im = img_rgb if isinstance(img_rgb, Image.Image) else Image.fromarray(np.asarray(img_rgb))
        self.model.to(self.device)
        try:
            with torch.no_grad():
                if self._text is None:
                    t = self.proc(text=[p for _, p in LABELS], return_tensors="pt",
                                  padding=True).to(self.device)
                    te = self.model.get_text_features(**t)
                    self._text = (te / te.norm(dim=-1, keepdim=True)).float().cpu()
                px = self.proc(images=[im.convert("RGB")], return_tensors="pt")["pixel_values"].to(
                    self.device, self.model.dtype)
                ie = self.model.get_image_features(pixel_values=px)
                ie = (ie / ie.norm(dim=-1, keepdim=True)).float().cpu()
        finally:
            if self.device.startswith("cuda"):
                self.model.to("cpu")
                torch.cuda.empty_cache()
        p = (100.0 * ie @ self._text.T).softmax(-1)[0]
        return float(p[0])

    def __call__(self, drone_full, drone_rgba) -> tuple[bool, str | None]:
        """生成端注入接口：返回 (通过?, 失败码)。"""
        self.stats["calls"] += 1
        if drone_rgba is None:
            code = "S4_RAW_EMPTY"
        else:
            ok, code, _ = self.check_shape(drone_rgba)
            if ok:
                # 白底上的抠图判 CLIP（去掉 LoRA 画进去的地面/杂物背景）
                from PIL import Image
                rgba = drone_rgba if isinstance(drone_rgba, Image.Image) else Image.fromarray(np.asarray(drone_rgba))
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, (0, 0), rgba)
                p = self.clip_drone(bg)
                code = None if p >= self.clip_min else f"S4_RAW_NOT_DRONE(p={p:.2f})"
        if code:
            key = code.split("(")[0]
            self.stats["fail"][key] = self.stats["fail"].get(key, 0) + 1
            return False, code
        return True, None

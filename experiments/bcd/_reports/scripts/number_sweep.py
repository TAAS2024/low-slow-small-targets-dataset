#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数字词表对撞：论文正文里每个数字是否出现在「产物可推导集合」中。

不是判定器，是筛子 —— 未命中的项进入人工复核清单（可能是派生值、常量、
或文献引用、或年份等非实验数字）。
"""
import json, re, sys
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

REPO = Path(sys.argv[1]).resolve()
BODY = Path(sys.argv[2]).read_text()

def rnd(x, n):
    q = Decimal("1." + "0"*n) if n else Decimal("1")
    try:
        return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))
    except Exception:
        return None

# ---- 1. 收集所有产物里的叶子数值，按 0..4 位生成候选字符串 ----
cands = set()
def walk(o):
    if isinstance(o, dict):
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
    elif isinstance(o, bool):
        walk(int(o))
    elif isinstance(o, (int, float)):
        for n in range(0, 5):
            s = rnd(o, n)
            if s is not None:
                cands.add(s)
                cands.add(s.lstrip("-"))
                if s.endswith(".0"): cands.add(s[:-2])

for p in REPO.rglob("*.json"):
    if p.stat().st_size > 8_000_000: continue
    try: walk(json.loads(p.read_text()))
    except Exception: pass
for p in REPO.rglob("*.md"):
    pass

# 计数/比率类派生：pct 形式
extra = set()
for c in list(cands):
    try:
        v = float(c)
    except Exception:
        continue
    extra.add(f"{v*100:.1f}%"); extra.add(f"{v*100:.0f}%"); extra.add(f"{v*100:.2f}%")
cands |= extra

print(f"候选数字字符串 {len(cands)} 个")

# ---- 2. 抽正文数字 ----
NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")
hits, misses = 0, []
seen = set()
for para in BODY.split("\n"):
    if not para.strip(): continue
    m0 = re.match(r"^\[(\d+)\]", para)
    idx = m0.group(1) if m0 else "?"
    text = para[m0.end():] if m0 else para
    for m in NUM.finditer(text):
        tok = m.group(0)
        if tok in seen: continue
        if tok in cands:
            hits += 1
        else:
            seen.add(tok)
            a = max(0, m.start()-70); b = min(len(text), m.end()+70)
            misses.append((idx, tok, text[a:b].replace("\n", " ")))

print(f"命中 {hits} 个不同数字串")
print(f"\n未命中 {len(misses)} 个 —— 逐条复核：")
for idx, tok, ctx in misses:
    print(f"  [{idx}] {tok:>12}  … {ctx} …")

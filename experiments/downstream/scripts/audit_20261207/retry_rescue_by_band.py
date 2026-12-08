# 重算重试救回率（按失败阶段、距离段）；在 bcd/ 目录下运行
import json
from pathlib import Path
from collections import defaultdict
def band(d): return 0 if d<=40 else 1 if d<=75 else 2 if d<=120 else 3
def st(c):
    if not c: return "PASS"
    h=c.split("_")[0].upper(); return "V"+h[1] if len(h)==2 and h[1].isdigit() else "V7"
for arms in [["out_B_A2_v2"],["out_B_A2_v2","out_B_A3_v2","out_B_A2_failure","out_B_A2U_v3"]]:
    tot=defaultdict(lambda:[0,0]); byd=defaultdict(lambda:[0,0])
    for a in arms:
        for c in sorted(Path(a).glob("cycle_*")):
            gg=defaultdict(list)
            for l in open(c/"scored.jsonl"):
                r=json.loads(l); gg[r["gid"]].append(r)
            for L in gg.values():
                L.sort(key=lambda r:r["round"])
                for p,n in zip(L,L[1:]):
                    s=st(p["failure_code"]); tot[s][1]+=1; tot[s][0]+=n["passed"]
                    if s=="V9": b=band(p["distance"]); byd[b][1]+=1; byd[b][0]+=n["passed"]
    print(arms,{k:f"{v[0]}/{v[1]}" for k,v in tot.items()},{k:f"{v[0]}/{v[1]}" for k,v in sorted(byd.items())})

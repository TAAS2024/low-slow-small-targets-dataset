import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve())); sys.path.insert(0,str(Path('../..').resolve()))
import loop_driver  # sets paths
from eval_core import brisque_score
from PIL import Image
rows=[]
for d in sorted(Path("out_B_A2_v2").glob("cycle_*")):
    rows+=[dict(json.loads(l),_d=d) for l in open(d/"scored.jsonl")]
rows=[r for r in rows if r["round"]==0]
bg=[];fn=[];v6=[]
for r in rows:
    p=r["_d"]/"samples"/r["sample_id"]
    if not (p/"bg.png").exists(): continue
    b=brisque_score(np.array(Image.open(p/"bg.png").convert("RGB")))
    bg.append(b); fn.append(r["brisque"]); v6.append((r["failure_code"] or "").upper().startswith(("S6","V6")))
bg=np.array(bg,float);fn=np.array(fn,float);v6=np.array(v6)
ok=~np.isnan(bg)&~np.isnan(fn)
print("n",len(bg),"r",np.corrcoef(bg[ok],fn[ok])[0,1])
pred=bg>45
print("V6",v6.sum(),"TP",(pred&v6).sum(),"FP",(pred&~v6).sum(),"FN",(~pred&v6).sum())

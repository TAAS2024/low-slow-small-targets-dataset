import sys, numpy as np
from pathlib import Path
sys.path.insert(0,".")
from eval_v2 import OUT, ap50
import eval_v2

BINS=[("tiny",0,16),("small",16,24),("medium",24,32),("large",32,1e9)]
def load(d, tag):
    z=np.load(Path("..")/d/f"{tag}.npz")
    return {k:z[k] for k in ["score","tp","vid","gt_vid","gt_s640","det_gt","det_s640"]}

def strata_ap(Z, lo, hi, dense=False):
    gs=Z["gt_s640"]; dg=Z["det_gt"]; ds=Z["det_s640"]; sc=Z["score"]
    if dense:
        inS=(ds>=lo)&(ds<hi); n_gt=int(inS.sum())
        if n_gt==0: return None
        s=sc; t=inS
    else:
        inS=(gs>=lo)&(gs<hi); n_gt=int(inS.sum())
        if n_gt==0: return None
        m_other=(dg>=0)&~inS[dg] if dg.size else np.zeros(len(sc),bool)
        keep=~m_other
        s=sc[keep]; t=(dg[keep]>=0)&inS[dg[keep]]
    return ap50(s,t,n_gt)

for dname,dlabel in [("eval_v2","AntiUAV"),("eval_dut","DUT")]:
    print(f"\n{'='*70}\n{dlabel}  A2GR vs A2nf 分尺寸档 AP50（GT 短边@640）")
    print(f"{'档':<8}{'n_gt':>7}{'A2nf':>9}{'A2GR':>9}{'Δ':>9}   逐seed")
    for name,lo,hi in BINS:
        rows={}
        for arm in ["A2nf","A2GR"]:
            vals=[]
            for s in [0,1,2]:
                try: Z=load(dname,f"{arm}_s{s}_last")
                except FileNotFoundError: vals.append(None); continue
                vals.append(strata_ap(Z,lo,hi))
            rows[arm]=vals
        if any(v is None for v in rows["A2nf"]): continue
        a=np.array([v for v in rows["A2nf"] if v is not None]); b=np.array([v for v in rows["A2GR"] if v is not None])
        # n_gt 用 s0
        Z0=load(dname,"A2nf_s0_last"); n_gt=int(((Z0["gt_s640"]>=lo)&(Z0["gt_s640"]<hi)).sum())
        print(f"{name:<8}{n_gt:>7}{a.mean():>9.4f}{b.mean():>9.4f}{b.mean()-a.mean():>+9.4f}   nf{np.round(a,3)} gr{np.round(b,3)}")

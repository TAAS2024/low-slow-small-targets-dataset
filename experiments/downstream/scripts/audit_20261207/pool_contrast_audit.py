import json,numpy as np
from PIL import Image
from pathlib import Path
m=json.load(open("data/syn/pool/manifest.json")); s=m["samples"] if isinstance(m,dict) else m
root=Path("data/syn/pool")
res={"PASS":[], "V9":[], "V6":[]}
for x in s:
    st=x["stage"] if x["stage"] in res else None
    if not st: continue
    p=Path(x["image"]); p=p if p.is_absolute() else root/p
    if not p.exists(): p=root/Path(x["image"]).name
    g=np.asarray(Image.open(p).convert("L"),float)/255
    x0,y0,x1,y1=[int(round(v)) for v in x["bbox_px"]]
    w,h=x1-x0,y1-y0; pad=max(w,h)
    X0,Y0=max(0,x0-pad),max(0,y0-pad); X1,Y1=min(g.shape[1],x1+pad),min(g.shape[0],y1+pad)
    reg=g[Y0:Y1,X0:X1].copy(); inn=g[y0:y1,x0:x1]
    mask=np.ones_like(reg,bool); mask[y0-Y0:y1-Y0,x0-X0:x1-X0]=False; ring=reg[mask]
    a=abs(inn.mean()-ring.mean())/(ring.std()+1e-6)   # z-contrast
    b=abs(inn.mean()-ring.mean())/(ring.mean()+1e-6)  # weber
    c=(reg.max()-reg.min())                           # range
    d=inn.std()/(ring.std()+1e-6)
    res[st].append((a,b,c,d))
out={}
for k,v in res.items():
    v=np.array(v); med=np.median(v,0); out[k]={"n":len(v),"z_contrast_median":round(float(med[0]),3),"weber_median":round(float(med[1]),3),"std_ratio_median":round(float(med[3]),3)}
    print(k,out[k])
out["definition"]="z = |mean(box) - mean(ring)| / std(ring); ring = box dilated by max(w,h) minus box; grayscale [0,1]"
json.dump(out,open("eval_v2/pool_contrast_audit.json","w"),indent=1)

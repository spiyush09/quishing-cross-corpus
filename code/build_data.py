"""Build balanced URL sets from three public corpora and render them as QR images.
URLs are only encoded as strings; no URL is ever visited."""
import json, numpy as np, pandas as pd, qrcode
from PIL import Image
RAW="/tmp/urls/"; OUT="/home/claude/quishing_study/data/"
N=3000; MAXLEN=200; IMG=64; RNG=np.random.default_rng(2026)

def clean(s):
    s=pd.Series(s).astype(str).str.strip()
    s=s[s.str.contains("://") & (s.str.len()<=MAXLEN) & s.map(lambda x: x.isascii())]
    return s.drop_duplicates()

phi=pd.read_csv(RAW+"phiusiil.csv",usecols=["URL","label"],encoding="utf-8-sig")
src={
 "PHI":(clean(phi[phi.label==1].URL), clean(phi[phi.label==0].URL)),        # PhiUSIIL: 1=legitimate, 0=phishing
 "PDD":(clean(json.load(open(RAW+"pdd_legit.json"))), clean(json.load(open(RAW+"pdd_phish.json")))),
 "MIX":(clean(pd.read_csv(RAW+"iscx_benign.csv",header=None)[0]), clean(pd.read_csv(RAW+"pdb_active.txt",header=None,sep="\t")[0])),
}
# remove any URL that appears in more than one corpus (prevents train/test leakage across datasets)
allu=pd.concat([pd.Series(list(set(b)|set(p))).to_frame("u").assign(s=k) for k,(b,p) in src.items()])
shared=set(allu.u[allu.u.duplicated(keep=False)])
print("URLs shared between corpora, removed:",len(shared))
render_cfg={"R1":dict(ecc=qrcode.constants.ERROR_CORRECT_M,box=10,border=4),
            "R2":dict(ecc=qrcode.constants.ERROR_CORRECT_L,box=1,border=0),
            "R3":dict(ecc=qrcode.constants.ERROR_CORRECT_H,box=6,border=2)}
def render(url,cfg):
    q=qrcode.QRCode(error_correction=cfg["ecc"],box_size=cfg["box"],border=cfg["border"])
    q.add_data(url); q.make(fit=True)
    im=q.make_image().get_image().convert("L").resize((IMG,IMG),Image.BILINEAR)
    return np.asarray(im,dtype=np.uint8), q.version
rows=[]; avail={}
for k,(b,p) in src.items():
    b=b[~b.isin(shared)]; p=p[~p.isin(shared)]; avail[k]=(len(b),len(p))
    for lab,s in ((0,b),(1,p)):
        for u in s.sample(N,random_state=int(RNG.integers(1e9))): rows.append((k,lab,u))
df=pd.DataFrame(rows,columns=["source","label","url"])
df["length"]=df.url.str.len(); df["https"]=df.url.str.startswith("https").astype(int)
print("available after cleaning (benign, phishing):",avail)
for r,cfg in render_cfg.items():
    imgs=[];vers=[]
    for u in df.url:
        a,v=render(u,cfg); imgs.append(a); vers.append(v)
    np.save(OUT+f"images_{r}.npy",np.stack(imgs)); df[f"version_{r}"]=vers
    print(r,"done",flush=True)
df.to_csv(OUT+"urls.csv",index=False)
json.dump({"available":avail,"shared_removed":len(shared),"N_per_class":N,"max_len":MAXLEN},open(OUT+"build_info.json","w"))
print(df.groupby(["source","label"])[["length","https","version_R1"]].agg(["median","mean"]).round(2))

"""E5: add the Trad & Chehab (TC) dataset as a fourth corpus. Our three corpora are re-rendered
in TC's format (version 13, ECC L, box 1, border 0, 69x69) so that only the URL source differs."""
import numpy as np, pandas as pd, qrcode, time
from PIL import Image
import torch
exec(open("run_experiments.py").read().split("cross, render, feat")[0].replace('IM = {r: np.load(D + f"images_{r}.npy").astype(np.float32) / 255.0 for r in RENDERS}','IM = {}'))
D2="/tmp/trad_data/"; t1=time.time()
def to64(a): return np.asarray(Image.fromarray(a).resize((64,64),Image.BILINEAR),dtype=np.float32)/255.0
# TC corpus: decoded rows only, balanced 3000/class
X=np.load(D2+"X.npy"); dec=pd.read_csv(D2+"decoded.csv"); dec["url"]=dec.url.fillna("")
ok=np.where(dec.ok.values)[0]; rng=np.random.default_rng(2026)
pick=np.concatenate([rng.choice(ok[dec.label.values[ok]==l],3000,replace=False) for l in (0,1)])
tc=pd.DataFrame({"source":"TC","label":dec.label.values[pick],"url":dec.url.values[pick]})
tc_img=np.stack([to64((X[i]*255).astype(np.uint8)) for i in pick])
# re-render our corpora in TC style
ours=pd.read_csv(D+"urls.csv")[["source","label","url"]]
def tc_render(u):
    q=qrcode.QRCode(version=13,error_correction=qrcode.constants.ERROR_CORRECT_L,box_size=1,border=0)
    q.add_data(u); q.make(fit=False)
    return to64(np.asarray(q.make_image().get_image().convert("L"),dtype=np.uint8))
ours_img=np.stack([tc_render(u) for u in ours.url])
log("rendered",ours_img.shape)
df=pd.concat([ours,tc],ignore_index=True); df["length"]=df.url.str.len()
IMG_TC=np.concatenate([ours_img,tc_img])
np.save(D+"images_TCstyle.npy",(IMG_TC*255).astype(np.uint8)); df.to_csv(D+"urls_with_tc.csv",index=False)
S4=["PHI","PDD","MIX","TC"]
pfx=lambda s: s.str.replace(r"^[a-z]+://","",regex=True).str[:12]   # prefix after removing scheme, so TC is comparable
def prefix_model(idx,seed):
    v=TfidfVectorizer(analyzer="char",ngram_range=(1,4)); lr=LogisticRegression(max_iter=2000).fit(v.fit_transform(pfx(df.url.iloc[idx])),df.label.values[idx])
    return lambda ix: lr.predict_proba(v.transform(pfx(df.url.iloc[ix])))[:,1]
rows=[]; mrows=[]
for seed in SEEDS:
    sp={s:split_idx(df.index[df.source==s].values, df.label.values[df.index[df.source==s].values], seed) for s in S4}
    for name,tr_f in (("Length only",feat_model(["length"])),("Prefix only (no scheme)",prefix_model)):
        for s in S4:
            f=tr_f(sp[s][0],seed)
            for t in S4: te=sp[t][2]; rows.append(dict(model=name,train_on=s,test_on=t,seed=seed,**metrics(df.label.values[te],f(te))))
    for mname,trainer in IMAGE_MODELS.items():
        for s in S4:
            tr,va,te=sp[s]
            f=trainer(IMG_TC[tr],df.label.values[tr],IMG_TC[va],df.label.values[va],seed)
            for t in S4: tt=sp[t][2]; rows.append(dict(model=mname,train_on=s,test_on=t,seed=seed,**metrics(df.label.values[tt],f(IMG_TC[tt]))))
            if s=="TC":
                mtr,mva,mte=length_matched(tr,seed),length_matched(va,seed),length_matched(te,seed)
                g=trainer(IMG_TC[mtr],df.label.values[mtr],IMG_TC[mva],df.label.values[mva],seed)
                mrows.append(dict(model=mname,variant="original",n_train=len(tr),n_test=len(te),**metrics(df.label.values[te],f(IMG_TC[te])),seed=seed))
                mrows.append(dict(model=mname,variant="length-matched",n_train=len(mtr),n_test=len(mte),**metrics(df.label.values[mte],g(IMG_TC[mte])),seed=seed))
                if mname=="CNN":
                    for nm,tf in (("Length only",feat_model(["length"])),("Prefix only (no scheme)",prefix_model)):
                        h=tf(mtr,seed); mrows.append(dict(model=nm,variant="length-matched",n_train=len(mtr),n_test=len(mte),**metrics(df.label.values[mte],h(mte)),seed=seed))
            log("seed",seed,mname,s)
pd.DataFrame(rows).to_csv(R+"tc_cross.csv",index=False); pd.DataFrame(mrows).to_csv(R+"tc_matched.csv",index=False)
log("all done")

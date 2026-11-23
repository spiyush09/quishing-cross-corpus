import pandas as pd, numpy as np, json
R="results/"; O="/home/claude/quishing_paper/"; S=["PHI","PDD","MIX"]
NAME={"PHI":"PhiUSIIL","PDD":"Sahingoz","MIX":"ISCX+PhDB"}
st=pd.read_csv(R+"corpus_stats.csv"); info=json.load(open("data/build_info.json"))
rows=[]
for s in S:
    b=st[(st.source==s)&(st.label==0)].iloc[0]; p=st[(st.source==s)&(st.label==1)].iloc[0]
    rows.append(f"{NAME[s]} & {int(b.len_median)} / {int(p.len_median)} & {100*b.https:.0f} / {100*p.https:.0f} & {100*b.www:.0f} / {100*p.www:.0f} & {int(b.version_median)} / {int(p.version_median)} \\\\")
open(O+"tab_corpus.tex","w").write("\n".join(rows))
cross=pd.read_csv(R+"cross.csv"); feat=pd.read_csv(R+"features.csv"); pre=pd.read_csv(R+"prefix.csv")
pre_o=pre[pre.test=="original"].drop(columns="test")
allm=pd.concat([cross,feat,pre_o]); allm["setting"]=np.where(allm.train_on==allm.test_on,"Within","Cross")
lab={"CNN":"CNN (image)","RF":"RF (image)","Version only":"QR version only","Length only":"URL length only",
     "Prefix only (first 12 chars)":"URL prefix only","URL text (char n-gram)":"Full URL text"}
rows=[]
for m in ["CNN","RF","Version only","Length only","Prefix only (first 12 chars)","URL text (char n-gram)"]:
    d=allm[allm.model==m]
    w=d[d.setting=="Within"]; c=d[d.setting=="Cross"]
    for nm,g in (("Within",w),("Cross",c)):
        acc=g.accuracy.mean() if "accuracy" in g and g.accuracy.notna().all() else np.nan
        f1=g.f1.mean() if "f1" in g and g.f1.notna().all() else np.nan
        cell=lambda x: "--" if np.isnan(x) else f"{x:.3f}"
        rows.append(f"{lab[m] if nm=='Within' else ''} & {nm} & {cell(acc)} & {cell(f1)} & {g.roc_auc.mean():.3f} \\\\")
    if m in ("RF","Prefix only (first 12 chars)"): rows.append("\\midrule")
open(O+"tab_avg.tex","w").write("\n".join(rows))
rd=pd.read_csv(R+"render.csv"); g=rd.groupby(["model","source","test_render"])[["accuracy","roc_auc"]].mean()
rows=[]
for m in ("CNN","RF"):
    for s in S:
        cells=[f"{g.loc[(m,s,r),'accuracy']:.2f} / {g.loc[(m,s,r),'roc_auc']:.2f}" for r in ("R1","R2","R3")]
        rows.append(f"{m if s=='PHI' else ''} & {NAME[s]} & "+" & ".join(cells)+" \\\\")
    if m=="CNN": rows.append("\\midrule")
open(O+"tab_render.tex","w").write("\n".join(rows))
mt=pd.read_csv(R+"matched.csv"); pm=pre[pre.test=="length-matched"]; po=pre[(pre.test=="original")&(pre.train_on==pre.test_on)]
sz=pd.read_csv(R+"matched_sizes.csv").groupby("source").mean()
def ms(x): return f"{x.mean():.3f}\\,$\\pm$\\,{x.std():.3f}"
rows=[]
for s in S:
    r=[NAME[s], f"{int(round(sz.loc[s,'train_matched']))} / {int(round(sz.loc[s,'test_matched']))}"]
    for m in ("Length only","CNN","RF"):
        if m=="Length only":
            o=feat[(feat.model==m)&(feat.train_on==s)&(feat.test_on==s)].roc_auc
        else:
            o=mt[(mt.model==m)&(mt.source==s)&(mt.variant=="original")].roc_auc
        x=mt[(mt.model==m)&(mt.source==s)&(mt.variant=="length-matched")].roc_auc
        r.append(f"{o.mean():.3f} $\\rightarrow$ {x.mean():.3f}")
    r.append(f"{po[po.train_on==s].roc_auc.mean():.3f} $\\rightarrow$ {pm[pm.train_on==s].roc_auc.mean():.3f}")
    rows.append(" & ".join(r)+" \\\\")
open(O+"tab_matched.tex","w").write("\n".join(rows))
for f in ("tab_corpus","tab_avg","tab_render","tab_matched"): print("==",f); print(open(O+f+".tex").read())
# numbers for prose
print(mt[mt.variant=="length-matched"].groupby(["model","source"]).roc_auc.agg(["mean","std"]).round(3))
print(info)
c=allm[allm.model.isin(["CNN","RF"])]
print(c.groupby(["model","train_on","test_on"])[["accuracy","precision","recall","roc_auc"]].mean().round(3))

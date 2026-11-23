import numpy as np, pandas as pd, matplotlib, json
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"font.family":"serif","axes.linewidth":0.6,"pdf.fonttype":42})
R="results/"; O="/home/claude/quishing_paper/"; S=["PHI","PDD","MIX"]
NAME={"PHI":"PhiUSIIL","PDD":"Sahingoz","MIX":"ISCX+PhDB"}
C1,C2="#1f4e79","#c55a11"
df=pd.read_csv("data/urls.csv")
cross=pd.read_csv(R+"cross.csv"); feat=pd.read_csv(R+"features.csv"); pre=pd.read_csv(R+"prefix.csv")
pre_o=pre[pre.test=="original"]
allm=pd.concat([cross,feat,pre_o.drop(columns="test")])
out={}
# Fig 1 length distributions
fig,ax=plt.subplots(figsize=(3.4,1.75))
pos=[];data=[];cols=[]
for i,s in enumerate(S):
    for j,l in enumerate((0,1)):
        data.append(df[(df.source==s)&(df.label==l)].length.values); pos.append(i*3+j); cols.append(C1 if l==0 else C2)
bp=ax.boxplot(data,positions=pos,widths=0.75,patch_artist=True,showfliers=False,medianprops=dict(color="white",lw=1))
for p,c in zip(bp["boxes"],cols): p.set_facecolor(c); p.set_edgecolor(c)
for w in bp["whiskers"]+bp["caps"]: w.set_color("#555"); w.set_linewidth(0.6)
ax.set_xticks([0.5,3.5,6.5]); ax.set_xticklabels([NAME[s] for s in S]); ax.set_ylabel("URL length (chars)")
ax.plot([],[],"s",color=C1,label="Benign"); ax.plot([],[],"s",color=C2,label="Phishing"); ax.legend(frameon=False,fontsize=7,loc="upper left")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(pad=0.3); plt.savefig(O+"fig_lengths.pdf"); plt.close()
# Fig 2 cross-corpus AUC heatmaps for 4 models
models=["CNN","RF","Length only","Prefix only (first 12 chars)"]; titles=["CNN (image)","RF (image)","URL length only","URL prefix only"]
fig,axs=plt.subplots(1,4,figsize=(7.1,1.95))
for a,m,t in zip(axs,models,titles):
    M=allm[allm.model==m].pivot_table(index="train_on",columns="test_on",values="roc_auc",aggfunc="mean").loc[S,S]
    im=a.imshow(M.values,vmin=0,vmax=1,cmap="RdBu")
    a.set_xticks(range(3)); a.set_xticklabels([NAME[s] for s in S],fontsize=6,rotation=20); a.set_yticks(range(3)); a.set_yticklabels([NAME[s] for s in S] if a is axs[0] else [],fontsize=6)
    a.set_title(t,fontsize=8,pad=3); a.set_xlabel("Tested on",fontsize=7)
    for i in range(3):
        for j in range(3):
            v=M.values[i,j]; a.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=7,color="white" if abs(v-0.5)>0.3 else "black")
axs[0].set_ylabel("Trained on",fontsize=7)
cb=fig.colorbar(im,ax=axs,fraction=0.015,pad=0.01); cb.set_label("ROC-AUC",fontsize=7); cb.ax.tick_params(labelsize=6)
plt.savefig(O+"fig_cross.pdf",bbox_inches="tight"); plt.close()
# correlations of off-diagonal AUCs
def off(m): 
    M=allm[allm.model==m].pivot_table(index="train_on",columns="test_on",values="roc_auc",aggfunc="mean").loc[S,S].values
    return M[~np.eye(3,dtype=bool)]
for m in ("CNN","RF"):
    for b in ("Length only","Prefix only (first 12 chars)","Version only"):
        out[f"r_{m}_{b}"]=float(np.corrcoef(off(m),off(b))[0,1])
# Fig 3 RF importance maps
imp=np.load(R+"rf_importance.npy",allow_pickle=True).item()
fig,axs=plt.subplots(1,3,figsize=(3.4,1.35))
for a,s in zip(axs,S):
    a.imshow(imp[s],cmap="magma"); a.set_title(NAME[s],fontsize=7,pad=2); a.set_xticks([]); a.set_yticks([])
    a.axhline(31.5,color="w",lw=0.4,ls=":"); a.axvline(31.5,color="w",lw=0.4,ls=":")
    q=imp[s]; out[f"imp_BR_{s}"]=float(q[32:,32:].sum()); out[f"imp_TR_{s}"]=float(q[:32,32:].sum())
plt.tight_layout(pad=0.2); plt.savefig(O+"fig_importance.pdf"); plt.close()
# Fig 4 robustness
rb=pd.read_csv(R+"robust.csv"); rd=pd.read_csv(R+"render.csv")
clean=rd[rd.test_render=="R1"].groupby("model")[["accuracy","roc_auc"]].mean()
names={"blur":"Gaussian blur radius (px)","noise":"Noise std. dev.","rotation":"Rotation (deg)","jpeg":"JPEG quality"}
fig,axs=plt.subplots(2,2,figsize=(3.4,2.9),sharey=True)
for a,k in zip(axs.flat,names):
    for m,col,ls,mk in (("CNN",C1,"-","o"),("RF",C2,"--","s")):
        g=rb[(rb.model==m)&(rb.kind==k)].groupby("level").accuracy.mean()
        x0=100 if k=="jpeg" else 0
        xs=[x0]+list(g.index); ys=[clean.loc[m,"accuracy"]]+list(g.values)
        a.plot(xs,ys,ls,marker=mk,ms=3,lw=1,color=col,label=m)
    if k=="jpeg": a.invert_xaxis()
    a.set_xlabel(names[k],fontsize=7); a.set_ylim(0.4,0.95); a.axhline(0.5,color="#999",lw=0.5,ls=":")
    a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=7)
axs[0,0].set_ylabel("Accuracy"); axs[1,0].set_ylabel("Accuracy"); axs[0,1].legend(fontsize=7,frameon=False)
plt.tight_layout(pad=0.4); plt.savefig(O+"fig_robust.pdf"); plt.close()
json.dump(out,open(R+"derived_numbers.json","w"),indent=1); print(json.dumps(out,indent=1))

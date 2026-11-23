"""Follow-up: is the remaining signal the URL prefix (scheme + 'www.'), which QR encoding places at a fixed location?"""
import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
D="data/"; R="results/"
df=pd.read_csv(D+"urls.csv"); IM=np.load(D+"images_R1.npy").astype(np.float32)/255
df["www"]=df.url.str.split("://").str[1].str.startswith("www.").astype(int)
df["prefix"]=df.url.str[:12]
stats=df.groupby(["source","label"]).agg(n=("url","size"),len_median=("length","median"),len_mean=("length","mean"),
      https=("https","mean"),www=("www","mean"),version_median=("version_R1","median")).reset_index()
stats.to_csv(R+"corpus_stats.csv",index=False); print(stats.round(3).to_string())
SOURCES=["PHI","PDD","MIX"]
def split_idx(idx, y, seed):  # identical to run_experiments.py
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=df.label.values[tmp], random_state=seed)
    return tr, va, te
def length_matched(idx, seed):  # identical to run_experiments.py
    sub = df.loc[idx]; rng = np.random.default_rng(seed); keep = []
    for _, g in sub.groupby(sub.length // 5):
        b, p = g.index[g.label == 0], g.index[g.label == 1]; n = min(len(b), len(p))
        if n: keep += list(rng.choice(b, n, replace=False)) + list(rng.choice(p, n, replace=False))
    return np.array(sorted(keep))
rows=[]
for seed in (0,1,2):
    sp={s:split_idx(df.index[df.source==s].values, df.label.values[df.index[df.source==s].values], seed) for s in SOURCES}
    for s in SOURCES:
        tr,va,te=sp[s]
        v=TfidfVectorizer(analyzer="char",ngram_range=(1,4)); lr=LogisticRegression(max_iter=2000).fit(v.fit_transform(df.prefix.values[tr]),df.label.values[tr])
        for t in SOURCES:
            tt=sp[t][2]; rows.append(dict(model="Prefix only (first 12 chars)",train_on=s,test_on=t,seed=seed,test="original",roc_auc=roc_auc_score(df.label.values[tt],lr.predict_proba(v.transform(df.prefix.values[tt]))[:,1])))
        mtr,mte=length_matched(tr,seed),length_matched(te,seed)
        lr2=LogisticRegression(max_iter=2000).fit(v.fit_transform(df.prefix.values[mtr]),df.label.values[mtr])
        rows.append(dict(model="Prefix only (first 12 chars)",train_on=s,test_on=s,seed=seed,test="length-matched",roc_auc=roc_auc_score(df.label.values[mte],lr2.predict_proba(v.transform(df.prefix.values[mte]))[:,1])))
pd.DataFrame(rows).to_csv(R+"prefix.csv",index=False)
p=pd.DataFrame(rows); print(p.groupby(["test","train_on","test_on"]).roc_auc.agg(["mean","std"]).round(3))
# RF pixel-importance maps (seed 0 training split)
imp={}
for s in SOURCES:
    tr,_,_=split_idx(df.index[df.source==s].values, df.label.values[df.index[df.source==s].values], 0)
    rf=RandomForestClassifier(n_estimators=200,random_state=0,n_jobs=2).fit(IM[tr].reshape(len(tr),-1),df.label.values[tr])
    imp[s]=rf.feature_importances_.reshape(64,64)
    q=imp[s]; h=32
    print(s,"importance share by quadrant TL,TR,BL,BR:",[round(float(x),3) for x in (q[:h,:h].sum(),q[:h,h:].sum(),q[h:,:h].sum(),q[h:,h:].sum())])
np.save(R+"rf_importance.npy",imp,allow_pickle=True)

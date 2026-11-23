"""E1 cross-corpus, E2 rendering shift, E3 shortcut analysis, E4 robustness.
Run build_data.py first. Results are written to results/*.csv."""
import io, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

torch.set_num_threads(2)
D = "/home/claude/quishing_study/data/"; R = "/home/claude/quishing_study/results/"
SEEDS = [0, 1, 2]; EPOCHS = 8; BS = 128; LR = 1e-3; IMG = 64
SOURCES = ["PHI", "PDD", "MIX"]; RENDERS = ["R1", "R2", "R3"]
df = pd.read_csv(D + "urls.csv")
IM = {r: np.load(D + f"images_{r}.npy").astype(np.float32) / 255.0 for r in RENDERS}
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p))

def split_idx(idx, y, seed):
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=df.label.values[tmp], random_state=seed)
    return tr, va, te

class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        s.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * (IMG // 8) ** 2, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.h(s.f(x)).squeeze(1)
T = lambda X: torch.tensor(X, dtype=torch.float32).unsqueeze(1)
@torch.no_grad()
def cnn_proba(m, X):
    m.eval(); return np.concatenate([torch.sigmoid(m(T(X[i:i + 512]))).numpy() for i in range(0, len(X), 512)])
def train_cnn(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CNN(); opt = torch.optim.Adam(m.parameters(), lr=LR); lf = nn.BCEWithLogitsLoss()
    Xt, yt = T(Xtr), torch.tensor(ytr, dtype=torch.float32); best, state = -1, None
    for _ in range(EPOCHS):
        m.train(); o = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BS):
            b = o[i:i + BS]; opt.zero_grad(); lf(m(Xt[b]), yt[b]).backward(); opt.step()
        a = accuracy_score(yva, (cnn_proba(m, Xva) >= 0.5).astype(int))
        if a >= best: best, state = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); return lambda X: cnn_proba(m, X)
def train_rf(Xtr, ytr, Xva, yva, seed):
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=2).fit(Xtr.reshape(len(Xtr), -1), ytr)
    return lambda X: rf.predict_proba(X.reshape(len(X), -1))[:, 1]
IMAGE_MODELS = {"CNN": train_cnn, "RF": train_rf}

def feat_model(cols):
    def tr(idx, seed):
        lr = LogisticRegression(max_iter=1000).fit(df.loc[idx, cols].values, df.label.values[idx])
        return lambda ix: lr.predict_proba(df.loc[ix, cols].values)[:, 1]
    return tr
def text_model(idx, seed):
    v = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=50000)
    Xs = v.fit_transform(df.url.values[idx]); lr = LogisticRegression(max_iter=2000, C=4).fit(Xs, df.label.values[idx])
    return lambda ix: lr.predict_proba(v.transform(df.url.values[ix]))[:, 1]
FEATURE_MODELS = {"Version only": feat_model(["version_R1"]), "Length only": feat_model(["length"]),
                  "URL text (char n-gram)": text_model}

def length_matched(idx, seed):
    """Keep, in every 5-character length bin, the same number of benign and phishing URLs."""
    sub = df.loc[idx]; rng = np.random.default_rng(seed); keep = []
    for _, g in sub.groupby(sub.length // 5):
        b, p = g.index[g.label == 0], g.index[g.label == 1]; n = min(len(b), len(p))
        if n: keep += list(rng.choice(b, n, replace=False)) + list(rng.choice(p, n, replace=False))
    return np.array(sorted(keep))

def perturb(X, kind, level, seed):
    rng = np.random.default_rng(seed); out = []
    for a in X:
        im = Image.fromarray((a * 255).astype(np.uint8))
        if kind == "blur": im = im.filter(ImageFilter.GaussianBlur(level))
        elif kind == "rotation": im = im.rotate(level, resample=Image.BILINEAR, fillcolor=255)
        elif kind == "jpeg":
            b = io.BytesIO(); im.save(b, "JPEG", quality=int(level)); im = Image.open(io.BytesIO(b.getvalue()))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if kind == "noise": arr = np.clip(arr + rng.normal(0, level, arr.shape), 0, 1).astype(np.float32)
        out.append(arr)
    return np.stack(out)
LEVELS = {"blur": [0.5, 1.0, 1.5, 2.0], "noise": [0.05, 0.1, 0.2, 0.3], "rotation": [2, 5, 10, 15], "jpeg": [70, 50, 30, 10]}

cross, render, feat, matched, robust, sizes = [], [], [], [], [], []
for seed in SEEDS:
    sp = {}
    for s in SOURCES:
        idx = df.index[df.source == s].values
        sp[s] = split_idx(idx, df.label.values[idx], seed)
    # feature baselines (E1 / E3): train on one corpus, test on all
    for name, trainer in FEATURE_MODELS.items():
        for s in SOURCES:
            f = trainer(sp[s][0], seed)
            for t in SOURCES:
                te = sp[t][2]; feat.append(dict(model=name, train_on=s, test_on=t, seed=seed, **metrics(df.label.values[te], f(te))))
    log("seed", seed, "feature baselines done")
    for mname, trainer in IMAGE_MODELS.items():
        for s in SOURCES:
            tr, va, te = sp[s]
            f = trainer(IM["R1"][tr], df.label.values[tr], IM["R1"][va], df.label.values[va], seed)
            for t in SOURCES:                                   # E1 cross-corpus
                tt = sp[t][2]; cross.append(dict(model=mname, train_on=s, test_on=t, seed=seed, **metrics(df.label.values[tt], f(IM["R1"][tt]))))
            for r in RENDERS:                                   # E2 rendering shift
                render.append(dict(model=mname, source=s, test_render=r, seed=seed, **metrics(df.label.values[te], f(IM[r][te]))))
            for kind, lv in LEVELS.items():                     # E4 robustness
                for L in lv:
                    robust.append(dict(model=mname, source=s, seed=seed, kind=kind, level=L,
                                       **metrics(df.label.values[te], f(perturb(IM["R1"][te], kind, L, seed)))))
            # E3 length-matched control (same split, subsampled so length carries no label information)
            mtr, mva, mte = length_matched(tr, seed), length_matched(va, seed), length_matched(te, seed)
            g = trainer(IM["R1"][mtr], df.label.values[mtr], IM["R1"][mva], df.label.values[mva], seed)
            yte = df.label.values[mte]
            matched.append(dict(model=mname, source=s, seed=seed, variant="original", n_test=len(te), **metrics(df.label.values[te], f(IM["R1"][te]))))
            matched.append(dict(model=mname, source=s, seed=seed, variant="length-matched", n_test=len(mte), **metrics(yte, g(IM["R1"][mte]))))
            if mname == "CNN":
                for nm, tf in (("Length only", feat_model(["length"])), ("Version only", feat_model(["version_R1"]))):
                    h = tf(mtr, seed); matched.append(dict(model=nm, source=s, seed=seed, variant="length-matched", n_test=len(mte), **metrics(yte, h(mte))))
                sizes.append(dict(source=s, seed=seed, train=len(tr), train_matched=len(mtr), test=len(te), test_matched=len(mte)))
            log("seed", seed, mname, s, "done")
for name, rows in (("cross", cross), ("render", render), ("features", feat), ("matched", matched), ("robust", robust), ("matched_sizes", sizes)):
    pd.DataFrame(rows).to_csv(R + f"{name}.csv", index=False)
log("all done")

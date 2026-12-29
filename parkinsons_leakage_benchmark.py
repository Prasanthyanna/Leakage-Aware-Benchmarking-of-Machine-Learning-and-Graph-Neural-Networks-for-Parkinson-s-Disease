"""
Revision experiments for:
"Leakage-Aware Benchmarking of Machine Learning and Graph Neural Networks for Parkinson's Disease"

Plain-Python version, no arguments: edit the CONFIG block and run the cell / file.
Shows progress and saves every finished batch, so an interrupted run continues when started again
(as long as the <OUT>_cache folder still exists). Delete that folder after changing any setting.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

os.environ.setdefault("PYTHONWARNINGS", "ignore")      # also silences the worker processes

import itertools, pickle, shutil, time, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from joblib import Parallel, delayed
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             mean_absolute_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# =====================================================================================
# CONFIG  (edit here, no command-line arguments)
# =====================================================================================
SEED = 42
KAGGLE = "/kaggle/input/datasets"

PART   = "all"        # "all" | "clinical" | "voice" | "figures" (figures only redraws from saved CSVs)
CLIN   = f"{KAGGLE}/chongdehuang/parkinson/parkinsons_disease_data.csv"
TELE   = f"{KAGGLE}/glowstudygram/parkinsons-disease-telemonitoring-dataset/parkinsons_telemonitoring.csv"
OUT    = "revision_outputs"
REPS   = 5              # repeats of 5-fold CV
JOBS   = os.cpu_count()
USE_GPU = False         # the data are small: GPU start-up cost per fit outweighs the gain

# GPU / CPU device selection for all PyTorch code
DEVICE = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
print("PyTorch device:", DEVICE,
      "| CUDA available:", torch.cuda.is_available(),
      "| torch:", torch.__version__)

def run_jobs(jobs_list, name, n_jobs):
    """Run jobs in batches, print progress, and save after each batch so a run can be resumed."""
    os.makedirs(OUT + "_cache", exist_ok=True)
    f = f"{OUT}_cache/{name}.pkl"; done = []
    if os.path.exists(f):
        with open(f, "rb") as h:
            done = pickle.load(h)
        print(f"[{name}] resuming: {len(done)}/{len(jobs_list)} already done", flush=True)
    t, start, step = time.time(), len(done), 2 * n_jobs
    while len(done) < len(jobs_list):
        done += Parallel(n_jobs=n_jobs)(jobs_list[len(done):len(done) + step])
        with open(f + ".tmp", "wb") as h:
            pickle.dump(done, h)
        os.replace(f + ".tmp", f)
        left = (time.time() - t) / (len(done) - start) * (len(jobs_list) - len(done))
        print(f"[{name}] {len(done)}/{len(jobs_list)}, about {left/60:.0f} min left in this stage", flush=True)
    return done

# =====================================================================================
# 1. Graph construction and GCN
# =====================================================================================
def knn_matrix(X_ref, X_query, k, metric="euclidean", weighted=False, drop_self=False):
    """Sparse (n_query x n_ref) matrix of k-nearest-neighbour edges."""
    k_eff = min(k + int(drop_self), len(X_ref))
    nn_ = NearestNeighbors(n_neighbors=k_eff, metric=metric).fit(X_ref)
    dist, idx = nn_.kneighbors(X_query)
    rows = np.repeat(np.arange(len(X_query)), k_eff)
    cols, d = idx.ravel(), dist.ravel()
    if drop_self:
        keep = rows != cols
        rows, cols, d = rows[keep], cols[keep], d[keep]
    w = np.exp(-(d ** 2) / (2 * np.median(d) ** 2 + 1e-12)) if weighted else np.ones_like(d)
    return sp.csr_matrix((w, (rows, cols)), shape=(len(X_query), len(X_ref)))


def to_torch(A):
    """Return a torch sparse COO tensor on DEVICE (sparse CSR not fully supported on CUDA)."""
    A = A.tocoo().astype(np.float32)
    i = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
    v = torch.from_numpy(A.data)
    return torch.sparse_coo_tensor(i, v, size=A.shape, device=DEVICE).coalesce()


def build_graph(Xtr, Xte, k=8, kind="knn", metric="euclidean", weighted=False, seed=0):
    """Normalised adjacency for (a) training and (b) inference.
    kind: knn | none (identity -> plain MLP) | random | transductive (original implementation)"""
    ntr, nte = len(Xtr), len(Xte)
    if kind == "none":
        return to_torch(sp.identity(ntr, format="csr")), to_torch(sp.identity(ntr + nte, format="csr"))
    if kind == "random":
        rng = np.random.default_rng(seed)
        mk = lambda n: sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k),
                                      rng.integers(0, ntr, n * k))), shape=(n, ntr))
        Atr, Ate = mk(ntr), mk(nte)
        Atr.data[:] = 1; Ate.data[:] = 1
    else:
        Atr = knn_matrix(Xtr, Xtr, k, metric, weighted, drop_self=True)
        Ate = knn_matrix(Xtr, Xte, k, metric, weighted)
    Atr = Atr.maximum(Atr.T)
    if kind == "transductive":                       # original code: test -> train messages exist
        A = sp.bmat([[Atr, Ate.T], [Ate, None]], format="csr") + sp.identity(ntr + nte)
        D = sp.diags(np.asarray(A.sum(1)).ravel() ** -0.5)
        full = to_torch(D @ A @ D)
        return full, full
    Atr = Atr + sp.identity(ntr)
    dtr = np.asarray(Atr.sum(1)).ravel()
    dte = np.asarray(Ate.sum(1)).ravel() + 1.0
    Dtr, Dte = sp.diags(dtr ** -0.5), sp.diags(dte ** -0.5)
    top = Dtr @ Atr @ Dtr
    full = sp.bmat([[top, None], [Dte @ Ate @ Dtr, sp.diags(1.0 / dte)]], format="csr")
    return to_torch(top), to_torch(full)


class GCN(nn.Module):
    """n_layers = 1 is a LINEAR graph-smoothed model (no hidden layer, so `hidden` is unused)."""
    def __init__(self, d_in, hidden, d_out, n_layers, dropout):
        super().__init__()
        dims = [d_in] + [hidden] * (n_layers - 1) + [d_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def forward(self, x, A):
        for i, layer in enumerate(self.layers):
            x = layer(torch.sparse.mm(A, x))
            if i < len(self.layers) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


def train_gcn(Xtr, ytr, Xte, task, cfg, epochs=300, yval=None, patience=30, seed=0, return_model=False):
    """If yval is given, Xte is a validation set: returns (best validation predictions, best epoch).
    Otherwise trains for exactly `epochs` epochs and returns predictions for Xte."""
    torch.manual_seed(seed); torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    g = {"k": 8, "kind": "knn", "metric": "euclidean", "weighted": False}
    g.update({q: cfg[q] for q in g if q in cfg})
    A_train, A_full = build_graph(a, b, seed=seed, **g)
    ntr = len(a)
    X_full = torch.from_numpy(np.vstack([a, b])).to(DEVICE)
    X_train = X_full if g["kind"] == "transductive" else X_full[:ntr]
    if task == "clf":
        mu, sd, yt, d_out = 0.0, 1.0, torch.from_numpy(np.asarray(ytr, dtype=np.int64)).to(DEVICE), 2
        loss_fn = F.cross_entropy
    else:
        mu, sd = float(np.mean(ytr)), float(np.std(ytr) + 1e-9)
        yt, d_out = torch.from_numpy(((ytr - mu) / sd).astype(np.float32)).to(DEVICE), 1
        loss_fn = lambda o, t: F.mse_loss(o.squeeze(-1), t)
    if yval is not None:
        yv = (torch.from_numpy(np.asarray(yval, dtype=np.int64)).to(DEVICE) if task == "clf"
              else torch.from_numpy(((yval - mu) / sd).astype(np.float32)).to(DEVICE))
    net = GCN(a.shape[1], cfg.get("hidden", 64), d_out, cfg.get("n_layers", 2), cfg.get("dropout", 0.3)).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=5e-4)

    def predict():
        net.eval()
        with torch.no_grad():
            o = net(X_full, A_full)[ntr:]
        if task == "clf":
            net_pred = F.softmax(o, 1)[:, 1].detach().cpu().numpy()
        else:
            net_pred = o.squeeze(-1).detach().cpu().numpy() * sd + mu
        return o.detach().cpu(), net_pred

    best, best_ep, best_pred, wait = np.inf, epochs, None, 0
    for ep in range(1, int(epochs) + 1):
        net.train(); opt.zero_grad()
        out = net(X_train, A_train)[:ntr]
        loss = loss_fn(out, yt)
        loss.backward(); opt.step()
        if yval is not None:
            o, p = predict()
            v = float(loss_fn(o.to(DEVICE), yv))
            if v < best - 1e-4:
                best, best_ep, best_pred, wait = v, ep, p, 0
            else:
                wait += 1
                if wait >= patience:
                    break
    if yval is not None:
        return (best_pred if best_pred is not None else predict()[1]), best_ep
    if return_model:
        return net, X_full, A_full, ntr
    return predict()[1]


# =====================================================================================
# 2. Model zoo: 8 configurations each (equal tuning budget)
# =====================================================================================
def grid(**kw):
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]

GCN_GRID = [dict(n_layers=1, hidden=0, k=8), dict(n_layers=1, hidden=0, k=32),
            dict(n_layers=2, hidden=32, k=8), dict(n_layers=2, hidden=32, k=32),
            dict(n_layers=2, hidden=64, k=8), dict(n_layers=2, hidden=64, k=16),
            dict(n_layers=2, hidden=64, k=32), dict(n_layers=3, hidden=64, k=8)]
GRIDS = {
    "Linear": grid(c=[1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 10, 100]),
    "k-NN":   grid(n_neighbors=[5, 10, 20, 30, 50, 75, 100, 150]),
    "MLP":    [dict(kind="none", **g) for g in grid(hidden=[32, 64], n_layers=[2, 3], dropout=[0.3, 0.5])],
    "XGBoost": grid(n_estimators=[100, 300], max_depth=[3, 5], min_child_weight=[1, 5]),
    "Random Forest": grid(max_features=["sqrt", 0.5], min_samples_leaf=[1, 5], max_depth=[None, 8]),
    "GCN":    GCN_GRID,
}
ORIGINAL = {"XGBoost": dict(n_estimators=400, max_depth=5, min_child_weight=1),
            "Random Forest": dict(), "GCN": dict(n_layers=2, hidden=64, k=8)}


def make_sklearn(name, cfg, task, seed, trees=400):
    clf = task == "clf"
    if name == "XGBoost":
        return (XGBClassifier if clf else XGBRegressor)(
            learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            random_state=seed, n_jobs=1, tree_method="hist",
            device=DEVICE.type, **cfg)
    if name == "Random Forest":
        return (RandomForestClassifier if clf else RandomForestRegressor)(
            n_estimators=trees, random_state=seed, n_jobs=1, **cfg)
    if name == "k-NN":
        return (KNeighborsClassifier if clf else KNeighborsRegressor)(**cfg)
    return LogisticRegression(C=cfg["c"], max_iter=2000) if clf else Ridge(alpha=100 / cfg["c"])


def fit_predict(name, cfg, Xtr, ytr, Xte, task, seed=0, trees=400, epochs=200):
    if name in ("GCN", "MLP"):
        return train_gcn(Xtr, ytr, Xte, task, cfg, epochs=epochs, seed=seed)
    sc = StandardScaler().fit(Xtr)
    m = make_sklearn(name, cfg, task, seed, trees).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1] if task == "clf" else m.predict(sc.transform(Xte))


def inner_splits(X, y, groups, task, seed, n=3):
    if groups is not None:
        return list(GroupKFold(n, shuffle=True, random_state=seed).split(X, y, groups))
    return list((StratifiedKFold if task == "clf" else KFold)(n, shuffle=True, random_state=seed).split(X, y))


def tune(name, Xtr, ytr, groups, task, seed):
    """Nested tuning on the training fold only. Returns (config, epochs)."""
    splits = inner_splits(Xtr, ytr, groups, task, seed)
    best = (-np.inf, None, 200)
    for cfg in GRIDS[name]:
        scores, eps = [], []
        for a, b in splits:
            if name in ("GCN", "MLP"):
                p, ep = train_gcn(Xtr[a], ytr[a], Xtr[b], task, cfg, yval=ytr[b], seed=seed)
                eps.append(ep)
            else:
                p = fit_predict(name, cfg, Xtr[a], ytr[a], Xtr[b], task, seed, trees=100)
            scores.append(roc_auc_score(ytr[b], p) if task == "clf" else -np.mean((ytr[b] - p) ** 2))
        if np.mean(scores) > best[0]:
            best = (np.mean(scores), cfg, int(np.median(eps)) if eps else 0)
    return best[1], best[2]


def epochs_from_validation(Xtr, ytr, groups, task, cfg, seed):
    return int(np.median([train_gcn(Xtr[a], ytr[a], Xtr[b], task, cfg, yval=ytr[b], seed=seed)[1]
                          for a, b in inner_splits(Xtr, ytr, groups, task, seed)]))


# =====================================================================================
# 3. Statistics
# =====================================================================================
def clf_metrics(y, p):
    h = (p > 0.5).astype(int)
    return dict(Accuracy=accuracy_score(y, h), BalancedAcc=balanced_accuracy_score(y, h),
                MCC=matthews_corrcoef(y, h), F1=f1_score(y, h, zero_division=0),
                AUC=roc_auc_score(y, p) if np.ptp(p) > 0 else 0.5,
                Precision=precision_score(y, h, zero_division=0), Recall=recall_score(y, h),
                Specificity=recall_score(y, h, pos_label=0))


def corrected_t(diff, test_train_ratio):
    d = np.asarray(diff, float); J = len(d); m = d.mean()
    se = np.sqrt((1 / J + test_train_ratio) * d.var(ddof=1))
    if se == 0:
        return m, m, m, 1.0 if m == 0 else 0.0
    h = stats.t.ppf(0.975, J - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(m / se), J - 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j])); out[j] = run
    return out


def cluster_boot(values, n=10000, seed=SEED):
    v = np.asarray(values); r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


# =====================================================================================
# 4. VOICE TELEMONITORING
# =====================================================================================
def load_voice(path):
    d = pd.read_csv(path).sort_values(["subject#", "test_time"], kind="stable").reset_index(drop=True)
    acoustic = [c for c in d.columns if c not in
                ("subject#", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS")]
    return d, acoustic


def voice_task(d, acoustic, target, feats):
    cols = (["age", "sex", "test_time"] + acoustic) if feats == "all19" else acoustic
    base = d.groupby("subject#")["total_UPDRS"].transform("first").values
    y, keep = d["total_UPDRS"].values, np.ones(len(d), bool)
    if target == "delta":
        y, keep = y - base, d.groupby("subject#").cumcount().values > 0
    return (d[cols].values[keep].astype(np.float32), y[keep].astype(np.float32),
            d["subject#"].values[keep])


VOICE_MODELS = ["Mean predictor", "Linear", "k-NN", "MLP", "XGBoost", "Random Forest", "GCN"]

def voice_job(X, y, g, tr, te, rep, fold, target, tuned):
    seed, rows, preds = SEED + rep, [], []
    models = VOICE_MODELS + (["Zero change"] if target == "delta" else [])
    if not tuned:
        models = ["Mean predictor", "XGBoost", "Random Forest", "GCN"]
    for m in models:
        cfg, ep = {}, 0
        if m == "Mean predictor":
            p = np.full(len(te), y[tr].mean())
        elif m == "Zero change":
            p = np.zeros(len(te))
        else:
            grp = g[tr] if tuned else None
            if tuned:
                cfg, ep = tune(m, X[tr], y[tr], grp, "reg", seed)
            else:
                cfg, ep = ORIGINAL[m], 200
            p = fit_predict(m, cfg, X[tr], y[tr], X[te], "reg", seed, epochs=max(ep, 1))
        rows.append(dict(rep=rep, fold=fold, model=m, MAE=mean_absolute_error(y[te], p),
                         R2=r2_score(y[te], p), cfg=str(cfg), epochs=ep))
        preds.append(pd.DataFrame(dict(rep=rep, model=m, subject=g[te], idx=te, y=y[te], p=p)))
    return rows, pd.concat(preds)


def voice_summary(res, pr):
    out = []
    for m, r in res.groupby("model", sort=False):
        q = pr[pr.model == m]
        pooled = [r2_score(s.y, s.p) for _, s in q.groupby("rep")]
        subj = q.assign(e=(q.y - q.p).abs()).groupby("subject").e.mean()
        lo, hi = cluster_boot(subj)
        out.append(dict(model=m, MAE=r.MAE.mean(), MAE_sd=r.MAE.std(), R2_fold=r.R2.mean(), R2_sd=r.R2.std(),
                        R2_min=r.R2.min(), R2_max=r.R2.max(), R2_pooled=np.mean(pooled),
                        subjMAE=subj.mean(), subjMAE_lo=lo, subjMAE_hi=hi, folds=len(r)))
    return pd.DataFrame(out)


def voice_tests(pr, refs):
    e = pr.assign(e=(pr.y - pr.p).abs()).groupby(["model", "subject"]).e.mean().unstack(0)
    rows = []
    for ref in refs:
        block = []
        for m in e.columns:
            if m == ref:
                continue
            dlt = e[m] - e[ref]; lo, hi = cluster_boot(dlt)
            block.append(dict(model=m, reference=ref, dMAE=dlt.mean(), lo=lo, hi=hi,
                              subjects_better=int((dlt < 0).sum()), n=len(dlt),
                              p=stats.wilcoxon(dlt).pvalue if (dlt != 0).any() else 1.0))
        for b, ph in zip(block, holm([b["p"] for b in block])):
            b["p_holm"] = ph
        rows += block
    return pd.DataFrame(rows)


GRAPH_VARIANTS = {
    "No graph (MLP)": dict(kind="none"), "Random graph, k=8": dict(kind="random", k=8),
    "Euclidean, k=4": dict(k=4), "Euclidean, k=8 (original)": dict(k=8),
    "Euclidean, k=16": dict(k=16), "Euclidean, k=32": dict(k=32),
    "Cosine, k=8": dict(k=8, metric="cosine"), "Manhattan, k=8": dict(k=8, metric="manhattan"),
    "Euclidean, k=8, RBF weights": dict(k=8, weighted=True),
    "Transductive, k=8 (original code)": dict(k=8, kind="transductive")}

def graph_job(X, y, g, tr, te, rep, fold, task):
    rows = []
    for name, v in GRAPH_VARIANTS.items():
        cfg = dict(n_layers=2, hidden=64, **v)
        ep = epochs_from_validation(X[tr], y[tr], None if g is None else g[tr], task, cfg, SEED + rep)
        p = train_gcn(X[tr], y[tr], X[te], task, cfg, epochs=ep, seed=SEED + rep)
        met = clf_metrics(y[te], p) if task == "clf" else dict(MAE=mean_absolute_error(y[te], p), R2=r2_score(y[te], p))
        rows.append(dict(rep=rep, fold=fold, graph=name, **met))
    return rows


def graph_summary(res, metric, ratio, ref="No graph (MLP)"):
    w = res.pivot_table(index=["rep", "fold"], columns="graph", values=metric)
    mets = [c for c in res.columns if c not in ("rep", "fold", "graph")]
    rows = []
    for gph in GRAPH_VARIANTS:
        r = res[res.graph == gph]
        m, lo, hi, p = (0, 0, 0, np.nan) if gph == ref else corrected_t(w[gph] - w[ref], ratio)
        rows.append(dict(graph=gph, **{k: r[k].mean() for k in mets}, **{k + "_sd": r[k].std() for k in mets},
                         diff_vs_nograph=m, lo=lo, hi=hi, p=p))
    t = pd.DataFrame(rows); ok = t.p.notna(); t.loc[ok, "p_holm"] = holm(t.p[ok]); return t


def run_voice(path, out, reps, jobs):
    d, ac = load_voice(path)
    P = lambda js, name: run_jobs(js, name, jobs)
    save = lambda df, n: df.to_csv(f"{out}/{n}.csv", index=False)

    diag, gs = [], d["subject#"]
    for c in ["total_UPDRS", "motor_UPDRS"] + ac:
        tot = ((d[c] - d[c].mean()) ** 2).sum()
        btw = ((d.groupby("subject#")[c].transform("mean") - d[c].mean()) ** 2).sum()
        diag.append(dict(variable=c, between_subject_share=btw / tot))
    save(pd.DataFrame(diag), "voice_variance_shares")
    ident = []
    for feats in ("all19", "acoustic16"):
        X, y, g = voice_task(d, ac, "total", feats)
        acc, same = [], []
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
            acc.append((RandomForestClassifier(300, random_state=SEED, n_jobs=jobs).fit(X[tr], g[tr]).predict(X[te]) == g[te]).mean())
            sc = StandardScaler().fit(X[tr])
            idx = NearestNeighbors(n_neighbors=8).fit(sc.transform(X[tr])).kneighbors(sc.transform(X[te]))[1]
            same.append((g[tr][idx] == g[te][:, None]).mean())
        ident.append(dict(features=feats, subject_id_accuracy=np.mean(acc), chance=1 / 42,
                          same_subject_neighbours=np.mean(same)))
    demo = d.groupby("subject#")[["age", "sex"]].first().value_counts()
    ident.append(dict(features="unique (age, sex) pairs", subject_id_accuracy=int((demo == 1).sum()), chance=len(demo)))
    save(pd.DataFrame(ident), "voice_identity"); print(pd.DataFrame(ident))

    X, y, g = voice_task(d, ac, "total", "all19")
    comp = []
    for proto, sp_ in (("Random 5-fold", KFold(5, shuffle=True, random_state=SEED).split(X)),
                       ("Subject-wise 5-fold", GroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))):
        for f, (tr, te) in enumerate(sp_, 1):
            comp.append(dict(protocol=proto, fold=f, train_subjects=len(set(g[tr])), test_subjects=len(set(g[te])),
                             shared_subjects=len(set(g[tr]) & set(g[te])), train_rec=len(tr), test_rec=len(te),
                             train_mean=y[tr].mean(), train_sd=y[tr].std(), test_mean=y[te].mean(), test_sd=y[te].std()))
    save(pd.DataFrame(comp), "voice_fold_composition")

    for target in ("total", "delta"):
        X, y, g = voice_task(d, ac, target, "all19")
        for proto in ("random", "group"):
            js = []
            for r in range(reps):
                s = (KFold(5, shuffle=True, random_state=SEED + r).split(X) if proto == "random"
                     else GroupKFold(5, shuffle=True, random_state=SEED + r).split(X, y, g))
                js += [delayed(voice_job)(X, y, g, tr, te, r, f, target, False) for f, (tr, te) in enumerate(s)]
            t = time.time(); tag = f"voice_fixed_{target}_{proto}"; o = P(js, tag)
            res = pd.DataFrame(sum((a for a, _ in o), [])); pr = pd.concat([b for _, b in o])
            tag = f"voice_fixed_{target}_{proto}"
            save(res, tag + "_folds"); save(voice_summary(res, pr), tag)
            print(tag, f"{time.time()-t:.0f}s\n", voice_summary(res, pr).round(3).to_string(), flush=True)

    for target, feats in (("total", "all19"), ("total", "acoustic16"), ("delta", "all19")):
        X, y, g = voice_task(d, ac, target, feats)
        js = [delayed(voice_job)(X, y, g, tr, te, r, f, target, True) for r in range(reps)
              for f, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED + r).split(X, y, g))]
        t = time.time(); tag = f"voice_nested_{target}_{feats}"; o = P(js, tag)
        res = pd.DataFrame(sum((a for a, _ in o), [])); pr = pd.concat([b for _, b in o])
        tag = f"voice_nested_{target}_{feats}"
        save(res, tag + "_folds"); save(voice_summary(res, pr), tag)
        save(pr.groupby(["model", "subject"]).apply(lambda s: pd.Series(dict(MAE=(s.y - s.p).abs().mean(),
             bias=(s.p - s.y).mean(), mean_y=s.y.mean()))).reset_index(), tag + "_subjects")
        tst = voice_tests(pr, ["Mean predictor", "MLP"] + (["Zero change"] if target == "delta" else []))
        save(tst, tag + "_tests")
        print(tag, f"{time.time()-t:.0f}s\n", voice_summary(res, pr).round(3).to_string(), "\n", tst.round(4).to_string(), flush=True)

    for target in ("total", "delta"):
        X, y, g = voice_task(d, ac, target, "all19")
        js = [delayed(graph_job)(X, y, g, tr, te, r, f, "reg") for r in range(reps)
              for f, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED + r).split(X, y, g))]
        res = pd.DataFrame(sum(P(js, f"voice_graph_{target}"), [])); save(res, f"voice_graph_{target}_folds")
        s = graph_summary(res, "MAE", 0.25); save(s, f"voice_graph_{target}"); print(s.round(3).to_string(), flush=True)


# =====================================================================================
# 5. CLINICAL TABULAR DATA
# =====================================================================================
MOTOR = ["Tremor", "Rigidity", "Bradykinesia", "PosturalInstability", "SpeechProblems"]
NONMOTOR = ["Depression", "SleepDisorders", "Constipation", "SleepQuality"]
DEMO = ["Age", "Gender", "Ethnicity", "EducationLevel", "BMI"]
HISTORY = ["FamilyHistoryParkinsons", "TraumaticBrainInjury", "Hypertension", "Diabetes", "Stroke"]
SCORES = ["UPDRS", "MoCA", "FunctionalAssessment"]
LABS = ["SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides"]
CLIN_MODELS = ["Majority class", "Linear", "k-NN", "MLP", "XGBoost", "Random Forest", "GCN"]


def feature_sets(allf):
    no = lambda drop: [f for f in allf if f not in drop]
    main = {"A. All 32 features": allf, "B. Without scores (29)": no(SCORES),
            "C. Without scores and motor signs (24)": no(SCORES + MOTOR)}
    extra = {"Scores only (3)": SCORES, "UPDRS only (1)": ["UPDRS"],
             "All but UPDRS (31)": no(["UPDRS"]), "All but MoCA (31)": no(["MoCA"]),
             "All but FunctionalAssessment (31)": no(["FunctionalAssessment"]),
             "Without motor signs, with scores (27)": no(MOTOR), "Motor signs only (5)": MOTOR,
             "Non-motor only (4)": NONMOTOR, "Demographic only (5)": DEMO,
             "Motor + non-motor (9)": MOTOR + NONMOTOR, "Motor + demographic (10)": MOTOR + DEMO,
             "Without laboratory (26)": no(LABS), "Without history (27)": no(HISTORY)}
    return main, extra


def hybrid(Xtr, ytr, Xte, cfg, seed, oof):
    mk = lambda: make_sklearn("XGBoost", dict(n_estimators=300, max_depth=5, min_child_weight=1), "clf", seed)
    m = mk().fit(Xtr, ytr)
    ptr = (cross_val_predict(mk(), Xtr, ytr, method="predict_proba",
                             cv=StratifiedKFold(5, shuffle=True, random_state=seed))[:, 1]
           if oof else m.predict_proba(Xtr)[:, 1])
    pte = m.predict_proba(Xte)[:, 1]
    A, B = np.c_[Xtr, ptr].astype(np.float32), np.c_[Xte, pte].astype(np.float32)
    ep = epochs_from_validation(A, ytr, None, "clf", cfg, seed)
    return train_gcn(A, ytr, B, "clf", cfg, epochs=ep, seed=seed), roc_auc_score(ytr, ptr)


def clin_job(X, y, tr, te, rep, fold, tag, models, with_hybrid):
    seed, rows, gcn_cfg = SEED + rep, [], GCN_GRID[4]
    for m in models:
        cfg, ep = {}, 0
        if m == "Majority class":
            p = np.full(len(te), float(y[tr].mean() > 0.5))
        else:
            cfg, ep = tune(m, X[tr], y[tr], None, "clf", seed)
            p = fit_predict(m, cfg, X[tr], y[tr], X[te], "clf", seed, epochs=max(ep, 1))
            if m == "GCN":
                gcn_cfg = cfg
        rows.append(dict(features=tag, rep=rep, fold=fold, model=m, **clf_metrics(y[te], p), cfg=str(cfg), epochs=ep))
    if with_hybrid:
        for nm, oof in (("Hybrid (in-sample posterior)", False), ("Hybrid (out-of-fold posterior)", True)):
            p, auc_tr = hybrid(X[tr], y[tr], X[te], gcn_cfg, seed, oof)
            rows.append(dict(features=tag, rep=rep, fold=fold, model=nm, **clf_metrics(y[te], p),
                             cfg=str(gcn_cfg), epochs=0, train_posterior_AUC=auc_tr))
    return rows


def clin_summary(res):
    rows = []
    for (f, m), r in res.groupby(["features", "model"], sort=False):
        row = dict(features=f, model=m, folds=len(r))
        for k in ("Accuracy", "BalancedAcc", "MCC", "F1", "AUC", "Precision", "Recall", "Specificity"):
            mean, lo, hi, _ = corrected_t(r[k].values, 0.25)
            row.update({k: mean, k + "_sd": r[k].std(), k + "_lo": lo, k + "_hi": hi})
        if "train_posterior_AUC" in r:
            row["train_posterior_AUC"] = r.train_posterior_AUC.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def clin_tests(res, metric):
    rows = []
    for f, r in res.groupby("features", sort=False):
        w = r.pivot_table(index=["rep", "fold"], columns="model", values=metric)
        names = [m for m in r.model.unique()]
        block = []
        for a, b in itertools.combinations(names, 2):
            m, lo, hi, p = corrected_t(w[a] - w[b], 0.25)
            block.append(dict(features=f, metric=metric, model_a=a, model_b=b, diff=m, lo=lo, hi=hi, p=p))
        for q, ph in zip(block, holm([q["p"] for q in block])):
            q["p_holm"] = ph
        rows += block
    return pd.DataFrame(rows)


def xai_job(X, y, names, tr, te, rep, fold, tag):
    seed = SEED + rep
    sc = StandardScaler().fit(X[tr])
    cfgx, _ = tune("XGBoost", X[tr], y[tr], None, "clf", seed)
    m = make_sklearn("XGBoost", cfgx, "clf", seed).fit(sc.transform(X[tr]), y[tr])
    imp = {"SHAP (XGBoost)": np.abs(m.get_booster().predict(
        DMatrix(sc.transform(X[te])), pred_contribs=True)[:, :-1]).mean(0)}
    for nm in ("GCN", "MLP"):
        cfg, ep = tune(nm, X[tr], y[tr], None, "clf", seed)
        net, Xf, Af, ntr = train_gcn(X[tr], y[tr], X[te], "clf", cfg, epochs=ep, seed=seed, return_model=True)
        net.eval(); Z = Xf.clone().to(DEVICE).requires_grad_(True)
        F.softmax(net(Z, Af), 1)[ntr:, 1].sum().backward()
        imp[f"Saliency ({nm})"] = Z.grad[ntr:].abs().mean(0).detach().cpu().numpy()
        imp[f"Saliency incl. neighbours ({nm})"] = Z.grad.abs().sum(0).detach().cpu().numpy() / len(te)
    return [dict(features=tag, rep=rep, fold=fold, method=k, feature=f, importance=float(v))
            for k, vec in imp.items() for f, v in zip(names, vec)]


def xai_agreement(imp):
    rows = []
    for (tag, r, f), b in imp.groupby(["features", "rep", "fold"]):
        w = b.pivot(index="feature", columns="method", values="importance")
        for a, c in (("SHAP (XGBoost)", "Saliency (GCN)"), ("SHAP (XGBoost)", "Saliency incl. neighbours (GCN)"),
                     ("SHAP (XGBoost)", "Saliency (MLP)")):
            row = dict(features=tag, rep=r, fold=f, pair=f"{a} vs {c}",
                       spearman=stats.spearmanr(w[a], w[c])[0], kendall=stats.kendalltau(w[a], w[c])[0])
            for k in (5, 10):
                row[f"top{k}_overlap"] = len(set(w[a].nlargest(k).index) & set(w[c].nlargest(k).index)) / k
                row[f"top{k}_chance"] = k / len(w)
            nm = [q for q in w.index if q not in MOTOR + SCORES]
            row["spearman_without_scores_motor"] = stats.spearmanr(w.loc[nm, a], w.loc[nm, c])[0]
            rows.append(row)
    t = pd.DataFrame(rows); out = []
    for (tag, pair), r in t.groupby(["features", "pair"], sort=False):
        row = dict(features=tag, pair=pair)
        for k in [c for c in t.columns if c not in ("features", "pair", "rep", "fold")]:
            m, lo, hi, _ = corrected_t(r[k].values, 0.25); row.update({k: m, k + "_lo": lo, k + "_hi": hi})
        out.append(row)
    return pd.DataFrame(out)


def run_clinical(path, out, reps, jobs):
    d = pd.read_csv(path).drop(columns=["PatientID", "DoctorInCharge"])
    allf = [c for c in d.columns if c != "Diagnosis"]; y = d["Diagnosis"].values.astype(np.int64)
    P = lambda js, name: run_jobs(js, name, jobs); save = lambda df, n: df.to_csv(f"{out}/{n}.csv", index=False)
    main, extra = feature_sets(allf)
    print("patients", len(y), "PD share", y.mean().round(4))

    desc = [dict(variable=c, healthy_mean=d.loc[y == 0, c].mean(), healthy_sd=d.loc[y == 0, c].std(),
                 pd_mean=d.loc[y == 1, c].mean(), pd_sd=d.loc[y == 1, c].std(),
                 univariate_AUC=roc_auc_score(y, d[c]), minimum=d[c].min(), maximum=d[c].max(),
                 KS_uniform_p=stats.kstest((d[c] - d[c].min()) / (np.ptp(d[c]) + 1e-12), "uniform").pvalue,
                 max_abs_corr_other=d[allf].corr()[c].drop(c).abs().max()) for c in allf]
    save(pd.DataFrame(desc), "clinical_descriptives")

    def cv(tag, feats, models, hyb, yy=y, XX=None):
        X = (d[feats].values if XX is None else XX).astype(np.float32)
        return [delayed(clin_job)(X, yy, tr, te, r, f, tag, models, hyb) for r in range(reps)
                for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, yy))]

    js = sum((cv(t, f, CLIN_MODELS, True) for t, f in main.items()), [])
    t0 = time.time(); res = pd.DataFrame(sum(P(js, "clinical_main"), [])); save(res, "clinical_main_folds")
    s = clin_summary(res); save(s, "clinical_main")
    save(pd.concat([clin_tests(res, m) for m in ("Accuracy", "BalancedAcc", "AUC")]), "clinical_main_tests")
    print(f"{time.time()-t0:.0f}s\n", s[["features", "model", "Accuracy", "Accuracy_sd", "BalancedAcc", "MCC", "AUC"]].round(4).to_string(), flush=True)

    w = res.pivot_table(index=["model", "rep", "fold"], columns="features", values="Accuracy"); rows = []
    A, B, C = list(main)
    for m in res.model.unique():
        for hi_, lo_ in ((A, B), (B, C)):
            mean, lo, hi, p = corrected_t((w.loc[m][hi_] - w.loc[m][lo_]).values, 0.25)
            rows.append(dict(model=m, contrast=f"{hi_[:1]} minus {lo_[:1]}", drop=mean, lo=lo, hi=hi, p=p))
    save(pd.DataFrame(rows), "clinical_score_drop")

    models = ["Majority class", "Linear", "XGBoost", "Random Forest", "GCN"]
    js = sum((cv(t, f, models, False) for t, f in extra.items()), [])
    rng = np.random.default_rng(SEED); Xp = d[allf].copy()
    Xp[SCORES] = Xp[SCORES].values[rng.permutation(len(Xp))]
    js += cv("Control: scores shuffled (32)", allf, models, False, XX=Xp.values)
    res2 = pd.DataFrame(sum(P(js, "clinical_ablation"), [])); save(res2, "clinical_ablation_folds"); save(clin_summary(res2), "clinical_ablation")
    print(clin_summary(res2)[["features", "model", "Accuracy", "BalancedAcc", "MCC", "AUC"]].round(4).to_string(), flush=True)

    for t in (A, B):
        X = d[main[t]].values.astype(np.float32)
        js = [delayed(graph_job)(X, y, None, tr, te, r, f, "clf") for r in range(reps)
              for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y))]
        r_ = pd.DataFrame(sum(P(js, f"clinical_graph_{t[0]}"), [])); g_ = graph_summary(r_, "AUC", 0.25)
        Z = StandardScaler().fit_transform(X); E = knn_matrix(Z, Z, 8, drop_self=True).tocoo()
        g_["edge_homophily_k8"] = (y[E.row] == y[E.col]).mean(); g_["homophily_chance"] = (y.mean() ** 2 + (1 - y.mean()) ** 2)
        save(g_, f"clinical_graph_{t[0]}"); print(g_.round(4).to_string(), flush=True)

    js = []
    for t in (A, B):
        X = d[main[t]].values.astype(np.float32)
        js += [delayed(xai_job)(X, y, main[t], tr, te, r, f, t) for r in range(reps)
               for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y))]
    imp = pd.DataFrame(sum(P(js, "clinical_xai"), [])); save(imp, "clinical_xai_importance")
    ag = xai_agreement(imp); save(ag, "clinical_xai_agreement"); print(ag.round(3).T.to_string(), flush=True)
    rk = imp.groupby(["features", "method", "feature"]).importance.mean().reset_index()
    rk["rank"] = rk.groupby(["features", "method"]).importance.rank(ascending=False).astype(int)
    save(rk.sort_values(["features", "method", "rank"]), "clinical_xai_ranks")


# =====================================================================================
# 6. Figures (600 dpi)
# =====================================================================================
def figures(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = f"{out}/figures"; os.makedirs(fd, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "savefig.dpi": 600, "savefig.bbox": "tight"})
    BL, OR, GR = "#2B6CB0", "#D9822B", "#7A7A7A"
    rd = lambda n: pd.read_csv(f"{out}/{n}.csv"); has = lambda n: os.path.exists(f"{out}/{n}.csv")

    if has("voice_fixed_total_group_folds"):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.3))
        for a, (t, ttl) in zip(ax, (("total", "(a) Absolute total UPDRS"), ("delta", "(b) Change from baseline"))):
            ms = ["Mean predictor", "XGBoost", "Random Forest", "GCN"]
            for off, proto, col, lab in ((-.17, "random", OR, "Random 5-fold"), (.17, "group", BL, "Subject-wise 5-fold")):
                r = rd(f"voice_fixed_{t}_{proto}_folds")
                for i, m in enumerate(ms):
                    v = r[r.model == m].R2.values
                    a.scatter(i + off + np.linspace(-.1, .1, len(v)), v, s=9, color=col, alpha=.45, lw=0)
                    a.plot([i + off - .13, i + off + .13], [v.mean()] * 2, color=col, lw=2.2, label=lab if i == 0 else None)
            a.axhline(0, color="k", lw=.8, ls="--"); a.set_xticks(range(4), ["Mean\npredictor", "XGBoost", "Random\nForest", "GCN"])
            a.set_ylabel("R² per test fold"); a.set_title(ttl, loc="left", fontsize=9)
        ax[0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.savefig(f"{fd}/fig_voice_protocols.png"); plt.close(fig)

    if has("voice_nested_total_all19_subjects"):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.45, width_ratios=[1.25, 1]))
        s = rd("voice_nested_total_all19_subjects"); order = VOICE_MODELS
        bp = ax[0].boxplot([s[s.model == m].MAE for m in order], vert=False, widths=.6, showfliers=True, patch_artist=True,
                           flierprops=dict(markersize=3), medianprops=dict(color="k"))
        for b, m in zip(bp["boxes"], order):
            b.set_facecolor(GR if m == "Mean predictor" else BL); b.set_alpha(.6)
        ax[0].set_yticks(range(1, len(order) + 1), order); ax[0].invert_yaxis()
        ax[0].set_xlabel("MAE per subject (UPDRS points, n = 42)"); ax[0].set_title("(a) Subject-level error", loc="left", fontsize=9)
        for m, c, mk in (("Random Forest", OR, "o"), ("GCN", BL, "^")):
            q = s[s.model == m]; ax[1].scatter(q.mean_y, q.bias, s=14, color=c, marker=mk, label=m, alpha=.8, lw=0)
        ax[1].axhline(0, color="k", lw=.8, ls="--"); ax[1].set_xlabel("Subject's mean total UPDRS"); ax[1].set_ylabel("Mean error (predicted − true)")
        ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("(b) Error against severity", loc="left", fontsize=9)
        fig.savefig(f"{fd}/fig_voice_subject_errors.png"); plt.close(fig)

    if has("clinical_main"):
        s = rd("clinical_main"); fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.3), sharey=True, gridspec_kw=dict(wspace=.08))
        for a, (f, r) in zip(ax, s.groupby("features", sort=False)):
            yy = np.arange(len(r))
            for k, c, mk, o in (("Accuracy", OR, "o", -.15), ("BalancedAcc", BL, "s", .15)):
                a.errorbar(r[k], yy + o, xerr=[r[k] - r[k + "_lo"], r[k + "_hi"] - r[k]], fmt=mk, color=c, ms=4, lw=1.2,
                           label={"BalancedAcc": "Balanced accuracy"}.get(k, k))
            a.axvline(r[r.model == "Majority class"].Accuracy.iloc[0], color=GR, ls="--", lw=.9)
            a.set_title(f.split(" (")[0].replace(" and", "\nand"), fontsize=8.5, loc="left"); a.set_xlabel("Score (95% CI)")
        ax[0].set_yticks(yy, r.model); ax[0].invert_yaxis(); fig.legend(*ax[2].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.1))
        fig.savefig(f"{fd}/fig_clinical_main.png"); plt.close(fig)

    if has("clinical_ablation"):
        s = pd.concat([rd("clinical_main"), rd("clinical_ablation")]); ms = ["Linear", "XGBoost", "Random Forest", "GCN"]
        w = s[s.model.isin(ms)].pivot_table(index="features", columns="model", values="BalancedAcc", sort=False)[ms]
        fig, a = plt.subplots(figsize=(6, 5.4)); im = a.imshow(w, cmap="Blues", vmin=.5, vmax=1, aspect="auto")
        for i, j in itertools.product(range(len(w)), range(4)):
            a.text(j, i, f"{w.iloc[i, j]:.3f}", ha="center", va="center", fontsize=8, color="w" if w.iloc[i, j] > .78 else "k")
        a.set_xticks(range(4), ms); a.set_yticks(range(len(w)), w.index); fig.colorbar(im, label="Balanced accuracy")
        fig.savefig(f"{fd}/fig_clinical_ablation.png"); plt.close(fig)

    if has("clinical_xai_ranks"):
        r = rd("clinical_xai_ranks"); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(wspace=.3))
        for a, (t, b) in zip(ax, r.groupby("features", sort=False)):
            w = b.pivot(index="feature", columns="method", values="rank")
            x, v = w["SHAP (XGBoost)"], w["Saliency (GCN)"]; a.scatter(x, v, s=14, color=BL)
            a.plot([1, len(w)], [1, len(w)], color=GR, ls="--", lw=.8)
            for f in x.nsmallest(7).index:
                a.annotate(f, (x[f], v[f]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
            a.set_xlabel("SHAP rank (XGBoost)"); a.set_ylabel("Saliency rank (GCN)"); a.set_title(t, fontsize=8.5, loc="left")
        fig.savefig(f"{fd}/fig_xai_agreement.png"); plt.close(fig)


# =====================================================================================
# MAIN  (no argparse — edit the CONFIG block at the top instead)
# =====================================================================================
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if PART in ("all", "clinical"):
        run_clinical(CLIN, OUT, REPS, JOBS)
    if PART in ("all", "voice"):
        run_voice(TELE, OUT, REPS, JOBS)
    figures(OUT)
    shutil.make_archive(OUT.rstrip("/"), "zip", OUT)
    print(f"Done in {(time.time()-t0)/60:.1f} min. Send back: {OUT}.zip")

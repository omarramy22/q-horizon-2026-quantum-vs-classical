"""Data, models and the fair-comparison protocol (one code path for quantum and classical)."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sim import *
from vqc import VQC

CS = [1, 10, 100]                       # C grid shared by RBF-SVM and quantum kernels
G_Q = [0.1, 0.25, 0.5, 1]                 # data-scale (bandwidth) grid for quantum kernels
G_PROJ = [0.1, 0.3, 1, 3]               # projected-kernel gamma grid
# 12 configs per model everywhere -> same tuning budget
QSPECS = {
    "Q-angle":      dict(enc="reup", reps=1, ent="none"),
    "Q-reup2-lin":  dict(enc="reup", reps=2, ent="linear"),
    "Q-zz1-none":   dict(enc="zz", reps=1, ent="none"),
    "Q-zz1-lin":    dict(enc="zz", reps=1, ent="linear"),
    "Q-zz2-lin":    dict(enc="zz", reps=2, ent="linear"),
    "Q-zz2-full":   dict(enc="zz", reps=2, ent="full"),
    "Q-proj-reup2": dict(enc="reup", reps=2, ent="linear", proj=True),
    "Q-amp":        dict(enc="amp"),
}


# ---------------------------------------------------------------- data
def load(name, seed=0):
    if name == "breast_cancer":
        d = load_breast_cancer(); return d.data, d.target
    if name == "breast_null":  # shuffled labels: every model must sit at chance
        X, y = load("breast_cancer"); return X, np.random.default_rng(seed).permutation(y)
    if name == "digits35":
        d = load_digits(); m = np.isin(d.target, [3, 5]); return d.data[m], (d.target[m] == 5).astype(int)
    if name == "synth_q":  # labels from a random observable on the ZZ(reps=2, linear) feature map (Havlicek-style)
        rng = np.random.default_rng(seed); n = 4
        X = rng.normal(size=(1200, n)); psi = zz_state(X, n, 2, "linear")
        U = np.linalg.qr(rng.normal(size=(2 ** n,) * 2) + 1j * rng.normal(size=(2 ** n,) * 2))[0]
        D = np.diag(rng.permutation(np.r_[np.ones(2 ** (n - 1)), -np.ones(2 ** (n - 1))]))
        f = np.einsum("ni,ij,nj->n", psi.conj(), U @ D @ U.conj().T, psi).real
        keep = np.abs(f - np.median(f)) > 0.05
        return X[keep], (f[keep] > np.median(f)).astype(int)
    raise ValueError(name)


def prep(X, tr, n, pca=True):
    """Standardise (+PCA to n) using the TRAIN rows only, then unit variance per feature."""
    Z = StandardScaler().fit(X[tr]).transform(X)
    if pca and n < X.shape[1]:
        Z = PCA(n, random_state=0).fit(Z[tr]).transform(Z)
    s = Z[tr].std(0); s[s == 0] = 1
    return Z / s


# ---------------------------------------------------------------- kernels
def psd_clip(K):
    w, V = np.linalg.eigh((K + K.T) / 2); return (V * np.clip(w, 0, None)) @ V.T


def qkernel(spec, Z, g, shots=None, rng=None):
    """Full N x N kernel for one hyperparameter g (data scale, or gamma for projected kernels)."""
    if spec["enc"] == "amp":
        psi, _ = amp_state(Z); K = fidelity_kernel(psi)
    else:
        n = Z.shape[1]; f = zz_state if spec["enc"] == "zz" else reup_state
        if spec.get("proj"):
            K = projected_kernel(f(Z, n, spec["reps"], spec["ent"]), n, g)
        else:
            K = fidelity_kernel(f(Z * g, n, spec["reps"], spec["ent"]))
    if shots:  # compute-uncompute test: P(all-zeros) = K_ij, estimated with `shots` samples
        iu = np.triu_indices(len(K), 1); S = np.eye(len(K))
        S[iu] = rng.binomial(shots, np.clip(K[iu], 0, 1)) / shots
        K = psd_clip(S + np.triu(S, 1).T)
    return K


def g_geo(KQ, KC, lam=1e-2):
    """Huang et al. 2021 geometric difference g(K_C||K_Q) (App. F, eq. F19, Tr K = N). Large => quantum kernel
    offers something the classical kernel lacks. lam fixed (paper tunes it under a training-error bound; not done here)."""
    N = len(KQ); KQ = KQ * N / np.trace(KQ); KC = KC * N / np.trace(KC)
    def sq(K):
        w, V = np.linalg.eigh(K); return (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    wc, Vc = np.linalg.eigh(KC); wc = np.clip(wc, 0, None)
    M = (Vc * (wc / (wc + lam) ** 2)) @ Vc.T   # sqrtKC (KC+lam)^-2 sqrtKC
    sQ = sq(KQ)
    return float(np.sqrt(np.linalg.eigvalsh(sQ @ M @ sQ).max()))


def kta(K, y):
    t = 2.0 * y - 1; return float(t @ K @ t / (len(y) * np.linalg.norm(K)))


# ---------------------------------------------------------------- classical models (12 configs each)
def classical_models(nf):
    r = lambda C: LogisticRegression(C=C, max_iter=2000)
    out = {
        "C-logreg": ("X", [(f"C={C:.3g}", lambda C=C: r(C)) for C in np.logspace(-3, 3, 12)]),
        "C-linsvm": ("X", [(f"C={C:.3g}", lambda C=C: LinearSVC(C=C, max_iter=20000)) for C in np.logspace(-3, 3, 12)]),
        "C-rbf":    ("X", [(f"g={g},C={C}", lambda g=g, C=C: SVC(C=C, gamma=g / nf)) for g in G_Q for C in CS]),
        "C-rf":     ("X", [(f"n={e},d={d}", lambda e=e, d=d: RandomForestClassifier(e, max_depth=d, random_state=0))
                           for e in (30, 60, 100) for d in (2, 4, 6, None)]),
        "C-mlp":    ("X", [(f"h={h},a={a}", lambda h=h, a=a: MLPClassifier(h, alpha=a, max_iter=300, random_state=0))
                           for h in ((8,), (16,), (32,), (16, 16)) for a in (1e-4, 1e-2, 1)]),
    }
    return out


def _fit_score(kind, M, mk, y, tr, te):
    est = mk()
    if kind == "K":
        est.fit(M[np.ix_(tr, tr)], y[tr]); return est.decision_function(M[np.ix_(te, tr)])
    est.fit(M[tr], y[tr])
    return est.decision_function(M[te]) if hasattr(est, "decision_function") else est.predict_proba(M[te])[:, 1] - 0.5


def _metrics(s, yt):
    p = (s > 0).astype(int)
    return dict(acc=float((p == yt).mean()), bacc=balanced_accuracy_score(yt, p),
                auc=roc_auc_score(yt, s) if len(set(yt)) > 1 else np.nan)


def _tune_and_test(cands, y, tr, te, seed):
    """cands: list of (label, kind, matrix, factory). Inner 3-fold CV on train picks the config; test untouched until then."""
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(tr, y[tr]))
    cv = []
    for _, kind, M, mk in cands:
        cv.append(np.mean([balanced_accuracy_score(y[tr[b]], _fit_score(kind, M, mk, y, tr[a], tr[b]) > 0) for a, b in inner]))
    return cv


def run_split(split_id, X, y, tr, te, n, dataset, qnames, shots=None, train_size=None, diag=False, pca=True, seed=0):
    rng = np.random.default_rng(seed * 1000 + split_id)
    if train_size and train_size < len(tr):
        tr = tr[train_test_split(np.arange(len(tr)), train_size=train_size, stratify=y[tr], random_state=split_id)[0]]
    Z = prep(X, tr, n, pca); nf = Z.shape[1]; rows = []
    models = {}
    for name, (kind, cl) in classical_models(nf).items():
        models[name] = [(l, "X", Z, mk) for l, mk in cl]
    KC = [None]
    if diag:
        KC = [np.exp(-(g / nf) * ((Z[:, None] - Z[None]) ** 2).sum(-1)) for g in G_Q]
    if "Q-vqc" in qnames:  # trained variational circuit: 12 configs = 3 depths x 2 entanglement x 2 input scales
        models["Q-vqc"] = [(f"L={L},{e},g={g}", "X", Z, lambda L=L, e=e, g=g: VQC(L, e, g))
                           for L in (1, 2, 3) for e in ("none", "linear") for g in (0.5, 1.0)]
    for q in [q for q in qnames if q in QSPECS]:
        spec = QSPECS[q]
        if spec["enc"] == "amp":
            cs = []
            for C in np.logspace(-1, 3, 12):
                cs.append((f"C={C:.3g}", "K", qkernel(spec, Z, 1, shots, rng), lambda C=C: SVC(kernel="precomputed", C=C)))
            models[q] = cs; gs = [None]
        else:
            gs = G_PROJ if spec.get("proj") else G_Q
            models[q] = [(f"g={g},C={C}", "K", Kg, lambda C=C: SVC(kernel="precomputed", C=C))
                         for g in gs for Kg in [qkernel(spec, Z, g, shots, rng)] for C in CS]
    for name, cands in models.items():
        cv = _tune_and_test(cands, y, tr, te, split_id)
        b = int(np.argmax(cv))
        m = _metrics(_fit_score(cands[b][1], cands[b][2], cands[b][3], y, tr, te), y[te])
        rows.append(dict(dataset=dataset, n=n, model=name, split=split_id, ntrain=len(tr), shots=shots or 0,
                         chosen=cands[b][0], inner_cv=cv[b], **m))
        if diag and name in QSPECS and name in qnames and QSPECS[name]["enc"] != "amp":  # per-bandwidth outcome + diagnostics
            gs = G_PROJ if QSPECS[name].get("proj") else G_Q
            for gi, g in enumerate(gs):
                sub = [(c, v) for c, v in zip(cands, cv) if c[0].startswith(f"g={g},")]
                c = max(sub, key=lambda t: t[1])[0]
                m2 = _metrics(_fit_score(c[1], c[2], c[3], y, tr, te), y[te])
                K = c[2][np.ix_(tr, tr)]; off = K[np.triu_indices(len(K), 1)]
                rows.append(dict(dataset=dataset, n=n, model=name + "@g", g=g, split=split_id, ntrain=len(tr),
                                 acc_g=m2["acc"], bacc_g=m2["bacc"], conc_var=float(off.var()), kta=kta(K, y[tr]),
                                 g_geo=min(g_geo(K, KC_[np.ix_(tr, tr)]) for KC_ in KC)))
    return rows


def evaluate(dataset, n, qnames, folds=5, repeats=3, n_jobs=-1, pca=True, **kw):
    X, y = load(dataset)
    spl = list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=0).split(X, y))
    rows = Parallel(n_jobs=n_jobs)(delayed(run_split)(i, X, y, tr, te, n, dataset, qnames, pca=pca, **kw)
                                   for i, (tr, te) in enumerate(spl))
    return pd.DataFrame([r for rr in rows for r in rr])


def nb_test(d, n_test, n_train):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-split differences d. Returns (mean, p)."""
    d = np.asarray(d, float); J = len(d)
    if d.std(ddof=1) == 0: return d.mean(), 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    return d.mean(), 2 * stats.t.sf(abs(t), J - 1)


def summarize(df, metric="bacc"):
    """Mean +- std over splits per model, plus corrected t-test of every model vs the best classical model."""
    base = df[df.model.str.match(r"^(C|Q)-") & ~df.model.str.endswith("@g")]
    piv = base.pivot_table(index="split", columns="model", values=metric)
    ntr = int(base.ntrain.iloc[0]); nte = int(round(ntr / 4))  # 5-fold: test = train/4
    best = piv[[c for c in piv if c.startswith("C-")]].mean().idxmax()
    out = []
    for m in piv:
        mean, p = nb_test(piv[m] - piv[best], nte, ntr) if m != best else (0.0, np.nan)
        out.append(dict(model=m, mean=piv[m].mean(), std=piv[m].std(), diff_vs_best_classical=mean, p_corrected=p))
    o = pd.DataFrame(out); pv = o.p_corrected.dropna().sort_values()  # Holm step-down over the tests in this table
    adj, run = {}, 0.0
    for k, (i, p) in enumerate(pv.items()):
        run = max(run, min(1.0, p * (len(pv) - k))); adj[i] = run
    o["p_holm"] = pd.Series(adj)
    return o.sort_values("mean", ascending=False), best

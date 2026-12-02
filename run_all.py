"""Reproduce everything:  python run_all.py            (full, ~35 min on 12 cores)
                         python run_all.py --quick     (smoke test, ~13 min on 12 cores)
Outputs: results/*.csv, results/summary.md, figs/*.png.  All seeds fixed."""
import argparse, os, warnings, time
os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from core import *

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--stages", default="main,controls,lc,shots,conc,diag,vqc,noise")
a = ap.parse_args(); R = 1 if a.quick else a.repeats; stages = a.stages.split(",")
os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
ALLQ = [q for q in QSPECS if q != "Q-amp"]; NS = [4] if a.quick else [4, 6, 8]
md = open("results/summary.md", "w" if "main" in stages else "a", encoding="utf-8")
def log(s): print(s, flush=True); md.write(s + "\n"); md.flush()
def tab(df): return "```\n" + df.round(3).to_string(index=False) + "\n```"
t0 = time.time()

if "main" in stages:  # Experiment A: encoding x entanglement x depth ablation + fair comparison on real data
    frames = []
    for ds in ["breast_cancer", "digits35"]:
        for n in NS:
            df = evaluate(ds, n, ALLQ + ["Q-amp"], repeats=R, diag=True); frames.append(df)
            s, best = summarize(df); log(f"\n## {ds}, n={n} features/qubits (best classical: {best})\n" + tab(s))
            print(f"[{time.time()-t0:.0f}s]")
    if not a.quick:  # amplitude encoding of the raw 64 pixels into 6 qubits vs classical on the same 64 features
        df = evaluate("digits35", 64, ["Q-amp"], repeats=R); frames.append(df)
        s, best = summarize(df); log(f"\n## digits35, 64 raw pixels -> 6 qubits (amplitude) (best classical: {best})\n" + tab(s))
    pd.concat(frames).to_csv("results/main.csv", index=False)

if "controls" in stages:  # Experiment: positive control (quantum-structured labels) and null control (shuffled labels)
    df = evaluate("synth_q", 4, ALLQ, repeats=R, pca=False); df.to_csv("results/control_positive.csv", index=False)
    s, best = summarize(df); log(f"\n## POSITIVE control: synthetic labels from the ZZ(reps=2,linear) map, n=4 (best classical: {best})\n" + tab(s))
    df = evaluate("breast_null", 6, ["Q-angle", "Q-zz1-lin"], repeats=R); df.to_csv("results/control_null.csv", index=False)
    s, best = summarize(df); log("\n## NULL control: shuffled labels (all should be ~0.5 balanced accuracy)\n" + tab(s))

if "lc" in stages:  # Experiment: learning curves
    frames = []
    for ds in ["breast_cancer", "digits35"]:
        for m in ([32, 128] if a.quick else [16, 32, 64, 128, 256]):
            frames.append(evaluate(ds, 6, ["Q-angle", "Q-zz1-lin"], repeats=1, train_size=m))
    lc = pd.concat(frames); lc.to_csv("results/learning_curve.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, ds in enumerate(["breast_cancer", "digits35"]):
        g = lc[lc.dataset == ds].groupby(["model", "ntrain"]).bacc.agg(["mean", "std"]).reset_index()
        for mname, d in g.groupby("model"):
            ax[k].errorbar(d.ntrain, d["mean"], d["std"], label=mname, marker="o", ms=3, lw=1.2 if mname.startswith("Q") else .8,
                           ls="-" if mname.startswith("Q") else ":", capsize=2)
        ax[k].set_xscale("log"); ax[k].set_title(ds); ax[k].set_xlabel("training samples"); ax[k].set_ylabel("balanced acc.")
    ax[1].legend(fontsize=6, ncol=2); plt.tight_layout(); plt.savefig("figs/learning_curves.png", dpi=160); plt.close()
    log("\n## Learning curves (n=6): see figs/learning_curves.png, results/learning_curve.csv")

if "shots" in stages:  # Experiment: finite-shot kernel estimation
    rows = []
    for sh in ([1024] if a.quick else [64, 256, 1024, 4096]):
        rows.append(evaluate("breast_cancer", 6, ["Q-zz1-lin", "Q-angle"], repeats=1, shots=sh).query("model.str.startswith('Q')"))
    rows.append(evaluate("breast_cancer", 6, ["Q-zz1-lin", "Q-angle"], repeats=1).query("model.str.startswith('Q')"))
    sh = pd.concat(rows); sh.to_csv("results/shots.csv", index=False)
    log("\n## Finite shots (breast cancer, n=6; shots=0 means exact)\n" + tab(sh.groupby(["model", "shots"]).bacc.agg(["mean", "std"]).reset_index()))

if "conc" in stages:  # Experiment B1: kernel concentration vs qubits
    X, y = load("breast_cancer"); rng = np.random.default_rng(0); idx = rng.choice(len(X), 200, replace=False)
    allidx = np.arange(len(X)); res = []
    for n in range(2, 11):
        Z = prep(X, allidx, n)[idx]
        for q in ["Q-angle", "Q-reup2-lin", "Q-zz1-lin", "Q-zz2-full", "Q-proj-reup2"]:
            for g in [0.25, 1.0]:
                K = qkernel(QSPECS[q], Z, g); off = K[np.triu_indices(len(K), 1)]
                res.append(dict(n=n, model=q, g=g, var=off.var(), mean=off.mean()))
    cc = pd.DataFrame(res); cc.to_csv("results/concentration.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, g in enumerate([0.25, 1.0]):
        for q, d in cc[cc.g == g].groupby("model"): ax[k].semilogy(d.n, d["var"], marker="o", ms=3, label=q)
        ax[k].set_title(f"data scale / gamma = {g}", fontsize=10); ax[k].set_xlabel("qubits n")
    ax[0].set_ylabel("Var[K(x,y)]"); ax[1].legend(fontsize=6); plt.tight_layout(); plt.savefig("figs/concentration.png", dpi=160); plt.close()
    log("\n## Kernel concentration vs qubits: see figs/concentration.png")

if "diag" in stages:  # Experiment B2: do pre-training diagnostics predict the outcome?
    m = pd.read_csv("results/main.csv")
    best = m[m.model.str.startswith("C-")].groupby(["dataset", "n", "split"]).bacc.max().rename("best_classical")
    d = m[m.model.str.endswith("@g")].join(best, on=["dataset", "n", "split"])
    d["gap"] = d.bacc_g - d.best_classical; d["log_conc"] = np.log10(d.conc_var)
    d.to_csv("results/diagnostics.csv", index=False)
    out = []
    for name, dd in [("all", d)] + list(d.groupby("dataset")):
        for col in ["g_geo", "log_conc", "kta"]:
            r, p = spearmanr(dd[col], dd.gap); r2, p2 = spearmanr(dd[col], dd.bacc_g)
            out.append(dict(subset=name, diagnostic=col, rho_vs_gap=r, p_gap=p, rho_vs_abs_acc=r2, N=len(dd)))
    log("\n## Spearman rho: pre-training diagnostic vs outcome (gap = quantum bacc - best classical bacc, same split)\n" + tab(pd.DataFrame(out)))
    fam = []  # within one circuit family (dataset, n, circuit) the variation is only across bandwidths/splits
    for (ds, n, mod), dd in d.groupby(["dataset", "n", "model"]):
        for col in ["g_geo", "log_conc", "kta"]:
            if dd[col].nunique() > 3: fam.append(dict(dataset=ds, n=n, circuit=mod, diagnostic=col, rho=spearmanr(dd[col], dd.gap)[0]))
    fam = pd.DataFrame(fam); log("\n## Within-circuit Spearman rho (median over dataset/n/circuit groups; removes between-circuit effects)\n"
                              + tab(fam.groupby("diagnostic").rho.agg(["median", "min", "max", "count"]).reset_index()))
    fam.to_csv("results/diagnostics_within.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for k, (col, lab) in enumerate([("g_geo", "geometric difference g"), ("log_conc", "log10 Var[K offdiag]"), ("kta", "kernel-target alignment")]):
        for ds, dd in d.groupby("dataset"): ax[k].scatter(dd[col], dd.gap, s=6, alpha=.5, label=ds)
        ax[k].axhline(0, c="k", lw=.6); ax[k].set_xlabel(lab)
    ax[0].set_ylabel("quantum - best classical (bacc)"); ax[0].legend(fontsize=6); plt.tight_layout()
    plt.savefig("figs/diagnostics.png", dpi=160); plt.close()

if "vqc" in stages:  # trained variational circuit vs classical, same protocol (n=6)
    frames = []
    for ds in ["breast_cancer", "digits35"]:
        df = evaluate(ds, 6, ["Q-vqc"], repeats=R); frames.append(df)
        s_, best = summarize(df); log(f"\n## VQC (trained, 12 configs: depth x entanglement x input scale), {ds}, n=6 qubits (best classical: {best})\n" + tab(s_))
    pv = pd.concat(frames); pv.to_csv("results/vqc.csv", index=False)
    log("\nVQC chosen configs (mode): " + str(pv[pv.model == "Q-vqc"].groupby("dataset").chosen.agg(lambda x: x.mode()[0]).to_dict()))

if "noise" in stages:  # Qiskit Aer depolarizing noise on the kernel circuits
    from noise import run_noise
    nz = run_noise(); nz.to_csv("results/noise.csv", index=False)
    g = nz.groupby(["circuit", "err_1q", "err_2q"]).agg(bacc=("bacc", "mean"), std=("bacc", "std"), kernel_var=("kernel_var", "first"), kernel_mean=("kernel_mean", "first")).reset_index()
    log("\n## Hardware noise (Aer, depolarizing; breast cancer subset N=100, n=4 qubits, data scale 0.1; err = 1q/2q gate error)\n" + tab(g))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for c, d in g.groupby("circuit"):
        ax.errorbar(range(len(d)), d.bacc, d["std"], marker="o", capsize=2, label=c)
    ax.set_xticks(range(3)); ax.set_xticklabels(["noiseless", "0.1% / 1%", "0.5% / 5%"]); ax.set_xlabel("1q / 2q depolarizing error"); ax.set_ylabel("balanced acc.")
    ax.legend(fontsize=7); plt.tight_layout(); plt.savefig("figs/noise.png", dpi=160); plt.close()

if "main" in stages:  # headline bar chart
    m = pd.read_csv("results/main.csv"); m = m[m.model.str.match(r"^(C|Q)-") & ~m.model.str.endswith("@g")]
    grp = m.groupby(["dataset", "n", "model"]).bacc.agg(["mean", "std"]).reset_index()
    cols = [(d, n) for d in grp.dataset.unique() for n in sorted(grp[grp.dataset == d].n.unique())]
    fig, axs = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.6), sharey=True)
    for ax, (d, n) in zip(np.atleast_1d(axs), cols):
        g = grp[(grp.dataset == d) & (grp.n == n)].sort_values("mean")
        ax.barh(g.model, g["mean"], xerr=g["std"], color=["#c0504d" if s.startswith("Q") else "#4f81bd" for s in g.model])
        ax.set_xlim(0.4, 1); ax.set_title(f"{d} n={n}", fontsize=8); ax.tick_params(labelsize=6)
    plt.tight_layout(); plt.savefig("figs/main_results.png", dpi=160); plt.close()
log(f"\nDone in {time.time()-t0:.0f}s")

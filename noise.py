"""Hardware-noise experiment: fidelity kernels evaluated with Qiskit Aer (density matrix, depolarizing noise on every gate)
via the compute-uncompute test K(x,y) = P(all zeros) after U(x) then U(y)^dagger. Small sample (100 points, 4 qubits) because
each kernel entry is a separate noisy circuit."""
import numpy as np, pandas as pd
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score
from sim import pairs, zz_state, reup_state, fidelity_kernel


def feature_circuit(x, enc):
    n = len(x); qc = QuantumCircuit(n)
    if enc == "angle":
        for i in range(n): qc.ry(float(x[i]), i)
        return qc
    reps, ent = (1, "linear") if enc == "zz1-lin" else (2, "linear")
    for _ in range(reps):
        qc.h(range(n))
        for i in range(n): qc.p(2 * float(x[i]), i)
        for i, j in pairs(n, ent):
            qc.cx(i, j); qc.p(2 * float((np.pi - x[i]) * (np.pi - x[j])), j); qc.cx(i, j)
    return qc


def aer_kernel(X, enc, e1, e2):
    n = X.shape[1]; nm = None
    if e1 > 0:
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(e1, 1), ["ry", "p", "h"])
        nm.add_all_qubit_quantum_error(depolarizing_error(e2, 2), ["cx"])
    sim = AerSimulator(method="density_matrix", noise_model=nm) if nm else AerSimulator(method="density_matrix")
    U = [feature_circuit(x, enc) for x in X]; N = len(X); idx = [(i, j) for i in range(N) for j in range(i, N)]
    circs = []
    for i, j in idx:
        qc = U[i].compose(U[j].inverse()); qc.save_probabilities(); circs.append(qc)
    res = sim.run(circs).result(); K = np.eye(N)
    for k, (i, j) in enumerate(idx):
        K[i, j] = K[j, i] = float(res.data(k)["probabilities"][0])
    return K


def run_noise(seed=0, N=100, n=4, levels=((0, 0), (1e-3, 1e-2), (5e-3, 5e-2)), g=0.1):
    from core import load, prep
    X, y = load("breast_cancer"); rng = np.random.default_rng(seed)
    sub = np.concatenate([rng.choice(np.where(y == c)[0], N // 2 if c else N - N // 2, replace=False) for c in (0, 1)])
    Xs, ys = X[sub], y[sub]; Z = prep(Xs, np.arange(N), n) * g  # unsupervised preprocessing on the 100-point subset
    # integrity check: noiseless Aer == our simulator
    chk = aer_kernel(Z[:6], "zz2-lin", 0, 0)
    assert np.allclose(chk, fidelity_kernel(zz_state(Z[:6], n, 2, "linear")), atol=1e-6), "Aer/numpy mismatch"
    splits = list(StratifiedShuffleSplit(10, test_size=0.25, random_state=0).split(Z, ys)); rows = []
    for enc in ["angle", "zz1-lin", "zz2-lin"]:
        for e1, e2 in levels:
            K = aer_kernel(Z, enc, e1, e2); off = K[np.triu_indices(N, 1)]
            for s, (tr, te) in enumerate(splits):
                inner = list(StratifiedKFold(3, shuffle=True, random_state=s).split(tr, ys[tr]))
                cv = {C: np.mean([balanced_accuracy_score(ys[tr[b]], SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr[a], tr[a])], ys[tr[a]])
                                  .predict(K[np.ix_(tr[b], tr[a])])) for a, b in inner]) for C in (1, 10, 100)}
                C = max(cv, key=cv.get)
                p = SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr, tr)], ys[tr]).predict(K[np.ix_(te, tr)])
                rows.append(dict(circuit=enc, err_1q=e1, err_2q=e2, split=s, bacc=balanced_accuracy_score(ys[te], p),
                                 kernel_var=off.var(), kernel_mean=off.mean()))
            print(enc, e1, e2, "done", flush=True)
    return pd.DataFrame(rows)

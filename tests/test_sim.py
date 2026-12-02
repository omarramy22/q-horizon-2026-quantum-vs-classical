"""Run: python -m pytest tests -q   (or python tests/test_sim.py)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import zz_feature_map
from sim import *

rng = np.random.default_rng(0)


def qiskit_states(circ_fn, X):
    return np.array([Statevector(circ_fn(x)).data for x in X])


def same_up_to_phase(A, B):
    return np.allclose(np.abs(np.einsum("ni,ni->n", A.conj(), B)), 1, atol=1e-9)


def test_zz_vs_qiskit():
    for n, reps, ent in [(3, 1, "linear"), (4, 2, "full"), (4, 1, "none"), (5, 2, "linear")]:
        X = rng.uniform(0, 2 * np.pi, (4, n))
        fm = zz_feature_map(n, reps=reps, entanglement="linear" if ent == "none" else ent)
        if ent == "none":  # qiskit has no 'none'; build it by hand
            def f(x):
                qc = QuantumCircuit(n)
                for _ in range(reps):
                    qc.h(range(n))
                    for i in range(n):
                        qc.p(2 * x[i], i)
                return qc
        else:
            f = lambda x: fm.assign_parameters(list(x))
        assert same_up_to_phase(zz_state(X, n, reps, ent), qiskit_states(f, X)), (n, reps, ent)


def test_reup_vs_qiskit():
    for n, reps, ent in [(3, 1, "none"), (4, 2, "linear"), (4, 2, "full")]:
        X = rng.uniform(0, 2 * np.pi, (4, n))

        def f(x):
            qc = QuantumCircuit(n)
            for _ in range(reps):
                for i in range(n):
                    qc.ry(x[i], i)
                for i, j in pairs(n, ent):
                    qc.cz(i, j)
            return qc
        assert np.allclose(reup_state(X, n, reps, ent), qiskit_states(f, X), atol=1e-9)


def test_angle_closed_form_twin():
    X = rng.normal(size=(20, 5))
    K = fidelity_kernel(reup_state(X, 5, 1, "none"))
    Kc = np.prod(np.cos((X[:, None, :] - X[None, :, :]) / 2) ** 2, axis=-1)
    assert np.allclose(K, Kc)


def test_amplitude_is_poly2():
    X = rng.normal(size=(20, 8))
    psi, k = amp_state(X)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    assert k == 3 and np.allclose(fidelity_kernel(psi), (Xn @ Xn.T) ** 2)


def test_projected_matches_bruteforce():
    n = 3
    X = rng.normal(size=(5, n))
    psi = zz_state(X, n, 1, "linear")
    # brute-force reduced states via density matrices
    def rho1(v, i):
        t = v.reshape(2 ** (n - 1 - i), 2, 2 ** i)
        return np.einsum("aib,ajb->ij", t, t.conj())
    D = np.array([[sum(np.linalg.norm(rho1(psi[a], i) - rho1(psi[b], i)) ** 2 for i in range(n))
                   for b in range(5)] for a in range(5)])
    assert np.allclose(projected_kernel(psi, n, 0.7), np.exp(-0.7 * D))


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)

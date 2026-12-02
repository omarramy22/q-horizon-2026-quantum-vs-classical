"""Minimal numpy statevector simulator for the encodings used in the study.
Qubit i = bit i of the basis index (little-endian, same as Qiskit).
States are batched: shape (N, 2**n), one row per data point."""
import numpy as np
from itertools import combinations


def pairs(n, ent):
    if ent == "none":
        return []
    if ent == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if ent == "full":
        return list(combinations(range(n), 2))
    raise ValueError(ent)


def _bits(n):
    return (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1


def _hadamards(psi, n):
    N = psi.shape[0]
    psi = psi.reshape((N,) + (2,) * n)
    for ax in range(1, n + 1):
        a, b = np.take(psi, 0, axis=ax), np.take(psi, 1, axis=ax)
        psi = np.stack([a + b, a - b], axis=ax) / np.sqrt(2)
    return psi.reshape(N, -1)


def zz_state(X, n, reps=1, ent="linear"):
    """Havlicek et al. 2019 ZZ feature map: (H, P(2x_i), ZZ phases 2(pi-xi)(pi-xj)) x reps."""
    X = np.asarray(X, float)
    B = _bits(n)
    psi = np.full((len(X), 2 ** n), 2 ** (-n / 2), complex)  # H^n |0>
    for r in range(reps):
        if r:
            psi = _hadamards(psi, n)
        phase = 2 * X @ B.T
        for i, j in pairs(n, ent):
            phase += 2 * np.outer((np.pi - X[:, i]) * (np.pi - X[:, j]), B[:, i] ^ B[:, j])
        psi = psi * np.exp(1j * phase)
    return psi


def reup_state(X, n, reps=1, ent="none"):
    """Data re-uploading: reps x [RY(x_i) on every qubit, then CZ pattern]. reps=1, ent=none is plain angle encoding."""
    X = np.asarray(X, float)
    N = len(X)
    B = _bits(n)
    psi = np.zeros((N, 2 ** n), complex)
    psi[:, 0] = 1
    for _ in range(reps):
        for i in range(n):
            ax = n - i  # axis of qubit i in the (N,2,..,2) reshape
            t = psi.reshape((N,) + (2,) * n)
            a, b = np.take(t, 0, axis=ax), np.take(t, 1, axis=ax)
            c = np.cos(X[:, i] / 2).reshape((N,) + (1,) * (n - 1))
            s = np.sin(X[:, i] / 2).reshape((N,) + (1,) * (n - 1))
            psi = np.stack([c * a - s * b, s * a + c * b], axis=ax).reshape(N, -1)
        for i, j in pairs(n, ent):
            psi = psi * (1 - 2 * (B[:, i] & B[:, j]))
    return psi


def amp_state(X):
    """Amplitude encoding: pad to 2**k, L2-normalise. Returns (state, k)."""
    X = np.asarray(X, float)
    k = int(np.ceil(np.log2(X.shape[1])))
    P = np.zeros((len(X), 2 ** k))
    P[:, : X.shape[1]] = X
    return (P / np.linalg.norm(P, axis=1, keepdims=True)).astype(complex), k


def fidelity_kernel(psi):
    return np.abs(psi.conj() @ psi.T) ** 2


def bloch(psi, n):
    """Per-qubit Bloch vectors (N, 3n) from the one-qubit reduced states."""
    N = len(psi)
    out = []
    for i in range(n):
        t = psi.reshape(N, 2 ** (n - 1 - i), 2, 2 ** i)
        p0, p1 = t[:, :, 0, :], t[:, :, 1, :]
        r00 = (np.abs(p0) ** 2).sum((1, 2))
        r11 = (np.abs(p1) ** 2).sum((1, 2))
        r01 = (p0 * p1.conj()).sum((1, 2))
        out += [2 * r01.real, -2 * r01.imag, r00 - r11]
    return np.stack(out, axis=1)


def projected_kernel(psi, n, gamma):
    """Huang et al. 2021 projected kernel exp(-gamma * sum_i ||rho_i(x)-rho_i(y)||_F^2); ||.||_F^2 = |r-r'|^2 / 2."""
    F = bloch(psi, n)
    sq = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1) / 2
    return np.exp(-gamma * sq)

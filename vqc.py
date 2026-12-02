"""Variational quantum classifier (data re-uploading), trained by autograd through a torch statevector simulator.
Circuit: L x [ RY(gamma*x_i) on every qubit ; trainable RZ(phi)RY(theta) on every qubit ; CZ chain (if ent='linear') ].
Prediction: f(x) = w * <Z_0> + b (w, b trainable); loss = logistic. Parameters: 2*n*L + 2."""
import numpy as np, torch
from sim import pairs


class VQC:
    def __init__(self, layers=2, ent="linear", gamma=1.0, epochs=80, lr=0.1, seed=0):
        self.layers, self.ent, self.gamma, self.epochs, self.lr, self.seed = layers, ent, gamma, epochs, lr, seed

    def _apply(self, psi, U, i, n):  # U: (2,2) shared or (N,2,2) per-sample, on qubit i
        N = psi.shape[0]; t = psi.reshape(N, 2 ** (n - 1 - i), 2, 2 ** i)
        out = torch.einsum("nck,nakb->nacb", U, t) if U.dim() == 3 else torch.einsum("ck,nakb->nacb", U, t)
        return out.reshape(N, -1)

    def _forward(self, X, th, ph, w, b):
        N, n = X.shape; idx = torch.arange(2 ** n)
        psi = torch.zeros(N, 2 ** n, dtype=torch.complex128); psi[:, 0] = 1
        for l in range(self.layers):
            for i in range(n):
                c, s = torch.cos(self.gamma * X[:, i] / 2), torch.sin(self.gamma * X[:, i] / 2)
                U = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex128)
                psi = self._apply(psi, U, i, n)
                a, p = th[l, i], ph[l, i]
                RY = torch.stack([torch.stack([torch.cos(a / 2), -torch.sin(a / 2)]), torch.stack([torch.sin(a / 2), torch.cos(a / 2)])])
                RZ = torch.diag(torch.stack([torch.exp(-0.5j * p), torch.exp(0.5j * p)]))
                psi = self._apply(psi, RZ @ RY.to(torch.complex128), i, n)
            for i, j in pairs(n, self.ent):
                psi = psi * (1 - 2 * (((idx >> i) & 1) & ((idx >> j) & 1))).to(torch.complex128)
        z0 = 1 - 2 * (idx & 1).double()
        return w * (psi.abs() ** 2 @ z0) + b

    def fit(self, X, y):
        torch.manual_seed(self.seed); torch.set_num_threads(1)
        X = torch.tensor(X, dtype=torch.float64); y = torch.tensor(y, dtype=torch.float64); n = X.shape[1]
        self.th = (0.1 * torch.randn(self.layers, n, dtype=torch.float64)).requires_grad_()
        self.ph = (0.1 * torch.randn(self.layers, n, dtype=torch.float64)).requires_grad_()
        self.w = torch.tensor(3.0, dtype=torch.float64, requires_grad=True); self.b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([self.th, self.ph, self.w, self.b], lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(self._forward(X, self.th, self.ph, self.w, self.b), y)
            loss.backward(); opt.step()
        return self

    def decision_function(self, X):
        with torch.no_grad():
            return self._forward(torch.tensor(X, dtype=torch.float64), self.th, self.ph, self.w, self.b).numpy()

"""Probabilistic PCA fitted by EM with structurally missing columns.

Missingness is structural: an activity type that a module does not have is NaN for every student
of that module. So the missing-data pattern is constant inside a module and the E-step can be done
per module (pattern), which keeps the EM fast.
"""
import numpy as np


def _patterns(X, groups):
    out = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        obs = ~np.isnan(X[idx]).all(axis=0)
        out.append((g, idx, obs))
    return out


class PPCA:
    def __init__(self, k, n_iter=25, seed=0):
        self.k, self.n_iter, self.seed = k, n_iter, seed

    def fit(self, X, groups):
        n, D = X.shape
        k = self.k
        self.mu_ = np.nan_to_num(np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0))
        Xc = (X - self.mu_).astype(np.float32)
        pats = _patterns(Xc, groups)
        # init from SVD of the zero-filled, centered matrix
        rng = np.random.default_rng(self.seed)
        Z = np.nan_to_num(Xc)
        Q = rng.standard_normal((D, k + 10)).astype(np.float32)
        Y = Z @ Q
        for _ in range(2):
            Y = Z @ (Z.T @ Y)
        Qb, _ = np.linalg.qr(Y)
        _, S, Vt = np.linalg.svd(Qb.T @ Z, full_matrices=False)
        W = (Vt[:k].T * (S[:k] / np.sqrt(n))).astype(np.float64)
        sigma2 = float(max(np.var(Z) * 0.1, 1e-3))
        Xo = {g: Xc[idx][:, obs] for g, idx, obs in pats}
        ss = {g: float((Xo[g].astype(np.float64) ** 2).sum()) for g, _, _ in pats}
        n_obs_total = sum(len(idx) * obs.sum() for _, idx, obs in pats)
        # dimensions grouped by which patterns observe them (needed for the W update)
        sig = np.array([[o[2][j] for o in pats] for j in range(D)])
        sig_keys, inv = np.unique(sig, axis=0, return_inverse=True)
        for _ in range(self.n_iter):
            S1, S2 = {}, {}
            for g, idx, obs in pats:
                Wo = W[obs]
                Minv = np.linalg.inv(Wo.T @ Wo + sigma2 * np.eye(k))
                Ez = (Xo[g] @ Wo) @ Minv
                S2[g] = len(idx) * sigma2 * Minv + Ez.T @ Ez
                S1[g] = Xo[g].T @ Ez  # |o| x k
            Wn = np.zeros_like(W)
            for si, key in enumerate(sig_keys):
                dims = np.where(inv.ravel() == si)[0]
                if not key.any():
                    continue
                A = np.zeros((len(dims), k))
                B = np.zeros((k, k))
                for pi, (g, idx, obs) in enumerate(pats):
                    if key[pi]:
                        pos = np.cumsum(obs) - 1
                        A += S1[g][pos[dims]]
                        B += S2[g]
                Wn[dims] = A @ np.linalg.inv(B)
            W = Wn
            tot = 0.0
            for g, idx, obs in pats:
                Wo = W[obs]
                tot += ss[g] - 2 * float((Wo * S1[g]).sum()) + float(np.trace(S2[g] @ (Wo.T @ Wo)))
            sigma2 = max(tot / n_obs_total, 1e-6)
        U, S, _ = np.linalg.svd(W, full_matrices=False)
        self.W_, self.sigma2_ = U * S, sigma2
        return self

    def transform(self, X, groups, k=None):
        k = k or self.k
        Xc = X - self.mu_
        out = np.zeros((len(X), k), dtype=np.float32)
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            obs = ~np.isnan(Xc[idx]).all(axis=0)
            Wo = self.W_[obs][:, :k]
            Minv = np.linalg.inv(Wo.T @ Wo + self.sigma2_ * np.eye(k))
            out[idx] = ((Xc[idx][:, obs] @ Wo) @ Minv).astype(np.float32)
        return out

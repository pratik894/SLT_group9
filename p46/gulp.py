"""Distances between representations: GULP plus the CCA, linear CKA and Procrustes baselines.

GULP is from Boix-Adsera, Lawrence, Stepaniants and Rigollet, "GULP: a prediction-based
metric between representations", NeurIPS 2022 (arXiv 2210.06545).

A representation is a matrix X of shape [n, k]: the same n inputs (here, token positions)
passed through a model, one k-dimensional vector each. Following the paper, every
representation is centered and scaled so that E||f(X)||^2 = 1 (so tr(Sigma) = 1).

With Sigma_a = U diag(s) U^T, Sigma_b = V diag(t) V^T and C = U^T Sigma_ab V, the plug-in
GULP estimator (paper, Prop. 1 and Sec. 3) is

  d_lambda^2 = sum_i (s_i/(s_i+lambda))^2 + sum_j (t_j/(t_j+lambda))^2
               - 2 sum_ij C_ij^2 / ((s_i+lambda)(t_j+lambda)),

so one eigendecomposition per representation gives the distance for every lambda at once.

Meaning: for any regression task eta with ||eta||_{L2} <= 1, the lambda-ridge predictors fit on
the two representations differ by at most d_lambda in L2 (a uniform upper bound; see
test_gulp.py). lambda -> 0 recovers CCA geometry; large lambda behaves like CKA.

Reported quantities (all are 0 for identical representations; larger = more different):
  gulp_<lam>   d_lambda (not squared)
  cca          1 - mean squared canonical correlation (= d_CCA^2 in the paper)
  cka          1 - linear CKA
  procrustes   sqrt(2 - 2 ||Sigma_ab||_*), the orthogonal Procrustes distance between the
               normalized representations (sqrt of the paper's d_Procrustes)
"""
import numpy as np
import torch

DEFAULT_LAMBDAS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def metric_names(lambdas=DEFAULT_LAMBDAS):
    return [f"gulp_{l:g}" for l in lambdas] + ["cca", "cka", "procrustes"]


class Rep:
    """A centered, normalized representation rotated into its covariance eigenbasis."""

    def __init__(self, X, device="cpu", store_dtype=torch.float64, rank_tol=1e-6):
        X = torch.as_tensor(np.asarray(X)).to(device=device, dtype=torch.float64)
        X = X - X.mean(0, keepdim=True)
        X = X / X.pow(2).sum(1).mean().sqrt().clamp_min(1e-30)
        self.n = X.shape[0]
        s, U = torch.linalg.eigh((X.T @ X / self.n).cpu())  # small k x k; CPU is robust on CUDA and ROCm
        s, U = s.to(device), U.to(device)
        self.s = s.clamp_min(0.0)
        self.Z = (X @ U).to(store_dtype)  # columns are uncorrelated with variances s
        self.keep = self.s > rank_tol * self.s.max()  # numerical rank, for CCA only


def cross(a, b):
    """C = U^T Sigma_ab V, the cross-covariance in the two eigenbases."""
    assert a.n == b.n, "representations must be of the same inputs"
    return a.Z.double().T @ b.Z.double() / a.n


def distances(a, b, lambdas=DEFAULT_LAMBDAS):
    """All metrics between two Reps, as a numpy array ordered like metric_names(lambdas)."""
    C = cross(a, b)
    C2 = C * C
    out = []
    for lam in lambdas:
        ia, ib = 1.0 / (a.s + lam), 1.0 / (b.s + lam)
        d2 = ((a.s * ia) ** 2).sum() + ((b.s * ib) ** 2).sum() - 2 * (ia[:, None] * C2 * ib[None, :]).sum()
        out.append(d2.clamp_min(0).sqrt().item())
    # CCA: mean squared canonical correlation over the numerical ranks
    ka, kb = a.keep, b.keep
    rho = (C2[ka][:, kb] / (a.s[ka][:, None] * b.s[kb][None, :])).sum() / min(int(ka.sum()), int(kb.sum()))
    out.append(1.0 - float(rho.clamp(0, 1)))
    # linear CKA: ||Sigma_ab||_F^2 / (||Sigma_a||_F ||Sigma_b||_F); Frobenius norms are rotation invariant
    out.append(1.0 - float(C2.sum() / (a.s.norm() * b.s.norm())))
    # orthogonal Procrustes: min_Q E||phi - Q psi||^2 = 2 - 2 ||Sigma_ab||_* (traces are 1)
    nuc = torch.linalg.svdvals(C).sum()
    out.append(float((2 - 2 * nuc).clamp_min(0).sqrt()))
    return np.array(out)


def gulp_only(a, b, lam):
    """d_lambda for a single lambda (cheaper; used for the all-pairs embedding)."""
    C2 = cross(a, b) ** 2
    ia, ib = 1.0 / (a.s + lam), 1.0 / (b.s + lam)
    d2 = ((a.s * ia) ** 2).sum() + ((b.s * ib) ** 2).sum() - 2 * (ia[:, None] * C2 * ib[None, :]).sum()
    return d2.clamp_min(0).sqrt().item()


def ridge_prediction_gap(Xa, Xb, Y, lam):
    """Population (empirical-measure) check from the paper's definition: fit lambda-ridge on
    each normalized representation for each column of Y (tasks, with mean(y^2) = 1) and return
    the RMS difference of the two predictors for every task. GULP upper-bounds every entry."""
    def norm(X):
        X = np.asarray(X, dtype=np.float64)
        X = X - X.mean(0)
        return X / np.sqrt((X ** 2).sum(1).mean())
    A, B = norm(Xa), norm(Xb)
    n = len(A)
    pa = A @ np.linalg.solve(A.T @ A / n + lam * np.eye(A.shape[1]), A.T @ Y / n)
    pb = B @ np.linalg.solve(B.T @ B / n + lam * np.eye(B.shape[1]), B.T @ Y / n)
    return np.sqrt(((pa - pb) ** 2).mean(0))


def classical_mds(D, dim=2):
    """Classical MDS of a distance matrix D. Returns coordinates and explained fractions."""
    D2 = np.asarray(D, dtype=np.float64) ** 2
    n = len(D2)
    J = np.eye(n) - 1.0 / n
    Bm = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(Bm)
    w, V = w[::-1], V[:, ::-1]
    pos = np.clip(w, 0, None)
    return V[:, :dim] * np.sqrt(pos[:dim]), (pos[:dim] / pos.sum()).tolist()

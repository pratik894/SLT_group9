"""Checks of p46/gulp.py against the paper's properties. Run: python3 -m p46.test_gulp"""
import itertools

import numpy as np

from .gulp import DEFAULT_LAMBDAS, Rep, distances, gulp_only, metric_names, ridge_prediction_gap


def kernel_form(X, Y, lam):
    """Lemma 1: d^2 = E (phi(X)^T S^-l phi(X') - psi(X)^T S^-l psi(X'))^2 over independent X, X'."""
    def K(X):
        X = X - X.mean(0)
        X = X / np.sqrt((X ** 2).sum(1).mean())
        S = X.T @ X / len(X)
        return X @ np.linalg.solve(S + lam * np.eye(X.shape[1]), X.T)
    return np.sqrt(((K(X) - K(Y)) ** 2).mean())


def main():
    rng = np.random.default_rng(0)
    n, k = 600, 20
    X = rng.standard_normal((n, k)) @ rng.standard_normal((k, k))
    Y = np.tanh(X @ rng.standard_normal((k, 30)) + 0.3 * rng.standard_normal((n, 30)))
    Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    names = metric_names()
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name)

    d = dict(zip(names, distances(Rep(X), Rep(Y))))
    for lam in DEFAULT_LAMBDAS[1:]:
        check(f"Prop.1 == Lemma 1 at lambda={lam:g}", abs(d[f"gulp_{lam:g}"] - kernel_form(X, Y, lam)) < 1e-6)
    z = distances(Rep(X), Rep(3.0 * X @ Q + 5.0))  # orthogonal map, rescale, shift
    check("invariant to orthogonal maps + scale + shift (all metrics ~0)", np.abs(z).max() < 1e-5)
    A = rng.standard_normal((k, k))
    z = dict(zip(names, distances(Rep(X), Rep(X @ A))))
    check("CCA is ~0 under an invertible linear map", z["cca"] < 1e-6)
    check("GULP(lambda=0.01) is not 0 under a generic linear map", z["gulp_0.01"] > 1e-2)
    W = rng.standard_normal((n, 25))
    reps = [Rep(M) for M in (X, Y, W)]
    for lam in (1e-3, 1e-1):
        g = {(i, j): gulp_only(reps[i], reps[j], lam) for i, j in itertools.permutations(range(3), 2)}
        check(f"triangle inequality at lambda={lam:g}", all(g[i, j] <= g[i, l] + g[l, j] + 1e-9
                                                          for i, j, l in itertools.permutations(range(3))))
        check(f"symmetric at lambda={lam:g}", abs(g[0, 1] - g[1, 0]) < 1e-9)
    # uniform bound: every unit-norm task's ridge-prediction gap is <= d_lambda
    T = rng.standard_normal((n, 200))
    T = np.concatenate([T, X[:, :5] ** 2, Y[:, :5]], 1)
    T = (T - T.mean(0)) / np.sqrt(((T - T.mean(0)) ** 2).mean(0))
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        gap = ridge_prediction_gap(X, Y, T, lam).max()
        check(f"max task gap {gap:.4f} <= GULP {d[f'gulp_{lam:g}']:.4f} at lambda={lam:g}",
              gap <= d[f"gulp_{lam:g}"] + 1e-9)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)

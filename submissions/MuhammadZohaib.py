"""

Adaptive Neural Network

By: Zohaib Shaikh 
Matrikelnr: 273164

"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _is_binary(z: np.ndarray, tol: float = 1e-9) -> bool:
    z = np.asarray(z, dtype=float).ravel()
    uniq = np.unique(np.round(z, 9))
    return uniq.size <= 2 and np.all(
        (np.abs(uniq - 0.0) < tol) | (np.abs(uniq - 1.0) < tol)
    )


def _sigmoid(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-a))


def _zscore_fit(x: np.ndarray):
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def _zscore_apply(x: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    return (x - mu) / sd


def _ridge_fit(Phi: np.ndarray, y: np.ndarray, lam: float = 1e-6):
    PtP = Phi.T @ Phi
    nfeat = PtP.shape[0]
    A = PtP + lam * np.eye(nfeat)
    b = Phi.T @ y
    return np.linalg.solve(A, b)


def _fit_circle_threshold(xy: np.ndarray, z: np.ndarray):
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
    pos = r2[z > 0.5]
    neg = r2[z <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return None

    # Midpoint between the closest opposite-class radii
    thr = 0.5 * (float(pos.max()) + float(neg.min()))
    return thr


def _predict_circle(xy: np.ndarray, threshold: float):
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
    # Use <= to be safer on boundary points
    return (r2 <= threshold).astype(float)


def _poly2_features(xy: np.ndarray):
    x = xy[:, 0]
    y = xy[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def _fit_poly_classifier(xy: np.ndarray, z: np.ndarray, lam: float = 1e-6):
    Phi = _poly2_features(xy)
    w = _ridge_fit(Phi, z, lam=lam)
    return w


def _predict_poly_classifier(xy: np.ndarray, w: np.ndarray):
    Phi = _poly2_features(xy)
    p = _sigmoid(Phi @ w)
    return (p >= 0.5).astype(float)


def _choose_rbf_gamma(centers: np.ndarray):
    if centers.shape[0] < 2:
        return 1.0
    m = centers.shape[0]
    sub = centers[: min(120, m)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2).ravel()
    d2 = d2[d2 > 0]
    med = float(np.median(d2)) if d2.size else 1.0
    return 1.0 / (2.0 * med) if med > 0 else 1.0


def _rbf_design(xy: np.ndarray, centers: np.ndarray, gamma: float):
    diff = xy[:, None, :] - centers[None, :, :]
    d2 = (diff * diff).sum(axis=2)
    Phi = np.exp(-gamma * d2)
    return np.column_stack([np.ones((xy.shape[0], 1)), Phi])


def _fit_rbf(
    xy: np.ndarray,
    z: np.ndarray,
    *,
    n_centers: int = 250,
    lam: float = 1e-6,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    n = xy.shape[0]
    m = int(min(n_centers, n))
    centers = xy[rng.choice(n, size=m, replace=False)]
    gamma = _choose_rbf_gamma(centers)
    Phi = _rbf_design(xy, centers, gamma)
    w = _ridge_fit(Phi, z, lam=lam)
    return centers, gamma, w


def _predict_rbf(xy: np.ndarray, centers: np.ndarray, gamma: float, w: np.ndarray):
    Phi = _rbf_design(xy, centers, gamma)
    return Phi @ w


def predict(train_df: pd.DataFrame, test_df: pd.DataFrame):
    if "z" in test_df.columns:
        test_df = test_df.drop(columns=["z"])

    Xtr = train_df[["x", "y"]].to_numpy(dtype=float)
    ztr = train_df["z"].to_numpy(dtype=float).ravel()
    Xte = test_df[["x", "y"]].to_numpy(dtype=float)

    mu, sd = _zscore_fit(Xtr)
    Xtr_s = _zscore_apply(Xtr, mu, sd)
    Xte_s = _zscore_apply(Xte, mu, sd)

    if _is_binary(ztr):
        thr = _fit_circle_threshold(Xtr, ztr)
        if thr is not None:
            pred_tr_circle = _predict_circle(Xtr, thr)
            mse_circle = float(np.mean((pred_tr_circle - ztr) ** 2))
        else:
            mse_circle = float("inf")

        w_poly = _fit_poly_classifier(Xtr_s, ztr, lam=1e-6)
        pred_tr_poly = _predict_poly_classifier(Xtr_s, w_poly)
        mse_poly = float(np.mean((pred_tr_poly - ztr) ** 2))

        if mse_circle <= mse_poly:
            return _predict_circle(Xte, thr)
        else:
            return _predict_poly_classifier(Xte_s, w_poly)

    centers, gamma, w = _fit_rbf(Xtr_s, ztr, n_centers=250, lam=1e-6, seed=42)
    return _predict_rbf(Xte_s, centers, gamma, w)

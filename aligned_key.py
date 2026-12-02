"""Affine PCA/orthogonal-Procrustes mapping for the Plato activation branch.

This implements a state mapping, not knowledge storage or a persistent weight
edit. Fit on corresponding, jointly recalled training facts. Choose layers by
causal transfer on development facts, and keep evaluation subjects separate.

Row-vector convention:
    z_s = mu_s + scale * ((z_t - mu_t) @ P_t @ R) @ P_s.T
where R = U @ Vh for SVD((Xt_center @ P_t).T @ (Xs_center @ P_s)).
State means belong only to affine state mapping, never to mapped differences.
"""
from __future__ import annotations

import numpy as np


def _matrix(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or 0 in value.shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a nonempty, finite matrix")
    return value


def fit_state_map(Xt, Xs, rank=256):
    """Fit centered PCA, an orthogonal rotation, and one spread-matching scale.

    Xt[n, teacher_width] and Xs[n, student_width] must have matched row meaning.
    The effective rank is min(rank, n-1, teacher_width, student_width). PCA
    spreads, rather than original full-width spreads, determine the scale
    because the Procrustes fit is performed in those reduced coordinates.
    The full PCA energies are reported to expose lossy low-rank calibration.
    """
    Xt, Xs = _matrix(Xt, "Xt"), _matrix(Xs, "Xs")
    if len(Xt) != len(Xs) or len(Xt) < 2:
        raise ValueError("Need at least two matched teacher/student rows")
    if isinstance(rank, bool) or int(rank) != rank or rank < 1:
        raise ValueError("rank must be a positive integer")
    r = min(int(rank), len(Xt) - 1, Xt.shape[1], Xs.shape[1])
    mu_t, mu_s = Xt.mean(axis=0), Xs.mean(axis=0)
    T, S = Xt - mu_t, Xs - mu_s
    norm_t, norm_s = float(np.linalg.norm(T)), float(np.linalg.norm(S))
    if norm_t <= np.finfo(np.float64).eps or norm_s <= np.finfo(np.float64).eps:
        raise ValueError("Cannot align a constant representation")
    _, singular_t, Vt = np.linalg.svd(T, full_matrices=False)
    _, singular_s, Vs = np.linalg.svd(S, full_matrices=False)
    P_t, P_s = Vt[:r].T.copy(), Vs[:r].T.copy()
    Zt, Zs = T @ P_t, S @ P_s
    U, singular_cross, Vh = np.linalg.svd(Zt.T @ Zs, full_matrices=False)
    R = U @ Vh
    scale = float(np.linalg.norm(Zs) / np.linalg.norm(Zt))
    prediction = mu_s + scale * (Zt @ R) @ P_s.T
    fit = {
        "mu_t": mu_t, "mu_s": mu_s, "P_t": P_t, "P_s": P_s,
        "R": R, "scale": scale,
        "metadata": {
            "method": "affine_pca_procrustes_state_map",
            "row_vector_convention": True, "train_rows": len(Xt),
            "teacher_width": Xt.shape[1], "student_width": Xs.shape[1],
            "rank_requested": int(rank), "rank": r,
            "teacher_retained_energy": float(np.square(singular_t[:r]).sum() / norm_t**2),
            "student_retained_energy": float(np.square(singular_s[:r]).sum() / norm_s**2),
            "train_relative_reconstruction_error": float(np.linalg.norm(prediction - Xs) / norm_s),
            "orthogonality_error": float(np.linalg.norm(R.T @ R - np.eye(r))),
            "scale": scale, "scale_basis": "retained_pca_coordinates",
            "cross_singular_values": singular_cross.tolist(),
            "student_outside_components": "training_mean_by_default",
        },
    }
    return fit


def _vector(value, expected_width, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim not in (1, 2) or value.shape[-1] != expected_width:
        raise ValueError(f"{name} must be a vector or matrix of width {expected_width}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains nonfinite values")
    return value


def _linear(value, fit):
    return float(fit["scale"]) * ((value @ fit["P_t"]) @ fit["R"]) @ fit["P_s"].T


def map_state(vector, fit, *, preserve_outside=False, recipient_state=None):
    """Map a teacher hidden state, with student PCA complement at its mean.

    preserve_outside=True is a separate experimental variant, requiring the
    current recipient state. It adds that state's centered component outside
    P_s; it is deliberately disabled by default to match the reduced-state
    swap described by Plato's Key.
    """
    vector = _vector(vector, len(fit["mu_t"]), "vector")
    mapped = fit["mu_s"] + _linear(vector - fit["mu_t"], fit)
    if preserve_outside:
        if recipient_state is None:
            raise ValueError("preserve_outside requires recipient_state")
        recipient = _vector(recipient_state, len(fit["mu_s"]), "recipient_state")
        if recipient.shape != mapped.shape:
            raise ValueError("Recipient state must match mapped output shape")
        centered = recipient - fit["mu_s"]
        mapped = mapped + centered - (centered @ fit["P_s"]) @ fit["P_s"].T
    elif recipient_state is not None:
        raise ValueError("recipient_state only applies with preserve_outside=True")
    return mapped


def map_delta(vector, fit, *, preserve_outside=False, recipient_delta=None):
    """Map a difference linearly: no centering or output means are introduced."""
    vector = _vector(vector, len(fit["mu_t"]), "vector")
    mapped = _linear(vector, fit)
    if preserve_outside:
        if recipient_delta is None:
            raise ValueError("preserve_outside requires recipient_delta")
        recipient = _vector(recipient_delta, len(fit["mu_s"]), "recipient_delta")
        if recipient.shape != mapped.shape:
            raise ValueError("Recipient delta must match mapped output shape")
        mapped = mapped + recipient - (recipient @ fit["P_s"]) @ fit["P_s"].T
    elif recipient_delta is not None:
        raise ValueError("recipient_delta only applies with preserve_outside=True")
    return mapped

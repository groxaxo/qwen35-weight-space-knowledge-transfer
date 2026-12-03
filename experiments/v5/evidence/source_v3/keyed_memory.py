"""Closed-form, fact-keyed SiLU MLP memory writer.

This is an experimental extension of the gated-unit construction in Skianis &
Likas, arXiv:2611.26841v2, sections 5 and A.7. It writes separate keys/values for
facts instead of one format-gated task vector. There are no gradients.

Inputs MUST be the actual, normalized input of the layer's MLP. ``targets`` are
desired additions to that layer's residual output, not desired final states.
The caller owns train/dev/test separation and must test causal activation
targets, held-out generations, and the actual quantized network separately.

Array convention: X[n,d], gate/up[units,d], down[d,units]. A sparse replacement
changes the MLP output by A_new @ C_new - A_old @ C_old. The value fit therefore
targets D + A_old @ C_old, including on locality anchors where D is zero.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np

Array = np.ndarray
Quantizer = Callable[[Array], Array]


def bf16_round(x: Array) -> Array:
    """Round finite float32 values to BF16, returning float32 representations.

    Implements round-to-nearest-even. It introduces no PyTorch dependency. It
    is useful both for writing weight rows and approximating BF16 activations.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("BF16 rounding requires finite inputs")
    bits = x.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    result = rounded.view(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("BF16 rounding overflowed")
    return result.copy()


def _matrix(x: Array, name: str) -> Array:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or 0 in x.shape or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty, finite matrix")
    return x


def _q(x: Array, quantize: Quantizer | None) -> Array:
    x = np.asarray(x, dtype=np.float32)
    result = x.copy() if quantize is None else np.asarray(quantize(x.copy()), dtype=np.float32)
    if result.shape != x.shape or not np.isfinite(result).all():
        raise ValueError("Quantizer returned wrong shape or nonfinite values")
    return result


def silu(x: Array) -> Array:
    """Numerically stable SiLU in float32."""
    x = np.asarray(x, dtype=np.float32)
    sigmoid = np.empty_like(x)
    positive = x >= 0
    sigmoid[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    sigmoid[~positive] = exp_x / (1.0 + exp_x)
    return x * sigmoid


def unit_activations(X: Array, gate: Array, up: Array,
                     quantize: Quantizer | None = None) -> Array:
    """Compute selected-unit activations; optional BF16 rounding per operation.

    Rounding projections, SiLU, and products approximates a BF16 runtime. CUDA
    matmul accumulation and the final full-layer reduction can still differ;
    this is not a claim of bitwise equivalence to a whole-network forward pass.
    """
    g = _q(np.asarray(X, dtype=np.float32) @ np.asarray(gate, dtype=np.float32).T, quantize)
    u = _q(np.asarray(X, dtype=np.float32) @ np.asarray(up, dtype=np.float32).T, quantize)
    return _q(_q(silu(g), quantize) * u, quantize)


def _clusters(X: Array, count: int) -> Array:
    """Deterministic cosine prototypes for more than one key per fact."""
    count = min(count, len(X))
    if count == 1:
        return np.zeros(len(X), dtype=np.int64)
    norms = np.maximum(np.linalg.norm(X.astype(np.float64), axis=1, keepdims=True), 1e-12)
    normalized = X / norms
    # Choose a central first prototype, then farthest-point prototypes.
    center = normalized.mean(axis=0)
    selected = [int(np.argmax(normalized @ center))]
    while len(selected) < count:
        distances = 1.0 - normalized @ normalized[selected].T
        nearest = distances.min(axis=1)
        nearest[selected] = -np.inf
        selected.append(int(np.argmax(nearest)))
    assignment = np.argmax(normalized @ normalized[selected].T, axis=1)
    # Identical examples may collapse prototypes. Renumber only active groups.
    active = sorted(set(assignment.tolist()))
    return np.asarray([active.index(int(a)) for a in assignment], dtype=np.int64)


def _labels(X: Array, group_ids, units_per_fact: int):
    if len(group_ids) != len(X):
        raise ValueError("group_ids must have one entry per training row")
    groups = []
    for group in group_ids:
        if isinstance(group, np.generic):
            group = group.item()
        if not isinstance(group, (str, int, float)) or isinstance(group, bool):
            raise ValueError("group_ids must be strings or finite numeric scalars")
        if isinstance(group, float) and not np.isfinite(group):
            raise ValueError("group_ids must be finite")
        if group not in groups:
            groups.append(group)
    assignment = np.empty(len(X), dtype=np.int64)
    descriptions = []
    offset = 0
    for group in groups:
        rows = np.asarray([i for i, g in enumerate(group_ids) if g == group])
        local = _clusters(X[rows], units_per_fact)
        assignment[rows] = local + offset
        n_local = int(local.max()) + 1
        for cluster in range(n_local):
            descriptions.append({"group": group, "cluster": cluster,
                                 "train_rows": int((local == cluster).sum())})
        offset += n_local
    return np.eye(offset, dtype=np.float64)[assignment], descriptions


def _ridge(Z: Array, Y: Array, relative_ridge: float):
    """Primal or dual ridge solve, with ridge relative to feature covariance."""
    Z = np.asarray(Z, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    scale = float(np.square(Z).sum() / Z.shape[1])
    mu = max(relative_ridge * scale, np.finfo(np.float64).eps)
    if Z.shape[0] < Z.shape[1]:
        gram = Z @ Z.T
        gram.flat[::len(gram) + 1] += mu
        result = Z.T @ np.linalg.solve(gram, Y)
        formulation = "dual"
    else:
        gram = Z.T @ Z
        gram.flat[::len(gram) + 1] += mu
        result = np.linalg.solve(gram, Z.T @ Y)
        formulation = "primal"
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ridge solution")
    return result, {"relative_ridge": float(relative_ridge), "absolute_ridge": mu,
                    "covariance_scale": scale, "formulation": formulation}


def compile_keyed_memory(
    Xtrain: Array, targets: Array, group_ids, Xanchor: Array,
    base_gate: Array, base_up: Array, base_down: Array, *,
    key_ridge: float = 0.01, locality_weight: float = 10.0,
    alpha: float = 5.0, units_per_fact: int = 1,
    value_ridge: float = 1e-6, quantize: Quantizer | None = None,
    quantize_activations: bool = True,
    anchor_row_weights: Array | None = None,
) -> dict:
    """Compile separate fact memories into existing SiLU MLP units.

    Key targets are one-hot over facts (or deterministic within-fact prototype
    clusters); every anchor key target is zero. Both ridge fits give edit rows
    total weight 1 and locality rows total weight ``locality_weight`` by default.
    Explicit ``anchor_row_weights`` instead specify each anchor's positive
    squared-error weight. They are NOT renormalized: callers can preserve the
    total weight of separate anchor families regardless of their row counts.
    The same weights govern quiet-unit selection and both regression fits.

    ``quantize`` maps float32 arrays to the float32 representation of the
    intended storage dtype. E.g. ``bf16_round`` or a PyTorch BF16 round-trip.
    New gate/up rows are rounded BEFORE computing features for the value fit.
    Values are rounded after the fit. No norm clipping or post-fit scaling is
    performed. ``units`` identifies REPLACEMENTS, not additive weight deltas.

    Returns only arrays plus JSON-compatible metadata; use np.savez for arrays
    and json.dump for metadata. A successful solve does not imply a successful
    generation or a generalization guarantee.
    """
    X = _matrix(Xtrain, "Xtrain")
    D = _matrix(targets, "targets")
    N = _matrix(Xanchor, "Xanchor")
    G = _matrix(base_gate, "base_gate")
    U = _matrix(base_up, "base_up")
    W = _matrix(base_down, "base_down")
    n, d = X.shape
    if D.shape != (n, d) or N.shape[1] != d:
        raise ValueError("Training, target, and anchor widths must match")
    if G.shape != U.shape or G.shape[1] != d or W.shape != (d, len(G)):
        raise ValueError("Incompatible gate/up/down shapes")
    for name, v in (("key_ridge", key_ridge), ("value_ridge", value_ridge),
                    ("locality_weight", locality_weight), ("alpha", alpha)):
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if isinstance(units_per_fact, bool) or int(units_per_fact) != units_per_fact or units_per_fact < 1:
        raise ValueError("units_per_fact must be a positive integer")
    weights = None
    if anchor_row_weights is not None:
        weights = np.asarray(anchor_row_weights, dtype=np.float64)
        if (weights.shape != (len(N),) or not np.isfinite(weights).all()
                or np.any(weights <= 0) or not np.isfinite(weights.sum())):
            raise ValueError("anchor_row_weights must contain one positive finite weight per anchor")
    labels, key_descriptions = _labels(X, group_ids, int(units_per_fact))
    m = labels.shape[1]
    if m > len(G):
        raise ValueError("More requested keys than available MLP units")
    activation_q = quantize if quantize_activations else None

    # Near-silent selection uses actual base weights and anchor activation,
    # weighted by each value-column norm. Stable sorting resolves exact ties.
    old_anchor_all = unit_activations(N, G, U, activation_q)
    if weights is None:
        # Preserve the original arithmetic for the existing-anchor ablation.
        mean_activity = np.abs(old_anchor_all.astype(np.float64)).mean(axis=0)
    else:
        mean_activity = (weights / weights.sum()) @ np.abs(old_anchor_all.astype(np.float64))
    impact = mean_activity * np.linalg.norm(W.astype(np.float64), axis=0)
    units = np.argsort(impact, kind="stable")[:m].astype(np.int64)
    old_A = unit_activations(X, G[units], U[units], activation_q)
    old_B = old_anchor_all[:, units]
    old_C = W[:, units].T.astype(np.float64)

    wt = 1.0 / np.sqrt(n)
    wn = (np.sqrt(locality_weight / len(N)) if weights is None
          else np.sqrt(weights)[:, None])
    Z = np.concatenate([X.astype(np.float64) * wt, N.astype(np.float64) * wn])
    Y = np.concatenate([labels * wt, np.zeros((len(N), m), dtype=np.float64)])
    keys, key_meta = _ridge(Z, Y, key_ridge)
    new_gate = _q(alpha * keys.T, quantize)
    new_up = new_gate.copy()

    # These are the quantized feature functions that will be placed in the
    # model, not ideal one-hot activations of the regression target.
    A = unit_activations(X, new_gate, new_up, activation_q)
    B = unit_activations(N, new_gate, new_up, activation_q)
    old_output = old_A.astype(np.float64) @ old_C
    old_anchor_output = old_B.astype(np.float64) @ old_C
    value_Z = np.concatenate([A.astype(np.float64) * wt, B.astype(np.float64) * wn])
    value_Y = np.concatenate([(D.astype(np.float64) + old_output) * wt, old_anchor_output * wn])
    values, value_meta = _ridge(value_Z, value_Y, value_ridge)
    new_down = _q(values.T, quantize)

    realized = A.astype(np.float64) @ new_down.T.astype(np.float64) - old_output
    locality = B.astype(np.float64) @ new_down.T.astype(np.float64) - old_anchor_output
    error = realized - D
    dnorm = float(np.linalg.norm(D.astype(np.float64)))
    key_train_scores = X.astype(np.float64) @ (new_gate.astype(np.float64) / alpha).T
    key_anchor_scores = N.astype(np.float64) @ (new_gate.astype(np.float64) / alpha).T
    changed = int((new_gate != G[units]).sum() + (new_up != U[units]).sum() + (new_down != W[:, units]).sum())
    metadata = {
        "method": "fact_keyed_silu_memory_v2", "replacement_not_delta": True,
        "train_rows": n, "anchor_rows": len(N), "hidden_width": d,
        "units_written": m, "units_per_fact_requested": int(units_per_fact),
        "keys": key_descriptions, "alpha": float(alpha),
        "locality_weight": float(locality_weight),
        "anchor_weights_explicit": weights is not None,
        "anchor_total_weight": float(locality_weight if weights is None else weights.sum()),
        "key_fit": key_meta, "value_fit": value_meta,
        "quantized_weights": quantize is not None,
        "quantized_activation_simulation": activation_q is not None,
        "base_contribution_compensated": True, "postfit_norm_cap": None,
        "selected_unit_anchor_impact": impact[units].tolist(),
        "changed_elements": changed, "available_parameters_in_units": int(3 * m * d),
        "train_target_norm": dnorm,
        "train_realized_shift_norm": float(np.linalg.norm(realized)),
        "train_relative_error": float(np.linalg.norm(error) / max(dnorm, 1e-12)),
        "train_rmse": float(np.sqrt(np.square(error).mean())),
        "anchor_shift_rmse": float(np.sqrt(np.square(locality).mean())),
        "anchor_weighted_shift_rmse": float(np.sqrt(
            np.square(locality).mean() if weights is None else
            (weights @ np.square(locality).mean(axis=1)) / weights.sum())),
        "anchor_shift_max_row_norm": float(np.linalg.norm(locality, axis=1).max()),
        "removed_train_contribution_norm": float(np.linalg.norm(old_output)),
        "removed_anchor_contribution_norm": float(np.linalg.norm(old_anchor_output)),
        "key_train_rmse": float(np.sqrt(np.square(key_train_scores - labels).mean())),
        "key_anchor_rmse": float(np.sqrt(np.square(key_anchor_scores).mean())),
        "key_anchor_max_abs": float(np.abs(key_anchor_scores).max()),
    }
    return {"units": units, "gate_rows": new_gate, "up_rows": new_up,
            "down_columns": new_down, "metadata": metadata}


def predicted_delta(X: Array, artifact: dict, base_gate: Array,
                    base_up: Array, base_down: Array,
                    activation_quantize: Quantizer | None = None) -> Array:
    """Independent sparse formula for inspecting a compiled replacement."""
    units = artifact["units"]
    old = unit_activations(X, base_gate[units], base_up[units], activation_quantize)
    new = unit_activations(X, artifact["gate_rows"], artifact["up_rows"], activation_quantize)
    return new.astype(np.float64) @ artifact["down_columns"].T.astype(np.float64) - old.astype(np.float64) @ base_down[:, units].T.astype(np.float64)

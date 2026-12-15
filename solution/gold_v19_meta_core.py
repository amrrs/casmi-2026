#!/usr/bin/env python3
"""Shared zero-prior feature builder & meta-ranker inference core for `GOLD V19`.

Used IDENTICALLY by:
  1. Offline 5-fold GroupKFold training & ablation (`tools/train_gold_v19_meta.py`)
  2. Unit tests (`tools/test_gold_v19.py`)
  3. Live Kaggle `GOLD V19` inference (`Cell 40-V19`)

Hard invariants:
  - ZERO biological/database priors (`fc_*`, LOTUS, NPAtlas, PubChem counts) anywhere.
  - 100% per-query scale-invariant & shift-invariant scorer features (`z`, `diff_top1`, `rrf6`, `margin_r1`).
  - `cosmorin` 8-arch composite is NEVER fitted on `FOLD0 \\ val1000`; if enabled, it enters ONLY
    as a fixed held-out-calibrated additive term (`cos_fixed_w * cos8_z`) after core LogReg+LGBM.
  - Pure-NumPy `LogReg` inference (no `sklearn` needed at Kaggle runtime) + `lightgbm.Booster(model_str=...)`.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

# Default orthogonal family mapping (exact column names in CV Ruler V1B & live GOLD V19!)
DEFAULT_FAMILY_SPEC: dict[str, tuple[str, ...]] = {
    "fwd_posneg": ("gl_posneg_oof", "ice_posneg_f0"),
    "dreams_gine": ("dg_all_score",),
    "fwd_alladd": ("fwd_all_sim", "fwd_all_frag", "fwd_all_nl"),
    "jn4": ("v10_cv", "v9_cv", "cp_cv", "v11_cv"),
    "physics": ("m6_magma_sqrt_int_cov", "m6_magma_rank_zscore", "frag_rescore"),
}

COS_COLS: tuple[str, ...] = (
    "cos_em", "cos_cv", "cos_xa3", "cos_iso2",
    "cos_mg2", "cos_apb1", "cos_fd2", "cos_fdb1",
)

# Relative weights matching cosmorin's own validated architecture strengths (sum = 1.0)
COS_WEIGHTS: dict[str, float] = {
    "cos_fd2": 0.22,
    "cos_iso2": 0.16,
    "cos_xa3": 0.16,
    "cos_mg2": 0.12,
    "cos_apb1": 0.10,
    "cos_fdb1": 0.10,
    "cos_cv": 0.07,
    "cos_em": 0.07,
}


def zscore_vec(arr: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std per-query z-score (NaN/constant-safe)."""
    out = np.zeros(len(arr), dtype=np.float64)
    ok = np.isfinite(arr)
    if int(ok.sum()) < 2:
        return out
    v = arr[ok]
    sd = float(np.std(v))
    if sd < 1e-9:
        return out
    out[ok] = (v - float(np.mean(v))) / sd
    return out


def rank_desc_1based(arr: np.ndarray, miss_rank: float = 26.0) -> np.ndarray:
    """1-based descending rank (handles NaNs cleanly by assigning `miss_rank`)."""
    n = len(arr)
    ranks = np.full(n, float(miss_rank), dtype=np.float64)
    ok = np.flatnonzero(np.isfinite(arr))
    if len(ok) == 0:
        return ranks
    order = ok[np.argsort(-arr[ok], kind="mergesort")]
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
    return ranks


def compute_cos8_composite(scores_by_col: Mapping[str, np.ndarray], n_cands: int) -> np.ndarray:
    """Compute weighted per-query z-score composite across available cosmorin 8-arch scorers."""
    acc = np.zeros(n_cands, dtype=np.float64)
    w_sum = 0.0
    for c in COS_COLS:
        v = scores_by_col.get(c)
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if len(arr) != n_cands or int(np.isfinite(arr).sum()) < 2:
            continue
        w = float(COS_WEIGHTS.get(c, 0.125))
        acc += w * zscore_vec(arr)
        w_sum += w
    if w_sum <= 1e-9:
        return np.zeros(n_cands, dtype=np.float64)
    return zscore_vec(acc / w_sum)


REGIME_EXT_NAMES: tuple[str, ...] = (
    "hi_lib_x_r1",
    "low_lib_x_r1",
    "low_lib_x_fmean",
    "hi_lib_x_fmean",
    "low_lib_x_pnz",
    "fbeat_x_not_r1",
)


def feature_names_for_spec(
    family_spec: Mapping[str, Sequence[str]],
    use_regime_ext: bool = False,
) -> list[str]:
    """Deterministic ordered feature name list for a given family specification."""
    names = [
        "base_rrf3",
        "base_rrf10",
        "is_r1",
        "lib_x_r1",
        "nolib_x_r1",
        "is_injected",
    ]
    for fname in family_spec.keys():
        names.extend([f"{fname}_z", f"{fname}_dt1", f"{fname}_rrf6", f"{fname}_mr1"])
    names.extend(["fam_frac_beats_r1", "fam_mean_z", "fam_min_z"])
    if use_regime_ext:
        names.extend(REGIME_EXT_NAMES)
    return names


def build_group_features(
    base_pos: np.ndarray,
    sim_lib_max: float,
    scores_by_col: Mapping[str, np.ndarray],
    family_spec: Mapping[str, Sequence[str]] = DEFAULT_FAMILY_SPEC,
    use_regime_ext: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build exact `[n_cands, n_features]` zero-prior feature matrix for ONE query molecule.

    Parameters
    ----------
    base_pos : np.ndarray of shape (n_cands,)
        1-based base retrieval position (`1..25` for B*, `>25` e.g. `99` for ISDB injected).
    sim_lib_max : float
        Query's maximum non-self spectral library cosine similarity in `[0, 1]`.
    scores_by_col : mapping[str -> np.ndarray of shape (n_cands,)]
        Raw scorer arrays aligned with `base_pos`. Missing columns or NaNs are handled cleanly.
    family_spec : ordered mapping[family_name -> tuple of scorer column names]
    use_regime_ext : bool
        If True, append the 6 CV-verified library-regime interaction features (`GOLD V20`).

    Returns
    -------
    X : np.ndarray of shape (n_cands, n_features), dtype float64, guaranteed finite (0 NaNs).
    feat_names : list[str]
    """
    bp = np.asarray(base_pos, dtype=np.float64)
    n = len(bp)
    bp_eff = np.where((bp >= 1.0) & (bp <= 25.0), bp, 26.0)
    is_r1 = (bp == 1.0).astype(np.float64)
    lib = float(sim_lib_max) if math.isfinite(float(sim_lib_max)) else 0.0
    lib = max(0.0, min(1.0, lib))

    cols_out: list[np.ndarray] = [
        1.0 / (3.0 + bp_eff),
        1.0 / (10.0 + bp_eff),
        is_r1,
        lib * is_r1,
        (1.0 - lib) * is_r1,
        (bp > 25.0).astype(np.float64),
    ]

    r1_idx = np.flatnonzero(bp == 1.0)
    has_r1 = len(r1_idx) > 0
    r1_pos = int(r1_idx[0]) if has_r1 else -1

    fam_beats = np.zeros(n, dtype=np.float64)
    fam_avail = np.zeros(n, dtype=np.float64)
    fam_z_stack: list[np.ndarray] = []
    fam_z_by_name: dict[str, np.ndarray] = {}

    for fname, cols in family_spec.items():
        z_sum = np.zeros(n, dtype=np.float64)
        rrf_sum = np.zeros(n, dtype=np.float64)
        cnt = 0
        for c in cols:
            raw = scores_by_col.get(c)
            if raw is None:
                continue
            arr = np.asarray(raw, dtype=np.float64)
            if len(arr) != n or int(np.isfinite(arr).sum()) < 2:
                continue
            z_sum += zscore_vec(arr)
            rrf_sum += 1.0 / (6.0 + rank_desc_1based(arr, miss_rank=26.0))
            cnt += 1
        if cnt == 0:
            fz = np.zeros(n, dtype=np.float64)
            fdt1 = np.zeros(n, dtype=np.float64)
            frrf = np.zeros(n, dtype=np.float64)
            fmr1 = np.zeros(n, dtype=np.float64)
        else:
            fz = zscore_vec(z_sum / cnt)
            fdt1 = fz - float(np.max(fz)) if n > 0 else np.zeros(n, dtype=np.float64)
            frrf = rrf_sum / cnt
            if has_r1:
                fmr1 = fz - fz[r1_pos]
                fam_beats += (fmr1 > 0.0).astype(np.float64)
                fam_avail += 1.0
            else:
                fmr1 = np.zeros(n, dtype=np.float64)
            fam_z_stack.append(fz)
        fam_z_by_name[fname] = fz
        cols_out.extend([fz, fdt1, frrf, fmr1])

    frac_beats = fam_beats / np.maximum(1.0, fam_avail)
    if fam_z_stack:
        mat_z = np.stack(fam_z_stack, axis=0)
        mean_z = np.mean(mat_z, axis=0)
        min_z = np.min(mat_z, axis=0)
    else:
        mean_z = np.zeros(n, dtype=np.float64)
        min_z = np.zeros(n, dtype=np.float64)
    cols_out.extend([frac_beats, mean_z, min_z])

    if use_regime_ext:
        low_lib = 1.0 if lib < 0.55 else 0.0
        hi_lib = 1.0 if lib >= 0.85 else 0.0
        pnz = fam_z_by_name.get("fwd_posneg", np.zeros(n, dtype=np.float64))
        cols_out.extend([
            hi_lib * is_r1,
            low_lib * is_r1,
            low_lib * mean_z,
            hi_lib * mean_z,
            low_lib * pnz,
            frac_beats * (1.0 - is_r1),
        ])

    X = np.column_stack(cols_out) if n > 0 else np.zeros((0, len(cols_out)), dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, feature_names_for_spec(family_spec, use_regime_ext=use_regime_ext)


def _score_linear_models(X: np.ndarray, models: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Average per-query z-scored linear decision values across one or more models (e.g. A+B)."""
    n = X.shape[0]
    if not models or n == 0:
        return np.zeros(n, dtype=np.float64)
    acc = np.zeros(n, dtype=np.float64)
    for m in models:
        mu = np.asarray(m["scaler_mean"], dtype=np.float64)
        sd = np.asarray(m["scaler_scale"], dtype=np.float64)
        coef = np.asarray(m["coef"], dtype=np.float64)
        intercept = float(m.get("intercept", 0.0))
        Xs = (X - mu) / np.where(sd > 1e-12, sd, 1.0)
        acc += zscore_vec(Xs @ coef + intercept)
    return acc / len(models)


def score_group_with_bundle(
    base_pos: np.ndarray,
    sim_lib_max: float,
    scores_by_col: Mapping[str, np.ndarray],
    bundle: Mapping[str, Any],
    lgb_boosters: Sequence[Any] | None = None,
) -> np.ndarray:
    """Score ONE query molecule using a frozen `GOLD V19 / V20` meta-ranker bundle.

    Returns per-candidate final ranking scores (higher = better).
    """
    fam_spec = {k: tuple(v) for k, v in bundle["family_spec"].items()}
    use_regime_ext = bool(bundle.get("use_regime_ext", False))
    X, fnames = build_group_features(
        base_pos, sim_lib_max, scores_by_col, fam_spec, use_regime_ext=use_regime_ext
    )
    assert fnames == list(bundle["feature_names"]), (
        f"Feature contract mismatch: {fnames} != {bundle['feature_names']}"
    )
    n = len(base_pos)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    # 1. Pure-NumPy Standardized LogisticRegression decision score (single or A+B ensemble)
    lr_list = bundle.get("logreg_models") or ([bundle["logreg"]] if "logreg" in bundle else [])
    assert lr_list, "Bundle missing logreg / logreg_models!"
    z_lr_avg = _score_linear_models(X, lr_list)
    # Keep V19 bit-exact when no listnet/grouped_ab is configured
    w_ln = float(bundle.get("w_listnet", 0.0))
    ln_list = bundle.get("listnet_models") or []
    w_lr = float(bundle.get("w_lr", 0.5))
    w_lgb = float(bundle.get("w_lgb", 0.5))

    if w_ln > 0.0 and ln_list:
        # GOLD V20 TriBlend: exact per-arm (A, B) z-score average matching 25-fold zero-leak OOF!
        z_ln_avg = _score_linear_models(X, ln_list)
        if w_lgb > 0.0 and lgb_boosters:
            grp_sizes = bundle.get("lgbm_group_sizes")
            if grp_sizes and sum(int(s) for s in grp_sizes) == len(lgb_boosters):
                z_lgb_acc = np.zeros(n, dtype=np.float64)
                off = 0
                for sz in grp_sizes:
                    sz = int(sz)
                    sub_b = lgb_boosters[off : off + sz]
                    off += sz
                    raw_g = np.mean([np.asarray(b.predict(X), dtype=np.float64) for b in sub_b], axis=0)
                    z_lgb_acc += zscore_vec(raw_g)
                z_lgb_avg = z_lgb_acc / len(grp_sizes)
            else:
                raw_all = np.mean([np.asarray(b.predict(X), dtype=np.float64) for b in lgb_boosters], axis=0)
                z_lgb_avg = zscore_vec(raw_all)
            final = w_ln * z_ln_avg + w_lr * z_lr_avg + w_lgb * z_lgb_avg
        else:
            denom = max(1e-9, w_ln + w_lr)
            final = (w_ln * z_ln_avg + w_lr * z_lr_avg) / denom
    else:
        z_lr = zscore_vec(z_lr_avg)
        if w_lgb > 0.0 and lgb_boosters:
            acc_lgb = np.zeros(n, dtype=np.float64)
            for bst in lgb_boosters:
                acc_lgb += np.asarray(bst.predict(X), dtype=np.float64)
            z_lgb = zscore_vec(acc_lgb / len(lgb_boosters))
            final = w_lr * z_lr + w_lgb * z_lgb
        else:
            final = z_lr

    # 3. Optional conservative held-out-calibrated cosmorin 8-arch composite
    cos_w = float(bundle.get("cos_fixed_w", 0.0))
    if cos_w != 0.0:
        final = final + cos_w * compute_cos8_composite(scores_by_col, n)

    return np.nan_to_num(final, nan=-1e9, posinf=1e9, neginf=-1e9)


def load_boosters_from_bundle(bundle: Mapping[str, Any]) -> list[Any]:
    """Instantiate `lightgbm.Booster` objects from serialized model strings in `bundle`."""
    strs = bundle.get("lgbm_model_strs") or []
    if not strs:
        return []
    import lightgbm as lgb
    return [lgb.Booster(model_str=s) for s in strs]


def serialize_bundle(
    family_spec: Mapping[str, Sequence[str]],
    feature_names: Sequence[str],
    scaler_mean: Sequence[float],
    scaler_scale: Sequence[float],
    coef: Sequence[float],
    intercept: float,
    lgbm_model_strs: Sequence[str],
    w_lr: float = 0.5,
    w_lgb: float = 0.5,
    cos_fixed_w: float = 0.0,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "version": "gold_v19_meta_v1",
        "family_spec": {k: list(v) for k, v in family_spec.items()},
        "feature_names": list(feature_names),
        "logreg": {
            "scaler_mean": [float(x) for x in scaler_mean],
            "scaler_scale": [float(x) for x in scaler_scale],
            "coef": [float(x) for x in coef],
            "intercept": float(intercept),
        },
        "lgbm_model_strs": list(lgbm_model_strs),
        "w_lr": float(w_lr),
        "w_lgb": float(w_lgb),
        "cos_fixed_w": float(cos_fixed_w),
        "meta": dict(meta or {}),
    }

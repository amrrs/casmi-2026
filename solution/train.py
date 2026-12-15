"""Portable V20 / V23 meta-ranker refit on pre-scored candidate tables.

Extracted from the competition training programs. This fits a final bundle.
To measure performance, call fit on training partitions only.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import gold_v19_meta_core as core

V23_FAMILY_SPEC: dict[str, tuple[str, ...]] = {
    **dict(core.DEFAULT_FAMILY_SPEC),
    "gen_fwd_v12": ("v12a", "v12c", "rrkm"),
    "dreamsfp_d3": ("d3_v2",),
}

def fit_listnet_lbfgs(X: np.ndarray, y: np.ndarray, groups: np.ndarray, l2: float = 0.08) -> np.ndarray:
    """Exact globally convex Plackett-Luce / ListNet Top-1 Softmax conditional logit via L-BFGS-B."""
    q_slices: list[tuple[np.ndarray, int]] = []
    for _, grp in pd.Series(np.arange(len(groups))).groupby(groups, sort=False):
        ix = grp.to_numpy()
        tp = np.flatnonzero(y[ix] == 1)
        if len(tp) == 1:
            q_slices.append((ix, int(tp[0])))
    nq = max(1, len(q_slices))

    def loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.0
        grad = np.zeros_like(w)
        s = X @ w
        for ix, tp in q_slices:
            sq = s[ix]
            lse = logsumexp(sq)
            p = np.exp(sq - lse)
            loss -= float(sq[tp] - lse)
            p[tp] -= 1.0
            grad += X[ix].T @ p
        return loss / nq + 0.5 * l2 * float(w @ w), grad / nq + l2 * w

    res = minimize(loss_grad, np.zeros(X.shape[1], dtype=np.float64), jac=True, method="L-BFGS-B")
    return np.asarray(res.x, dtype=np.float64)


def build_v20_matrix(
    sub: pd.DataFrame,
    family_spec: Mapping[str, Sequence[str]],
    use_regime_ext: bool = True,
) -> tuple[np.ndarray, list[str], list[np.ndarray], np.ndarray]:
    sub = sub.sort_values(["mid", "base_pos"]).reset_index(drop=True)
    grp_slices = [g.index.to_numpy() for _, g in sub.groupby("mid", sort=False)]
    all_cols = sorted({c for cols in family_spec.values() for c in cols} | set(core.COS_COLS))
    col_arrays = {c: sub[c].to_numpy(dtype=np.float64) for c in all_cols if c in sub.columns}
    bp_all = sub["base_pos"].to_numpy(dtype=np.float64)
    lib_all = sub["sim_lib_max"].to_numpy(dtype=np.float64)

    fnames = core.feature_names_for_spec(family_spec, use_regime_ext=use_regime_ext)
    X = np.zeros((len(sub), len(fnames)), dtype=np.float64)
    cos_z = np.zeros(len(sub), dtype=np.float64)
    for gi in grp_slices:
        sdict = {c: arr[gi] for c, arr in col_arrays.items()}
        Xg, fn = core.build_group_features(
            bp_all[gi], float(lib_all[gi[0]]), sdict, family_spec, use_regime_ext=use_regime_ext
        )
        assert fn == fnames
        X[gi] = Xg
        cos_z[gi] = core.compute_cos8_composite(sdict, len(gi))
    return X, fnames, grp_slices, cos_z


def fit_arm(
    sub: pd.DataFrame,
    family_spec: Mapping[str, Sequence[str]],
    l2_ln: float,
    lr_C: float = 0.20,
    lgb_seeds: Sequence[int] = (42, 137, 2026),
) -> dict[str, Any]:
    sub = sub.sort_values(["mid", "base_pos"]).reset_index(drop=True)
    X, fnames, _, _ = build_v20_matrix(sub, family_spec, use_regime_ext=True)
    y = sub["is_truth"].astype(int).to_numpy()
    g = sub["mid"].to_numpy()

    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)

    w_ln = fit_listnet_lbfgs(Xs, y, g, l2=l2_ln)
    lr = LogisticRegression(C=lr_C, max_iter=500, class_weight="balanced").fit(Xs, y)

    lgb_strs: list[str] = []
    uniq = np.unique(g)
    for s_idx, seed in enumerate(lgb_seeds):
        perm = np.random.default_rng(seed).permutation(uniq)
        folds = np.array_split(perm, 5)
        for k in range(5):
            va_set = set(folds[k])
            tr = np.flatnonzero(~np.isin(g, list(va_set)))
            trg = pd.Series(g[tr]).groupby(g[tr], sort=False).size().to_numpy()
            lgb = LGBMRanker(
                objective="lambdarank",
                n_estimators=90,
                learning_rate=0.04,
                num_leaves=11,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=3.0,
                reg_lambda=8.0,
                random_state=seed + k * 7,
                verbose=-1,
            )
            lgb.fit(X[tr], y[tr], group=trg)
            lgb_strs.append(lgb.booster_.model_to_string())

    return {
        "feature_names": fnames,
        "listnet": {
            "scaler_mean": sc.mean_.tolist(),
            "scaler_scale": sc.scale_.tolist(),
            "coef": w_ln.tolist(),
            "intercept": 0.0,
            "l2": float(l2_ln),
        },
        "logreg": {
            "scaler_mean": sc.mean_.tolist(),
            "scaler_scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0]),
            "C": float(lr_C),
        },
        "lgbm_model_strs": lgb_strs,
        "n_queries": int(sub["mid"].nunique()),
        "n_rows": int(len(sub)),
    }


def fit(rows, version="v23"):
    """Use eligible training rows only. v20 additionally needs in_jnliang_excl."""
    if version not in ("v23", "v20"):
        raise ValueError("Choose v23 or v20")
    spec = V23_FAMILY_SPEC if version == "v23" else core.DEFAULT_FAMILY_SPEC
    required = {"mid", "is_truth", "base_pos", "sim_lib_max"}
    required.update(s for family in spec.values() for s in family)
    required.update(core.COS_COLS)
    if version == "v20":
        required.add("in_jnliang_excl")
    if missing := required - set(rows):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if rows.mid.isna().any() or not rows.is_truth.isin([0, 1]).all():
        raise ValueError("Every row needs a molecule ID and binary label")
    if rows.groupby("mid").is_truth.sum().gt(1).any():
        raise ValueError("Deduplicate by connectivity before fitting")
    if rows.groupby("mid").sim_lib_max.nunique().ne(1).any():
        raise ValueError("Provide one library similarity per query")
    if version == "v23":
        params = [(rows, .06)]
        seeds = (42, 137, 2026, 777, 999)
        weights = (.55, .15, .30, .24)
    else:
        if not rows.in_jnliang_excl.isin([0, 1]).all() or rows.groupby("mid").in_jnliang_excl.nunique().ne(1).any():
            raise ValueError("Supply a binary exclusion indicator per molecule")
        params = [(rows[rows.in_jnliang_excl.astype(bool)], .12), (rows, .08)]
        seeds = (42, 137, 2026)
        weights = (.45, .20, .35, .15)
    for part, _ in params:
        if part.mid.nunique() < 5 or part.is_truth.nunique() != 2:
            raise ValueError("Need at least five molecules and both labels per arm")
    arms = [fit_arm(part, spec, l2, .20, seeds) for part, l2 in params]
    bundle = {
        "version": version + "_refit",
        "family_spec": {k: list(v) for k, v in spec.items()},
        "feature_names": arms[0]["feature_names"], "use_regime_ext": True,
        "listnet_models": [a["listnet"] for a in arms],
        "logreg_models": [a["logreg"] for a in arms],
        "lgbm_model_strs": [m for a in arms for m in a["lgbm_model_strs"]],
        "lgbm_group_sizes": [len(a["lgbm_model_strs"]) for a in arms],
        "w_listnet": weights[0], "w_lr": weights[1], "w_lgb": weights[2],
        "cos_fixed_w": weights[3],
    }
    if version == "v23":
        bundle["v23_post"] = dict(w_mass=.1, w_spec_fc=.15, w_docs_hi=.95,
                                  w_docs_lo=.55, docs_lib_thr=.55)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", choices=("v20", "v23"), default="v23")
    args = parser.parse_args()
    model = fit(pd.read_csv(args.csv, dtype={"mid": str}), args.version)
    args.output.write_text(json.dumps(model, allow_nan=False), encoding="utf8")

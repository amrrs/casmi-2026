"""Post-competition scaffold CV of the meta-ranker on a fixed candidate pool."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from train import core, fit
from demo import candidates

META = ["mid", "truth", "scaffold", "instrument", "availability", "source"]


def synthetic():
    rows = pd.DataFrame(candidates())
    rows["candidate"] = "c" + rows.base_pos.astype(str)
    truth = rows[rows.is_truth == 1].set_index("mid").candidate.to_dict()
    queries = pd.DataFrame([dict(mid=m, truth=f"{m}_{truth.get(m, 'absent')}",
                                 scaffold=f"g{m//3}", source=f"s{m%4}",
                                 instrument=("target" if m % 3 == 0 else "other"),
                                 availability=("reference", "structure", "hidden")[m//4 % 3])
                            for m in rows.mid.unique()])
    rows["candidate"] = rows.mid.astype(str) + "_" + rows.candidate
    # Keep a completely failed retrieval in the query table.
    return queries, rows[rows.mid != 0].drop(columns="is_truth")


def evaluate(queries, rows, version="v23", folds=5):
    """Fit afresh on each outer split. Caller must cross-fit upstream scores."""
    if queries[META].isna().any().any() or queries.mid.duplicated().any() or queries.truth.duplicated().any():
        raise ValueError("Use one fully specified query per canonical truth key")
    if not rows.mid.isin(queries.mid).all() or rows.duplicated(["mid", "candidate"]).any():
        raise ValueError("Unknown query or duplicate connectivity in its candidate pool")
    if rows.candidate.isna().any() or not np.isfinite(rows.base_pos).all():
        raise ValueError("Missing candidate or invalid position")
    if any(len(str(v).split()) != 1 for v in [*rows.candidate, *queries.truth]):
        raise ValueError("Use whitespace-free canonical IDs")
    table = rows.copy()
    table["is_truth"] = table.candidate.eq(table.mid.map(queries.set_index("mid").truth)).astype(int)
    for fold, (tr, va) in enumerate(GroupKFold(folds).split(queries, groups=queries.scaffold)):
        train, valid = queries.iloc[tr], queries.iloc[va]
        assert set(train.scaffold).isdisjoint(valid.scaffold)
        assert set(train.truth).isdisjoint(valid.truth)
        bundle = fit(table[table.mid.isin(train.mid)], version)
        models = core.load_boosters_from_bundle(bundle)
        features = set(core.COS_COLS).union(*bundle["family_spec"].values())
        for row in valid.itertuples():
            group = table[table.mid == row.mid].sort_values("base_pos", kind="stable")
            a, b = [], []
            if len(group):
                if group.sim_lib_max.nunique() != 1 or group.sim_lib_max.isna().any():
                    raise ValueError("Expected a constant library similarity per query")
                scores = core.score_group_with_bundle(
                    group.base_pos.to_numpy(float), float(group.sim_lib_max.iloc[0]),
                    {c: group[c].to_numpy(float) for c in features}, bundle, models)
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite prediction")
                a = group.candidate.tolist()
                b = [a[i] for i in np.argsort(-scores, kind="stable")]
            yield (row.mid, row.scaffold, row.source, row.instrument, row.availability,
                   fold, row.truth, " ".join(a[:25]), " ".join(b[:25]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries")
    parser.add_argument("--candidates")
    parser.add_argument("--version", choices=("v20", "v23"), default="v23")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.queries) != bool(args.candidates):
        parser.error("Pass both tables or neither for synthetic data")
    if args.queries:
        queries = pd.read_csv(args.queries, dtype={k: str for k in META})
        rows = pd.read_csv(args.candidates, dtype={"mid": str, "candidate": str})
    else:
        print("Synthetic demo only", file=sys.stderr)
        queries, rows = synthetic()
    results = list(evaluate(queries, rows, args.version, args.folds))
    assert len(results) == len(queries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("identity scaffold source instrument availability fold truth baseline challenger".split())
        writer.writerows(results)

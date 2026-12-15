"""Smoke-test training and inference on generated scores. No chemistry or network."""
import json

import numpy as np
import pandas as pd

from train import V23_FAMILY_SPEC, core, fit


def candidates(n=60):
    rng = np.random.default_rng(26)
    cols = sorted(set(core.COS_COLS).union(*V23_FAMILY_SPEC.values()))
    for mid in range(n):
        truth = rng.integers(1, 7)  # 6 means a retrieval miss
        for pos in range(1, 6):
            scores = {c: rng.normal() + .4 * (truth == pos) for c in cols}
            yield dict(mid=mid, base_pos=pos, sim_lib_max=(mid % 10) / 10,
                       is_truth=int(truth == pos), in_jnliang_excl=mid % 2, **scores)


if __name__ == "__main__":
    frame = pd.DataFrame(candidates())
    for version in ("v20", "v23"):
        bundle = json.loads(json.dumps(fit(frame[frame.mid < 55], version), allow_nan=False))
        models = core.load_boosters_from_bundle(bundle)
        assert len(models) == (25 if version == "v23" else 30)
        for mid, group in frame[frame.mid >= 55].groupby("mid"):
            scores = core.score_group_with_bundle(
                group.base_pos.to_numpy(dtype=float), float(group.sim_lib_max.iloc[0]),
                {col: group[col].to_numpy() for col in group if col not in
                 ("is_truth", "mid", "base_pos", "sim_lib_max", "in_jnliang_excl")},
                bundle, models)
            assert len(scores) == len(group) and np.isfinite(scores).all()
            print(version, mid, "candidate order", (1 + np.argsort(-scores)).tolist())

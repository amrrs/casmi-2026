# Reproduction guide

[Overview](../README.md) · [Inputs and provenance](sources.md) · [CV design](validation.md)

The repository has three levels of reproducibility. Start with the one closest to your question.

## 1. Recompute the diagnostics on ranked predictions

Python 3.10+ is sufficient. From the repository root run

```bash
python -m unittest discover -s tests -v
python audit.py examples/paired.csv
```

The [eight-query example](../examples/paired.csv) has an average change of **+0.177083**. It is intentionally small so you can trace every term by hand. The two gains in first place and one loss give a different picture from the three overall improvements and two declines. The wide interval is part of the lesson.

Supply a CSV with these columns in a separate file per search condition when the same identities recur.

| Field | Meaning |
|---|---|
| `identity` | Unique normalized molecular identity or a one-to-one surrogate |
| `scaffold` | Preassigned cluster for splitting and bootstrap |
| `source`, `instrument`, `availability` | Evaluation strata |
| `fold` | Outer fold. A scaffold spanning folds is rejected |
| `truth` | Correct normalized connectivity key |
| `baseline`, `challenger` | Space-separated normalized keys, best first, at most 25. A blank means no returned candidates |

This format is for evaluation. Convert SMILES with the [official scorer](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) first. A repeated guess still consumes a position. Join outputs to a complete query manifest before exporting. The audit cannot see a query omitted from both files. For recurring molecules across conditions, compare paired differences within molecule.

The audit reports unconditional MRR, top-choice changes, missing-answer recoveries and evictions, the number of identical nonempty leaders, leave-one-source-out changes, and a scaffold bootstrap. The historical replay used NumPy’s random generator. The portable audit uses Python’s standard library, so simulated quantiles can differ slightly.

## 2. Train and cross-fit the scoring model

The [training wrapper](../solution/train.py) extracts the original feature, training and blend logic into a small program. The [demo](../solution/demo.py) uses synthetic candidate scores. The [grouped validation example](../solution/crossfit.py) is a new post-competition implementation. Neither requires a GPU or a Kaggle account. GitHub Actions tests them on Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1
python solution/demo.py
python solution/crossfit.py --version v23 --output outputs/v23.csv
python audit.py outputs/v23.csv
```

The demo fits both bundle types, round-trips JSON, checks for finite scores on held-out molecules and prints candidate order. The cross-fit example creates 60 query records including one fully failed retrieval. It compares the base order with the learned core on a fixed pool. The simulated labels, sources and availability tags carry no scientific evidence.

### Substitute your own pre-scored candidate tables

The query table needs one row per unique truth with columns `mid,truth,scaffold,instrument,availability,source`. Include molecules that returned no candidates. The candidate table needs one row per unique `(mid,candidate)` and these columns.

- `mid`, `candidate` (canonical key), numeric `base_pos` and `sim_lib_max`, constant per query for the latter. Pre-sort tied positions deterministically.
- A numeric score column for every entry of [DEFAULT_FAMILY_SPEC and COS_COLS](../solution/gold_v19_meta_core.py#L25). V23 adds `v12a,v12c,rrkm,d3_v2`. Higher means better. Verify signs, missingness and checkpoint provenance.
- For V20 supply `in_jnliang_excl` as a binary, per-molecule eligibility flag. Derive it from the actual upstream exclusion manifest. If unknown, avoid making any clean-holdout claim.

```bash
python solution/crossfit.py --queries data/queries.csv --candidates data/candidates.csv \
  --version v23 --folds 5 --output outputs/heldout.csv
python audit.py outputs/heldout.csv
```

The program derives labels by comparing candidate keys to truth, refits the scaler and all heads per fold, and sends only model features to the scorer. Verify upstream scores separately. If a base model saw the held-out truth in training, outer splits at the meta-ranker stage cannot undo that exposure. A shared table cannot represent arbitrary outer-fold-specific upstream retraining. For that design, rebuild each fold’s inputs inside the outer loop in [the protocol](validation.md).

To export a final bundle, supply an already eligible candidate table with the same score fields and an explicit binary `is_truth`. The caller chooses the training subset. Use only after evaluation and keep the output private.

```bash
python solution/train.py data/training.csv outputs/gold_v23_meta_bundle.json --version v23
```

The original V20 export restricted source to `bstar` and `isdb` and fold identities to 0 and 1. V23 used an enriched fold 0+1 table. Exact historical tables and fitted bundles are absent. The wrapper omits original hard-coded CV summaries, manual paths, and automatic dataset copying. It does not build the spectra, the database, post-calibration inputs or a Kaggle submission from scratch.

## 3. Inspect the competition implementation

**Read the archived rank files as notebook cells. Importing one executes its historical entry point.** Their comments preserve development-era claims and older version names. Treat the ledger and analysis as the record of measured performance.

| File | What to inspect |
|---|---|
| [Shared inference](../solution/gold_v19_meta_core.py) | Per-query features, missing values, standardization, ensemble scoring |
| [V23 settings](../solution/v23_config.py) and [stage](../solution/v23_rank.py) | Best private family and documentation prior |
| [V24 settings](../solution/v24_config.py) and [stage](../solution/v24_rank.py) | Same bundle with COCONUT expansion |
| [V44 settings](../solution/v44_config.py) and [stage](../solution/v44_rank.py) | Different bundle, guarded first-choice changes and second search |
| [Panel preparation](../evidence/replay/prepare.py) | The identity exclusions, instrument filter and sampling scheme |
| [Replay](../evidence/replay/verify.py) | Frozen V38/V43/V44 stage capture inside a V46 experiment and bootstrap |

The Kaggle ranking stages expected earlier notebook cells to have run in the same namespace. They require the corresponding config globals, shared feature module, GPU model packages, mounted checkpoints, original `submission.csv`, pre-overlay order and populated `_C2_E160_STATE`. The replay scripts also require previous panel artifacts and an exact private V46 notebook. These are historical source extracts. Do not execute them against working submissions.

GitHub Actions checks syntax, portable examples, score records and local documentation references. It does not verify historical hidden-test execution or recompute measurements from withheld data.

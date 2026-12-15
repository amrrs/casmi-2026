# The cross-validation we missed

[Overview](../README.md) · [Original panel builder](../evidence/replay/prepare.py) · [Original evaluator](../evidence/replay/verify.py) · [New grouped example](../solution/crossfit.py)

## Reconstructing the last decision

Before submitting V44, we required an improvement of at least .010 against V38 on separate identities, a positive result without GNPS and another after dropping the five largest gains. We also checked that the target-instrument panel did not materially regress. The last check was too weak to establish an improvement on the instrument we cared about.

| V44 minus V38 | Queries | Δ MRR@25 | Paired 95% interval | Better / worse | Drop highest five |
|---|---:|---:|---:|---:|---:|
| Development | 850 | +.01085 | +.00667 to +.01554 | 27 / 9 | +.00796 |
| Confirmation | 600 | +.01203 | +.00622 to +.01871 | 20 / 7 | +.00793 |
| Enveda timsTOF | 245 | +.00204 | −.00612 to +.01224 | 3 / 2 | −.00417 |
| Enveda outside initial development, a subset of the 245 | 35 | .00000 | — | 0 / 0 | — |

These rows overlap in purpose and differ in sampling. Do not average them. The development and Enveda intervals resampled queries. The confirmation interval resampled 436 scaffold groups with replacement 12,000 times, summing changes and dividing by the number of molecules in the sampled groups. It kept the original molecule-weighted estimand. All acyclic compounds shared a fallback group. The 35 unchanged results tell us little about changes with low activation rates.

### Inside the 600

The preparation script excluded prior evaluation identities, filtered out timsTOF and Enveda-180, rejected raw/standardized key disagreements and used only four available fingerprint checkpoints. Each identity used its held-out fingerprint checkpoint. The sample contained 489 non-GNPS and 111 GNPS identities. One query had no usable spectra and contributed zero to both arms. The starting lists came from a published out-of-fold dataset.

| Stage | MRR@25 | Change from previous | Better / worse | First gained / lost |
|---|---:|---:|---:|---:|
| V38 | .614280 | — | — | — |
| V43 pair swap | .622613 | +.008333 | 11 / 1 | 11 / 1 |
| V44 second search | .626305 | +.003692 | 9 / 6 | 0 / 0 |
| V46 exploratory swap | .626305 | .000000 | 1 / 1 | 1 / 1 |

V44’s incremental step recovered nine missing answers. The pair swap accounted for all first-place improvements. Removing GNPS left +.010082 for V44 over V38. Deltas by fingerprint fold were +.012607, +.017652, +.009703 and +.007460. These folds share upstream assumptions. Four positive estimates are compatible with the same systematic error.

Our replay accepted the truth key against either a tautomer-normalized key or a raw connectivity key. Kaggle applies its own canonicalization. For future runs, pin the official metric and report every disagreement with the proxy.

### The result depends on which compounds arrive

Proxy-class deltas for V44 over V38 were C1 **0**, C2 **+.006914**, C3 **+.033488**. They describe our benchmark construction. A C3 proxy may be recoverable from an updated catalog. The competition’s truly novel molecules can be outside the search space altogether.

A useful sensitivity calculation is to assume fixed within-class changes and change only the mixture. For example, consider 70% C1, 25% C2 and 5% C3.

```text
0.70 × 0 + 0.25 × .006914 + 0.05 × .033488 = .003403
```

That scenario is illustrative. The private mixture was unknown. A better interval on our original panel cannot repair a missing instrument, an easier database, a different acquisition protocol or a shared upstream training set.

## The replacement design

The following is a proposed protocol. We did **not** complete it during the competition.

### 1. Split identities before building anything

Normalize structures with the official metric. Retain both raw and normalized identifiers for auditing. Group all repeated spectra, collision energies, adducts, stereochemical representations and tautomers of a molecule together. Merge groups linked by the same scaffold for the harder evaluation. For acyclic compounds, predeclare a meaningful grouping or report them separately. Inspect the largest groups before assigning folds.

Reserve a **locked target-instrument natural-product panel**. Record the counts by instrument, chemical family, source, adduct, availability and number of scans. Leave a library or acquisition batch out separately. If a critical cell is empty, report it as unknown. Our 245 target-instrument examples were all C1 proxies. The 600 identities could not fill the target-instrument C2/C3 cells.

### 2. Cross-fit every learned input

Use outer folds for evaluation and training-only inner folds for feature selection, calibration, thresholds and model selection. Within each outer training set generate cross-fitted candidate scores for training the meta-ranker. Refit the chosen upstream models on that outer training set and score the outer validation set once. Recompute the search index, decoys, priors and normalization where they depend on training data. Keep an immutable manifest of each model’s training keys and all search sources.

```text
for outer_train, outer_valid in scaffold_splits(development):
    for recipe in predeclared_recipes:
        choose settings using inner splits of outer_train
        build out-of-fold candidate features within outer_train
        fit meta-ranker and calibration on those features
        fit upstream models on outer_train
        for condition in [reference, structure_only, excluded]:
            rebuild permitted indexes for this condition
            run complete pipeline on outer_valid from the spectra
            record empty searches, ranks, resources and errors
compare frozen recipes on the locked panel only once
```

The supplied [crossfit example](../solution/crossfit.py) implements the **outer meta-ranker** portion on pre-scored candidate rows. A valid upstream split remains the caller’s responsibility. The original five seeds × five LightGBM fits were a way to build an ensemble. Treating those 25 models as 25 independent validation folds would exaggerate the evidence.

### 3. Change availability on the same spectra

Kamil Machalica’s [sixth-place comparison](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/25-guesses-two-final-picks-6th-place#3569528) motivated this test. Use a common set with a verified searchable answer, keep peak lists fixed, and make three separate runs.

| Condition | Allow | Remove | What it tests |
|---|---|---|---|
| Reference | Independent measured reference and structure | Query scans, duplicate acquisitions and forbidden source | Reference matching |
| Structure only | Correct catalog structure | All matching measured references across sources | Retrieval and isomer discrimination |
| Excluded | Generation and edits from other structures | Exact answer and aliases from every lookup, cache, prior and candidate index | Recovery beyond database lookup |

Build a per-query deny list using canonical connectivity. Apply it **before nearest-neighbor lookup and truncation**. Refill the search from eligible candidates. Log the source of each proposal. Allow a generator to independently rediscover the correct molecule. Filtering the final output by answer would erase the very success this test is intended to detect.

Verify that every condition has identical query keys and spectra hashes. Count only one observation per query within each condition. When pooling conditions, resample all replicas of a molecule or scaffold together and declare the condition weights. A pretrained model with unknown training overlap remains a separate source of uncertainty.

### 4. Record how the error moved

- Measure pool recall before ranking, Hit@1, Hit@5, Hit@25 and unconditional MRR@25. Also measure conditional MRR when the truth was present, labeled explicitly.
- Save score changes per stage. Count new hits, evictions, first-place gains and losses. Record model overlap, especially cases where one is correct and the other misses.
- Report paired intervals by scaffold, removal of the largest wins, leave-one-library-out sensitivity and plausible mixture scenarios. Inspect the weak cells even if the overall change is positive.
- If there is no target-instrument evidence on novel molecules, keep that uncertainty visible. A smaller confidence interval on the wrong population cannot resolve it.

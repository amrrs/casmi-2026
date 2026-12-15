# A decision sheet for the next competition

Copy this before opening a new holdout. Record the evidence available at decision time. Append the actual outcome after scoring.

## Experiment

| Field | Enter before scoring |
|---|---|
| Frozen baseline, challenger and code hashes | |
| One change and expected mechanism | |
| Which case should improve? Which could regress? | |
| Pretraining, index and candidate-source provenance | |
| Split key, cutoff date and prior exposure of this panel | |
| Required target-instrument × availability cells and minimum counts | |
| Primary metric, practical effect size, uncertainty and stop rule | |
| Last safe submission time including queue, rerun and recovery | |

## Before trusting a gain

- [ ] Every query is counted once. Failures and missing answers remain in the denominator.
- [ ] Checkpoint, search, calibration and ranker splits have been checked independently.
- [ ] Compare source-held-out and scaffold-held-out results. Label any unknown training overlap.
- [ ] Run the same queries with measured reference available, structure only and exact answer excluded from lookup.
- [ ] Inspect pool recall, Hit@1, Hit@25, MRR, gains, losses, evictions and recoveries per stage.
- [ ] Drop the five highest deltas, omit each source in turn and test plausible deployment mixtures.
- [ ] Test full retrieval at the production budget. Log fallbacks and count which stages actually fired.
- [ ] Separate a valid notebook run from a measured accuracy gain. Run a final ID and file-format check.

## Two final picks

Use unseen, paired predictions on the same queries. Freeze the primary choice first. Compare every credible alternative against it.

| Quantity | Primary | Alternative A | Alternative B |
|---|---:|---:|---:|
| Overall MRR and interval | | | |
| Target-instrument MRR | | | |
| No-reference and excluded-structure MRR | | | |
| First-place agreement with primary | 100% | | |
| Correct first when primary missed | — | | |
| Missed first when primary was right | — | | |
| Recovered truths missing from primary top 25 | — | | |
| Worst source and worst plausible mixture | | | |
| Shared weights, retrieval index, failure modes | | | |
| End-to-end runtime and fallback count | | | |

Diversity is useful when the alternative is competitive and succeeds on plausible slices where the first model struggles. Random disagreement is cheap. If two entries solve almost the same molecules, ask what new risk the second entry covers.

Kaggle counts the better **whole submission**. Combining the better rank for each molecule with hindsight creates an unrealizable oracle. As a sensitivity test, evaluate both whole-entry means in each plausible source mix. Inspect the better of those means per mix and disclose the assumptions.

## Sign-off

- **Evidence available at selection time** —
- **Remaining uncertainties and reason for the pair** —
- **Two submission IDs, notebook versions and file hashes** —
- **Who verified the selected entries on Kaggle and when** —
- **After scoring, what transferred and what changed our view** —

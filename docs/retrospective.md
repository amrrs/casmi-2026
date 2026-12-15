# How we ended up optimizing the wrong thing

[Overview](../README.md) · [Score ledger](../evidence/submissions.csv) · [Validation protocol](validation.md)

The public leaderboard covered roughly 31% of the test data. Each time we chose a direction based on that score we learned something about the same subset. We could see neither the remaining molecules nor which individual predictions changed. Below, the private column is hindsight throughout.

| Family | Public | Private | What changed |
|---|---:|---:|---|
| V4 → V5 | .524 → .495 | .363 → .365 | Expanded when a new model could replace the first guess |
| V8 → V11 | .524 → .450 | .384 → .360 | Changed several retrieval and scoring components together |
| V12B → V12A | .466 → .529 | .356 → .366 | Returned to a cleaner base with fewer early interventions |
| V19B → V20 | .531 → .535 | .387 → .382 | New listwise blend and library-dependent features |
| V20 → V22 | .535 → .523 | .382 → .396 | Added fragmentation, fingerprint and prior evidence |
| V23 / V24 | .506 | .405 | Seven families, with an additional database search in V24 |
| V25 | .504 | .402 | Another variant of the seven-family approach |
| V34 | .532 | .382 | Proposed structures from screening-library neighbors |
| V36 / V38 | .536 | .389 | Protected COCONUT insertions and narrower promotion rules |
| V40 / V42 | .524 / .526 | .395 / .392 | Reconsidered the first two guesses with additional scorers |
| V44 | .536 | .389 | Strict pair check followed by a protected PubChemLite insertion |

These are version comparisons. Several involved multiple edits. Aggregate Kaggle scores cannot isolate component effects.

## The early signals we should have kept

**Correlated models can outvote a good library match.** Our early work included dual-polarity fingerprint networks, an exact-mass model, a forward fragmentation model and a fingerprint-to-SMILES denoiser. In V5, several fingerprint predictors could agree with very little margin. They had similar inputs and could miss the same isomer. A vote count overstated their independence. Claude’s review raised this concern early. V5 lost .029 public relative to V4 yet gained .002 private. Even a dramatic public reversal gave ambiguous guidance.

**A model can look strong for the wrong reason.** Comparing real, popular compounds to obscure decoys made source counts and publication counts unusually predictive. The team removed these features from the learned V19/V20 core. Later V23 used a bounded documentation term after scoring. We should have varied the decoy construction and measured the prior separately on each source. Likewise, holding molecules out of our final learner could never prove that an external checkpoint had never seen them.

**Matching two distributions by mean and standard deviation can break retrieval.** The V12B investigation found that rescaling fingerprint logits changed the tails used by downstream retrieval. We also found a path where a demotion record remained empty. The safer engineering choice was to preserve original retrieval outputs, combine candidate scores afterwards, and compare the full before/after lists. We cannot assign the exact leaderboard losses to these bugs.

## The fork on December 11

The V23 training record reported a gain of **0.0357** against V20 on a 633-query development comparison. V23 and V24 then fell .029 below V20 publicly. The right response would have been to keep the family under investigation and ask which compounds it solved uniquely.

The training script records the validation numbers as constants. Its export-time parity check verifies scoring math. It does not regenerate that experiment. We therefore treat the gain as a historical lead with incomplete provenance. It would have justified a fresh head-to-head comparison under common search conditions. It could not establish the winning selection in advance.

After the deadline the three related versions V23, V24 and V25 all scored above .400 privately. V23 and V24 tied to three decimals. That gives no basis for assigning their advantage to V24’s additional COCONUT search alone.

## V34 taught us the cost of a missing control

A screening benchmark suggested roughly +.0143. The public gap to gold at that point looked similar. We made a bad inference by treating the two numbers as transferable.

- A neighboring spectrum shared a substantial structural core on **262/350** screening compounds and **8/210** Enveda natural products in our comparison.
- The [host’s clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741404) explains why the visible examples looked like screening compounds. Kaggle replaced them for scoring.
- On a separate replay, rescoring existing candidates gained .00312. Adding the proposed structures improved **zero**, worsened **20**, and pushed **three** truths outside the top 25.

Protecting first place still allows damage. Move the correct structure from third to fourth and its score falls by 1/12. An insertion at position 25 can erase the previous last hit.

## Which later changes actually helped?

On a fresh 400-query comparison, V38 recovered 28 answers missing from the original top 25. **27 of those came from the hardest proxy class.** Reordering the original pool alone contributed just .00018. A broad V37 promotion rule had helped 13 and hurt 40 in development, so V38 restricted promotions to new structures. A useful development result still depended on how often those cases would occur.

V40 then gained .01520 against V36 on 560 more identities. All four folds improved, but the panel excluded timsTOF. Relative to V36 it lost .012 in public and gained .006 in private. We should have recorded this as a disagreement between measurements. Calling it a failed model based on the public result alone was premature.

Codex’s V44 experiment passed its predeclared comparison, and the [stage-by-stage results](validation.md) explain exactly what that demonstrated. The main problem was the question we had chosen to test.

## What sixth place did differently

[Kamil Machalica’s write-up](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/25-guesses-two-final-picks-6th-place#3569528) is valuable because he changed what the system could search while holding the molecules fixed. He trained a shared spectrum–structure encoder with hard negatives and used learned SMILES generation alongside retrieval. One generator could use nearby structures and formula differences. Separate shortlists gave generated candidates time to compete before final fusion.

On the same 97 difficult molecules, his two pipelines changed order when he removed the truth from retrieval. His selected S119 scored .622 against S109’s .645 with access and .173 against .116 without it. The intervention made the trade-off visible. It cannot tell us how much a particular model would have helped our pipeline.

He also reports 98.1% first-choice agreement between his selected pair. His alternative S109 found 42 distinct first-place answers missed by S119, compared with two for S118. S109 scored .483 privately but was unselected. S119 counted at .455. We lack the corresponding paired prediction matrix for our own finalists. We cannot infer their overlap from matching score totals.

## What we would prioritize next time

1. Freeze a small, target-instrument natural-product panel before tuning. Keep it inaccessible during routine development.
2. Rebuild search on paired availability conditions. Measure missing-answer recovery before training another reranker.
3. Compare a V23-style pipeline with a retrieval-plus-generation system on the same queries. Keep the time budget fixed.
4. Save every candidate list, shortcut, model version and inference time privately. Use the [decision sheet](decision.md) before the deadline.

We cannot establish how much of the public/private gap came from repeated public tuning, chemistry, instrument effects, sampling variance or training overlap. We can establish that our final validation left important combinations untested.

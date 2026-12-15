# Our solution, from a spectrum to 25 guesses

[Overview](../README.md) · [Training and inputs](reproduce.md) · [Credits](sources.md)

A mass spectrum records the mass-to-charge ratios and intensities of fragments. Several molecules can share a formula. We often had to decide which arrangement of atoms could explain the fragments across multiple scans, ion forms and collision energies.

## The objective changes how to spend time

Kaggle scored the first correct guess for each molecule. With its rank denoted by *r*, the contribution is 1/*r* through rank 25 and zero after that. Average **over molecules**, including misses. The [official metric](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) applies tautomer canonicalization using RDKit 2026.03.3 and compares the connectivity portion of the InChIKey.

Moving a correct answer from second to first earns 0.5. Adding a previously missing answer at 25 earns 0.04. One mistaken swap from first to second erases more than twelve such recoveries. This is why we tracked coverage and top-choice changes separately.

## Shared upstream search

1. Group scans by molecule. Preserve polarity, adduct, instrument and collision energy. Infer neutral mass from precursor and adduct where supported. Avoid pooling incompatible ion forms as if their peaks had identical meaning.
2. Search spectral references and chemical catalogs. Combine library similarity, predicted fingerprint compatibility, formula evidence and analog proposals. External library matching and upstream isomer ranking yield the starting order.
3. Retain the original order, pre-overlay list, scan metadata, per-candidate model scores and any additional structures. Several stages inherited from community notebooks communicate through the notebook state named `_C2_E160_STATE`. See [mounts and upstream references](sources.md).
4. Score candidates together by molecule. Deduplicate by canonical connectivity before taking the final 25. Write one row per expected ID with guesses joined by semicolons.

The upstream notebook used community implementations and mounted assets. Our readable source starts at the scoring and reranking stage. In the archive, internal names like V19 and Cell 40 survived across subsequent versions. The configuration and executed code determine the actual model.

## Branch A · V23 and V24

[Training](../solution/train.py) · [Feature construction](../solution/gold_v19_meta_core.py) · [V23](../solution/v23_rank.py) · [V24](../solution/v24_rank.py)

V23 expanded V20’s five families to seven. The aim was to separate different kinds of evidence before asking a learner to combine them.

| Family | Inputs | Question |
|---|---|---|
| Forward, both polarities | GLACIER, ICEBERG | Do predicted peaks look like the measured peaks? |
| DreaMS-GINE | Spectrum and graph scores | Do the learned representations agree? |
| Forward across adducts | Spectrum similarity, fragments, neutral losses | Does the structure explain different ion forms? |
| JN group | V10, V9, CrossPhys, V11 | How do the forward and isomer scorers rank competitors? |
| Fragment coverage | MAGMA-derived and fragment scores | How much observed signal can plausible fragments explain? |
| V12 / RRKM | V12a, V12c and RRKM | How plausible are fragmentation paths? |
| DreaMSFP-D3 | D3 v2 | Does the predicted fingerprint match the candidate? |

### Features and training

For each molecule, standardize each score across candidates with finite values. Average within a family, then standardize that average. Also compute the distance to the family winner, the mean reciprocal rank feature 1/(6 + rank), and the margin against the initial leader. Add the fraction of families favoring a challenger, mean and minimum family scores, base-position features and interactions at library similarities below 0.55 and at least 0.85.

The V23 exporter used 633 development queries with 16,070 candidate rows. Its three heads were a top-one softmax objective with L2 penalty 0.06, a class-balanced logistic model with C = 0.20 and 25 shallow LightGBM LambdaRank models. For each of five seeds the trees used five overlapping training subsets. The final linear models used the whole eligible development table. A query with no positive cannot teach the softmax head which candidate to prefer. It still belongs in the evaluation denominator.

For one query, let z() standardize over candidates. The simplified V23 scoring recipe is

```text
blend = 0.55 z(listwise) + 0.15 z(logistic) + 0.30 z(mean tree score)
        + 0.24 COS8
score = z(blend) + 0.10 z(mass) + 0.15 z(formula consensus)
        + documentation_weight × documentation
```

COS8 is a fixed composite of eight scorers. Mass compatibility uses a Gaussian with 5 ppm scale. Formula consensus sums softmax probability over candidates sharing a formula. The bounded documentation term combines citation, source, substance and source-breadth signals. Its weight is 0.95 when library similarity is at least 0.55 and 0.55 otherwise. The learned feature core excluded these count priors, yet V23 explicitly used them afterwards. Test both parts independently.

### What V24 added

[The injection routine](../solution/v24_rank.py#L913) searched the October 2026 COCONUT index within 15 ppm for timsTOF and 10 ppm otherwise. It used the existing candidates to standardize both a fingerprint dot product and a soft Tanimoto similarity. An equal blend had to exceed the 75th percentile of valid existing scores. Up to three structures entered with base position 25 for joint rescoring. This opened the possibility of rescuing a missing molecule and of displacing a correct leader.

## Branch B · V20 through V44

[V44 source](../solution/v44_rank.py) · [V44 bundle choice](../solution/v44_config.py)

V44 loaded the **V20** bundle. It did not inherit V23’s seven-family model. This distinction matters when interpreting a higher version number. V20 combined two training populations. Within each, the blend used 0.45 listwise, 0.20 logistic, 0.35 tree and 0.15 additional COS8 evidence. One population was restricted using the JN exclusion flag. The other used the broader eligible fold subset.

| Stage | What could change | Why |
|---|---|---|
| [V36/V38](../solution/v44_rank.py#L1069) | Search COCONUT, insert and selectively promote newly retrieved candidates | Preserve the leader. Protect the top three during insertion if either leading candidate has database support. Demand agreement across forward models and scans for promotion. |
| [V43](../solution/v44_rank.py#L1528) | Exchange the first two candidates | At library similarity below .85, require at least three of four model means to favor the challenger and at least two thirds of model-by-scan comparisons to agree. Then require all three extra V10 scores to win. |
| [V44](../solution/v44_rank.py#L1575) | Insert at most one additional PubChemLite candidate | Keep first place unchanged at this stage. Also preserve the top three if library similarity is at least .85 or a leading candidate has COCONUT support. |

For V43, a newly retrieved runner-up needed a weighted V10 margin above .02. An existing runner-up needed more than .05, matching formulas and fingerprint support. A change in the pool also changes the candidate-relative normalization, so always compare predictions after every stage.

## Failure modes in production

- Resolve the competition directory explicitly. A V34 preview found two mounted files with the same name. Select by source and assert that query and expected ID sets agree.
- Check collision energy, instrument flags, adduct indices, atomic-number encodings and checkpoint feature order. A successful tensor operation says nothing about the meaning of each channel.
- Save the last valid file before optional steps, set a runtime budget, and report attempts, successes, skipped queries, fallbacks and changed ranks. V44 could skip the final search when time was short.
- Exercise weak matches and zero-eligible cases in addition to ordinary previews. Our V44 preview produced 400 unique rows but triggered neither an insertion nor an eligible pair on its small active subset.
- Verify exact ID coverage, parseability, absence of duplicate connectivity, delimiter and maximum list length before export. Compare the entire list against the expected previous stage, including any demoted structures. A valid CSV can still be a regression.

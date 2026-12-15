# CASMI 2026 · What our validation missed

[![Verify examples](https://github.com/amrrs/casmi-2026/actions/workflows/check.yml/badge.svg)](https://github.com/amrrs/casmi-2026/actions/workflows/check.yml)

We had two chances to choose a final submission. Our highest public score was **0.536**. Three versions reached it. All three scored **0.389** on the private split. The two versions we most needed to reconsider had scored just **0.506** in public.

This is team **amrrs**’s solution and retrospective for [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The task was to identify a molecule from its mass spectra in up to 25 guesses. We finished **194th** on the preliminary [private leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) on 15 December 2026. We missed gold. The most useful result of our last experiment was learning how a credible validation gain could disappear.

![Public and private scores for all 38 scored submissions. The best private versions lie to the left of the public leaders.](docs/scores.svg)

| What we measured | Private MRR@25 | Gap to gold |
|---|---:|---:|
| Our counted result | 0.389 | 0.044 |
| Best submitted scores in hindsight, V23 and V24 | 0.405 | 0.028 |
| Last gold position, 24th | 0.433 | — |
| Sixth place, Kamil Machalica | 0.455 | — |

A better final choice could have recovered **0.016**, about 36% of the gap. At the displayed precision, 0.405 sat around ranks 77–80. We still needed a better system to reach gold. Equal rounded scores cannot tell us which individual molecules changed or which of several tied versions counted.

## Start here

| If you have… | Start with… |
|---|---|
| Five minutes | [The experiments that changed our minds](docs/retrospective.md) |
| A ranking problem | [Our solution from candidate retrieval to final order](docs/solution.md) |
| A suspicious validation gain | [The cross-validation design we missed](docs/validation.md) |
| Two model outputs | [Run a paired audit](docs/reproduce.md) and measure distinct wins, losses and missing answers |
| An experiment to plan | [Copy the pre-submission worksheet](docs/decision.md) |
| A score to check | [All 38 scored submissions](evidence/submissions.csv) and [paired comparisons](evidence/validation.csv) |

## Try it in one command

With Python 3.10 or newer, run this from the repository root. The example uses invented molecule IDs and the standard library.

```bash
python audit.py examples/paired.csv
```

The challenger improves three of eight queries and harms two. Two previously missing answers enter the list. Try changing a single first-place prediction and watch how much it moves the average.

For the training exercise, install the dependencies in a fresh Python 3.11 environment. The commands below generate synthetic candidate scores, train the V23 meta-ranker on five scaffold splits, then evaluate every held-out molecule. Use a fresh output filename for each run.

```bash
python -m pip install -r requirements.txt
python solution/crossfit.py --output outputs/paired.csv
python audit.py outputs/paired.csv
```

## What went wrong in our last test

V44 beat V38 by **+0.01203** on 600 previously unused identities. All four fingerprint folds improved. Even after removing the five biggest gains, the difference was positive. Yet this confirmation sample excluded the target instrument, and it started from previously computed candidate lists. The 35 target-instrument examples outside development showed **zero change**. The two submissions subsequently tied on both displayed leaderboard scores.

That is the distinction we would make before spending another submission. A precise answer to “does this change help on these lists?” leaves open “will we retrieve and rank the right structures on this instrument?”

## What is reproducible

The [original ranking stages](solution/) and [historical validation scripts](evidence/replay/) preserve the actual logic. The training wrapper, synthetic exercises and audit are new teaching tools. The original Kaggle pipeline depended on upstream notebooks, model assets and competition inputs. **This repository does not reproduce a hidden Kaggle run from raw spectra.** No competition records, model checkpoints, private predictions or credentials are included. See [inputs and credits](docs/sources.md) for provenance and access limitations.

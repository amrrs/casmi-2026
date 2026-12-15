# Provenance and credits

[Overview](../README.md) · [Reproduction guide](reproduce.md)

Team **amrrs** participated through the Kaggle account **nulldata**. This retrospective brings together the team's development notes, Claude’s early reviews, Gemini Neon’s experiments, Codex’s later validation work, notebook source and Kaggle scores. An account record identifies a submission, but cannot determine which collaborator initiated it.

- [Competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra), [data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data), [rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules), [metric](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) and [host clarification on visible examples](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741404).
- [Leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) and [team submissions](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions) as observed on December 15, 2026. The latter is account-specific. The [ledger](../evidence/submissions.csv) preserves the 38 completed entries, dates in UTC and displayed scores. Early lowercase labels precede the later uppercase series. The submission number is the unique key.
- [Kamil Machalica’s sixth-place report](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/25-guesses-two-final-picks-6th-place#3569528) supplied the paired search intervention and final-pick comparison discussed here. His local scores use different panels and cannot be compared directly with ours.
- Our solution built on community work, including the V66AG lineage, jnliang’s e160 fusion, [selective reranking](https://www.kaggle.com/code/omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps), sanpier’s work, the attributed reproduction assets and scorers listed below. The repo includes our ranking-stage extensions and training logic. We have left out embedded third-party notebook bundles and data. Consult each source for permissions, access and citation details.

## Source integrity

The three notebook ranking stages and common module were unpacked from the encoded cell at zero-based index 41 and checked against its embedded SHA-256 digests. The config files preserve the accompanying assignments. These checks identify local source snapshots, not an attestation of the hidden run. The two panel scripts preserve their original filenames and content.

| Source snapshot | SHA-256 |
|---|---|
| V23 | `c33fa74bb02749f5beb01f61848a187b3f0f82fdfb762d34506a4bf0b13ec558` |
| V24 | `5020c0cb9ddeb4bf810a36c544228bc697c42135a898b30bb551c74725abc5a8` |
| V44 | `9fdefcbd1f17a19aa3ef99a90450296ce9627bb4a96131a6ba6c674db1ea63e1` |
| Panel | `7401ea67419968db11325d2d29e40be17ff2bb4e2c1ce85568a3a5670b8e0d8a` |
| Replay | `dea5a775733850c6eb8b331b49d555c3f28254c70fc4092f2832c39012a4d031` |

## Upstream inputs

These are the third-party mounts declared in the corresponding Kaggle metadata. A mount may be optional or unused on a particular execution. Versions and permissions can change. The list omits account-owned mounts, including trained weights, ranker bundles and earlier validation outputs. The scripts expect those too. No access keys, competition rows or checkpoint files are supplied.

| Kaggle resource | Type | Mounted for |
|---|---|---|
| [hukumjailer/casmi26-dreams-gine-fold0](https://www.kaggle.com/code/hukumjailer/casmi26-dreams-gine-fold0) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-dreams-gine-fold1](https://www.kaggle.com/code/hukumjailer/casmi26-dreams-gine-fold1) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-dreams-gine-neg-fold0](https://www.kaggle.com/code/hukumjailer/casmi26-dreams-gine-neg-fold0) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-forward-ms2-alladduct-fold0](https://www.kaggle.com/code/hukumjailer/casmi26-forward-ms2-alladduct-fold0) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-forward-ms2-alladduct-fold1](https://www.kaggle.com/code/hukumjailer/casmi26-forward-ms2-alladduct-fold1) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-glacier-posneg-fold0](https://www.kaggle.com/code/hukumjailer/casmi26-glacier-posneg-fold0) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-glacier-posneg-fold1](https://www.kaggle.com/code/hukumjailer/casmi26-glacier-posneg-fold1) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-iceberg-posneg-fold0](https://www.kaggle.com/code/hukumjailer/casmi26-iceberg-posneg-fold0) | code | V23, V24, V44, Replay |
| [hukumjailer/casmi26-phase4-oof-meta-ranker](https://www.kaggle.com/code/hukumjailer/casmi26-phase4-oof-meta-ranker) | code | V23, V24, V44, Replay |
| [popwenman/casmi26-scorer-train-v80](https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80) | code | V23, V24, V44, Replay |
| [adororay/casmi26-dreamsfp-d3-full](https://www.kaggle.com/datasets/adororay/casmi26-dreamsfp-d3-full) | datasets | V23, V24 |
| [ahmedberatozer/casmi26-glacier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier) | datasets | V23, V24, V44, Replay |
| [ahmedberatozer/casmi26-iceberg](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg) | datasets | V23, V24, V44, Replay |
| [bgunshui/casmi26-scorer-v2-model](https://www.kaggle.com/datasets/bgunshui/casmi26-scorer-v2-model) | datasets | V23, V24, V44, Replay |
| [cosmorin/casmi26-neon-3neural-scorers](https://www.kaggle.com/datasets/cosmorin/casmi26-neon-3neural-scorers) | datasets | V23, V24, V44, Replay |
| [dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) | datasets | V23, V24, V44, Replay |
| [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) | datasets | V23, V24, V44, Replay |
| [dmitriigluzdov/casmi26-identity-disjoint-validation-folds](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-identity-disjoint-validation-folds) | datasets | Panel |
| [dmitriigluzdov/casmi26-natural-product-knowledge-table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table) | datasets | V23, V24, V44, Replay |
| [dmitriigluzdov/casmi26-natural-product-panel-benchmark](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark) | datasets | V23, V24, V44, Replay |
| [dmitriigluzdov/casmi26-pubchem-popularity-prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior) | datasets | V23, V24, V44, Replay |
| [harrystalin/casmi26-v10ours](https://www.kaggle.com/datasets/harrystalin/casmi26-v10ours) | datasets | V44, Replay |
| [hoaiphuoc03/casmi26-v5-raw-data](https://www.kaggle.com/datasets/hoaiphuoc03/casmi26-v5-raw-data) | datasets | V44, Replay |
| [ishankarnick/casmi-scorer-x1full](https://www.kaggle.com/datasets/ishankarnick/casmi-scorer-x1full) | datasets | V23, V24, V44, Replay |
| [ishankarnick/casmi26-vt0](https://www.kaggle.com/datasets/ishankarnick/casmi26-vt0) | datasets | V23, V24, V44, Replay |
| [ishankarnick/casmi26-vtlp](https://www.kaggle.com/datasets/ishankarnick/casmi26-vtlp) | datasets | V23, V24, V44, Replay |
| [ishankarnick/casmi26-vtpid](https://www.kaggle.com/datasets/ishankarnick/casmi26-vtpid) | datasets | V23, V24, V44, Replay |
| [jnliang/casmi26-scorer-v10-fwdfrag](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v10-fwdfrag) | datasets | V23, V24, V44, Replay |
| [jnliang/casmi26-scorer-v11-isomercross](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v11-isomercross) | datasets | V23, V24, V44, Replay |
| [jnliang/casmi26-scorer-v7-crossphys](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v7-crossphys) | datasets | V23, V24, V44, Replay |
| [jnliang/casmi26-scorer-v7-xinst](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v7-xinst) | datasets | V23, V24, V44, Replay |
| [jnliang/casmi26-scorer-v9-fwdfrag](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v9-fwdfrag) | datasets | V23, V24, V44, Replay |
| [metric/rdkit-2026-3-3-wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel) | datasets | V23, V24, V44, Replay |
| [raykkretzschmar/casmi26-coconut-2026-10-index](https://www.kaggle.com/datasets/raykkretzschmar/casmi26-coconut-2026-10-index) | datasets | V24, V44, Replay |
| [raykkretzschmar/casmi26-gen-v12-rrkm](https://www.kaggle.com/datasets/raykkretzschmar/casmi26-gen-v12-rrkm) | datasets | V23, V24, V44, Replay |
| [samartalwar/casmi-2026-spectral-library-massbankharmonized](https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized) | datasets | V23, V24, V44, Replay |
| [sanpier/casmi-spectrum-model-v1](https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1) | datasets | V23, V24, V44, Replay |
| [sanpier/catalogue-experiment-saner](https://www.kaggle.com/datasets/sanpier/catalogue-experiment-saner) | datasets | V23, V24, V44, Replay |
| [superallen001/casmi26-dual-l1-32e0cb9e](https://www.kaggle.com/datasets/superallen001/casmi26-dual-l1-32e0cb9e) | datasets | V44, Replay |
| [taeyangg4/casmi26-extlib-gnps-full](https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full) | datasets | V23, V24, V44, Replay |
| [taeyangg4/casmi26-fr3to25-clean](https://www.kaggle.com/datasets/taeyangg4/casmi26-fr3to25-clean) | datasets | V23, V24, V44, Replay |
| [ttyn4519/casmi26-aprio3way-oof-lists-20261204](https://www.kaggle.com/datasets/ttyn4519/casmi26-aprio3way-oof-lists-20261204) | datasets | Panel |
| [xiangqizhang/casmi26-isdb-astra](https://www.kaggle.com/datasets/xiangqizhang/casmi26-isdb-astra) | datasets | V23, V24, V44, Replay |

# Validity is not enough: transfer learning, applicability domain and drug-likeness in de novo generation for Nav1.7 (SCN9A)

Supplementary code, data, figures and results for a  of *de novo
generation and QSAR prioritisation of candidate Nav1.7 (SCN9A) inhibitors by
transfer learning from a large-scale SMILES autoencoder*. **No docking** was
performed. This package is prepared for GitHub/Zenodo but **published**:
repository URL, archive DOI and coauthors are `` (see `CITATION.cff`).

## Headline result — claim gate NOT supported

The pre-registered claim gate (`PROTOCOL_PREREGISTERED.md`) allowed a
transfer-learning benefit to be claimed only if the finetuned model beat both
scratch and pretrain-only on novelty/diversity at comparable validity across
3 seeds. **That gate was not met, so the transfer-learning hypothesis is
reported as not supported.**

Under the frozen ranking rule (valid + novel InChIKey + applicability-domain
inside + calibrated P(active) ≥ 0.5 + predicted pIC50 ≥ 6 + no PAINS/Brenk +
SA ≤ 4.5 + QED ≥ 0.5 + Lipinski violations ≤ 1, then MaxMin diversity to ≤50),
from 10,000 generated SMILES per ablation/seed:

| Mode | Validity (mean, 3 seeds) | Unique novel (mean) | Passing frozen rule (total) |
|---|---:|---:|---:|
| Pretrain-only | 0.201 | 1,726 | 0 |
| Finetuned | 0.438 | 1,783 | **0** |
| Scratch | 0.079 | 631 | **19** (4 + 6 + 9 by seed) |

Per-seed detail: `results/ablation_comparison.csv`; the 19 scratch passers are
pooled in `results/scratch_pass_pooled19.csv` (Fig. 7). Finetune near-misses
(all-but-QED) and pretrain novel structures are in
`results/finetune_near_miss_*.csv` / `results/pretrain_top_diverse12.csv`
(Figs. 8–9) for inspection only.

**All generated candidates are prioritised hypotheses, not inhibitors.** There
is no docking and no prospective/experimental validation in this work; QSAR
scores are model predictions within a stated applicability domain, not measured
potency.

## Data and QSAR (summary)

- Target: human SCN9A/Nav1.7, ChEMBL release 37, CHEMBL4296, UniProt Q15858,
  IC50 only. 10,554 records retrieved → 9,125 after filters → **7,729 unique
  compounds** (median pIC50 per standard InChIKey); full flow in
  `results/curation_flow.csv` / Fig. 1. One curated set feeds both generator
  and QSAR.
- Murcko-scaffold-disjoint split (seed 20261227): train 5,409 / val 1,160 /
  locked test 1,160, zero scaffold/InChIKey overlap asserted; 50-compound
  train-only MaxMin seed panel (`data/processed/seed_panel.csv`).
- QSAR primary model (pre-registered): ExtraTrees(150), ECFP4(2048) + 12
  descriptors, scaffold GroupKFold CV, isotonic calibration on val, locked
  test evaluated once. Locked test (n=1,160): regression R² = 0.613
  (bootstrap 95% CI 0.574–0.651), MAE = 0.467; calibrated classification
  AUC = 0.852 (0.830–0.873), MCC = 0.489, Brier = 0.150. AD-stratified metrics,
  y-randomisation and calibration are in `results/04_qsar_manifest.json`,
  `results/qsar_locked_test_predictions.csv` and
  `results/qsar_calibration_bins.csv` (Figs. 2–4).
- Generation: BiLSTM-encoder/LSTM-decoder SMILES autoencoder; MOSES-train
  pretraining (1,579,397 kept after decontamination vs all SCN9A splits),
  finetune and scratch ablations, seeds 42/43/44; 10,000 generated per
  checkpoint (50% seed interpolation / 50% prior). Training histories:
  `results/history_*.csv` (Fig. 6); validity/uniqueness: Fig. 5;
  property distributions: Fig. 10.

## Exact-match metric correction (read before citing training manifests)

The nine `results/06_train_*_manifest.json` files report
`free_running_greedy_exact_match_val200` values above 1 for pretrain/finetune
(e.g. 1.28), which cannot be a proportion. The implied exact-match **counts**
(value × 200) are integers with maximum 256, i.e. 256 sequences were evaluated
while the field divided by 200. Corrected exact-match = **count / 256**:

| Mode | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Pretrain | 256/256 = 1.000 | 255/256 = 0.996 | 254/256 = 0.992 |
| Finetune | 205/256 = 0.801 | 187/256 = 0.730 | 190/256 = 0.742 |
| Scratch | 0/256 = 0.000 | 0/256 = 0.000 | 0/256 = 0.000 |

Original manifests are preserved unaltered for provenance; the correction is
tabulated in `results/exact_match_correction.csv`. Cite the corrected /256
values, not the raw manifest field. (Teacher-forced val loss in the same
manifests is a reconstruction loss, not language-model perplexity.)

## Contents

- `notebooks/` — Colab drivers `00`–`05` (see rerun below)
- `src/` — pipeline stages 01–08 + `ae_model.py`, `features.py`, `common.py`
- `tests/` — AE and fail-loud gate tests
- `PROTOCOL_PREREGISTERED.md` — frozen design, ranking rule and claim gate
- `REPLACED_ISSUES.md`, `VERIFICATION.md` — what the  replaced/fixed
- `data/processed/` — `scn9a_curated.csv` (7,729), `scn9a_split.csv`,
  `seed_panel.csv` (50)
- `figures/` — Figs. 1–10 (`fig1_*.png` … `fig10_*.png`)
- `results/` — stage manifests (`*_manifest.json`), logs (`results/logs/`),
  ablation/curation/QSAR tables, training histories, `vocab.json`, and for
  every mode/seed the generated `.smi`, `*_all_scored.csv`,
  `*_candidates_ranked.csv`, `*_candidates_final50.csv` and
  `*_provenance.csv`, plus pooled/near-miss tables and the exact-match
  correction. Empty final-50 files (header only) for pretrain/finetune are
  the real result (0 pass), not missing data.
- `EXCLUDED_LARGE_FILES.md` — checkpoints (`.pt`), `qsar_models.pkl`, MOSES
  SMILES and other large/regenerable files excluded from the git tree, with
  sizes and SHA-256; they may be archived later as a Zenodo file or GitHub
  Release asset, not committed to git.
- `MANIFEST.sha256` — SHA-256 of every file in this package (except itself).
- `SUPPLEMENTARY_INDEX.md` — item-by-item map.
- `LICENSE` (MIT, author placeholder ``),
  `DATA_LICENSE.md` (ChEMBL CC BY-SA 3.0; MOSES MIT attribution),
  `CITATION.cff`, `.zenodo.json`.

## How to rerun (Colab, notebooks 00–05)

The notebooks bootstrap from a Drive zip with a fixed internal layout, so
package the code first:

1. Download/clone this repository. Create a folder named
   `scn9a-colab-/` containing `notebooks/`, `src/`, `tests/`,
   `PROTOCOL_PREREGISTERED.md`, `requirements-colab.txt` and
   `MANIFEST.sha256` copied from this repository root.
2. Zip that folder as **`scn9a-colab-.zip`** (top level of the zip must
   contain `scn9a-colab-/src/common.py`) and upload it to the top level
   of Google Drive (`MyDrive/`).
3. Open each notebook in Colab and **Runtime → Run all**, in order. Outputs
   persist to `MyDrive/SCN9A__outputs/`; re-running is safe (completed
   stages skip on manifest-hash match, interrupted training resumes).

| Notebook | Runtime | What it does |
|---|---|---|
| `00_START_HERE_setup.ipynb` | CPU | unzip, install missing packages, mount Drive, unit tests, GPU check |
| `01_data_curation_split.ipynb` | CPU | ChEMBL 37 fetch → curation flow → scaffold split + seed panel |
| `02_qsar.ipynb` | CPU | scaffold CV, calibration, locked test once, applicability domain |
| `03_pretrain_finetune_ablations.ipynb` | **GPU** | MOSES download/decontamination + shared vocab → pretrain / finetune / scratch × 3 seeds |
| `04_generate_triage_rank.ipynb` | **GPU** | generate 10k per ablation/seed → triage → final ≤50 |
| `05_figures_tables_audit.ipynb` | CPU | figures, ablation table, claim-gate audit manifest |

Fail-loud rules: no fallbacks, mocks, synthetic data or silent cache reuse;
wrong ChEMBL release, missing GPU (03/04), vocab/checkpoint mismatch, scaffold
overlap or stale caches stop with `FAIL-LOUD: …`. Pretraining (1.58M × 25
epochs × 3 seeds) exceeds one free Colab session — reconnect with GPU and
Run all notebook 03 again; it resumes. Seeded runs are not bitwise
reproducible on CUDA (embedding scatter-add), so a rerun should match
statistically, not bit-for-bit. Figs. 7–10 and the pooled/near-miss tables in
this package were derived from the archived `results/` tables after the
notebook-05 audit (which produced Figs. 1–6).

## Provenance

Code/notebooks/protocol: clean- package build `2026-12-29`.
Outputs (`data/processed/`, `figures/`, `results/`) are the run outputs fetched
**28 Dec 2026** from Google Drive folder id
`1hqek5tu09CsAYW-BdXjIrlfXBSEXnxtv` (`SCN9A__outputs`). Stage manifests
record versions, seeds, timestamps and SHA-256 of stage outputs; verify this
package against `MANIFEST.sha256` (`sha256sum -c MANIFEST.sha256`).

## Citation

Repository URL and archive DOI to be added by the authors on publication.
Author list is a placeholder: Festus O. Ogungbemiro ``.

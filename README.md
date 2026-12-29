# Validity is not enough: transfer learning, applicability domain and drug-likeness in de novo generation for Nav1.7 (SCN9A)

Supplementary code, data, figures and tables for *de novo* generation and QSAR prioritisation for human Nav1.7 (SCN9A). No docking, synthesis or experimental assay was performed; generated compounds are prioritised hypotheses, not validated inhibitors.

## Headline result

Under the pre-registered candidate rule (valid, novel InChIKey, applicability-domain inside, calibrated P(active) >= 0.5, predicted pIC50 >= 6, no PAINS/Brenk alert, SA <= 4.5, QED >= 0.5 and Lipinski violations <= 1), from 10,000 generated SMILES per ablation and seed:

| Mode | Validity (mean, 3 seeds) | Unique novel (mean) | Passing rule (total) |
|---|---:|---:|---:|
| Pretrain-only | 0.201 | 1,726 | 0 |
| Fine-tuned | 0.438 | 1,783 | 0 |
| Scratch | 0.079 | 631 | 19 (4 + 6 + 9 by seed) |

Transfer learning improved validity but did not produce rule-passing, drug-like candidates; the blockers were low QED / high molecular weight in fine-tuned output and applicability-domain exclusion in pretrain-only output.

## Data and QSAR

- Human SCN9A/Nav1.7, ChEMBL release 37, target CHEMBL4296, UniProt Q15858, IC50 only: 10,554 records -> 9,125 after filters -> 7,729 unique compounds (median pIC50 per standard InChIKey).
- Murcko-scaffold-disjoint split: train 5,409 / validation 1,160 / locked test 1,160, with zero scaffold and InChIKey overlap asserted.
- QSAR locked test (n = 1,160): R2 = 0.613, MAE = 0.467, calibrated AUC = 0.852, MCC = 0.489.
- Generation ablations: MOSES pretrain, SCN9A fine-tune and scratch, seeds 42/43/44.

## Contents

- `notebooks/` - sequential Colab notebooks 00-05; notebook 05 regenerates all manuscript Figures 1-10 and tables from the output files.
- `src/`, `tests/` - pipeline code and tests.
- `data/processed/` - curated dataset, split assignments and seed panel.
- `results/` - manifests, histories, ablation/QSAR tables and generated-molecule triage tables.
- `figures/` - Figures 1-10.
- `supplementary_tables/` - Supplementary Tables S1-S12.
- `PROTOCOL_PREREGISTERED.md`, `SUPPLEMENTARY_INDEX.md`, `EXCLUDED_LARGE_FILES.md`, `MANIFEST.sha256`.
- `LICENSE` (MIT), `DATA_LICENSE.md` (ChEMBL CC BY-SA 3.0; MOSES MIT), `CITATION.cff`, `.zenodo.json`.

Large checkpoints, the QSAR pickle and MOSES raw corpora are excluded from the git tree and inventoried with sizes and SHA-256 hashes in `EXCLUDED_LARGE_FILES.md`.

## Citation

Please cite the archived release of this repository (see `CITATION.cff`). Repository: https://github.com/festusoladayoonline-debug/scn9a-score

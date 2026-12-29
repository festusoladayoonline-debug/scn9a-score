# Supplementary index — SCN9A 

Package prepared 28 Dec 2026 from  build `2026-12-29` and run
outputs fetched that day from Google Drive folder
`1hqek5tu09CsAYW-BdXjIrlfXBSEXnxtv`. Claim gate **not supported** (finetune
0 pass, scratch 19); candidates are hypotheses, not inhibitors; no docking.

| Item | File(s) | Notes |
|---|---|---|
| Protocol | `PROTOCOL_PREREGISTERED.md` | Frozen design, ranking rule, claim gate |
| Code | `src/01_*.py` … `src/08_*.py`, `src/ae_model.py`, `src/features.py`, `src/common.py` | Stages: fetch, curate, split, QSAR, MOSES, train, generate, triage, figures/audit |
| Notebooks | `notebooks/00_*.ipynb` … `notebooks/05_*.ipynb` | Colab drivers; rerun order in README |
| Tests | `tests/test_ae.py`, `tests/test_gates.py` | AE collate/causality/generation + fail-loud gates |
| Curated data | `data/processed/scn9a_curated.csv` | 7,729 unique compounds, median pIC50 |
| Split | `data/processed/scn9a_split.csv` | Train 5,409 / val 1,160 / locked test 1,160, scaffold-disjoint |
| Seed panel | `data/processed/seed_panel.csv` | 50 train-only MaxMin seeds |
| Curation flow | `results/curation_flow.csv`, `figures/fig1_curation_flow.png` | 10,554 → 9,125 → 7,729 |
| QSAR | `results/04_qsar_manifest.json`, `results/qsar_locked_test_predictions.csv`, `results/qsar_calibration_bins.csv`, Figs. 2–4 | Locked test R² 0.613, AUC 0.852 |
| Ablation summary | `results/ablation_comparison.csv`, Fig. 5 | 9 rows (3 modes × 3 seeds); finetune 0 pass, scratch 19 |
| Training | `results/history_*.csv` (9), `results/06_train_*_manifest.json` (9), Fig. 6 | Exact-match field corrected /256 — see README + `results/exact_match_correction.csv` |
| Generation/triage | `results/generated_<mode>_seed<42-44>.smi`, `*_all_scored.csv`, `*_candidates_ranked.csv`, `*_candidates_final50.csv`, `*_provenance.csv`; `results/07_generate_*_manifest.json`, `results/07_triage_*_manifest.json` | 10,000 per mode/seed; pretrain/finetune final-50 header-only (0 pass) |
| Pooled/near-miss | `results/scratch_pass_pooled19.csv`, `results/finetune_near_miss_all_but_qed.csv`, `results/finetune_near_miss_diverse12.csv`, `results/pretrain_top_diverse12.csv`, Figs. 7–9 | Inspection sets; not validated inhibitors |
| Property distributions | `figures/fig10_denovo_property_distributions.png` | De novo vs reference properties |
| Vocab | `results/vocab.json` | Shared MOSES+SCN9A-train vocab (40 tokens) |
| Manifests/logs | `results/*_manifest.json` (33), `results/logs/` | Versions, seeds, SHA-256, stage logs |
| Excluded large files | `EXCLUDED_LARGE_FILES.md` | `.pt` checkpoints, `qsar_models.pkl`, MOSES SMILES, raw/feature files: sizes + SHA-256, Zenodo/Release-asset option |
| Integrity | `MANIFEST.sha256` | Every package file except itself |
| Licences/citation | `LICENSE`, `DATA_LICENSE.md`, `CITATION.cff`, `.zenodo.json` | MIT code; ChEMBL CC BY-SA 3.0; MOSES MIT; coauthors `` |

Supplementary Tables S1-S12 are in `supplementary_tables/`; Figures 1-10 in `figures/`; notebooks 00-05 in `notebooks/`.

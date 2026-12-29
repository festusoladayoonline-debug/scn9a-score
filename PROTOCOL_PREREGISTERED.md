# Pre-registered protocol (freeze before GPU run; log any deviation)

- Target: human SCN9A/Nav1.7, ChEMBL release 37, CHEMBL4296, UniProt Q15858, IC50 only.
  Filters: relation '=', nM, no data-validity comment, not potential_duplicate,
  pChEMBL present and consistent with standard_value (±0.11 log). Standardise:
  Cleanup → FragmentParent → Uncharger (dedup by standard InChIKey). Aggregate:
  median pIC50 per InChIKey (n, IQR reported; IQR>1 flagged, retained).
- One curated set feeds generator and QSAR (no 270-compound gap).
- Split: Murcko-scaffold-disjoint 70/15/15 train/val/locked-test, seed 20261227,
  zero scaffold/InChIKey overlap asserted. Seed panel: 50 train-only actives
  pIC50≥7, MW 200–600, MaxMin ECFP4 diversity from most potent, IDs documented.
- QSAR primary (pre-registered): ExtraTrees(150), ECFP4(2048)+12 descriptors,
  scaffold GroupKFold(5) CV on train; isotonic calibration on val; locked test
  once. Ridge = CV sensitivity only. Active = pIC50≥6. AD = mean Tanimoto
  to 5 nearest train neighbours; threshold = 5th pct of train leave-self-out.
  y-randomisation (2 scaffold folds, labelled), bootstrap 95% CIs on test R²/AUC.
- Pretraining: MOSES train (Polykovskiy et al. 2020), canonical dedup,
  exact-InChIKey decontamination vs all SCN9A splits, ≤120 tokens, seeded
  shuffle, 5,000 val. Shared vocab from MOSES-ready + SCN9A train only.
- AE: BiLSTM encoder / LSTM decoder, emb128 hid256 latent128, dropout 0.1,
  latent noise 0.1, AdamW lr1e-3 cosine, AMP, early stop on val
  teacher-forced loss, best checkpoint kept. Ablations × seeds 42/43/44:
  pretrain-only, finetuned, scratch. Epochs: pretrain 25, finetune/scratch 60
  (early stopping may end sooner; history CSV is the record).
- Generation per checkpoint: 10,000; 50% seed interpolation / 50% prior;
  temperatures 0.8/1.0/1.2 cycled. Raw outputs retained.
- Ranking rule (frozen): valid + novel InChIKey + AD-inside + calibrated
  P(active)≥0.5 + predicted pIC50≥6 + no PAINS/Brenk + SA≤4.5 + QED≥0.5 +
  Lipinski violations≤1 → MaxMin diversity to ≤50.
- Claim gate: transfer-learning benefit claimed only if finetuned beats both
  scratch and pretrain-only on novelty/diversity at comparable validity
  across 3 seeds; otherwise report not supported. No docking, no assay:
  candidates are prioritised hypotheses. Remaining honest limitations:
  assay heterogeneity in ChEMBL, no prospective validation, AE model class.

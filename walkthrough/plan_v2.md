# Plan V2 - Domain-Aligned Multi-Task Recovery

## Problem Summary
Pseudo-labeling from KOP to KOA is currently noisy due to domain mismatch. The teacher performs well on KOP, but its pseudo-labels on KOA are unreliable when image style, crop region, and contrast differ.

## Decision
Use Option 2 with one critical correction:
1. Standardize KOP and KOA image appearance before teacher training and pseudo-labeling.
2. Keep multi-task learning, but add explicit imbalance protection and stronger KOP loss behavior.
3. Pivot to single-task KOA uncertainty modeling only if multi-task cannot beat baseline.

## Success Criteria
1. KOP sensitivity > 0.85 on multi-task evaluation.
2. KOA accuracy > 0.68 and QWK > 0.70.
3. If KOA remains <= baseline after full Option 2 run, pivot to Option 1.

## End-to-End Execution Plan

### Phase 1 - Joint-Focused Preprocessing
Goal: make KOP and KOA visually comparable.

Actions:
1. Run joint localizer preprocessing for both datasets.
2. Save outputs under `data/preprocessed/KOP_binary` and `data/preprocessed/KOA_kaggle`.
3. Keep original raw data unchanged.

Command:
```bash
python src/preprocessing.py --target_size 512
```

Validation:
1. Confirm image counts in preprocessed directories match raw counts.
2. Confirm representative samples show centered knee joint and consistent contrast.

### Phase 2 - Retrain Teacher on Preprocessed KOP
Goal: train the binary teacher on the same visual distribution used later.

Command:
```bash
python src/train_teacher.py --use_preprocessed --batch_size 8
```

Expected outcome:
1. Teacher validation accuracy near or above historical performance.
2. Better transfer behavior when labeling KOA.

### Phase 3 - Regenerate Pseudo-Labels from Preprocessed KOA
Goal: produce cleaner pseudo-labels with confidence diagnostics.

Command:
```bash
python src/pseudo_label.py --use_preprocessed --threshold 0.85 --split all
```

Validation:
1. Review confidence bucket distribution in script output.
2. If high-confidence share is poor, increase threshold (0.90 or 0.92).

### Phase 4 - Manual Pseudo-Label Inspection
Goal: visually verify pseudo-label realism.

Command:
```bash
python src/inspect_pseudo_labels.py --num_samples 20
```

Validation:
1. Verify high-confidence positives/negatives are visually plausible.
2. If many obvious errors appear, raise threshold and regenerate labels.

### Phase 5 - Multi-Task Retraining with Imbalance Protection
Goal: prevent KOP class collapse and protect KOA learning.

Command:
```bash
python src/train_multitask.py --use_preprocessed --batch_size 8 --kop_loss_type focal --kop_loss_mode confidence_weighted_ce --use_weighted_sampler
```

Key protections:
1. WeightedRandomSampler for pseudo-KOP imbalance.
2. Pseudo-label confidence weighting.
3. Focal loss option for KOP head.

### Phase 6 - Evaluate Against Baseline
Goal: check if multi-task now provides net value.

Commands:
```bash
python src/ensemble_koa.py --use_preprocessed
python src/gradcam.py --split test
```

Decision rule:
1. If KOA exceeds baseline and KOP sensitivity recovers, keep Option 2.
2. If KOA does not improve, pivot to Option 1.

## Pivot Plan (Option 1)
If Option 2 fails, stop pseudo-labeling and shift to single-task KOA with uncertainty estimation.

Minimum pivot scope:
1. MC Dropout inference for predictive uncertainty.
2. Uncertainty-calibrated reporting (confidence + entropy-based uncertainty).
3. Keep best KOA backbone and compare uncertainty-aware versus vanilla inference.

## 10-Day Schedule
1. Day 1-2: preprocessing implementation + preprocessing run.
2. Day 3: teacher retraining.
3. Day 4: pseudo-label generation and inspection.
4. Day 5-6: multi-task retraining with focal + sampler.
5. Day 7: evaluation and baseline comparison.
6. Day 8-10: pivot implementation only if success criteria are not met.

## Reproducibility Checklist
1. Keep all hyperparameters in `src/config.py`.
2. Save checkpoints and logs for each phase.
3. Record threshold changes used for pseudo-labeling.
4. Keep raw and preprocessed datasets in separate directories.

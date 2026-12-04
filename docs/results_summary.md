# Experimental Results Summary (Actual Run vs Paper Reference)

> **Disclaimer:** All numbers in the *Actual* columns come directly from executing the Phase 1–4 pipeline on this workspace's dataset splits (`results.json`). Paper values are shown strictly for comparison.

## 1. Model Comparison (Test Set, n = 1,449)

| Model | Seeds | Actual Accuracy | Actual Macro-F1 | Actual ECE (Single / Ens->Temp) | Paper Reference (Acc / F1) |
|---|---:|---|---|---|---|
| ResNet50 (12ep, 3e-4) | 1 | 0.9351 | 0.9089 | 0.0981 / 0.0981 → 0.0160 | 0.932 / 0.854 |
| EfficientNet-B2 (12ep, 3e-4) | 1 | 0.9144 | 0.8866 | 0.1592 / 0.1592 → 0.0191 | 0.929 / 0.862 |
| ConvNeXt-Tiny Plain (12ep, 3e-4) | 3 | 0.9614 ± 0.0063 | 0.9500 ± 0.0076 | 0.0922 / 0.0999 → 0.0146 | 0.936±0.015 / 0.866±0.037 |
| ConvNeXt-Tiny Recipe (15ep, 2e-4) | 3 | 0.9526 ± 0.0076 | 0.9361 ± 0.0125 | 0.0728 / 0.0819 → 0.0149 | 0.958±0.003 / 0.912±0.006 |

## 2. Matched-Schedule Ablation (ConvNeXt-Tiny, 15 epochs, LR 2e-4, Seeds 0,1,2) & Schedule Effect

| Variant | Schedule | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Seed-Avg ECE (Before → After T) |
|---|---|---|---|---|
| ConvNeXt-Tiny Plain (12ep, 3e-4) | 12 ep, 3e-4 | 0.9614 ± 0.0063 | 0.9500 ± 0.0076 | 0.0999 → 0.0146 (T=0.586) |
| Plain (15ep, 2e-4) | 15 ep, 2e-4 | 0.9591 ± 0.0069 | 0.9440 ± 0.0100 | 0.1039 → 0.0158 (T=0.556) |
| +EMA Only (15ep, 2e-4) | 15 ep, 2e-4 | 0.9597 ± 0.0090 | 0.9470 ± 0.0156 | 0.0956 → 0.0178 (T=0.559) |
| +CutMix Only (15ep, 2e-4) | 15 ep, 2e-4 | 0.9563 ± 0.0046 | 0.9428 ± 0.0079 | 0.0970 → 0.0154 (T=0.584) |
| +StochDepth Only (15ep, 2e-4) | 15 ep, 2e-4 | 0.9561 ± 0.0028 | 0.9449 ± 0.0058 | 0.1043 → 0.0065 (T=0.578) |
| ConvNeXt-Tiny Recipe (15ep, 2e-4) | 15 ep, 2e-4 | 0.9526 ± 0.0076 | 0.9361 ± 0.0125 | 0.0819 → 0.0149 (T=0.595) |

## 3. Leak-Stratified Test Accuracy

| Model | Low (<0.85) | Mid (0.85–0.90) | High (>=0.90) |
|---|---|---|---|
| ResNet50 (12ep, 3e-4) | 0.9576 (n=165) | 0.9216 (n=663) | 0.9436 (n=621) |
| EfficientNet-B2 (12ep, 3e-4) | 0.9455 (n=165) | 0.8914 (n=663) | 0.9308 (n=621) |
| ConvNeXt-Tiny Plain (12ep, 3e-4) | 0.9818 (n=165) | 0.9472 (n=663) | 0.9710 (n=621) |
| ConvNeXt-Tiny Recipe (15ep, 2e-4) | 0.9778 (n=165) | 0.9372 (n=663) | 0.9624 (n=621) |

## 4. Per-Class Test Metrics (ConvNeXt-Tiny Recipe, Seed-Averaged)

| Class | Support | Precision | Recall | F1 | OvR ROC AUC | Note |
|---|---:|---:|---:|---:|---:|---|
| Calculus* | 57 | 0.9434 | 0.8772 | 0.9091 | 0.9803 | Low test support* |
| Caries | 363 | 0.9271 | 0.9807 | 0.9531 | 0.9932 |  |
| Discoloration | 285 | 0.9886 | 0.9088 | 0.9470 | 0.9909 |  |
| Gingivitis | 177 | 0.8894 | 1.0000 | 0.9415 | 0.9993 |  |
| Hypodontia | 169 | 1.0000 | 0.9053 | 0.9503 | 0.9971 |  |
| Ulcer | 398 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |

## 5. Group-Resampled 95% Bootstrap Confidence Intervals (2,000 resamples)

- **ConvNeXt-Tiny Plain (12ep, 3e-4) (Seed-Averaged):** Accuracy `0.9634` (95% CI: `[0.9334, 0.9863]`), Macro-F1 `0.9540` (95% CI: `[0.7732, 0.9771]`)
- **ConvNeXt-Tiny Recipe (15ep, 2e-4) (Seed-Averaged):** Accuracy `0.9614` (95% CI: `[0.9296, 0.9852]`), Macro-F1 `0.9502` (95% CI: `[0.7719, 0.9751]`)

# Climate Risk and Health Prediction Challenge — solution documentation

**Team / user:** leaRneR (Moan Lobago) · **Final result: 1st of 917** (private leaderboard score 0.828017, confirmed after Zindi's code review)
**Submission:** submitted 27 September 2026
**Competition:** https://zindi.world/competitions/climate-risk-health-prediction-challenge

![Climate Risk and Health Prediction Challenge on Zindi](images/climate-hack-challenge.png)

## 1. Overview and objective

For each recorded death in Uganda, predict whether it falls into a climate-sensitive category
(`is_climate_sensitive`). The score is `0.6 × F1(TargetF1) + 0.4 × ROC-AUC(TargetRAUC)`.

The solution has two outputs, each from the model that was best for its part of the metric in
location-grouped validation:

| Column | Model | How it is produced |
|---|---|---|
| `TargetF1` | CatBoost (F1 recipe), 5 location folds, seed 42 | fold-averaged probability, label = probability ≥ **0.5** (the required default threshold, never tuned) |
| `TargetRAUC` | **TabPFN v2, fine-tuned on the provided training data** | raw probability of one model fine-tuned on all training rows, predicting the test set with all training rows as context; not rounded, not rank-transformed |

The test deaths come from villages that are almost never in training, so all validation uses
`GroupKFold(5)` **by location**.

## 2. Files

| File | Purpose |
|---|---|
| `Moan Lobago.ipynb` | **The solution.** Run top to bottom; it writes `submission_tabpfn_finetuned.csv` and prints its fingerprint. |
| `Inspired Experiment.ipynb` | The experiment that informed model selection (CatBoost vs fine-tuned TabPFN for F1, 5 folds × 3 seeds). It writes no submission. |
| `README.md` | This document. |
| `requirements.txt` | The libraries the solution uses, with the versions it ran with. |
| `NOTICE` | Educational-use and Zindi notice (section 10). |

## 3. How to run

1. Kaggle notebook, **GPU T4**, **Internet on** (to install the pinned packages and download the public TabPFN v2 checkpoint).
2. Attach the four competition files (`Train.csv`, `Test.csv`, `climate_features.csv`, `SampleSubmission.csv`) and set `DATA_DIR` in section 1 to their folder.
3. **Run All.** If the first cell's `pip install` changes an already imported library, restart the session once and Run All again.
4. Output: `/kaggle/working/submission_tabpfn_finetuned.csv` (1,030 rows, columns `ID, TargetF1, TargetRAUC`, IDs in sample order) and the printed fingerprint.

**Environment (pinned in the first cell):** Python 3.12, torch 2.10.0+cu128 (Kaggle image), numpy 2.0.2,
pandas 2.3.3, scipy 1.16.3, scikit-learn 1.6.1, catboost 1.2.10, lightgbm 4.6.0, tabpfn 9.0.0.
**Pretrained weights:** `Prior-Labs/TabPFN-v2-clf`, file `tabpfn-v2-classifier.ckpt`, pinned revision
`e06f7a4f38db4fb00d6259da01ed80cca61721de` (downloaded by the notebook).

## 4. Pipeline

```mermaid
flowchart LR
    A["Train.csv + climate_features.csv<br/>(join on ID)"] --> C{Feature views}
    B["Test.csv + climate_features.csv<br/>(join on ID)"] --> C
    C --> D["CatBoost view<br/>33 features"]
    C --> E["Numeric view<br/>35 features"]
    C -.-> F["LightGBM / ExtraTrees / spline views<br/>development baseline only"]
    D --> G["CatBoost F1 recipe<br/>5 location folds, seed 42"]
    G --> H["Mean fold probability<br/>label = prob &ge; 0.5"]
    H --> T1(["TargetF1"])
    E --> I["TabPFN v2 fine-tuning<br/>loss rows from held-out locations"]
    I -.-> J["5 location folds<br/>development AUC only"]
    I --> K["One model on all training rows<br/>8 estimators, raw probability"]
    K --> T2(["TargetRAUC"])
    T1 --> S[["submission_tabpfn_finetuned.csv"]]
    T2 --> S
```

Dashed arrows are development checks only; they do not feed the submission.

**Features** (all built from the provided files only):
- *CatBoost view (33):* zone, gender, age, the 30-day climate aggregates and `avg_temperature`; death year, month,
  day of year, week of year; age group (infant, child, adolescent, adult, older); an extreme-age flag; age × each
  30-day climate feature; a female flag and female × 30-day mean temperature. `location`, `ID` and the raw date are dropped.
- *TabPFN view (35, numeric):* all provided climate/demographic columns except `ID`, `location`, the raw date and the
  target; year, month, day of year, its sine and cosine; log, square root and square of age; female flag, age × female;
  zone and gender coded as numbers (latitude and longitude kept, see below).

**CatBoost F1 model:** `Logloss`, 400 iterations, depth 5, learning rate 0.04, L2 5.0, `eval_metric='F1'`, seed 42,
fixed thread count (4). Test probabilities are the mean of the 5 fold models.

**TabPFN fine-tuning recipe** (fixed in advance from the experiments in section 6; no automated search):
learning rate 1e-5 (constant), weight decay 0.01, gradient clipping 1.0, **4 epochs**, 1,024-row context + query
chunks with 25 % query rows, 2 estimators during the gradient steps and **8 for prediction**, softmax temperature 0.9,
no inner validation split and no early stopping. Within each chunk, the rows that carry the loss come from
**locations absent from that chunk's context** (identified by latitude/longitude), mirroring the unseen test villages.
The loss is the library's mean cross-entropy, written with a deterministic CUDA kernel.

**Reproducibility:** every random source is seeded (`SEED = 42`, per-fold seeds `42 + fold`),
`torch.use_deterministic_algorithms(True)`, cuDNN deterministic, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
`memory_saving_mode=False` (the automatic mode depends on free GPU memory), fixed CPU thread counts, and a
new checkpoint directory per run so nothing is resumed from an earlier run. The notebook prints a SHA-256
fingerprint of the submission so two runs can be compared exactly.

## 5. Run time and hardware

Kaggle, 1 × NVIDIA Tesla T4 (16 GB), Internet on. Complete run (package install, data processing, all models and
inference): **under 5 minutes** on one Kaggle Tesla T4 (verification run of 23 November 2026). TabPFN fine-tuning is
the longest step (6 fine-tuning runs of 4 epochs each, plus prediction with 8 estimators).

## 6. Experiments behind the choices (location-grouped validation)

**TabPFN for `TargetRAUC`** (pooled out-of-fold AUC on the same features and location folds):

| Setting | Pooled OOF AUC |
|---|---|
| Pretrained v2, no fine-tuning, 2 prediction estimators | 0.8277 |
| Pretrained v2, 8 prediction estimators | 0.8284 |
| Earlier recipe: 256-row chunks, inner-split early stopping | 0.8267–0.8271 (below the pretrained start) |
| Higher learning rates 3e-5 / 1e-4 | ≈0.823 / ≈0.818 |
| Head-only, last-2-blocks, random preprocessing, 2,048-row chunks | at most +0.0003, then declining |
| **Final recipe** (loss rows from held-out locations, 1,024-row chunks, 4 epochs, 8 estimators) | **0.8288** (seed 42); +0.0004 to +0.0007 over the pretrained start for each of 3 seeds |
| Same recipe without the location-held-out loss rows | 0.8278 |
| Test predictions from one model with all rows as context, vs averaging fold models | +0.0007 (better in 4 of 5 folds) |

The re-run documented in `Moan Lobago.ipynb` printed a fine-tuned TabPFN development AUC of **0.828760**.
The tree/spline baseline printed 0.830536, but that number is optimistic: its tree models used the outer fold's
labels for early stopping, whereas the TabPFN number does not.

**CatBoost kept for `TargetF1`** (`Inspired Experiment.ipynb`, pooled outer-fold F1 at 0.5, 5 folds × seeds 42/314/2026):

| Model | F1 | Precision | Recall |
|---|---|---|---|
| CatBoost, original recipe (tree count chosen on the outer fold; development reference) | 0.8230 | 0.7972 | 0.8505 |
| CatBoost, tree count chosen on an inner split, seed 42 / mean of 3 seeds | 0.8056 / 0.8096 | 0.789 / 0.788 | 0.823 / 0.832 |
| TabPFN fine-tuned for F1, 30-epoch budget, seed 42 / 3 seeds | 0.8112 / 0.8114 | 0.798 / 0.799 | 0.825 / 0.824 |
| TabPFN fine-tuned for F1, 60-epoch budget, seed 42 / 3 seeds | 0.8111 / 0.8101 | 0.801 / 0.798 | 0.821 / 0.822 |

Longer training gave no gain (−0.0004 to 0.0000 per seed). Fine-tuned TabPFN was ahead of inner-selected CatBoost on
all three seeds (+0.0015 to +0.0055) but behind it on four of the five folds (three-seed means; fold differences
−0.015 to +0.022, positive only in fold 1), so the
F1 evidence was too weak and inconsistent to replace the CatBoost labels. TabPFN was used only for the ranking column.
This experiment was run on 24 September 2026, before the submission of 27 September.

**Which notebook supports which claim:** `Inspired Experiment.ipynb` contains the full F1 comparison above, with
its outputs. It trains no AUC model. The `TargetRAUC` table above summarises separate local location-fold runs that
fixed the fine-tuning recipe (the same table is in the first cell of `Moan Lobago.ipynb`). The final recipe's own
development AUC is printed by `Moan Lobago.ipynb` itself (0.828760, section 5).

## 7. Compliance

- **Threshold:** `TargetF1` uses the default 0.5 on the model probability; no threshold was tuned. `TargetRAUC` is the
  raw probability (written with full precision), not rounded or rank-transformed.
- **External data:** none. Only the four files provided by the competition are used.
- **Pretrained model:** TabPFN v2 (Prior Labs), openly available on Hugging Face
  (https://huggingface.co/Prior-Labs/TabPFN-v2-clf, pinned revision above) and **fine-tuned on the provided training
  data**. Package code Apache 2.0; weights under the Prior Labs License, whose text the notebook saves next to the
  fine-tuned weights. Built with PriorLabs-TabPFN.
- **Open-source tools only;** no AutoML; no hand labelling; test data used for inference only.

## 8. Reproduction check

The notebook was re-run from scratch on Kaggle (Tesla T4) on 23 November 2026. Its output
`submission_tabpfn_finetuned.csv` is **identical** to the submitted file (27 September 2026):

| Check | Result |
|---|---|
| Rows and ID order | 1,030 = 1,030, same order |
| `TargetF1` | identical in all 1,030 rows |
| `TargetRAUC` | identical in all 1,030 rows (largest absolute difference 0.0) |
| SHA-256 fingerprint of the two CSV files read with pandas | `d9e7e857bf9ca9f6` and `d9e7e857bf9ca9f6` |

Note on the printed fingerprint: section 6 hashes the submission **in memory**, where `TargetRAUC` is still float32 as
returned by TabPFN; it prints `9172088ddbe5cda9`. The same values read back from the CSV are float64, which hash to
`d9e7e857bf9ca9f6`. Compare files with the same method:

```python
import hashlib, pandas as pd
fp = lambda f: hashlib.sha256(pd.util.hash_pandas_object(f, index=False).to_numpy().tobytes()).hexdigest()[:16]
print(fp(pd.read_csv("submission_tabpfn_finetuned.csv")))   # d9e7e857bf9ca9f6
```

## 9. Notes

- The first markdown cell of `Moan Lobago.ipynb` mentions a "section 7" (F1 blends); it is not part of this
  submission. The submitted file is the one written in section 6.

## 10. Licence and use

Shared for educational use, with thanks to Zindi; see [NOTICE](NOTICE). The challenge data is not included
(download it from Zindi), and the TabPFN v2 weights remain under the Prior Labs License.

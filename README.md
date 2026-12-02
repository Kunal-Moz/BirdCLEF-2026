# BirdCLEF-2026
Kaggle Project. A machine learning frameworks capable of identifying understudied species within continuous audio data from Brazil's Pantanal wetlands.

## Acknowledgements
This is a Kaggle competition project - https://www.kaggle.com/competitions/birdclef-2026/overview

All data is sourced and provided by Kaggle.

Citations : www.kaggle.com/competitions/birdclef-2026/overview/citation

---

## Task
- Multi-label classification of **234 species** (birds, amphibians, insects, mammals, reptiles) in 1-minute soundscapes, predicted per **5-second window**.
- Metric: **macro ROC-AUC** over species, skipping species with no positive in the test labels.
- Code competition: the submission is a Kaggle notebook that runs on **CPU, without internet**, on hidden test soundscapes (~600 files).

## Data used
| Source | Size after prep | Labels | Role |
|---|---|---|---|
| `train_audio` (Xeno-Canto + iNaturalist clips) | 35,549 recordings → 119,333 windows (≤5 consecutive 5 s windows per recording) | weak: one primary label (+ secondary labels) per recording | training |
| `train_soundscapes` (labeled subset) | 1,478 labeled 5 s windows | strong: expert per-window multi-label | 1,182 train / 296 validation |

- Scored species are read from `sample_submission.csv`, not `train.csv`.
- Soundscapes are split **by file** (`GroupShuffleSplit`, 20 % val, seed 42) so no recording appears in both train and val.
- Validation uses **soundscape windows only**, because they match the test distribution.

## Pipeline
```
soundscape_preprocess.ipynb      (Colab, CPU, once)   audio → log-mel cache → single .tar on Drive
        ↓
train_*.ipynb                    (Colab, GPU)         unpack cache → train → best checkpoint + history + per-species metrics
        ↓
class_distribution.ipynb         (Colab, CPU)         training data per species vs. per-species AUC
compare_runs.ipynb               (Colab, CPU)         all runs side by side
        ↓
export_for_kaggle.ipynb          (Colab, CPU)         checkpoint + architecture config + val split → folder for a Kaggle dataset
        ↓
inference_kaggle.ipynb           (Kaggle, CPU, offline) self-check on validation → predict test → submission.csv
```

## Notebooks
| Notebook | Runs on | What it does | Writes |
|---|---|---|---|
| `soundscape_preprocess.ipynb` | Colab CPU | Builds window tables, soundscape split, log-mel cache; packs cache into one tar | `prep/meta_windows.csv`, `prep/ss_split.csv`, `mel_cache/<tag>.tar` |
| `train_efficientnet_b0.ipynb` | Colab GPU | Baseline: ImageNet EfficientNet-B0 (timm), no augmentation | `checkpoints/best_effnet_b0.pt`, `history_effnet_b0.csv` |
| `train_efficientnet_b0_aug.ipynb` | Colab GPU | Same + SpecAugment + Mixup | `best_effnet_b0_aug.pt`, `history_…` |
| `train_birdset_b1.ipynb` | Colab GPU | BirdSet EfficientNet-B1 (HuggingFace), same pipeline; runs differ by config (`model_tag`) | `best_<tag>.pt`, `history_<tag>.csv`, `per_species_<tag>.csv` |
| `class_distribution.ipynb` | Colab CPU | Recordings / windows / soundscape counts per species and per taxonomic class; joins per-species AUC | `prep/class_distribution.csv` |
| `compare_runs.ipynb` | Colab CPU | Auto-discovers runs; summary table incl. config differences, curves, per-species comparison | `checkpoints/runs_summary.csv` |
| `export_for_kaggle.ipynb` | Colab CPU | Packages a checkpoint for offline use and tests the offline rebuild | `kaggle_export/<tag>/` |
| `inference_kaggle.ipynb` | Kaggle CPU | Offline inference, validation self-check, `submission.csv` | `/kaggle/working/submission.csv` |

## Preprocessing
| Setting | Value |
|---|---|
| Sample rate | 32 kHz |
| Window | 5 s |
| STFT | `n_fft` 2048, `hop_length` 512 |
| Mel | 128 bins, 20 Hz – 16 kHz |
| Scaling | `power_to_db(ref=max)`, then per-window z-score |
| Storage | float16 `.npy` per window → one tar (`mel_cache/m128_h512_f16000_s5_w5.tar`) |

The cache tag encodes the mel parameters and `windows_per_clip`, so changing any of them creates a new cache instead of silently mixing old and new spectrograms.

## Training setup (shared by all runs)
- Training data: clip windows + training soundscape windows, shuffled; validation: held-out soundscape windows, never augmented.
- Loss `BCEWithLogitsLoss`; AdamW (weight decay 1e-2); cosine LR decay over 10 epochs; batch 32; mixed precision.
- The checkpoint with the best validation macro AUC is kept (`best_<tag>.pt`, includes the full config).
- Augmentation (from the `_aug` run on): SpecAugment (frequency mask ≤ 24 bins, time mask ≤ 60 frames, per sample) and Mixup on 50 % of batches (Beta(0.5, 0.5); labels combined with `max`).
- Metrics cell (B1 notebook): reloads the best checkpoint and reports per-species AUC/AP, TPR/FPR, precision/recall/F1 at a threshold, pooled and per-species confusion counts, ROC curves.

## Experiments and results
Validation = 296 soundscape windows (42 species present). Epoch-to-epoch noise is about ±0.02–0.03 AUC, so best-epoch, average and last-3 are all reported.

| `model_tag` | Change vs. previous | Best AUC (epoch) | Mean AUC, ep 3–10 | Last-3 mean | mAP |
|---|---|---|---|---|---|
| `effnet_b0` | Baseline: ImageNet B0, no augmentation | 0.836 (5) | 0.805 | 0.799 | – |
| `effnet_b0_aug` | + SpecAugment + Mixup | 0.868 (9) | 0.823 | 0.858 | – |
| `birdset_b1_aug` | Backbone → BirdSet B1, lr 1e-3 | 0.855 (4) | 0.845 | 0.845 | – |
| `birdset_b1_aug_bn` | BatchNorm momentum fix (0.99 → 0.01) | 0.856 (8) | 0.841 | 0.848 | 0.586 |
| **`birdset_b1_lr3e-4`** | **Learning rate 1e-3 → 3e-4** | **0.884 (5)** | **0.872** | **0.869** | **0.617** |

<!-- Notes per run:
- **Baseline:** train loss fell to ~0.002 while val loss rose from epoch 1 → overfitting/memorisation.
- **Augmentation:** val loss now falls (0.078 → 0.067); AUC still rising at epoch 10.
- **BirdSet B1, lr 1e-3:** stronger first epoch (pretrained bird features), but no gain at the end; val loss erratic.
- **BatchNorm fix:** val loss became smooth, AUC level unchanged → the erratic loss was an evaluation artefact, not the reason B1 didn't win.
- **lr 3e-4:** keeps the pretrained features; above 0.86 in every epoch from epoch 3. Best model so far. -->

Best model at threshold 0.5 (diagnostics only — the metric is threshold-free): micro precision 0.79, recall 0.49, micro F1 0.60. The ten worst species all have zero true positives; most are insects (`47158sonXX` sonotypes) or iNaturalist-ID non-birds with 12–24 validation positives, i.e. present throughout whole recordings.

## Kaggle submission
1. `export_for_kaggle.ipynb` → `kaggle_export/birdset_b1_lr3e-4/` (`best_birdset_b1_lr3e-4.pt`, `config.json`, `ss_split.csv`), uploaded as Kaggle dataset `birdclef-2026-models`.
2. `inference_kaggle.ipynb` on Kaggle (competition data + model dataset attached, Internet off, CPU). All audio settings are read from the checkpoint; weights load strictly.
3. Self-check on the validation soundscapes: **0.8846 vs. checkpoint 0.8842** → inference reproduces training. Speed ≈ 2.5 s per file → ~25 min for 600 test files.
4. Save Version → Submit to Competition.

| Model | Local best AUC | Kaggle score |
|---|---|---|
| `birdset_b1_lr3e-4` | 0.884 | **0.84335** |

The gap to the local score is expected: the best epoch of 10 is an optimistic pick on a small validation set, validation covers only 42 species, and the test recordings are from other dates and partly other sites.

<!-- ## Lessons learned
- **Google Drive + many small files is unreliable.** Uploads from Colab can stop silently, and parallel reads fail with `Errno 5`. Fix: write the cache to local disk, pack it into one tar, `drive.flush_and_unmount()`, and unpack to local disk in each training session.
- **iNaturalist recordings have `rating = 0` by design.** A rating filter silently drops all iNat data.
- **Soundscape labels contain species absent from `train_audio`** — the soundscapes must be part of training.
- **HuggingFace EfficientNet passes TensorFlow-style BatchNorm momentum (0.99) straight to PyTorch,** where it means "use only the latest batch". Override with `batch_norm_momentum=0.01`. Check train/eval-sensitive settings whenever switching libraries.
- **Pretrained domain weights need a lower learning rate** (3e-4 instead of 1e-3), otherwise training overwrites what pretraining learned.
- **Local validation is a ranking tool, not a leaderboard prediction:** 42 of 234 species, ±0.02–0.03 noise, best-epoch selection bias.
- Colab: preprocessing needs no GPU; end training notebooks with `drive.flush_and_unmount()` + `runtime.unassign()` to save compute. -->

## Drive layout
```
MyDrive/Kaggle/birdclef-2026/
├── train_audio/, train_soundscapes/, *.csv     competition data
├── prep/            meta_windows.csv, ss_split.csv, class_distribution.csv
├── mel_cache/       m128_h512_f16000_s5_w5.tar
├── checkpoints/     best_<tag>.pt, history_<tag>.csv, per_species_<tag>.csv, runs_summary.csv
└── kaggle_export/   <tag>/ (checkpoint, config.json, ss_split.csv)
```

<!-- ## Next steps
1. **Post-processing** in the inference notebook: temporal smoothing across neighbouring windows and blending with the file-level maximum; tune on the validation self-check. No retraining.
2. **Ensemble** B0-aug + B1 (average probabilities); check the runtime limit.
3. **Soundscape fine-tuning stage:** continue training on labeled soundscapes to target the domain gap and soundscape-only species.
4. **Pseudo-labels** on unlabeled `train_soundscapes` (Noisy Student).
5. **Perch distillation** (key idea of the 1st-place solution). -->

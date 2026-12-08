# Dementia Detection from Facial Micro-Expressions

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-red.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TimeSformer](https://img.shields.io/badge/model-TimeSformer-orange.svg)](https://huggingface.co/facebook/timesformer-base-finetuned-k400)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A video ML pipeline that classifies short facial-clip sequences as **dementia** vs. **normotypical**, built on top of a fine-tuned **TimeSformer** video transformer. The project covers the full path from raw YouTube video collection to model evaluation: face-visibility segmentation, facial-action-unit-driven micro-expression clip extraction, person-disjoint dataset splitting, and TimeSformer fine-tuning/evaluation (including k-fold cross-validation).

> Academic research project (P2M) by **Montassar Ezzine**.

## Contents

- [Pipeline overview](#pipeline-overview)
- [Repository structure](#repository-structure)
- [Data & privacy note](#data--privacy-note)
- [Setup](#setup)
- [Pipeline walkthrough](#pipeline-walkthrough)
- [Model & training](#model--training)
- [Results](#results)
- [Known limitations](#known-limitations)
- [License](#license)

## Pipeline overview

```
YouTube manifest (CSV)
        │  glasses_cleaning.py
        ▼
filtered manifest
        │  download_videos.py
        ▼
downloaded_videos/{dementia,normotypical}/*.mp4
        │  timeTrack.py / batch_process.py   (face-visibility segmentation)
        ▼
segments_visage.xlsx
        │  openface_batch_extract.py   (optional: per-video Action Unit CSVs)
        ▼
openface_csv/*.csv
        │  preprocess_segments_sliding_window.py
        │  (two-pass: localize micro-expression spikes, then extract
        │   class-balanced, 224x224, 10-frame clips)
        ▼
seperated_dataset/{D,N}/<video_id>/.../frame_0001..0010.png
        │  assign_person_ids.py   (optional: subject-disjoint splits)
        ▼
        ├─ Timesformer/dataset_builder.py   → splits/{train,val,test}.json
        └─ Timesformer/kfold_person_split.py → splits_kfold/fold_XX/{train,val,test}.json
                        │
                        ▼
        Timesformer/train.py  (fine-tune TimeSformer)
                        │
                        ▼
        Timesformer/evaluate.py  (metrics, confusion matrix, ROC)
```

`Timesformer/train_final.py` and `Timesformer/run_kfold.py` are orchestration wrappers around `train.py` + `evaluate.py` for, respectively, a single final-fit run and a full k-fold sweep (see [Model & training](#model--training)).

## Repository structure

```
.
├── glasses_cleaning.py              # Step 0: keep only "no glasses" rows in the raw manifest
├── download_videos.py               # Step 1: download YouTube videos via yt-dlp
├── timeTrack.py                     # Step 2: face-visibility segmentation (single video, CLI + importable API)
├── batch_process.py                 # Step 2: batches timeTrack.py over the whole manifest -> segments_visage.xlsx
├── openface_batch_extract.py        # Step 3 (optional): OpenFace FeatureExtraction over all videos
├── preprocess_segments_sliding_window.py  # Step 4: two-pass micro-expression clip extraction (outputs ready-to-train 224x224 clips)
├── assign_person_ids.py             # Step 5 (optional): face-embedding-based person_id assignment (InsightFace)
├── requirements.txt                 # Dependencies for the full preprocessing pipeline
├── Timesformer/
│   ├── dataset_builder.py           # Single stratified 70/20/10 train/val/test split
│   ├── kfold_person_split.py        # Person-stratified k-fold splits
│   ├── dementia_clip_dataset.py     # PyTorch Dataset/DataLoader for clip folders
│   ├── train.py                     # Core TimeSformer fine-tuning loop
│   ├── train_final.py               # Wrapper: merge train+val, fit a final model, evaluate on test
│   ├── run_kfold.py                 # Wrapper: run train.py + evaluate.py once per fold, average metrics
│   ├── summarize_kfold.py           # Aggregate a k-fold run's per-fold results (mean/std, best fold)
│   ├── evaluate.py                  # Standalone evaluation: report, confusion matrix, ROC, per-class metrics
│   └── requirements.txt             # Training/eval-only dependencies
├── models/                          # Auto-downloaded MediaPipe model weights (not versioned)
├── .github/workflows/syntax-check.yml    # CI: byte-compiles every script on Python 3.10-3.12
├── LICENSE                          # MIT
└── docs/
    ├── README.tex                   # Detailed French documentation (full pipeline walkthrough)
    ├── FILES_DESCRIPTION.md         # Per-file reference (Markdown, renders on GitHub)
    ├── FILES_DESCRIPTION.tex        # Same reference, LaTeX source for PDF builds
    └── assets/example_results/      # Example evaluation plots referenced below
```

Several earlier/experimental scripts (`extract_clips_au.py`, `face_crop_resize.py`, `find_no_glasses.py`) were superseded by `preprocess_segments_sliding_window.py`, which now inlines their logic (spike detection + crop + resize) into a single, more robust two-pass extractor. They're kept locally for provenance but excluded from this repo (see `.gitignore`).

## Data & privacy note

This repository ships **code only** — no raw videos, dataset manifests, or extracted clips are included. The original manifest maps specific public YouTube videos to a health-status label (dementia / normotypical) plus demographic attributes (age, gender, race, etc.) for the people appearing in them. Because that data is about identifiable individuals, it is intentionally **not redistributed** here.

To reproduce the pipeline, supply your own manifest CSV with at least these columns:

```
id,label,url,glasses
```

(`glasses_cleaning.py` also expects `glasses`; other optional columns such as `gender`, `age`, `race` are not used by the pipeline itself.) Everything downstream (`downloaded_videos/`, `segments_visage.xlsx`, `openface_csv/`, `seperated_dataset/`, `splits/`) is regenerated locally from that manifest and is git-ignored.

## Setup

- Python 3.10+
- A GPU is strongly recommended for the TimeSformer training/evaluation stages.
- [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace) built locally if you want Action-Unit-ranked clip selection (`--use-openface`); this is optional.

```bash
git clone https://github.com/ezzine-montassar/Dementai_Detection_P2M.git
cd Dementai_Detection_P2M

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Full preprocessing pipeline (scraping, segmentation, clip extraction)
pip install -r requirements.txt

# Training/evaluation only
pip install -r Timesformer/requirements.txt
```

## Pipeline walkthrough

### Step 0 — Filter by glasses (optional)

```bash
python glasses_cleaning.py
```
Reads `youtube_dementia_database.csv` (your raw manifest), keeps rows where `glasses == "no"`, writes `YTDemtalk_filtred.csv`.

### Step 1 — Download videos

```bash
python download_videos.py --csv YTDemtalk_filtred.csv --output downloaded_videos --resume
```
Downloads each URL via `yt-dlp` into `downloaded_videos/<label>/<n>_row<row>.mp4`. Failed downloads are logged to `downloaded_videos/failed_downloads.txt` for retry.

### Step 2 — Face-visibility segmentation

Single video:
```bash
python timeTrack.py --video path/to/video.mp4 --mode detection
```

Whole manifest (writes one workbook with a sheet per class):
```bash
python batch_process.py --csv YTDemtalk_filtred.csv --output segments_visage.xlsx
```

### Step 3 — OpenFace Action Units (optional)

```bash
python openface_batch_extract.py --video-dir downloaded_videos --output-dir openface_csv \
  --openface-bin /path/to/OpenFace/build/bin/FeatureExtraction
```
Used later to rank candidate micro-expression sequences by facial-Action-Unit mirror-asymmetry instead of raw landmark motion.

### Step 4 — Micro-expression clip extraction

```bash
python preprocess_segments_sliding_window.py \
  --excel segments_visage.xlsx \
  --video-dir downloaded_videos \
  --output-dir seperated_dataset \
  --use-openface --openface-dir openface_csv
```
Two-pass pipeline: pass 1 localizes motion "spikes" per segment via MediaPipe Face Landmarker + a MAD-based threshold; pass 2 selects a class-balanced, storage-budgeted, per-video-diversity-capped subset, then extracts 10-frame/stride-3 clips, cropping and resizing to 224x224 inline. Produces `selected_sequences.csv` (manifest, reusable via `--resume-extract`) and `failed_items.csv` (audit log), plus a class-imbalance bias report on stdout.

### Step 5 — Person IDs (optional, recommended before splitting)

```bash
python assign_person_ids.py --csv YTDemtalk_filtred.csv --videos-root downloaded_videos \
  --output YTDemtalk_filtred_with_person.csv
```
Uses InsightFace face embeddings (conservative cosine-similarity threshold + margin check) to merge videos of the same person under one `person_id`, so a subject can't appear in both train and test.

### Step 6 — Build splits

Single 70/20/10 split:
```bash
python Timesformer/dataset_builder.py \
  --root seperated_dataset --persons_csv YTDemtalk_filtred_with_person.csv \
  --out_dir splits --train_ratio 0.70 --val_ratio 0.20 --seed 42
```

Person-stratified k-fold splits:
```bash
python Timesformer/kfold_person_split.py \
  --root seperated_dataset --persons_csv YTDemtalk_filtred_with_person.csv \
  --k 4 --val_ratio 0.2 --out_dir splits_kfold --seed 42
```

## Model & training

| | |
|---|---|
| Architecture | TimeSformer (`facebook/timesformer-base-finetuned-k400`, HuggingFace) |
| Task | Binary classification: normotypical vs. dementia |
| Frames per clip | 8 (uniform sampling for val/test, jittered for train) |
| Image size | 224 x 224 |
| Fine-tuning strategy | Backbone frozen initially, gradual unfreezing of the last N blocks on a validation-loss plateau |

Three entry points, depending on the goal:

- **`Timesformer/train.py`** — the core trainer. Full flag surface: class weights, gradient checkpointing, temporal jitter/frame-drop augmentation, early stopping, TensorBoard logging, gradual unfreeze scheduling.
  ```bash
  python Timesformer/train.py --splits_dir splits --output_dir runs/exp1 \
    --epochs 20 --batch_size 4 --num_frames 8 --lr 1e-4 \
    --use_class_weights --freeze_backbone \
    --unfreeze_last_blocks 4 --unfreeze_strategy plateau \
    --unfreeze_metric val_loss --unfreeze_patience 2
  ```
- **`Timesformer/train_final.py`** — once hyperparameters are settled, merges `train.json` + `val.json` into one split, trains a "final" model on all available data via `train.py`, then evaluates it on the held-out test set via `evaluate.py`.
- **`Timesformer/run_kfold.py`** + **`Timesformer/summarize_kfold.py`** — runs `train.py`/`evaluate.py` once per `fold_XX` produced by `kfold_person_split.py`, then aggregates accuracy/balanced accuracy (mean, std, best fold) across folds. Use this for model selection / honest performance estimates before committing to a final model.

Evaluate any checkpoint standalone:
```bash
python Timesformer/evaluate.py --checkpoint runs/exp1/best_model.pt --splits_dir splits \
  --output_dir runs/exp1/eval --threshold_mode auto --auto_metric balanced_accuracy
```

## Results

Example single-split evaluation (`Timesformer/evaluate.py`, auto threshold on balanced accuracy):

| Metric | Value |
|---|---|
| Accuracy | 91.8% |
| Balanced accuracy | 91.8% |
| Precision / Recall / F1 (dementia) | 0.920 / 0.908 / 0.914 |
| Precision / Recall / F1 (normotypical) | 0.916 / 0.927 / 0.921 |

<p>
  <img src="docs/assets/example_results/confusion_matrix.png" width="45%" alt="Confusion matrix">
  <img src="docs/assets/example_results/roc_curves.png" width="45%" alt="ROC curves">
</p>
<p>
  <img src="docs/assets/example_results/per_class_metrics.png" width="45%" alt="Per-class metrics">
  <img src="docs/assets/example_results/loss_curve.png" width="45%" alt="Training loss curve">
</p>

4-fold person-disjoint cross-validation (`run_kfold.py`) on an earlier split showed substantially higher variance: accuracy 87.7% ± 10.0 pts, balanced accuracy 83.5% ± 14.8 pts across folds (range: 76%-99% accuracy). See [Known limitations](#known-limitations).

## Known limitations

- **Small subject pool / fold variance.** Because splits are person-disjoint and the dataset is small, individual k-fold folds can land on very different accuracy (as low as ~76% balanced accuracy on the hardest fold vs. ~99% on the easiest). Headline single-split numbers should be read alongside the k-fold spread, not in isolation.
- **Weakly-labeled source data.** Labels come from a YouTube-video manifest rather than clinical diagnosis records; label noise is possible.
- **Face-visibility/segmentation dependency.** Downstream clip quality depends on MediaPipe face detection succeeding; videos with poor visibility are under-represented, which the pipeline's built-in bias report (`preprocess_segments_sliding_window.py`) tracks per class.

## License

Released under the [MIT License](LICENSE).

The license covers **the code in this repository only**. It does not extend to the
third-party YouTube videos used as source material, nor to any dataset derived from
them (see [Data & privacy note](#data--privacy-note)).

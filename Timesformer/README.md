# Timesformer — Training & Evaluation

TimeSformer fine-tuning and evaluation for the binary **dementia vs. normotypical** video classification task. See the [repository root README](../README.md) for the full pipeline (data collection, segmentation, clip extraction) that produces this folder's inputs.

## Files

| File | Role |
|---|---|
| `dataset_builder.py` | Builds one stratified train/val/test split (70/20/10 by default) from a folder of extracted clips, grouping by `person_id` so a subject never spans splits. |
| `kfold_person_split.py` | Same person-disjoint grouping, but builds `k` cross-validation folds instead of one split. |
| `dementia_clip_dataset.py` | PyTorch `Dataset`/`DataLoader`: loads clip frame folders per the JSON split manifests, with train-time temporal jitter/frame-drop and spatial augmentation. |
| `train.py` | Core training loop: differential LR (backbone vs. head), optional class weighting, gradual unfreezing, early stopping, TensorBoard logging. |
| `train_final.py` | Wrapper around `train.py` + `evaluate.py`: merges `train.json`+`val.json` to fit a final model on all available data, then evaluates on `test.json`. |
| `run_kfold.py` | Wrapper around `train.py` + `evaluate.py`: runs one train+eval per `fold_XX` under `--splits_root`, prints mean accuracy/balanced accuracy across folds. |
| `summarize_kfold.py` | Standalone aggregator: given a `run_kfold.py` output directory, reports per-fold mean/std and the best fold by a chosen metric. |
| `evaluate.py` | Loads a checkpoint, runs inference on `test.json`, writes confusion matrix / ROC / per-class metric plots and `results_eval.json`. |

`train_final.py` and `run_kfold.py` do not reimplement training — they `subprocess.run` the same `train.py`/`evaluate.py`, so both scripts must be invoked from inside this `Timesformer/` directory.

## Data format expected

```
seperated_dataset/            (or seperated_dataset_224/, output of preprocess_segments_sliding_window.py)
  D/                           <- dementia
    <video_id>/<segment>/<seq>/<clip>/frame_0001.png ... frame_0010.png
  N/                           <- normotypical
    <video_id>/...
```

`dataset_builder.py` / `kfold_person_split.py` discover clips by locating `frame_0001.png` under this tree and map each `video_id` to a `person_id` via an optional CSV (see root README, Step 5).

## 1. Build splits

Single split:
```bash
python dataset_builder.py \
  --root seperated_dataset --persons_csv YTDemtalk_filtred_with_person.csv \
  --out_dir splits --train_ratio 0.70 --val_ratio 0.20 --seed 42
```

K-fold splits:
```bash
python kfold_person_split.py \
  --root seperated_dataset --persons_csv YTDemtalk_filtred_with_person.csv \
  --k 4 --val_ratio 0.2 --out_dir splits_kfold --seed 42
```

Both print per-split/per-fold clip and person counts by class, and warn if the class balance drifts too far from parity.

## 2. Train

```bash
python train.py \
    --splits_dir splits \
    --output_dir runs/exp1 \
    --epochs 20 \
    --batch_size 4 \
    --num_frames 8 \
    --lr 1e-4 \
    --use_class_weights \
    --freeze_backbone --unfreeze_last_blocks 4 \
    --unfreeze_strategy plateau --unfreeze_metric val_loss --unfreeze_patience 2
```

Key arguments (see `--help` for the full list):

| Argument | Default | Description |
|---|---|---|
| `--batch_size` | 4 | Reduce if you hit OOM. |
| `--num_frames` | 8 | Frames sampled per clip. |
| `--lr` | 1e-4 | Head LR (backbone uses a lower differential LR). |
| `--patience` | 7 | Early stopping on val loss. |
| `--freeze_backbone` / `--unfreeze_last_blocks` / `--unfreeze_strategy` | off / 4 / plateau | Gradual unfreezing schedule. |
| `--gradient_checkpointing` | off | Enable if VRAM-constrained. |

Outputs to `--output_dir`: `best_model.pt` (best checkpoint by val loss), `results.json` (final test metrics), `tb_logs/` (TensorBoard), `loss_curve.png`.

```bash
tensorboard --logdir runs/exp1/tb_logs
```

## 3. Evaluate

```bash
python evaluate.py \
    --checkpoint runs/exp1/best_model.pt \
    --splits_dir splits \
    --output_dir runs/exp1/eval \
    --threshold_mode auto --auto_metric balanced_accuracy
```

Writes `confusion_matrix.png`, `roc_curves.png`, `per_class_metrics.png`, and `results_eval.json` to `--output_dir`.

## 4. Final model / k-fold cross-validation

Final model on all data (after hyperparameters are settled):
```bash
python train_final.py --splits_dir splits --output_dir runs/final \
  --epochs 20 --use_class_weights --freeze_backbone --unfreeze_last_blocks 4
```

Full k-fold sweep + aggregate:
```bash
python run_kfold.py --splits_root splits_kfold --runs_root runs_kfold \
  --epochs 20 --use_class_weights --freeze_backbone --unfreeze_last_blocks 4
python summarize_kfold.py --runs_root runs_kfold --metric balanced_accuracy
```

## Troubleshooting

**OOM (Out of Memory)**
```bash
python train.py --batch_size 2 --gradient_checkpointing
```

**Unrecognized clip folders**
`dataset_builder.py`/`kfold_person_split.py` locate clips by the presence of `frame_0001.png`; folders missing that sentinel file are silently skipped.

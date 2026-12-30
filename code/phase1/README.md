# Code for the Frontiers paper (phase 1: 395 videos, 13 dance moves)

This folder contains the PyTorch code, the folds, and the results reported in:

> Carrascosa et al., "Atunda: Building an Afrogenic Dance Movement Dataset for AI-Driven Classification",
> Frontiers in Computer Science (under review).

## 1. Install

Python 3.12 and an NVIDIA GPU are needed for the full runs.

```bash
pip install -r requirements.txt
```

Check that PyTorch can use the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If this prints `False` on a machine with an NVIDIA GPU, `pip` may have installed the CPU-only version of
PyTorch. This can happen on ARM machines such as the NVIDIA DGX Spark. Install the CUDA 13.0 version, which
was used for the paper:

```bash
pip uninstall -y torch
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
```

## 2. Build the training files

The poses are in `data/phase1/` of this repository, as one JSON file per video and pose tracker.
The training code reads them from one file per tracker. Create these files once, in this folder:

```bash
python json_to_npz.py
```

It writes three `.npz` files and a list of the videos to `data/`. Use `--poses` if the JSON files are
somewhere else.

## 3. Run

```bash
python retrain_corrected.py        # Models 1-17 and the classical baselines
python unseen_dancers.py           # Model 9 and Random Forest on unseen dancers
python clip_length_frame_rate.py   # clip length and frame rate on the same videos
python temporal_models.py          # the network of the paper (TCN) compared with LSTM and GRU
```

Run `retrain_corrected.py` first, because the others use its folds and settings. `temporal_models.py` also
uses the results of `unseen_dancers.py`. Add `--test` to any
command for a short check. If a run stops, start it again with the same command and it continues.
The output is written to `k_folds_models/outputs/`.

## Settings used in the paper

- Model 9: MediaPipe world landmarks, joint angles, velocity, acceleration, data augmentation;
  clips of 128 frames with a stride of 32 frames.
- The settings of all 17 models are in `experiment_grid.sample.json`. The paths to the pose files in
  it are replaced by `retrain_corrected.py`.
- All 17 models use the network in `k_folds_models/model1/`.
- 5-fold cross-validation stratified by video (`random_state=0`), training seed 42, at most 100 epochs,
  early stopping with a patience of 10, batch size 1000.

No trained models are included; the commands above train them.

## Files

| File | Content |
|---|---|
| `json_to_npz.py` | Builds the training files from the pose JSON files |
| `results/folds.csv` | Validation fold of every video |
| `results/models_1_to_17.csv` | Scores of the 17 models, also per fold |
| `results/model_9_classification_report.txt` | Precision, recall and F1 score per move |
| `results/classical_baselines.csv` | Scores of the classical baselines |
| `results/unseen_dancers_*.csv` | Scores and predictions for familiar and unseen dancers |
| `results/clip_length_frame_rate_*.csv` | Scores and predictions for each clip length and frame rate |
| `results/temporal_models_*.csv` | Scores and predictions of the TCN, LSTM, and GRU |
| `dancers_by_video.csv` | Coded dancers (D1-D17) in each video, from left to right |
| `frame_rates.csv` | Frame rate of each video (30 or 60 fps) |

GPU training is not fully deterministic, so repeated runs can differ slightly from the reported scores.

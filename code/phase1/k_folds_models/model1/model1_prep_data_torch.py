# model1_prep_data.py  (PyTorch)
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from helpers.helper_functions import get_clips_np_v
from pathlib import Path

DEFAULT_NUM_FRAMES = 128
DEFAULT_BATCH_SIZE = 1000


def oversample_evenly(clips, labels):
    labels_np = np.asarray(labels).reshape(-1).astype(np.int64)
    if labels_np.size == 0:
        return clips, labels
    classes, counts = np.unique(labels_np, return_counts=True)
    target = int(counts.max())
    clip_parts = []
    label_parts = []
    for cls in classes:
        idx = np.flatnonzero(labels_np == cls)
        reps = target // len(idx)
        rem = target % len(idx)
        chosen = np.concatenate([np.tile(idx, reps), idx[:rem]])
        clip_parts.append(clips[chosen])
        label_parts.append(labels_np[chosen])
    balanced_clips = torch.cat(clip_parts, dim=0) if isinstance(clips, torch.Tensor) else np.concatenate(clip_parts, axis=0)
    balanced_labels = np.concatenate(label_parts, axis=0).astype(np.int64)
    return balanced_clips, balanced_labels


class ClipsDataset(Dataset):
    """
    Holds fixed-length clips and int labels.
    X: (N, T, F)  float32
    y: (N,)       int64
    """
    def __init__(self, clips: np.ndarray, labels: np.ndarray):
        assert clips.ndim == 3, f"Expected (N,T,F), got {clips.shape}"
        labels = labels.reshape(-1)  # 1D for CrossEntropyLoss
        if isinstance(clips, np.ndarray):
            self.x = torch.from_numpy(clips).float()
        else:
            self.x = clips.float()

        if isinstance(labels, np.ndarray):
            self.y = torch.from_numpy(labels.astype(np.int64, copy=False))
        else:
            self.y = labels.long()

    def __len__(self):  return self.x.shape[0]
    def __getitem__(self, i):  return self.x[i], self.y[i]

def prep_data(
    training_videos,
    training_labels,
    validation_videos,
    validation_labels,
    num_frames: int = DEFAULT_NUM_FRAMES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    stride: int = 8,
    oversampling: bool = False,
):
    """
    Matches your Keras prep_data but returns PyTorch DataLoaders.
    Keeps: num_frames=32, num_features=29, batch_size=1000
    - Slices videos into fixed-length clips
    - Standardizes features using training set stats
    - Shuffles training set
    """

    # Slice to clips (N,T,F) and aligned labels (N,)
    training_clips,   training_labels   = get_clips_np_v(num_frames, training_videos,   training_labels, stride=stride)
    validation_clips, validation_labels = get_clips_np_v(num_frames, validation_videos, validation_labels, stride=stride)

    training_clips = torch.from_numpy(training_clips).float()      # (N_tr, T, F)
    validation_clips = torch.from_numpy(validation_clips).float()

    # Standardize per-feature using training statistics
    N_tr, T, F = training_clips.shape
    N_va = validation_clips.shape[0]

    tr_flat = training_clips.view(-1, F)       # (N*T, F)
    va_flat = validation_clips.view(-1, F)

    mean = tr_flat.mean(dim=0)                   # (F,)
    std  = tr_flat.std(dim=0, unbiased=False)    # (F,)

    # avoid division by zero
    std[std == 0] = 1.0

    # --- SAVE stats for realtime inference ---
    # stats_dir = Path("k_folds_models")
    # stats_dir.mkdir(parents=True, exist_ok=True)
    # stats_path = stats_dir / "outputs" / "standardization_stats_torch.npz"
    # np.savez(
    #     stats_path,
    #     mean=mean.cpu().numpy(),
    #     std=std.cpu().numpy(),
    # )
    # print("Saved standardization stats to:", stats_path)

    chunk = 200_000  # tweak based on RAM

    for start in range(0, tr_flat.size(0), chunk):
        end = min(start + chunk, tr_flat.size(0))
        batch = tr_flat[start:end]
        batch.sub_(mean).div_(std)

    for start in range(0, va_flat.size(0), chunk):
        end = min(start + chunk, va_flat.size(0))
        batch = va_flat[start:end]
        batch.sub_(mean).div_(std)

    if oversampling:
        training_clips, training_labels = oversample_evenly(training_clips, training_labels)

    # training_clips   = tr_flat.reshape(N_tr, T, F)
    # validation_clips = va_flat.reshape(N_va, T, F)

    # Shuffle training like your TF pipeline
    # idx = np.random.permutation(N_tr)
    # training_clips   = training_clips[idx]
    # training_labels  = training_labels[idx]

    # Build datasets/loaders
    train_ds = ClipsDataset(training_clips, training_labels)
    val_ds   = ClipsDataset(validation_clips, validation_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  drop_last=True, num_workers=0,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              drop_last=False, num_workers=0,
                              pin_memory=True)

    return train_loader, val_loader

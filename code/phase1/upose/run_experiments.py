import argparse
import csv
import importlib
import json
import math
import os
import pickle
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.spatial.distance as ssd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import norm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

SCRIPT_DIR = Path(__file__).resolve().parent
NOTEBOOKS_ROOT = SCRIPT_DIR.parent
if str(NOTEBOOKS_ROOT) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_ROOT))

from helpers.helper_functions import build_landmark_type


DEFAULT_EXPERIMENT = {
    "name": "",
    "model": "model1",
    "frames": 128,
    "stride": 8,
    "pose_source": "sam4d",
    "pose_npzs": [],
    "upose_npzs": [],
    "fmpose3d_npzs": [],
    "sam4d_npzs": ["../data/sam4d_original.npz"],
    "landmark_space": "world",
    "angles": False,
    "angle_type": "6d",
    "body_angles": False,
    "body_angle_dims": "xyz",
    "positions": True,
    "velocity": True,
    "acceleration": True,
    "augmentation": True,
    "oversampling": False,
    "shared_stratification": True,
    "force_retrain": False,
    "make_embedding_figures": True,
}

DEFAULT_RUN_SETTINGS = {
    "epochs": 100,
    "n_splits": 5,
    "iterations": 1,
    "patience": 10,
    "batch_size": 1000,
    "seed": 42,
    "force_retrain": False,
}

MERGE_MAP = {
    "Gwara Gwara": "Gwara",
    "Gbeku": "gbeku",
}

CAMERA_READY_CLASS_ORDER = [
    "Akwaaba",
    "Alanta",
    "Bante",
    "Chocobodi",
    "Etighi",
    "Gbeku",
    "Gwara",
    "Jazzé",
    "Obloblo",
    "Omo Iya",
    "Shooo",
    "Swo",
    "Wakanco",
]

CAMERA_READY_LABELS = {
    "akwaaba": "Akwaaba",
    "akwabba": "Akwaaba",
    "alanta": "Alanta",
    "bante": "Bante",
    "chocobodi": "Chocobodi",
    "chokobodi": "Chocobodi",
    "etighi": "Etighi",
    "gbeku": "Gbeku",
    "gwara": "Gwara",
    "gwara gwara": "Gwara",
    "jazz'e": "Jazzé",
    "jazzé": "Jazzé",
    "jazze": "Jazzé",
    "jazzze": "Jazzé",
    "jazz e": "Jazzé",
    "obloblo": "Obloblo",
    "omo iya": "Omo Iya",
    "omoiya": "Omo Iya",
    "shooo": "Shooo",
    "swo": "Swo",
    "wakanco": "Wakanco",
}

CAMERA_READY_ORDER_INDEX = {
    label: idx for idx, label in enumerate(CAMERA_READY_CLASS_ORDER)
}

BODY_ANGLE_JOINTS = {
    "mediapipe": {
        "right_shoulder": 12,
        "right_elbow": 14,
        "right_wrist": 16,
        "left_shoulder": 11,
        "left_elbow": 13,
        "left_wrist": 15,
        "right_hip": 24,
        "right_knee": 26,
        "right_ankle": 28,
        "left_hip": 23,
        "left_knee": 25,
        "left_ankle": 27,
    },
    "fmpose3d": {
        # FMPose3D human model uses the 17-joint Human3.6M convention.
        "right_shoulder": 14,
        "right_elbow": 15,
        "right_wrist": 16,
        "left_shoulder": 11,
        "left_elbow": 12,
        "left_wrist": 13,
        "right_hip": 1,
        "right_knee": 2,
        "right_ankle": 3,
        "left_hip": 4,
        "left_knee": 5,
        "left_ankle": 6,
    },
    "sam4d": {
        # Aggregated from SAM 3D Body pred_keypoints_3d, whose first 70 keypoints are MHR70.
        "right_shoulder": 6,
        "right_elbow": 8,
        "right_wrist": 41,
        "left_shoulder": 5,
        "left_elbow": 7,
        "left_wrist": 62,
        "right_hip": 10,
        "right_knee": 12,
        "right_ankle": 14,
        "left_hip": 9,
        "left_knee": 11,
        "left_ankle": 13,
    },
}


def norm_label(label):
    return MERGE_MAP.get(label, label)


def camera_ready_label(label):
    value = str(label).strip()
    normalized = re.sub(r"[_-]+", " ", value).strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return CAMERA_READY_LABELS.get(normalized, CAMERA_READY_LABELS.get(value.lower(), value))


def camera_ready_label_order(labels):
    labels = list(labels)
    return sorted(
        labels,
        key=lambda label: (
            CAMERA_READY_ORDER_INDEX.get(camera_ready_label(label), len(CAMERA_READY_CLASS_ORDER)),
            camera_ready_label(label),
        ),
    )


def camera_ready_label_pair(labels):
    ordered_labels = camera_ready_label_order(labels)
    display_labels = [camera_ready_label(label) for label in ordered_labels]
    return ordered_labels, display_labels


def slugify(value):
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_")


def resolve_paths(paths):
    out = []
    for path in paths:
        p = Path(path)
        if not p.is_absolute():
            p = SCRIPT_DIR / p
        out.append(p.resolve())
    return out


def ensure_npz_paths_exist(paths, pose_source):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{pose_source} experiment is missing NPZ file(s): {missing}. "
            "Either create those files or remove that experiment from the grid."
        )


def normalize_pose_source(pose_source):
    aliases = {
        "fmpose": "fmpose3d",
        "fmpose3D": "fmpose3d",
        "fm_pose3d": "fmpose3d",
    }
    return aliases.get(pose_source, pose_source)


def npz_stem_tag(cfg):
    source_key = {
        "mediapipe": "pose_npzs",
        "fmpose3d": "fmpose3d_npzs",
        "sam4d": "sam4d_npzs",
    }.get(cfg["pose_source"], "pose_npzs")
    stems = [Path(path).stem for path in cfg.get(source_key, [])]
    if cfg["pose_source"] == "mediapipe":
        stems.extend([Path(path).stem for path in cfg.get("upose_npzs", [])])
    return "npz-" + "+".join(slugify(stem) for stem in stems) if stems else "npz-none"


def build_experiment_id(cfg, landmark_type):
    parts = [
        cfg["model"],
        landmark_type,
        f"frames-{int(cfg['frames'])}",
        f"stride-{int(cfg['stride'])}",
        npz_stem_tag(cfg),
    ]
    if cfg.get("oversampling", False):
        parts.append("even-oversampling")
    if cfg.get("shared_stratification", False):
        parts.append("shared-stratification")
    parts.append("torch")
    return slugify("_".join(parts))


def experiment_display_name(cfg, experiment_id):
    name = str(cfg.get("name", "")).strip()
    return name or experiment_id


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def augment_gpu(x, noise_std=0.02, noise_p=0.5, scale_range=(0.9, 1.1), scale_p=0.5, gen=None):
    b, _t, _f = x.shape
    if noise_std > 0 and noise_p > 0:
        mask = torch.rand((b, 1, 1), device=x.device, generator=gen) < noise_p
        if mask.any():
            idx = mask.view(b).nonzero(as_tuple=True)[0]
            noise = torch.randn((idx.numel(), x.shape[1], x.shape[2]), device=x.device, dtype=x.dtype, generator=gen)
            x[idx] += noise * noise_std
    if scale_p > 0:
        mask = torch.rand((b,), device=x.device, generator=gen) < scale_p
        if mask.any():
            idx = mask.nonzero(as_tuple=True)[0]
            lo, hi = scale_range
            scales = lo + (hi - lo) * torch.rand((idx.numel(),), device=x.device, generator=gen)
            x[idx] *= scales.view(-1, 1, 1)
    return x


def angle_between_vectors(a, b):
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denom = a_norm * b_norm
    cos = np.zeros(len(a), dtype=np.float32)
    valid = denom > 1e-8
    cos[valid] = np.sum(a[valid] * b[valid], axis=1) / denom[valid]
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos)).astype(np.float32)


def body_angle_triplet(landmarks, p1, p2, p3):
    return angle_between_vectors(landmarks[:, p1] - landmarks[:, p2], landmarks[:, p3] - landmarks[:, p2])


def body_angle_axis(landmarks, p1, p2, axis):
    axis_arr = np.broadcast_to(np.asarray(axis, dtype=np.float32), landmarks[:, p1].shape)
    return angle_between_vectors(landmarks[:, p2] - landmarks[:, p1], axis_arr)


def body_angle_center_axis(landmarks, center_a, center_b, axis):
    axis_arr = np.broadcast_to(np.asarray(axis, dtype=np.float32), center_a.shape)
    return angle_between_vectors(center_b - center_a, axis_arr)


def compute_body_angles(raw_landmarks, pose_source, dims="xyz"):
    """
    Handcrafted anatomical angles matching the paper-style table:
    8 joint angles plus torso orientation against global X/Y axes.
    Uses source-specific landmark indices so MediaPipe, FMPose3D, and SAM4D
    keep the same anatomical angle definitions without sharing skeleton layouts.
    """
    if raw_landmarks.ndim != 3:
        raise ValueError(f"body_angles expects landmarks shaped (T,N,D), got {raw_landmarks.shape}")

    joints = BODY_ANGLE_JOINTS.get(pose_source)
    if joints is None:
        raise ValueError(
            f"body_angles does not have a landmark map for pose_source={pose_source!r}. "
            f"Known sources: {sorted(BODY_ANGLE_JOINTS)}"
        )

    max_idx = max(joints.values())
    if raw_landmarks.shape[1] <= max_idx:
        raise ValueError(
            f"body_angles for pose_source={pose_source!r} requires landmark index {max_idx}; "
            f"got only {raw_landmarks.shape[1]} landmarks"
        )

    dim_count = 2 if dims == "xy" else 3
    if raw_landmarks.shape[2] < dim_count:
        raise ValueError(f"body_angles dims={dims!r} requires at least {dim_count} values per landmark")
    landmarks = raw_landmarks[:, :, :dim_count].astype(np.float32, copy=False)

    rs = joints["right_shoulder"]
    re = joints["right_elbow"]
    rw = joints["right_wrist"]
    ls = joints["left_shoulder"]
    le = joints["left_elbow"]
    lw = joints["left_wrist"]
    rh = joints["right_hip"]
    rk = joints["right_knee"]
    ra = joints["right_ankle"]
    lh = joints["left_hip"]
    lk = joints["left_knee"]
    la = joints["left_ankle"]

    axis_x = [1.0, 0.0] if dim_count == 2 else [1.0, 0.0, 0.0]
    axis_y = [0.0, 1.0] if dim_count == 2 else [0.0, 1.0, 0.0]
    shoulder_center = (landmarks[:, rs] + landmarks[:, ls]) * 0.5
    hip_center = (landmarks[:, rh] + landmarks[:, lh]) * 0.5

    angle_data = [
        body_angle_triplet(landmarks, rs, re, rw),  # right elbow
        body_angle_triplet(landmarks, ls, le, lw),  # left elbow
        body_angle_triplet(landmarks, re, rs, rh),  # right shoulder
        body_angle_triplet(landmarks, le, ls, lh),  # left shoulder
        body_angle_triplet(landmarks, rs, rh, rk),  # right hip
        body_angle_triplet(landmarks, ls, lh, lk),  # left hip
        body_angle_triplet(landmarks, rh, rk, ra),  # right knee
        body_angle_triplet(landmarks, lh, lk, la),  # left knee
        body_angle_axis(landmarks, rs, ls, axis_x),  # torso X: right shoulder -> left shoulder vs +X
        body_angle_center_axis(landmarks, shoulder_center, hip_center, axis_y),  # torso Y vs +Y
    ]
    return np.stack(angle_data, axis=1).astype(np.float32)


def clean_none_frames(video_list):
    out = []
    for vid in video_list:
        frames = [frame for frame in vid if frame is not None]
        out.append(np.asarray(frames, dtype=np.float32))
    return out


def load_pose_npz(path, landmark_space):
    z = np.load(path, allow_pickle=True)
    by_class = defaultdict(list)
    for key in z.files:
        if landmark_space == "world" and key.endswith("_world"):
            cls = norm_label(key[:-6])
        elif landmark_space == "normalized" and key.endswith("_normalized"):
            cls = norm_label(key[:-11])
        else:
            continue
        by_class[cls].extend(clean_none_frames(z[key]))
    return by_class


def load_pose_only_npz(path):
    z = np.load(path, allow_pickle=True)
    by_class = defaultdict(list)
    for key in z.files:
        by_class[norm_label(key)].extend(clean_none_frames(z[key]))
    return by_class


def concat_feat_vis(angles_list, vis_list, positions):
    out = []
    for cls_idx in range(len(angles_list)):
        vids = []
        for vid_idx in range(len(angles_list[cls_idx])):
            angles = np.asarray(angles_list[cls_idx][vid_idx], dtype=np.float32)
            vis = np.asarray(vis_list[cls_idx][vid_idx], dtype=np.float32)
            if positions:
                vids.append(angles)
            else:
                vids.append(np.concatenate([angles, vis], axis=-1))
        out.append(vids)
    return out


def load_upose_npz(path, angle_type, positions):
    z = np.load(path, allow_pickle=True)
    if angle_type == "6d" and "angles_6d" in z and "vis_6d" in z:
        angles_nested, vis_nested, tag = z["angles_6d"], z["vis_6d"], "upose-6d"
    elif angle_type == "quat" and "angles_quat" in z and "vis_quat" in z:
        angles_nested, vis_nested, tag = z["angles_quat"], z["vis_quat"], "upose-quat"
    elif angle_type == "euler" and "angles_euler" in z and "vis_euler" in z:
        angles_nested, vis_nested, tag = z["angles_euler"], z["vis_euler"], "upose-euler"
    else:
        raise KeyError(f"{path}: uPose NPZ must contain angles/visibility arrays for {angle_type}.")
    labels = [norm_label(str(x)) for x in z["labels"].tolist()]
    return labels, concat_feat_vis(angles_nested, vis_nested, positions), tag


def load_dataset(cfg):
    pose_source = normalize_pose_source(cfg["pose_source"])
    cfg["pose_source"] = pose_source
    source_npzs = {
        "mediapipe": resolve_paths(cfg.get("pose_npzs", [])),
        "fmpose3d": resolve_paths(cfg.get("fmpose3d_npzs", [])),
        "sam4d": resolve_paths(cfg.get("sam4d_npzs", [])),
    }
    ensure_npz_paths_exist(source_npzs.get(pose_source, []), pose_source)
    if pose_source == "mediapipe" and cfg["angles"]:
        ensure_npz_paths_exist(resolve_paths(cfg.get("upose_npzs", [])), "mediapipe upose")
    batch_count = len(source_npzs.get(pose_source, []))
    pose_by_class = defaultdict(list)

    if pose_source == "mediapipe":
        for path in source_npzs["mediapipe"]:
            for cls, vids in load_pose_npz(path, cfg["landmark_space"]).items():
                pose_by_class[cls].extend(vids)
    elif pose_source in ("fmpose3d", "sam4d"):
        for path in source_npzs[pose_source]:
            for cls, vids in load_pose_only_npz(path).items():
                pose_by_class[cls].extend(vids)
    else:
        raise ValueError(f"Unknown pose_source: {pose_source}")

    upose_by_class = defaultdict(list)
    angle_tags = set()
    if pose_source == "mediapipe" and cfg["angles"]:
        for path in resolve_paths(cfg.get("upose_npzs", [])):
            labels, ang_by_cls, tag = load_upose_npz(path, cfg["angle_type"], cfg["positions"])
            angle_tags.add(tag)
            for label, vids in zip(labels, ang_by_cls):
                upose_by_class[label].extend(vids)
        if len(angle_tags) != 1:
            raise ValueError(f"Inconsistent uPose representations across batches: {angle_tags}")
        angle_tag = next(iter(angle_tags))
        labels = sorted(set(pose_by_class) & set(upose_by_class))
    else:
        angle_tag = ""
        labels = sorted(set(pose_by_class))

    data = []
    for cls in labels:
        lm_vids = pose_by_class[cls]
        if pose_source == "mediapipe" and cfg["angles"]:
            ang_vids = upose_by_class[cls]
            n = min(len(lm_vids), len(ang_vids))
        else:
            ang_vids = None
            n = len(lm_vids)

        cls_items = []
        for idx in range(n):
            landmarks = np.asarray(lm_vids[idx], dtype=np.float32)
            landmark_features = landmarks.reshape(landmarks.shape[0], -1)
            feature_parts = []

            if pose_source == "mediapipe":
                time_len = landmark_features.shape[0]
                if cfg["angles"]:
                    angles = np.asarray(ang_vids[idx], dtype=np.float32)
                    time_len = min(time_len, angles.shape[0])
                    feature_parts.append(angles[:time_len])
                if cfg["positions"]:
                    feature_parts.append(landmark_features[:time_len])
            else:
                time_len = landmark_features.shape[0]
                if cfg["positions"]:
                    feature_parts.append(landmark_features[:time_len])

            if cfg["body_angles"]:
                body_angles = compute_body_angles(
                    landmarks,
                    pose_source=pose_source,
                    dims=cfg.get("body_angle_dims", "xyz"),
                )
                feature_parts.append(body_angles[:time_len])

            if not feature_parts:
                raise ValueError("At least one of positions, angles, or body_angles must be true.")

            x = np.concatenate(feature_parts, axis=1) if len(feature_parts) > 1 else feature_parts[0]

            if cfg["velocity"] or cfg["acceleration"]:
                d1 = np.pad(np.diff(x, axis=0), ((1, 0), (0, 0)), mode="constant")
            if cfg["acceleration"]:
                d2 = np.pad(np.diff(d1, axis=0), ((1, 0), (0, 0)), mode="constant")
                x = np.concatenate([x, d1, d2], axis=1).astype(np.float32)
            elif cfg["velocity"]:
                x = np.concatenate([x, d1], axis=1).astype(np.float32)
            else:
                x = x.astype(np.float32)
            cls_items.append(x)
        data.append(cls_items)

    landmark_type = build_landmark_type(
        batch_count,
        pose_source,
        cfg["landmark_space"],
        cfg["positions"],
        cfg["angles"],
        angle_tag,
        cfg["velocity"],
        cfg["acceleration"],
        cfg["augmentation"],
    )
    if cfg["body_angles"]:
        landmark_type = f"{landmark_type}-body-angles-{cfg.get('body_angle_dims', 'xyz')}"
    return data, labels, landmark_type, batch_count


def build_shared_stratification_plan(experiments):
    enabled = [
        {**DEFAULT_EXPERIMENT, **cfg}
        for cfg in experiments
        if {**DEFAULT_EXPERIMENT, **cfg}.get("shared_stratification", True)
    ]
    if not enabled:
        return None

    common_counts = None
    for idx, cfg in enumerate(enabled, start=1):
        data, labels, _landmark_type, _batch_count = load_dataset(cfg)
        counts = {
            camera_ready_label(label): len(class_videos)
            for label, class_videos in zip(labels, data)
        }
        if common_counts is None:
            common_counts = counts
        else:
            shared_labels = set(common_counts) & set(counts)
            common_counts = {
                label: min(common_counts[label], counts[label])
                for label in shared_labels
            }
        if not common_counts:
            raise ValueError(f"No shared classes remain while building shared stratification at experiment {idx}.")

    ordered_counts = {
        label: int(common_counts[label])
        for label in CAMERA_READY_CLASS_ORDER
        if label in common_counts
    }
    missing = [label for label in CAMERA_READY_CLASS_ORDER if label not in ordered_counts]
    if missing:
        print("Shared stratification missing labels:", ", ".join(missing))
    print("Shared stratification counts:")
    for label, count in ordered_counts.items():
        print(f"  {label}: {count}")
    return ordered_counts


def apply_shared_stratification(data, labels, shared_counts):
    if not shared_counts:
        return data, labels

    filtered_data = []
    filtered_labels = []
    for label, class_videos in zip(labels, data):
        display_label = camera_ready_label(label)
        if display_label not in shared_counts:
            continue
        keep_count = int(shared_counts[display_label])
        if len(class_videos) < keep_count:
            raise ValueError(
                f"Class {display_label} only has {len(class_videos)} videos, "
                f"but shared stratification needs {keep_count}."
            )
        filtered_data.append(class_videos[:keep_count])
        filtered_labels.append(label)
    if set(camera_ready_label(label) for label in filtered_labels) != set(shared_counts):
        found = sorted(camera_ready_label(label) for label in filtered_labels)
        expected = sorted(shared_counts)
        raise ValueError(f"Shared stratification label mismatch. Found {found}; expected {expected}.")
    return filtered_data, filtered_labels


class EarlyStopper:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.bad = 0
        self.best_state = None
        self.best_epoch = -1
        self.best_val_acc = 0.0

    def step(self, val_acc, epoch, model):
        if val_acc > self.best_val_acc - self.min_delta:
            self.bad = 0
            self.best_epoch = epoch
            self.best_val_acc = float(val_acc)
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.bad += 1
        return self.bad > self.patience

    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def load_history(path):
    with open(path) as f:
        return SimpleNamespace(history=json.load(f))


def make_output_dirs(output_root, experiment_id):
    name_dir = output_root / experiment_id
    dirs = {
        "root": name_dir,
        "models": name_dir / "models",
        "histories": name_dir / "histories",
        "stats": name_dir / "stats",
        "figures": name_dir / "figures",
        "reports": name_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def clear_previous_experiment_files(dirs):
    for key in ("models", "histories", "stats", "figures", "reports"):
        for path in dirs[key].glob("*"):
            if path.is_file():
                path.unlink()


def get_model(mod, num_classes, cfg):
    return mod.getModel(
        num_classes,
        num_frames=int(cfg["frames"]),
        batch_size=int(cfg["batch_size"]),
        dropout_rate=float(cfg.get("dropout_rate", 0.3)),
    )


def train_or_load(cfg, run_settings, data, labels, landmark_type, batch_count, output_root, device):
    model_name = cfg["model"]
    frames = int(cfg["frames"])
    experiment_id = build_experiment_id(cfg, landmark_type)
    dirs = make_output_dirs(output_root, experiment_id)
    train_cfg = {**cfg, **run_settings}
    train_cfg["force_retrain"] = bool(cfg.get("force_retrain", False) or run_settings.get("force_retrain", False))

    mod = importlib.import_module(f"upose.k_folds_models.{model_name}.{model_name}_torch")
    data_prep = importlib.import_module(f"upose.k_folds_models.{model_name}.{model_name}_prep_data_torch")

    all_videos, all_labels = [], []
    for idx, cls_videos in enumerate(data):
        all_videos.extend(cls_videos)
        all_labels.extend([labels[idx]] * len(cls_videos))

    label_encoder = LabelEncoder()
    label_encoder.fit(all_labels)
    all_labels_int = label_encoder.transform(all_labels)
    num_classes = len(label_encoder.classes_)
    enc_path = dirs["root"] / f"label_encoder_batch-{batch_count}.pkl"
    with open(enc_path, "wb") as f:
        pickle.dump(label_encoder, f)

    all_histories = []
    all_models = []
    all_val_accuracies = []
    all_val_macro_f1s = []
    all_y_true = []
    all_y_pred = []
    signal = dirs["models"] / f"model_00_{landmark_type}_torch.pt"

    if signal.exists() and not train_cfg["force_retrain"]:
        print(f"Loading saved experiment: {experiment_id}")
        idx = 0
        while True:
            m_path = dirs["models"] / f"model_{idx:02d}_{landmark_type}_torch.pt"
            h_path = dirs["histories"] / f"history_{idx:02d}_{landmark_type}_torch.json"
            if not (m_path.exists() and h_path.exists()):
                break
            model, _num_frames, _batch_size = get_model(mod, num_classes, train_cfg)
            model = model.to(device)
            state = torch.load(m_path, map_location=device)
            model.load_state_dict(state, strict=False)
            model.eval()
            all_models.append(model)
            all_histories.append(load_history(h_path))
            idx += 1
        all_val_accuracies = list(np.load(dirs["stats"] / f"all_val_accuracies_{landmark_type}_torch.npy"))
        f1_path = dirs["stats"] / f"all_val_macro_f1s_{landmark_type}_torch.npy"
        if f1_path.exists():
            all_val_macro_f1s = list(np.load(f1_path))
        all_y_true = list(np.load(dirs["stats"] / f"y_true_{landmark_type}_torch.npy"))
        all_y_pred = list(np.load(dirs["stats"] / f"y_pred_{landmark_type}_torch.npy"))
        if not all_val_macro_f1s and all_y_true and all_y_pred:
            all_val_macro_f1s = [f1_score(all_y_true, all_y_pred, average="macro", zero_division=0)]
        return experiment_id, dirs, mod, data_prep, label_encoder, all_videos, all_labels_int, all_histories, all_models, all_val_accuracies, all_val_macro_f1s, all_y_true, all_y_pred

    if train_cfg["force_retrain"]:
        print(f"Force retrain requested; clearing previous files for: {experiment_id}")
        clear_previous_experiment_files(dirs)

    print(f"Training experiment: {experiment_id}")
    criterion = nn.CrossEntropyLoss()

    for iteration in range(int(train_cfg["iterations"])):
        print(f"Iteration {iteration + 1}")
        skf = StratifiedKFold(n_splits=int(train_cfg["n_splits"]), shuffle=True, random_state=iteration)
        for fold, (train_index, val_index) in enumerate(skf.split(all_videos, all_labels_int), start=1):
            print(f"\n===== Fold {fold} =====")
            model, _num_frames, _batch_size = get_model(mod, num_classes, train_cfg)
            model = model.to(device)

            train_videos = [all_videos[i] for i in train_index]
            train_labels = [all_labels_int[i] for i in train_index]
            val_videos = [all_videos[i] for i in val_index]
            val_labels = [all_labels_int[i] for i in val_index]

            train_loader, val_loader = data_prep.prep_data(
                train_videos,
                train_labels,
                val_videos,
                val_labels,
                num_frames=frames,
                batch_size=int(train_cfg["batch_size"]),
                stride=int(cfg["stride"]),
                oversampling=bool(cfg.get("oversampling", False)),
            )

            optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
            history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
            stopper = EarlyStopper(patience=int(train_cfg["patience"]))

            for epoch in range(1, int(train_cfg["epochs"]) + 1):
                model.train()
                tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
                for xb, yb in train_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True).long()
                    if cfg["augmentation"]:
                        augment_gpu(xb, noise_std=0.02, noise_p=0.5, scale_range=(0.9, 1.1), scale_p=0.5)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()
                    tr_loss_sum += loss.item() * yb.size(0)
                    tr_correct += (logits.argmax(dim=1) == yb).sum().item()
                    tr_total += yb.size(0)

                tr_loss = tr_loss_sum / max(1, tr_total)
                tr_acc = tr_correct / max(1, tr_total)

                model.eval()
                va_loss_sum, va_correct, va_total = 0.0, 0, 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(device, non_blocking=True)
                        yb = yb.to(device, non_blocking=True).long()
                        logits = model(xb)
                        loss = criterion(logits, yb)
                        va_loss_sum += loss.item() * yb.size(0)
                        va_correct += (logits.argmax(dim=1) == yb).sum().item()
                        va_total += yb.size(0)

                va_loss = va_loss_sum / max(1, va_total)
                va_acc = va_correct / max(1, va_total)
                history["loss"].append(tr_loss)
                history["val_loss"].append(va_loss)
                history["accuracy"].append(tr_acc)
                history["val_accuracy"].append(va_acc)
                print(
                    f"Epoch {epoch}/{train_cfg['epochs']} - loss: {tr_loss:.4f} - acc: {tr_acc:.4f} "
                    f"- val_loss: {va_loss:.4f} - val_acc: {va_acc:.4f}"
                )
                if stopper.step(val_acc=va_acc, epoch=epoch - 1, model=model):
                    print(f"Early stopping at epoch {epoch}")
                    break

            stopper.restore_best(model)
            best_epoch = stopper.best_epoch if stopper.best_epoch >= 0 else int(np.argmax(history["val_accuracy"]))
            best_val_acc = stopper.best_val_acc if stopper.best_epoch >= 0 else float(max(history["val_accuracy"]))
            print(f"  stopped at epoch {best_epoch + 1}, val_acc = {best_val_acc:.4f}")

            all_histories.append(SimpleNamespace(history=history))
            all_val_accuracies.append(best_val_acc)
            all_models.append(model)

            fold_y_pred, fold_y_true = [], []
            model.eval()
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device, non_blocking=True)
                    logits = model(xb)
                    fold_y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                    fold_y_true.extend(yb.numpy().tolist())
            fold_macro_f1 = f1_score(fold_y_true, fold_y_pred, average="macro", zero_division=0)
            all_val_macro_f1s.append(float(fold_macro_f1))
            print(f"  fold macro_f1 = {fold_macro_f1:.4f}")
            all_y_pred.extend(fold_y_pred)
            all_y_true.extend(fold_y_true)

    for idx, (model, history) in enumerate(zip(all_models, all_histories)):
        torch.save(model.state_dict(), dirs["models"] / f"model_{idx:02d}_{landmark_type}_torch.pt")
        with open(dirs["histories"] / f"history_{idx:02d}_{landmark_type}_torch.json", "w") as f:
            json.dump(history.history, f)

    np.save(dirs["stats"] / f"all_val_accuracies_{landmark_type}_torch.npy", np.array(all_val_accuracies))
    np.save(dirs["stats"] / f"all_val_macro_f1s_{landmark_type}_torch.npy", np.array(all_val_macro_f1s))
    np.save(dirs["stats"] / f"y_true_{landmark_type}_torch.npy", np.array(all_y_true))
    np.save(dirs["stats"] / f"y_pred_{landmark_type}_torch.npy", np.array(all_y_pred))

    return experiment_id, dirs, mod, data_prep, label_encoder, all_videos, all_labels_int, all_histories, all_models, all_val_accuracies, all_val_macro_f1s, all_y_true, all_y_pred


def save_accuracy_plots(histories, figs_dir, display_name):
    plt.figure()
    for idx, history_obj in enumerate(histories):
        h = history_obj.history
        epochs = range(1, len(h["accuracy"]) + 1)
        plt.plot(epochs, h["accuracy"], label=f"Train Fold {idx + 1}")
        plt.plot(epochs, h["val_accuracy"], "--", label=f"Val Fold {idx + 1}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{display_name}\nTraining & Validation Accuracy Across Folds")
    plt.legend(loc="best", fontsize="small")
    plt.tight_layout()
    plt.savefig(figs_dir / "accuracy_across_folds.png", dpi=150)
    plt.close()

    plt.figure()
    for idx, history_obj in enumerate(histories):
        h = history_obj.history
        epochs = range(1, len(h["loss"]) + 1)
        plt.plot(epochs, h["loss"], label=f"Train Fold {idx + 1}")
        plt.plot(epochs, h["val_loss"], "--", label=f"Val Fold {idx + 1}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{display_name}\nTraining & Validation Loss Across Folds")
    plt.legend(loc="best", fontsize="small")
    plt.tight_layout()
    plt.savefig(figs_dir / "loss_across_folds.png", dpi=150)
    plt.close()


def save_confusion_figures(labels, label_encoder, all_y_true, all_y_pred, display_name, num_classes, figs_dir, reports_dir):
    ordered_labels, display_labels = camera_ready_label_pair(labels)
    all_y_true_str = label_encoder.inverse_transform(np.asarray(all_y_true, dtype=np.int64))
    all_y_pred_str = label_encoder.inverse_transform(np.asarray(all_y_pred, dtype=np.int64))
    cm = confusion_matrix(all_y_true_str, all_y_pred_str, labels=ordered_labels)
    error_cm = cm.copy()
    np.fill_diagonal(error_cm, 0)

    report = classification_report(all_y_true_str, all_y_pred_str, labels=ordered_labels, target_names=display_labels, zero_division=0)
    (reports_dir / "classification_report.txt").write_text(report)
    print(report)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=display_labels, yticklabels=display_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix: {display_name}")
    plt.tight_layout()
    plt.savefig(figs_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    with np.errstate(divide="ignore", invalid="ignore"):
        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues", xticklabels=display_labels, yticklabels=display_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Normalized Confusion Matrix: {display_name}")
    plt.tight_layout()
    plt.savefig(figs_dir / "confusion_matrix_normalized.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
    for ax in axes:
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)
    sns.heatmap(cm, annot=True, fmt="d", cmap="magma", ax=axes[0], xticklabels=display_labels, yticklabels=display_labels)
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    sns.heatmap(error_cm, annot=True, fmt="d", cmap="magma", ax=axes[1], xticklabels=display_labels, yticklabels=display_labels)
    axes[1].set_title("Error Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    plt.tight_layout()
    plt.savefig(figs_dir / "confusion_matrix_dual.png", dpi=150)
    plt.close()

    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=True, fmt="d", cmap="magma", xticklabels=display_labels, yticklabels=display_labels, annot_kws={"size": 6})
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix: {display_name} ({num_classes} classes)")
    plt.tight_layout()
    plt.savefig(figs_dir / "confusion_matrix_full.png", dpi=200)
    plt.close()

    top_n = min(15, len(display_labels))
    row_errors = error_cm.sum(axis=1)
    col_errors = error_cm.sum(axis=0)
    total_errors = row_errors + col_errors
    top_indices = np.argsort(total_errors)[-top_n:][::-1]
    top_labels = [display_labels[i] for i in top_indices]
    cm_subset = cm[np.ix_(top_indices, top_indices)]
    error_cm_subset = error_cm[np.ix_(top_indices, top_indices)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.heatmap(cm_subset, annot=True, fmt="d", cmap="magma", xticklabels=top_labels, yticklabels=top_labels, ax=axes[0])
    axes[0].set_title(f"Confusion Matrix (Top {top_n} Problem Classes)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8)
    sns.heatmap(error_cm_subset, annot=True, fmt="d", cmap="magma", xticklabels=top_labels, yticklabels=top_labels, ax=axes[1])
    axes[1].set_title(f"Error Matrix (Top {top_n} Problem Classes)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8)
    plt.tight_layout()
    plt.savefig(figs_dir / "confusion_matrix_top_errors.png", dpi=150)
    plt.close()

    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        per_class_acc = np.nan_to_num(per_class_acc)
    sorted_idx = np.argsort(per_class_acc)
    plt.figure(figsize=(10, 12))
    colors = plt.cm.Blues(per_class_acc[sorted_idx])
    plt.barh([display_labels[i] for i in sorted_idx], per_class_acc[sorted_idx], color=colors)
    plt.xlabel("Accuracy")
    plt.title("Per-Class Accuracy (sorted worst to best)")
    plt.xlim(0, 1)
    plt.axvline(x=np.mean(per_class_acc), color="white", linestyle="--", linewidth=2, label=f"Mean: {np.mean(per_class_acc):.2f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figs_dir / "per_class_accuracy.png", dpi=150)
    plt.close()

    return cm, error_cm, per_class_acc


def save_graph_analysis(labels, error_cm, figs_dir, reports_dir, display_name):
    _ordered_labels, display_labels = camera_ready_label_pair(labels)
    graph_lines = []
    g = nx.DiGraph()
    for label in display_labels:
        g.add_node(label)
    for i, true_label in enumerate(display_labels):
        for j, pred_label in enumerate(display_labels):
            if error_cm[i, j] > 0:
                g.add_edge(true_label, pred_label, weight=int(error_cm[i, j]))

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(g, k=2, seed=42)
    edge_weights = [g[u][v]["weight"] for u, v in g.edges()]
    max_weight = max(edge_weights) if edge_weights else 1
    edge_widths = [1 + 3 * (w / max_weight) for w in edge_weights]
    nx.draw_networkx_nodes(g, pos, node_size=1800, node_color="lightblue", edgecolors="black")
    nx.draw_networkx_labels(g, pos, font_size=8)
    nx.draw_networkx_edges(g, pos, width=edge_widths, alpha=0.6, edge_color="red", arrows=True, arrowsize=30, connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_edge_labels(g, pos, edge_labels={(u, v): g[u][v]["weight"] for u, v in g.edges()}, font_size=7, font_color="darkred")
    plt.title(f"{display_name}\nError Confusion Graph\n(Edge: True to Predicted, Weight: Misclassification Count)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(figs_dir / "error_confusion_graph.png", dpi=150)
    plt.close()

    graph_lines.append(f"Nodes (classes): {g.number_of_nodes()}")
    graph_lines.append(f"Edges (confusion pairs): {g.number_of_edges()}")
    graph_lines.append(f"Total misclassifications: {sum(edge_weights)}")
    graph_lines.append("Most confused pairs (top 5):")
    for u, v, d in sorted(g.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)[:5]:
        graph_lines.append(f"  {u} -> {v}: {d['weight']}")

    pagerank = nx.pagerank(g, weight="weight") if g.number_of_edges() else {node: 0.0 for node in g.nodes()}
    in_degree = dict(g.in_degree(weight="weight"))
    out_degree = dict(g.out_degree(weight="weight"))
    betweenness = nx.betweenness_centrality(g, weight="weight") if g.number_of_edges() else {node: 0.0 for node in g.nodes()}

    graph_lines.append("\nPageRank:")
    for node, score in sorted(pagerank.items(), key=lambda x: x[1], reverse=True):
        graph_lines.append(f"  {node}: {score:.4f}")
    graph_lines.append("\nIn-Degree:")
    for node, deg in sorted(in_degree.items(), key=lambda x: x[1], reverse=True)[:10]:
        graph_lines.append(f"  {node}: {deg}")
    graph_lines.append("\nOut-Degree:")
    for node, deg in sorted(out_degree.items(), key=lambda x: x[1], reverse=True)[:10]:
        graph_lines.append(f"  {node}: {deg}")
    graph_lines.append("\nBetweenness Centrality:")
    for node, score in sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:10]:
        graph_lines.append(f"  {node}: {score:.4f}")

    try:
        from networkx.algorithms.community import louvain_communities

        communities_sets = louvain_communities(g, weight="weight")
        partition = {}
        communities = defaultdict(list)
        for comm_id, members in enumerate(communities_sets):
            for node in members:
                partition[node] = comm_id
                communities[comm_id].append(node)

        graph_lines.append(f"\nLouvain Communities ({len(communities)} found):")
        for comm_id, members in sorted(communities.items(), key=lambda x: len(x[1]), reverse=True):
            graph_lines.append(f"  Community {comm_id}: {members}")

        plt.figure(figsize=(14, 10))
        cmap = plt.cm.get_cmap("tab20", max(1, len(communities)))
        node_colors = [cmap(partition[node]) for node in g.nodes()]
        nx.draw_networkx_nodes(g, pos, node_size=1800, node_color=node_colors, edgecolors="black")
        nx.draw_networkx_labels(g, pos, font_size=8)
        nx.draw_networkx_edges(g, pos, width=edge_widths, alpha=0.4, edge_color="gray", arrows=True, arrowsize=15, connectionstyle="arc3,rad=0.1")
        plt.title(f"{display_name}\nError Confusion Graph with Louvain Communities\n({len(communities)} communities detected)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(figs_dir / "error_confusion_communities.png", dpi=150)
        plt.close()
    except Exception as exc:
        graph_lines.append(f"\nLouvain community detection skipped: {exc}")

    sccs = list(nx.strongly_connected_components(g))
    graph_lines.append(f"\nStrongly Connected Components ({len(sccs)} found):")
    for idx, scc in enumerate(sorted(sccs, key=len, reverse=True)[:5]):
        if len(scc) > 1:
            graph_lines.append(f"  SCC {idx + 1} (size {len(scc)}): {scc}")

    try:
        hubs, authorities = nx.hits(g, max_iter=500)
        graph_lines.append("\nHITS Authorities:")
        for node, score in sorted(authorities.items(), key=lambda x: x[1], reverse=True)[:5]:
            graph_lines.append(f"  {node}: {score:.4f}")
        graph_lines.append("\nHITS Hubs:")
        for node, score in sorted(hubs.items(), key=lambda x: x[1], reverse=True)[:5]:
            graph_lines.append(f"  {node}: {score:.4f}")
    except Exception as exc:
        graph_lines.append(f"\nHITS skipped: {exc}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    sorted_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
    axes[0, 0].barh([x[0] for x in sorted_pr], [x[1] for x in sorted_pr], color="steelblue")
    axes[0, 0].set_xlabel("PageRank Score")
    axes[0, 0].set_title("PageRank (Misclassification Attractors)")
    axes[0, 0].invert_yaxis()

    for node in g.nodes():
        axes[0, 1].scatter(out_degree.get(node, 0), in_degree.get(node, 0), s=100, alpha=0.7)
        axes[0, 1].annotate(node, (out_degree.get(node, 0), in_degree.get(node, 0)), fontsize=7)
    axes[0, 1].set_xlabel("Out-Degree (misclassified as others)")
    axes[0, 1].set_ylabel("In-Degree (others misclassified as this)")
    axes[0, 1].set_title("In-Degree vs Out-Degree")
    axes[0, 1].axline((0, 0), slope=1, color="gray", linestyle="--", alpha=0.5, label="y=x")
    axes[0, 1].legend()

    sorted_bc = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
    axes[1, 0].barh([x[0] for x in sorted_bc], [x[1] for x in sorted_bc], color="coral")
    axes[1, 0].set_xlabel("Betweenness Centrality")
    axes[1, 0].set_title("Betweenness (Bridge Classes)")
    axes[1, 0].invert_yaxis()

    net_confusion = {node: in_degree.get(node, 0) - out_degree.get(node, 0) for node in g.nodes()}
    sorted_net = sorted(net_confusion.items(), key=lambda x: x[1], reverse=True)
    colors = ["green" if x[1] > 0 else "red" for x in sorted_net]
    axes[1, 1].barh([x[0] for x in sorted_net], [x[1] for x in sorted_net], color=colors)
    axes[1, 1].set_xlabel("Net Confusion (In - Out)")
    axes[1, 1].set_title("Net Confusion\n(+ = absorbs errors, - = generates errors)")
    axes[1, 1].axvline(x=0, color="black", linestyle="-", linewidth=0.5)
    axes[1, 1].invert_yaxis()
    plt.tight_layout()
    plt.savefig(figs_dir / "centrality_analysis.png", dpi=150)
    plt.close()

    if g.number_of_nodes():
        graph_lines.append("\nAnalysis Summary:")
        graph_lines.append(f"Most confused TO: {max(in_degree, key=in_degree.get)}")
        graph_lines.append(f"Most confused FROM: {max(out_degree, key=out_degree.get)}")
        graph_lines.append(f"Highest PageRank: {max(pagerank, key=pagerank.get)}")
        graph_lines.append(f"Key bridge class: {max(betweenness, key=betweenness.get)}")
    (reports_dir / "graph_analysis.txt").write_text("\n".join(graph_lines))


def extract_embeddings(model, loader, device):
    embeddings_list = []
    labels_list = []
    gap_output = {}

    def hook_fn(_module, _input, output):
        gap_output["embedding"] = output.squeeze(-1).detach().cpu().numpy()

    hook = model.gap.register_forward_hook(hook_fn)
    model.eval()
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            _ = model(batch_x)
            embeddings_list.append(gap_output["embedding"])
            labels_list.append(batch_y.cpu().numpy())
    hook.remove()
    return np.concatenate(embeddings_list, axis=0), np.concatenate(labels_list, axis=0)


def save_embedding_figures(cfg, run_settings, data_prep, all_videos, all_labels_int, label_encoder, all_models, device, figs_dir, display_name):
    if not all_models:
        return
    print("Prepping all-video loader for embedding figures...")
    _, all_loader = data_prep.prep_data(
        all_videos,
        all_labels_int,
        all_videos,
        all_labels_int,
        num_frames=int(cfg["frames"]),
        batch_size=int(run_settings["batch_size"]),
        stride=int(cfg["stride"]),
        oversampling=False,
    )

    all_distance_matrices = []
    class_names = list(label_encoder.classes_)
    ordered_class_names, ordered_labels = camera_ready_label_pair(class_names)
    class_to_int = {cls_name: idx for idx, cls_name in enumerate(class_names)}

    for idx, model in enumerate(all_models):
        print(f"  Embeddings for fold {idx + 1}/{len(all_models)}")
        emb, lbl = extract_embeddings(model, all_loader, device)
        centroids = []
        for cls_name in ordered_class_names:
            cls_int = class_to_int[cls_name]
            cls_embs = emb[lbl == cls_int]
            if len(cls_embs) == 0:
                centroids.append(np.zeros(emb.shape[1], dtype=np.float32))
            else:
                centroids.append(np.mean(cls_embs, axis=0))
        centroids = np.asarray(centroids)
        all_distance_matrices.append(cosine_distances(centroids))

    ensemble_distance_matrix = np.mean(np.asarray(all_distance_matrices), axis=0)
    ensemble_similarity_matrix = 1 - ensemble_distance_matrix

    plt.figure(figsize=(16, 14))
    sns.heatmap(ensemble_similarity_matrix, xticklabels=ordered_labels, yticklabels=ordered_labels, cmap="YlGnBu", square=True)
    plt.title(f"{display_name}\nEnsemble Pairwise Cosine Similarity Matrix")
    plt.tight_layout()
    plt.savefig(figs_dir / "ensemble_similarity_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    condensed_dist = ssd.squareform(ensemble_distance_matrix)
    z = linkage(condensed_dist, method="ward")
    plt.figure(figsize=(20, 8))
    dendrogram(z, labels=ordered_labels, leaf_rotation=90, leaf_font_size=8, color_threshold=0.7 * max(z[:, 2]))
    plt.title(f"{display_name}\nHierarchical Clustering of Dance Classes\n(Based on Out-of-Fold Averaged Cosine Distances)")
    plt.ylabel("Cosine Distance")
    plt.xlabel("Dance Class")
    plt.tight_layout()
    plt.savefig(figs_dir / "dendrogram_distance_ensemble.png", dpi=150, bbox_inches="tight")
    plt.close()


def summarize_experiment(cfg, run_settings, experiment_id, dirs, landmark_type, labels, val_accuracies, val_macro_f1s):
    mean_accuracy = float(np.mean(val_accuracies)) if val_accuracies else 0.0
    std_dev = float(np.std(val_accuracies, ddof=1)) if len(val_accuracies) > 1 else 0.0
    mean_macro_f1 = float(np.mean(val_macro_f1s)) if val_macro_f1s else 0.0
    std_macro_f1 = float(np.std(val_macro_f1s, ddof=1)) if len(val_macro_f1s) > 1 else 0.0
    n = len(val_accuracies)
    ci = float(norm.ppf(0.975) * (std_dev / math.sqrt(n))) if n > 1 else 0.0
    summary = {
        "experiment_id": experiment_id,
        "name": experiment_display_name(cfg, experiment_id),
        "status": "success",
        "error": "",
        "model": cfg["model"],
        "pose_source": cfg["pose_source"],
        "landmark_type": landmark_type,
        "frames": int(cfg["frames"]),
        "stride": int(cfg["stride"]),
        "positions": bool(cfg["positions"]),
        "angles": bool(cfg["angles"]),
        "angle_type": cfg.get("angle_type", ""),
        "velocity": bool(cfg["velocity"]),
        "acceleration": bool(cfg["acceleration"]),
        "augmentation": bool(cfg["augmentation"]),
        "oversampling": bool(cfg.get("oversampling", False)),
        "shared_stratification": bool(cfg.get("shared_stratification", False)),
        "shared_stratification_counts": json.dumps(cfg.get("_shared_stratification_counts", {}), sort_keys=True),
        "body_angles": bool(cfg["body_angles"]),
        "body_angle_dims": cfg.get("body_angle_dims", "xyz"),
        "npzs": npz_stem_tag(cfg),
        "classes": len(labels),
        "folds": n,
        "epochs": int(run_settings["epochs"]),
        "n_splits": int(run_settings["n_splits"]),
        "iterations": int(run_settings["iterations"]),
        "batch_size": int(run_settings["batch_size"]),
        "mean_val_accuracy": mean_accuracy,
        "std_val_accuracy": std_dev,
        "mean_macro_f1": mean_macro_f1,
        "std_macro_f1": std_macro_f1,
        "ci95_low": mean_accuracy - ci,
        "ci95_high": mean_accuracy + ci,
        "fold_accuracies": json.dumps([float(x) for x in val_accuracies]),
        "fold_macro_f1s": json.dumps([float(x) for x in val_macro_f1s]),
        "output_dir": str(dirs["root"]),
    }
    with open(dirs["root"] / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def append_summary_csv(output_root, summary):
    path = output_root / "experiment_summary.csv"
    rows = []
    fields = list(summary.keys())
    if path.exists():
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields = list(dict.fromkeys((reader.fieldnames or []) + fields))
            rows = [row for row in reader if row.get("experiment_id") != summary["experiment_id"]]
    rows.append(summary)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(raw_cfg, run_settings, output_root, device, shared_stratification_plan=None):
    cfg = {**DEFAULT_EXPERIMENT, **raw_cfg}
    set_seed(int(run_settings["seed"]))
    data, labels, landmark_type, batch_count = load_dataset(cfg)
    if not labels:
        raise ValueError("No labels were loaded. Check the NPZ paths and pose_source.")
    if cfg.get("shared_stratification", True):
        if shared_stratification_plan is None:
            raise ValueError("shared_stratification is enabled but no shared stratification plan was provided.")
        data, labels = apply_shared_stratification(data, labels, shared_stratification_plan)
        cfg["_shared_stratification_counts"] = shared_stratification_plan
        print("shared_stratification:", True)
        print("shared videos:", sum(len(class_videos) for class_videos in data))
    print("pose_source:", cfg["pose_source"])
    print("num_classes:", len(labels))
    if data and data[0]:
        print("example video shape:", data[0][0].shape)
    print("landmark_type:", landmark_type)
    print("frames:", cfg["frames"])

    result = train_or_load(cfg, run_settings, data, labels, landmark_type, batch_count, output_root, device)
    (
        experiment_id,
        dirs,
        _mod,
        data_prep,
        label_encoder,
        all_videos,
        all_labels_int,
        all_histories,
        all_models,
        all_val_accuracies,
        all_val_macro_f1s,
        all_y_true,
        all_y_pred,
    ) = result
    display_name = experiment_display_name(cfg, experiment_id)

    save_accuracy_plots(all_histories, dirs["figures"], display_name)
    cm, error_cm, _per_class_acc = save_confusion_figures(
        labels,
        label_encoder,
        all_y_true,
        all_y_pred,
        display_name,
        len(label_encoder.classes_),
        dirs["figures"],
        dirs["reports"],
    )
    save_graph_analysis(labels, error_cm, dirs["figures"], dirs["reports"], display_name)
    if cfg.get("make_embedding_figures", True):
        save_embedding_figures(cfg, run_settings, data_prep, all_videos, all_labels_int, label_encoder, all_models, device, dirs["figures"], display_name)

    np.save(dirs["stats"] / "confusion_matrix.npy", cm)
    np.save(dirs["stats"] / "error_confusion_matrix.npy", error_cm)
    summary = summarize_experiment(cfg, run_settings, experiment_id, dirs, landmark_type, labels, all_val_accuracies, all_val_macro_f1s)
    append_summary_csv(output_root, summary)
    print(
        f"Summary: {summary['mean_val_accuracy']:.4f} "
        f"+/- {summary['std_val_accuracy']:.4f} acc, "
        f"macro_f1={summary['mean_macro_f1']:.4f} "
        f"+/- {summary['std_macro_f1']:.4f}, 95% CI "
        f"({summary['ci95_low']:.4f}, {summary['ci95_high']:.4f})"
    )
    return summary


def failed_summary(raw_cfg, run_settings, output_root, error):
    cfg = {**DEFAULT_EXPERIMENT, **raw_cfg}
    cfg["pose_source"] = normalize_pose_source(cfg["pose_source"])
    source_key = {
        "mediapipe": "pose_npzs",
        "fmpose3d": "fmpose3d_npzs",
        "sam4d": "sam4d_npzs",
    }.get(cfg["pose_source"], "pose_npzs")
    fallback_landmark_type = build_landmark_type(
        len(cfg.get(source_key, [])),
        cfg["pose_source"],
        cfg["landmark_space"],
        cfg["positions"],
        cfg["angles"],
        f"upose-{cfg['angle_type']}" if cfg["pose_source"] == "mediapipe" and cfg["angles"] else "",
        cfg["velocity"],
        cfg["acceleration"],
        cfg["augmentation"],
    )
    if cfg["body_angles"]:
        fallback_landmark_type = f"{fallback_landmark_type}-body-angles-{cfg.get('body_angle_dims', 'xyz')}"
    experiment_id = build_experiment_id(cfg, fallback_landmark_type)
    summary = {
        "experiment_id": experiment_id,
        "name": experiment_display_name(cfg, experiment_id),
        "status": "failed",
        "error": str(error),
        "model": cfg["model"],
        "pose_source": cfg["pose_source"],
        "landmark_type": fallback_landmark_type,
        "frames": int(cfg["frames"]),
        "stride": int(cfg["stride"]),
        "positions": bool(cfg["positions"]),
        "angles": bool(cfg["angles"]),
        "angle_type": cfg.get("angle_type", ""),
        "velocity": bool(cfg["velocity"]),
        "acceleration": bool(cfg["acceleration"]),
        "augmentation": bool(cfg["augmentation"]),
        "oversampling": bool(cfg.get("oversampling", False)),
        "shared_stratification": bool(cfg.get("shared_stratification", False)),
        "shared_stratification_counts": json.dumps(cfg.get("_shared_stratification_counts", {}), sort_keys=True),
        "body_angles": bool(cfg["body_angles"]),
        "body_angle_dims": cfg.get("body_angle_dims", "xyz"),
        "npzs": npz_stem_tag(cfg),
        "classes": 0,
        "folds": 0,
        "epochs": int(run_settings["epochs"]),
        "n_splits": int(run_settings["n_splits"]),
        "iterations": int(run_settings["iterations"]),
        "batch_size": int(run_settings["batch_size"]),
        "mean_val_accuracy": "",
        "std_val_accuracy": "",
        "mean_macro_f1": "",
        "std_macro_f1": "",
        "ci95_low": "",
        "ci95_high": "",
        "fold_accuracies": "[]",
        "fold_macro_f1s": "[]",
        "output_dir": str(output_root / experiment_id),
    }
    append_summary_csv(output_root, summary)
    return summary


def load_manifest(path):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict) and "experiments" in data:
        base_config = data.get("base_config", {})
        return [{**base_config, **experiment} for experiment in data["experiments"]]
    if isinstance(data, list):
        return data
    raise ValueError("Manifest must be a list or an object with an 'experiments' list.")


def main():
    parser = argparse.ArgumentParser(description="Run uPose PyTorch experiments back to back.")
    parser.add_argument("--manifest", default=str(SCRIPT_DIR / "experiment_grid.sample.json"))
    parser.add_argument("--output-root", default=str(SCRIPT_DIR / "k_folds_models" / "experiment_outputs"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_RUN_SETTINGS["epochs"])
    parser.add_argument("--n-splits", type=int, default=DEFAULT_RUN_SETTINGS["n_splits"])
    parser.add_argument("--iterations", type=int, default=DEFAULT_RUN_SETTINGS["iterations"])
    parser.add_argument("--patience", type=int, default=DEFAULT_RUN_SETTINGS["patience"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_RUN_SETTINGS["batch_size"])
    parser.add_argument("--seed", type=int, default=DEFAULT_RUN_SETTINGS["seed"])
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_settings = {
        "epochs": args.epochs,
        "n_splits": args.n_splits,
        "iterations": args.iterations,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "force_retrain": args.force_retrain,
    }
    print("device:", device)
    print("output_root:", output_root)

    experiments = load_manifest(args.manifest)
    shared_stratification_plan = build_shared_stratification_plan(experiments)
    summaries = []
    for idx, cfg in enumerate(experiments, start=1):
        print(f"\n========== Experiment {idx}/{len(experiments)} ==========")
        try:
            summaries.append(run_experiment(cfg, run_settings, output_root, device, shared_stratification_plan))
        except Exception as exc:
            print(f"Experiment {idx} failed: {exc}")
            summaries.append(failed_summary(cfg, run_settings, output_root, exc))

    print("\nCompleted experiments:")
    for summary in summaries:
        if summary.get("status") == "failed":
            print(f"{summary['experiment_id']}: failed - {summary['error']}")
        else:
            print(
                f"{summary['experiment_id']}: mean={summary['mean_val_accuracy']:.4f}, "
                f"std={summary['std_val_accuracy']:.4f}, "
                f"macro_f1={summary['mean_macro_f1']:.4f}, "
                f"macro_f1_std={summary['std_macro_f1']:.4f}, "
                f"ci=({summary['ci95_low']:.4f}, {summary['ci95_high']:.4f})"
            )
    print("Summary CSV:", output_root / "experiment_summary.csv")


if __name__ == "__main__":
    main()

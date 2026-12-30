import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC

SCRIPT_DIR = Path(__file__).resolve().parent
NOTEBOOKS_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(NOTEBOOKS_ROOT) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_ROOT))

import run_experiments as rex
from helpers.helper_functions import get_clips_np_v


FRAMES = 128
STRIDE = 32
N_SPLITS = 5
FOLD_RANDOM_STATE = 0
SEED = 42
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
FEATURE_SET = "full"
OUTPUT_ROOT = SCRIPT_DIR / "k_folds_models" / "experiment_outputs" / "classical_baselines_128"
SUMMARY_CSV = OUTPUT_ROOT / "baseline_summary.csv"
SUMMARY_JSON = OUTPUT_ROOT / "baseline_summary.json"

SOURCE_CONFIGS = [
    {
        "source": "MediaPipe",
        "model_reference": "Model 9",
        "config": {
            "name": "Model 9",
            "pose_source": "mediapipe",
            "pose_npzs": ["../data/all_videos_pose.npz"],
            "upose_npzs": [],
            "fmpose3d_npzs": ["../data/fmpose3d.npz"],
            "sam4d_npzs": ["../data/sam4d_original.npz"],
            "landmark_space": "world",
            "positions": True,
            "body_angles": True,
            "velocity": True,
            "acceleration": True,
            "augmentation": True,
            "frames": FRAMES,
            "stride": STRIDE,
            "oversampling": True,
        },
    },
    {
        "source": "FMPose3D",
        "model_reference": "Model 13",
        "config": {
            "name": "Model 13",
            "pose_source": "fmpose3d",
            "pose_npzs": ["../data/all_videos_pose.npz"],
            "upose_npzs": [],
            "fmpose3d_npzs": ["../data/fmpose3d.npz"],
            "sam4d_npzs": ["../data/sam4d_original.npz"],
            "positions": True,
            "body_angles": True,
            "velocity": True,
            "acceleration": True,
            "augmentation": True,
            "frames": FRAMES,
            "stride": STRIDE,
            "oversampling": True,
        },
    },
    {
        "source": "SAM4D",
        "model_reference": "Model 17",
        "config": {
            "name": "Model 17",
            "pose_source": "sam4d",
            "pose_npzs": ["../data/all_videos_pose.npz"],
            "upose_npzs": [],
            "fmpose3d_npzs": ["../data/fmpose3d.npz"],
            "sam4d_npzs": ["../data/sam4d_original.npz"],
            "positions": True,
            "body_angles": True,
            "velocity": True,
            "acceleration": True,
            "augmentation": True,
            "frames": FRAMES,
            "stride": STRIDE,
            "oversampling": True,
        },
    },
]


def configure_run(frames=None, stride=None, feature_set=None, n_jobs=None):
    global FRAMES, STRIDE, FEATURE_SET, N_JOBS, OUTPUT_ROOT, SUMMARY_CSV, SUMMARY_JSON
    if frames is not None:
        FRAMES = int(frames)
    if stride is None:
        STRIDE = max(1, FRAMES // 4)
    else:
        STRIDE = int(stride)
    if feature_set is not None:
        FEATURE_SET = feature_set
    if n_jobs is not None:
        N_JOBS = max(1, int(n_jobs))

    if FEATURE_SET == "full":
        output_name = f"classical_baselines_{FRAMES}"
    else:
        output_name = f"classical_baselines_{FRAMES}_{FEATURE_SET}"
    OUTPUT_ROOT = SCRIPT_DIR / "k_folds_models" / "experiment_outputs" / output_name
    SUMMARY_CSV = OUTPUT_ROOT / "baseline_summary.csv"
    SUMMARY_JSON = OUTPUT_ROOT / "baseline_summary.json"
    for entry in SOURCE_CONFIGS:
        entry["config"]["frames"] = FRAMES
        entry["config"]["stride"] = STRIDE
        if FEATURE_SET == "full":
            entry["config"]["positions"] = True
            entry["config"]["body_angles"] = True
            entry["config"]["velocity"] = True
            entry["config"]["acceleration"] = True
            entry["config"]["augmentation"] = True
        elif FEATURE_SET == "positions":
            entry["config"]["positions"] = True
            entry["config"]["body_angles"] = False
            entry["config"]["velocity"] = False
            entry["config"]["acceleration"] = False
            entry["config"]["augmentation"] = False
        else:
            raise ValueError(f"Unknown feature_set={FEATURE_SET!r}; expected 'full' or 'positions'.")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def load_final_source(source_entry, shared_plan):
    cfg = {**rex.DEFAULT_EXPERIMENT, **source_entry["config"]}
    data, labels, _landmark_type, _batch_count = rex.load_dataset(cfg)
    data, labels = rex.apply_shared_stratification(data, labels, shared_plan)

    videos = []
    y = []
    for class_idx, class_videos in enumerate(data):
        videos.extend(class_videos)
        y.extend([class_idx] * len(class_videos))

    return cfg, labels, videos, np.asarray(y, dtype=np.int64)


def build_shared_plan():
    experiments = []
    for entry in SOURCE_CONFIGS:
        experiments.append({**rex.DEFAULT_EXPERIMENT, **entry["config"]})
    return rex.build_shared_stratification_plan(experiments)


def oversample_evenly(x, y):
    y = np.asarray(y, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max())
    indices = []
    for cls in classes:
        cls_idx = np.flatnonzero(y == cls)
        reps = target // len(cls_idx)
        rem = target % len(cls_idx)
        indices.append(np.concatenate([np.tile(cls_idx, reps), cls_idx[:rem]]))
    indices = np.concatenate(indices)
    return x[indices], y[indices]


def standardize_clips(train_clips, val_clips):
    train_clips = train_clips.astype(np.float32, copy=True)
    val_clips = val_clips.astype(np.float32, copy=True)

    feature_count = train_clips.shape[-1]
    train_flat = train_clips.reshape(-1, feature_count)
    mean = train_flat.mean(axis=0)
    std = train_flat.std(axis=0)
    std[std == 0] = 1.0

    train_clips = (train_clips - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    val_clips = (val_clips - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return train_clips, val_clips


def temporal_summary_features(clips):
    means = clips.mean(axis=1)
    stds = clips.std(axis=1)
    mins = clips.min(axis=1)
    maxs = clips.max(axis=1)
    return np.concatenate([means, stds, mins, maxs], axis=1).astype(np.float32)


def flattened_clip_features(clips):
    return clips.reshape(clips.shape[0], -1).astype(np.float32)


def feature_representations():
    return {
        "temporal_summary": ("temporal_summary_mean_std_min_max", temporal_summary_features),
        "flattened": ("flattened_clip", flattened_clip_features),
    }


def classifiers():
    return [
        ("Majority", DummyClassifier(strategy="most_frequent")),
        ("Linear SVM", LinearSVC(class_weight="balanced", max_iter=10000, random_state=SEED)),
        ("RBF SVM", SVC(kernel="rbf", class_weight="balanced", C=10, gamma="scale")),
        ("k-NN", KNeighborsClassifier(n_neighbors=5, weights="distance", metric="minkowski")),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=1,
            ),
        ),
    ]


def run_fold_job(source_entry, videos, y, feature_name, feature_fn, baseline_name, clf_template, fold_idx, train_idx, val_idx):
    train_videos = [videos[int(i)] for i in train_idx]
    train_labels = y[train_idx]
    val_videos = [videos[int(i)] for i in val_idx]
    val_labels = y[val_idx]

    train_clips, train_clip_labels = get_clips_np_v(FRAMES, train_videos, train_labels, stride=STRIDE)
    val_clips, val_clip_labels = get_clips_np_v(FRAMES, val_videos, val_labels, stride=STRIDE)
    train_clips, val_clips = standardize_clips(train_clips, val_clips)

    x_train = feature_fn(train_clips)
    x_val = feature_fn(val_clips)
    x_train, train_clip_labels = oversample_evenly(x_train, train_clip_labels)

    clf = clone(clf_template)
    clf.fit(x_train, train_clip_labels)
    pred = clf.predict(x_val)

    acc = accuracy_score(val_clip_labels, pred)
    macro_f1 = f1_score(val_clip_labels, pred, average="macro", zero_division=0)
    print(
        f"{source_entry['source']} | {feature_name} | {baseline_name} | "
        f"fold {fold_idx}: acc={acc:.4f}, macro_f1={macro_f1:.4f}",
        flush=True,
    )
    return {
        "source": source_entry["source"],
        "model_reference": source_entry["model_reference"],
        "feature_representation": feature_name,
        "baseline": baseline_name,
        "fold_idx": fold_idx,
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
    }


def source_fold_jobs(source_entry, shared_plan, requested_baselines=None, requested_features=None):
    _cfg, _labels, videos, y = load_final_source(source_entry, shared_plan)
    if len(videos) != 395:
        raise ValueError(f"{source_entry['source']} expected 395 shared videos, found {len(videos)}.")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=FOLD_RANDOM_STATE)
    fold_indices = list(skf.split(np.zeros(len(y)), y))
    jobs = []
    for feature_arg, (feature_name, feature_fn) in feature_representations().items():
        if requested_features and feature_arg not in requested_features and feature_name not in requested_features:
            continue
        for baseline_name, clf_template in classifiers():
            if requested_baselines and baseline_name not in requested_baselines:
                continue
            for fold_idx, (train_idx, val_idx) in enumerate(fold_indices, start=1):
                jobs.append((source_entry, videos, y, feature_name, feature_fn, baseline_name, clf_template, fold_idx, train_idx, val_idx))
    return jobs


def summarize_fold_results(fold_results):
    grouped = {}
    for result in fold_results:
        key = (
            result["source"],
            result["model_reference"],
            result["feature_representation"],
            result["baseline"],
        )
        grouped.setdefault(key, []).append(result)

    rows = []
    for (source, model_reference, feature_name, baseline_name), results in grouped.items():
        results = sorted(results, key=lambda item: item["fold_idx"])
        if len(results) != N_SPLITS:
            raise ValueError(f"{source} {feature_name} {baseline_name} produced {len(results)} folds, expected {N_SPLITS}.")
        fold_accs = [item["accuracy"] for item in results]
        fold_f1s = [item["macro_f1"] for item in results]
        row = {
            "source": source,
            "model_reference": model_reference,
            "frames": FRAMES,
            "stride": STRIDE,
            "feature_representation": feature_name,
            "baseline": baseline_name,
            "mean_val_accuracy": float(np.mean(fold_accs)),
            "std_val_accuracy": float(np.std(fold_accs, ddof=1)),
            "mean_macro_f1": float(np.mean(fold_f1s)),
            "std_macro_f1": float(np.std(fold_f1s, ddof=1)),
            "fold_accuracies": json.dumps(fold_accs),
            "fold_macro_f1s": json.dumps(fold_f1s),
        }
        print(
            f"{source} | {feature_name} | {baseline_name} summary: "
            f"acc={row['mean_val_accuracy']:.4f} +/- {row['std_val_accuracy']:.4f}, "
            f"macro_f1={row['mean_macro_f1']:.4f} +/- {row['std_macro_f1']:.4f}",
            flush=True,
        )
        rows.append(row)
    return rows


def write_outputs(rows):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fields = [
        "source",
        "model_reference",
        "frames",
        "stride",
        "feature_representation",
        "baseline",
        "mean_val_accuracy",
        "std_val_accuracy",
        "mean_macro_f1",
        "std_macro_f1",
        "fold_accuracies",
        "fold_macro_f1s",
    ]
    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with SUMMARY_JSON.open("w") as f:
        json.dump(rows, f, indent=2)


def read_existing_rows():
    if not SUMMARY_CSV.exists():
        return []
    with SUMMARY_CSV.open(newline="") as f:
        return list(csv.DictReader(f))


def merge_rows(existing_rows, new_rows):
    merged = {
        (row["source"], row["feature_representation"], row["baseline"]): row
        for row in existing_rows
    }
    for row in new_rows:
        merged[(row["source"], row["feature_representation"], row["baseline"])] = row
    source_order = {entry["source"]: idx for idx, entry in enumerate(SOURCE_CONFIGS)}
    feature_order = {name: idx for idx, name in enumerate(["temporal_summary_mean_std_min_max", "flattened_clip"])}
    baseline_order = {name: idx for idx, (name, _clf) in enumerate(classifiers())}
    return sorted(
        merged.values(),
        key=lambda row: (
            source_order.get(row["source"], 999),
            feature_order.get(row["feature_representation"], 999),
            baseline_order.get(row["baseline"], 999),
        ),
    )


def main():
    frames_arg = None
    stride_arg = None
    feature_set_arg = None
    n_jobs_arg = None
    requested_baselines = set()
    requested_features = set()
    for arg in sys.argv[1:]:
        if arg.startswith("--features="):
            requested_features.update(item.strip() for item in arg.split("=", 1)[1].split(",") if item.strip())
        elif arg.startswith("--frames="):
            frames_arg = int(arg.split("=", 1)[1])
        elif arg.startswith("--stride="):
            stride_arg = int(arg.split("=", 1)[1])
        elif arg.startswith("--feature-set="):
            feature_set_arg = arg.split("=", 1)[1].strip()
        elif arg.startswith("--n-jobs="):
            n_jobs_arg = int(arg.split("=", 1)[1])
        else:
            requested_baselines.add(arg)
    configure_run(frames=frames_arg, stride=stride_arg, feature_set=feature_set_arg, n_jobs=n_jobs_arg)
    set_seed(SEED)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    shared_plan = build_shared_plan()
    total_shared = sum(shared_plan.values())
    print(f"frames: {FRAMES}")
    print(f"stride: {STRIDE}")
    print(f"feature_set: {FEATURE_SET}")
    print(f"output_root: {OUTPUT_ROOT}")
    print(f"shared videos: {total_shared}")
    if total_shared != 395:
        raise ValueError(f"Expected 395 shared videos, found {total_shared}.")

    requested_baselines = requested_baselines or None
    requested_features = requested_features or None
    if requested_baselines:
        print("requested baselines:", ", ".join(sorted(requested_baselines)))
    if requested_features:
        print("requested features:", ", ".join(sorted(requested_features)))

    jobs = []
    for source_entry in SOURCE_CONFIGS:
        jobs.extend(source_fold_jobs(source_entry, shared_plan, requested_baselines, requested_features))
    print(f"parallel jobs: {len(jobs)} with n_jobs={N_JOBS}", flush=True)
    fold_results = Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(run_fold_job)(*job) for job in jobs
    )
    all_rows = summarize_fold_results(fold_results)

    if requested_baselines or requested_features:
        all_rows = merge_rows(read_existing_rows(), all_rows)
    write_outputs(all_rows)
    print(SUMMARY_CSV)
    print(SUMMARY_JSON)


if __name__ == "__main__":
    main()

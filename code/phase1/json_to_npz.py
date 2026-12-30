"""Build the training files from the pose JSON files of the dataset.

The training code reads one file per pose tracker. This script creates them, and the list of
videos, in data/. Run it once, before any other script:
    python json_to_npz.py

It expects the poses in data/phase1/ of this repository:
    videos.csv                          the videos, in the order used for the folds
    <dance>/<id>/mediapipe/pose.json
    <dance>/<id>/fmpose3d/pose.json
    <dance>/<id>/sam4d/pose.json
Use --poses if they are somewhere else.

The folders are in lower case. The training files keep the spelling of videos.csv (such as SWO),
because the folds depend on the alphabetical order of these names.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACKERS = ("mediapipe", "fmpose3d", "sam4d")
FILES = {"mediapipe": "all_videos_pose_trimmed.npz", "fmpose3d": "fmpose3d_corrected_trimmed.npz",
         "sam4d": "sam4d_original_trimmed_ordered.npz"}   # the names used by the training code
VIDEOS = "fmpose3d_corrected_videos.csv"


def as_frames(data, valid=None):
    """One float32 array per frame, or None if the tracker found nobody in that frame."""
    frames = np.empty(len(data), dtype=object)
    for i, frame in enumerate(data):
        if frame is not None and (valid is None or valid[i]):
            frames[i] = np.array(frame, dtype=np.float32)
    return frames


def read_poses(path, tracker):
    """{ending of the name in the training file: frames} for one JSON file."""
    with open(path, encoding="utf-8") as f:
        arrays = json.load(f)["arrays"]
    if tracker == "mediapipe":
        return {"_normalized": as_frames(arrays["normalized"]["data"]),
                "_world": as_frames(arrays["world"]["data"])}
    if tracker == "fmpose3d":
        return {"": as_frames(arrays["frames"]["data"])}
    return {"": as_frames(arrays["pred_keypoints_3d"]["data"], arrays["valid"]["data"])}


def pose_path(folder, row, tracker):
    return folder / row["dance"].lower() / row["id"] / tracker / "pose.json"


def read_video(job):
    folder, row = job
    poses = {t: read_poses(pose_path(folder, row, t), t) for t in TRACKERS}
    for tracker, parts in poses.items():
        for frames in parts.values():
            if len(frames) != int(row["frames_" + tracker]):
                raise ValueError(f"{row['dance']}/{row['id']}/{tracker} has {len(frames)} frames, but "
                                 f"videos.csv lists {row['frames_' + tracker]}")
    return poses


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", type=Path, default=HERE.parents[1] / "data" / "phase1")
    ap.add_argument("--output", type=Path, default=HERE / "data")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    table = args.poses / "videos.csv"
    if not table.is_file():
        sys.exit(f"ERROR: {table} not found. Use --poses to give the folder of the poses.")
    with open(table, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [str(p) for r in rows for t in TRACKERS
               if not (p := pose_path(args.poses, r, t)).is_file()]
    if missing:
        sys.exit(f"ERROR: {len(missing)} pose files are missing, for example:\n  " + "\n  ".join(missing[:5]))
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = [args.output / name for name in (*FILES.values(), VIDEOS)]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        sys.exit("ERROR: these files already exist. Delete them first to build them again:\n  "
                 + "\n  ".join(existing))

    print(f"Reading {len(rows)} videos from {args.poses}", flush=True)
    columns = {t: {} for t in TRACKERS}
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (row, poses) in enumerate(zip(rows, pool.map(read_video, [(args.poses, r) for r in rows])), 1):
            for tracker, parts in poses.items():
                for ending, frames in parts.items():
                    videos = columns[tracker].setdefault(row["dance"] + ending, [])
                    if len(videos) != int(row["position"]):   # the folds depend on the order
                        sys.exit(f"ERROR: videos.csv is not in order at {row['dance']}/{row['id']}")
                    videos.append(frames)
            if n % 50 == 0 or n == len(rows):
                print(f"  {n} of {len(rows)}", flush=True)

    print("Saving...", flush=True)
    for tracker, name in FILES.items():
        final = {}
        for key, videos in columns[tracker].items():
            final[key] = np.empty(len(videos), dtype=object)
            for i, frames in enumerate(videos):
                final[key][i] = frames
        np.savez_compressed(args.output / (name + ".partial.npz"), **final)
        os.replace(args.output / (name + ".partial.npz"), args.output / name)
        print(f"  {args.output / name}")
    with open(args.output / VIDEOS, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["dance", "position", "video", "sure"])   # every match in videos.csv is confirmed
        out.writerows([r["dance"], r["position"], r["video"], "yes"] for r in rows)
    print(f"  {args.output / VIDEOS}\nDone.")


if __name__ == "__main__":
    main()

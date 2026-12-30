"""Train the paper's 17 models and the classical baselines on the corrected pose files.

It uses the project's own code and settings (run_experiments.py, experiment_grid.sample.json,
run_classical_baselines.py). Only the input files and the output folder are different.
No existing file is changed; everything is written to one new folder.

First a short test, then the full run:
    python retrain_corrected.py --test
    python retrain_corrected.py

If the full run stops, start it again with the same command: finished models are kept.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import run_classical_baselines as baselines
import run_experiments as rex

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RESULTS = HERE / "k_folds_models" / "outputs"     # ignored by git, like the old results
FILES = {"pose_npzs": DATA / "all_videos_pose_trimmed.npz",
         "fmpose3d_npzs": DATA / "fmpose3d_corrected_trimmed.npz",
         "sam4d_npzs": DATA / "sam4d_original_trimmed_ordered.npz"}
VIDEOS = DATA / "fmpose3d_corrected_videos.csv"   # which video is at which position
VIDEO_COUNT = 395
MAX_LENGTH_GAP = 30     # frames; the tools can disagree slightly about the length
PAPER_BASELINES = ["Majority", "Linear SVM", "RBF SVM", "Random Forest"]


def lengths(path, ending=""):
    """{dance: number of frames of each video}, in the order of the file."""
    with np.load(path, allow_pickle=True) as z:
        return {k[:len(k) - len(ending)]: [len(v) for v in z[k]] for k in z.files if k.endswith(ending)}


def check_inputs():
    """Stop unless the three files hold the same videos per dance. Returns the video names."""
    missing = [str(p) for p in (*FILES.values(), VIDEOS) if not p.is_file()]
    if missing:
        sys.exit("ERROR: missing files:\n  " + "\n  ".join(missing))
    media = lengths(FILES["pose_npzs"], "_world")
    fmpose, sam = lengths(FILES["fmpose3d_npzs"]), lengths(FILES["sam4d_npzs"])
    names = {}
    with open(VIDEOS, newline="") as f:
        for r in csv.DictReader(f):
            if r["sure"] != "yes":
                sys.exit(f"ERROR: this video was not matched with certainty: {r}")
            names.setdefault(r["dance"], {})[int(r["position"])] = r["video"]
    names = {d: [v[i] for i in range(len(v))] for d, v in names.items()}
    counts = [{d: len(v) for d, v in x.items()} for x in (media, fmpose, sam, names)]
    if any(c != counts[0] for c in counts) or sum(counts[0].values()) != VIDEO_COUNT:
        sys.exit(f"ERROR: the files do not hold the same {VIDEO_COUNT} videos: {counts}")
    print(f"Pose files: {VIDEO_COUNT} videos each, {len(media)} dances")
    for name, x in (("MediaPipe", media), ("FMPose3D", fmpose), ("SAM4D", sam)):
        gaps = [abs(a - b) for d in media for a, b in zip(media[d], x[d])]
        print(f"  {name:10}{sum(map(sum, x.values())):7} frames | videos whose length differs from "
              f"MediaPipe: {sum(g > 0 for g in gaps)} (largest difference {max(gaps)} frames)")
        if max(gaps) > MAX_LENGTH_GAP:
            sys.exit("ERROR: the videos do not seem to be in the same order.")
    return names


def save_folds(names, output):
    """The split used by every model and baseline, with the video names."""
    dances = sorted(names, key=rex.norm_label)
    rows = [(d, i, v) for d in dances for i, v in enumerate(names[d])]
    labels = [dances.index(d) for d, _, _ in rows]
    fold = np.zeros(len(rows), int)
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (_, held_out) in enumerate(split.split(np.zeros(len(rows)), labels), 1):
        fold[held_out] = k
    with open(output / "folds.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["dance", "position", "video", "validation_fold"])
        out.writerows([*r, int(k)] for r, k in zip(rows, fold))


def experiments():
    paths = {k: [str(p)] for k, p in FILES.items()}
    grid = [{**e, **paths} for e in rex.load_manifest(HERE / "experiment_grid.sample.json")]
    if [e["name"] for e in grid] != [f"Model {i}" for i in range(1, 18)]:
        sys.exit("ERROR: experiment_grid.sample.json does not hold Models 1 to 17.")
    if not all(e["oversampling"] and e["stride"] * 4 == e["frames"] for e in grid):
        sys.exit("ERROR: the settings in experiment_grid.sample.json differ from the paper.")
    return grid


def train(grid, output, epochs):
    device = rex.torch.device("cuda" if rex.torch.cuda.is_available() else "cpu")
    print("Training on:", device, flush=True)
    if device.type != "cuda":
        sys.exit("ERROR: the GPU was not found.")
    settings = {**rex.DEFAULT_RUN_SETTINGS, "epochs": epochs}
    plan = rex.build_shared_stratification_plan(grid)
    done = []
    for e in grid:
        print(f"\n========== {e['name']} ==========", flush=True)
        done.append(rex.run_experiment(e, settings, output, device, plan))
    return done


def run_baselines(output, names):
    for entry in baselines.SOURCE_CONFIGS:
        entry["config"].update({k: [str(p)] for k, p in FILES.items()})
    original = baselines.configure_run

    def configure(**options):   # the original always writes to the folder of the old results
        original(**options)
        baselines.OUTPUT_ROOT = output / baselines.OUTPUT_ROOT.name
        baselines.SUMMARY_CSV = baselines.OUTPUT_ROOT / "baseline_summary.csv"
        baselines.SUMMARY_JSON = baselines.OUTPUT_ROOT / "baseline_summary.json"

    baselines.configure_run = configure
    sys.argv = ["run_classical_baselines.py", "--features=temporal_summary", *names]
    baselines.main()
    with open(baselines.SUMMARY_CSV, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true",
                    help="two epochs of Models 9, 13 and 17 and the simplest baseline, to find problems early")
    args = ap.parse_args()
    output = RESULTS / ("corrected_test" if args.test else "corrected")
    names = check_inputs()
    grid = experiments()
    if args.test:
        if output.exists():
            shutil.rmtree(output)   # only this script writes to the test folder
        grid = [e for e in grid if e["name"] in ("Model 9", "Model 13", "Model 17")]
    output.mkdir(parents=True, exist_ok=True)
    save_folds(names, output)
    with open(output / "settings.json", "w") as f:
        json.dump({"experiments": grid, "run": rex.DEFAULT_RUN_SETTINGS}, f, indent=2)

    models = train(grid, output, 2 if args.test else rex.DEFAULT_RUN_SETTINGS["epochs"])
    simple = run_baselines(output, ["Majority"] if args.test else PAPER_BASELINES)

    def show(r):
        return "  ".join(f"{100 * float(r['mean_' + m]):6.2f} ({100 * float(r['std_' + m]):.2f})"
                         for m in ("val_accuracy", "macro_f1"))
    title = "TEST RESULTS (two epochs only, not for the paper)" if args.test else "RESULTS"
    print(f"\n{title}\n{'':26}accuracy        macro F1")
    for r in models:
        print(f"{r['name']:10}{r['pose_source']:10}{r['frames']:4}  {show(r)}")
    for r in simple:
        print(f"{r['source']:10}{r['baseline']:14}  {show(r)}")
    print("\nDone:", output)


if __name__ == "__main__":
    main()

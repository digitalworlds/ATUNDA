"""Clip length and frame rate, on the same videos.

Models 6 to 9 (MediaPipe; 32, 64, 96 and 128 frames) are trained twice:
  original  The videos as recorded: 313 at 30 fps and 82 at 60 fps.
  30fps     Every second frame of the 60 fps videos is used, and their velocity and acceleration
            are computed again. A clip then lasts equally long in every video.

All settings are trained and scored on the same 373 videos, those that are long enough for a
128-frame clip in both versions.

Sampling-rate test: every trained model is also given the other version of the 60 fps videos.
The performance is the same; only the number of frames per second is different.

The paper's five folds are used. One tenth of the training videos is set aside for early
stopping, and the scored videos are used only once, after the training has finished.
At 30 fps there are fewer clips, so the training set is repeated within an epoch until the
number of training steps is the same as for the original videos.

It uses the project's own code. No existing file is changed; everything is written to one new folder.

Run retrain_corrected.py before this script.
First a short test, then the full run:
    python clip_length_frame_rate.py --test
    python clip_length_frame_rate.py

If the full run stops, start it again with the same command: finished rounds are kept.
"""
import argparse
import csv
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import run_experiments as rex
from unseen_dancers import RESULTS, hold_back, load_videos, vote

RATES = Path(__file__).resolve().parent / "frame_rates.csv"
VERSIONS = ["original", "30fps"]
LENGTHS = [32, 64, 96, 128]
REPEATS = 3
FAST = 82       # videos recorded at 60 fps
SCORED = 373


def clip_count(x, frames):
    return max(0, (len(x) - frames) // (frames // 4) + 1)


def halve(x):
    """Every second frame. Velocity and acceleration are computed again, as in run_experiments.py."""
    n = x.shape[1] // 3
    base = x[::2, :n]
    d1 = np.pad(np.diff(base, axis=0), ((1, 0), (0, 0)))
    d2 = np.pad(np.diff(d1, axis=0), ((1, 0), (0, 0)))
    return np.concatenate([base, d1, d2], axis=1).astype(np.float32)


def load():
    cfg, videos = load_videos()
    if not (cfg["velocity"] and cfg["acceleration"]):
        sys.exit("ERROR: Model 9 should use velocity and acceleration.")
    if not RATES.is_file():
        sys.exit(f"ERROR: missing file: {RATES}")
    with open(RATES, newline="") as f:
        rates = {(rex.camera_ready_label(r["folder"]), r["video"]): int(r["fps"]) for r in csv.DictReader(f)}
    for v in videos:
        v["fps"] = rates.pop((v["move"], v["video"]), None)
        if v["fps"] not in (30, 60):
            sys.exit(f"ERROR: no frame rate for {v['move']}/{v['video']}")
        x = v.pop("x")
        n = x.shape[1] // 3
        d1 = np.pad(np.diff(x[:, :n], axis=0), ((1, 0), (0, 0)))
        assert np.array_equal(d1, x[:, n:2 * n]), "the features are not in the expected order"
        v["original"] = x
        v["30fps"] = halve(x) if v["fps"] == 60 else x
    videos = [v for v in videos if min(len(v[s]) for s in VERSIONS) >= max(LENGTHS)]
    if rates or len(videos) != SCORED or sum(v["fps"] == 60 for v in videos) != FAST:
        sys.exit(f"ERROR: expected {SCORED} videos, {FAST} of them at 60 fps, but found {len(videos)} "
                 f"and {sum(v['fps'] == 60 for v in videos)}.")
    return cfg, videos


def steps_per_epoch(videos, train, version, frames, batch_size):
    """Batches per epoch after even oversampling; the last incomplete batch is dropped."""
    total = {}
    for i in train:
        total[videos[i]["y"]] = total.get(videos[i]["y"], 0) + clip_count(videos[i][version], frames)
    return len(total) * max(total.values()) // batch_size


def train_model(cfg, videos, version, frames, train, stop, test, epochs, seed, device):
    """The training loop of run_experiments.py. Returns the clip predictions for each scored video,
    and for the other version of the scored 60 fps videos."""
    torch = rex.torch
    rex.set_seed(seed)
    cfg = {**cfg, "frames": frames, "stride": frames // 4}
    name = cfg["model"]
    mod = importlib.import_module(f"upose.k_folds_models.{name}.{name}_torch")
    prep = importlib.import_module(f"upose.k_folds_models.{name}.{name}_prep_data_torch")
    model = rex.get_model(mod, len({v["y"] for v in videos}), cfg)[0].to(device)

    other = VERSIONS[1 - VERSIONS.index(version)]
    fast = [i for i in test if videos[i]["fps"] == 60]
    held = [(i, version) for i in stop + test] + [(i, other) for i in fast]
    counts = [clip_count(videos[i][s], frames) for i, s in held]
    # Both sets are scaled with the training videos only.
    loader, held_out = prep.prep_data(
        [videos[i][version] for i in train], [videos[i]["y"] for i in train],
        [videos[i][s] for i, s in held], [videos[i]["y"] for i, _ in held],
        num_frames=frames, batch_size=cfg["batch_size"], stride=cfg["stride"],
        oversampling=cfg["oversampling"])
    x, y = held_out.dataset.x, held_out.dataset.y
    assert y.tolist() == [videos[i]["y"] for (i, _), c in zip(held, counts) for _ in range(c)]
    n = sum(counts[:len(stop)])
    assert len(loader) == steps_per_epoch(videos, train, version, frames, cfg["batch_size"])
    steps = steps_per_epoch(videos, train, "original", frames, cfg["batch_size"])

    def batches():
        done = 0
        while done < steps:
            for b in loader:
                yield b
                done += 1
                if done == steps:
                    return

    def predict(part):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(b.to(device)).argmax(1).cpu() for b in part.split(cfg["batch_size"])])

    loss_fn = rex.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
    stopper = rex.EarlyStopper(patience=int(cfg["patience"]))
    for epoch in range(epochs):
        model.train()
        for xb, yb in batches():
            xb, yb = xb.to(device), yb.to(device).long()
            if cfg["augmentation"]:
                rex.augment_gpu(xb, noise_std=0.02, noise_p=0.5, scale_range=(0.9, 1.1), scale_p=0.5)
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb), yb).backward()
            optimizer.step()
        if stopper.step(val_acc=(predict(x[:n]) == y[:n]).float().mean().item(), epoch=epoch, model=model):
            break
    stopper.restore_best(model)

    rest, parts = predict(x[n:]).tolist(), []
    for c in counts[len(stop):]:
        parts.append(rest[:c])
        rest = rest[c:]
    assert not rest
    return {"best_epoch": stopper.best_epoch + 1, "steps": steps, "scored": test, "fast": fast,
            "same": parts[:len(test)], "other": parts[len(test):]}


def run(cfg, videos, folds, lengths, repeats, epochs, output, device):
    """{(version, frames, repeat): ({video: clips}, {60 fps video: clips of the other version})}"""
    results = {}
    jobs = [(r, n, s, f) for r in range(repeats) for n in reversed(lengths) for s in VERSIONS for f in folds]
    for count, (repeat, frames, version, fold) in enumerate(jobs, 1):
        train = [i for i, v in enumerate(videos) if v["fold"] != fold]
        test = [i for i, v in enumerate(videos) if v["fold"] == fold]
        path = output / "rounds" / f"{version}_{frames}_fold{fold}_{repeat}.json"
        if path.exists():
            with open(path) as f:
                saved = json.load(f)
        else:
            fit, stop = hold_back(train, videos, repeat)
            saved = train_model(cfg, videos, version, frames, fit, stop, test, epochs,
                                int(cfg["seed"]) + repeat, device)
            part = path.with_suffix(".partial")
            with open(part, "w") as f:
                json.dump(saved, f)
            os.replace(part, path)
        if saved["scored"] != test:
            sys.exit(f"ERROR: {path} belongs to another split. Move the folder {output} away first.")
        same, other = results.setdefault((version, frames, repeat), ({}, {}))
        same.update(zip(test, saved["same"]))
        other.update(zip(saved["fast"], saved["other"]))
        right = sum(vote(same[i]) == videos[i]["y"] for i in test)
        print(f"[{count}/{len(jobs)}] repeat {repeat + 1}  {frames:3} frames  {version:8}  fold {fold}  "
              f"correct videos: {right} of {len(test)}  (best epoch {saved['best_epoch']})", flush=True)
    return results


def scores(videos, predictions):
    """Accuracy and macro F1 in percent, over the videos and over their clips."""
    both = []
    for clip_level in (False, True):
        t = [videos[i]["y"] for i, p in predictions.items() for _ in (p if clip_level else [0])]
        q = [c for p in predictions.values() for c in (p if clip_level else [vote(p)])]
        both += [100 * np.mean(np.array(t) == np.array(q)),
                 100 * f1_score(t, q, labels=sorted(set(t)), average="macro", zero_division=0)]
    return both


def report(videos, results, lengths, repeats, output, title):
    print(f"\n{title}\nMean of {repeats} repeats (standard deviation between repeats)")
    print(f"{'':10}{'frames':>7}{'seconds':>12}{'clips':>7}{'video accuracy':>16}{'video macro F1':>16}"
          f"{'clip accuracy':>16}{'clip macro F1':>16}")
    rows = []
    for s in VERSIONS:
        for n in lengths:
            a = np.array([scores(videos, results[s, n, r][0]) for r in range(repeats)])
            sd = a.std(axis=0, ddof=1) if repeats > 1 else np.zeros(4)
            clips = sum(len(p) for p in results[s, n, 0][0].values())
            seconds = f"{n / 60:.1f} or {n / 30:.1f}" if s == "original" else f"{n / 30:.1f}"
            print(f"{s:10}{n:>7}{seconds:>12}{clips:>7}"
                  + "".join(f"{f'{m:.2f} ({d:.2f})':>16}" for m, d in zip(a.mean(0), sd)))
            rows.append([s, n, clips, *a.mean(0).round(4), *sd.round(4)])
    names = ["video_accuracy", "video_macro_f1", "clip_accuracy", "clip_macro_f1"]
    with open(output / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([["trained_on", "frames", "clips", *names, *(n + "_sd" for n in names)], *rows])

    def right(s, n, part, keep):
        return sum(vote(p) == videos[i]["y"] for r in range(repeats)
                   for i, p in results[s, n, r][part].items() if keep(videos[i])) / repeats

    moves = list(dict.fromkeys(v["move"] for v in videos))
    scored = results[VERSIONS[0], lengths[0], 0][0]
    head = "".join(f"{f'{s} {n}':>14}" for s in VERSIONS for n in lengths)
    print(f"\nCorrect videos per move (mean of the repeats)\n{'':10}{'videos':>7}{head}")
    for m in moves:
        print(f"{m:10}{sum(videos[i]['move'] == m for i in scored):>7}" + "".join(
            f"{right(s, n, 0, lambda v: v['move'] == m):>14.1f}" for s in VERSIONS for n in lengths))

    fast = [i for i in scored if videos[i]["fps"] == 60]
    print(f"\nSampling-rate test: correct among the {len(fast)} scored videos recorded at 60 fps")
    print("(first in the version used for the training, then in the other version)")
    groups = [m for m in moves if any(videos[i]["move"] == m for i in fast)]
    print(f"{'trained on':12}{'frames':>7}" + "".join(
        f"{f'{g} ({c})':>18}" for g, c in [("All", len(fast)),
                                         *((m, sum(videos[i]['move'] == m for i in fast)) for m in groups)]))
    for s in VERSIONS:
        for n in lengths:
            line = ""
            for g in [None, *groups]:
                keep = lambda v: v["fps"] == 60 and g in (None, v["move"])
                line += f"{f'{right(s, n, 0, keep):.1f} -> {right(s, n, 1, keep):.1f}':>18}"
            print(f"{s:12}{n:>7}{line}")

    move = {v["y"]: v["move"] for v in videos}
    with open(output / "predictions.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["trained_on", "frames", "repeat", "scored_version", "move", "video", "fps", "fold",
                      "predicted", "clip_predictions"])
        for (s, n, r), parts in results.items():
            for version, predictions in zip((s, VERSIONS[1 - VERSIONS.index(s)]), parts):
                for i, p in predictions.items():
                    v = videos[i]
                    out.writerow([s, n, r + 1, version, v["move"], v["video"], v["fps"], v["fold"],
                                  move[vote(p)], "|".join(move[c] for c in p)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true",
                    help="two epochs, one fold and two clip lengths, to find problems early")
    args = ap.parse_args()
    device = rex.torch.device("cuda" if rex.torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.test:
        sys.exit("ERROR: the GPU was not found.")

    cfg, videos = load()
    print(f"\nVideos: {len(videos)} in every setting, {sum(v['fps'] == 60 for v in videos)} recorded at 60 fps, "
          f"{len({v['y'] for v in videos})} moves")
    print("Training on:", device, flush=True)
    output = RESULTS / ("clip_length_frame_rate_test" if args.test else "clip_length_frame_rate")
    folds = [1] if args.test else sorted({v["fold"] for v in videos})
    lengths = [64, 128] if args.test else LENGTHS
    repeats, epochs = (1, 2) if args.test else (REPEATS, int(cfg["epochs"]))
    if args.test and output.exists():
        shutil.rmtree(output)   # only this script writes to the test folder
    (output / "rounds").mkdir(parents=True, exist_ok=True)
    results = run(cfg, videos, folds, lengths, repeats, epochs, output, device)
    report(videos, results, lengths, repeats, output,
           "TEST RESULTS (two epochs only, not for the paper)" if args.test else "RESULTS")
    print("\nDone:", output)


if __name__ == "__main__":
    main()

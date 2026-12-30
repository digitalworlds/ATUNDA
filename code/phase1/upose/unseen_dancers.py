"""Test Model 9 and the random forest on dancers they have never seen.

Two splits are scored on exactly the same videos, so that they can be compared:
  unseen    17 rounds, one per dancer. Every video that shows this dancer is left out of the
            training, and the videos where the dancer performs alone are scored.
  familiar  The paper's five folds (folds.csv). Other videos of the same dancer can be in the
            training set.

Videos with several dancers are used only for training, and only in the rounds where none of
their dancers is being tested. They are never scored, in either split.

One tenth of the training videos is set aside for early stopping. The scored videos are used
only once, after the training has finished. Both methods learn from the same videos.

It uses the project's own code and the Model 9 settings of retrain_corrected.py. No existing
file is changed; everything is written to one new folder.

Run retrain_corrected.py before this script. First a short test, then the full run:
    python unseen_dancers.py --test
    python unseen_dancers.py

If the full run stops, start it again with the same command: finished rounds are kept.
"""
import argparse
import csv
import importlib
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

import run_classical_baselines as baselines
import run_experiments as rex

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "k_folds_models" / "outputs"
CORRECTED = RESULTS / "corrected"               # written by retrain_corrected.py
DANCERS = HERE / "dancers_by_video.csv"
VIDEO_COUNT = 395
REPEATS = 3
METHODS = ["Model 9", "Random Forest"]
SPLITS = ["familiar", "unseen"]


def load_videos():
    """Model 9's input, with the name, dancers and fold of every video."""
    for p in (CORRECTED / "settings.json", CORRECTED / "folds.csv", DANCERS):
        if not p.is_file():
            sys.exit(f"ERROR: missing file: {p}")
    with open(CORRECTED / "settings.json") as f:
        saved = json.load(f)
    cfg = next(e for e in saved["experiments"] if e["name"] == "Model 9")
    cfg = {**rex.DEFAULT_EXPERIMENT, **cfg, **saved["run"]}
    with open(CORRECTED / "folds.csv", newline="") as f:
        place = {(rex.norm_label(r["dance"]), int(r["position"])): r for r in csv.DictReader(f)}
    with open(DANCERS, newline="", encoding="utf-8-sig") as f:
        dancers = {(r["folder"], r["video"]): r["dancers_left_to_right"].split(", ")
                   for r in csv.DictReader(f)}

    data, labels, _, _ = rex.load_dataset(cfg)
    videos = []
    for k, (label, group) in enumerate(zip(labels, data)):
        for i, x in enumerate(group):
            row = place.pop((rex.norm_label(label), i), None)
            if row is None:
                sys.exit(f"ERROR: {label} position {i} is not in folds.csv")
            who = dancers.pop((row["dance"], Path(row["video"]).stem), None)
            if not who or not all(who):
                sys.exit(f"ERROR: no dancer listed for {row['dance']}/{row['video']}")
            clips = max(0, (len(x) - cfg["frames"]) // cfg["stride"] + 1)
            videos.append({"x": x, "y": k, "move": rex.camera_ready_label(label), "video": row["video"],
                           "dancers": who, "fold": int(row["validation_fold"]), "clips": clips})
    if place or dancers or len(videos) != VIDEO_COUNT:
        sys.exit(f"ERROR: the lists do not hold the same {VIDEO_COUNT} videos.")
    return cfg, videos


def make_rounds(videos):
    """[(split, name, training videos, scored videos)]. Videos too short for a clip are left out."""
    usable = [i for i, v in enumerate(videos) if v["clips"]]
    alone = [i for i in usable if len(videos[i]["dancers"]) == 1]
    people = sorted({d for v in videos for d in v["dancers"]}, key=lambda d: int(d[1:]))
    rounds = []
    for f in sorted({v["fold"] for v in videos}):
        rounds.append(("familiar", f"fold{f}", [i for i in usable if videos[i]["fold"] != f],
                       [i for i in alone if videos[i]["fold"] == f]))
    for d in people:
        rounds.append(("unseen", d, [i for i in usable if d not in videos[i]["dancers"]],
                       [i for i in alone if videos[i]["dancers"] == [d]]))
    rounds = [r for r in rounds if r[3]]

    moves = {v["y"] for v in videos}
    for split, name, train, test in rounds:
        assert not set(train) & set(test)
        assert {videos[i]["y"] for i in train} == moves, f"{name}: a move has no training video"
        if split == "unseen":
            assert not any(name in videos[i]["dancers"] for i in train)
    for split in SPLITS:
        scored = sorted(i for r in rounds if r[0] == split for i in r[3])
        assert scored == alone, f"{split}: not every video is scored exactly once"
    return rounds, alone, people


def hold_back(train, videos, repeat):
    """One tenth of the training videos, for early stopping."""
    y = [videos[i]["y"] for i in train]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # Bante has fewer than ten videos
        keep, stop = next(StratifiedKFold(10, shuffle=True, random_state=repeat).split(y, y))
    return [train[i] for i in keep], [train[i] for i in stop]


def train_model9(cfg, videos, train, stop, test, epochs, seed, device):
    """The training loop of run_experiments.py. Returns the predictions for the clips of `test`."""
    torch = rex.torch
    rex.set_seed(seed)
    name = cfg["model"]
    mod = importlib.import_module(f"upose.k_folds_models.{name}.{name}_torch")
    prep = importlib.import_module(f"upose.k_folds_models.{name}.{name}_prep_data_torch")
    model = rex.get_model(mod, len({v["y"] for v in videos}), cfg)[0].to(device)

    def pick(indices):
        return [videos[i]["x"] for i in indices], [videos[i]["y"] for i in indices]

    # Both sets are scaled with the training videos only. They are separated again below.
    loader, held_out = prep.prep_data(*pick(train), *pick(stop + test), num_frames=cfg["frames"],
                                      batch_size=cfg["batch_size"], stride=cfg["stride"],
                                      oversampling=cfg["oversampling"])
    x, y = held_out.dataset.x, held_out.dataset.y
    n = sum(videos[i]["clips"] for i in stop)
    assert y.tolist() == [videos[i]["y"] for i in stop + test for _ in range(videos[i]["clips"])]

    def predict(part):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(b.to(device)).argmax(1).cpu() for b in part.split(cfg["batch_size"])])

    loss_fn = rex.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
    stopper = rex.EarlyStopper(patience=int(cfg["patience"]))
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device).long()
            if cfg["augmentation"]:
                rex.augment_gpu(xb, noise_std=0.02, noise_p=0.5, scale_range=(0.9, 1.1), scale_p=0.5)
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb), yb).backward()
            optimizer.step()
        if stopper.step(val_acc=(predict(x[:n]) == y[:n]).float().mean().item(), epoch=epoch, model=model):
            break
    stopper.restore_best(model)
    return predict(x[n:]).tolist(), stopper.best_epoch + 1


def train_forest(cfg, videos, train, test, seed):
    """The random forest of run_classical_baselines.py."""
    def clips(indices):
        return baselines.get_clips_np_v(cfg["frames"], [videos[i]["x"] for i in indices],
                                        np.array([videos[i]["y"] for i in indices]), stride=cfg["stride"])
    (a, ya), (b, yb) = clips(train), clips(test)
    a, b = baselines.standardize_clips(a, b)
    assert np.ravel(yb).tolist() == [videos[i]["y"] for i in test for _ in range(videos[i]["clips"])]
    xa, ya = baselines.oversample_evenly(baselines.temporal_summary_features(a), np.ravel(ya))
    forest = clone(dict(baselines.classifiers())["Random Forest"])
    forest.set_params(random_state=seed, n_jobs=baselines.N_JOBS)
    return forest.fit(xa, ya).predict(baselines.temporal_summary_features(b)).tolist()


def vote(clips):
    """Majority of the clips; a tie goes to the move predicted first, as in the paper."""
    return max(dict.fromkeys(clips), key=clips.count)


def run(cfg, videos, rounds, repeats, epochs, output, device):
    """{(method, split, repeat): {video index: clip predictions}}"""
    results = {}
    total = len(rounds) * repeats
    for count, (repeat, (split, name, train, test)) in enumerate(
            ((r, x) for r in range(repeats) for x in rounds), 1):
        path = output / "rounds" / f"{split}_{name}_{repeat}.json"
        if path.exists():
            with open(path) as f:
                saved = json.load(f)
        else:
            fit, stop = hold_back(train, videos, repeat)
            seed = int(cfg["seed"]) + repeat
            net, epoch = train_model9(cfg, videos, fit, stop, test, epochs, seed, device)
            forest = train_forest(cfg, videos, fit, test, seed)
            saved = {"scored": test, "best_epoch": epoch, "Model 9": net, "Random Forest": forest}
            part = path.with_suffix(".partial")
            with open(part, "w") as f:
                json.dump(saved, f)
            os.replace(part, path)
        if saved["scored"] != test:
            sys.exit(f"ERROR: {path} belongs to another split. Move the folder {output} away first.")
        text = []
        for method in METHODS:
            rest = list(saved[method])
            assert len(rest) == sum(videos[i]["clips"] for i in test)
            into = results.setdefault((method, split, repeat), {})
            for i in test:
                into[i], rest = rest[:videos[i]["clips"]], rest[videos[i]["clips"]:]
            text.append(f"{method} {sum(vote(into[i]) == videos[i]['y'] for i in test)}")
        print(f"[{count}/{total}] repeat {repeat + 1}  {split:8} {name:5} correct videos of "
              f"{len(test):2}: {', '.join(text)}  (best epoch {saved['best_epoch']})", flush=True)
    return results


def scores(videos, predictions):
    """Accuracy and macro F1 in percent, over all scored videos and over all their clips."""
    both = []
    for clip_level in (False, True):
        t = [videos[i]["y"] for i, p in predictions.items() for _ in (p if clip_level else [0])]
        q = [c for p in predictions.values() for c in (p if clip_level else [vote(p)])]
        both += [100 * np.mean(np.array(t) == np.array(q)),
                 100 * f1_score(t, q, labels=sorted(set(t)), average="macro", zero_division=0)]
    return both


def report(videos, results, repeats, people, output, title):
    print(f"\n{title}\nMean of {repeats} repeats (standard deviation between repeats)")
    print(f"{'':25}{'video accuracy':>16}{'video macro F1':>16}{'clip accuracy':>16}{'clip macro F1':>16}")
    rows = []
    for method in METHODS:
        for split in SPLITS:
            s = np.array([scores(videos, results[method, split, r]) for r in range(repeats)])
            sd = s.std(axis=0, ddof=1) if repeats > 1 else np.zeros(4)
            print(f"{method:15}{split:10}" + "".join(f"{f'{m:.2f} ({d:.2f})':>16}" for m, d in zip(s.mean(0), sd)))
            rows.append([method, split, *s.mean(0).round(4), *sd.round(4)])
    names = ["video_accuracy", "video_macro_f1", "clip_accuracy", "clip_macro_f1"]
    with open(output / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([["method", "split", *names, *(n + "_sd" for n in names)], *rows])

    def table(heading, groups):
        head = "".join(f"{f'{m} {s}':>24}" for m in METHODS for s in SPLITS)
        print(f"\nCorrect videos per {heading} (mean of the repeats)\n{'':10}{'videos':>7}{head}")
        for name, belongs in groups:
            line, n = "", 0
            for m in METHODS:
                for s in SPLITS:
                    hit = [vote(p) == videos[i]["y"] for r in range(repeats)
                           for i, p in results[m, s, r].items() if belongs(videos[i])]
                    n = max(n, len(hit) // repeats)
                    line += f"{sum(hit) / repeats:>24.1f}" if hit else f"{'-':>24}"
            print(f"{name:10}{n:>7}{line}")

    table("move", [(m, lambda v, m=m: v["move"] == m) for m in dict.fromkeys(v["move"] for v in videos)])
    table("dancer", [(d, lambda v, d=d: v["dancers"] == [d]) for d in people])

    move = {v["y"]: v["move"] for v in videos}
    with open(output / "predictions.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["method", "split", "repeat", "move", "video", "dancer", "predicted", "correct_clips", "clips"])
        for (m, s, r), predictions in results.items():
            for i, p in predictions.items():
                v = videos[i]
                out.writerow([m, s, r + 1, v["move"], v["video"], v["dancers"][0], move[vote(p)],
                              p.count(v["y"]), len(p)])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true",
                    help="two epochs and four rounds, to find problems early")
    args = ap.parse_args()
    device = rex.torch.device("cuda" if rex.torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.test:
        sys.exit("ERROR: the GPU was not found.")

    cfg, videos = load_videos()
    rounds, alone, people = make_rounds(videos)
    usable = sum(v["clips"] > 0 for v in videos)
    print(f"\nVideos: {len(videos)}, long enough for a clip: {usable}")
    print(f"Scored: {len(alone)} videos with one dancer, {len({videos[i]['y'] for i in alone})} moves, "
          f"{len({videos[i]['dancers'][0] for i in alone})} dancers")
    print(f"Only for training: {usable - len(alone)} videos with several dancers")
    for split in SPLITS:
        sizes = [len(r[2]) for r in rounds if r[0] == split]
        print(f"  {split:9}{len(sizes):3} rounds, {min(sizes)} to {max(sizes)} training videos "
              f"(before one tenth is set aside)")
    print("Training on:", device, flush=True)

    output = RESULTS / ("unseen_dancers_test" if args.test else "unseen_dancers")
    repeats, epochs = (1, 2) if args.test else (REPEATS, int(cfg["epochs"]))
    if args.test:
        if output.exists():
            shutil.rmtree(output)   # only this script writes to the test folder
        rounds = [r for r in rounds if r[1] in ("fold1", "fold2", "D8", "D16")]
    (output / "rounds").mkdir(parents=True, exist_ok=True)
    results = run(cfg, videos, rounds, repeats, epochs, output, device)
    report(videos, results, repeats, people, output,
           "TEST RESULTS (two epochs only, not for the paper)" if args.test else "RESULTS")
    print("\nDone:", output)


if __name__ == "__main__":
    main()

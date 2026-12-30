"""Compare the network of the paper (TCN) with an LSTM and a GRU.

Only the network changes. The input (Model 9), the clips, the splits, the oversampling, the data
augmentation, the training loop and the early stopping are those of unseen_dancers.py, and all
networks are scored on the same videos, with familiar and with unseen dancers.

The LSTM and the GRU have two layers in place of the three convolutional blocks of the TCN, with
the same dropout rate, the same average over time and the same output layer. Their sizes were
chosen so that all three networks have about the same number of parameters.

The TCN rounds saved by unseen_dancers.py are used again. A missing one is trained here.

Run retrain_corrected.py and unseen_dancers.py before this script. First a short test, then the
full run:
    python temporal_models.py --test
    python temporal_models.py

If the full run stops, start it again with the same command: finished rounds are kept.
"""
import argparse
import json
import os
import shutil
import sys

import run_experiments as rex
import unseen_dancers as base

torch, nn = rex.torch, rex.nn
LAYERS = 2
RECURRENT = {"LSTM": (nn.LSTM, 128), "GRU": (nn.GRU, 160)}   # type and hidden size
NETWORKS = ["TCN", *RECURRENT]
original_model = rex.get_model


class Recurrent(nn.Module):
    """Clips (batch, frames, features) -> scores per move."""
    def __init__(self, kind, features, classes, dropout):
        super().__init__()
        layer, hidden = RECURRENT[kind]
        self.rnn = layer(features, hidden, num_layers=LAYERS, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, classes)

    def forward(self, x):
        return self.fc(self.drop(self.rnn(x)[0]).mean(dim=1))


def builder(kind, features):
    """Takes the place of get_model in the training loop."""
    if kind == "TCN":
        return original_model
    return lambda mod, classes, cfg: (Recurrent(kind, features, classes, float(cfg.get("dropout_rate", 0.3))),)


def train(kind, cfg, videos, *rest):
    rex.get_model = builder(kind, videos[0]["x"].shape[1])
    try:
        return base.train_model9(cfg, videos, *rest)
    finally:
        rex.get_model = original_model


def parameters(kind, cfg, videos):
    features, classes = videos[0]["x"].shape[1], len({v["y"] for v in videos})
    mod = rex.importlib.import_module(f"k_folds_models.{cfg['model']}.{cfg['model']}_torch")
    model = builder(kind, features)(mod, classes, cfg)[0].eval()
    with torch.no_grad():
        model(torch.zeros(1, int(cfg["frames"]), features))   # the TCN sets its input size here
    return sum(p.numel() for p in model.parameters())


def load(path, test, output):
    with open(path) as f:
        saved = json.load(f)
    if saved["scored"] != test:
        sys.exit(f"ERROR: {path} belongs to another split. Move the folder {output} away first.")
    return saved


def run(cfg, videos, rounds, repeats, epochs, output, device, earlier):
    """{(network, split, repeat): {video index: clip predictions}}"""
    results = {}
    jobs = [(r, x, kind) for r in range(repeats) for x in rounds for kind in NETWORKS]
    for count, (repeat, (split, name, train_set, test), kind) in enumerate(jobs, 1):
        path = output / "rounds" / f"{kind}_{split}_{name}_{repeat}.json"
        tcn = earlier / "rounds" / f"{split}_{name}_{repeat}.json" if earlier and kind == "TCN" else None
        if path.exists():
            saved = load(path, test, output)
        elif tcn and tcn.exists():
            old = load(tcn, test, earlier)
            saved = {"best_epoch": old["best_epoch"], "clips": old["Model 9"]}
        else:
            fit, stop = base.hold_back(train_set, videos, repeat)
            clips, epoch = train(kind, cfg, videos, fit, stop, test, epochs, int(cfg["seed"]) + repeat, device)
            saved = {"scored": test, "best_epoch": epoch, "clips": clips}
            part = path.with_suffix(".partial")
            with open(part, "w") as f:
                json.dump(saved, f)
            os.replace(part, path)
        rest = list(saved["clips"])
        assert len(rest) == sum(videos[i]["clips"] for i in test)
        into = results.setdefault((kind, split, repeat), {})
        for i in test:
            into[i], rest = rest[:videos[i]["clips"]], rest[videos[i]["clips"]:]
        good = sum(base.vote(into[i]) == videos[i]["y"] for i in test)
        print(f"[{count}/{len(jobs)}] repeat {repeat + 1}  {split:8} {name:5} {kind:4} correct videos: "
              f"{good} of {len(test)}  (best epoch {saved['best_epoch']})", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true",
                    help="two epochs and four rounds, to find problems early")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.test:
        sys.exit("ERROR: the GPU was not found.")

    cfg, videos = base.load_videos()
    rounds, alone, people = base.make_rounds(videos)
    print(f"\nScored: {len(alone)} videos with one dancer")
    for kind in NETWORKS:
        print(f"  {kind:5}{parameters(kind, cfg, videos):8,} parameters")
    print("Training on:", device, flush=True)

    output = base.RESULTS / ("temporal_models_test" if args.test else "temporal_models")
    earlier = None if args.test else base.RESULTS / "unseen_dancers"
    repeats, epochs = (1, 2) if args.test else (base.REPEATS, int(cfg["epochs"]))
    if args.test:
        if output.exists():
            shutil.rmtree(output)   # only this script writes to the test folder
        rounds = [r for r in rounds if r[1] in ("fold1", "fold2", "D8", "D16")]
    else:
        n = sum((earlier / "rounds" / f"{s}_{name}_{r}.json").exists()
                for r in range(repeats) for s, name, _, _ in rounds)
        print(f"TCN rounds found from unseen_dancers.py: {n} of {len(rounds) * repeats}", flush=True)
    (output / "rounds").mkdir(parents=True, exist_ok=True)
    results = run(cfg, videos, rounds, repeats, epochs, output, device, earlier)
    base.METHODS = NETWORKS   # used by the report
    base.report(videos, results, repeats, people, output,
                "TEST RESULTS (two epochs only, not for the paper)" if args.test else "RESULTS")
    print("\nDone:", output)


if __name__ == "__main__":
    main()

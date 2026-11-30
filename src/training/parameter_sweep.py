"""Screen BCI Transformer settings on a fixed T-session validation split."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import time
from uuid import uuid4

from src.training.experiments import ExperimentConfig, RUNS_DIR, run_experiment


def write_report(folder, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    ranked = sorted(trials, key=lambda t: rank(t["result"]), reverse=True)
    winner = ranked[0]
    (folder / "best_config.json").write_text(json.dumps(winner["config"], indent=2), encoding="utf-8")
    rows = [{"trial": t["name"], **t["config"], **t["result"]["best_validation"]}
            for t in ranked]
    pd.DataFrame(rows).to_csv(folder / "ranking.csv", index=False)
    best = winner["result"]["best_validation"]
    settings = "\n".join(f"- {key}: {value}" for key, value in winner["config"].items()
                         if value is not None and key != "name")
    (folder / "report.md").write_text(
        f"# BCI preliminary sweep\n\nCompleted configurations: {len(trials)}\n\n"
        f"Best trial: {winner['name']}\n\nValidation balanced accuracy: {best['balanced_accuracy']:.2%}\n\n"
        f"Best validation epoch: {best['epoch']}\n\n{settings}\n\n"
        "All runs use the same stratified T-session 80/20 split and seed. E is reserved. "
        "This sequential search screens one parameter at a time and does not measure interactions.\n",
        encoding="utf-8",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    top = ranked[:10]
    for trial in top:
        history = trial["result"]["validation_history"]
        axes[0].plot([row["epoch"] for row in history],
                     [row["balanced_accuracy"] for row in history], label=trial["name"])
    axes[0].set(xlabel="Epoch", ylabel="Validation balanced accuracy", title="Top validation curves")
    axes[0].legend(fontsize=7)
    axes[1].barh([t["name"] for t in reversed(top)],
                 [t["result"]["best_validation"]["balanced_accuracy"] for t in reversed(top)])
    axes[1].set(xlabel="Peak validation balanced accuracy", title="Top configurations")
    fig.tight_layout()
    fig.savefig(folder / "validation.png", dpi=150)
    plt.close(fig)


def rank(result):
    best = result["best_validation"]
    return best["balanced_accuracy"], -best["loss"]


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Previous sweep's best_config.json")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int, default=7,
                        help="Follow-up epochs without validation improvement before stopping")
    parser.add_argument("--minutes", type=float, default=60,
                        help="Soft time budget checked between configurations")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--subject", action="append", help="Optional BCI subject for a smaller pilot")
    parser.add_argument("--max-trials", type=int, default=20)
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (40 if args.baseline else 12)
    if min(epochs, args.minutes, args.max_trials, args.patience) <= 0:
        parser.error("Epochs, minutes, and max-trials must be positive")
    baseline = (ExperimentConfig(**json.loads(args.baseline.read_text(encoding="utf-8")))
                if args.baseline else ExperimentConfig())
    baseline = replace(baseline, epochs=epochs,
                       seed=args.seed if args.seed is not None else baseline.seed,
                       subjects=args.subject if args.subject is not None else baseline.subjects,
                       save_weights=bool(args.baseline))
    baseline.validate()
    folder = RUNS_DIR / "sweeps" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:6])
    folder.mkdir(parents=True)
    (folder / "sweep_config.json").write_text(json.dumps({
        "baseline_source": str(args.baseline.resolve()) if args.baseline else None,
        "baseline": asdict(baseline), "patience": args.patience if args.baseline else None,
        "minutes": args.minutes, "max_trials": args.max_trials,
    }, indent=2), encoding="utf-8")
    print(f"Sweep output: {folder}", flush=True)
    deadline = time.monotonic() + args.minutes * 60
    trials = []
    axes = [
        ("lr", [1e-4, 1e-3]),
        ("batch_size", [4, 16]),
        ("weight_decay", [0.0, 0.05]),
        ("d_model", [32, 128]),
        ("encoder_layers", [2, 3]),
        ("nhead", [2, 8]),
        ("embedding_type", ["learnable", "none"]),
        ("conv_block_type", ["single"]),
    ]
    if args.baseline:
        axes = [
            ("lr", [baseline.lr * 0.5, baseline.lr * 1.5]),
            ("batch_size", [8, 32]),
            ("weight_decay", [0.001, 0.01]),
        ]

    def evaluate(config, label):
        name = f"{len(trials) + 1:02d} {label}"
        print(f"Running {name}", flush=True)
        result = run_experiment(config, folder / f"trial_{len(trials) + 1:02d}", validation_only=True,
                                validation_patience=args.patience if args.baseline else None)
        entry = dict(name=name, config=asdict(config), result=result)
        trials.append(entry)
        with (folder / "trials.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        write_report(folder, trials)
        return entry

    winner = evaluate(baseline, "baseline")
    for field, values in axes:
        incumbent = ExperimentConfig(**winner["config"])
        for value in values:
            if value == getattr(incumbent, field):
                continue
            if len(trials) >= args.max_trials or time.monotonic() >= deadline:
                print(f"Best so far: {winner['name']}. Report: {folder / 'report.md'}", flush=True)
                return
            entry = evaluate(replace(incumbent, **{field: value}), f"{field}={value}")
            if rank(entry["result"]) > rank(winner["result"]):
                winner = entry
    print(f"Best: {winner['name']}. Report: {folder / 'report.md'}", flush=True)

"""Inference-only evaluation of manifest checkpoints on their saved test trials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from src.databases.trial_schema import trial_relation

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "trained models"
OUTPUT = ROOT / "experiment_runs_sampling_rate_v2/saved_model_evaluations"


def catalog():
    return json.loads((CATALOG / "manifest.json").read_text())


def checkpoint_path(entry):
    path = (CATALOG / entry["copy"]).resolve()
    if not path.is_relative_to(CATALOG.resolve()):
        raise ValueError("Invalid checkpoint path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Checkpoint checksum differs from manifest")
    return path


def evaluate(index):
    started = time.perf_counter()
    torch.set_num_threads(2)
    entry = catalog()[index]
    checkpoint = checkpoint_path(entry)
    source = (CATALOG / entry["metadata"]).resolve()
    if not source.is_relative_to(CATALOG.resolve()):
        raise ValueError("Invalid metadata path")
    for name, expected in entry["metadata_sha256"].items():
        file = (source / name).resolve()
        if not file.is_relative_to(source) or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError("Metadata checksum differs")
    config = json.loads((source / "config.json").read_text())
    reference = json.loads((source / "reference.json").read_text())
    with np.load(source / "test_and_normalization.npz") as z:
        ids = z["test_trial_ids"].copy()
        mean, std = z["channel_mean"].copy(), z["channel_std"].copy()
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("Saved test IDs must be unique and nonempty")
    database = Path(config["database"]) if config.get("database") else ROOT / "datasets" / f"{config['dataset']}_trials.sqlite"
    classes = reference["class_names"]
    signals, targets = [], []
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        relation = trial_relation(db)
        for tid in ids:
            row = db.execute(f"SELECT signal_npy, class_name, channel_names_json, sampling_rate FROM {relation} WHERE id=?", (int(tid),)).fetchone()
            if row is None:
                raise ValueError(f"Missing saved test trial {tid}")
            blob, label, channels, rate = row
            expected_rate = {"bci": 250., "physionet": 160.}.get(config["dataset"], 500.)
            if rate != expected_rate:
                raise ValueError("Stored trial sampling rate differs from final experiment protocol")
            if json.loads(channels) != reference["channel_names"]:
                raise ValueError("Channel order differs")
            signal = np.load(io.BytesIO(blob), allow_pickle=False)
            signals.append(signal)
            targets.append(classes.index(label.replace("_", " ")))
    x = np.stack(signals).astype(np.float32)
    y = np.asarray(targets)
    with np.load(source / "reference_predictions.npz") as old:
        order = {int(t): i for i, t in enumerate(old["trial_ids"])}
        old_targets = np.array([old["targets"][order[int(t)]] for t in ids])
        old_predictions = np.array([old["predictions"][order[int(t)]] for t in ids])
        if not np.array_equal(y, old_targets):
            raise ValueError("Saved test labels differ from database")
    if mean.shape != (1, x.shape[1], 1) or std.shape != mean.shape or not (std > 0).all():
        raise ValueError("Invalid saved channel normalization")
    x -= mean
    x /= std
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite normalized input")
    model_type = config["model_type"]
    if model_type == "transformer":
        from src.models.model import EEGTransformerModel
        arch = reference["model"]
        if rate != arch["sampling_rate"] or x.shape[-1] != arch["seq_len"]:
            raise ValueError("Rate/window differs")
        model = EEGTransformerModel(**arch)
    else:
        if model_type == "ctnet":
            from src.models.ctnet_baseline import build_baseline
        else:
            from src.models.literature_baselines import build_baseline
        if x.shape[-1] != reference["model"]["n_times"]:
            raise ValueError("Trial window differs")
        model, _ = build_baseline(model_type, x.shape[1], len(classes), x.shape[-1])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    predicted, loss = [], 0.
    batch = config["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(y), batch):
            logits = model(torch.from_numpy(x[start:start+batch]).to(device))
            truth = torch.from_numpy(y[start:start+batch]).to(device)
            loss += torch.nn.functional.cross_entropy(logits, truth, reduction="sum").item()
            predicted.extend(logits.argmax(1).cpu().tolist())
    result = dict(accuracy=float(accuracy_score(y, predicted)), balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
        test_loss=loss/len(y), test_count=len(y), class_names=classes,
        confusion_matrix=confusion_matrix(y, predicted, labels=range(len(classes))).tolist(),
        checkpoint=str(checkpoint), metadata_bundle=str(source), config=config, device=str(device),
        elapsed_seconds=time.perf_counter()-started, training_performed=False,
        predictions_match_original=bool(np.array_equal(predicted, old_predictions)),
        original_accuracy=reference["accuracy"], original_balanced_accuracy=reference["balanced_accuracy"])
    folder = OUTPUT / uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    np.savez(folder / "predictions.npz", trial_ids=ids, targets=y, predictions=predicted)
    np.savez(folder / "split_and_normalization.npz", test_trial_ids=ids, channel_mean=mean, channel_std=std)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    print(evaluate(args.index))

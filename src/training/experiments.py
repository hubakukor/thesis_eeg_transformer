"""Shared training runner and persistent local experiment history."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import psutil

from src.databases.trial_schema import experiment_trials, preprocessing_description

ROOT = Path(__file__).resolve().parents[2]
LEGACY_RUNS_DIR = ROOT / "experiment_runs"
RUNS_DIR = ROOT / "experiment_runs_sampling_rate_v2"
HISTORY = RUNS_DIR / "experiments.sqlite"
CLASSES = {
    "bci": ["left hand", "right hand", "feet", "tongue"],
    "physionet": ["rest", "left hand", "right hand", "both fists", "feet"],
    "par2024_inv": ["right hand", "feet", "subtract"],
    "par2024_two_cmd_b_global": ["right hand", "subtract"],
    "par2024_two_cmd_c_global": ["feet", "subtract"],
}
VIT_MODELS = ("whole_trial_vit", "whole_trial_spatial_vit")
ACTIVE = ("queued", "running", "cancelling")


def validate_output_directory(output_dir):
    """Prevent corrected experiments from writing into the historical namespace."""
    if output_dir is not None and Path(output_dir).resolve().is_relative_to(LEGACY_RUNS_DIR.resolve()):
        raise ValueError("Historical experiment_runs is read-only for new experiments; use experiment_runs_sampling_rate_v2")


def now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ExperimentConfig:
    interpolation_method: str = "linear"
    cnn_pooling: str = "early"
    image_representation: str = "chessboard"
    dim_feedforward: int = 128
    dropout: float = .1
    fixed_bci_subjects: bool = False
    subject_folds: dict | None = None
    model_type: str = "transformer"
    split_protocol: str = "default"
    dataset: str = "bci"
    epochs: int = 40
    batch_size: int = 4
    lr: float = 1e-4
    seed: int = 42
    database: str | None = None
    name: str = ""
    save_weights: bool = False
    labels: list[str] | None = None
    sessions: list[str] | None = None
    subjects: list[str] | None = None
    trial_ids: list[int] | None = None
    pretrain_dataset: str | None = None
    pretrain_epochs: int = 5
    pretrain_lr: float | None = None
    d_model: int = 128
    nhead: int = 4
    encoder_layers: int = 3
    weight_decay: float = 0.01
    embedding_type: str = "sinusoidal"
    conv_block_type: str = "multi"

    def validate(self):
        if self.interpolation_method not in ("linear", "clough_tocher"):
            raise ValueError("Unknown interpolation method")
        if self.cnn_pooling not in ("early", "full_resolution"):
            raise ValueError("Unknown CNN pooling mode")
        if self.cnn_pooling != "early" and self.model_type != "cnn_vit":
            raise ValueError("CNN pooling mode requires cnn_vit")
        if self.interpolation_method != "linear" and self.image_representation != "interpolated":
            raise ValueError("Clough-Tocher requires interpolated images")
        if self.image_representation not in ("chessboard", "interpolated"):
            raise ValueError("Unknown image representation")
        if self.image_representation == "interpolated" and self.model_type != "cnn_vit":
            raise ValueError("Interpolated maps currently use cnn_vit; electrode-token models require chessboard cells")
        if self.model_type not in ("transformer", "eegconformer", "shallowfbcspnet", "ctnet", *VIT_MODELS):
            raise ValueError("Unknown model type")
        if self.split_protocol not in ("default", "subject"):
            raise ValueError("Unknown split protocol")
        if self.model_type in ("whole_trial_vit", "whole_trial_spatial_vit"):
            if not self.dataset.startswith("par2024_") or self.pretrain_dataset:
                raise ValueError("Whole-trial ViT requires standalone Para2024")
        if self.model_type in VIT_MODELS and self.model_type not in ("whole_trial_vit", "whole_trial_spatial_vit") and (self.dataset != "bci" or self.pretrain_dataset):
            raise ValueError("Chessboard ViT currently supports standalone BCI only")
        if self.split_protocol == "subject" and (self.pretrain_dataset or (self.dataset != "bci" and self.model_type not in ("whole_trial_vit", "whole_trial_spatial_vit"))):
            raise ValueError("Subject split currently supports standalone BCI only")
        if self.d_model < 1 or self.nhead < 1 or self.d_model % self.nhead or self.encoder_layers < 1:
            raise ValueError("Invalid transformer dimensions")
        if not isinstance(self.dim_feedforward, int) or self.dim_feedforward < 1:
            raise ValueError("Feed-forward dimension must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")
        if self.subject_folds is not None:
            if self.dataset != "bci" or self.split_protocol != "subject" or self.pretrain_dataset:
                raise ValueError("Explicit folds require standalone BCI subject protocol")
            groups = [set(self.subject_folds.get(key, [])) for key in ("train", "validation", "test")]
            if any(not group for group in groups) or any(groups[i] & groups[j] for i in range(3) for j in range(i)):
                raise ValueError("Subject partitions must be nonempty and disjoint")
        if self.fixed_bci_subjects and (self.dataset != "bci" or self.split_protocol != "subject"):
            raise ValueError("Fixed BCI subjects require BCI subject protocol")
        if self.dataset not in CLASSES:
            raise ValueError("Choose a supported dataset")
        if self.pretrain_dataset is not None:
            if self.pretrain_dataset not in CLASSES or self.pretrain_dataset == self.dataset:
                raise ValueError("Choose a different supported pretraining dataset")
            if self.pretrain_lr is not None and not 0 < self.pretrain_lr <= 1:
                raise ValueError("Pretraining learning rate must be between 0 and 1")
            if self.pretrain_epochs < 1:
                raise ValueError("Pretraining epochs must be positive")
            source = replace(self, dataset=self.pretrain_dataset, database=None)
            if not source.database_path.is_file():
                raise FileNotFoundError(f"Pretraining database not found: {source.database_path}")
        if self.labels is not None and (len(set(self.labels)) < 2 or
                                        not set(self.labels) <= set(CLASSES[self.dataset])):
            raise ValueError("Choose at least two valid classes")
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("Epochs must be a positive integer")
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be between 0 and 4294967295")
        if not self.database_path.is_file():
            raise FileNotFoundError(f"Database not found: {self.database_path}")

    @property
    def database_path(self):
        return Path(self.database).resolve() if self.database else ROOT / "datasets" / f"{self.dataset}_trials.sqlite"


@contextmanager
def history_connection():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(HISTORY, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    try:
        with connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, finished_at TEXT,
                    status TEXT NOT NULL, config_json TEXT NOT NULL,
                    progress_json TEXT NOT NULL DEFAULT '{}', result_json TEXT,
                    error TEXT, pid INTEGER, process_created REAL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS single_active_run
                    ON runs((1)) WHERE status IN ('queued','running','cancelling');
                CREATE TABLE IF NOT EXISTS epochs (
                    run_id TEXT NOT NULL REFERENCES runs(id), epoch INTEGER NOT NULL,
                    loss REAL NOT NULL, accuracy REAL NOT NULL,
                    PRIMARY KEY(run_id, epoch)
                );
            """)
            yield connection
    finally:
        connection.close()


def list_runs():
    with history_connection() as connection:
        rows = connection.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
    return [dict(row) for row in rows]


def get_run(run_id):
    with history_connection() as connection:
        row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    return dict(row) if row else None


def get_epochs(run_id):
    with history_connection() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT epoch, loss, accuracy FROM epochs WHERE run_id=? ORDER BY epoch", (run_id,))]


def update_run(run_id, **fields):
    allowed = {"status", "finished_at", "progress_json", "result_json", "error", "pid", "process_created"}
    if not fields or not fields.keys() <= allowed:
        raise ValueError("Invalid experiment update")
    with history_connection() as connection:
        connection.execute("UPDATE runs SET " + ",".join(f"{key}=?" for key in fields) + " WHERE id=?",
                           [*fields.values(), run_id])


def recover_interrupted_runs():
    """Detect dead workers without confusing a recycled PID with our process."""
    for run in list_runs():
        if run["status"] not in ACTIVE:
            continue
        if run["pid"] is None:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(run["created_at"])).total_seconds()
            if age < 60:  # Allow the launcher time to attach the worker PID.
                continue
            alive = False
        else:
            try:
                process = psutil.Process(run["pid"])
                alive = process.is_running() and abs(process.create_time() - run["process_created"]) < 0.01
            except psutil.AccessDenied:
                continue
            except psutil.NoSuchProcess:
                alive = False
        if not alive:
            # Re-read status atomically: the worker may just have finished.
            with history_connection() as connection:
                connection.execute(
                    "UPDATE runs SET status='failed', finished_at=?, error=? "
                    "WHERE id=? AND status IN ('queued','running','cancelling')",
                    (now(), "Training process stopped before completing. See worker.log.", run["id"]))


def create_run(config):
    config.validate()
    recover_interrupted_runs()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
    values = asdict(config)
    values["database"] = str(config.database_path)
    try:
        with history_connection() as connection:
            connection.execute("INSERT INTO runs(id,created_at,status,config_json) VALUES(?,?,'queued',?)",
                               (run_id, now(), json.dumps(values)))
    except sqlite3.IntegrityError as exc:
        raise RuntimeError("An experiment is already active. Wait for it or cancel it first.") from exc
    (RUNS_DIR / run_id).mkdir(parents=True, exist_ok=True)
    return run_id


def start_run(config):
    run_id = create_run(config)
    try:
        with (RUNS_DIR / run_id / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.training.experiments", "--worker", run_id],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        try:
            created = psutil.Process(process.pid).create_time()
            update_run(run_id, pid=process.pid, process_created=created)
        except psutil.NoSuchProcess:
            pass  # A very early import failure is recovered by the history view.
    except Exception as exc:
        update_run(run_id, status="failed", finished_at=now(), error=str(exc))
        raise
    return run_id


def cancel_run(run_id):
    run = get_run(run_id)
    if run and run["status"] in ACTIVE:
        (RUNS_DIR / run_id / "cancel.requested").touch()
        with history_connection() as connection:
            connection.execute("UPDATE runs SET status='cancelling' WHERE id=? "
                               "AND status IN ('queued','running')", (run_id,))


class Cancelled(Exception):
    pass


def transfer_class_overlap(source_dataset, target_dataset, target_labels, target_subjects):
    database = ROOT / "datasets" / f"{source_dataset}_trials.sqlite"
    rows = experiment_trials(database, source_dataset)
    if source_dataset == "bci":
        rows = [row for row in rows if row[1] == "T"]
    source_subjects = None
    if source_dataset.startswith("par2024") and target_dataset.startswith("par2024"):
        rows = [row for row in rows if row[2] not in target_subjects]
        source_subjects = sorted({row[2] for row in rows})
    return set(target_labels) & {row[3].replace("_", " ") for row in rows}, source_subjects


def run_experiment(config, output_dir=None, on_progress=None, is_cancelled=None, *,
                   pretrained_output=None, alignment_target=None, validation_only=False,
                   validation_patience=10, validation_min_epochs=20, diagnostic_per_class=None, augmentation_protocol=None,
                   partition_seed=None, source_no_test=False, initial_checkpoint=None,
                   reset_classifier=False, trainable_prefixes=None, epoch_zero_validation=False,
                   recalibrate_batchnorm=False, classifier_lr=None, comparison_preflight=None):
    """Train a selected model using the configured trial/session/subject protocol."""
    validate_output_directory(output_dir)
    import numpy as np
    import sklearn
    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset
    from src.databases.bci_database import load_bci_trials
    from src.databases.physionet_database import load_physionet_trials
    from src.databases.par2024_database import load_par2024_trials
    from functools import partial
    from src.training.transfer_alignment import align_trials, electrode_names
    from src.models.model import EEGTransformerModel

    config.validate()
    if source_no_test and (not validation_only or augmentation_protocol is not None or not config.dataset.startswith("par2024")):
        raise ValueError("Source-only partition requires PAR2024 validation-only training")
    protocol_evaluation = augmentation_protocol is not None
    if protocol_evaluation:
        validation_only = True  # Preserve the sweep split, then evaluate its held-out test partition.
    streaming = protocol_evaluation and augmentation_protocol.get("streaming", False)
    splicing = protocol_evaluation and augmentation_protocol.get("method") == "splice"
    cropping = protocol_evaluation and augmentation_protocol.get("method") == "crop"
    if (splicing or cropping) and not streaming:
        raise ValueError("Trial splicing and cropping require SQLite streaming")
    if streaming and (config.model_type != "transformer" or config.pretrain_dataset or alignment_target is not None):
        raise ValueError("SQLite streaming currently supports standalone raw-EEG Transformer experiments")
    split_seed = augmentation_protocol.get("split_seed", 42) if protocol_evaluation else (config.seed if partition_seed is None else partition_seed)
    if validation_only and (config.dataset not in ("bci", "par2024_inv", "par2024_two_cmd_b_global", "par2024_two_cmd_c_global", "physionet")
                            or config.pretrain_dataset or pretrained_output is not None):
        raise ValueError("Validation-only tuning supports standalone BCI, PhysioNet, and par2024 INV/B Global/C Global runs")
    output_dir = Path(output_dir) if output_dir else None
    started = time.perf_counter()

    def check_cancel():
        if is_cancelled and is_cancelled():
            raise Cancelled()

    def report(**event):
        check_cancel()
        if on_progress:
            on_progress(event)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report(stage="loading", message="Loading cached trials")
    database = config.database_path
    # Record the source manifest without reading several GiB of signal BLOBs.
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source:
        preprocessing = preprocessing_description(source)
        sources = source.execute("SELECT source_sha256 FROM recordings ORDER BY id").fetchall()
    identity = {"path": str(database), "size_bytes": database.stat().st_size,
                "mtime_ns": database.stat().st_mtime_ns,
                "source_manifest_sha256": hashlib.sha256(json.dumps(sources).encode()).hexdigest(),
                "preprocessing": preprocessing}
    if config.dataset == "bci":
        loader = load_bci_trials
    elif config.dataset == "physionet":
        loader = partial(load_physionet_trials, task_type="imagery")
    else:
        loader = partial(load_par2024_trials, config.dataset)
    kwargs = {}
    if any(value is not None for value in
           (config.labels, config.sessions, config.subjects, config.trial_ids)) or (
               config.dataset == "bci" and (pretrained_output is not None or validation_only)):
        selected_ids = set(config.trial_ids) if config.trial_ids is not None else None
        kwargs["trial_ids"] = [
            tid for tid, session, subject, label, _ in experiment_trials(database, config.dataset)
            if (config.labels is None or label.replace("_", " ") in config.labels)
            and (config.dataset != "bci" or
                 (pretrained_output is None and (not validation_only or protocol_evaluation or config.fixed_bci_subjects)) or session == "T")
            and (not (validation_only and config.fixed_bci_subjects) or subject not in ("A02", "A08"))
            and (config.sessions is None or session in config.sessions)
            and (config.subjects is None or subject in config.subjects)
            and (selected_ids is None or tid in selected_ids)
        ]
        if not kwargs["trial_ids"]:
            raise ValueError("No trials match the selected filters")
    if streaming:
        from src.training.sqlite_streaming import load_stream_index
        X, y, channels, metadata = load_stream_index(database, config.dataset, **kwargs)
    else:
        X, y, channels, metadata = loader(database, **kwargs)
    check_cancel()
    transfer = None
    pretrained = {}
    if config.pretrain_dataset:
        target_labels = {CLASSES[config.dataset][i] for i in np.unique(y)}
        source = replace(config, dataset=config.pretrain_dataset, database=None,
                         epochs=config.pretrain_epochs, pretrain_dataset=None,
                         lr=config.pretrain_lr if config.pretrain_lr is not None else config.lr,
                         labels=None, sessions=None, subjects=None, trial_ids=None,
                         save_weights=False)
        shared, source.subjects = transfer_class_overlap(
            source.dataset, config.dataset, target_labels, {row["subject"] for row in metadata}
        )
        if len(shared) < 2:
            raise ValueError("Transfer learning requires at least two shared classes after filtering")
        source.labels = sorted(shared)
        config = replace(config, labels=sorted(shared))
        keep = np.flatnonzero(np.isin(y, [CLASSES[config.dataset].index(label) for label in shared]))
        X, y = X[keep], y[keep]
        metadata = [metadata[i] for i in keep]
        channels = electrode_names(config.dataset, channels)
        target_rate = metadata[0]["sampling_rate"]
        target_layout = (channels, target_rate, X.shape[-1])
        source_epochs = []

        def pretrain_progress(event):
            if event["stage"] == "epoch_complete":
                source_epochs.append(event)
            report(**{**event, "stage": "pretraining " + event["stage"],
                      "phase_epochs": source.epochs})

        source_result = run_experiment(source, output_dir / "pretraining" if output_dir else None,
                                       pretrain_progress, is_cancelled, pretrained_output=pretrained,
                                       alignment_target=target_layout)
        plan = pretrained["alignment"]
        X = align_trials(X, channels, target_rate, plan)
        channels = plan["channels"]
        transfer = {"dataset": source.dataset, "epochs": source.epochs,
                    "source_config": asdict(source), "source_result": source_result,
                    "epoch_history": source_epochs, "shared_classes": sorted(shared),
                    "alignment": plan}
    if alignment_target is not None:
        target_channels, target_rate, target_samples = alignment_target
        channels = electrode_names(config.dataset, channels)
        common = [name for name in target_channels if name in channels]
        if not common:
            raise ValueError("No shared EEG electrodes")
        rate = metadata[0]["sampling_rate"]
        common_rate = min(rate, target_rate)
        # All caches start at cue onset. Cap the common window at three seconds.
        samples = int(common_rate * min(3, X.shape[-1] / rate, target_samples / target_rate))
        plan = dict(channels=common, sampling_rate=common_rate, samples=samples,
                    source_rate=rate, target_rate=target_rate)
        X = align_trials(X, channels, rate, plan)
        channels = common
        pretrained_output["alignment"] = plan
    present, y, counts = np.unique(y, return_inverse=True, return_counts=True)
    classes = [CLASSES[config.dataset][i] for i in present]
    if config.labels is not None and set(classes) != set(config.labels):
        raise ValueError("Some selected classes have no trials after applying the filters")
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError("Select at least two classes with at least two trials per class")
    sampling_rate = metadata[0]["sampling_rate"]
    subject_partition = None
    official = config.dataset == "bci" and pretrained_output is None and config.split_protocol == "default"
    validation_idx = None
    if config.subject_folds is not None:
        subject_partition = config.subject_folds
        train_idx, validation_idx, test_idx = tuple(np.array([
            i for i, row in enumerate(metadata) if row["subject"] in subject_partition[key]], dtype=int)
            for key in ("train", "validation", "test"))
    elif config.fixed_bci_subjects:
        from src.training.bci_protocol import fixed_partitions
        train_idx, validation_idx, test_idx = fixed_partitions(metadata, validation_only)
        subject_partition = {"train": ["A04", "A05", "A06", "A07", "A09"],
                             "validation": ["A01", "A03"], "test": ["A02", "A08"]}
    elif config.split_protocol == "subject":
        from sklearn.model_selection import GroupShuffleSplit
        subjects = np.array([row["subject"] for row in metadata])
        if len(np.unique(subjects)) < 3:
            raise ValueError("Subject split needs at least three subjects")
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=split_seed)
        development, test_idx = next(splitter.split(y, groups=subjects))
        train, val = next(splitter.split(y[development], groups=subjects[development]))
        train_idx, validation_idx = development[train], development[val]
        subject_partition = {name: sorted(set(subjects[idx].tolist())) for name, idx in
                             (("train", train_idx), ("validation", validation_idx), ("test", test_idx))}
    elif official:
        sessions = np.array([row["session"] for row in metadata])
        training_pool = np.flatnonzero(sessions == "T")
        test_idx = np.flatnonzero(sessions == "E")
        if not len(training_pool) or (not validation_only and not len(test_idx)):
            raise ValueError("BCI requires both T and E sessions. Use the updated cache and include both sessions in your filters.")
        train_idx, validation_idx = train_test_split(training_pool, test_size=0.2,
                                                    random_state=split_seed, stratify=y[training_pool])
    elif validation_only and config.dataset == "physionet":
        from sklearn.model_selection import GroupShuffleSplit

        subjects = np.array([row["subject"] for row in metadata])
        if len(np.unique(subjects)) < 3:
            raise ValueError("The PhysioNet sweep needs at least three subjects")
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed)
        development, test_idx = next(split.split(y, groups=subjects))
        train, validation = next(split.split(y[development], groups=subjects[development]))
        train_idx, validation_idx = development[train], development[validation]
    elif validation_only:
        train, validation, held_out = [], [], []
        for subject in sorted({row["subject"] for row in metadata}):
            runs = {}
            for i, row in enumerate(metadata):
                if row["subject"] == subject:
                    runs.setdefault(row["run"], []).append(i)
            groups = [runs[run] for run in sorted(runs)]
            if len(groups) < 3:
                raise ValueError(f"{subject} needs at least three selected recordings")
            ends = np.cumsum([len(group) for group in groups])
            total = ends[-1]
            i, j = min(((i, j) for j in range(2, len(groups)) for i in range(1, j)),
                       key=lambda pair: ((ends[pair[0]-1]/total - .64)**2
                                         + (ends[pair[1]-1]/total - .80)**2))
            for subset, partition in ((groups[:i], train), (groups[i:j], validation),
                                      (groups[j:], held_out)):
                for group in subset:
                    partition.extend(group)
        train_idx, validation_idx, test_idx = map(np.asarray, (train, validation, held_out))
    else:
        train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                              random_state=split_seed, stratify=y)
    if source_no_test:
        train_idx = np.concatenate([train_idx, validation_idx])
        validation_idx = test_idx.copy()
        test_idx = np.array([], dtype=int)
    partitions = (train_idx, test_idx) if validation_idx is None else (train_idx, validation_idx, test_idx)
    if validation_only and not protocol_evaluation:
        partitions = (train_idx, validation_idx)
    if any(len(np.unique(y[idx])) != len(classes) for idx in partitions):
        raise ValueError("Select more trials per class so every partition contains every class")
    if diagnostic_per_class is not None:
        if not validation_only or diagnostic_per_class < 1:
            raise ValueError("Overfit diagnostic requires validation-only and positive subset size")
        train_idx = np.concatenate([train_idx[y[train_idx] == label][:diagnostic_per_class]
                                    for label in range(len(classes))])
        validation_idx = train_idx.copy()  # Intentional resubstitution diagnostic, never a validation score.
    train_ids = np.array([metadata[i]["trial_id"] for i in train_idx])
    test_ids = np.array([metadata[i]["trial_id"] for i in test_idx])
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    validation_ids = np.array([], dtype=train_ids.dtype)
    if validation_idx is not None:
        validation_ids = np.array([metadata[i]["trial_id"] for i in validation_idx])
        X_val, y_val = X[validation_idx], y[validation_idx]
    train_subjects = [metadata[i]["subject"] for i in train_idx] if splicing else None
    crop_rate = metadata[train_idx[0]]["sampling_rate"] if cropping else None
    del X, metadata
    report(stage="normalizing", message="Computing training-only normalization")
    validation_history = []
    training_history = []
    best_confusion = None
    if streaming:
        from src.training.sqlite_streaming import prepare_streaming
        train_ds, test_ds, val_ds, mean, std, augmentation_record = prepare_streaming(
            X_train, X_test, X_val, y_train, y_test, y_val, augmentation_protocol, config.seed, check_cancel,
            train_subjects=train_subjects, sampling_rate=crop_rate)
        y_train = train_ds.labels
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(config.seed))
        test_loader = DataLoader(test_ds, batch_size=config.batch_size)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size)
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez(output_dir / "split_and_normalization.npz", train_trial_ids=train_ids,
                     validation_trial_ids=validation_ids, test_trial_ids=test_ids,
                     channel_mean=mean, channel_std=std)
    else:
        if config.model_type in VIT_MODELS:
            from src.models.whole_trial_vit import whole_trial_images, normalize_images
            chessboard_images, normalize_chessboards = whole_trial_images, normalize_images
            X_train = chessboard_images(X_train, channels, sampling_rate)
            X_test = chessboard_images(X_test, channels, sampling_rate)
            others = [X_test]
            if validation_idx is not None:
                X_val = chessboard_images(X_val, channels, sampling_rate)
                others.append(X_val)
            mean, std = normalize_chessboards(X_train, *others)
        else:
            mean = X_train.mean(axis=(0, 2), keepdims=True)
            std = np.maximum(X_train.std(axis=(0, 2), keepdims=True), np.finfo(np.float32).eps)
            X_train -= mean
            X_train /= std
            X_test -= mean
            X_test /= std
            if validation_idx is not None:
                X_val -= mean
                X_val /= std
        augmentation_record = None
        if protocol_evaluation:
            from src.training.data_augmentation import augment_gaussian
            X_train, y_train, augmentation_record = augment_gaussian(
                X_train, y_train, augmentation_protocol["ratio"],
                augmentation_protocol["noise_strength"], config.seed + 10000)
        val_loader = None
        if validation_idx is not None:
            val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                                    batch_size=config.batch_size)
        if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
            raise ValueError("Inputs contain nonfinite values after normalization")
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez(output_dir / "split_and_normalization.npz", train_trial_ids=train_ids,
                     validation_trial_ids=validation_ids, test_trial_ids=test_ids,
                     channel_mean=mean, channel_std=std)
        train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                                  batch_size=config.batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(config.seed))
        test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
                                 batch_size=config.batch_size, shuffle=False)
    if comparison_preflight is not None:
        comparison_preflight(dict(train_trial_ids=train_ids, validation_trial_ids=validation_ids,
                                  test_trial_ids=test_ids, channel_mean=mean, channel_std=std),
                             channels, classes, sampling_rate, X_train.shape[-1])
    architecture = dict(input_channels=len(channels), seq_len=X_train.shape[-1],
                        num_classes=len(classes), d_model=config.d_model, nhead=config.nhead,
                        num_encoder_layers=config.encoder_layers, embedding_type=config.embedding_type,
                        conv_block_type=config.conv_block_type)
    if config.model_type == "ctnet":
        from src.models.ctnet_baseline import build_baseline
        model, architecture = build_baseline("ctnet", len(channels), len(classes), X_train.shape[-1])
        model = model.to(device)
    elif config.model_type in ("eegconformer", "shallowfbcspnet"):
        from src.models.literature_baselines import build_baseline
        model, architecture = build_baseline(config.model_type, len(channels), len(classes), X_train.shape[-1])
        model = model.to(device)
    elif config.model_type in VIT_MODELS:
        from src.models.whole_trial_vit import WholeTrialViT, WholeTrialSpatialViT
        model_class = dict(whole_trial_vit=WholeTrialViT,
                           whole_trial_spatial_vit=WholeTrialSpatialViT)[config.model_type]
        architecture = dict(frames=X_train.shape[1], num_classes=len(classes),
                            d_model=config.d_model, nhead=config.nhead,
                            num_encoder_layers=config.encoder_layers, dropout=config.dropout)
        if config.model_type in ("whole_trial_vit", "whole_trial_spatial_vit"):
            architecture.pop("frames")
        if config.model_type == "cnn_vit":
            architecture["pooling"] = config.cnn_pooling
        model = model_class(**architecture).to(device)
    else:
        if cropping and train_ds.crop_samples is not None:
            architecture["seq_len"] = train_ds.crop_samples
        from src.models.model import temporal_kernel_sizes
        kernel_rate = augmentation_protocol.get("kernel_sampling_rate", sampling_rate) if protocol_evaluation else sampling_rate
        architecture.update(dropout=config.dropout, dim_feedforward=config.dim_feedforward,
                            sampling_rate=float(sampling_rate), kernel_sampling_rate=float(kernel_rate),
                            kernel_sizes=list(temporal_kernel_sizes(kernel_rate))
                            if config.conv_block_type == "multi" else [25])
        model = EEGTransformerModel(**architecture).to(device)

    def evaluation_logits(xb):
        if xb.ndim == 4 and cropping:
            return torch.stack([model(crop) for crop in xb.unbind(dim=1)]).mean(dim=0)
        return model(xb)
    if transfer is not None:
        target_state = model.state_dict()
        compatible = {}
        for name, tensor in pretrained["state"].items():
            if name.startswith(("fc.", "positional_embedding.")):
                continue
            if name.startswith(("conv.conv_spat.", "conv.bn_spat.")) and pretrained["channels"] != channels:
                continue
            if name in target_state and tensor.shape == target_state[name].shape:
                compatible[name] = tensor
        model.load_state_dict(compatible, strict=False)
        transfer["copied_tensors"] = sorted(compatible)
        transfer["reinitialized_tensors"] = sorted(set(target_state) - compatible.keys())
    if initial_checkpoint is not None:
        model.load_state_dict(torch.load(initial_checkpoint, map_location=device, weights_only=True), strict=True)
    frozen_modules = []
    if reset_classifier:
        model.fc.reset_parameters()
    if trainable_prefixes is not None:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(tuple(trainable_prefixes)))
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError("Transfer strategy selects no trainable parameters")
        for name, module in model.named_modules():
            parameters = list(module.parameters())
            if parameters and not any(p.requires_grad for p in parameters):
                frozen_modules.append(module)
    if output_dir and initial_checkpoint is not None:
        (output_dir / "transfer_strategy.json").write_text(json.dumps(dict(
            initial_checkpoint=str(initial_checkpoint), reset_classifier=reset_classifier,
            trainable_prefixes=trainable_prefixes,
            trainable_parameters=[n for n,p in model.named_parameters() if p.requires_grad]),indent=2))
    if classifier_lr is not None:
        if not math.isfinite(classifier_lr) or classifier_lr <= 0:
            raise ValueError("Classifier learning rate must be finite and positive")
        groups = [dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")],lr=config.lr),
                  dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith("fc.")],lr=classifier_lr)]
    else:
        groups = model.parameters()
    optimizer = torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    best_state = None
    best_loss = float("inf")
    best_restore_rank = None
    best_validation_rank = None
    stale_epochs = 0
    progress_base = dict(train_count=len(y_train), test_count=len(y_test), device=str(device))
    print(f"Dataset: {config.dataset}; device: {device}; "
          f"train/validation/test: {len(y_train)}/{len(validation_ids)}/{len(y_test)}", flush=True)
    if epoch_zero_validation or recalibrate_batchnorm:
        if val_loader is None or not validation_only:
            raise ValueError("Transfer diagnostics require validation-based training")
        diagnostics = []
        def measure_initial(stage):
            nonlocal best_validation_rank, best_confusion, best_restore_rank, best_state
            model.eval()
            loss_sum, predictions = 0., []
            with torch.no_grad():
                for xb,yb in val_loader:
                    check_cancel()
                    xb,yb=xb.to(device),yb.to(device)
                    logits=evaluation_logits(xb)
                    loss_sum += criterion(logits,yb).item()*len(yb)
                    predictions.extend(logits.argmax(1).cpu().tolist())
            metrics=dict(epoch=0,stage=stage,loss=loss_sum/len(y_val),
                         accuracy=float(accuracy_score(y_val,predictions)),
                         balanced_accuracy=float(balanced_accuracy_score(y_val,predictions)))
            diagnostics.append(metrics)
            validation_history.append(metrics)
            score=(metrics["balanced_accuracy"],-metrics["loss"])
            if best_validation_rank is None or score > best_validation_rank:
                best_validation_rank=score
                best_restore_rank=score
                best_confusion=confusion_matrix(y_val,predictions,labels=list(range(len(classes)))).tolist()
                best_state={n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
                if output_dir and config.save_weights:torch.save(model.state_dict(),output_dir/"model.pt")
            print(f"Epoch zero {stage}: accuracy={metrics['accuracy']:.4f}, balanced accuracy={metrics['balanced_accuracy']:.4f}",flush=True)
        measure_initial("before_recalibration")
        if recalibrate_batchnorm:
            from src.training.transfer_diagnostics import recalibrate_bn
            calibration_loader=DataLoader(train_ds if streaming else train_loader.dataset,
                                          batch_size=config.batch_size,shuffle=False)
            recalibrate_bn(model,calibration_loader,device,check_cancel)
            measure_initial("after_recalibration")
        if output_dir:
            (output_dir/"epoch_zero_validation.json").write_text(json.dumps(diagnostics,indent=2))
            (output_dir/"adaptation_settings.json").write_text(json.dumps(dict(
                batchnorm_training_only=recalibrate_batchnorm,backbone_lr=config.lr,
                classifier_lr=config.lr if classifier_lr is None else classifier_lr),indent=2))
    for epoch in range(1, config.epochs + 1):
        if cropping:
            train_ds.epoch = epoch
        model.train()
        for frozen_module in frozen_modules:
            frozen_module.eval()
        loss_sum, correct, total = 0.0, 0, 0
        for batch, (xb, yb) in enumerate(train_loader, 1):
            if protocol_evaluation and augmentation_protocol.get("matched_updates", True) and batch > math.ceil(len(train_ids) / config.batch_size):
                break
            check_cancel()
            if protocol_evaluation and augmentation_protocol.get("matched_updates", True):
                remaining = len(train_ids) - (batch - 1) * config.batch_size
                xb, yb = xb[:remaining], yb[:remaining]
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise ValueError("Training loss became nonfinite; try a lower learning rate")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += len(yb)
            if batch == 1 or batch % 20 == 0 or batch == len(train_loader):
                report(stage="training", epoch=epoch, batch=batch, batches=len(train_loader),
                       fraction=((epoch - 1) + batch / len(train_loader)) / config.epochs,
                       **progress_base)
        metrics = dict(epoch=epoch, loss=loss_sum / total, accuracy=correct / total)
        training_history.append(dict(metrics))
        if val_loader is not None:
            model.eval()
            val_loss, val_correct = 0.0, 0
            val_predictions = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    check_cancel()
                    xb, yb = xb.to(device), yb.to(device)
                    logits = evaluation_logits(xb)
                    val_loss += criterion(logits, yb).item() * len(yb)
                    val_correct += (logits.argmax(1) == yb).sum().item()
                    val_predictions.extend(logits.argmax(1).cpu().tolist())
            val_loss /= len(y_val)
            val_balanced = float(balanced_accuracy_score(y_val, val_predictions))
            validation_history.append(dict(epoch=epoch, loss=val_loss, accuracy=val_correct / len(y_val),
                                           balanced_accuracy=val_balanced))
            metrics.update(validation_loss=val_loss, validation_accuracy=val_correct / len(y_val),
                           validation_balanced_accuracy=val_balanced)
            if validation_only:
                score = (val_balanced, -val_loss)
                if best_validation_rank is None or score > best_validation_rank:
                    best_validation_rank = score
                    best_confusion = confusion_matrix(y_val, val_predictions, labels=list(range(len(classes)))).tolist()
                    stale_epochs = 0
                    if output_dir and config.save_weights:
                        torch.save(model.state_dict(), output_dir / "model.pt")
                else:
                    stale_epochs += 1
            print(f"T validation epoch {epoch}: loss={val_loss:.4f}, accuracy={val_correct / len(y_val):.4f}", flush=True)
            restore_rank = (val_balanced, -val_loss) if (protocol_evaluation or config.fixed_bci_subjects or config.subject_folds) else (-val_loss,)
            if best_restore_rank is None or restore_rank > best_restore_rank:
                best_restore_rank = restore_rank
                best_loss = val_loss
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        report(stage="epoch_complete", **metrics, fraction=epoch / config.epochs, **progress_base)
        print(f"Epoch {epoch}/{config.epochs}: loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.4f}", flush=True)
        if validation_only and epoch <= validation_min_epochs:
            stale_epochs = 0
        if validation_only and validation_patience and epoch >= validation_min_epochs and stale_epochs >= validation_patience:
            print(f"Early stopping after epoch {epoch}", flush=True)
            break
    if validation_only and not protocol_evaluation:
        best = max(validation_history, key=lambda row: (row["balanced_accuracy"], -row["loss"]))
        result = dict(best_validation=best, validation_history=validation_history,
                      training_history=training_history, validation_confusion_matrix=best_confusion,
                      class_names=classes, model=architecture, model_type=config.model_type,
                      diagnostic=diagnostic_per_class is not None, subject_partition=subject_partition,
                      image_representation=config.image_representation,
                      interpolation_method=config.interpolation_method, cnn_pooling=config.cnn_pooling,
                      database_identity=identity, train_count=len(y_train), validation_count=len(y_val),
                      device=str(device), elapsed_seconds=time.perf_counter() - started)
        if output_dir:
            (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    loss_sum, predictions = 0.0, []
    report(stage="testing", fraction=1.0,
           message="Evaluating official E sessions" if official else "Evaluating the held-out 20%",
           **progress_base)
    with torch.no_grad():
        for xb, yb in test_loader:
            check_cancel()
            xb, yb = xb.to(device), yb.to(device)
            logits = evaluation_logits(xb)
            loss_sum += criterion(logits, yb).item() * len(yb)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    result = dict(test_loss=loss_sum / len(y_test), accuracy=float(accuracy_score(y_test, predictions)),
                  balanced_accuracy=float(balanced_accuracy_score(y_test, predictions)),
                  macro_f1=float(f1_score(y_test, predictions, average="macro", zero_division=0)),
                  confusion_matrix=confusion_matrix(y_test, predictions, labels=list(range(len(classes)))).tolist(),
                  class_names=classes, train_count=len(y_train), test_count=len(y_test),
                  train_class_counts=np.bincount(y_train, minlength=len(classes)).tolist(),
                  test_class_counts=np.bincount(y_test, minlength=len(classes)).tolist(),
                  elapsed_seconds=time.perf_counter() - started, device=str(device),
                  gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                  torch_version=torch.__version__, numpy_version=np.__version__,
                  sklearn_version=sklearn.__version__,
                  optimizer={"name": "AdamW", "lr": config.lr, "weight_decay": config.weight_decay},
                  normalization="per-channel training mean/std over trials and time",
                  code_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (Path(__file__), ROOT / "src/models/model.py",
                                            ROOT / "src/models/positional_embedding.py")},
                  database_identity=identity, model=architecture, channel_names=channels,
                  protocol="stratified 80/20 trial split; training-only channel z-score; fixed epochs")
    check_cancel()
    result["model_type"] = config.model_type
    result["parameter_count"] = sum(p.numel() for p in model.parameters())
    result["split_protocol"] = config.split_protocol
    result["subject_partition"] = subject_partition
    if config.model_type in VIT_MODELS:
        result["normalization"] = "training-only per-band log-power mean/std; masked pixels zero"
        result["representation"] = dict(kind=config.image_representation, window_seconds=.4, bands_hz=[[8,13],[13,30]],
            sampling_rate=sampling_rate, patch_size=4, incomplete_window="discard",
            filter="fourth-order Butterworth, zero phase within trial")
        if config.model_type in ("whole_trial_vit", "whole_trial_spatial_vit"):
            from src.models.whole_trial_vit import PARA_GRID
            result["representation"].update(window_seconds="whole trial", incomplete_window="none", electrode_grid=PARA_GRID)
        path = ROOT / "src/models/whole_trial_vit.py"
        result["code_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if subject_partition is not None:
        result.update(protocol="seeded subject-disjoint train/validation/test; best validation loss",
                      validation_count=len(validation_ids), validation_history=validation_history,
                      best_epoch=(max(validation_history, key=lambda row: (row["balanced_accuracy"], -row["loss"]))
                                  if (config.fixed_bci_subjects or config.subject_folds) else min(validation_history, key=lambda row: row["loss"]))["epoch"])
    if protocol_evaluation:
        result.update(augmentation=augmentation_record, validation_history=validation_history,
                      training_history=training_history,
                      best_validation=max(validation_history, key=lambda r: (r["balanced_accuracy"], -r["loss"])),
                      protocol="sweep partitions; fixed split seed; matched updates; validation balanced accuracy checkpoint",
                      optimizer_updates=len(training_history) * (math.ceil(len(train_ids) / config.batch_size)
                          if augmentation_protocol.get("matched_updates", True) else len(train_loader)))
    result["pretraining"] = transfer
    if official:
        result.update(protocol="BCI T 80/20 train/validation; official E test; best T validation loss",
                      validation_count=len(validation_ids), validation_history=validation_history,
                      best_epoch=min(validation_history, key=lambda row: row["loss"])["epoch"])
    if protocol_evaluation:
        result["best_epoch"] = result["best_validation"]["epoch"]
        result["protocol"] = "sweep partitions; fixed split seed; validation balanced accuracy checkpoint"
        result["matched_updates"] = augmentation_protocol.get("matched_updates", True)
        result["early_stopping_patience"] = validation_patience
    if pretrained_output is not None:
        pretrained_output.update(state={name: tensor.detach().cpu().clone()
                                        for name, tensor in model.state_dict().items()},
                                 channels=channels)
    if output_dir:
        np.savez(output_dir / "predictions.npz", trial_ids=test_ids,
                 targets=y_test, predictions=np.asarray(predictions))
        if config.save_weights:
            torch.save(model.state_dict(), output_dir / "model.pt")
        (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if streaming:
        for dataset in (train_ds, val_ds, test_ds):
            dataset.close()
    print(f"Test accuracy={result['accuracy']:.4f}, balanced accuracy={result['balanced_accuracy']:.4f}", flush=True)
    return result


def execute_run(run_id):
    run = get_run(run_id)
    if not run or run["status"] not in ACTIVE:
        raise ValueError("Run is not available for execution")
    config = ExperimentConfig(**json.loads(run["config_json"]))
    folder = RUNS_DIR / run_id
    (folder / "config.json").write_text(run["config_json"], encoding="utf-8")
    process = psutil.Process()
    with history_connection() as connection:
        connection.execute("UPDATE runs SET status=CASE WHEN status='cancelling' THEN status ELSE 'running' END, "
                           "pid=?,process_created=? WHERE id=?", (process.pid, process.create_time(), run_id))

    def progress(event):
        with history_connection() as connection:
            connection.execute("UPDATE runs SET progress_json=? WHERE id=?", (json.dumps(event), run_id))
            if event["stage"] == "epoch_complete":
                connection.execute("INSERT INTO epochs VALUES(?,?,?,?)",
                                   (run_id, event["epoch"], event["loss"], event["accuracy"]))
    try:
        result = run_experiment(config, folder, progress, lambda: (folder / "cancel.requested").exists())
        update_run(run_id, status="completed", finished_at=now(), result_json=json.dumps(result))
        return result
    except Cancelled:
        update_run(run_id, status="cancelled", finished_at=now())
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
        update_run(run_id, status="failed", finished_at=now(), error=error)
        raise


def cli():
    parser = argparse.ArgumentParser(description="Train the EEG Transformer and save experiment results.")
    defaults = ExperimentConfig()
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", choices=list(CLASSES), default="bci")
    parser.add_argument("--interpolation-method", choices=["linear", "clough_tocher"], default="linear")
    parser.add_argument("--cnn-pooling", choices=["early", "full_resolution"], default="early")
    parser.add_argument("--image-representation", choices=["chessboard", "interpolated"], default="chessboard")
    parser.add_argument("--database")
    parser.add_argument("--model-type", choices=["transformer", *VIT_MODELS], default="transformer")
    parser.add_argument("--split-protocol", choices=["default", "subject"], default="default")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--d-model", type=int, default=defaults.d_model)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=defaults.encoder_layers)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--embedding-type", choices=["sinusoidal", "learnable", "none"], default="sinusoidal")
    parser.add_argument("--conv-block-type", choices=["single", "multi"], default="multi")
    parser.add_argument("--pretrain-dataset", choices=list(CLASSES))
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="")
    parser.add_argument("--save-weights", action="store_true")
    args = vars(parser.parse_args())
    worker = args.pop("worker")
    if worker:
        execute_run(worker)
    else:
        config = ExperimentConfig(**args)
        run_id = create_run(config)
        print(f"Saved run: {run_id}", flush=True)
        execute_run(run_id)


if __name__ == "__main__":
    cli()

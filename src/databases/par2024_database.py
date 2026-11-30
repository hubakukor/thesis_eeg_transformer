"""Build separate trial caches for the three local par2024 FIF datasets."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import mne
import numpy as np

from src.databases.trial_schema import trial_relation

from src.databases.bci_database import encode_trial, decode_trial, sha256

ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    "par2024_inv": {"Stimulus/12": "right_hand", "Stimulus/13": "feet", "Stimulus/15": "subtract"},
    "par2024_two_cmd_b_global": {"Stimulus/12": "right_hand", "Stimulus/15": "subtract"},
    "par2024_two_cmd_c_global": {"Stimulus/13": "feet", "Stimulus/15": "subtract"},
}


def build_database(dataset, data_dir=None, output=None):
    labels = LABELS[dataset]
    folder = Path(data_dir) if data_dir else ROOT / "datasets" / dataset
    output = Path(output) if output else ROOT / "datasets" / f"{dataset}_trials.sqlite"
    files = sorted(folder.rglob("*raw.fif"))
    if not files:
        raise FileNotFoundError(f"No raw FIF recordings in {folder}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building")
    with staging.open("xb"):
        pass
    config = dict(converter_version=1, mne_version=mne.__version__, highpass_hz=2.0,
                  lowpass_hz=None, tmin=0.0, tmax=3.0, endpoint="inclusive", baseline=None,
                  normalization="none", resampling="none", dtype="float32", units="volts",
                  event_classes=labels, label_ids={name: i for i, name in enumerate(labels.values())},
                  artifact_rejection="no additional rejection; MNE annotation defaults")
    counts = Counter()
    try:
        with closing(sqlite3.connect(staging)) as connection, connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.executescript("""
                CREATE TABLE preprocessing(id INTEGER PRIMARY KEY, config_json TEXT NOT NULL UNIQUE);
                CREATE TABLE recordings(
                    id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, subject TEXT NOT NULL,
                    session TEXT NOT NULL, run INTEGER NOT NULL, original_sampling_rate REAL NOT NULL,
                    source_path TEXT NOT NULL UNIQUE, source_sha256 TEXT NOT NULL,
                    event_count INTEGER NOT NULL, trial_count INTEGER NOT NULL,
                    dropped_epochs_json TEXT NOT NULL);
                CREATE TABLE trials(
                    id INTEGER PRIMARY KEY,
                    recording_id INTEGER NOT NULL REFERENCES recordings(id),
                    preprocessing_id INTEGER NOT NULL REFERENCES preprocessing(id),
                    event_sample INTEGER NOT NULL, event_description TEXT NOT NULL,
                    class_name TEXT NOT NULL, sampling_rate REAL NOT NULL,
                    channel_names_json TEXT NOT NULL, signal_npy BLOB NOT NULL,
                    UNIQUE(recording_id, preprocessing_id, event_sample));
                CREATE INDEX trial_lookup ON trials(preprocessing_id, recording_id, class_name);
                CREATE INDEX recording_lookup ON recordings(subject, run);
            """)
            connection.execute("INSERT INTO preprocessing VALUES(1,?)", (json.dumps(config, sort_keys=True),))
            for index, path in enumerate(files, 1):
                match = re.fullmatch(r"(E\d+)R(\d+)_raw", path.stem)
                if not match:
                    raise ValueError(f"Unrecognized recording name: {path}")
                raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
                raw.filter(l_freq=2.0, h_freq=None, verbose="ERROR")
                events, ids = mne.events_from_annotations(raw, verbose="ERROR")
                selected = {desc: ids[desc] for desc in labels if desc in ids}
                events = events[np.isin(events[:, 2], list(selected.values()))]
                epochs = None
                dropped = []
                if len(events):
                    epochs = mne.Epochs(raw, events, selected, tmin=0, tmax=3,
                                        baseline=None, preload=True, verbose="ERROR")
                    dropped = [{"event_index": i, "reasons": list(reasons)}
                               for i, reasons in enumerate(epochs.drop_log) if reasons]
                data = epochs.get_data().astype(np.float32) if epochs is not None else []
                if len(data) and not np.isfinite(data).all():
                    raise ValueError(f"Nonfinite signal in {path}")
                rid = connection.execute(
                    "INSERT INTO recordings(dataset,subject,session,run,original_sampling_rate,"
                    "source_path,source_sha256,event_count,trial_count,dropped_epochs_json) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (dataset, match[1], "unspecified", int(match[2]), float(raw.info["sfreq"]),
                     str(path.resolve()), sha256(path), len(events), len(data), json.dumps(dropped))).lastrowid
                reverse = {code: desc for desc, code in selected.items()}
                for signal, event in zip(data, epochs.events if epochs is not None else []):
                    desc = reverse[int(event[2])]
                    tid = connection.execute(
                        "INSERT INTO trials(recording_id,preprocessing_id,event_sample,event_description,"
                        "class_name,sampling_rate,channel_names_json,signal_npy) VALUES(?,1,?,?,?,?,?,?)",
                        (rid, int(event[0]), desc, labels[desc], float(raw.info["sfreq"]),
                         json.dumps(epochs.ch_names), encode_trial(signal))).lastrowid
                    saved = connection.execute("SELECT signal_npy FROM trials WHERE id=?", (tid,)).fetchone()[0]
                    if not np.array_equal(signal, decode_trial(saved)):
                        raise ValueError(f"Array verification failed: {tid}")
                    counts[labels[desc]] += 1
                connection.commit()
                if index % 20 == 0 or index == len(files):
                    print(f"{dataset}: verified {index}/{len(files)} recordings; "
                          f"{sum(counts.values())} trials", flush=True)
            if not counts:
                raise ValueError("No matching trials extracted")
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Integrity check failed")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Foreign key check failed")
        staging.rename(output)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    print(f"Created {output.name}: {dict(counts)}, {output.stat().st_size / 1024**2:.1f} MiB", flush=True)


def load_par2024_trials(dataset, database=None, subjects=None, trial_ids=None):
    """Return unnormalized X, integer y, channel names, and trial metadata."""
    class_ids = {name: i for i, name in enumerate(LABELS[dataset].values())}
    database = Path(database) if database else ROOT / "datasets" / f"{dataset}_trials.sqlite"
    query = """SELECT t.id,r.subject,r.run,t.event_sample,t.class_name,t.sampling_rate,
                      t.channel_names_json,t.signal_npy FROM {trial_table} t
               JOIN recordings r ON r.id=t.recording_id"""
    params = []
    if subjects is not None:
        params = list(subjects)
        if not params:
            raise ValueError("subjects must not be empty")
        query += " WHERE r.subject IN (" + ",".join("?" for _ in params) + ")"
    signals, targets, metadata = [], [], []
    channels, rate, shape = None, None, None
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        query = query.format(trial_table=trial_relation(connection))
        if trial_ids is not None:
            query += (" AND " if subjects is not None else " WHERE ")
            query += "t.id IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(trial_ids)))
        for tid, subject, run, sample, label, sfreq, names, blob in connection.execute(query + " ORDER BY t.id", params):
            names, signal = json.loads(names), decode_trial(blob)
            if channels is None:
                channels, rate, shape = names, sfreq, signal.shape
            if names != channels or sfreq != rate or signal.shape != shape:
                raise ValueError("Selected trials have incompatible channels, rates, or shapes")
            signals.append(signal)
            targets.append(class_ids[label])
            metadata.append(dict(trial_id=tid, subject=subject, run=run,
                                 event_sample=sample, sampling_rate=sfreq))
    if not signals:
        raise ValueError("No matching trials")
    return np.stack(signals), np.asarray(targets, dtype=np.int64), channels, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *LABELS], default="all")
    args = parser.parse_args()
    for name in LABELS if args.dataset == "all" else [args.dataset]:
        build_database(name)

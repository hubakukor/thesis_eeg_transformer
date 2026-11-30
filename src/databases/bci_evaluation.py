"""Import the official BCI IV 2a evaluation sessions into the local cache."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
from zipfile import ZipFile

import mne
import numpy as np
from scipy.io import loadmat

from src.databases.bci_database import CLASSES, encode_trial, sha256


def import_evaluation(database, recordings, labels_zip):
    # An evaluation recording contains all four classes under cue 783.
    # Store its resolved official event code separately from the original cue.
    with ZipFile(labels_zip) as archive, closing(sqlite3.connect(database)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS evaluation_labels (
            trial_id INTEGER PRIMARY KEY REFERENCES trials(id),
            resolved_event TEXT NOT NULL,
            label_file TEXT NOT NULL,
            label_sha256 TEXT NOT NULL,
            label_index INTEGER NOT NULL)""")
        paths = sorted(Path(recordings).glob("A??E.gdf"))
        if len(paths) != 9:
            raise ValueError("Expected nine evaluation GDF files")
        if db.execute("SELECT 1 FROM recordings WHERE session='E'").fetchone():
            raise ValueError("Evaluation sessions already exist")
        for path in paths:
            filename = path.stem + ".mat"
            entry, = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == filename]
            payload = archive.read(entry)
            y = loadmat(BytesIO(payload))["classlabel"].ravel()
            if not np.array_equal(np.sort(y), np.repeat([1, 2, 3, 4], 72)):
                raise ValueError(f"Unexpected official labels in {filename}")
            digest = hashlib.sha256(payload).hexdigest()
            raw = mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")
            raw.drop_channels(["EOG-left", "EOG-central", "EOG-right"])
            raw.filter(2.0, None, verbose="ERROR")
            events, _ = mne.events_from_annotations(raw, event_id={"783": 783}, verbose="ERROR")
            if len(events) != len(y):
                raise ValueError(f"Cue/label count mismatch in {path}")
            epochs = mne.Epochs(raw, events, {"evaluation cue": 783}, tmin=0, tmax=4,
                                baseline=None, preload=True, verbose="ERROR")
            data = epochs.get_data().astype(np.float32)
            if data.shape != (288, 22, 1001) or not np.isfinite(data).all():
                raise ValueError(f"Unexpected evaluation epochs in {path}")
            names = json.dumps(epochs.ch_names)
            reference = db.execute("""
                SELECT t.channel_names_json, r.sampling_rate, r.event_group
                FROM trials t JOIN recordings r ON r.id=t.recording_id
                WHERE r.subject=? AND r.session='T' LIMIT 1
            """, (path.stem[:-1],)).fetchone()
            if reference is None or reference[:2] != (names, raw.info["sfreq"]):
                raise ValueError(f"Training and evaluation channels or rates differ for {path}")
            rid = db.execute("""
                INSERT INTO recordings(dataset,subject,session,source_path,source_sha256,sampling_rate,event_group)
                VALUES ('BCICIV_2a',?,'E',?,?,?,?)
            """, (path.stem[:-1], str(path.resolve()), sha256(path), reference[1], reference[2])).lastrowid
            for signal, event, index in zip(data, epochs.events, epochs.selection):
                tid = db.execute("""
                    INSERT INTO trials(recording_id,event_sample,event_description,channel_names_json,signal_npy)
                    VALUES (?,?,'783',?,?)
                """, (rid, int(event[0]), names, encode_trial(signal))).lastrowid
                db.execute("INSERT INTO evaluation_labels VALUES (?,?,?,?,?)",
                           (tid, tuple(CLASSES)[int(y[index])-1], filename, digest, int(index)))
            print(f"Imported {path.name} with {len(data)} labels", flush=True)
        db.execute("DROP VIEW trial_details")
        db.execute("""CREATE VIEW trial_details AS
            SELECT t.*, r.sampling_rate, e.class_name
            FROM trials t JOIN recordings r ON r.id=t.recording_id
            LEFT JOIN evaluation_labels l ON l.trial_id=t.id
            JOIN event_classes e ON e.event_group=r.event_group
                AND e.event_description=COALESCE(l.resolved_event,t.event_description)""")
        if db.execute("SELECT count(*) FROM trial_details").fetchone() != db.execute(
                "SELECT count(*) FROM trials").fetchone():
            raise ValueError("Some trials did not resolve to a class")
        if db.execute("PRAGMA foreign_key_check").fetchone() or db.execute(
                "PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Database integrity check failed")
        db.execute("UPDATE preprocessing SET config_text=config_text || ?",
                   ("evaluation: E.gdf cue 783 with official per-trial MAT classlabel vectors\n",))
    sidecar = Path(database).with_suffix(".preprocessing.txt")
    with closing(sqlite3.connect(database)) as db:
        sidecar.write_text(db.execute("SELECT config_text FROM preprocessing").fetchone()[0],
                           encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_zip", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "datasets"
    import_evaluation(root / "bci_trials.sqlite", root / "BCICIV_2a_gdf", args.labels_zip)

"""Normalize existing trial caches without reprocessing their signals."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile


def trial_relation(connection):
    """Expose semantic labels and rates for either cache schema."""
    normalized = connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='event_classes' AND type='table'"
    ).fetchone()
    return "trial_details" if normalized else "trials"


def experiment_trials(database, dataset):
    """Read filter choices without loading signal arrays."""
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        relation = trial_relation(db)
        where = "WHERE r.task_type='imagery'" if dataset == "physionet" else ""
        return db.execute(f"""
            SELECT t.id, r.session, r.subject, t.class_name, t.event_sample
            FROM {relation} t JOIN recordings r ON r.id=t.recording_id
            {where} ORDER BY t.id
        """).fetchall()


def preprocessing_description(connection):
    if trial_relation(connection) == "trial_details":
        return [row[0] for row in connection.execute("SELECT config_text FROM preprocessing")]
    return [json.loads(row[0]) for row in connection.execute("SELECT config_json FROM preprocessing ORDER BY id")]


def normalize_cache(source, destination):
    """Write a new database and companion text file, preserving the original."""
    source, destination = Path(source), Path(destination)
    description = destination.with_suffix(".preprocessing.txt")
    if destination.exists() or description.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder) / "cache.sqlite"
        with closing(sqlite3.connect(staging, uri=True)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("ATTACH DATABASE ? AS old", (source.resolve().as_uri() + "?mode=ro",))
            configs = db.execute("SELECT id, config_json FROM old.preprocessing").fetchall()
            if len(configs) != 1:
                raise ValueError("Expected one preprocessing configuration")
            config_id, payload = configs[0]
            config_text = "".join(
                f"{key}: {value}\n" for key, value in sorted(json.loads(payload).items())
            )
            if db.execute("SELECT 1 FROM old.trials WHERE preprocessing_id != ? LIMIT 1",
                          (config_id,)).fetchone():
                raise ValueError("Trials use another preprocessing configuration")
            if db.execute("""SELECT recording_id FROM old.trials GROUP BY recording_id
                             HAVING MIN(sampling_rate) != MAX(sampling_rate)""").fetchone():
                raise ValueError("Recording has multiple stored sampling rates")
            schema = db.execute(
                "SELECT sql FROM old.sqlite_schema WHERE name='recordings' AND type='table'"
            ).fetchone()[0]
            db.execute(schema)
            db.execute("INSERT INTO recordings SELECT * FROM old.recordings")
            columns = {row[1] for row in db.execute("PRAGMA table_info(recordings)")}
            physionet = "task_type" in columns
            db.execute("ALTER TABLE recordings ADD COLUMN sampling_rate REAL CHECK(sampling_rate > 0)")
            db.execute("ALTER TABLE recordings ADD COLUMN event_group TEXT NOT NULL DEFAULT 'default'")
            db.execute("""UPDATE recordings SET sampling_rate=(SELECT t.sampling_rate
                          FROM old.trials t WHERE t.recording_id=recordings.id LIMIT 1)""")
            if physionet:
                db.execute("""UPDATE recordings SET event_group=CASE
                              WHEN run IN (3,4,7,8,11,12) THEN 'unilateral' ELSE 'bilateral' END""")
            if "original_sampling_rate" in columns and not physionet:
                db.execute("UPDATE recordings SET sampling_rate=original_sampling_rate WHERE sampling_rate IS NULL")
            db.executescript("""
                CREATE TABLE preprocessing(
                    id INTEGER PRIMARY KEY CHECK(id=1), config_text TEXT NOT NULL);
                CREATE TABLE event_classes(
                    event_group TEXT NOT NULL, event_description TEXT NOT NULL,
                    class_name TEXT NOT NULL, PRIMARY KEY(event_group,event_description));
                CREATE TABLE trials(
                    id INTEGER PRIMARY KEY,
                    recording_id INTEGER NOT NULL REFERENCES recordings(id),
                    event_sample INTEGER NOT NULL, event_description TEXT NOT NULL,
                    channel_names_json TEXT NOT NULL, signal_npy BLOB NOT NULL,
                    UNIQUE(recording_id,event_sample));
                CREATE VIEW trial_details AS
                    SELECT t.*, r.sampling_rate, e.class_name
                    FROM trials t JOIN recordings r ON r.id=t.recording_id
                    JOIN event_classes e ON e.event_group=r.event_group
                        AND e.event_description=t.event_description;
            """)
            db.execute("INSERT INTO preprocessing VALUES(1,?)", (config_text,))
            db.execute("""INSERT INTO event_classes
                          SELECT DISTINCT r.event_group,t.event_description,t.class_name
                          FROM old.trials t JOIN recordings r ON r.id=t.recording_id""")
            db.execute("""INSERT INTO trials SELECT id,recording_id,event_sample,event_description,
                          channel_names_json,signal_npy FROM old.trials""")
            db.execute("CREATE INDEX trial_event_lookup ON trials(event_description)")
            db.execute("CREATE INDEX recording_lookup ON recordings(subject" +
                       (", task_type, run" if physionet else ", run" if "run" in columns else "") + ")")
            mismatch = db.execute("""SELECT 1 FROM old.trials o
                LEFT JOIN trials n ON n.id=o.id
                LEFT JOIN recordings r ON r.id=n.recording_id
                LEFT JOIN event_classes e ON e.event_group=r.event_group
                    AND e.event_description=n.event_description
                WHERE n.id IS NULL OR e.class_name IS NOT o.class_name
                   OR r.sampling_rate IS NOT o.sampling_rate
                   OR n.signal_npy IS NOT o.signal_npy LIMIT 1""").fetchone()
            if mismatch or db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Migrated trials failed verification")
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Migrated SQLite database failed quick_check")
        text_staging = Path(folder) / "preprocessing.txt"
        text_staging.write_text(config_text, encoding="utf-8")
        description.hardlink_to(text_staging)
        try:
            destination.hardlink_to(staging)
        except BaseException:
            description.unlink()
            raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    normalize_cache(args.source, args.destination)

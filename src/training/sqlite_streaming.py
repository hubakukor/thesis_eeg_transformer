"""Bounded-memory SQLite signal access for raw-EEG augmentation experiments."""
from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import torch
from torch.utils.data import Dataset
from src.databases.trial_schema import trial_relation
from src.training.experiments import CLASSES


def connect(database):
    db = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA cache_size=-4096')  # Bound each connection's page cache to 4 MiB.
    return db


class SQLiteSignals:
    """Signal IDs and dimensions only; slicing never materializes signal arrays."""
    def __init__(self, database, ids, shape):
        self.database = str(database)
        self.ids = np.asarray(ids, dtype=np.int64)
        self.shape = (len(self.ids), *shape)

    def __getitem__(self, indices):
        return SQLiteSignals(self.database, np.atleast_1d(self.ids[indices]), self.shape[1:])


def load_stream_index(database, dataset, trial_ids=None):
    """Read metadata and one signal to establish shape; exclude execution trials."""
    with closing(connect(database)) as db:
        relation = trial_relation(db)
        columns = {r[1] for r in db.execute('PRAGMA table_info(recordings)')}
        run = 'r.run' if 'run' in columns else 'NULL'
        session = 'r.session' if 'session' in columns else 'NULL'
        where, params = [], []
        if dataset == 'physionet':
            where.append("r.task_type='imagery'")
        if trial_ids is not None:
            where.append('t.id IN (SELECT value FROM json_each(?))')
            params.append(json.dumps([int(i) for i in trial_ids]))
        query = f'''SELECT t.id,r.subject,{session},{run},t.event_sample,t.class_name,
                    t.sampling_rate,t.channel_names_json
                    FROM {relation} t JOIN recordings r ON r.id=t.recording_id'''
        if where:
            query += ' WHERE ' + ' AND '.join(where)
        rows = db.execute(query + ' ORDER BY t.id', params).fetchall()
        if not rows:
            raise ValueError('No matching trials')
        channels, rate = json.loads(rows[0][7]), rows[0][6]
        if any(json.loads(r[7]) != channels or r[6] != rate for r in rows):
            raise ValueError('Incompatible channels or rates')
        first = np.load(io.BytesIO(db.execute('SELECT signal_npy FROM trials WHERE id=?',
                                              (rows[0][0],)).fetchone()[0]), allow_pickle=False)
    labels = {name.replace(' ', '_'): i for i, name in enumerate(CLASSES[dataset])}
    y = np.array([labels[r[5]] for r in rows], dtype=np.int64)
    metadata = [dict(trial_id=r[0], subject=r[1], session=r[2], run=r[3],
                     event_sample=r[4], sampling_rate=r[6]) for r in rows]
    return SQLiteSignals(database, [r[0] for r in rows], first.shape), y, channels, metadata


class SQLiteTrialDataset(Dataset):
    """Read a batch in one query; synthetic trials are deterministic virtual entries.

    Connections are opened lazily per process and excluded from pickled state.
    No signal cache or synthetic signal arrays are retained between batches.
    """
    def __init__(self, signals, labels, mean=None, std=None, source_indices=(),
                 noise_strength=0., seed=42, noise_scale=None, splices=None):
        self.signals = signals
        self.original_labels = np.asarray(labels, dtype=np.int64)
        self.source_indices = np.asarray(source_indices, dtype=np.int64)
        self.labels = np.concatenate([self.original_labels, self.original_labels[self.source_indices]])
        self.mean, self.std = mean, std
        self.noise_strength, self.seed = noise_strength, seed
        self.noise_scale = noise_scale
        self.splices = splices
        self.crop_samples = None
        self.eval_starts = None
        self.epoch = 0
        self._db = None
        self._pid = None

    def __len__(self):
        return len(self.labels)

    def close(self):
        if getattr(self, "_db", None) is not None:
            self._db.close()
            self._db = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        return {**self.__dict__, '_db': None, '_pid': None}

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        if self._db is None or self._pid != os.getpid():
            self.close()
            self._db, self._pid = connect(self.signals.database), os.getpid()
        n = len(self.original_labels)
        sources = [i if i < n else int(self.source_indices[i-n]) for i in indices]
        ids = [int(self.signals.ids[i]) for i in sources]
        partners = {i: int(self.signals.ids[self.splices[i-n][0]])
                    for i in indices if self.splices is not None and i >= n}
        requested = list(dict.fromkeys([*ids, *partners.values()]))
        rows = self._db.execute('SELECT id,signal_npy FROM trials WHERE id IN '
                                '(SELECT value FROM json_each(?))', (json.dumps(requested),))
        signals = {}
        for tid, blob in rows:
            x = np.load(io.BytesIO(blob), allow_pickle=False).astype(np.float32, copy=False)
            if x.shape != self.signals.shape[1:] or not np.isfinite(x).all():
                raise ValueError(f'Invalid signal shape or values in trial {tid}')
            signals[tid] = x
        result = []
        for index, tid in zip(indices, ids):
            x = signals[tid]
            if index in partners:
                cut = self.splices[index-n][1]
                x = np.concatenate((x[:, :cut], signals[partners[index]][:, cut:]), axis=1)
            if self.mean is not None:
                x = (x - self.mean[0]) / self.std[0]
            if index >= n and self.splices is None and self.noise_strength > 0:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, index-n]))
                x = (x + rng.normal(size=x.shape) * self.noise_scale[0] * self.noise_strength).astype(np.float32)
            if not np.isfinite(x).all():
                raise ValueError(f'Nonfinite normalized trial {tid}')
            if self.crop_samples is not None:
                length = self.crop_samples
                if self.eval_starts is None:
                    rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
                    start = rng.integers(x.shape[-1] - length + 1)
                    x = np.ascontiguousarray(x[:, start:start + length])
                else:
                    x = np.stack([x[:, start:start + length] for start in self.eval_starts])
            result.append((torch.from_numpy(x), int(self.labels[index])))
        return result


def streaming_stats(signals, labels, batch_size=32, check_cancel=lambda: None):
    """Stable parallel-variance accumulation using only original training signals."""
    dataset = SQLiteTrialDataset(signals, labels)
    count, mean, m2 = 0, None, None
    try:
        for start in range(0, len(dataset), batch_size):
            check_cancel()
            samples = dataset.__getitems__(list(range(start, min(start+batch_size, len(dataset)))))
            x = np.stack([s[0].numpy() for s in samples]).astype(np.float64)
            k = x.shape[0] * x.shape[2]
            batch_mean = x.mean(axis=(0, 2), keepdims=True)
            batch_m2 = ((x - batch_mean)**2).sum(axis=(0, 2), keepdims=True)
            if mean is None:
                mean, m2 = batch_mean, batch_m2
            else:
                delta = batch_mean - mean
                m2 += batch_m2 + delta**2 * count*k/(count+k)
                mean += delta*k/(count+k)
            count += k
    finally:
        dataset.close()
    raw_std = np.sqrt(m2/count)
    std = np.maximum(raw_std, np.finfo(np.float32).eps)
    return mean.astype(np.float32), std.astype(np.float32), (raw_std/std).astype(np.float32)


def plan_splices(labels, subjects, samples, ratio, seed):
    """Allocate synthetic counts by class, then draw distinct within-subject pairs."""
    from src.training.data_augmentation import sample_source_indices

    desired = sample_source_indices(labels, ratio, seed)
    rng = np.random.default_rng(seed)
    groups = {}
    for i, (subject, label) in enumerate(zip(subjects, labels, strict=True)):
        groups.setdefault((subject, label), []).append(i)
    eligible = {}
    for (_, label), indices in groups.items():
        if len(indices) >= 2:
            for index in indices:
                eligible.setdefault(label, {})[index] = indices
    sources, splices = [], []
    for label in labels[desired]:
        candidates = eligible.get(label)
        if not candidates or samples < 2:
            raise ValueError(f"Cannot splice class {label}: need two training trials from one subject and at least two samples")
        first = int(rng.choice(list(candidates)))
        second = int(rng.choice([i for i in candidates[first] if i != first]))
        cut = int(np.clip(round(samples * rng.uniform(.35, .65)), 1, samples - 1))
        sources.append(first)
        splices.append((second, cut))
    return sources, splices


def prepare_streaming(train, test, validation, y_train, y_test, y_val, protocol, seed, check_cancel,
                      train_subjects=None, sampling_rate=None):
    from src.training.data_augmentation import sample_source_indices
    mean, std, noise_scale = streaming_stats(train, y_train, check_cancel=check_cancel)
    if protocol.get("method") == "crop":
        ratio = protocol["ratio"]
        if ratio not in (0, 1):
            raise ValueError("Crop study ratios must be 0 (full trial) or 1 (one crop per trial)")
        datasets = tuple(SQLiteTrialDataset(signals, labels, mean, std, seed=seed)
                         for signals, labels in ((train, y_train), (test, y_test), (validation, y_val)))
        additional = protocol.get("additional_crop_ratio", 0)
        if additional:
            if not ratio:
                raise ValueError("Additional crop entries require cropping enabled")
            sources = sample_source_indices(y_train, additional, seed+10000)
            datasets = (SQLiteTrialDataset(train, y_train, mean, std, sources, seed=seed), *datasets[1:])
        record = dict(method="crop", ratio=ratio, seed=seed, original_count=len(y_train),
                      synthetic_count=len(datasets[0].source_indices), additional_crop_ratio=additional,
                      loading="sqlite_streaming_v1")
        if ratio:
            length = round(protocol["crop_seconds"] * sampling_rate)
            count = protocol["eval_crops"]
            if not 1 <= length <= train.shape[-1] or count < 1:
                raise ValueError("Crop duration must fit within a trial and eval-crops must be positive")
            room = train.shape[-1] - length
            starts = ([room // 2] if count == 1 else
                      np.unique(np.linspace(0, room, count).round().astype(int)).tolist())
            for dataset in datasets:
                dataset.crop_samples = length
            for dataset in datasets[1:]:
                dataset.eval_starts = starts
            record.update(crop_samples=length, crop_seconds=length / sampling_rate,
                          eval_crop_starts=starts)
        return (*datasets, mean, std, record)
    if protocol.get("method") == "splice":
        sources, splices = plan_splices(y_train, train_subjects, train.shape[-1], protocol["ratio"], seed+10000)
        train_ds = SQLiteTrialDataset(train, y_train, mean, std, sources, splices=splices)
        record = dict(method="splice", ratio=protocol["ratio"], seed=seed+10000,
                      original_count=len(y_train), synthetic_count=len(sources),
                      cut_range=[.35, .65], loading="sqlite_streaming_v1",
                      pairs=[dict(first_trial_id=int(train.ids[first]), second_trial_id=int(train.ids[second]),
                                  cut_sample=cut) for first, (second, cut) in zip(sources, splices)])
        return (train_ds, SQLiteTrialDataset(test, y_test, mean, std),
                SQLiteTrialDataset(validation, y_val, mean, std), mean, std, record)
    indices = sample_source_indices(y_train, protocol['ratio'], seed+10000)
    strength = protocol['noise_strength']
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('Noise strength must be finite and nonnegative')
    train_ds = SQLiteTrialDataset(train, y_train, mean, std, indices, strength, seed+10000, noise_scale)
    test_ds = SQLiteTrialDataset(test, y_test, mean, std)
    val_ds = SQLiteTrialDataset(validation, y_val, mean, std)
    record = dict(ratio=protocol['ratio'], noise_strength=strength, seed=seed+10000,
                  original_count=len(y_train), synthetic_count=len(indices), source_indices=indices.tolist(),
                  channel_noise_std=(noise_scale.ravel()*strength).tolist(),
                  noise_generation='fixed per synthetic index; SeedSequence(seed, index)',
                  loading='sqlite_streaming_v1')
    return train_ds, test_ds, val_ds, mean, std, record

"""Local Streamlit interface: python -m streamlit run src/ui/dashboard.py."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st
from src.databases.trial_schema import experiment_trials
from src.training.experiments import transfer_class_overlap

from src.training.experiments import (ACTIVE, CLASSES, ROOT, RUNS_DIR, ExperimentConfig, cancel_run,
                         get_epochs, get_run, list_runs, recover_interrupted_runs, start_run)


st.set_page_config(page_title="EEG Experiment Lab", layout="wide")
st.title("EEG Classification Experiments")
st.caption("Configure a Transformer run, follow training, and compare saved experiments.")


def comparison_frame(runs):
    rows = []
    for run in runs:
        config = json.loads(run["config_json"])
        result = json.loads(run["result_json"]) if run["result_json"] else {}
        classes = result.get("class_names") or config.get("labels") or CLASSES[config["dataset"]]
        rows.append({"run_id": run["id"], "name": config["name"], "dataset": config["dataset"],
                     "status": run["status"],
                     "test_accuracy": result.get("accuracy"),
                     "balanced_accuracy": result.get("balanced_accuracy"),
                     "test_loss": result.get("test_loss"),
                     "pretrain_dataset": config.get("pretrain_dataset") or "None",
                     "pretrain_epochs": config.get("pretrain_epochs") if config.get("pretrain_dataset") else None,
                     "classes": ", ".join(classes), "class_count": len(classes),
                     "sessions": ", ".join(config.get("sessions") or []) or "All",
                     "subjects": ", ".join(config.get("subjects") or []) or "All",
                     "selected_trials": str(len(config["trial_ids"])) if config.get("trial_ids") else "All",
                     "epochs": config["epochs"], "batch_size": config["batch_size"],
                     "learning_rate": config["lr"], "seed": config["seed"],
                     "created_utc": run["created_at"],
                     "duration_seconds": result.get("elapsed_seconds")})
    return pd.DataFrame(rows)


def show_details(run):
    config = json.loads(run["config_json"])
    st.write(f"**{config['name'] or run['id']}** · {config['dataset'].upper()} · {run['status']}")
    if run["result_json"]:
        result = json.loads(run["result_json"])
        if result.get("validation_history"):
            with st.expander(f"T validation history · best epoch {result['best_epoch']}"):
                st.dataframe(pd.DataFrame(result["validation_history"]), hide_index=True)
        if result.get("pretraining"):
            source = result["pretraining"]
            st.caption(f"Pretrained on {source['dataset']} for {source['epochs']} epochs")
            if source.get("alignment"):
                alignment = source["alignment"]
                st.caption(f"Shared input: {len(alignment['channels'])} electrodes, "
                           f"{alignment['sampling_rate']:g} Hz, {alignment['samples']} samples")
            with st.expander("Pretraining history"):
                history = pd.DataFrame(source["epoch_history"]).set_index("epoch")
                st.line_chart(history[["loss", "accuracy"]])
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{result['accuracy']:.2%}")
        b.metric("Balanced accuracy", f"{result['balanced_accuracy']:.2%}")
        c.metric("Test loss", f"{result['test_loss']:.4f}")
        st.caption(f"Train: {result['train_count']:,} · Test: {result['test_count']:,} · "
                   f"Duration: {result['elapsed_seconds']:.1f}s · Device: {result['device']}")
        st.write("Confusion matrix — rows: true class; columns: predicted class")
        matrix = pd.DataFrame(result["confusion_matrix"], index=result["class_names"], columns=result["class_names"])
        st.dataframe(matrix.style.background_gradient(cmap="Blues", axis=None), width="stretch")
        with st.expander("Class distribution"):
            st.dataframe(pd.DataFrame({"class": result["class_names"],
                                       "train": result["train_class_counts"],
                                       "test": result["test_class_counts"]}), hide_index=True)
        st.download_button("Download full result JSON", run["result_json"],
                           file_name=f"{run['id']}_result.json", mime="application/json", key=f"json_{run['id']}")
    epochs = get_epochs(run["id"])
    if epochs:
        frame = pd.DataFrame(epochs).set_index("epoch")
        left, right = st.columns(2)
        left.line_chart(frame[["loss"]], x_label="Epoch", y_label="Training loss")
        right.line_chart(frame[["accuracy"]], x_label="Epoch", y_label="Training accuracy")
    with st.expander("Saved configuration"):
        st.json(config)
    if run["error"]:
        st.error(run["error"])
    log = RUNS_DIR / run["id"] / "worker.log"
    if log.exists():
        with st.expander("Training log"):
            st.code(log.read_text(encoding="utf-8", errors="replace")[-16000:], language="text")


with st.sidebar:
    st.header("New experiment")
    from src.databases.dataset_download import FILE_IDS, download_dataset

    dataset = st.selectbox("Dataset", list(CLASSES), format_func=lambda v: {
        "bci": "BCI IV 2a", "physionet": "PhysioNet · imagery only",
    }.get(v, v))
    if dataset in FILE_IDS and st.button("Download dataset", width="stretch"):
        try:
            with st.spinner("Checking dataset and downloading if needed. Large files may take several minutes..."):
                path, downloaded = download_dataset(dataset)
            if downloaded:
                st.success(f"Downloaded and validated: {path.name}")
            else:
                st.info(f"Already in the project's datasets folder: {path.name}")
        except Exception as exc:
            st.error(f"Dataset download failed: {exc}")
    database = ROOT / "datasets" / f"{dataset}_trials.sqlite"
    labels, subjects, trial_ids = [], [], []
    rows = []
    with st.expander("Training data filters"):
        st.caption("Leave a filter empty to include all matching values.")
        if database.is_file():
            rows = experiment_trials(database, dataset)
            subjects = st.multiselect("Subjects", sorted({row[2] for row in rows}), key=f"subjects_{dataset}")
            rows = [row for row in rows if not subjects or row[2] in subjects]
            labels = st.multiselect("Classes", sorted({row[3].replace("_", " ") for row in rows}),
                                    key=f"labels_{dataset}")
            rows = [row for row in rows if not labels or row[3].replace("_", " ") in labels]
            options = {tid: f"{tid} · {subject} · {label.replace('_', ' ')}"
                       for tid, _, subject, label, _ in rows}
            trial_ids = st.multiselect("Trial IDs", list(options), format_func=options.__getitem__,
                                       key=f"trials_{dataset}")
            st.caption(f"{len(trial_ids or options):,} matching trials")
    pretrain_dataset = st.selectbox(
        "Pretraining dataset", [None, *(name for name in CLASSES if name != dataset)],
        format_func=lambda name: name or "None (train from scratch)",
        help="Transfer uses shared classes and electrodes and aligns sampling rates in memory. "
             "The main dataset filters define the fine-tuning and test trials.",
        key=f"pretrain_{dataset}",
    )
    transfer_ready = True
    if pretrain_dataset:
        source_db = ROOT / "datasets" / f"{pretrain_dataset}_trials.sqlite"
        if not source_db.is_file():
            st.warning(f"Pretraining database is missing: {source_db.name}")
            transfer_ready = False
        else:
            selected = set(trial_ids)
            target_rows = [row for row in rows if not selected or row[0] in selected]
            shared, _ = transfer_class_overlap(
                pretrain_dataset, dataset,
                {row[3].replace("_", " ") for row in target_rows},
                {row[2] for row in target_rows},
            )
            st.write("**Shared classes** " + (", ".join(sorted(shared)) or "None"))
            if len(shared) < 2:
                st.warning("Transfer learning requires at least two shared classes.")
                transfer_ready = False
    with st.form("experiment_form"):
        name = st.text_input("Experiment name", placeholder="Optional descriptive name", max_chars=120)
        pretrain_epochs = st.number_input("Pretraining epochs", min_value=1, max_value=1000, value=5, step=1)
        epochs = st.number_input("Epochs", min_value=1, max_value=1000, value=5, step=1)
        batch_size = st.selectbox("Batch size", [1, 2, 4, 8, 16, 32, 64], index=3)
        lr = st.number_input("Learning rate", min_value=0.0000001, max_value=1.0,
                             value=0.0005, step=0.0001, format="%.7f")
        seed = st.number_input("Random seed", min_value=0, max_value=4294967295, value=42, step=1)
        save_weights = st.checkbox("Save trained model weights", value=True)
        submitted = st.form_submit_button("Start experiment", type="primary", width="stretch", disabled=not transfer_ready)
    st.caption(("BCI: 80/20 within T for training and validation, then E for testing. "
                if dataset == "bci" else "Fixed 80/20 stratified trial split. ") +
               "Training-only channel z-score · "
               "AdamW · full trials · one active experiment at a time.")
    if not database.exists():
        st.error(f"Missing database: {database.name}")
    if submitted:
        try:
            config = ExperimentConfig(dataset=dataset, epochs=int(epochs), batch_size=batch_size,
                                      lr=float(lr), seed=int(seed), name=name, save_weights=save_weights,
                                      labels=labels or None,
                                      subjects=subjects or None, trial_ids=trial_ids or None,
                                      pretrain_dataset=pretrain_dataset, pretrain_epochs=int(pretrain_epochs))
            st.session_state["selected_run"] = start_run(config)
            st.success("Experiment started")
        except Exception as exc:
            st.error(str(exc))

live, history = st.tabs(["Live experiment", "Compare saved results"])


@st.fragment(run_every="2s")
def live_panel():
    recover_interrupted_runs()
    runs = list_runs()
    active = next((run for run in runs if run["status"] in ACTIVE), None)
    selected = get_run(st.session_state.get("selected_run", ""))
    run = active or selected or (runs[0] if runs else None)
    if run is None:
        st.write("Choose a dataset and training parameters, then start your first experiment.")
        return
    progress = json.loads(run["progress_json"])
    if run["status"] in ACTIVE:
        stage = progress.get("stage", "queued").replace("_", " ").title()
        epoch = progress.get("epoch")
        phase_epochs = progress.get("phase_epochs", json.loads(run["config_json"])["epochs"])
        text = stage + (f" · epoch {epoch}/{phase_epochs}" if epoch else "")
        st.progress(min(float(progress.get("fraction", 0)), 1.0), text=text)
        if progress.get("batch"):
            st.caption(f"Batch {progress['batch']}/{progress['batches']}")
        if st.button("Cancel experiment", disabled=run["status"] == "cancelling"):
            cancel_run(run["id"])
            st.rerun(scope="fragment")
        if run["status"] == "cancelling":
            st.caption("Cancellation requested. Waiting for the current loading step or batch to finish.")
    elif run["status"] == "completed":
        st.success("Experiment completed and saved")
    elif run["status"] == "cancelled":
        st.warning("Experiment cancelled; partial training history was retained.")
    show_details(run)


with live:
    live_panel()

with history:
    st.button("Refresh saved results")
    runs = list_runs()
    dataset_filter = st.selectbox("Filter results by dataset", ["all", *CLASSES])
    runs = [r for r in runs if dataset_filter == "all" or json.loads(r["config_json"])["dataset"] == dataset_filter]
    source_filter = st.selectbox("Filter by pretraining dataset", ["Any", "None", *CLASSES])
    if source_filter != "Any":
        runs = [r for r in runs if
                (json.loads(r["config_json"]).get("pretrain_dataset") or "None") == source_filter]
    class_count = st.selectbox("Number of classes", ["Any", 2, 3, 4, 5])
    required_classes = st.multiselect("Classes used", sorted({label for names in CLASSES.values() for label in names}))
    session_filter = st.text_input("Session used", help="Matches an explicitly selected session.").strip()
    subject_filter = st.text_input("Subject used", help="Matches an explicitly selected subject.").strip()
    trial_filter = st.number_input("Selected trial ID", min_value=0, value=0,
                                   help="0 includes all runs. Positive IDs match explicit trial selections.")
    filtered = []
    for run in runs:
        config = json.loads(run["config_json"])
        result = json.loads(run["result_json"]) if run["result_json"] else {}
        classes = result.get("class_names") or config.get("labels") or CLASSES[config["dataset"]]
        if (class_count == "Any" or len(classes) == class_count) and set(required_classes) <= set(classes):
            if session_filter and session_filter not in (config.get("sessions") or []):
                continue
            if subject_filter and subject_filter not in (config.get("subjects") or []):
                continue
            if trial_filter and trial_filter not in (config.get("trial_ids") or []):
                continue
            filtered.append(run)
    runs = filtered
    if runs:
        frame = comparison_frame(runs)
        sort_options = {
            "Name": "name",
            "Test accuracy": "test_accuracy",
            "Balanced accuracy": "balanced_accuracy",
        }
        order = st.selectbox("Sort results by", list(sort_options))
        if order == "Name":
            frame = frame.sort_values("name", key=lambda names: names.str.casefold(), kind="stable")
        else:
            frame = frame.sort_values(sort_options[order], ascending=False, na_position="last",
                                      kind="stable")
        run_ids = frame["run_id"].tolist()
        # Selection positions belong to this exact row order.
        table_key = sha256(json.dumps(run_ids).encode()).hexdigest()
        st.caption("Select up to three rows to compare runs below.")
        selection = st.dataframe(frame, hide_index=True, width="stretch",
                                 key=f"results_{table_key}", on_select="rerun",
                                 selection_mode="multi-row", column_config={
            "test_accuracy": st.column_config.NumberColumn(format="%.4f"),
            "balanced_accuracy": st.column_config.NumberColumn(format="%.4f"),
        })
        st.download_button("Export results CSV", frame.to_csv(index=False), "eeg_experiments.csv", "text/csv")
        completed = frame[frame["status"] == "completed"]
        if not completed.empty:
            st.caption("Compare runs within the same dataset; their classes and difficulty differ.")
            st.bar_chart(completed.set_index("run_id")[["test_accuracy", "balanced_accuracy"]])
        choices = {r["id"]: r for r in runs}
        chosen = [run_ids[index] for index in sorted(selection.selection.rows)]
        if len(chosen) > 3:
            st.warning("Select no more than three runs for a side-by-side comparison.")
        elif chosen:
            st.subheader("Compare selected runs")
            for column, run_id in zip(st.columns(len(chosen)), chosen):
                with column:
                    # Unique scope because the live panel may show the same run.
                    with st.container(key=f"compare_{run_id}"):
                        run = choices[run_id]
                        config = json.loads(run["config_json"])
                        st.write(f"**{config.get('name') or run_id}**")
                        st.caption(run_id)
                        with st.expander("Training settings", expanded=True):
                            st.json(config)
                        if run["result_json"]:
                            result = json.loads(run["result_json"])
                            st.metric("Accuracy", f"{result['accuracy']:.2%}")
                            st.metric("Balanced accuracy", f"{result['balanced_accuracy']:.2%}")
                            with st.expander("Model parameters", expanded=True):
                                if result.get("model"):
                                    st.json(result["model"])
                                else:
                                    st.caption("This run has no saved model parameters.")
                            st.caption("Confusion matrix · rows are true classes, columns are predicted classes")
                            st.dataframe(pd.DataFrame(result["confusion_matrix"], index=result["class_names"],
                                                      columns=result["class_names"]))
                        else:
                            st.caption("Model parameters and confusion matrix are available after a run completes.")
                        epoch_data = get_epochs(run_id)
                        if epoch_data:
                            st.line_chart(pd.DataFrame(epoch_data).set_index("epoch")[["loss"]])
    else:
        st.caption("No saved experiments for this selection yet.")

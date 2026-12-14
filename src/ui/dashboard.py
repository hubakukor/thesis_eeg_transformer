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

with st.expander("Evaluate saved model", expanded=False):
    from src.training.evaluate_saved import catalog
    import subprocess
    try:
        saved = catalog()
    except (OSError, ValueError) as exc:
        saved = []
        st.info(f"Saved-model manifest unavailable: {exc}")
    if saved:
        selected = st.selectbox("Trained checkpoint", range(len(saved)),
            format_func=lambda i: f"{saved[i]['model']} · {saved[i]['dataset']} · seed {saved[i]['seed']}")
        st.caption("Inference only, using the original saved test trials and training normalization. Results are saved separately.")
        if st.button("Evaluate saved model"):
            environment = ".venv-ctnet" if saved[selected]["model"] == "CTNet" else ".venv"
            python = ROOT / environment / "Scripts/python.exe"
            with st.spinner("Evaluating saved checkpoint…"):
                completed = subprocess.run([str(python), "-m", "src.training.evaluate_saved", "--index", str(selected)],
                    cwd=ROOT, capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
            if completed.returncode:
                st.error("Evaluation failed. Original results have not been changed.")
                st.code(completed.stderr or completed.stdout)
            else:
                st.session_state["saved_evaluation_folder"] = completed.stdout.strip().splitlines()[-1]
        if st.session_state.get("saved_evaluation_folder"):
            evaluation_folder = Path(st.session_state["saved_evaluation_folder"])
            payload = (evaluation_folder / "result.json").read_text()
            evaluation = json.loads(payload)
            st.write(f"**{evaluation['config']['model_type']} · {evaluation['config']['dataset']} · seed {evaluation['config']['seed']}**")
            a, b = st.columns(2)
            a.metric("Test accuracy", f"{evaluation['accuracy']:.2%}")
            b.metric("Balanced accuracy", f"{evaluation['balanced_accuracy']:.2%}")
            st.dataframe(pd.DataFrame(evaluation["confusion_matrix"], index=evaluation["class_names"], columns=evaluation["class_names"]))
            if not evaluation["predictions_match_original"]:
                st.warning("Predictions differ from the original evaluation. Numerical/device differences may affect inference; inspect the saved report.")
            st.caption(f"Evaluation saved to {evaluation_folder}")
            st.download_button("Download evaluation JSON", payload, file_name="saved_model_evaluation.json")


def comparison_frame(runs):
    rows = []
    for run in runs:
        config = json.loads(run["config_json"])
        result = json.loads(run["result_json"]) if run["result_json"] else {}
        classes = result.get("class_names") or config.get("labels") or CLASSES[config["dataset"]]
        rows.append({"run_id": run["id"], "name": config["name"], "dataset": config["dataset"],
                     "status": run["status"],
                     "sweep": result.get("sweep_id"),
                     "validation_balanced_accuracy": result.get("best_validation", {}).get("balanced_accuracy"),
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
    if run["result_json"] and not run["id"].startswith("sweep_"):
        result = json.loads(run["result_json"])
        if result.get("validation_history"):
            with st.expander(f"T validation history · best epoch {result.get('best_epoch', result.get('best_validation', {}).get('epoch', 'unknown'))}"):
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
    dataset = st.selectbox("Dataset", list(CLASSES), format_func=lambda v: {
        "bci": "BCI IV 2a", "physionet": "PhysioNet · imagery only",
    }.get(v, v))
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
    transfer_ready = True
    with st.expander("Pretraining"):
        pretrain_dataset = st.selectbox(
            "Pretraining dataset", [None, *(name for name in CLASSES if name != dataset)],
            format_func=lambda name: name or "None (train from scratch)",
            help="Transfer uses shared classes and electrodes and aligns sampling rates in memory. "
                 "The main dataset filters define the fine-tuning and test trials.",
            key=f"pretrain_{dataset}",
        )
        pretrain_epochs = st.number_input("Pretraining epochs", min_value=1, max_value=1000, value=5, step=1)
        pretrain_lr = st.number_input("Pretraining learning rate", min_value=0.0000001, max_value=1.0,
                                     value=ExperimentConfig().lr, step=0.0001, format="%.7f")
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
                labels = sorted(shared)
                st.write("**Shared classes** " + (", ".join(sorted(shared)) or "None"))
                if len(shared) < 2:
                    st.warning("Transfer learning requires at least two shared classes.")
                    transfer_ready = False
    model_type = st.selectbox("Model", ["transformer", "whole_trial_spatial_vit"],
                              format_func=lambda value: {"transformer": "Time-series classification model",
                                                         "whole_trial_spatial_vit": "Whole Trial ViT"}[value])
    with st.form("experiment_form"):
        split_protocol = st.selectbox("Split protocol", ["default", "subject"]
                                      if dataset == "bci" or model_type == "whole_trial_spatial_vit" else ["default"])
        model_ready = model_type != "whole_trial_spatial_vit" or (dataset.startswith("par2024_") and not pretrain_dataset)
        if not model_ready:
            st.warning("Whole Trial Spatial ViT requires a Para2024 dataset with pretraining set to None.")
        st.caption("Subject split holds out entire subjects. Match seed and filters between models.")
        name = st.text_input("Experiment name", placeholder="Optional descriptive name", max_chars=120)
        epochs = st.number_input("Epochs", min_value=1, max_value=1000, value=ExperimentConfig().epochs, step=1)
        batch_size = st.selectbox("Batch size", [1, 2, 4, 8, 16, 32, 64], index=2)
        lr = st.number_input("Learning rate", min_value=0.0000001, max_value=1.0,
                             value=ExperimentConfig().lr, step=0.0001, format="%.7f")
        defaults = ExperimentConfig()
        d_model = st.number_input("Embedding dimension", min_value=1, value=defaults.d_model, step=1)
        nhead = st.number_input("Attention heads", min_value=1, value=defaults.nhead, step=1)
        encoder_layers = st.number_input("Encoder layers", min_value=1, value=defaults.encoder_layers, step=1)
        dropout = st.number_input("Dropout", min_value=0.0, max_value=0.99, value=defaults.dropout, step=0.05)
        weight_decay = st.number_input("Weight decay", min_value=0.0, value=defaults.weight_decay, step=0.001, format="%.5f")
        dim_feedforward = defaults.dim_feedforward
        embedding_type = defaults.embedding_type
        conv_block_type = defaults.conv_block_type
        if model_type == "transformer":
            dim_feedforward = st.number_input("Feed-forward dimension", min_value=1, value=defaults.dim_feedforward, step=1)
            embedding_type = st.selectbox("Positional embedding", ["sinusoidal", "learnable", "none"])
            conv_block_type = st.selectbox("Convolution block", ["multi", "single"])
            st.caption("Multiscale temporal kernels follow the database sampling rate; fixed convolution uses 25 samples.")
        else:
            st.caption("Whole Trial ViT uses learned spatial positions and a feed-forward width of four times the embedding dimension.")
        seed = st.number_input("Random seed", min_value=0, max_value=4294967295, value=42, step=1)
        save_weights = st.checkbox("Save trained model weights", value=True)
        submitted = st.form_submit_button("Start experiment", type="primary", width="stretch", disabled=not (transfer_ready and model_ready))
    st.caption("Default BCI split uses T train/validation and E test. Subject split keeps entire subjects apart. "
               "Normalization uses training data only; Whole Trial Spatial ViT supports standalone Para2024.")
    if not database.exists():
        st.error(f"Missing database: {database.name}")
    if submitted:
        try:
            config = ExperimentConfig(model_type=model_type, split_protocol=split_protocol, dataset=dataset, epochs=int(epochs), batch_size=batch_size,
                                      lr=float(lr), seed=int(seed), name=name, save_weights=save_weights,
                                      d_model=int(d_model), nhead=int(nhead), encoder_layers=int(encoder_layers),
                                      dropout=float(dropout), weight_decay=float(weight_decay),
                                      dim_feedforward=int(dim_feedforward), embedding_type=embedding_type, conv_block_type=conv_block_type,
                                      labels=labels or None,
                                      subjects=subjects or None, trial_ids=trial_ids or None,
                                      pretrain_dataset=pretrain_dataset, pretrain_epochs=int(pretrain_epochs),
                                      pretrain_lr=float(pretrain_lr))
            st.session_state["selected_run"] = start_run(config)
            st.success("Experiment started")
        except Exception as exc:
            st.error(str(exc))

live, history = st.tabs(["Live experiment", "Compare saved results"])


@st.fragment(run_every="2s")
def live_panel():
    recover_interrupted_runs()
    runs = list_runs()
    runs = [run for run in runs if not run["id"].startswith("sweep_")]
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
    sweep_ids = sorted({json.loads(r["result_json"])["sweep_id"] for r in runs if r["id"].startswith("sweep_")})
    sweep_filter = st.selectbox("Sweep", ["All", "Standalone runs", *sweep_ids])
    search = st.text_input("Search results", placeholder="Run name or ID").strip().casefold()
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
        sweep_id = result.get("sweep_id")
        if sweep_filter == "Standalone runs" and sweep_id:
            continue
        if sweep_filter in sweep_ids and sweep_id != sweep_filter:
            continue
        if search and search not in f"{run['id']} {config.get('name', '')}".casefold():
            continue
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
            "Validation balanced accuracy": "validation_balanced_accuracy",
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
        completed = frame[frame["test_accuracy"].notna()]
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
                            with st.expander("Model parameters", expanded=True):
                                if result.get("model"):
                                    st.json(result["model"])
                                else:
                                    st.caption("This run has no saved model parameters.")
                            if result.get("best_validation"):
                                best = result["best_validation"]
                                st.metric("Validation balanced accuracy", f"{best['balanced_accuracy']:.2%}")
                                st.caption(f"Best epoch {best['epoch']} ? test set reserved")
                                history_frame = pd.DataFrame(result["validation_history"]).set_index("epoch")
                                st.line_chart(history_frame[["balanced_accuracy"]])
                            else:
                                st.metric("Accuracy", f"{result['accuracy']:.2%}")
                                st.metric("Balanced accuracy", f"{result['balanced_accuracy']:.2%}")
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

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "liar2" / "results"
CLASS_ORDER = ["False", "Suspicious", "True"]
REQUIRED_FILES = {
    "metrics": "liar2_ablation_metrics.csv",
    "per_class": "liar2_precision_recall_f_scores.csv",
    "predictions": "liar2_actual_vs_predicted.csv",
    "class_summary": "liar2_study_three_class_table.csv",
    "false_true_summary": "liar2_false_true_class_summary.csv",
    "false_true_metrics": "liar2_false_true_model_metrics.csv",
}

st.set_page_config(
    page_title="LIAR2 Research Explorer",
    page_icon=":material/fact_check:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(path)


def load_csv(filename: str, required_columns: set[str]) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run the LIAR2 analysis notebook to generate the results first."
        )
    frame = _read_csv(str(path), path.stat().st_mtime_ns)
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing_columns))}")
    return frame


try:
    metrics = load_csv(
        REQUIRED_FILES["metrics"],
        {
            "model",
            "best_validation_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "test_weighted_f1",
        },
    )
    per_class = load_csv(
        REQUIRED_FILES["per_class"],
        {"model", "class", "precision", "recall", "f1_score", "support"},
    )
    predictions = load_csv(REQUIRED_FILES["predictions"], {"record_id", "actual_label"})
    class_summary = load_csv(
        REQUIRED_FILES["class_summary"],
        {"study_label", "total", "overall_pct", "train", "validation", "test"},
    )
    false_true_summary = load_csv(
        REQUIRED_FILES["false_true_summary"],
        {"class", "total_claims", "dataset_share_pct", "test_support"},
    )
    false_true_metrics = load_csv(
        REQUIRED_FILES["false_true_metrics"],
        {"model", "class", "precision", "recall", "f1_score", "support"},
    )
    false_true_summary["class"] = false_true_summary["class"].astype(str)
    false_true_metrics["class"] = false_true_metrics["class"].astype(str)
except (FileNotFoundError, pd.errors.ParserError, ValueError) as error:
    st.error(f"Could not load the LIAR2 results: {error}")
    st.stop()

model_choices = metrics.loc[
    ~metrics["model"].str.startswith("majority_baseline_")
].copy()
model_choices = model_choices.sort_values(
    "best_validation_macro_f1", ascending=False, na_position="last"
)
if model_choices.empty:
    st.error("No trained model results were found in the ablation metrics.")
    st.stop()


def model_label(name: str) -> str:
    return name.replace("_", " ").title()


with st.sidebar:
    st.title("LIAR2 Lab")
    st.caption("Research results explorer")
    selected_model = st.selectbox(
        "Model",
        model_choices["model"].tolist(),
        format_func=model_label,
        help="Models are ordered by validation macro-F1. Test scores are for reporting only.",
    )
    st.divider()
    st.caption("LIAR2 claim-level benchmark · three study-defined classes")

selected_metrics = metrics.loc[metrics["model"] == selected_model].iloc[0]
best_validation_model = model_choices.iloc[0]["model"]
baseline_rows = metrics.loc[metrics["model"].str.startswith("majority_baseline_")]
baseline_accuracy = float(baseline_rows.iloc[0]["test_accuracy"]) if not baseline_rows.empty else None

st.title("LIAR2 Misinformation Detection")
st.markdown(
    "Explore the saved dataset summary, model ablations, class-level results, and test predictions."
)
st.caption(
    "This app presents previously generated experiment outputs; it does not fact-check new claims "
    "or run live model inference. Metrics are from a single saved run."
)

with st.container(horizontal=True):
    st.metric(
        "Test accuracy",
        f"{selected_metrics['test_accuracy']:.1%}",
        border=True,
        help="Overall fraction of correctly classified test claims.",
    )
    st.metric(
        "Test macro-F1",
        f"{selected_metrics['test_macro_f1']:.3f}",
        border=True,
        help="Unweighted mean of the three class F1 scores.",
    )
    st.metric(
        "Validation macro-F1",
        f"{selected_metrics['best_validation_macro_f1']:.3f}",
        border=True,
        help="Used to select the best checkpoint for this model.",
    )
    if baseline_accuracy is not None:
        st.metric(
            "Majority baseline accuracy",
            f"{baseline_accuracy:.1%}",
            border=True,
            help="Predicts the most frequent training class for every test claim.",
        )

overview_tab, false_true_tab, errors_tab, predictions_tab, downloads_tab = st.tabs(
    ["Overview", "False vs True", "Confusion & class scores", "Predictions", "Downloads"]
)

with overview_tab:
    st.subheader("LIAR2 three-class distribution")
    left, right = st.columns(2)
    with left:
        chart_data = class_summary.rename(
            columns={"study_label": "Class", "total": "Claims"}
        )
        st.bar_chart(
            chart_data,
            x="Class",
            y="Claims",
            alt="LIAR2 claim counts by mapped veracity class",
        )
    with right:
        st.dataframe(
            class_summary[
                ["study_label", "train", "validation", "test", "total", "overall_pct"]
            ].rename(
                columns={
                    "study_label": "Class",
                    "train": "Train",
                    "validation": "Validation",
                    "test": "Test",
                    "total": "Total",
                    "overall_pct": "Dataset share (%)",
                }
            ),
            hide_index=True,
            alt="LIAR2 mapped class counts for each official split",
        )

    st.subheader("Ablation comparison")
    display_metrics = metrics.copy()
    display_metrics["model"] = display_metrics["model"].map(model_label)
    st.dataframe(
        display_metrics[
            [
                "model",
                "best_validation_macro_f1",
                "test_accuracy",
                "test_macro_f1",
                "test_weighted_f1",
            ]
        ].round(4),
        hide_index=True,
        alt="Validation-selected model ablation results on the LIAR2 test split",
    )
    st.caption(
        f"Best validation macro-F1 model: **{model_label(best_validation_model)}**. "
        "The model selector does not rank or select models using test scores."
    )

with false_true_tab:
    st.subheader("Class prevalence")
    summary_chart = false_true_summary.rename(
        columns={"class": "Class", "total_claims": "Claims"}
    )
    st.bar_chart(
        summary_chart,
        x="Class",
        y="Claims",
        alt="Total LIAR2 counts for the False and True study classes",
    )
    st.dataframe(
        false_true_summary.rename(
            columns={
                "class": "Class",
                "total_claims": "All claims",
                "dataset_share_pct": "Dataset share (%)",
                "test_support": "Test claims",
            }
        ),
        hide_index=True,
        alt="LIAR2 False and True class prevalence",
    )

    st.subheader("False and True performance")
    class_comparison = false_true_metrics.loc[
        false_true_metrics["model"].isin(["hybrid_three_layer", best_validation_model])
    ].copy()
    class_comparison["model"] = class_comparison["model"].map(model_label)
    st.dataframe(
        class_comparison[
            ["model", "class", "precision", "recall", "f1_score", "support"]
        ].round(4),
        hide_index=True,
        alt="False and True per-class test precision, recall, F1, and support",
    )
    st.bar_chart(
        class_comparison,
        x="class",
        y="f1_score",
        color="model",
        alt="False and True F1 scores for the hybrid and validation-selected model",
    )
    hybrid_true = class_comparison.loc[
        (class_comparison["model"] == model_label("hybrid_three_layer"))
        & (class_comparison["class"] == "True")
    ]
    if not hybrid_true.empty and float(hybrid_true.iloc[0]["recall"]) == 0:
        st.warning(
            "The saved hybrid run did not identify any True test claims. Its False recall of "
            "100% results from predicting every test item as False; this is not reliable "
            "False-class discrimination."
        )

with errors_tab:
    st.subheader(f"{model_label(selected_model)}: class-level results")
    selected_class_scores = per_class.loc[per_class["model"] == selected_model].copy()
    selected_class_scores = selected_class_scores.set_index("class").reindex(CLASS_ORDER).reset_index()
    st.bar_chart(
        selected_class_scores,
        x="class",
        y=["precision", "recall", "f1_score"],
        alt="Per-class precision, recall, and F1 for the selected LIAR2 model",
    )
    st.dataframe(
        selected_class_scores[
            ["class", "precision", "recall", "f1_score", "support"]
        ].round(4),
        hide_index=True,
        alt="Selected model per-class precision, recall, F1, and test support",
    )

    confusion_path = RESULTS_DIR / f"liar2_{selected_model}_actual_rows_predicted_columns.csv"
    if not confusion_path.is_file():
        st.error(f"Missing confusion matrix file: {confusion_path.name}")
    else:
        try:
            confusion = _read_csv(str(confusion_path), confusion_path.stat().st_mtime_ns)
        except pd.errors.ParserError as error:
            st.error(f"Could not read {confusion_path.name}: {error}")
        else:
            if "actual_label" not in confusion.columns:
                st.error(f"{confusion_path.name} must include an actual_label column.")
            else:
                st.subheader("Confusion matrix · actual rows, predicted columns")
                st.dataframe(
                    confusion.set_index("actual_label").reindex(
                        index=CLASS_ORDER, columns=CLASS_ORDER
                    ),
                    alt="Counts of actual and predicted labels for the selected model",
                )

with predictions_tab:
    st.subheader("Browse saved test predictions")
    predicted_column = f"predicted_{selected_model}"
    if predicted_column not in predictions.columns:
        st.error(f"The predictions file does not contain {predicted_column}.")
    else:
        filters_left, filters_right, filters_third = st.columns(3)
        with filters_left:
            actual_filter = st.selectbox("Actual class", ["All", *CLASS_ORDER])
        with filters_right:
            outcome_filter = st.selectbox("Prediction outcome", ["All", "Correct", "Incorrect"])
        with filters_third:
            record_query = st.text_input("Record ID contains")

        filtered = predictions.copy()
        if actual_filter != "All":
            filtered = filtered.loc[filtered["actual_label"] == actual_filter]
        if outcome_filter == "Correct":
            filtered = filtered.loc[filtered[predicted_column] == filtered["actual_label"]]
        elif outcome_filter == "Incorrect":
            filtered = filtered.loc[filtered[predicted_column] != filtered["actual_label"]]
        if record_query.strip():
            filtered = filtered.loc[
                filtered["record_id"].astype(str).str.contains(record_query.strip(), regex=False)
            ]

        show_count = st.select_slider(
            "Maximum displayed rows",
            options=[100, 500, 1000, 2296],
            value=500,
        )
        display_predictions = filtered[
            ["record_id", "actual_label", predicted_column]
        ].rename(columns={predicted_column: "predicted_label"})
        st.caption(f"{len(filtered):,} matching test records")
        st.dataframe(
            display_predictions.head(show_count),
            hide_index=True,
            alt="Filtered LIAR2 test-set actual and predicted class labels",
        )
        st.download_button(
            "Download filtered predictions",
            data=display_predictions.to_csv(index=False).encode("utf-8"),
            file_name=f"liar2_{selected_model}_filtered_predictions.csv",
            mime="text/csv",
        )

with downloads_tab:
    st.subheader("Research outputs")
    archive_path = RESULTS_DIR / "liar2_metrics_and_ablation_results.zip"
    if archive_path.is_file():
        st.download_button(
            "Download complete results bundle",
            data=archive_path.read_bytes(),
            file_name=archive_path.name,
            mime="application/zip",
            type="primary",
        )
    else:
        st.info("The results ZIP is not available yet. Run the analysis notebook to create it.")

    for label, filename in [
        ("Ablation metrics", REQUIRED_FILES["metrics"]),
        ("All per-class metrics", REQUIRED_FILES["per_class"]),
        ("False vs True summary", REQUIRED_FILES["false_true_summary"]),
        ("False vs True model metrics", REQUIRED_FILES["false_true_metrics"]),
        ("Dataset class counts", REQUIRED_FILES["class_summary"]),
        ("Actual vs predicted test labels", REQUIRED_FILES["predictions"]),
    ]:
        file_path = RESULTS_DIR / filename
        st.download_button(
            f"Download {label} CSV",
            data=file_path.read_bytes(),
            file_name=filename,
            mime="text/csv",
            key=f"download-{filename}",
        )
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

def prepare_data():
    """
    Data preparation and feature extraction pipeline for the LIAR dataset.
    This script loads raw TSV data, converts fine-grained labels into 3 classes,
    extracts sentence embeddings for two distinct views using Sentence-BERT,
    and saves the features to CSV files.
    """
    from pathlib import Path
import pandas as pd

def prepare_data():
    column_names = [
        'id',
        'label',
        'statement',
        'subject',
        'speaker',
        'speaker_job_title',
        'state_info',
        'party_affiliation',
        'barely_true_counts',
        'false_counts',
        'half_true_counts',
        'mostly_true_counts',
        'pants_on_fire_counts',
        'context'
    ]

    data_path = Path(__file__).resolve().parent / "data" / "train.tsv"

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {data_path}"
        )

    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=column_names
    ).fillna("")

    print("Dataset loaded successfully")
    print("Number of records:", len(df))

    return df
from pathlib import Path
import pandas as pd

def prepare_data():
    column_names = [
        'id',
        'label',
        'statement',
        'subject',
        'speaker',
        'speaker_job_title',
        'state_info',
        'party_affiliation',
        'barely_true_counts',
        'false_counts',
        'half_true_counts',
        'mostly_true_counts',
        'pants_on_fire_counts',
        'context'
    ]

    data_path = Path(__file__).resolve().parent / "data" / "train.tsv"

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {data_path}"
        )

    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=column_names
    ).fillna("")

    print("Dataset loaded successfully")
    print("Number of records:", len(df))

    return df
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from pathlib import Path

# app.py is located in /workspaces/liar2-main
PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "processed"

OUTPUT_DIR = Path(__file__).resolve().parent / "processed"

print("PROJECT_DIR:", PROJECT_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)
print("Project directory:", PROJECT_DIR)
print("Data directory:", DATA_DIR)
print("Output directory:", OUTPUT_DIR)

from pathlib import Path
import pandas as pd

# ==================================================
# 1. PROJECT PATHS
# ==================================================

# This script is located at:
# /workspaces/liar2-main/scripts/prepare_data.py

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATA_DIR)
print("Output directory:", OUTPUT_DIR)

# ==================================================
# 2. DATASET COLUMNS
# ==================================================

# Standard LIAR-style TSV schema.
# Verify against the actual LIAR2 file format.

COLUMN_NAMES = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job_title",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

# ==================================================
# 3. THREE-CLASS LABEL MAPPING
# ==================================================

LABEL_MAP = {
    "pants-on-fire": 0,
    "pants-fire": 0,
    "false": 0,
    "barely-true": 1,
    "half-true": 1,
    "mostly-true": 2,
    "true": 2,
    "0": 0,
    "1": 0,
    "2": 1,
    "3": 1,
    "4": 2,
    "5": 2,
}

CLASS_NAMES = {
    0: "False",
    1: "Suspicious",
    2: "True",
}

# ==================================================
# 4. LOCATE DATASET FILES
# ==================================================

def find_dataset(split):

    aliases = {
        "train": ["train"],
        "valid": ["valid", "validation", "val"],
        "test": ["test"],
    }

    search_dirs = [
        PROJECT_DIR,
        DATA_DIR,
        DATA_DIR / "raw",
        PROJECT_DIR / "liar2",
        PROJECT_DIR / "liar2" / "data",
        PROJECT_DIR / "liar2" / "liar2",
        PROJECT_DIR / "external" / "liar2" / "liar2",
    ]

    for directory in search_dirs:
        for name in aliases[split]:
            for extension in [".tsv", ".csv"]:
                candidate = directory / f"{name}{extension}"

                if candidate.is_file():
                    return candidate

    raise FileNotFoundError(
        f"Dataset split '{split}' was not found. "
        f"Checked directories: {search_dirs}"
    )

# ==================================================
# 5. LOAD AND VALIDATE DATA
# ==================================================

def load_dataset(split):

    file_path = find_dataset(split)

    print(f"\nLoading {split}: {file_path}")

    if file_path.suffix.lower() == ".tsv":

        df = pd.read_csv(
            file_path,
            sep="\t",
            header=None,
            names=COLUMN_NAMES,
            dtype=str,
        )

    else:

        df = pd.read_csv(
            file_path,
            dtype=str,
        )

    df = df.fillna("")

    required_columns = {"statement", "label"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
    )

    numeric_labels = pd.to_numeric(df["label"], errors="coerce")

    unknown = set(df["label"]) - set(LABEL_MAP)

    if unknown:
        raise ValueError(
            f"Unknown labels in {split}: {sorted(unknown)}"
        )

    df["target"] = df["label"].map(LABEL_MAP).astype(int)

    df["class_name"] = df["target"].map(CLASS_NAMES)

    df["split"] = split

    print("Records:", len(df))
    print(df["class_name"].value_counts())

    return df

# ==================================================
# 6. PREPARE DATA
# ==================================================

def prepare_data():

    datasets = []

    for split in ["train", "valid", "test"]:

        df = load_dataset(split)

        output_path = OUTPUT_DIR / f"{split}_three_class.csv"

        df.to_csv(output_path, index=False)

        print("Saved:", output_path)

        datasets.append(df)

    combined = pd.concat(
        datasets,
        ignore_index=True,
    )

    combined_path = OUTPUT_DIR / "liar2_three_class.csv"

    combined.to_csv(combined_path, index=False)

    print("\n=================================")
    print("DATA PREPARATION COMPLETED")
    print("=================================")

    print("Total records:", len(combined))
    print("Output:", combined_path)

    print("\nClass distribution:")
    print(combined["class_name"].value_counts())

    return combined


if __name__ == "__main__":
    prepare_data()


# INTEGRATED_RESEARCH_PLATFORMS

import streamlit as st

st.sidebar.divider()
st.sidebar.header("Research Environment")

st.sidebar.link_button(
    "GitHub Repository",
    "https://github.com/damyd2/DetoxSocMed-MD"
)

st.sidebar.link_button(
    "Google Colab Analysis",
    "https://colab.research.google.com/drive/"
    "1H_d510qqMe4XC0FpsUWj189nOX03b97B"
)

st.sidebar.link_button(
    "Visual Studio Code",
    "https://github.com/codespaces"
)

st.sidebar.caption(
    "DetoxSocMed-MD | LIAR2 Research"
)

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "results/comparative"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
DATA = OUT / "datasets"

for folder in [TABLES, FIGURES, DATA]:
    folder.mkdir(parents=True, exist_ok=True)

print("DetoxSocMed-MD comparative analysis")

# Load official dataset partitions

frames = []

for split in ["train", "validation", "test"]:
    path = RAW / f"{split}.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset: {path}")

    frame = pd.read_csv(path)

    frame.columns = (
        frame.columns.str.strip()
        .str.lower()
        .str.replace("-", "_")
        .str.replace(" ", "_")
    )

    frame["split"] = split
    frame["sample_id"] = [
        f"{split}_{i}" for i in range(len(frame))
    ]

    frames.append(frame)

df = pd.concat(frames, ignore_index=True)

df = df.replace(r"^\s*$", pd.NA, regex=True)

text_column = next(
    (c for c in ["statement", "claim", "text"]
     if c in df.columns),
    None
)

if text_column is None:
    raise ValueError(f"Text column missing: {df.columns.tolist()}")

if "label" not in df.columns:
    raise ValueError("Label column missing")

# Missing-value treatment

df.isna().sum().to_csv(
    TABLES / "missing_values_before.csv"
)

original_count = len(df)

df = df.dropna(
    subset=[text_column, "label"]
).reset_index(drop=True)

print("Original records:", original_count)
print("Retained records:", len(df))
print("Removed records:", original_count - len(df))

# Six-class and three-class mapping

mapping6 = {
    "pants-fire": 0,
    "false": 1,
    "barely-true": 2,
    "half-true": 3,
    "mostly-true": 4,
    "true": 5
}

mapping3 = {
    "pants-fire": 0,
    "false": 0,
    "barely-true": 1,
    "half-true": 1,
    "mostly-true": 2,
    "true": 2
}

labels = (
    df["label"].astype(str)
    .str.strip()
    .str.lower()
    .str.replace("_", "-")
    .str.replace(" ", "-")
)

unknown = set(labels) - set(mapping6)

if unknown:
    raise ValueError(
        f"Unknown labels: {unknown}. "
        "Verify official LIAR2 label encoding."
    )

df["label_6"] = labels.map(mapping6)
df["label_3"] = labels.map(mapping3)

train = df["split"].eq("train").to_numpy()
val = df["split"].eq("validation").to_numpy()
test = df["split"].eq("test").to_numpy()

# Class distribution and balancing

balance_rows = []

for k in [6, 3]:

    distribution = pd.crosstab(
        df["split"], df[f"label_{k}"]
    )

    distribution.to_csv(
        TABLES / f"class_distribution_{k}.csv"
    )

    counts = np.bincount(
        df.loc[train, f"label_{k}"].to_numpy(),
        minlength=k
    )

    if np.any(counts == 0):
        raise ValueError("Missing training class")

    weights = counts.sum() / (k * counts)

    for c in range(k):
        balance_rows.append({
            "classes": k,
            "class_id": c,
            "original_count": counts[c],
            "class_weight": weights[c],
            "effective_count": counts[c] * weights[c]
        })

    plt.figure(figsize=(9, 5))
    x = np.arange(k)

    plt.bar(x - 0.2, counts, 0.4, label="Original")
    plt.bar(
        x + 0.2,
        counts * weights,
        0.4,
        label="Class-weighted"
    )

    plt.xticks(x)
    plt.xlabel("Class ID")
    plt.ylabel("Count or effective weighted count")
    plt.title(f"LIAR2 {k}-Class Imbalance Treatment")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"class_balance_{k}.png",
        dpi=300
    )

    plt.close()

pd.DataFrame(balance_rows).to_csv(
    TABLES / "class_balance_comparison.csv",
    index=False
)

# Contextual information extraction

context_columns = [
    c for c in [
        "speaker",
        "subject",
        "subjects",
        "party",
        "party_affiliation",
        "state",
        "state_info",
        "context",
        "job_title",
        "speaker_job_title"
    ]
    if c in df.columns
]

if not context_columns:
    raise ValueError("No contextual columns found")

context_available = (
    df[context_columns].notna().any(axis=1)
)

df[context_columns].isna().sum().to_csv(
    TABLES / "contextual_missing_values.csv"
)

df[context_columns] = (
    df[context_columns].fillna("[MISSING_CONTEXT]")
)

context_text = df[context_columns].apply(
    lambda row: " | ".join(
        f"{c}: {row[c]}" for c in context_columns
    ),
    axis=1
)

# Sentence-BERT embedding extraction

encoder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Extracting semantic information")

view1 = encoder.encode(
    df[text_column].astype(str).tolist(),
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Extracting contextual information")

view2 = encoder.encode(
    context_text.tolist(),
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

view2[~context_available.to_numpy()] = 0

combined = np.concatenate([view1, view2], axis=1)

assert view1.shape == (len(df), 384)
assert view2.shape == (len(df), 384)
assert np.isfinite(combined).all()

pd.DataFrame(view1).to_csv(
    DATA / "dataset_view1.csv", index=False
)

pd.DataFrame(view2).to_csv(
    DATA / "dataset_view2.csv", index=False
)

pd.DataFrame(combined).to_csv(
    DATA / "dataset_combined.csv", index=False
)

df[["sample_id", "split", "label_6", "label_3"]].to_csv(
    DATA / "dataset_labels.csv", index=False
)

# Controlled classification experiments

views = {
    "Semantic": view1,
    "Contextual": view2,
    "Integrated": combined
}

results = []

for k in [6, 3]:

    y = df[f"label_{k}"].to_numpy()

    for name, X in views.items():

        for balance in ["Original", "Balanced"]:

            print("Experiment:", k, name, balance)

            model = LogisticRegression(
                max_iter=2000,
                random_state=42,
                class_weight=(
                    "balanced"
                    if balance == "Balanced"
                    else None
                )
            )

            model.fit(X[train], y[train])

            for split, mask in [
                ("validation", val),
                ("test", test)
            ]:

                truth = y[mask]
                pred = model.predict(X[mask])
                prob = model.predict_proba(X[mask])

                try:
                    auc = roc_auc_score(
                        truth,
                        prob,
                        labels=model.classes_,
                        multi_class="ovr",
                        average="macro"
                    )
                except ValueError:
                    auc = np.nan

                results.append({
                    "Classes": k,
                    "Representation": name,
                    "Balance": balance,
                    "Split": split,
                    "Accuracy": accuracy_score(truth, pred),
                    "Precision": precision_score(
                        truth, pred, average="macro",
                        zero_division=0
                    ),
                    "Recall": recall_score(
                        truth, pred, average="macro",
                        zero_division=0
                    ),
                    "Macro_F1": f1_score(
                        truth, pred, average="macro",
                        zero_division=0
                    ),
                    "MCC": matthews_corrcoef(truth, pred),
                    "ROC_AUC": auc
                })

results = pd.DataFrame(results)

results.to_csv(
    TABLES / "comparative_results.csv",
    index=False
)

# Representation contribution

test_results = results[
    results["Split"] == "test"
]

contributions = []

for k in [6, 3]:

    for balance in ["Original", "Balanced"]:

        subset = test_results[
            (test_results["Classes"] == k) &
            (test_results["Balance"] == balance)
        ].set_index("Representation")

        semantic = subset.loc["Semantic", "Macro_F1"]
        contextual = subset.loc["Contextual", "Macro_F1"]
        integrated = subset.loc["Integrated", "Macro_F1"]

        contributions.append({
            "Classes": k,
            "Balance": balance,
            "Semantic_F1": semantic,
            "Contextual_F1": contextual,
            "Integrated_F1": integrated,
            "Integration_gain_pp":
                100 * (integrated - semantic)
        })

contributions = pd.DataFrame(contributions)

contributions.to_csv(
    TABLES / "representation_contribution.csv",
    index=False
)

# Balancing contribution

comparison = test_results.pivot(
    index=["Classes", "Representation"],
    columns="Balance",
    values="Macro_F1"
)

comparison["Balance_gain_pp"] = 100 * (
    comparison["Balanced"] - comparison["Original"]
)

comparison.to_csv(
    TABLES / "balancing_contribution.csv"
)

# Comparative figures

for k in [6, 3]:

    subset = test_results[
        test_results["Classes"] == k
    ]

    chart = subset.pivot(
        index="Representation",
        columns="Balance",
        values="Macro_F1"
    )

    chart.plot(kind="bar", figsize=(9, 5))

    plt.title(f"DetoxSocMed-MD: {k}-Class Comparison")
    plt.ylabel("Macro-F1")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"representation_comparison_{k}.png",
        dpi=300
    )

    plt.close()

print("\nCOMPARATIVE TEST RESULTS")
print(test_results.to_string(index=False))

print("\nREPRESENTATION CONTRIBUTION")
print(contributions.to_string(index=False))

print("\nSemantic dimensions:", view1.shape)
print("Contextual dimensions:", view2.shape)
print("Integrated dimensions:", combined.shape)

print("\nAnalysis completed successfully.")

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.utils.class_weight import compute_class_weight

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_NAME = "DetoxSocMed-MD"

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "processed" / "balanced"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

for directory in [
    OUTPUT_DIR,
    TABLE_DIR,
    FIGURE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42

CLASS_NAMES = {
    0: "False",
    1: "Suspicious",
    2: "True"
}

# ==================================================
# 2. LOAD TRAINING DATASET
# ==================================================

candidates = [
    ROOT / "data" / "train.csv",
    ROOT / "data" / "train.tsv",
    ROOT / "data" / "liar2_train.csv",
    ROOT / "data" / "liar2_train.tsv",
    ROOT / "processed" / "train.csv",
    ROOT / "processed" / "liar2_processed.csv"
]

path = next(
    (p for p in candidates if p.is_file()),
    None
)

if path is None:
    raise FileNotFoundError(
        "LIAR2 training dataset not found. "
        "Check the data and processed directories."
    )

separator = "\t" if path.suffix == ".tsv" else ","

df = pd.read_csv(path, sep=separator)

df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
)

# Prevent validation and test data from being balanced.

if "split" in df.columns:
    df = df[
        df["split"].astype(str)
        .str.strip()
        .str.lower()
        .isin(["train", "training"])
    ].copy()

elif path.name == "liar2_processed.csv":
    raise ValueError(
        "Combined dataset has no split column. "
        "Use the official training dataset instead."
    )

df = df.reset_index(drop=True)

if df.empty:
    raise ValueError("Training dataset is empty.")

print("Project:", PROJECT_NAME)
print("Dataset:", path)
print("Training observations:", len(df))

# ==================================================
# 3. THREE-CLASS LABEL MAPPING
# ==================================================

mapping = {
    "pants-fire": 0,
    "pants-on-fire": 0,
    "pants-on-fire!": 0,
    "pants-fire!": 0,
    "false": 0,
    "barely-true": 1,
    "half-true": 1,
    "mostly-true": 2,
    "true": 2
}

if "label_three" in df.columns:

    df["label_three"] = pd.to_numeric(
        df["label_three"],
        errors="coerce"
    )

else:

    label_column = next(
        (
            c for c in [
                "label",
                "veracity",
                "truthfulness",
                "class"
            ]
            if c in df.columns
        ),
        None
    )

    if label_column is None:
        raise KeyError(
            f"Label column not found: "
            f"{df.columns.tolist()}"
        )

    df["label_clean"] = (
        df[label_column]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"[\s_]+", "-", regex=True)
    )

    df["label_three"] = (
        df["label_clean"].map(mapping)
    )

invalid = (
    df["label_three"].isna()
    | ~df["label_three"].isin([0, 1, 2])
)

if invalid.any():

    df.loc[invalid].to_csv(
        TABLE_DIR / "invalid_labels.csv",
        index=False
    )

    raise ValueError(
        f"{invalid.sum()} invalid labels detected. "
        "Review results/tables/invalid_labels.csv"
    )

df["label_three"] = df["label_three"].astype(int)

df["class_name"] = df["label_three"].map(
    CLASS_NAMES
)

if set(df["label_three"].unique()) != {0, 1, 2}:
    raise ValueError(
        "Training data must contain all three classes."
    )

# ==================================================
# 4. ORIGINAL CLASS DISTRIBUTION
# ==================================================

def class_counts(data):

    return (
        data["label_three"]
        .value_counts()
        .reindex([0, 1, 2], fill_value=0)
    )

original_counts = class_counts(df)

print("\nOriginal class distribution:")
print(original_counts.rename(index=CLASS_NAMES))

# Preserve original row identifiers.

df["source_row_id"] = np.arange(len(df))

X = np.arange(len(df)).reshape(-1, 1)
y = df["label_three"].to_numpy()

# ==================================================
# 5. RANDOM OVERSAMPLING
# ==================================================

oversampler = RandomOverSampler(
    random_state=SEED,
    sampling_strategy="auto"
)

X_over, y_over = oversampler.fit_resample(X, y)

df_over = df.iloc[
    X_over.ravel()
].reset_index(drop=True)

df_over.to_csv(
    OUTPUT_DIR / "train_oversampled.csv",
    index=False
)

# ==================================================
# 6. RANDOM UNDERSAMPLING
# ==================================================

undersampler = RandomUnderSampler(
    random_state=SEED,
    sampling_strategy="auto"
)

X_under, y_under = undersampler.fit_resample(X, y)

df_under = df.iloc[
    X_under.ravel()
].reset_index(drop=True)

df_under.to_csv(
    OUTPUT_DIR / "train_undersampled.csv",
    index=False
)

# ==================================================
# 7. CLASS WEIGHTING
# ==================================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1, 2]),
    y=y
)

weight_table = pd.DataFrame({
    "Class_ID": [0, 1, 2],
    "Class": ["False", "Suspicious", "True"],
    "Frequency": original_counts.to_numpy(),
    "Class_Weight": weights
})

weight_table.to_csv(
    TABLE_DIR / "class_weights.csv",
    index=False
)

# ==================================================
# 8. COMPARATIVE BALANCING TABLE
# ==================================================

comparison = pd.DataFrame({
    "Class": ["False", "Suspicious", "True"],
    "Original": original_counts.to_numpy(),
    "Oversampling": class_counts(df_over).to_numpy(),
    "Undersampling": class_counts(df_under).to_numpy()
})

for method in [
    "Original",
    "Oversampling",
    "Undersampling"
]:

    comparison[f"{method}_Percentage"] = (
        comparison[method]
        / comparison[method].sum()
        * 100
    ).round(2)

comparison.to_csv(
    TABLE_DIR / "balancing_contribution.csv",
    index=False
)

print("\nClass balancing comparison:")
print(comparison.to_string(index=False))

print("\nClass weights:")
print(weight_table.to_string(index=False))

# ==================================================
# 9. IMBALANCE RATIO
# ==================================================

def imbalance_ratio(data):

    counts = class_counts(data)

    return counts.max() / counts.min()

summary = pd.DataFrame({
    "Method": [
        "Original",
        "Oversampling",
        "Undersampling"
    ],
    "Observations": [
        len(df),
        len(df_over),
        len(df_under)
    ],
    "Imbalance_Ratio": [
        imbalance_ratio(df),
        imbalance_ratio(df_over),
        imbalance_ratio(df_under)
    ]
})

summary.to_csv(
    TABLE_DIR / "balancing_summary.csv",
    index=False
)

print("\nBalancing summary:")
print(summary.to_string(index=False))

# ==================================================
# 10. CLASS DISTRIBUTION FIGURE
# ==================================================

ax = comparison.set_index("Class")[
    ["Original", "Oversampling", "Undersampling"]
].plot(
    kind="bar",
    figsize=(11, 6),
    color=["#64748B", "#2563EB", "#16A34A"],
    edgecolor="black"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%d",
        padding=3
    )

plt.title(
    "DetoxSocMed-MD: Class Balancing Comparison"
)

plt.xlabel("Veracity Class")
plt.ylabel("Number of Observations")
plt.xticks(rotation=0)
plt.legend(title="Balancing Method")
plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "class_balancing_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 11. PERCENTAGE DISTRIBUTION FIGURE
# ==================================================

percentage_columns = [
    "Original_Percentage",
    "Oversampling_Percentage",
    "Undersampling_Percentage"
]

ax = comparison.set_index("Class")[
    percentage_columns
].plot(
    kind="bar",
    figsize=(11, 6),
    color=["#64748B", "#2563EB", "#16A34A"]
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

plt.title(
    "LIAR2 Percentage Distribution Before and After Balancing"
)

plt.xlabel("Veracity Class")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=0)
plt.legend([
    "Original",
    "Oversampling",
    "Undersampling"
])

plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "class_balancing_percentage.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nClass balancing completed successfully.")
print("Balanced datasets:", OUTPUT_DIR)
print("Research tables:", TABLE_DIR)
print("Research figures:", FIGURE_DIR)


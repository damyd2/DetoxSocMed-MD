from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

# Project configuration
ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

for directory in [OUTPUT, TABLES, FIGURES]:
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42

print("DetoxSocMed-MD: LIAR2 Preprocessing")

# Load dataset partitions
splits = {}

for split in ["train", "validation", "test"]:
    path = RAW / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()

    splits[split] = df

# Identify text column
text_col = next(
    (c for c in ["statement", "claim", "text"]
     if c in splits["train"].columns),
    None
)

if text_col is None:
    raise ValueError("Text column not found")

# Missing value preprocessing
reports = []

context_candidates = [
    "subject", "context", "speaker",
    "job_title", "state_info",
    "party_affiliation", "party",
    "speaker_job_title", "state"
]

for split, df in splits.items():

    df = df.replace(r"^\s*$", np.nan, regex=True)

    original_count = len(df)
    missing_before = int(df.isna().sum().sum())

    df.isna().sum().to_csv(
        TABLES / f"{split}_missing_before.csv"
    )

    # Remove records with missing text or labels
    df = df.dropna(
        subset=[text_col, "label"]
    ).copy()

    df[text_col] = (
        df[text_col].astype(str).str.strip()
    )

    # Preserve missing contextual information
    for column in context_candidates:
        if column in df.columns:
            df[column] = (
                df[column]
                .fillna("[MISSING_CONTEXT]")
                .astype(str)
            )

    # Save cleaned dataset
    df.to_csv(
        OUTPUT / f"{split}_clean.csv",
        index=False
    )

    missing_after = int(df.isna().sum().sum())

    df.isna().sum().to_csv(
        TABLES / f"{split}_missing_after.csv"
    )

    reports.append({
        "split": split,
        "original_records": original_count,
        "cleaned_records": len(df),
        "removed_records": original_count - len(df),
        "missing_before": missing_before,
        "missing_after": missing_after
    })

    splits[split] = df

report = pd.DataFrame(reports)

report.to_csv(
    TABLES / "preprocessing_summary.csv",
    index=False
)

print("\nPreprocessing summary:")
print(report.to_string(index=False))

# Class imbalance analysis
train = splits["train"]

before = train["label"].value_counts().sort_index()

# Compute class weights
classes = np.unique(train["label"])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train["label"].to_numpy()
)

weight_table = pd.DataFrame({
    "label": classes,
    "class_weight": weights
})

weight_table.to_csv(
    TABLES / "class_weights.csv",
    index=False
)

print("\nClass weights:")
print(weight_table)

# Random oversampling: training only
maximum_count = int(before.max())

balanced_groups = []

for label, group in train.groupby("label"):

    extra_count = maximum_count - len(group)

    if extra_count > 0:
        extra = group.sample(
            n=extra_count,
            replace=True,
            random_state=SEED
        )

        group = pd.concat(
            [group, extra],
            ignore_index=True
        )

    balanced_groups.append(group)

balanced_train = pd.concat(
    balanced_groups,
    ignore_index=True
)

balanced_train = balanced_train.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

balanced_train.to_csv(
    OUTPUT / "train_balanced.csv",
    index=False
)

after = balanced_train["label"].value_counts().sort_index()

comparison = pd.DataFrame({
    "before_balancing": before,
    "after_balancing": after
}).fillna(0)

comparison.to_csv(
    TABLES / "class_balance_comparison.csv"
)

print("\nClass distribution comparison:")
print(comparison)

# Verify balanced dataset
assert after.nunique() == 1

# Figure 1: Class balance
comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("LIAR2 Class Distribution Before and After Balancing")
plt.xlabel("Truthfulness Class")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES / "class_balance_comparison.png",
    dpi=300
)

plt.close()

# Figure 2: Missing values
report.set_index("split")[
    ["missing_before", "missing_after"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Missing Values Before and After Preprocessing")
plt.xlabel("Dataset Partition")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES / "missing_values_comparison.png",
    dpi=300
)

plt.close()

print("\nOriginal training records:", len(train))
print("Balanced training records:", len(balanced_train))

print("\nPreprocessing completed successfully.")
print("Processed data:", OUTPUT)
print("Tables:", TABLES)
print("Figures:", FIGURES)

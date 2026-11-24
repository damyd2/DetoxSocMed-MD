from pathlib import Path
import pandas as pd
<<<<<<< HEAD
import numpy as np
=======
>>>>>>> 57830de (Add Objective I LIAR2 analysis)
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
<<<<<<< HEAD
import seaborn as sns

# 1. Project configuration

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DetoxSocMed-MD")
print("Objective I: Semantic and Contextual Analysis")
print("=" * 60)

# 2. Load LIAR2 dataset
=======

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

(RESULTS / "tables").mkdir(parents=True, exist_ok=True)
(RESULTS / "figures").mkdir(parents=True, exist_ok=True)
>>>>>>> 57830de (Add Objective I LIAR2 analysis)

frames = []

for split in ["train", "validation", "test"]:
<<<<<<< HEAD

    path = DATA_DIR / f"{split}.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "Run scripts/download_liar2.py first."
        )

    frame = pd.read_csv(path)
    frame["split"] = split
    frames.append(frame)

    print(f"{split}: {len(frame)} records")

df = pd.concat(frames, ignore_index=True)

print("\nTotal records:", len(df))
print("\nDataset columns:", df.columns.tolist())

# 3. Identify textual column

text_column = next(
    (c for c in ["statement", "claim", "text"]
     if c in df.columns),
    None
)

if text_column is None:
    raise ValueError(
        f"No text column found: {df.columns.tolist()}"
    )

if "label" not in df.columns:
    raise ValueError("Label column is missing.")

df[text_column] = df[text_column].fillna("").astype(str)

# 4. Textual analysis

df["word_count"] = df[text_column].str.split().str.len()
df["character_count"] = df[text_column].str.len()

summary = df.groupby("split").agg(
    records=(text_column, "size"),
    mean_words=("word_count", "mean"),
    min_words=("word_count", "min"),
    max_words=("word_count", "max"),
    mean_characters=("character_count", "mean")
)

summary.to_csv(TABLE_DIR / "dataset_summary.csv")

print("\nDataset summary:")
print(summary)

# 5. Class distribution
=======
    df = pd.read_csv(DATA / f"{split}.csv")
    df["split"] = split
    frames.append(df)

df = pd.concat(frames, ignore_index=True)

df["word_count"] = (
    df["statement"].fillna("").str.split().str.len()
)

print("Dataset shape:", df.shape)
print("\nDataset columns:", df.columns.tolist())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nText length statistics:")
print(df["word_count"].describe())

summary = df.groupby("split").agg(
    records=("statement", "size"),
    mean_words=("word_count", "mean"),
    max_words=("word_count", "max")
)

summary.to_csv(RESULTS / "tables" / "dataset_summary.csv")
>>>>>>> 57830de (Add Objective I LIAR2 analysis)

distribution = pd.crosstab(df["label"], df["split"])

distribution.to_csv(
<<<<<<< HEAD
    TABLE_DIR / "class_distribution.csv"
)

print("\nClass distribution:")
print(distribution)

# 6. Missing information

missing = pd.DataFrame({
    "missing_records": df.isna().sum(),
    "missing_percentage": df.isna().mean() * 100
})

missing.to_csv(TABLE_DIR / "missing_values.csv")

# 7. Contextual information analysis

context_columns = [
    c for c in [
        "subject", "speaker", "context",
        "job_title", "state_info",
        "party_affiliation", "party"
    ]
    if c in df.columns
]

context_summary = []

for column in context_columns:

    context_summary.append({
        "feature": column,
        "unique_values": df[column].nunique(),
        "available_records": df[column].notna().sum(),
        "missing_records": df[column].isna().sum()
    })

pd.DataFrame(
    context_summary,
    columns=[
        "feature", "unique_values",
        "available_records", "missing_records"
    ]
).to_csv(
    TABLE_DIR / "contextual_features.csv",
    index=False
)

# 8. Generate class distribution figure

distribution.plot(
    kind="bar",
    figsize=(10, 6)
)
=======
    RESULTS / "tables" / "class_distribution.csv"
)

distribution.plot(kind="bar", figsize=(10, 6))
>>>>>>> 57830de (Add Objective I LIAR2 analysis)

plt.title("LIAR2 Class Distribution")
plt.xlabel("Truthfulness Label")
plt.ylabel("Number of Claims")
plt.tight_layout()
<<<<<<< HEAD

plt.savefig(
    FIGURE_DIR / "class_distribution.png",
    dpi=300
)

plt.close()

# 9. Generate text length distribution

plt.figure(figsize=(10, 6))

sns.histplot(
    df["word_count"],
    bins=40
)
=======
plt.savefig(
    RESULTS / "figures" / "class_distribution.png",
    dpi=300
)
plt.close()

df["word_count"].hist(bins=40, figsize=(10, 6))
>>>>>>> 57830de (Add Objective I LIAR2 analysis)

plt.title("LIAR2 Text Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()
<<<<<<< HEAD

plt.savefig(
    FIGURE_DIR / "text_length.png",
    dpi=300
)

plt.close()

# 10. Dataset partition figure

plt.figure(figsize=(8, 5))

df["split"].value_counts().plot(kind="bar")

plt.title("LIAR2 Dataset Partitions")
plt.xlabel("Dataset Split")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "dataset_partitions.png",
    dpi=300
)

plt.close()

print("\nAnalysis completed successfully.")
print("Tables:", TABLE_DIR)
print("Figures:", FIGURE_DIR)
=======
plt.savefig(
    RESULTS / "figures" / "text_length.png",
    dpi=300
)
plt.close()

print("\nAnalysis completed.")
print(summary)
>>>>>>> 57830de (Add Objective I LIAR2 analysis)

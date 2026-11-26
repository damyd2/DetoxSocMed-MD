from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"

for folder in [RAW, TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

dataset = load_dataset("chengxuphd/liar2")

frames = {}
summary = []

for split in ["train", "validation", "test"]:

    df = dataset[split].to_pandas()

    df.to_csv(
        RAW / f"{split}.csv",
        index=False
    )

    df = df.replace(
        r"^\s*$", np.nan, regex=True
    )

    frames[split] = df

    summary.append({
        "Split": split,
        "Records": len(df),
        "Missing statements":
            df["statement"].isna().sum(),
        "Missing labels":
            df["label"].isna().sum(),
        "Missing values":
            df.isna().sum().sum(),
        "Duplicate statements":
            df["statement"].duplicated().sum()
    })

report = pd.DataFrame(summary)

report.to_csv(
    TABLES / "dataset_summary.csv",
    index=False
)

print("\nDataset Summary")
print(report.to_string(index=False))

combined = pd.concat(
    [
        df.assign(split=split)
        for split, df in frames.items()
    ],
    ignore_index=True
)

distribution = pd.crosstab(
    combined["label"],
    combined["split"]
)

distribution.to_csv(
    TABLES / "class_distribution.csv"
)

missing = pd.DataFrame({
    "Missing": combined.isna().sum(),
    "Percentage":
        combined.isna().mean() * 100
})

missing.to_csv(
    TABLES / "missing_values.csv"
)

def normalize_claim(series):
    return set(
        series.dropna()
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

train = normalize_claim(
    frames["train"]["statement"]
)

validation = normalize_claim(
    frames["validation"]["statement"]
)

test = normalize_claim(
    frames["test"]["statement"]
)

overlap = {
    "train_validation": len(train & validation),
    "train_test": len(train & test),
    "validation_test": len(validation & test)
}

with open(
    TABLES / "duplicate_overlap.json", "w"
) as file:
    json.dump(overlap, file, indent=4)

print("\nCross-split duplicate claims:")
print(overlap)

# Class distribution figure
distribution.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.ylabel("Number of statements")
plt.xlabel("Truthfulness class")
plt.title("LIAR2 Class Distribution")
plt.tight_layout()

plt.savefig(
    FIGURES / "liar2_class_distribution.png",
    dpi=300
)

plt.close()

# Missing values figure
missing["Percentage"].sort_values().plot(
    kind="barh",
    figsize=(10, 7)
)

plt.xlabel("Missing values (%)")
plt.tight_layout()

plt.savefig(
    FIGURES / "liar2_missing_values.png",
    dpi=300
)

plt.close()

# Statement length analysis
combined["word_count"] = (
    combined["statement"]
    .fillna("")
    .str.split()
    .str.len()
)

combined.groupby("split")[
    "word_count"
].describe().to_csv(
    TABLES / "text_length_statistics.csv"
)

combined["word_count"].hist(
    bins=40,
    figsize=(10, 6)
)

plt.xlabel("Number of words")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    FIGURES / "liar2_text_length.png",
    dpi=300
)

plt.close()

counts = frames["train"]["label"].value_counts()

print(
    "\nTraining imbalance ratio:",
    counts.max() / counts.min()
)

print("\nResearch analysis completed.")

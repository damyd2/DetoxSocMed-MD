from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

print("DetoxSocMed-MD")
print("Objective I: LIAR2 Analysis")

frames = []

for split in ["train", "validation", "test"]:
    path = RAW / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.lower()
    frame["split"] = split
    frames.append(frame)

df = pd.concat(frames, ignore_index=True)
df = df.replace(r"^\s*$", pd.NA, regex=True)

text_column = next(
    (c for c in ["statement", "claim", "text", "content"]
     if c in df.columns),
    None
)

if text_column is None:
    raise ValueError("Text column not found")

if "label" not in df.columns:
    raise ValueError("Label column not found")

distribution = df.groupby("split").size()
distribution.to_csv(TABLES / "dataset_distribution.csv")

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": df.isna().mean() * 100
})

missing.to_csv(TABLES / "missing_values.csv")

classes = pd.crosstab(df["split"], df["label"])
classes.to_csv(TABLES / "class_distribution.csv")

df["word_count"] = (
    df[text_column].fillna("").astype(str).str.split().str.len()
)

semantic = df.groupby("split")["word_count"].describe()
semantic.to_csv(TABLES / "semantic_analysis.csv")

context_columns = [
    c for c in [
        "speaker", "subject", "subjects",
        "context", "party", "party_affiliation",
        "state", "state_info", "job_title",
        "speaker_job_title"
    ]
    if c in df.columns
]

contextual = pd.DataFrame({
    "available": df[context_columns].notna().sum(),
    "missing": df[context_columns].isna().sum(),
    "unique_values": df[context_columns].nunique()
})

contextual.to_csv(TABLES / "contextual_analysis.csv")

distribution.plot(kind="bar", title="LIAR2 Dataset Distribution")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig(FIGURES / "dataset_distribution.png", dpi=300)
plt.close()

if not classes.empty:
    classes.plot(kind="bar", title="LIAR2 Class Distribution")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(FIGURES / "class_distribution.png", dpi=300)
    plt.close()

print("Total records:", len(df))
print("Semantic column:", text_column)
print("Contextual columns:", context_columns)
print(distribution)
print(classes)
print("Objective I analysis completed successfully.")

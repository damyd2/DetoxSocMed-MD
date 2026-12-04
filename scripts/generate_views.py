from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)

# LIAR-style dataset columns
columns = [
    "id", "label", "statement", "subject",
    "speaker", "job", "state", "party",
    "barely_true_count", "false_count",
    "half_true_count", "mostly_true_count",
    "pants_fire_count", "context"
]

frames = []

for split in ["train", "val", "test"]:

    path = DATA / f"{split}.tsv"

    if not path.is_file() and split == "val":
        path = DATA / "validation.tsv"

    if not path.is_file():
        raise FileNotFoundError(f"Missing: {path}")

    df = pd.read_csv(
        path, sep="\t", header=None, dtype=str
    )

    if df.shape[1] != len(columns):
        raise ValueError(
            f"Unexpected dataset structure: {path}, "
            f"{df.shape[1]} columns"
        )

    df.columns = columns
    df["split"] = split
    frames.append(df)

df = pd.concat(frames, ignore_index=True)

# Clean essential fields
df = df.dropna(subset=["statement", "label"])
df["label"] = df["label"].str.strip().str.lower()

# Six-class to three-class mapping
mapping = {
    "pants-fire": "False",
    "false": "False",
    "barely-true": "Suspicious",
    "half-true": "Suspicious",
    "mostly-true": "True",
    "true": "True"
}

df["label_three"] = df["label"].map(mapping)

if df["label_three"].isna().any():
    raise ValueError(
        f"Unknown labels: "
        f"{df.loc[df['label_three'].isna(), 'label'].unique()}"
    )

df = df.reset_index(drop=True)

# Load Sentence-BERT
model = SentenceTransformer("all-MiniLM-L6-v2")

# VIEW 1: Semantic representation
view1 = model.encode(
    df["statement"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

# VIEW 2: Contextual representation
metadata = [
    "speaker", "subject", "party", "state", "context"
]

context = df[metadata].fillna("unknown").apply(
    lambda row: " | ".join(
        f"{col}: {row[col]}" for col in metadata
    ),
    axis=1
)

view2 = model.encode(
    context.tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Save aligned representations
features = [f"feature_{i+1}" for i in range(384)]

pd.DataFrame(view1, columns=features).to_csv(
    OUTPUT / "dataset_view1.csv", index=False
)

pd.DataFrame(view2, columns=features).to_csv(
    OUTPUT / "dataset_view2.csv", index=False
)

df[["label_three"]].to_csv(
    OUTPUT / "dataset_labels.csv", index=False
)

# Preserve split information for reproducibility
df[["id", "split"]].to_csv(
    OUTPUT / "dataset_splits.csv", index=False
)

print("\nDetoxSocMed-MD: Dataset generation completed")
print("Semantic view:", view1.shape)
print("Contextual view:", view2.shape)
print("Labels:", df[["label_three"]].shape)
print("Output directory:", OUTPUT)
print(df["label_three"].value_counts())

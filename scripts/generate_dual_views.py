from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"

for directory in [OUTPUT, TABLES, FIGURES]:
    directory.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32 if DEVICE == "cuda" else 8

BETA = 0.9999

print("Project: DetoxSocMed-MD-CB")
print("Device:", DEVICE)

# ==================================================
# 2. LOAD LIAR2 DATASET
# ==================================================

frames = []

for split in ["train", "validation", "test"]:

    path = RAW / f"{split}.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset: {path}"
        )

    df = pd.read_csv(path)

    df.columns = (
        df.columns.str.strip().str.lower()
    )

    df["split"] = split
    df["source_row"] = np.arange(len(df))

    frames.append(df)

    print(f"{split}: {len(df)} records")

data = pd.concat(frames, ignore_index=True)

original_count = len(data)

# ==================================================
# 3. MISSING VALUE TREATMENT
# ==================================================

data = data.replace(
    r"^\s*$",
    np.nan,
    regex=True
)

text_col = next(
    (
        c for c in ["statement", "claim", "text"]
        if c in data.columns
    ),
    None
)

if text_col is None:
    raise ValueError("Statement column not found.")

if "label" not in data.columns:
    raise ValueError("Label column not found.")

data = data.dropna(
    subset=[text_col, "label"]
).reset_index(drop=True)

data["sample_id"] = (
    data["split"].astype(str)
    + "_"
    + data["source_row"].astype(str)
)

data[text_col] = (
    data[text_col].astype(str).str.strip()
)

# ==================================================
# 4. SELECT CONTEXTUAL INFORMATION
# ==================================================

candidate_columns = [
    "subject",
    "subjects",
    "speaker",
    "job_title",
    "speaker_job_title",
    "state_info",
    "state",
    "party_affiliation",
    "party",
    "context"
]

context_cols = [
    c for c in candidate_columns
    if c in data.columns
]

if not context_cols:
    raise ValueError(
        "No contextual columns found. "
        "Available columns: "
        + str(data.columns.tolist())
    )

print("Contextual features:", context_cols)

data["context_available"] = (
    data[context_cols]
    .notna()
    .any(axis=1)
    .astype(int)
)

for col in context_cols:

    data[col] = (
        data[col]
        .fillna("[MISSING_CONTEXT]")
        .astype(str)
    )

# ==================================================
# 5. CONSTRUCT VIEW 1: SEMANTIC TEXT
# ==================================================

semantic_texts = data[text_col].tolist()

# ==================================================
# 6. CONSTRUCT VIEW 2: CONTEXTUAL TEXT
# ==================================================

contextual_texts = []

for _, row in data.iterrows():

    fields = []

    for col in context_cols:

        fields.append(
            f"{col}: {row[col]}"
        )

    contextual_texts.append(
        " | ".join(fields)
    )

# ==================================================
# 7. LOAD SENTENCE-BERT MODEL
# ==================================================

model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE
)

print("Sentence-BERT loaded successfully.")

# ==================================================
# 8. EXTRACT SEMANTIC EMBEDDINGS
# ==================================================

print("\nGenerating View 1...")

view1 = model.encode(
    semantic_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# ==================================================
# 9. EXTRACT CONTEXTUAL EMBEDDINGS
# ==================================================

print("\nGenerating View 2...")

view2 = model.encode(
    contextual_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# Zero representation when all context is absent
view2[
    data["context_available"].to_numpy() == 0
] = 0.0

# ==================================================
# 10. ENCODE TRUTHFULNESS LABELS
# ==================================================

encoder = LabelEncoder()

train_mask = data["split"].eq("train").to_numpy()
val_mask = data["split"].eq("validation").to_numpy()
test_mask = data["split"].eq("test").to_numpy()

raw_labels = data["label"].astype(str).str.strip()

encoder.fit(raw_labels[train_mask])

labels = encoder.transform(raw_labels)

K = len(encoder.classes_)

# ==================================================
# 11. CLASS-BALANCED WEIGHTING
# ==================================================

class_counts = np.bincount(
    labels[train_mask],
    minlength=K
)

if np.any(class_counts == 0):
    raise ValueError("Empty training class detected.")

weights = (1 - BETA) / (
    1 - np.power(BETA, class_counts)
)

weights = weights / weights.sum() * K

class_weights = pd.DataFrame({
    "class_id": np.arange(K),
    "frequency": class_counts,
    "class_weight": weights
})

# ==================================================
# 12. VALIDATE DATASET ALIGNMENT
# ==================================================

N = len(data)

assert view1.shape == (N, 384)
assert view2.shape == (N, 384)
assert len(labels) == N

assert np.isfinite(view1).all()
assert np.isfinite(view2).all()

assert data["sample_id"].is_unique

assert np.all(
    train_mask.astype(int)
    + val_mask.astype(int)
    + test_mask.astype(int) == 1
)

# ==================================================
# 13. EXPORT VIEW 1 AND VIEW 2
# ==================================================

pd.DataFrame(
    view1,
    columns=[f"semantic_{i}" for i in range(384)]
).to_csv(
    OUTPUT / "dataset_view1.csv",
    index=False,
    float_format="%.8f"
)

pd.DataFrame(
    view2,
    columns=[f"contextual_{i}" for i in range(384)]
).to_csv(
    OUTPUT / "dataset_view2.csv",
    index=False,
    float_format="%.8f"
)

# ==================================================
# 14. EXPORT LABELS
# ==================================================

pd.DataFrame({
    "label": labels
}).to_csv(
    OUTPUT / "dataset_labels.csv",
    index=False
)

pd.DataFrame({
    "class_id": np.arange(K),
    "original_label": encoder.classes_
}).to_csv(
    OUTPUT / "label_mapping.csv",
    index=False
)

# ==================================================
# 15. EXPORT DATASET MASKS
# ==================================================

pd.DataFrame({
    "train_mask": train_mask.astype(int),
    "val_mask": val_mask.astype(int),
    "test_mask": test_mask.astype(int)
}).to_csv(
    OUTPUT / "dataset_masks.csv",
    index=False
)

data[
    ["sample_id", "split", "source_row"]
].to_csv(
    OUTPUT / "dataset_index.csv",
    index=False
)

pd.DataFrame({
    "context_available": data["context_available"]
}).to_csv(
    OUTPUT / "dataset_context_mask.csv",
    index=False
)

class_weights.to_csv(
    OUTPUT / "dataset_class_weights.csv",
    index=False
)

# ==================================================
# 16. EXPORT NUMPY MATRICES
# ==================================================

np.save(OUTPUT / "dataset_view1.npy", view1)
np.save(OUTPUT / "dataset_view2.npy", view2)
np.save(OUTPUT / "dataset_labels.npy", labels)

# ==================================================
# 17. GENERATE DATASET SUMMARY
# ==================================================

summary = pd.DataFrame({
    "Dataset": [
        "View 1",
        "View 2",
        "Labels",
        "Training",
        "Validation",
        "Testing",
        "Removed records"
    ],
    "Records": [
        N,
        N,
        N,
        int(train_mask.sum()),
        int(val_mask.sum()),
        int(test_mask.sum()),
        original_count - N
    ],
    "Features": [
        view1.shape[1],
        view2.shape[1],
        1,
        384,
        384,
        384,
        0
    ]
})

summary.to_csv(
    TABLES / "dual_view_summary.csv",
    index=False
)

# ==================================================
# 18. CLASS DISTRIBUTION FIGURE
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    encoder.classes_.astype(str),
    class_counts
)

plt.xlabel("Truthfulness class")
plt.ylabel("Training records")
plt.title("LIAR2 Training Class Distribution")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    FIGURES / "dual_view_class_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 19. DISPLAY FINAL RESULTS
# ==================================================

print("\nDATASET GENERATION COMPLETED")

print("\nView 1 shape:", view1.shape)
print("View 2 shape:", view2.shape)
print("Labels shape:", labels.shape)

print("\nDataset summary:")
print(summary.to_string(index=False))

print("\nClass weights:")
print(class_weights.to_string(index=False))

print("\nOutput directory:", OUTPUT)

from pathlib import Path
import pandas as pd

PROJECT_NAME = "DetoxSocMed-MD"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "processed"
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "False",
    1: "Suspicious",
    2: "True"
}

def map_label(label):
    label = str(label).strip().lower()
    label = label.replace("_", "-").replace(" ", "-")

    if label in ["pants-fire", "false"]:
        return 0
    elif label in ["barely-true", "half-true"]:
        return 1
    elif label in ["mostly-true", "true"]:
        return 2
    else:
        raise ValueError(f"Unknown label: {label}")

def load_dataset(split):
    names = [split]

    if split == "val":
        names.extend(["valid", "validation"])

    for name in names:
        for ext in ["csv", "tsv"]:
            path = DATA_DIR / f"{name}.{ext}"

            if path.is_file():
                sep = "\t" if ext == "tsv" else ","
                df = pd.read_csv(path, sep=sep)

                df.columns = df.columns.str.strip().str.lower()

                if "label" not in df.columns:
                    if ext == "tsv":
                        df = pd.read_csv(
                            path, sep=sep, header=None
                        )
                        df = df.rename(columns={1: "label"})
                    else:
                        raise ValueError(
                            f"Missing label column: {path}"
                        )

                return df

    raise FileNotFoundError(
        f"Dataset split not found: {split} in {DATA_DIR}"
    )

datasets = []

for split in ["train", "val", "test"]:
    df = load_dataset(split)

    df["original_label"] = df["label"]
    df["label_id"] = df["label"].apply(map_label)
    df["mapped_label"] = df["label_id"].map(CLASS_NAMES)
    df["split"] = split

    df.to_csv(
        OUTPUT_DIR / f"{split}_three_class.csv",
        index=False
    )

    datasets.append(df)

    print(f"\n{split.upper()} DATASET")
    print(df["mapped_label"].value_counts())

combined = pd.concat(datasets, ignore_index=True)

combined.to_csv(
    OUTPUT_DIR / "liar2_three_class.csv",
    index=False
)

combined[["label_id"]].to_csv(
    OUTPUT_DIR / "dataset_labels.csv",
    index=False
)

summary = pd.crosstab(
    combined["split"],
    combined["mapped_label"],
    margins=True
)

summary.to_csv(
    RESULTS_DIR / "class_distribution.csv"
)

print("\nThree-class distribution:")
print(summary)

print(f"\nProject: {PROJECT_NAME}")
print(f"Total records: {len(combined)}")
print("Label mapping completed successfully.")

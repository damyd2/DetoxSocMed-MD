from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "chengxuphd/liar2"

print("Project: DetoxSocMed-MD")
print("Downloading LIAR2 dataset...")

dataset = load_dataset(DATASET_NAME)

total_records = 0

for split in ["train", "validation", "test"]:

    if split not in dataset:
        raise ValueError(f"Missing dataset split: {split}")

    df = dataset[split].to_pandas()

    output = RAW_DIR / f"{split}.csv"

    df.to_csv(output, index=False)

    total_records += len(df)

    print(f"{split}: {len(df)} records")
    print(f"Saved: {output}")

print(f"Total records: {total_records}")
print("LIAR2 download completed successfully.")

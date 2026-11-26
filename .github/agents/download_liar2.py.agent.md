
from pathlib import Path
from datasets import load_dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading LIAR2 dataset...")

dataset = load_dataset("chengxuphd/liar2")

print("Available splits:", list(dataset.keys()))

split_aliases = {
    "train": "train",
    "validation": "valid",
    "test": "test",
}

for source_split, output_split in split_aliases.items():
    if source_split not in dataset:
        print(f"Split not found: {source_split}")
        continue

    df = dataset[source_split].to_pandas()

    output_file = DATA_DIR / f"{output_split}.csv"
    df.to_csv(output_file, index=False)

    print(f"Saved: {output_file}")
    print(f"Records: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")

print("LIAR2 download completed.")

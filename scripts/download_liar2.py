from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

DATA_DIR.mkdir(parents=True, exist_ok=True)

print("DetoxSocMed-MD: Downloading LIAR2")

dataset = load_dataset("chengxuphd/liar2")

for split in ["train", "validation", "test"]:
    df = dataset[split].to_pandas()

    output = DATA_DIR / f"{split}.csv"

    df.to_csv(output, index=False)

    print(f"{split}: {len(df)} records")
    print(f"Saved: {output}")

print("Dataset download completed.")

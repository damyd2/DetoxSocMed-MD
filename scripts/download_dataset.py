from datasets import load_dataset

dataset = load_dataset("chengxuphd/liar2")

print(dataset)

for split in dataset:
    print(f"{split}: {len(dataset[split])}")
    dataset[split].to_csv(f"data/{split}.csv")

dataset.save_to_disk("data/liar2")

print("Dataset downloaded successfully.")

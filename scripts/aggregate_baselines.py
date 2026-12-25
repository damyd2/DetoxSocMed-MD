import argparse
import json
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    default="results/baselines"
)

args = parser.parse_args()

root = Path(args.input)

records = []

for file in root.rglob("metrics.json"):

    with open(file) as f:
        record = json.load(f)

    if {"model", "classes", "seed", "macro_f1"} <= record.keys():
        records.append(record)

if not records:
    raise RuntimeError("No completed experiments found.")

df = pd.DataFrame(records)

df = df.drop_duplicates(
    subset=["model", "classes", "seed"]
)

df.to_csv(
    root / "all_experimental_runs.csv",
    index=False
)

summary = df.groupby(
    ["model", "classes"]
).agg(
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", "std"),
    runs=("seed", "nunique")
).reset_index()

summary["mean_macro_f1"] *= 100
summary["std_macro_f1"] *= 100

def format_result(row):

    if row["runs"] < 5:
        return f"Pending ({int(row['runs'])}/5 runs)"

    return (
        f"{row['mean_macro_f1']:.2f} "
        f"± {row['std_macro_f1']:.2f}"
    )

summary["result"] = summary.apply(
    format_result,
    axis=1
)

table = summary.pivot(
    index="model",
    columns="classes",
    values="result"
).reindex(
    index=["roberta", "deberta"],
    columns=[3, 6]
).fillna("Pending")

table.index = [
    "RoBERTa-large",
    "DeBERTa-v3-large"
]

table.columns = [
    "Three-class (%)",
    "Six-class (%)"
]

summary.to_csv(
    root / "baseline_statistics.csv",
    index=False
)

table.to_csv(
    root / "transformer_comparison.csv"
)

print("\nFINAL BASELINE COMPARISON\n")
print(table.to_string())

print("\nExperimental statistics\n")
print(summary.to_string(index=False))


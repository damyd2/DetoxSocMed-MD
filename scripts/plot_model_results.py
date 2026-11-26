from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "results/tables/model_comparison.csv"
)

output = ROOT / "results/figures"
output.mkdir(parents=True, exist_ok=True)

metrics = ["Accuracy", "Macro-F1", "MCC", "ROC-AUC"]

df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title("LIAR2 Model Performance Comparison")
plt.ylabel("Evaluation Score")
plt.xlabel("Classification Model")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    output / "model_comparison.png",
    dpi=300
)

plt.close()

print("Figure generated successfully.")

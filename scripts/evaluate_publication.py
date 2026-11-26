from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    balanced_accuracy_score
)

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = ROOT / "results/predictions"
OUTPUT = ROOT / "results/tables"

OUTPUT.mkdir(parents=True, exist_ok=True)

rows = []
reference = None

for path in sorted(PREDICTIONS.glob("*.csv")):

    df = pd.read_csv(path)

    if df["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate IDs: {path}")

    df = df.sort_values("sample_id")

    current = df[
        ["sample_id", "y_true"]
    ].reset_index(drop=True)

    if reference is None:
        reference = current

    elif not reference.equals(current):
        raise ValueError(
            f"Inconsistent test records: {path}"
        )

    y_true = df["y_true"]
    y_pred = df["y_pred"]

    probability_columns = sorted(
        [
            c for c in df.columns
            if c.startswith("p_")
        ],
        key=lambda c: int(c[2:])
    )

    probabilities = df[
        probability_columns
    ].to_numpy()

    labels = np.arange(len(probability_columns))

    if not np.isfinite(probabilities).all():
        raise ValueError(f"Invalid values: {path}")

    if (probabilities < 0).any():
        raise ValueError(f"Negative probabilities: {path}")

    if not np.allclose(
        probabilities.sum(axis=1), 1,
        atol=1e-4
    ):
        raise ValueError(f"Invalid probabilities: {path}")

    if not np.isin(y_true, labels).all():
        raise ValueError(f"Invalid labels: {path}")

    auc = roc_auc_score(
        y_true,
        probabilities,
        labels=labels,
        multi_class="ovr",
        average="macro"
    ) if len(labels) > 2 else roc_auc_score(
        y_true, probabilities[:, 1]
    )

    rows.append({
        "Model": path.stem,
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),
        "Macro-F1": f1_score(
            y_true, y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "MCC": matthews_corrcoef(
            y_true, y_pred
        ),
        "ROC-AUC": auc,
        "Balanced Accuracy":
            balanced_accuracy_score(
                y_true, y_pred
            )
    })

if not rows:
    raise FileNotFoundError(
        "No prediction CSV files found. "
        "Train models and export predictions first."
    )

results = pd.DataFrame(rows).sort_values(
    "Macro-F1",
    ascending=False
)

results.to_csv(
    OUTPUT / "publication_results.csv",
    index=False
)

results.to_latex(
    OUTPUT / "publication_results.tex",
    index=False,
    float_format="%.4f"
)

print(results.round(4).to_string(index=False))

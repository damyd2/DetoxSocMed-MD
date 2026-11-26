# Generated after training (saved model weights)
from pathlib import Path

print("LIAR2 data preparation started successfully!")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATA_DIR)
print("Output directory:", OUTPUT_DIR)

print("\nAvailable CSV files:")

for file in PROJECT_DIR.rglob("*.csv"):
    if ".venv" not in file.parts:
        print(file.relative_to(PROJECT_DIR))

print("\nLIAR2 preparation script executed successfully.")
from pathlib import Path

PROJECT_DIR = Path("/workspaces/liar2-main")

print("Searching for LIAR2 dataset files...")

for file in PROJECT_DIR.rglob("*"):
    if not file.is_file():
        continue

    if file.suffix.lower() not in {".csv", ".json", ".tsv"}:
        continue

    if any(part in {".venv", "results", "processed"} for part in file.parts):
        continue

    print(file.relative_to(PROJECT_DIR))
    from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Standard LIAR-style TSV column names.
# Verify these against your actual LIAR2 files.
COLUMN_NAMES = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job_title",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]#!/usr/bin/env python3
"""Evaluate saved LIAR2 model predictions and produce classification and ablation tables.
Input CSV per model: true_label,pred_label,prob_0,prob_1,prob_2
Probability columns must correspond to the same fixed three-class mapping.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

MODELS = ['TF-IDF + SVM', 'DistilBERT', 'RoBERTa', 'GCN', 'GraphSAGE', 'Three-layer GAT', 'DFTQXSOCMFD-MD']

def evaluate(path):
    df = pd.read_csv(path)
    required = ['true_label', 'pred_label', 'prob_0', 'prob_1', 'prob_2']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    y = df['true_label'].to_numpy(dtype=int)
    pred = df['pred_label'].to_numpy(dtype=int)
    probs = df[['prob_0', 'prob_1', 'prob_2']].to_numpy(dtype=float)
    if len(y) == 0 or not np.isin(y, [0, 1, 2]).all() or not np.isin(pred, [0, 1, 2]).all():
        raise ValueError(f'{path}: labels must be nonempty and in 0,1,2')
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-3):
        raise ValueError(f'{path}: probability rows must sum to 1')
    auc = float('nan')
    if set(np.unique(y)) == {0, 1, 2}:
        auc = roc_auc_score(y, probs, multi_class='ovr', average='macro', labels=[0, 1, 2])
    return {'Accuracy': accuracy_score(y, pred), 'Macro-F1': f1_score(y, pred, labels=[0,1,2], average='macro', zero_division=0), 'MCC': matthews_corrcoef(y, pred), 'ROC-AUC': auc}, y

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions-dir', default='results/predictions')
    p.add_argument('--output-dir', default='results')
    p.add_argument('--expected-test-size', type=int, default=None)
    args = p.parse_args()
    src, out = Path(args.predictions_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'TF-IDF + SVM':'tfidf_svm', 'DistilBERT':'distilbert', 'RoBERTa':'roberta', 'GCN':'gcn', 'GraphSAGE':'graphsage', 'Three-layer GAT':'gat_3layer', 'DFTQXSOCMFD-MD':'dftqxsocmfd_md'}
    rows, reference = [], None
    for name in MODELS:
        path = src / (manifest[name] + '.csv')
        if not path.exists():
            rows.append({'Model':name, **{k:'Pending' for k in ['Accuracy','Macro-F1','MCC','ROC-AUC']}})
            continue
        metrics, y = evaluate(path)
        if args.expected_test_size is not None and len(y) != args.expected_test_size:
            raise ValueError(f'{path}: expected {args.expected_test_size} test rows, got {len(y)}')
        if reference is not None and not np.array_equal(y, reference):
            raise ValueError(f'{path}: test labels/order differ from other model files')
        reference = y.copy()
        rows.append({'Model':name, **{k:round(v,4) for k,v in metrics.items()}})
    table = pd.DataFrame(rows)
    table.to_csv(out / 'table1_liar2_results.csv', index=False)
    print('\nTable 1: LIAR2 test classification results')
    print(table.to_string(index=False))
    print('\nSaved:', out / 'table1_liar2_results.csv')
    ablations = sorted(src.glob('ablation_*.csv'))
    if ablations:
        ab_rows = []
        for path in ablations:
            metrics, y = evaluate(path)
            if reference is not None and not np.array_equal(y, reference):
                raise ValueError(f'{path}: test labels/order differ')
            ab_rows.append({'Ablation':path.stem.removeprefix('ablation_'), **{k:round(v,4) for k,v in metrics.items()}})
        ab_table = pd.DataFrame(ab_rows)
        ab_table.to_csv(out / 'liar2_ablation_results.csv', index=False)
        print('\nAblation results\n', ab_table.to_string(index=False))

if __name__ == '__main__':
    main()
import pandas as pd

# Table 1: LIAR2 Three-Class Classification Results
data = {
    "Model": [
        "TF-IDF + SVM",
        "DistilBERT",
        "RoBERTa",
        "GCN",
        "GraphSAGE",
        "Three-layer GAT",
        "DFTQXSOCMFD-MD"
    ],
    "Accuracy": ["Pending"] * 7,
    "Macro-F1": ["Pending"] * 7,
    "MCC": ["Pending"] * 7,
    "ROC-AUC": ["Pending"] * 7
}

df = pd.DataFrame(data)

print("\nTable 1. Three-class classification results on LIAR2")
print(df.to_string(index=False))

# Save table
df.to_csv("table1_liar2_results.csv", index=False)
df = pd.DataFrame(data)

print("\nTable 1. Three-class classification results on LIAR2")
print(df.to_string(index=False))

# Save table
df.to_csv("table1_liar2_results.csv", index=False)
results = pd.DataFrame({
    "Model": models,
    "Accuracy": accuracy,
    "Macro-F1": macro_f1
})

print("\nTable 1. Three-class classification results on LIAR2")
print(results.to_string(index=False))

print("\nTable 1. Three-class classification results on LIAR2")
print(df.to_string(index=False))
ablation = {
    "Experiment": ["A0", "A1", "A2", "A3", "A4", "A5", "A6"],
    "Configuration": [
        "Full proposed model",
        "Without graph propagation",
        "Without metadata features",
        "Without relational features",
        "Without attention/gating",
        "Without auxiliary loss",
        "Text-only representation"
    ],
    "Accuracy": ["Pending"] * 7,
    "Macro-F1": ["Pending"] * 7,
    "MCC": ["Pending"] * 7,
    "ROC-AUC": ["Pending"] * 7
}

df_ablation = pd.DataFrame(ablation)

display(
    df_ablation.style.set_caption(
        "Table 2. Ablation experiments on the LIAR2 dataset"
    )
)

df_ablation.to_csv(
    output_dir / "liar2_ablation_results.csv",
    index=False
)
import pandas as pd

# LIAR2 classification results
data = {
    "Model": [
        "TF-IDF + SVM",
        "DistilBERT",
        "RoBERTa",
        "GCN",
        "GraphSAGE",
        "Three-layer GAT",
        "DFTQXSOCMFD-MD"
    ],
    "Accuracy": ["Pending"] * 7,
    "Macro-F1": ["Pending"] * 7,
    "MCC": ["Pending"] * 7,
    "ROC-AUC": ["Pending"] * 7
}

df = pd.DataFrame(data)

print("\nTable 1. Three-class classification results on LIAR2")
print(df.to_string(index=False))

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Adjust these to your actual CSV column names.
TEXT_COL = "statement"
LABEL_COL = "label"

# Expected encoded labels:
# 0 = False, 1 = Suspicious, 2 = True

def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)

    required = [TEXT_COL, LABEL_COL]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=required).copy()
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    if not df[LABEL_COL].isin([0, 1, 2]).all():
        raise ValueError(
            "Labels must be mapped to 0, 1, 2 first."
        )

    return df

train = load_data("train.csv")
valid = load_data("valid.csv")
test = load_data("test.csv")

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("svm", LinearSVC(
        C=1.0,
        random_state=42,
        max_iter=5000
    ))
])

# Train only on the training partition.
model.fit(train[TEXT_COL], train[LABEL_COL])

# Validation results for model selection.
valid_preds = model.predict(valid[TEXT_COL])
print("Validation macro-F1:",
      f1_score(valid[LABEL_COL], valid_preds,
               average="macro"))

# Evaluate the held-out test partition.
X_test = test[TEXT_COL]
y_test = test[LABEL_COL].to_numpy()

preds = model.predict(X_test)
scores = model.decision_function(X_test)

# Decision scores support an ROC-AUC calculation
# for each one-vs-rest class.
from sklearn.preprocessing import label_binarize
y_binary = label_binarize(y_test, classes=[0, 1, 2])

auc_per_class = [
    roc_auc_score(y_binary[:, i], scores[:, i])
    for i in range(3)
]

metrics = {
    "Model": "TF-IDF + SVM",
    "Accuracy": accuracy_score(y_test, preds),
    "Macro-F1": f1_score(
        y_test, preds, average="macro"
    ),
    "MCC": matthews_corrcoef(y_test, preds),
    "ROC-AUC": float(np.mean(auc_per_class))
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "svm_results.csv",
    index=False
)

print(json.dumps(metrics, indent=2))
print
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

df = pd.read_csv("results/predictions/gcn.csv")

required = [
    "true_label", "pred_label",
    "prob_0", "prob_1", "prob_2"
]

assert all(c in df.columns for c in required)
assert len(df) == 2296, "Unexpected LIAR2 test size"

y_true = df["true_label"].to_numpy()
y_pred = df["pred_label"].to_numpy()
probs = df[["prob_0", "prob_1", "prob_2"]].to_numpy()

assert np.isin(y_true, [0, 1, 2]).all()
assert np.isin(y_pred, [0, 1, 2]).all()
assert np.isfinite(probs).all()
assert (probs >= 0).all()
assert (probs <= 1).all()
assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)

results = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Macro-F1": f1_score(
        y_true, y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    ),
    "MCC": matthews_corrcoef(y_true, y_pred),
    "ROC-AUC": roc_auc_score(
        y_true,
        probs,
        labels=[0, 1, 2],
        multi_class="ovr",
        average="macro"
    )
}

print("\nLIAR2 Model Evaluation")
print(pd.Series(results).round(4))
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PREDICTIONS_DIR = BASE_DIR / "results" / "predictions"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Models to evaluate
MODELS = {
    "TF-IDF + SVM": "tfidf_svm.csv",
    "DistilBERT": "distilbert.csv",
    "RoBERTa": "roberta.csv",
    "GCN": "gcn.csv",
    "GraphSAGE": "graphsage.csv",
    "Three-layer GAT": "gat_3layer.csv",
    "DFTQXSOCMFD-MD": "dftqxsocmfd_md.csv"
}

results = []

for model_name, filename in MODELS.items():

    file_path = PREDICTIONS_DIR / filename

    if not file_path.exists():
        print(f"Skipping {model_name}: predictions not found")
        continue

    df = pd.read_csv(file_path)

    required = [
        "true_label",
        "pred_label",
        "prob_0",
        "prob_1",
        "prob_2"
    ]

    if not all(col in df.columns for col in required):
        print(f"Skipping {model_name}: missing columns")
        continue

    y_true = df["true_label"].to_numpy()
    y_pred = df["pred_label"].to_numpy()

    probabilities = df[
        ["prob_0", "prob_1", "prob_2"]
    ].to_numpy(dtype=float)

    if len(df) != 2296:
        print(f"Skipping {model_name}: unexpected test size")
        continue

    if not (
        np.isin(y_true, [0, 1, 2]).all()
        and np.isin(y_pred, [0, 1, 2]).all()
        and np.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and (probabilities <= 1).all()
        and np.allclose(
            probabilities.sum(axis=1), 1, atol=1e-5
        )
    ):
        print(f"Skipping {model_name}: invalid predictions")
        continue

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    mcc = matthews_corrcoef(y_true, y_pred)

    try:
        auc = roc_auc_score(
            y_true,
            probabilities,
            labels=[0, 1, 2],
            multi_class="ovr",
            average="macro"
        )
    except ValueError:
        auc = np.nan

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro-F1": macro_f1,
        "MCC": mcc,
        "ROC-AUC": auc
    })

    print(f"\nClassification report: {model_name}")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))

# Display and save results
if results:

    results_df = pd.DataFrame(results)

    print("\nTable 1. LIAR2 Classification Results\n")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    output_file = OUTPUT_DIR / "table1_liar2_results.csv"

    results_df.to_csv(output_file, index=False)

    print(f"\nResults saved to: {output_file}")

else:
    print("\nNo valid prediction files found.")
    print(f"Expected directory: {PREDICTIONS_DIR}")
    print("Train the models and save their test predictions first.")
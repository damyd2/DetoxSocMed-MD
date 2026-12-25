import os
import gc
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    set_seed
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["roberta", "deberta"],
    required=True
)
parser.add_argument(
    "--classes", type=int,
    choices=[3, 6], required=True
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--output", default="results/baselines")

args = parser.parse_args()

MODELS = {
    "roberta": "FacebookAI/roberta-large",
    "deberta": "microsoft/deberta-v3-large"
}

model_name = MODELS[args.model]

set_seed(args.seed)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU unavailable. "
        "Run this training script in Google Colab GPU."
    )

print("GPU:", torch.cuda.get_device_name(0))

output = Path(args.output) / (
    f"{args.model}_{args.classes}class_seed{args.seed}"
)

output.mkdir(parents=True, exist_ok=True)

if (output / "metrics.json").exists():
    print("Completed run already exists. Skipping.")
    raise SystemExit(0)

dataset = load_dataset("chengxuphd/liar2")

print(dataset)

columns = dataset["train"].column_names

text_column = next(
    (c for c in ["statement", "claim", "text"]
     if c in columns),
    None
)

label_column = next(
    (c for c in ["label", "labels", "veracity"]
     if c in columns),
    None
)

if text_column is None or label_column is None:
    raise ValueError(f"Unexpected columns: {columns}")

feature = dataset["train"].features[label_column]

six_labels = [
    "pants-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true"
]

six_mapping = {
    name: i for i, name in enumerate(six_labels)
}

three_mapping = {
    "pants-fire": 0,
    "false": 0,
    "barely-true": 1,
    "half-true": 1,
    "mostly-true": 2,
    "true": 2
}

mapping = (
    three_mapping
    if args.classes == 3
    else six_mapping
)

label_names = (
    ["False", "Suspicious", "True"]
    if args.classes == 3
    else six_labels
)

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

def preprocess(batch):

    labels = []

    for value in batch[label_column]:

        if isinstance(value, (int, np.integer)):
            if not hasattr(feature, "int2str"):
                raise ValueError(
                    "Integer label mapping must be verified."
                )
            value = feature.int2str(int(value))

        value = str(value).lower().strip()
        value = value.replace("_", "-").replace(" ", "-")

        if value == "pants-on-fire":
            value = "pants-fire"

        if value not in mapping:
            raise ValueError(f"Unknown label: {value}")

        labels.append(mapping[value])

    texts = [
        str(t) if t is not None else ""
        for t in batch[text_column]
    ]

    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=128
    )

    encoded["labels"] = labels

    return encoded

encoded = dataset.map(
    preprocess,
    batched=True,
    remove_columns=columns
)

for split in encoded:
    print(split, len(encoded[split]))

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=args.classes,
    id2label=dict(enumerate(label_names)),
    label2id={
        name: i for i, name in enumerate(label_names)
    }
)

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "macro_f1": f1_score(
            labels, predictions,
            average="macro", zero_division=0
        ),
        "macro_precision": precision_score(
            labels, predictions,
            average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            labels, predictions,
            average="macro", zero_division=0
        ),
        "mcc": matthews_corrcoef(
            labels, predictions
        )
    }

training_args = TrainingArguments(
    output_dir=str(output / "checkpoints"),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=16,
    num_train_epochs=args.epochs,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    gradient_checkpointing=True,
    optim="adafactor",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    save_total_limit=2,
    logging_steps=50,
    seed=args.seed,
    data_seed=args.seed,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded["train"],
    eval_dataset=encoded["validation"],
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(
        tokenizer=tokenizer
    ),
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=2
        )
    ]
)

from transformers.trainer_utils import get_last_checkpoint

checkpoint = get_last_checkpoint(
    str(output / "checkpoints")
) if (output / "checkpoints").exists() else None

trainer.train(
    resume_from_checkpoint=checkpoint
)

prediction = trainer.predict(encoded["test"])

metrics = compute_metrics(
    (prediction.predictions, prediction.label_ids)
)

metrics.update({
    "model": args.model,
    "classes": args.classes,
    "seed": args.seed,
    "test_samples": len(encoded["test"])
})

predicted_labels = np.argmax(
    prediction.predictions,
    axis=-1
)

pd.DataFrame({
    "true_label": prediction.label_ids,
    "predicted_label": predicted_labels
}).to_csv(
    output / "predictions.csv",
    index=False
)

np.save(
    output / "logits.npy",
    prediction.predictions
)

with open(output / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print(json.dumps(metrics, indent=4))

del trainer, model

gc.collect()
torch.cuda.empty_cache()


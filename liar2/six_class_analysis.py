from __future__ import annotations

import copy
import random
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from torch_geometric.nn import GCNConv


DATA_DIR = Path(__file__).resolve().parent
RESULTS_DIR = DATA_DIR / "results" / "six_class"
SPLIT_FILES = {"train": "train.csv", "validation": "valid.csv", "test": "test.csv"}
CLASS_NAMES = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
LABEL_MAP = {index: index for index in range(len(CLASS_NAMES))}
LABEL_MAP.update({name: index for index, name in enumerate(CLASS_NAMES)})
LABEL_MAP.update({"pants_on_fire": 0, "pants on fire": 0})
METADATA_COLUMNS = ["date", "subject", "speaker", "speaker_description", "state_info", "context"]
RELATION_FIELDS = ["speaker", "subject", "context"]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
K_NEIGHBORS = 5
MAX_RELATION_NEIGHBORS = 5
HIDDEN_DIM = 128
MAX_EPOCHS = 20
PATIENCE = 4
HYBRID_MAX_EPOCHS = 30
HYBRID_PATIENCE = 8
LEARNING_RATE = 1e-3
CONTRASTIVE_WEIGHT = 0.1
HYBRID_CONTRASTIVE_WEIGHT = 0.01
HYBRID_AUXILIARY_WEIGHT = 0.25
CLASS_IDS = list(range(len(CLASS_NAMES)))


class AblationModel(nn.Module):
    def __init__(self, mode: str, input_dim: int, hidden_dim: int, classes: int) -> None:
        super().__init__()
        self.mode = mode
        if mode in ("text_gcn", "metadata_gcn"):
            self.single_conv1 = GCNConv(input_dim, hidden_dim)
            self.single_conv2 = GCNConv(hidden_dim, hidden_dim)
            self.single_conv3 = GCNConv(hidden_dim, hidden_dim)
            self.classifier = nn.Linear(hidden_dim, classes)
        elif mode in ("multiview_gcn", "hybrid_three_layer"):
            if mode == "multiview_gcn":
                self.text_conv1 = GCNConv(input_dim, hidden_dim)
                self.text_conv2 = GCNConv(hidden_dim, hidden_dim)
                self.text_conv3 = GCNConv(hidden_dim, hidden_dim)
            self.metadata_conv1 = GCNConv(input_dim, hidden_dim)
            self.metadata_conv2 = GCNConv(hidden_dim, hidden_dim)
            self.metadata_conv3 = GCNConv(hidden_dim, hidden_dim)
            if mode == "hybrid_three_layer":
                self.text_mlp = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                )
                self.metadata_mlp = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                )
                self.text_norm = nn.LayerNorm(hidden_dim)
                self.metadata_norm = nn.LayerNorm(hidden_dim)
                self.text_classifier = nn.Linear(hidden_dim, classes)
                self.metadata_classifier = nn.Linear(hidden_dim, classes)
                self.view_gate = nn.Linear(hidden_dim * 2, 2)
                self.classifier = nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden_dim, classes),
                )
            else:
                self.classifier = nn.Linear(hidden_dim * 2, classes)
        elif mode == "multiview_mlp":
            self.text_fc = nn.Linear(input_dim, hidden_dim)
            self.metadata_fc = nn.Linear(input_dim, hidden_dim)
            self.classifier = nn.Linear(hidden_dim * 2, classes)
        else:
            raise ValueError(f"Unknown ablation mode: {mode}")

    def _three_layer_gcn(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        layer1: GCNConv,
        layer2: GCNConv,
        layer3: GCNConv,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = F.relu(layer1(features, edge_index, edge_weight))
        values = F.dropout(values, p=0.3, training=self.training)
        values = F.relu(layer2(values, edge_index, edge_weight))
        values = F.dropout(values, p=0.3, training=self.training)
        return F.relu(layer3(values, edge_index, edge_weight))

    def forward(
        self,
        text: torch.Tensor,
        text_edges: torch.Tensor,
        metadata: torch.Tensor,
        metadata_edges: torch.Tensor,
        metadata_edge_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self.mode == "text_gcn":
            text_embedding = self._three_layer_gcn(
                text, text_edges, self.single_conv1, self.single_conv2, self.single_conv3
            )
            return self.classifier(text_embedding), text_embedding, None, None
        if self.mode == "metadata_gcn":
            metadata_embedding = self._three_layer_gcn(
                metadata,
                metadata_edges,
                self.single_conv1,
                self.single_conv2,
                self.single_conv3,
                metadata_edge_weights,
            )
            return self.classifier(metadata_embedding), metadata_embedding, None, None
        if self.mode == "hybrid_three_layer":
            text_embedding = self.text_norm(self.text_mlp(text))
            metadata_gcn = self._three_layer_gcn(
                metadata,
                metadata_edges,
                self.metadata_conv1,
                self.metadata_conv2,
                self.metadata_conv3,
                metadata_edge_weights,
            )
            metadata_embedding = self.metadata_norm(metadata_gcn + self.metadata_mlp(metadata))
            gate = torch.softmax(
                self.view_gate(torch.cat([text_embedding, metadata_embedding], dim=1)), dim=1
            )
            fused = torch.cat(
                [gate[:, 0:1] * text_embedding, gate[:, 1:2] * metadata_embedding], dim=1
            )
            logits = self.classifier(fused)
            logits = logits + gate[:, 0:1] * self.text_classifier(text_embedding)
            logits = logits + gate[:, 1:2] * self.metadata_classifier(metadata_embedding)
            return logits, text_embedding, metadata_embedding, gate
        if self.mode == "multiview_gcn":
            text_embedding = self._three_layer_gcn(
                text, text_edges, self.text_conv1, self.text_conv2, self.text_conv3
            )
            metadata_embedding = self._three_layer_gcn(
                metadata,
                metadata_edges,
                self.metadata_conv1,
                self.metadata_conv2,
                self.metadata_conv3,
                metadata_edge_weights,
            )
        else:
            text_embedding = F.relu(self.text_fc(text))
            metadata_embedding = F.relu(self.metadata_fc(metadata))
        return (
            self.classifier(torch.cat([text_embedding, metadata_embedding], dim=1)),
            text_embedding,
            metadata_embedding,
            None,
        )


def labels_to_six_classes(frame: pd.DataFrame) -> np.ndarray:
    raw = frame["label"]
    numeric = pd.to_numeric(raw, errors="coerce")
    numeric = numeric.where(numeric.between(0, len(CLASS_NAMES) - 1))
    textual = (
        raw.astype(str)
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .map(LABEL_MAP)
    )
    mapped = numeric.fillna(textual)
    if mapped.isna().any():
        raise ValueError(f"Unrecognized LIAR2 labels: {raw[mapped.isna()].unique().tolist()}")
    return mapped.to_numpy(dtype=np.int64)


def knn_edges(features: np.ndarray, device: torch.device) -> torch.Tensor:
    if len(features) < 2:
        raise ValueError("Each split needs at least two records for graph construction.")
    neighbors_count = min(K_NEIGHBORS, len(features) - 1)
    nearest = NearestNeighbors(n_neighbors=neighbors_count, metric="cosine", n_jobs=-1)
    nearest.fit(features)
    neighbors = nearest.kneighbors(
        features, n_neighbors=min(neighbors_count + 1, len(features)), return_distance=False
    )
    source = np.repeat(np.arange(len(features)), neighbors.shape[1])
    target = neighbors.reshape(-1)
    non_self = source != target
    source, target = source[non_self], target[non_self]
    edges = np.concatenate(
        [np.stack([source, target]), np.stack([target, source])], axis=1
    )
    return torch.as_tensor(edges, dtype=torch.long, device=device)


def relation_graph(
    frame: pd.DataFrame, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    buckets: dict[tuple[str, str], list[int]] = {}
    for row_index, row in frame.reset_index(drop=True).iterrows():
        for field in RELATION_FIELDS:
            raw_value = row.get(field)
            if pd.isna(raw_value):
                continue
            value = " ".join(str(raw_value).strip().lower().split())
            values = list(dict.fromkeys(value.split(";"))) if field == "subject" else [value]
            for item in values:
                item = item.strip()
                if item and item not in {"nan", "none", "unknown"}:
                    buckets.setdefault((field, item), []).append(row_index)

    rng = random.Random(seed)
    typed_edges: set[tuple[int, int, str]] = set()
    for (field, _), members in buckets.items():
        if len(members) < 2:
            continue
        for source_position, source in enumerate(members):
            candidate_count = len(members) - 1
            sampled_positions = rng.sample(
                range(candidate_count), min(candidate_count, MAX_RELATION_NEIGHBORS)
            )
            for sampled_position in sampled_positions:
                target_position = (
                    sampled_position
                    if sampled_position < source_position
                    else sampled_position + 1
                )
                target = members[target_position]
                low, high = sorted((source, target))
                typed_edges.add((low, high, field))

    pair_weights: dict[tuple[int, int], float] = {}
    for source, target, _field in typed_edges:
        pair_weights[(source, target)] = pair_weights.get((source, target), 0.0) + 1.0
    if not pair_weights:
        raise ValueError("No shared speaker, subject, or context relations found.")
    pairs = list(pair_weights)
    edge_index = np.asarray(
        [(source, target) for source, target in pairs]
        + [(target, source) for source, target in pairs],
        dtype=np.int64,
    ).T
    edge_weight = np.asarray(
        [pair_weights[pair] for pair in pairs] + [pair_weights[pair] for pair in pairs],
        dtype=np.float32,
    )
    return (
        torch.as_tensor(edge_index, dtype=torch.long, device=device),
        torch.as_tensor(edge_weight, dtype=torch.float32, device=device),
    )


def supervised_contrastive_loss(
    text_embedding: torch.Tensor,
    metadata_embedding: torch.Tensor,
    labels: torch.Tensor,
    sample_size: int = 512,
    temperature: float = 0.5,
) -> torch.Tensor:
    count = min(sample_size, len(text_embedding))
    indices = torch.randperm(len(text_embedding), device=text_embedding.device)[:count]
    representations = torch.cat(
        [
            F.normalize(text_embedding[indices], dim=1),
            F.normalize(metadata_embedding[indices], dim=1),
        ],
        dim=0,
    )
    contrastive_labels = torch.cat([labels[indices], labels[indices]], dim=0)
    logits = representations @ representations.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    non_self = ~torch.eye(len(logits), dtype=torch.bool, device=logits.device)
    positive = contrastive_labels[:, None].eq(contrastive_labels[None, :]) & non_self
    log_denominator = torch.logsumexp(logits.masked_fill(~non_self, float("-inf")), dim=1)
    log_probability = logits - log_denominator[:, None]
    positive_count = positive.sum(dim=1)
    if torch.any(positive_count == 0):
        raise RuntimeError("A contrastive anchor has no same-label positive pair.")
    mean_positive = log_probability.masked_fill(~positive, 0.0).sum(dim=1) / positive_count
    return -mean_positive.mean()


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    print(f"Using {device}; outputs: {RESULTS_DIR}")

    frames = {
        split: pd.read_csv(DATA_DIR / filename)
        for split, filename in SPLIT_FILES.items()
    }
    required_columns = {"label", "statement", *METADATA_COLUMNS}
    for split, frame in frames.items():
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{split} split is missing columns: {sorted(missing)}")

    encoded = {}
    for split, frame in frames.items():
        encoded[split] = {
            "labels": labels_to_six_classes(frame),
            "statement_text": frame["statement"].fillna("").astype(str).tolist(),
            "metadata_text": (
                frame[METADATA_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1).tolist()
            ),
            "ids": (
                frame["id"].astype(str).tolist()
                if "id" in frame.columns
                else [str(index) for index in range(len(frame))]
            ),
        }

    counts = pd.DataFrame(
        {
            split: np.bincount(data["labels"], minlength=len(CLASS_NAMES))
            for split, data in encoded.items()
        },
        index=CLASS_NAMES,
    )
    counts.index.name = "class"
    counts.to_csv(RESULTS_DIR / "liar2_six_class_split_counts.csv")
    print("Original six-label counts:")
    print(counts.to_string())

    encoder = SentenceTransformer(MODEL_NAME, device=str(device))
    graphs = {}
    for split, data in encoded.items():
        print(f"Encoding {split}: {len(data['labels']):,} claims")
        text = encoder.encode(
            data["statement_text"],
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        metadata = encoder.encode(
            data["metadata_text"],
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        metadata_edges, metadata_edge_weights = relation_graph(
            frames[split], device, SEED
        )
        graphs[split] = {
            "text": torch.as_tensor(text, dtype=torch.float32, device=device),
            "metadata": torch.as_tensor(metadata, dtype=torch.float32, device=device),
            "text_edges": knn_edges(text, device),
            "metadata_edges": metadata_edges,
            "metadata_edge_weights": metadata_edge_weights,
            "labels": torch.as_tensor(data["labels"], dtype=torch.long, device=device),
        }
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    variants = {
        "statement_only_gcn": "text_gcn",
        "metadata_only_gcn": "metadata_gcn",
        "two_view_gcn": "multiview_gcn",
        "hybrid_three_layer": "hybrid_three_layer",
        "two_view_no_graph_mlp": "multiview_mlp",
    }
    train_graph = graphs["train"]
    validation_graph = graphs["validation"]
    class_counts = torch.bincount(train_graph["labels"], minlength=len(CLASS_NAMES)).float()
    class_weights = class_counts.sum() / (len(CLASS_NAMES) * class_counts.clamp_min(1))
    checkpoint_path = RESULTS_DIR / "liar2_six_class_model_checkpoints.pth"
    checkpoint_metadata = {
        "model_modes": variants,
        "class_names": CLASS_NAMES,
        "label_mapping": LABEL_MAP,
        "encoder": MODEL_NAME,
        "k_neighbors": K_NEIGHBORS,
        "hidden_dim": HIDDEN_DIM,
        "graph_layers": 3,
        "hybrid_definition": (
            "three-layer text MLP plus weighted metadata relation GCN and metadata MLP, "
            "layer-normalized views, learned softmax gate, and per-view auxiliary classifiers"
        ),
        "training_objective": (
            "class-weighted cross entropy; hybrid adds 0.25-weighted per-view auxiliary "
            "cross entropy and 0.01-weighted sampled supervised contrastive loss"
        ),
        "hybrid_contrastive_weight": HYBRID_CONTRASTIVE_WEIGHT,
        "hybrid_auxiliary_weight": HYBRID_AUXILIARY_WEIGHT,
        "seed": SEED,
    }
    checkpoints = {}

    def save_checkpoints() -> None:
        torch.save(
            {
                **checkpoint_metadata,
                "checkpoints": checkpoints,
                "completed_models": list(checkpoints),
            },
            checkpoint_path,
        )

    histories = []
    metric_rows = []
    per_class_rows = []
    confusion_tables = {}
    test_predictions = {}
    test_probabilities = {}
    hybrid_diagnostics = []

    for variant_name, mode in variants.items():
        print(f"\nTraining six-class model: {variant_name}")
        model = AblationModel(
            mode, train_graph["text"].shape[1], HIDDEN_DIM, len(CLASS_NAMES)
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        best_f1 = -1.0
        best_state = None
        stale_epochs = 0
        max_epochs = HYBRID_MAX_EPOCHS if mode == "hybrid_three_layer" else MAX_EPOCHS
        patience = HYBRID_PATIENCE if mode == "hybrid_three_layer" else PATIENCE

        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits, text_embedding, metadata_embedding, _ = model(
                train_graph["text"],
                train_graph["text_edges"],
                train_graph["metadata"],
                train_graph["metadata_edges"],
                train_graph["metadata_edge_weights"],
            )
            classification_loss = F.cross_entropy(
                logits, train_graph["labels"], weight=class_weights
            )
            contrastive_loss = logits.new_zeros(())
            auxiliary_loss = logits.new_zeros(())
            if mode == "hybrid_three_layer":
                text_auxiliary_loss = F.cross_entropy(
                    model.text_classifier(text_embedding),
                    train_graph["labels"],
                    weight=class_weights,
                )
                metadata_auxiliary_loss = F.cross_entropy(
                    model.metadata_classifier(metadata_embedding),
                    train_graph["labels"],
                    weight=class_weights,
                )
                auxiliary_loss = 0.5 * (text_auxiliary_loss + metadata_auxiliary_loss)
                contrastive_loss = supervised_contrastive_loss(
                    text_embedding, metadata_embedding, train_graph["labels"]
                )
                loss = (
                    classification_loss
                    + HYBRID_AUXILIARY_WEIGHT * auxiliary_loss
                    + HYBRID_CONTRASTIVE_WEIGHT * contrastive_loss
                )
            elif mode in ("multiview_gcn", "multiview_mlp"):
                contrastive_loss = supervised_contrastive_loss(
                    text_embedding, metadata_embedding, train_graph["labels"]
                )
                loss = classification_loss + CONTRASTIVE_WEIGHT * contrastive_loss
            else:
                loss = classification_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_accuracy = (
                (logits.argmax(dim=1) == train_graph["labels"]).float().mean().item()
            )

            model.eval()
            with torch.no_grad():
                val_logits, val_text, val_metadata, val_gate = model(
                    validation_graph["text"],
                    validation_graph["text_edges"],
                    validation_graph["metadata"],
                    validation_graph["metadata_edges"],
                    validation_graph["metadata_edge_weights"],
                )
                val_truth = validation_graph["labels"].cpu().numpy()
                val_pred = val_logits.argmax(dim=1).cpu().numpy()
                val_macro_f1 = f1_score(
                    val_truth,
                    val_pred,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )

            val_counts = np.bincount(val_pred, minlength=len(CLASS_NAMES))
            val_matrix = confusion_matrix(val_truth, val_pred, labels=CLASS_IDS)
            class_val_f1 = f1_score(
                val_truth, val_pred, labels=CLASS_IDS, average=None, zero_division=0
            )
            history_row = {
                "model": variant_name,
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "classification_loss": float(classification_loss.detach().cpu()),
                "contrastive_loss": float(contrastive_loss.detach().cpu()),
                "auxiliary_loss": float(auxiliary_loss.detach().cpu()),
                "train_accuracy": train_accuracy,
                "validation_macro_f1": val_macro_f1,
            }
            for index, class_name in enumerate(CLASS_NAMES):
                history_row[f"validation_predicted_{class_name}"] = int(val_counts[index])
                history_row[f"validation_f1_{class_name}"] = float(class_val_f1[index])
                for predicted_index, predicted_name in enumerate(CLASS_NAMES):
                    history_row[
                        f"validation_actual_{class_name}_predicted_{predicted_name}"
                    ] = int(val_matrix[index, predicted_index])
            if mode == "hybrid_three_layer":
                gate_means = val_gate.mean(dim=0).cpu().numpy()
                gate_probabilities = val_gate.clamp_min(1e-8)
                history_row.update(
                    {
                        "validation_text_macro_f1": f1_score(
                            val_truth,
                            model.text_classifier(val_text).argmax(dim=1).cpu().numpy(),
                            labels=CLASS_IDS,
                            average="macro",
                            zero_division=0,
                        ),
                        "validation_metadata_macro_f1": f1_score(
                            val_truth,
                            model.metadata_classifier(val_metadata).argmax(dim=1).cpu().numpy(),
                            labels=CLASS_IDS,
                            average="macro",
                            zero_division=0,
                        ),
                        "validation_mean_text_gate": float(gate_means[0]),
                        "validation_mean_metadata_gate": float(gate_means[1]),
                        "validation_gate_entropy": float(
                            (
                                -(gate_probabilities * gate_probabilities.log())
                                .sum(dim=1)
                                .mean()
                            ).item()
                        ),
                    }
                )
            histories.append(history_row)
            print(
                f"{variant_name} epoch {epoch:02d}: loss={loss.item():.4f}, "
                f"train_accuracy={train_accuracy:.4f}, "
                f"val_macro_f1={val_macro_f1:.4f}, "
                f"val_predictions={val_counts.tolist()}"
            )

            if val_macro_f1 > best_f1:
                best_f1 = val_macro_f1
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    print("Early stopping on six-class validation macro-F1.")
                    break

        if best_state is None:
            raise RuntimeError(f"{variant_name} produced no validation checkpoint.")
        model.load_state_dict(best_state)
        checkpoints[variant_name] = {
            key: value.detach().cpu() for key, value in best_state.items()
        }
        save_checkpoints()
        model.eval()
        with torch.no_grad():
            test_logits, test_text, test_metadata, test_gate = model(
                graphs["test"]["text"],
                graphs["test"]["text_edges"],
                graphs["test"]["metadata"],
                graphs["test"]["metadata_edges"],
                graphs["test"]["metadata_edge_weights"],
            )
            probabilities = torch.softmax(test_logits, dim=1).cpu().numpy()

        test_truth = graphs["test"]["labels"].cpu().numpy()
        test_pred = probabilities.argmax(axis=1)
        test_predictions[variant_name] = test_pred
        test_probabilities[variant_name] = probabilities
        precision, recall, class_f1, support = precision_recall_fscore_support(
            test_truth, test_pred, labels=CLASS_IDS, zero_division=0
        )
        metric_rows.append(
            {
                "model": variant_name,
                "best_validation_macro_f1": best_f1,
                "test_accuracy": accuracy_score(test_truth, test_pred),
                "test_macro_precision": float(np.mean(precision)),
                "test_macro_recall": float(np.mean(recall)),
                "test_macro_f1": f1_score(
                    test_truth, test_pred, labels=CLASS_IDS, average="macro", zero_division=0
                ),
                "test_weighted_f1": f1_score(
                    test_truth, test_pred, labels=CLASS_IDS, average="weighted", zero_division=0
                ),
                "test_macro_ovr_roc_auc": roc_auc_score(
                    test_truth,
                    probabilities,
                    labels=CLASS_IDS,
                    average="macro",
                    multi_class="ovr",
                ),
            }
        )
        for index, class_name in enumerate(CLASS_NAMES):
            per_class_rows.append(
                {
                    "model": variant_name,
                    "class": class_name,
                    "precision": precision[index],
                    "recall": recall[index],
                    "f1_score": class_f1[index],
                    "support": int(support[index]),
                }
            )
        confusion_tables[variant_name] = pd.DataFrame(
            confusion_matrix(test_truth, test_pred, labels=CLASS_IDS),
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        )
        if mode == "hybrid_three_layer":
            test_counts = np.bincount(test_pred, minlength=len(CLASS_NAMES))
            with torch.no_grad():
                text_pred = model.text_classifier(test_text).argmax(dim=1).cpu().numpy()
                metadata_pred = (
                    model.metadata_classifier(test_metadata).argmax(dim=1).cpu().numpy()
                )
                gate_means = test_gate.mean(dim=0).cpu().numpy()
                gate_probabilities = test_gate.clamp_min(1e-8)
                gate_entropy = (
                    -(gate_probabilities * gate_probabilities.log()).sum(dim=1).mean().item()
                )
            hybrid_diagnostics.append(
                {
                    "model": variant_name,
                    "text_branch_macro_f1": f1_score(
                        test_truth,
                        text_pred,
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    ),
                    "metadata_branch_macro_f1": f1_score(
                        test_truth,
                        metadata_pred,
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    ),
                    "mean_text_gate": float(gate_means[0]),
                    "mean_metadata_gate": float(gate_means[1]),
                    "gate_entropy": gate_entropy,
                    **{
                        f"predicted_{name}": int(test_counts[index])
                        for index, name in enumerate(CLASS_NAMES)
                    },
                }
            )

    baseline_class = int(class_counts.argmax().item())
    baseline_name = f"majority_baseline_{CLASS_NAMES[baseline_class]}"
    test_truth = graphs["test"]["labels"].cpu().numpy()
    baseline_pred = np.full_like(test_truth, baseline_class)
    baseline_probabilities = np.eye(len(CLASS_NAMES), dtype=float)[baseline_pred]
    test_predictions[baseline_name] = baseline_pred
    test_probabilities[baseline_name] = baseline_probabilities
    baseline_precision, baseline_recall, baseline_f1, baseline_support = (
        precision_recall_fscore_support(
            test_truth, baseline_pred, labels=CLASS_IDS, zero_division=0
        )
    )
    metric_rows.append(
        {
            "model": baseline_name,
            "best_validation_macro_f1": np.nan,
            "test_accuracy": accuracy_score(test_truth, baseline_pred),
            "test_macro_precision": float(np.mean(baseline_precision)),
            "test_macro_recall": float(np.mean(baseline_recall)),
            "test_macro_f1": f1_score(
                test_truth, baseline_pred, labels=CLASS_IDS, average="macro", zero_division=0
            ),
            "test_weighted_f1": f1_score(
                test_truth, baseline_pred, labels=CLASS_IDS, average="weighted", zero_division=0
            ),
            "test_macro_ovr_roc_auc": roc_auc_score(
                test_truth,
                baseline_probabilities,
                labels=CLASS_IDS,
                average="macro",
                multi_class="ovr",
            ),
        }
    )
    for index, class_name in enumerate(CLASS_NAMES):
        per_class_rows.append(
            {
                "model": baseline_name,
                "class": class_name,
                "precision": baseline_precision[index],
                "recall": baseline_recall[index],
                "f1_score": baseline_f1[index],
                "support": int(baseline_support[index]),
            }
        )
    confusion_tables[baseline_name] = pd.DataFrame(
        confusion_matrix(test_truth, baseline_pred, labels=CLASS_IDS),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    metrics_df = pd.DataFrame(metric_rows).sort_values(
        "best_validation_macro_f1", ascending=False, na_position="last"
    )
    per_class_df = pd.DataFrame(per_class_rows)
    history_df = pd.DataFrame(histories)
    predictions_df = pd.DataFrame(
        {
            "record_id": encoded["test"]["ids"],
            "actual_label": [CLASS_NAMES[index] for index in test_truth],
        }
    )
    for model_name, predictions in test_predictions.items():
        predictions_df[f"predicted_{model_name}"] = [
            CLASS_NAMES[index] for index in predictions
        ]
        for index, class_name in enumerate(CLASS_NAMES):
            predictions_df[f"probability_{model_name}_{class_name}"] = (
                test_probabilities[model_name][:, index]
            )

    for model_name, matrix_df in confusion_tables.items():
        matrix_df.index.name = "actual_label"
        matrix_df.to_csv(
            RESULTS_DIR / f"liar2_six_class_{model_name}_actual_rows_predicted_columns.csv"
        )
        totals = matrix_df.to_numpy().sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix_df.to_numpy(),
            totals,
            out=np.zeros_like(matrix_df.to_numpy(), dtype=float),
            where=totals != 0,
        )
        pd.DataFrame(normalized, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            RESULTS_DIR / f"liar2_six_class_{model_name}_row_normalized_confusion.csv"
        )

    metrics_df.to_csv(RESULTS_DIR / "liar2_six_class_ablation_metrics.csv", index=False)
    per_class_df.to_csv(RESULTS_DIR / "liar2_six_class_per_class_metrics.csv", index=False)
    history_df.to_csv(RESULTS_DIR / "liar2_six_class_training_history.csv", index=False)
    pd.DataFrame(hybrid_diagnostics).to_csv(
        RESULTS_DIR / "liar2_six_class_hybrid_diagnostics.csv", index=False
    )
    predictions_df.to_csv(RESULTS_DIR / "liar2_six_class_test_predictions.csv", index=False)

    hybrid_matrix = confusion_tables["hybrid_three_layer"].to_numpy()
    row_totals = hybrid_matrix.sum(axis=1, keepdims=True)
    normalized_hybrid = np.divide(
        hybrid_matrix,
        row_totals,
        out=np.zeros_like(hybrid_matrix, dtype=float),
        where=row_totals != 0,
    )
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    for axis, values, title, percent in [
        (axes[0], hybrid_matrix, "Hybrid: six-class test counts", False),
        (axes[1], normalized_hybrid, "Hybrid: row-normalized recall", True),
    ]:
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1 if percent else None)
        axis.set_title(title)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_xticks(CLASS_IDS, CLASS_NAMES, rotation=35, ha="right")
        axis.set_yticks(CLASS_IDS, CLASS_NAMES)
        for row in CLASS_IDS:
            for column in CLASS_IDS:
                value = f"{values[row, column]:.2f}" if percent else str(int(values[row, column]))
                axis.text(column, row, value, ha="center", va="center", fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure_path = RESULTS_DIR / "liar2_six_class_hybrid_confusion_matrices.png"
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    best_model = metrics_df.loc[
        ~metrics_df["model"].str.startswith("majority_baseline_")
    ].iloc[0]
    hybrid_metrics = metrics_df.loc[
        metrics_df["model"].eq("hybrid_three_layer")
    ].iloc[0]
    hybrid_classes = per_class_df.loc[
        per_class_df["model"].eq("hybrid_three_layer")
    ][["class", "precision", "recall", "f1_score", "support"]].round(4)
    hybrid_diagnostics = pd.DataFrame(hybrid_diagnostics)
    hybrid_diagnostic = hybrid_diagnostics.loc[
        hybrid_diagnostics["model"].eq("hybrid_three_layer")
    ].iloc[0]
    no_graph_metrics = metrics_df.loc[
        metrics_df["model"].eq("two_view_no_graph_mlp")
    ].iloc[0]
    contribution = (
        "This experiment preserves the original six veracity labels and compares the "
        "three-layer gated text/metadata-relation model with text-only, metadata-only, "
        "two-view graph and no-graph variants on the same official splits. Per-view "
        "supervision, validation prediction coverage, gate weights, class-wise confusion, "
        "and per-class test probabilities make the hybrid's behavior inspectable. "
        "The single-seed comparison is descriptive and is not evidence of statistical "
        "significance or generalization."
    )
    if best_model["model"] != "hybrid_three_layer":
        contribution += (
            f" The best validation-selected model is {best_model['model']}; the hybrid "
            f"test macro-F1 is {hybrid_metrics['test_macro_f1']:.4f}, so these results do "
            "not support a claim that the hybrid is superior."
        )
    else:
        contribution += (
            f" The hybrid has the strongest validation macro-F1 in this run "
            f"({hybrid_metrics['best_validation_macro_f1']:.4f}); its test macro-F1 is "
            f"{hybrid_metrics['test_macro_f1']:.4f} versus "
            f"{no_graph_metrics['test_macro_f1']:.4f} for the no-graph MLP, while its "
            f"macro OVR AUC is {hybrid_metrics['test_macro_ovr_roc_auc']:.4f} versus "
            f"{no_graph_metrics['test_macro_ovr_roc_auc']:.4f}. The mean gate assigns "
            f"{hybrid_diagnostic['mean_metadata_gate']:.4f} to metadata and "
            f"{hybrid_diagnostic['mean_text_gate']:.4f} to text, so this is not balanced "
            "view fusion. Independent seeds and matched ablations are still required "
            "before attributing any difference to an individual component."
        )
    report = (
        "# LIAR2 six-class model analysis\n\n"
        "## Evaluation design\n\n"
        "This supplementary experiment retains the six original LIAR2 labels "
        "(pants-fire, false, barely-true, half-true, mostly-true, and true). "
        "All model variants use the official train/validation/test splits. Checkpoints "
        "are selected by validation macro-F1; the test split is reserved for final "
        "reporting. The majority baseline predicts the most frequent training label.\n\n"
        "## Class distribution by split\n\n"
        "```\n"
        f"{counts.to_string()}\n"
        "```\n\n"
        "## Model comparison\n\n"
        f"{markdown_table(metrics_df.round(4))}\n\n"
        "## Hybrid per-class test scores\n\n"
        f"{markdown_table(hybrid_classes)}\n\n"
        "## Contribution and interpretation\n\n"
        f"{contribution}\n\n"
        "The per-class hybrid scores and branch/gate diagnostics should be read alongside "
        "the aggregate metrics because performance is uneven across labels. The CSV "
        "exports include per-example six-class probabilities for multiclass "
        "one-vs-rest ROC-AUC and calibration analyses, plus per-epoch validation "
        "confusion cells, prediction counts, branch scores, and gate summaries. No "
        "test-set metric was used for checkpoint selection. Repeated seeds and "
        "component-matched ablations remain necessary for significance or causal claims.\n"
    )
    (RESULTS_DIR / "liar2_six_class_analysis.md").write_text(report, encoding="utf-8")

    archive_path = RESULTS_DIR / "liar2_six_class_metrics_and_results.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(RESULTS_DIR.iterdir()):
            if path.is_file() and path != archive_path:
                archive.write(path, arcname=path.name)

    print("\nSix-class model comparison:")
    print(metrics_df.round(4).to_string(index=False))
    print("\nHybrid per-class test scores:")
    print(hybrid_classes.to_string(index=False))
    print(f"\nSaved six-class analysis and artifacts to {RESULTS_DIR}")


if __name__ == "__main__":
    main()

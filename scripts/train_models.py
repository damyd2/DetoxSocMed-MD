from pathlib import Path
import gc
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.neighbors import NearestNeighbors

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GCNConv, SAGEConv, GATConv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "tables"

RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

# Load dataset
train = pd.read_csv(DATA / "train_clean.csv")
val = pd.read_csv(DATA / "validation_clean.csv")
test = pd.read_csv(DATA / "test_clean.csv")

text_col = next(
    c for c in ["statement", "claim", "text"]
    if c in train.columns
)

encoder = LabelEncoder()

y_train = encoder.fit_transform(train["label"])
y_val = encoder.transform(val["label"])
y_test = encoder.transform(test["label"])

K = len(encoder.classes_)

train_text = train[text_col].astype(str).tolist()
val_text = val[text_col].astype(str).tolist()
test_text = test[text_col].astype(str).tolist()

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(K),
    y=y_train
)

class_weights = torch.tensor(
    weights, dtype=torch.float32, device=DEVICE
)

results = []

# Evaluation function
def evaluate(name, predictions, probabilities):

    auc = roc_auc_score(
        y_test,
        probabilities,
        multi_class="ovr",
        average="macro",
        labels=np.arange(K)
    ) if K > 2 else roc_auc_score(
        y_test, probabilities[:, 1]
    )

    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro-F1": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "MCC": matthews_corrcoef(y_test, predictions),
        "ROC-AUC": auc
    }

    results.append(row)

    pd.DataFrame(results).to_csv(
        RESULTS / "model_comparison.csv",
        index=False
    )

    print("\nCompleted:", name)
    print(row)

# ==========================================
# MODEL 1: TF-IDF + SVM
# ==========================================

print("\nTraining TF-IDF + SVM")

vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(train_text)
X_test = vectorizer.transform(test_text)

svm = SVC(
    kernel="linear",
    probability=True,
    class_weight="balanced",
    random_state=SEED
)

svm.fit(X_train, y_train)

evaluate(
    "TF-IDF + SVM",
    svm.predict(X_test),
    svm.predict_proba(X_test)
)

# ==========================================
# MODELS 2 AND 3: TRANSFORMERS
# ==========================================

def train_transformer(name, checkpoint):

    print("\nTraining:", name)

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=K
    ).to(DEVICE)

    def make_loader(texts, labels, shuffle):

        tokens = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        dataset = TensorDataset(
            tokens["input_ids"],
            tokens["attention_mask"],
            torch.tensor(labels, dtype=torch.long)
        )

        return DataLoader(
            dataset,
            batch_size=16,
            shuffle=shuffle
        )

    train_loader = make_loader(
        train_text, y_train, True
    )

    val_loader = make_loader(
        val_text, y_val, False
    )

    test_loader = make_loader(
        test_text, y_test, False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2e-5
    )

    best_f1 = -1
    best_state = None

    for epoch in range(3):

        model.train()
        total_loss = 0

        for ids, masks, labels in train_loader:

            ids = ids.to(DEVICE)
            masks = masks.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(
                input_ids=ids,
                attention_mask=masks
            ).logits

            loss = F.cross_entropy(
                logits,
                labels,
                weight=class_weights
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()
        predictions = []

        with torch.no_grad():
            for ids, masks, _ in val_loader:
                logits = model(
                    input_ids=ids.to(DEVICE),
                    attention_mask=masks.to(DEVICE)
                ).logits

                predictions.extend(
                    logits.argmax(1).cpu().tolist()
                )

        score = f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            name,
            "Epoch:", epoch + 1,
            "Loss:", total_loss / len(train_loader),
            "Validation F1:", score
        )

    model.load_state_dict(best_state)
    model.eval()

    probabilities = []

    with torch.no_grad():
        for ids, masks, _ in test_loader:

            logits = model(
                input_ids=ids.to(DEVICE),
                attention_mask=masks.to(DEVICE)
            ).logits

            probabilities.append(
                torch.softmax(logits, dim=1).cpu().numpy()
            )

    probabilities = np.concatenate(probabilities)

    evaluate(
        name,
        probabilities.argmax(axis=1),
        probabilities
    )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


train_transformer(
    "DistilBERT",
    "distilbert-base-uncased"
)

train_transformer(
    "RoBERTa",
    "roberta-base"
)

# ==========================================
# SEMANTIC EMBEDDINGS
# ==========================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device=str(DEVICE)
)

def embed(texts):
    return embedding_model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True
    )

train_emb = embed(train_text)
val_emb = embed(val_text)
test_emb = embed(test_text)

# ==========================================
# GRAPH CONSTRUCTION
# ==========================================

neighbors = NearestNeighbors(
    n_neighbors=min(6, len(train_emb)),
    metric="cosine"
)

neighbors.fit(train_emb)

def make_graph(query=None):

    n = len(train_emb)

    _, indices = neighbors.kneighbors(train_emb)

    source = []
    target = []

    for i, row in enumerate(indices):
        for j in row:
            if i != j:
                source.append(int(j))
                target.append(i)

    features = train_emb

    if query is not None:

        _, indices = neighbors.kneighbors(query)

        for i, row in enumerate(indices):
            for j in row:
                source.append(int(j))
                target.append(n + i)

        features = np.vstack([train_emb, query])

    x = torch.tensor(
        features, dtype=torch.float32
    ).to(DEVICE)

    edges = torch.tensor(
        [source, target], dtype=torch.long
    ).to(DEVICE)

    return x, edges


x_train, edges_train = make_graph()
x_val, edges_val = make_graph(val_emb)
x_test, edges_test = make_graph(test_emb)

labels = torch.tensor(
    y_train, dtype=torch.long, device=DEVICE
)

# ==========================================
# MODELS 4, 5 AND 6: GRAPH NETWORKS
# ==========================================

class GraphModel(torch.nn.Module):

    def __init__(self, model_type, input_dim):

        super().__init__()

        if model_type == "GCN":
            self.layers = torch.nn.ModuleList([
                GCNConv(input_dim, 128),
                GCNConv(128, K)
            ])

        elif model_type == "GraphSAGE":
            self.layers = torch.nn.ModuleList([
                SAGEConv(input_dim, 128),
                SAGEConv(128, K)
            ])

        else:
            self.layers = torch.nn.ModuleList([
                GATConv(
                    input_dim, 64,
                    heads=4
                ),
                GATConv(
                    256, 64,
                    heads=4
                ),
                GATConv(
                    256, K,
                    heads=1,
                    concat=False
                )
            ])

    def forward(self, x, edges):

        for layer in self.layers[:-1]:

            x = layer(x, edges)
            x = F.relu(x)

            x = F.dropout(
                x, p=0.3,
                training=self.training
            )

        return self.layers[-1](x, edges)


def train_graph(name):

    print("\nTraining:", name)

    model = GraphModel(
        name, train_emb.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005,
        weight_decay=5e-4
    )

    best_f1 = -1
    best_state = None

    for epoch in range(100):

        model.train()
        optimizer.zero_grad()

        logits = model(x_train, edges_train)

        loss = F.cross_entropy(
            logits, labels,
            weight=class_weights
        )

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(
                x_val, edges_val
            )[len(train_emb):]

            predictions = (
                val_logits.argmax(1).cpu().numpy()
            )

        score = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if (epoch + 1) % 10 == 0:
            print(
                name,
                "Epoch:", epoch + 1,
                "Loss:", loss.item(),
                "Validation F1:", score
            )

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():

        logits = model(
            x_test, edges_test
        )[len(train_emb):]

        probabilities = torch.softmax(
            logits, dim=1
        ).cpu().numpy()

    evaluate(
        name,
        probabilities.argmax(axis=1),
        probabilities
    )


for name in ["GCN", "GraphSAGE", "Three-layer GAT"]:
    train_graph(name)

print("\nFINAL MODEL COMPARISON")

print(
    pd.DataFrame(results).to_string(index=False)
)

print("\nResults saved to:")
print(RESULTS / "model_comparison.csv")

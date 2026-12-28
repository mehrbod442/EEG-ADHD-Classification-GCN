
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


results_dir = Path("results")
graph_path = results_dir / "eeg_graphs.pt"

if not graph_path.exists():
    raise FileNotFoundError("eeg_graphs.pt not found. Run train_gnn.py first.")

graphs = torch.load(
    graph_path,
    map_location="cpu",
    weights_only=False
)

if len(graphs) == 0:
    raise ValueError("No graphs found.")

labels = np.array([graph.y.item() for graph in graphs])

if len(np.unique(labels)) != 2:
    raise ValueError("The dataset must contain two classes.")

if np.min(np.bincount(labels)) < 5:
    raise ValueError("Each class must contain at least 5 samples.")

if not all(graph.x.shape == (19, 19) for graph in graphs):
    raise ValueError("Invalid node feature dimensions.")

if not all(graph.edge_index.shape == (2, 342) for graph in graphs):
    raise ValueError("Invalid edge index dimensions.")


class EEG_GCN(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(19, 16)
        self.conv2 = GCNConv(16, 16)
        self.fc = Linear(16, 2)

    def forward(self, x, edge_index, edge_weight, batch):
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        return self.fc(x)


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

predictions = np.zeros(len(labels), dtype=int)
probabilities = np.zeros(len(labels), dtype=float)

for fold, (train_idx, test_idx) in enumerate(
    cv.split(np.zeros(len(labels)), labels), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    train_graphs = [graphs[i] for i in train_idx]
    test_graphs = [graphs[i] for i in test_idx]

    train_loader = DataLoader(
        train_graphs,
        batch_size=16,
        shuffle=True
    )

    test_loader = DataLoader(
        test_graphs,
        batch_size=16,
        shuffle=False
    )

    model = EEG_GCN()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005,
        weight_decay=0.001
    )

    for epoch in range(100):

        model.train()

        for batch in train_loader:

            optimizer.zero_grad()

            output = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )

            loss = F.cross_entropy(
                output,
                batch.y.view(-1)
            )

            loss.backward()
            optimizer.step()

    model.eval()

    fold_predictions = []
    fold_probabilities = []

    with torch.no_grad():

        for batch in test_loader:

            output = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )

            fold_probabilities.extend(
                torch.softmax(output, dim=1)[:, 1].cpu().numpy()
            )

            fold_predictions.extend(
                output.argmax(dim=1).cpu().numpy()
            )

    predictions[test_idx] = fold_predictions
    probabilities[test_idx] = fold_probabilities


print("\n========== GCN OUT-OF-FOLD RESULTS ==========")

print("Accuracy:", round(accuracy_score(labels, predictions), 4))

print("Precision:", round(
    precision_score(labels, predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(labels, predictions, zero_division=0), 4
))

print("F1-score:", round(
    f1_score(labels, predictions, zero_division=0), 4
))

print("ROC-AUC:", round(
    roc_auc_score(labels, probabilities), 4
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    labels,
    predictions,
    labels=[0, 1]
))

print("\nClassification Report:")

print(classification_report(
    labels,
    predictions,
    labels=[0, 1],
    target_names=["Control", "ADHD"],
    zero_division=0
))


np.save(results_dir / "gcn_shared_predictions.npy", predictions)
np.save(results_dir / "gcn_shared_probabilities.npy", probabilities)

print("\nGCN predictions and probabilities saved successfully.")

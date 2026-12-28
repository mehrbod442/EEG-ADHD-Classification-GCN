
import numpy as np
import pandas as pd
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
    confusion_matrix
)

graphs = torch.load(
    "results/eeg_graphs.pt",
    map_location="cpu",
    weights_only=False
)

labels = np.array([graph.y.item() for graph in graphs])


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

fold_results = []


for fold, (train_idx, test_idx) in enumerate(
    cv.split(np.zeros(len(labels)), labels), start=1
):

    print(f"\n========== Fold {fold} ==========")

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
    fold_true_labels = []

    with torch.no_grad():

        for batch in test_loader:

            output = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )

            probabilities = torch.softmax(output, dim=1)

            predictions = torch.argmax(probabilities, dim=1)

            fold_predictions.extend(
                predictions.cpu().numpy()
            )

            fold_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

            fold_true_labels.extend(
                batch.y.view(-1).cpu().numpy()
            )

    accuracy = accuracy_score(
        fold_true_labels, fold_predictions
    )

    precision = precision_score(
        fold_true_labels, fold_predictions,
        zero_division=0
    )

    recall = recall_score(
        fold_true_labels, fold_predictions,
        zero_division=0
    )

    f1 = f1_score(
        fold_true_labels, fold_predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        fold_true_labels, fold_probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        fold_true_labels,
        fold_predictions,
        labels=[0, 1]
    ).ravel()

    fold_results.append({
        "Fold": fold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")


df = pd.DataFrame(fold_results)

df.to_csv(
    "results/gcn_fold_metrics.csv",
    index=False
)

print("\n========== Fold Results ==========")
print(df.to_string(index=False))


print("\n========== Mean ± Std ==========")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

for metric in metrics:

    mean_value = df[metric].mean()
    std_value = df[metric].std()

    print(
        f"{metric}: "
        f"{mean_value:.4f} ± {std_value:.4f}"
    )

print("\nResults saved to results/gcn_fold_metrics.csv")

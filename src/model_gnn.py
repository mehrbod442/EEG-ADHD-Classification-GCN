
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.nn import Linear
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.loader import DataLoader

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

device = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)

graphs = torch.load(
    "results/eeg_graphs.pt",
    map_location=device,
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

predictions = np.zeros(len(graphs), dtype=int)
probabilities = np.zeros(len(graphs), dtype=float)

fold_results = []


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

    model = EEG_GCN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005,
        weight_decay=0.001
    )

    for epoch in range(1, 101):

        model.train()
        total_loss = 0

        for batch in train_loader:

            batch = batch.to(device)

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

            total_loss += loss.item()

        if epoch % 20 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {total_loss / len(train_loader):.4f}"
            )

    model.eval()

    fold_predictions = []
    fold_probabilities = []

    with torch.no_grad():

        for batch in test_loader:

            batch = batch.to(device)

            output = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )

            probs = torch.softmax(output, dim=1)[:, 1]

            fold_predictions.extend(
                output.argmax(dim=1).cpu().numpy()
            )

            fold_probabilities.extend(
                probs.cpu().numpy()
            )

    fold_predictions = np.array(fold_predictions)
    fold_probabilities = np.array(fold_probabilities)

    predictions[test_idx] = fold_predictions
    probabilities[test_idx] = fold_probabilities

    y_true = labels[test_idx]

    cm = confusion_matrix(
        y_true,
        fold_predictions,
        labels=[0, 1]
    )

    fold_metrics = {
        "Fold": fold,
        "Accuracy": accuracy_score(y_true, fold_predictions),
        "Precision": precision_score(
            y_true, fold_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, fold_predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, fold_predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, fold_probabilities),
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0],
        "TP": cm[1, 1]
    }

    fold_results.append(fold_metrics)

    print(f"\nFold {fold} Results:")
    print(f"Accuracy:  {fold_metrics['Accuracy']:.4f}")
    print(f"Precision: {fold_metrics['Precision']:.4f}")
    print(f"Recall:    {fold_metrics['Recall']:.4f}")
    print(f"F1-score:  {fold_metrics['F1']:.4f}")
    print(f"ROC-AUC:   {fold_metrics['ROC-AUC']:.4f}")


fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    "results/gcn_fold_metrics.csv",
    index=False
)


print("\n========== OVERALL GCN RESULTS ==========")

overall_metrics = {
    "Accuracy": accuracy_score(labels, predictions),
    "Precision": precision_score(
        labels, predictions, zero_division=0
    ),
    "Recall": recall_score(
        labels, predictions, zero_division=0
    ),
    "F1": f1_score(
        labels, predictions, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(labels, probabilities)
}

for metric, value in overall_metrics.items():
    print(f"{metric}: {value:.4f}")


print("\nConfusion Matrix:")
print(confusion_matrix(labels, predictions))

print("\nClassification Report:")
print(classification_report(
    labels,
    predictions,
    target_names=["Control", "ADHD"],
    zero_division=0
))


print("\n========== FOLD MEAN ± STD ==========")

for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
    mean_value = fold_df[metric].mean()
    std_value = fold_df[metric].std()

    print(f"{metric}: {mean_value:.4f} ± {std_value:.4f}")


np.save("results/gnn_predictions.npy", predictions)
np.save("results/gnn_probabilities.npy", probabilities)

print("\nAll GCN results saved successfully.")

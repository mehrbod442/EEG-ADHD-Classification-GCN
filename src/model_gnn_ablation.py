

import random
from pathlib import Path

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
    confusion_matrix
)


device = torch.device("cpu")

results_dir = Path("results")
ablation_dir = results_dir / "ablation"
ablation_dir.mkdir(parents=True, exist_ok=True)

graphs = torch.load(
    results_dir / "eeg_graphs.pt",
    map_location=device,
    weights_only=False
)

labels = np.array([graph.y.item() for graph in graphs])

if len(graphs) != len(labels) or len(graphs) == 0:
    raise ValueError("Invalid graph dataset.")

if not np.isin(labels, [0, 1]).all():
    raise ValueError("Labels must contain only 0 and 1.")


class EEG_GCN(torch.nn.Module):

    def __init__(self, input_channels):
        super().__init__()

        self.conv1 = GCNConv(input_channels, 16)
        self.conv2 = GCNConv(16, 16)

        self.fc = Linear(16, 2)

    def forward(self, x, edge_index, edge_weight, batch):

        x = self.conv1(
            x,
            edge_index,
            edge_weight=edge_weight
        )
        x = F.relu(x)

        x = self.conv2(
            x,
            edge_index,
            edge_weight=edge_weight
        )
        x = F.relu(x)

        x = global_mean_pool(x, batch)

        return self.fc(x)


experiments = {
    "Full Model": {
        "node_features": "wPLI",
        "edge_weights": True
    },
    "Node Features Only": {
        "node_features": "wPLI",
        "edge_weights": False
    },
    "Edge Weights Only": {
        "node_features": "identity",
        "edge_weights": True
    }
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_results = []


for experiment_name, config in experiments.items():

    print("\n")
    print("=" * 55)
    print("EXPERIMENT:", experiment_name)
    print("=" * 55)

    predictions = np.zeros(len(graphs), dtype=int)
    probabilities = np.zeros(len(graphs), dtype=float)

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(np.zeros(len(labels)), labels),
        start=1
    ):

        print(f"\n========== FOLD {fold} ==========")

        seed = 42 + fold

        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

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

        input_channels = 19

        model = EEG_GCN(input_channels).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.005,
            weight_decay=0.001
        )

        identity = torch.eye(19, dtype=torch.float32)

        for epoch in range(1, 101):

            model.train()
            total_loss = 0

            for batch in train_loader:

                batch = batch.to(device)

                if config["node_features"] == "identity":
                    batch.x = identity.repeat(
                        batch.num_graphs, 1
                    )

                if config["edge_weights"]:
                    edge_weight = batch.edge_attr
                else:
                    edge_weight = None

                optimizer.zero_grad()

                output = model(
                    batch.x,
                    batch.edge_index,
                    edge_weight,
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

                if config["node_features"] == "identity":
                    batch.x = identity.repeat(
                        batch.num_graphs, 1
                    )

                if config["edge_weights"]:
                    edge_weight = batch.edge_attr
                else:
                    edge_weight = None

                output = model(
                    batch.x,
                    batch.edge_index,
                    edge_weight,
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

        metrics = {
            "Experiment": experiment_name,
            "Fold": fold,
            "Accuracy": accuracy_score(
                y_true, fold_predictions
            ),
            "Precision": precision_score(
                y_true, fold_predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_true, fold_predictions, zero_division=0
            ),
            "F1": f1_score(
                y_true, fold_predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(
                y_true, fold_probabilities
            ),
            "TN": cm[0, 0],
            "FP": cm[0, 1],
            "FN": cm[1, 0],
            "TP": cm[1, 1]
        }

        fold_results.append(metrics)
        all_results.append(metrics)

        print(f"\n{experiment_name} - Fold {fold}")
        print(f"Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall:    {metrics['Recall']:.4f}")
        print(f"F1-score:  {metrics['F1']:.4f}")
        print(f"ROC-AUC:   {metrics['ROC-AUC']:.4f}")

    fold_df = pd.DataFrame(fold_results)

    fold_df.to_csv(
        ablation_dir / f"{experiment_name.lower().replace(' ', '_')}_folds.csv",
        index=False
    )

    overall_metrics = {
        "Experiment": experiment_name,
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

    print(f"\n========== {experiment_name} OOF RESULTS ==========")

    for metric, value in overall_metrics.items():
        if metric != "Experiment":
            print(f"{metric}: {value:.4f}")

    np.save(
        ablation_dir / f"{experiment_name.lower().replace(' ', '_')}_predictions.npy",
        predictions
    )

    np.save(
        ablation_dir / f"{experiment_name.lower().replace(' ', '_')}_probabilities.npy",
        probabilities
    )

    summary = {
        "Experiment": experiment_name,
        "OOF Accuracy": overall_metrics["Accuracy"],
        "OOF Precision": overall_metrics["Precision"],
        "OOF Recall": overall_metrics["Recall"],
        "OOF F1": overall_metrics["F1"],
        "OOF ROC-AUC": overall_metrics["ROC-AUC"]
    }

    for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
        summary[f"Mean {metric}"] = fold_df[metric].mean()
        summary[f"Std {metric}"] = fold_df[metric].std()

    if "summaries" not in locals():
        summaries = []

    summaries.append(summary)


summary_df = pd.DataFrame(summaries)

summary_df.to_csv(
    ablation_dir / "ablation_summary.csv",
    index=False
)

all_folds_df = pd.DataFrame(all_results)

all_folds_df.to_csv(
    ablation_dir / "all_fold_results.csv",
    index=False
)

print("\n")
print("=" * 55)
print("ABLATION STUDY COMPLETED")
print("=" * 55)

print(summary_df.to_string(index=False))

print("\nAll ablation results saved in:", ablation_dir)

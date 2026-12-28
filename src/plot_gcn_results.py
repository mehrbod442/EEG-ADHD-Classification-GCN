
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)


results_dir = Path("results")

required_files = [
    "y.npy",
    "gcn_shared_predictions.npy",
    "gcn_shared_probabilities.npy"
]

for filename in required_files:
    if not (results_dir / filename).exists():
        raise FileNotFoundError(
            f"{filename} not found in results folder."
        )

labels = np.load(results_dir / "y.npy")
predictions = np.load(results_dir / "gcn_shared_predictions.npy")
probabilities = np.load(results_dir / "gcn_shared_probabilities.npy")

if not (len(labels) == len(predictions) == len(probabilities)):
    raise ValueError("Labels and predictions have different lengths.")

if len(labels) == 0:
    raise ValueError("No samples found.")

if not np.isin(labels, [0, 1]).all():
    raise ValueError("Labels must contain only 0 and 1.")

if not np.isin(predictions, [0, 1]).all():
    raise ValueError("Predictions must contain only 0 and 1.")

if not np.isfinite(probabilities).all():
    raise ValueError("Invalid probability values.")

if np.any(probabilities < 0) or np.any(probabilities > 1):
    raise ValueError("Probabilities must be between 0 and 1.")

if len(np.unique(labels)) != 2:
    raise ValueError("Both classes are required to plot the ROC curve.")


matrix = confusion_matrix(
    labels,
    predictions,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Control", "ADHD"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("GCN Confusion Matrix")
plt.tight_layout()

plt.savefig(
    results_dir / "gcn_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


false_positive_rate, true_positive_rate, _ = roc_curve(
    labels,
    probabilities
)

roc_auc = roc_auc_score(labels, probabilities)

plt.figure(figsize=(7, 6))

plt.plot(
    false_positive_rate,
    true_positive_rate,
    label=f"GCN (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Chance"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("GCN ROC Curve")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    results_dir / "gcn_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("GCN confusion matrix and ROC curve saved in results.")

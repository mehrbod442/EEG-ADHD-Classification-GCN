from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve

results_dir = Path("results")
labels = np.load(results_dir / "y.npy")
predictions = np.load(results_dir / "gcn_shared_predictions.npy")
probabilities = np.load(results_dir / "gcn_shared_probabilities.npy")

matrix = confusion_matrix(labels, predictions, labels=[0, 1])
display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Control", "ADHD"]
)
display.plot(cmap="Blues", values_format="d")
plt.title("GCN Confusion Matrix")
plt.tight_layout()
plt.savefig(results_dir / "gcn_confusion_matrix.png", dpi=300)
plt.close()

false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
roc_auc = auc(false_positive_rate, true_positive_rate)

plt.figure(figsize=(7, 6))
plt.plot(
    false_positive_rate,
    true_positive_rate,
    label=f"GCN (AUC = {roc_auc:.4f})"
)
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("GCN ROC Curve")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(results_dir / "gcn_roc_curve.png", dpi=300)
plt.close()

print("GCN confusion matrix and ROC curve saved in results/.")

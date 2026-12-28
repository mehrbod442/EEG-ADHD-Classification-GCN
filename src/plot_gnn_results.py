
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


results_dir = Path("results")
input_file = results_dir / "gcn_fold_metrics.csv"
output_file = results_dir / "gcn_fold_performance.png"

if not input_file.exists():
    raise FileNotFoundError(
        "gcn_fold_metrics.csv not found in results folder."
    )

df = pd.read_csv(input_file)

required_columns = [
    "Fold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

if df.empty:
    raise ValueError("No fold results found.")

df = df.sort_values("Fold")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

plt.figure(figsize=(10, 6))

for metric in metrics:
    plt.plot(
        df["Fold"],
        df[metric],
        marker="o",
        label=metric
    )

plt.xlabel("Fold")
plt.ylabel("Score")
plt.title("GCN Performance Across 5 Folds")
plt.xticks(df["Fold"])
plt.ylim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("GCN fold performance plot saved successfully.")


from pathlib import Path

import numpy as np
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

if not np.isfinite(df["Fold"]).all():
    raise ValueError("Invalid fold values.")

if df["Fold"].tolist() != [1, 2, 3, 4, 5]:
    raise ValueError("Expected exactly 5 folds.")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

for metric in metrics:

    df[metric] = pd.to_numeric(
        df[metric],
        errors="coerce"
    )

    if not np.isfinite(df[metric]).all():
        raise ValueError(f"Invalid values in {metric}.")

    if not df[metric].between(0, 1).all():
        raise ValueError(f"{metric} values must be between 0 and 1.")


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


import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/gcn_fold_metrics.csv")

metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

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
plt.xticks([1, 2, 3, 4, 5])
plt.ylim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("results/gcn_fold_performance.png", dpi=300)
plt.show()

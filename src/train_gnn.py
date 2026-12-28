
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data


results_dir = Path("results")

x_path = results_dir / "X.npy"
y_path = results_dir / "y.npy"

if not x_path.exists() or not y_path.exists():
    raise FileNotFoundError("X.npy or y.npy not found in results folder.")

X = np.load(x_path)
y = np.load(y_path)

if X.ndim != 3 or X.shape[1:] != (19, 19):
    raise ValueError("X must have shape (samples, 19, 19).")

if y.ndim != 1 or len(X) != len(y):
    raise ValueError("Invalid labels shape or sample count.")

if len(X) == 0:
    raise ValueError("No samples found.")

if not np.isin(y, [0, 1]).all():
    raise ValueError("Labels must contain only 0 and 1.")

graphs = []

row, col = np.triu_indices(19, k=1)

for i in range(len(X)):

    adjacency = X[i]

    if not np.isfinite(adjacency).all():
        raise ValueError(f"Invalid values in sample {i}.")

    if not np.allclose(adjacency, adjacency.T):
        raise ValueError(f"Matrix is not symmetric in sample {i}.")

    weights = adjacency[row, col]

    edge_index = np.concatenate([
        np.stack([row, col]),
        np.stack([col, row])
    ], axis=1)

    edge_weights = np.concatenate([weights, weights])

    node_features = adjacency.copy()

    graph = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_attr=torch.tensor(edge_weights, dtype=torch.float32),
        y=torch.tensor([y[i]], dtype=torch.long)
    )

    graphs.append(graph)


print("Graph construction completed")
print("Number of graphs:", len(graphs))
print("Nodes in first graph:", graphs[0].num_nodes)
print("Edges in first graph:", graphs[0].num_edges)
print("Node feature shape:", graphs[0].x.shape)
print("Edge weight shape:", graphs[0].edge_attr.shape)
print("First graph label:", graphs[0].y.item())

results_dir.mkdir(exist_ok=True)
torch.save(graphs, results_dir / "eeg_graphs.pt")

print("\nGraphs saved successfully.")

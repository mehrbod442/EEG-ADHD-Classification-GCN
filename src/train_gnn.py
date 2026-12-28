
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data

X = np.load("results/X.npy")
y = np.load("results/y.npy")

graphs = []

for i in range(len(X)):

    adjacency = X[i]

    row, col = np.triu_indices(19, k=1)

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
print("----------------------------")
print("Number of graphs:", len(graphs))
print("Nodes in first graph:", graphs[0].num_nodes)
print("Edges in first graph:", graphs[0].num_edges)
print("Node feature shape:", graphs[0].x.shape)
print("Edge weight shape:", graphs[0].edge_attr.shape)
print("First graph label:", graphs[0].y.item())

Path("results").mkdir(exist_ok=True)
torch.save(graphs, "results/eeg_graphs.pt")

print("\nGraphs saved successfully.")

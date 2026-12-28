
from pathlib import Path

import numpy as np
import scipy.io as sio


data_dir = Path("data")
results_dir = Path("results")

X = []
y = []

groups = {
    "ADHD": 1,
    "Control": 0
}

for group_name, label in groups.items():

    folder = data_dir / group_name

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(folder.rglob("*.mat"))

    print(f"{group_name}: {len(files)} files")

    if len(files) == 0:
        raise ValueError(f"No MAT files found in {folder}")

    for file in files:

        try:
            data = sio.loadmat(file)
        except Exception as error:
            raise ValueError(f"Could not read {file.name}: {error}")

        keys = [
            key for key in data
            if key.startswith("wPLI_Wide")
        ]

        if len(keys) != 1:
            raise ValueError(f"Invalid variable in {file.name}")

        matrix = data[keys[0]]

        if matrix.shape != (19, 19):
            raise ValueError(f"Invalid matrix shape in {file.name}")

        if not np.issubdtype(matrix.dtype, np.number):
            raise ValueError(f"Non-numeric matrix in {file.name}")

        matrix = matrix.astype(np.float32)

        mask = ~np.eye(19, dtype=bool)

        if not np.isfinite(matrix[mask]).all():
            raise ValueError(f"Invalid off-diagonal values in {file.name}")

        if not np.allclose(matrix, matrix.T, equal_nan=True):
            raise ValueError(f"Matrix is not symmetric in {file.name}")

        if np.any(matrix[mask] < 0) or np.any(matrix[mask] > 1):
            raise ValueError(f"wPLI values outside [0, 1] in {file.name}")

        if not np.isnan(np.diag(matrix)).all():
            raise ValueError(f"Diagonal is not all NaN in {file.name}")

        np.fill_diagonal(matrix, 0)

        X.append(matrix)
        y.append(label)


if len(X) == 0:
    raise ValueError("No valid samples found.")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

if len(X) != len(y):
    raise ValueError("X and y have different numbers of samples.")

results_dir.mkdir(exist_ok=True)

np.save(results_dir / "X.npy", X)
np.save(results_dir / "y.npy", y)

print("\nDataset preparation completed")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("X data type:", X.dtype)
print("y data type:", y.dtype)
print("ADHD samples:", np.sum(y == 1))
print("Control samples:", np.sum(y == 0))
print("NaN values:", np.isnan(X).sum())
print("\nDataset saved successfully.")

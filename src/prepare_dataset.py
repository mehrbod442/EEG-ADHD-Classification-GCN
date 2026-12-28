
from pathlib import Path

import numpy as np
import scipy.io as sio


data_dir = Path("data")

X = []
y = []

groups = {
    "ADHD": 1,
    "Control": 0
}

for group_name, label in groups.items():

    folder = data_dir / group_name
    files = sorted(folder.rglob("*.mat"))

    print(f"{group_name}: {len(files)} files")

    for file in files:

        data = sio.loadmat(file)

        keys = [
            key for key in data
            if key.startswith("wPLI_Wide")
        ]

        if len(keys) != 1:
            raise ValueError(f"Invalid variable in {file.name}")

        matrix = data[keys[0]].astype(np.float32)

        if matrix.shape != (19, 19):
            raise ValueError(f"Invalid matrix shape in {file.name}")

        np.fill_diagonal(matrix, 0)

        X.append(matrix)
        y.append(label)


X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)


print("\nDataset preparation completed")
print("------------------------------")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("X data type:", X.dtype)
print("y data type:", y.dtype)

print("ADHD samples:", np.sum(y == 1))
print("Control samples:", np.sum(y == 0))

print("NaN values:", np.isnan(X).sum())


Path("results").mkdir(exist_ok=True)

np.save("results/X.npy", X)
np.save("results/y.npy", y)

print("\nDataset saved successfully.")

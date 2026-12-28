
from pathlib import Path

import numpy as np
import scipy.io as sio


data_dir = Path("data")

groups = {
    "ADHD": data_dir / "ADHD",
    "Control": data_dir / "Control"
}

all_values = []
problems = []
checked_files = 0
total_files = 0

for group_name, folder in groups.items():

    if not folder.exists():
        problems.append((group_name, "Folder does not exist"))
        print(f"\n{group_name}: Folder not found")
        continue

    files = sorted(folder.rglob("*.mat"))
    total_files += len(files)

    print(f"\nChecking {group_name}: {len(files)} files")

    for file in files:

        try:
            data = sio.loadmat(file)
        except Exception as error:
            problems.append((file.name, f"Could not read file: {error}"))
            continue

        keys = [
            key for key in data
            if key.startswith("wPLI_Wide")
        ]

        if len(keys) != 1:
            problems.append((file.name, "Variable problem"))
            continue

        matrix = data[keys[0]]

        if matrix.shape != (19, 19):
            problems.append((file.name, "Wrong matrix shape"))
            continue

        if not np.issubdtype(matrix.dtype, np.number):
            problems.append((file.name, "Matrix is not numeric"))
            continue

        mask = ~np.eye(19, dtype=bool)
        diagonal = np.diag(matrix)

        if not np.isnan(diagonal).all():
            problems.append((file.name, "Diagonal is not all NaN"))
            continue

        if not np.isfinite(matrix[mask]).all():
            problems.append((file.name, "Invalid off-diagonal values"))
            continue

        if not np.allclose(matrix, matrix.T, equal_nan=True):
            problems.append((file.name, "Matrix is not symmetric"))
            continue

        if np.any(matrix[mask] < 0) or np.any(matrix[mask] > 1):
            problems.append((file.name, "wPLI values are outside [0, 1]"))
            continue

        checked_files += 1
        all_values.extend(matrix[mask].tolist())


print("\n========== FINAL REPORT ==========")

print("Total files found:", total_files)
print("Valid files:", checked_files)
print("Problems found:", len(problems))

if problems:
    for filename, reason in problems:
        print(filename, ":", reason)

if all_values:
    print("Minimum wPLI:", np.min(all_values))
    print("Maximum wPLI:", np.max(all_values))
else:
    print("No valid wPLI values found.")

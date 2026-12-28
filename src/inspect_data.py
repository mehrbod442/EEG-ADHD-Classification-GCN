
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

        relative_path = file.relative_to(data_dir)

        try:
            data = sio.loadmat(file)
        except Exception as error:
            problems.append((relative_path, f"Could not read file: {error}"))
            continue

        keys = [
            key for key in data
            if key.startswith("wPLI_Wide")
        ]

        if len(keys) != 1:
            problems.append((relative_path, "Variable problem"))
            continue

        matrix = data[keys[0]]

        if matrix.shape != (19, 19):
            problems.append((relative_path, "Wrong matrix shape"))
            continue

        if not np.issubdtype(matrix.dtype, np.number):
            problems.append((relative_path, "Matrix is not numeric"))
            continue

        if not np.isrealobj(matrix):
            problems.append((relative_path, "Matrix contains complex values"))
            continue

        mask = ~np.eye(19, dtype=bool)
        diagonal = np.diag(matrix)

        if not np.isnan(diagonal).all():
            problems.append((relative_path, "Diagonal is not all NaN"))
            continue

        if not np.isfinite(matrix[mask]).all():
            problems.append((relative_path, "Invalid off-diagonal values"))
            continue

        if not np.allclose(matrix, matrix.T, equal_nan=True):
            problems.append((relative_path, "Matrix is not symmetric"))
            continue

        if np.any(matrix[mask] < 0) or np.any(matrix[mask] > 1):
            problems.append((relative_path, "wPLI values are outside [0, 1]"))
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

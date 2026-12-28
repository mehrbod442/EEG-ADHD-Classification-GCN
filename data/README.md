**Dataset**

This public repository does not include participant-level EEG recordings, individual wPLI connectivity matrices, or other subject-specific data files.

**Original Data Source**

The dataset is attributed to:

- Ali Motie Nasrabadi
- Armin Allahverdy
- Mehdi Samavati
- Mohammad Reza Mohammadi

**Dataset Title:** EEG data for ADHD / Control children

**Original Source:** IEEE DataPort

**DOI:** [10.21227/RZFH-ZN36](https://doi.org/10.21227/RZFH-ZN36)

Please obtain the dataset from its original source and follow the applicable access, licensing, and usage conditions.

**Expected Directory Structure**

After obtaining the permitted `.mat` files, organize them as follows:

```text
data/
├── ADHD/
│   ├── subject_1.mat
│   ├── subject_2.mat
│   └── ...
│
└── Control/
    ├── subject_1.mat
    ├── subject_2.mat
    └── ...
```

The filenames above are illustrative.

**File Requirements**

Each `.mat` file is expected to contain:

- One 19 × 19 wPLI connectivity matrix.
- A MATLAB variable whose name begins with `wPLI_Wide`.
- A matrix representing one participant.

The data inspection and preparation scripts search for the expected variable name and validate the matrix dimensions, numerical values, symmetry, and diagonal entries.

**Data Privacy and Repository Policy**

This repository is public. To protect participant privacy and respect the original dataset's access and usage conditions, participant-level data must not be uploaded or committed to this repository.

In particular, do not commit:

- Individual `.mat` files.
- Subject-level EEG recordings.
- Intermediate subject-level arrays, such as `X.npy` and `y.npy`.
- Serialized graph objects containing participant-level information, such as `eeg_graphs.pt`.
- Other files containing identifiable or subject-specific information.

Only source code, documentation, and appropriate non-identifying aggregate evaluation results should be included in this public repository.

**Reproducibility**

Users who have legitimate access to the original dataset can reproduce the data preparation and graph construction steps by following the instructions in the main project README.

The original dataset is not redistributed as part of this repository.

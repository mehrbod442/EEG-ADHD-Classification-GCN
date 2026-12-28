
# Dataset

This public repository does not include participant-level EEG recordings, wPLI matrices, or other subject-specific data files.

## Original Data Source

The dataset is attributed to:

- Ali Motie Nasrabadi
- Armin Allahverdy
- Mehdi Samavati
- Mohammad Reza Mohammadi

**EEG data for ADHD / Control children**

IEEE DataPort DOI: [10.21227/RZFH-ZN36](https://doi.org/10.21227/RZFH-ZN36)

Please obtain the dataset from its original source and follow its access and usage conditions.

## Expected Directory Structure

After obtaining the permitted `.mat` files, organize them as follows:

    data/
    ├── ADHD/
    │   ├── subject_1.mat
    │   ├── subject_2.mat
    │   └── ...
    └── Control/
        ├── subject_1.mat
        ├── subject_2.mat
        └── ...

The filenames above are illustrative.

## File Requirements

Each `.mat` file is expected to contain:

- One 19 × 19 wPLI connectivity matrix.
- A MATLAB variable whose name begins with `wPLI_Wide`.
- A matrix representing one participant.

The preprocessing script searches for the expected variable name and validates the matrix dimensions.

## Data Privacy and Repository Policy

Do not upload or commit participant-level data files to this public repository.

In particular, do not commit:

- Individual `.mat` files.
- Subject-level EEG recordings.
- Intermediate subject-level arrays.
- Serialized graph objects containing participant-level information.

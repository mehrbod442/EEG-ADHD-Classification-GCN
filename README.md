# EEG-Based ADHD Classification Using Graph Convolutional Networks (GCN)

A graph-based deep-learning project for classifying ADHD and Control participants using EEG functional-connectivity matrices calculated with the weighted Phase Lag Index (wPLI).

## Overview

Each participant is represented by a 19 × 19 wPLI connectivity matrix. The matrix is converted into a graph and passed to a Graph Convolutional Network (GCN).

- Participants in the supplied cohort: 61 ADHD and 60 Control (121 total).
- Nodes per graph: 19 EEG electrodes.
- Unique undirected connections: 171.
- Directed edge entries in the PyTorch Geometric graph: 342.
- Connectivity measure: standard wPLI (not debiased wPLI).
- Frequency range reported for the supplied matrices: 1–45 Hz.

The repository contains the source code and aggregate evaluation outputs. **Participant-level data files, prepared subject-level arrays, graph objects, and individual predictions are intentionally not included.** Obtain the dataset from its original source and follow its terms before using it.

## Dataset and provenance

The dataset is attributed to Ali Motie Nasrabadi, Armin Allahverdy, Mehdi Samavati, and Mohammad Reza Mohammadi:

**EEG data for ADHD / Control children**, IEEE DataPort.  
DOI: [10.21227/RZFH-ZN36](https://doi.org/10.21227/rzfh-zn36)

The data provider who supplied the wPLI matrices to this project confirmed:
- 61 ADHD and 60 Control participants.
- The supplied matrices use standard wPLI, not debiased wPLI.
- The frequency range is 1–45 Hz.
- The matrices were not normalized before they were supplied.
- NaN values occur naturally on the main diagonal; this project replaces the diagonal with zero during dataset preparation.
- Group membership is determined by the source file's ADHD or Control folder.

Associated reports on this 121-participant cohort describe EEG acquisition at 128 Hz with 19 electrodes. This is cohort-level acquisition metadata, not a value inferable from the wPLI matrices. Confirm the acquisition details and exact electrode labels against the original dataset documentation before relying on them.

The original wPLI calculation script and the complete raw-EEG preprocessing details were not available when this repository was prepared. The repository therefore documents the supplied connectivity matrices and the downstream GCN pipeline, not the full raw-EEG processing pipeline.

### Expected local data layout

After obtaining the permitted dataset files, place the `.mat` files in the following folders. Do not commit participant-level data to this public repository.

```text
data/
├── ADHD/
│   └── *.mat
└── Control/
    └── *.mat
```

Each `.mat` file is expected to contain one 19 × 19 variable whose name starts with `wPLI_Wide`.

## Method

### Data preparation

`src/inspect_data.py` checks the MATLAB files for:
- the expected `wPLI_Wide` variable,
- 19 × 19 matrix dimensions,
- matrix symmetry,
- NaN values on the diagonal,
- finite off-diagonal values.

`src/prepare_dataset.py`:
- loads the matrices from the ADHD and Control folders,
- assigns ADHD = 1 and Control = 0 based on the folder,
- converts matrices to `float32`,
- replaces the diagonal NaNs with zero,
- saves `X.npy` and `y.npy` under `results/`.

### Graph construction

`src/train_gnn.py` creates one graph per participant:
- 19 nodes per graph,
- node features are the rows of the 19 × 19 connectivity matrix (19 features per node),
- edge weights are the wPLI values,
- each undirected connection is represented in both directions, giving 342 edge entries.

The generated graph collection is saved locally as `results/eeg_graphs.pt`.

### GCN architecture and evaluation

The model uses:
1. `GCNConv(19, 16)` + ReLU
2. `GCNConv(16, 16)` + ReLU
3. Global mean pooling
4. A linear layer with two output classes

Training configuration:
- Optimizer: Adam
- Learning rate: 0.005
- Weight decay: 0.001
- Batch size: 16
- Epochs: 100 per fold
- Evaluation: stratified 5-fold cross-validation
- Split seed: 42

The reported predictions are out-of-fold predictions: each participant is evaluated in a fold in which that participant was not used for training.

## Results

The saved out-of-fold results from the reported run are:

| Metric | GCN |
|---|---:|
| Accuracy | 0.6364 |
| Precision | 0.6104 |
| Recall | 0.7705 |
| F1-score | 0.6812 |
| ROC-AUC | 0.6751 |

The confusion matrix for the combined out-of-fold predictions is:

```text
                 Predicted Control   Predicted ADHD
True Control             30                 30
True ADHD                14                 47
```

Aggregate plots and fold-level metrics are available in `results/`.

These results are experimental results on a small dataset. They should not be interpreted as clinical diagnostic performance. Independent external validation is required before any clinical claims.

## Installation

The project was developed with Python 3.13, PyTorch 2.12.0 (CPU), and PyTorch Geometric 2.8.1.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install a compatible CPU version of PyTorch by following the official selector:
[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

If PyTorch Geometric installation requires a version-specific wheel, follow:
[https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)

## Reproducing the workflow

Run commands from the repository root after placing the permitted `.mat` files in `data/`:

```bash
python src/inspect_data.py
python src/prepare_dataset.py
python src/train_gnn.py
python src/model_gnn.py
python src/model_gnn_fold_metrics.py
python src/plot_gnn_results.py
python src/plot_gcn_results.py
```

The scripts create intermediate participant-level files locally under `results/`. Those files are excluded from version control by `.gitignore`.

## Repository structure

```text
EEG-ADHD-Classification-GCN/
├── data/
│   └── README.md
├── results/
│   ├── gcn_confusion_matrix.png
│   ├── gcn_fold_metrics.csv
│   ├── gcn_fold_performance.png
│   └── gcn_roc_curve.png
├── src/
│   ├── inspect_data.py
│   ├── prepare_dataset.py
│   ├── train_gnn.py
│   ├── model_gnn.py
│   ├── model_gnn_fold_metrics.py
│   ├── plot_gnn_results.py
│   └── plot_gcn_results.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Limitations and notes

- The supplied input files are wPLI connectivity matrices, not continuous raw EEG recordings.
- The original wPLI calculation script and its scientific reference were not included in the materials available for this implementation.
- Exact electrode labels and detailed raw-EEG preprocessing steps remain to be confirmed from the original documentation.
- No independent external test set was available.
- wPLI is a measure of functional connectivity; it should not be interpreted as causal connectivity.
- The repository does not redistribute participant-level dataset files. Users should obtain the data from the original source and check its applicable terms.

## Acknowledgment

The dataset is attributed to Ali Motie Nasrabadi, Armin Allahverdy, Mehdi Samavati, and Mohammad Reza Mohammadi. Please cite the original dataset record:

*EEG data for ADHD / Control children*. IEEE DataPort.  
[https://doi.org/10.21227/RZFH-ZN36](https://doi.org/10.21227/RZFH-ZN36)

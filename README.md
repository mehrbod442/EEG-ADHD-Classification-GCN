# EEG-Based ADHD Classification Using Graph Convolutional Networks (GCN)

A graph-based deep-learning project for classifying ADHD and Control participants using EEG functional connectivity matrices calculated with the weighted Phase Lag Index (wPLI).

This project investigates the use of Graph Convolutional Networks (GCNs) for distinguishing ADHD participants from healthy controls based on EEG connectivity information.

## Project Overview

The main objective of this project is to develop a graph-based classification pipeline using wPLI connectivity matrices.

Each participant is represented as a graph:

- Nodes represent EEG channels.
- Edges represent functional connectivity between EEG channels.
- Edge weights represent wPLI values.
- Node features are derived from the corresponding rows of the connectivity matrix.

### Dataset Summary

| Property | Value |
|---|---|
| Total participants | 121 |
| ADHD participants | 61 |
| Control participants | 60 |
| EEG channels | 19 |
| Connectivity measure | wPLI |
| Frequency range | 1–45 Hz |
| Undirected connections | 171 |
| Directed edge entries | 342 |

## Dataset

The dataset contains EEG connectivity matrices for ADHD and Control participants.

The original dataset is attributed to:

- Ali Motie Nasrabadi
- Armin Allahverdy
- Mehdi Samavati
- Mohammad Reza Mohammadi

Dataset title: EEG data for ADHD / Control children

Original source: IEEE DataPort

DOI: [10.21227/RZFH-ZN36](https://doi.org/10.21227/RZFH-ZN36)

The public repository does not include participant-level EEG recordings or individual connectivity matrices. Please obtain the data from the original source and follow its access and usage conditions.

## Data Representation

Each participant is represented by a 19 × 19 wPLI connectivity matrix.

The matrices are symmetric, and their diagonal values are set to zero during dataset preparation.

The resulting dataset contains:

- X: Connectivity matrices with shape (121, 19, 19).
- y: Class labels with shape (121,).

Class labels:

- ADHD = 1
- Control = 0

The reported wPLI values range approximately from 0.0810 to 0.5676.

The connectivity matrices represent functional connectivity rather than causal relationships between brain regions.

## Graph Construction

Each connectivity matrix is converted into a graph using PyTorch Geometric.

Graph properties:

- 19 nodes per graph.
- 171 unique undirected connections.
- 342 directed edge entries.
- 19 node features per node.
- wPLI values are used as edge weights.

The node feature matrix is derived from the original connectivity matrix. Therefore, connectivity information is represented in both node features and edge weights.

## GCN Architecture

The classification model consists of two graph convolutional layers followed by global mean pooling and a fully connected classification layer.

Architecture:

1. First GCN layer: 19 → 16
2. ReLU activation
3. Second GCN layer: 16 → 16
4. ReLU activation
5. Global Mean Pooling
6. Fully connected layer: 16 → 2

The model uses edge weights during graph convolution.

## Training Configuration

| Parameter | Value |
|---|---|
| Model | Graph Convolutional Network |
| Optimizer | Adam |
| Learning rate | 0.005 |
| Weight decay | 0.001 |
| Batch size | 16 |
| Epochs | 100 |
| Cross-validation | 5-Fold Stratified |
| Random state | 42 |
| Device | CPU |

A 5-fold Stratified Cross-Validation strategy is used to evaluate the model.

Each fold uses a newly initialized model. Predictions from the held-out folds are combined to obtain out-of-fold (OOF) predictions for all participants.

## Model Evaluation

The model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

### Combined Out-of-Fold Results

The predictions from all five held-out folds are combined to calculate the overall out-of-fold (OOF) performance across all 121 participants.

| Metric | Score |
|---|---:|
| Accuracy | 0.6364 |
| Precision | 0.6104 |
| Recall | 0.7705 |
| F1-score | 0.6812 |
| ROC-AUC | 0.6751 |

### Confusion Matrix

| | Predicted Control | Predicted ADHD |
|---|---:|---:|
| Actual Control | 30 | 30 |
| Actual ADHD | 14 | 47 |

### Fold-Level Results

The following table reports the mean and standard deviation of the evaluation metrics across the five individual folds.

| Metric | Mean ± Std |
|---|---:|
| Accuracy | 0.6357 ± 0.0929 |
| Precision | 0.6250 ± 0.0954 |
| Recall | 0.7705 ± 0.1600 |
| F1-score | 0.6789 ± 0.0728 |
| ROC-AUC | 0.7268 ± 0.1120 |

The OOF metrics and fold-level averages are calculated using different aggregation methods and should be interpreted separately.

These results are experimental and should be interpreted in the context of the dataset size and evaluation strategy.

## Project Structure

```text
EEG-ADHD-Classification-GCN/
│
├── data/
│   └── README.md
│
├── results/
│
├── src/
│   ├── inspect_data.py
│   ├── prepare_dataset.py
│   ├── train_gnn.py
│   ├── model_gnn.py
│   ├── model_gnn_fold_metrics.py
│   ├── plot_gnn_results.py
│   └── plot_gcn_results.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

The project uses Python and the following main libraries:

- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- PyTorch Geometric

Install the required packages:

```bash
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installation commands may depend on the operating system and the installed Python and PyTorch versions. Please follow the official installation instructions when necessary.

## Reproducing the Results

After obtaining the dataset from its original source, organize the files as follows:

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

Run the scripts from the project root directory in the following order:

1. Inspect the dataset:

   ```bash
   python src/inspect_data.py
   ```

2. Prepare the dataset:

   ```bash
   python src/prepare_dataset.py
   ```

3. Construct graph representations:

   ```bash
   python src/train_gnn.py
   ```

4. Train and evaluate the GCN model using 5-fold stratified cross-validation:

   ```bash
   python src/model_gnn.py
   ```

   This script generates the overall out-of-fold predictions and fold-level evaluation metrics in a single training run.

5. Generate all GCN evaluation plots, including fold-level performance, confusion matrix, and ROC curve:

   ```bash
   python src/plot_gnn_results.py
   ```

Generated datasets, graph objects, evaluation results, and figures are saved in the results directory.

### Optional Scripts

The repository also includes two additional scripts for supplementary analysis:

- `model_gnn_fold_metrics.py`: An alternative script for independently calculating fold-level evaluation metrics. It performs a separate model evaluation run and may produce different results because model training is repeated. It is not required for reproducing the reported final results.
- `plot_gcn_results.py`: An additional plotting script retained for supplementary visualization purposes. The main visualization workflow uses `plot_gnn_results.py`.

For consistency, use the results generated by `model_gnn.py` and the corresponding visualizations generated by `plot_gnn_results.py` when referring to the reported evaluation metrics.

## Limitations

This project has several limitations:

- The dataset contains a relatively small number of participants.
- Evaluation is based on 5-fold cross-validation; no independent external test set is used.
- A separate validation set is not used for model selection or hyperparameter tuning.
- The number of training epochs is fixed at 100 for every fold and is not selected through validation-based early stopping.
- The model results should not be interpreted as evidence of clinical diagnostic performance.
- wPLI measures functional connectivity and does not establish causal relationships.
- Connectivity information is represented in both node features and edge weights, which may influence how the GCN processes the input data.
- The original raw EEG preprocessing and wPLI calculation pipeline was not available as part of this project.
- Detailed electrode labels and some acquisition metadata require confirmation from the original dataset documentation.

The sampling frequency of 128 Hz is reported as cohort-level metadata and is not inferred from the wPLI matrices themselves.

## Future Work

Potential directions for further development include:

- Comparing different GNN architectures.
- Investigating alternative node feature representations.
- Evaluating different functional connectivity measures.
- Applying feature selection and dimensionality reduction.
- Performing hyperparameter optimization.
- Exploring explainable AI methods for graph-based EEG analysis.
- Evaluating the models on independent datasets.
- Investigating alternative graph representations to assess the effect of using connectivity information in both node features and edge weights.

## Acknowledgment

The original EEG dataset is credited to Ali Motie Nasrabadi, Armin Allahverdy, Mehdi Samavati, and Mohammad Reza Mohammadi.

Dataset: [EEG data for ADHD / Control children](https://doi.org/10.21227/RZFH-ZN36)

## Disclaimer

This project is intended for research and educational purposes only. It is not a clinically validated diagnostic system and should not be used for medical decision-making.

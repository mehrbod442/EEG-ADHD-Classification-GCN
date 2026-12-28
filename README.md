# EEG-Based ADHD Classification Using Graph Convolutional Networks (GCN)

A graph-based deep learning project for classifying children with ADHD and healthy controls using EEG functional connectivity matrices calculated with the weighted Phase Lag Index (wPLI).

This project investigates the application of Graph Convolutional Networks (GCNs) to EEG-based ADHD classification by representing each participant's functional connectivity matrix as a weighted graph.

---

## Project Overview

The main objective is to develop and evaluate a graph-based classification pipeline using EEG connectivity information.

Each participant is represented as an individual graph:

- Nodes represent EEG channels.
- Edges represent functional connectivity between EEG channels.
- Edge weights represent wPLI values.
- Node features are derived from the rows of the corresponding connectivity matrix.

The graph representation is processed by a two-layer GCN to classify each participant as ADHD or Control.

### Dataset Summary

| Property | Value |
|---|---|
| Total participants | 121 |
| ADHD participants | 61 |
| Control participants | 60 |
| Age range | 7–12 years |
| EEG channels | 19 |
| Sampling frequency | 128 Hz |
| Connectivity measure | wPLI |
| Frequency range used in this project | 1–45 Hz |
| Undirected connections per graph | 171 |
| Directed edge entries per graph | 342 |

The frequency range above describes the connectivity matrices used in this project. The original detailed wPLI computation procedure has not been independently verified.

---

## Dataset

The original dataset is attributed to:

- Ali Motie Nasrabadi
- Armin Allahverdy
- Mehdi Samavati
- Mohammad Reza Mohammadi

**Dataset title:** EEG data for ADHD / Control children

**Original source:** IEEE DataPort

**DOI:** [10.21227/RZFH-ZN36](https://doi.org/10.21227/RZFH-ZN36)

According to the dataset description, the ADHD group consists of children diagnosed by an experienced psychiatrist according to DSM-IV criteria. The description also reports that ADHD participants had taken Ritalin for up to six months.

The EEG recordings were acquired using the international 10–20 electrode placement system with 19 channels.

The reported electrode names are:

Fz, Cz, Pz, C3, T3, C4, T4, Fp1, Fp2, F3, F4, F7, F8, P3, P4, T5, T6, O1, O2.

The recordings used A1 and A2 as reference electrodes and were collected during a visual attention task.

This project uses the participant-level wPLI connectivity matrices rather than raw EEG recordings.

The repository does not redistribute the original participant-level data. Users should obtain the dataset from its original source and follow its access and usage conditions.

---

## Data Representation

Each participant is represented by a 19 × 19 wPLI connectivity matrix.

The matrices are symmetric, and their diagonal values are set to zero during dataset preparation.

The prepared dataset contains:

- `X`: Connectivity matrices with shape `(121, 19, 19)`.
- `y`: Class labels with shape `(121,)`.

Class labels:

- ADHD = 1
- Control = 0

The observed non-diagonal wPLI values in the prepared dataset range approximately from 0.0810 to 0.5676.

wPLI measures functional connectivity and does not establish causal relationships between brain regions.

---

## Channel Information

The project includes `src/channel_info.py`, which stores the 19 electrode names in the order reported in the dataset documentation.

This file serves as reference metadata and is not currently used as an input to the GCN model.

The correspondence between the documented channel order and the actual row and column order of the supplied wPLI matrices has not been independently verified. Therefore, channel-specific interpretations should be made cautiously until this correspondence is confirmed.

---

## Graph Construction

Each participant's connectivity matrix is converted into a weighted graph using PyTorch Geometric.

### Graph Structure

Each graph contains:

- 19 nodes, corresponding to the 19 EEG channels.
- 171 unique undirected connections.
- 342 directed edge entries, representing both directions of each connection.
- 19 features per node.
- wPLI values as edge weights.

The number of unique undirected connections in a fully connected graph without self-connections is:

\[
E = \frac{N(N-1)}{2}
= \frac{19 \times 18}{2}
= 171
\]

Each undirected connection is represented by two directed entries:

\[
E_{\text{directed}} = 2 \times 171 = 342
\]

### Node Features

The node feature matrix is derived directly from the original wPLI connectivity matrix.

Each row of the connectivity matrix represents the feature vector of one EEG channel.

Therefore, the node feature matrix has the shape:

\[
X_{\text{node}} \in \mathbb{R}^{19 \times 19}
\]

Each node has 19 features representing its connectivity values with all 19 channels.

### Edge Weights

The non-diagonal wPLI values are used as edge weights.

The `edge_index` attribute stores the graph connectivity, while `edge_attr` stores the corresponding wPLI weights.

During model training, these edge weights are passed to the GCN layers through the `edge_weight` argument.

The graph construction stores 342 directed edge entries without explicit self-connections. The GCN layers use PyTorch Geometric's default normalization and self-loop behavior.

### Connectivity Representation

The same wPLI information is represented in two ways:

1. As node features derived from the rows of the connectivity matrix.
2. As edge weights representing the functional connectivity between nodes.

This design allows the model to process connectivity information through both node features and weighted message passing. The contribution of these two representations is investigated through the ablation study described below.

---

## GCN Architecture

The classification model consists of two graph convolutional layers, followed by global mean pooling and a fully connected classification layer.

### Architecture

1. First GCN layer: 19 → 16
2. ReLU activation
3. Second GCN layer: 16 → 16
4. ReLU activation
5. Global Mean Pooling
6. Fully connected layer: 16 → 2

Both GCN layers receive the wPLI edge weights during graph convolution.

Global mean pooling aggregates the node representations into a single graph-level representation.

The final linear layer produces two output scores corresponding to the Control and ADHD classes.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Model | Graph Convolutional Network |
| GCN layers | 2 |
| Hidden channels | 16 |
| Optimizer | Adam |
| Learning rate | 0.005 |
| Weight decay | 0.001 |
| Batch size | 16 |
| Epochs | 100 |
| Cross-validation | 5-Fold Stratified |
| Random state | 42 |
| Device | CPU |

A 5-fold Stratified Cross-Validation strategy is used to evaluate the model.

Each fold uses a newly initialized model and a separate training process.

The class distribution is preserved approximately across folds using stratified splitting.

Predictions from all held-out folds are combined to obtain out-of-fold (OOF) predictions for all 121 participants.

No separate validation set or validation-based early stopping is used in the current implementation.

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

ADHD is treated as the positive class (label 1).

### Combined Out-of-Fold Results

The predictions from all five held-out folds are combined to calculate the overall out-of-fold performance across all 121 participants.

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

The overall OOF metrics and fold-level averages are calculated using different aggregation methods and should be interpreted separately.

These results represent an initial experimental evaluation and should be interpreted in the context of the dataset size and evaluation strategy.

---

## Ablation Study

An ablation study was conducted to investigate the contribution of node features and edge weights to the GCN model.

Three configurations were evaluated using the same five-fold stratified cross-validation splits:

1. **Full Model:** Uses wPLI-based node features and wPLI edge weights.
2. **Node Features Only:** Uses wPLI-based node features without explicit edge weights.
3. **Edge Weights Only:** Uses identity node features and wPLI edge weights.

### Experimental Results

The following table reports the combined out-of-fold (OOF) results across all 121 participants.

| Experiment | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Full Model | 0.6364 | 0.6104 | 0.7705 | 0.6812 | 0.6751 |
| Node Features Only | 0.6529 | 0.6267 | 0.7705 | 0.6912 | 0.6859 |
| Edge Weights Only | 0.4959 | 0.5000 | 0.5902 | 0.5414 | 0.5161 |

### Fold-Level Performance

The following table reports the mean and standard deviation across the five individual folds.

| Experiment | Accuracy (Mean ± Std) | F1 (Mean ± Std) | ROC-AUC (Mean ± Std) |
|---|---:|---:|---:|
| Full Model | 0.6357 ± 0.0929 | 0.6789 ± 0.0728 | 0.7268 ± 0.1120 |
| Node Features Only | 0.6523 ± 0.0660 | 0.6823 ± 0.0723 | 0.7303 ± 0.1162 |
| Edge Weights Only | 0.4960 ± 0.0089 | 0.4000 ± 0.3651 | 0.5948 ± 0.1298 |

### Interpretation

The Node Features Only configuration achieved slightly higher out-of-fold performance than the Full Model across the reported metrics. However, the differences were small and should not be interpreted as evidence of a statistically significant improvement.

The Edge Weights Only configuration performed substantially worse, with an OOF ROC-AUC close to 0.5. This suggests that edge weights alone were insufficient for effective classification under the current graph representation and model configuration.

Overall, these exploratory results suggest that node features contributed more to classification performance than edge weights in the evaluated setup. Further experiments are required to confirm this observation.

### Experimental Limitations

- The same five-fold stratified cross-validation splits were used across the three configurations.
- Training settings were fixed at 100 epochs per fold.
- No validation-based early stopping or systematic hyperparameter optimization was performed.
- No statistical significance testing was conducted.
- The Edge Weights Only configuration used identity node features. This removes participant-specific node feature values but preserves node positions and graph structure.
- Since the correspondence between documented channel names and matrix row/column positions has not been independently verified, channel-specific interpretations remain limited.

Detailed fold-level and summary results are available in:

- `results/ablation/ablation_summary.csv`
- `results/ablation/all_fold_results.csv`
- `results/ablation/full_model_folds.csv`
- `results/ablation/node_features_only_folds.csv`
- `results/ablation/edge_weights_only_folds.csv`

---

## Project Structure

```text
EEG-ADHD-Classification-GCN/
│
├── data/
│   └── README.md
│
├── results/
│   ├── ablation/
│   │   ├── ablation_summary.csv
│   │   ├── all_fold_results.csv
│   │   ├── full_model_folds.csv
│   │   ├── node_features_only_folds.csv
│   │   └── edge_weights_only_folds.csv
│   │
│   ├── gcn_confusion_matrix.png
│   ├── gcn_fold_metrics.csv
│   ├── gcn_fold_performance.png
│   └── gcn_roc_curve.png
│
├── src/
│   ├── channel_info.py
│   ├── inspect_data.py
│   ├── prepare_dataset.py
│   ├── train_gnn.py
│   ├── model_gnn.py
│   ├── model_gnn_fold_metrics.py
│   ├── model_gnn_ablation.py
│   ├── plot_gnn_results.py
│   └── plot_gcn_results.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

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

PyTorch is not pinned in `requirements.txt` because its installation depends on the operating system and hardware configuration.

Install a compatible PyTorch version first, then install PyTorch Geometric and the remaining project dependencies according to their official installation instructions.

---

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

Run all scripts from the project root directory in the following order.

### 1. Inspect the Dataset

```bash
python src/inspect_data.py
```

This script checks the structure and validity of the input MAT files.

### 2. Prepare the Dataset

```bash
python src/prepare_dataset.py
```

This script loads the connectivity matrices, assigns class labels, and generates the prepared arrays:

- `results/X.npy`
- `results/y.npy`

### 3. Construct Graph Representations

```bash
python src/train_gnn.py
```

This script converts each participant's connectivity matrix into a PyTorch Geometric graph and saves the graph objects in:

- `results/eeg_graphs.pt`

### 4. Train and Evaluate the GCN Model

```bash
python src/model_gnn.py
```

This script trains and evaluates the GCN using 5-fold stratified cross-validation.

It generates:

- Out-of-fold predictions.
- Out-of-fold probabilities.
- Fold-level evaluation metrics.
- Overall evaluation metrics.

The generated files include:

- `results/gnn_predictions.npy`
- `results/gnn_probabilities.npy`
- `results/gcn_fold_metrics.csv`

### 5. Generate Evaluation Plots

```bash
python src/plot_gnn_results.py
```

This script generates the main evaluation visualizations, including fold-level performance, confusion matrix, and ROC curve.

### 6. Run the Ablation Study

```bash
python src/model_gnn_ablation.py
```

This optional experiment evaluates the contribution of node features and edge weights using three model configurations and the same five-fold stratified cross-validation splits.

It generates the following files under `results/ablation/`:

- `ablation_summary.csv`
- `all_fold_results.csv`
- `full_model_folds.csv`
- `node_features_only_folds.csv`
- `edge_weights_only_folds.csv`

Generated predictions and probabilities are also saved as NumPy files locally, but they are not included in the repository.

Generated datasets, graph objects, evaluation results, and figures are saved in the `results` directory.

### Optional Scripts

The repository also includes two additional scripts for supplementary analysis:

- `model_gnn_fold_metrics.py`: An alternative script for independently calculating fold-level evaluation metrics. It performs a separate model evaluation run and may produce different results because model training is repeated. It is not required for reproducing the reported final results.
- `plot_gcn_results.py`: An additional plotting script retained for supplementary visualization. The main visualization workflow uses `plot_gnn_results.py`.

For consistency, use the results generated by `model_gnn.py` and the corresponding visualizations generated by `plot_gnn_results.py` when referring to the main GCN evaluation metrics.

---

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
- The exact procedures used to calculate the supplied wPLI matrices, including preprocessing and frequency-specific settings, have not been independently verified.
- The documented electrode order has not yet been independently confirmed against the row and column order of the supplied connectivity matrices.
- The current evaluation does not include independent external validation or systematic hyperparameter optimization.
- The ablation study is exploratory and does not include statistical significance testing.

The sampling frequency of 128 Hz is reported in the original dataset description and is not inferred from the wPLI matrices themselves.

---

## Future Work

Potential directions for further development include:

- Comparing different GNN architectures.
- Investigating alternative node feature representations.
- Evaluating different functional connectivity measures.
- Applying feature selection and dimensionality reduction.
- Performing systematic hyperparameter optimization.
- Introducing validation-based model selection and early stopping.
- Exploring explainable AI methods for graph-based EEG analysis.
- Evaluating the models on independent datasets.
- Investigating alternative graph representations for EEG functional connectivity.
- Examining the stability of model performance across different random seeds and cross-validation splits.
- Further investigating the contribution of node features and edge weights using additional ablation configurations.

---

## Acknowledgment

The original EEG dataset is credited to:

- Ali Motie Nasrabadi
- Armin Allahverdy
- Mehdi Samavati
- Mohammad Reza Mohammadi

Dataset: [EEG data for ADHD / Control children](https://doi.org/10.21227/RZFH-ZN36)

---

## Disclaimer

This project is intended for research and educational purposes only. It is not a clinically validated diagnostic system and should not be used for medical decision-making.

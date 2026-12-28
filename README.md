# EEG-Based ADHD Classification Using Graph Convolutional Networks (GCN)

A graph-based deep learning project for classifying children with ADHD and healthy controls using EEG functional connectivity matrices calculated with the weighted Phase Lag Index (wPLI).

This project investigates the application of Graph Convolutional Networks (GCNs) to EEG-based ADHD classification and examines the contribution of node features and edge weights through an ablation study.

## Project Overview

Electroencephalography (EEG) provides information about the electrical activity of the brain. Functional connectivity measures can be used to represent relationships between different EEG channels.

In this project, each participant's EEG functional connectivity matrix is represented as a graph:

- **Nodes:** EEG channels.
- **Node Features:** Rows of the participant's wPLI connectivity matrix.
- **Edges:** Connections between EEG channels.
- **Edge Weights:** wPLI connectivity values.

A Graph Convolutional Network is then used to classify each participant into one of two groups:

- ADHD
- Healthy Control

The project also includes an ablation study to investigate the relative contribution of node features and edge weights.

## Dataset

The dataset contains EEG functional connectivity matrices from 121 children:

| Group | Participants |
|---|---:|
| ADHD | 61 |
| Healthy Control | 60 |
| **Total** | **121** |

### Dataset Characteristics

- Age range: 7–12 years
- EEG channels: 19
- Electrode placement: International 10–20 system
- Sampling frequency: 128 Hz
- Reference: A1/A2 earlobe reference
- Recording task: Visual Attention Task
- Connectivity measure: Weighted Phase Lag Index (wPLI)

The dataset contains participant-level wPLI matrices. Raw EEG recordings are not included in this project.

Each connectivity matrix has a shape of 19 × 19.

### EEG Channels

The 19 EEG channels are:

`Fz, Cz, Pz, C3, T3, C4, T4, Fp1, Fp2, F3, F4, F7, F8, P3, P4, T5, T6, O1, O2`

### Dataset Source

The dataset is available through IEEE DataPort:

[EEG Dataset](https://doi.org/10.21227/RZFH-ZN36)

## Methodology

The project consists of four main stages:

1. Data inspection and validation
2. Graph construction
3. GCN model training and evaluation
4. Ablation study

### 1. Data Inspection and Preparation

The original dataset contains MATLAB `.mat` files with wPLI connectivity matrices.

The data inspection script checks:

- MATLAB file readability
- Matrix dimensions
- Numeric values
- Symmetry of connectivity matrices
- Finite off-diagonal values
- Valid wPLI values between 0 and 1

The preparation script then:

- Loads the connectivity matrices.
- Replaces diagonal NaN values with zero.
- Converts matrices to `float32`.
- Assigns labels to participants.
- Saves the processed data as NumPy arrays.

The labels are defined as:

- ADHD = 1
- Control = 0

The resulting arrays are:

- `X.npy`: Connectivity matrices
- `y.npy`: Participant labels

### 2. Graph Construction

Each participant is represented as an individual graph.

The graph representation is defined as follows:

| Component | Description |
|---|---|
| Number of nodes | 19 |
| Node features | 19 features per node |
| Undirected edges | 171 |
| Directed edge entries | 342 |
| Edge attributes | wPLI values |

The upper triangular part of each connectivity matrix is used to identify unique connections. Each connection is then added in both directions to create an undirected graph representation.

The diagonal values are excluded from the edge list.

Each graph is stored using the PyTorch Geometric `Data` structure.

### 3. Graph Convolutional Network

The classification model consists of two graph convolutional layers followed by global mean pooling and a fully connected classification layer.

**Model Architecture**

| Layer | Configuration |
|---|---|
| Input Node Features | 19 |
| GCN Layer 1 | 19 → 16 |
| Activation | ReLU |
| GCN Layer 2 | 16 → 16 |
| Activation | ReLU |
| Global Pooling | Global Mean Pooling |
| Output Layer | 16 → 2 |

The graph convolution layers receive both the graph connectivity structure and the corresponding edge weights.

**Simplified GCN Operation**

```text
H_next = ReLU(GCNConv(H, edge_index, edge_weight))
```

Where:

- `H` represents node features.
- `edge_index` represents graph connections.
- `edge_weight` contains wPLI connectivity values.
- `H_next` represents the updated node features.

After the second graph convolution layer, global mean pooling combines node representations into a graph-level representation.

The final fully connected layer produces two classification scores.

### 4. Training Configuration

The following configuration is used for the main GCN experiment:

| Parameter | Value |
|---|---|
| Cross-validation | 5-Fold Stratified |
| Shuffle | True |
| Random State | 42 |
| Optimizer | Adam |
| Learning Rate | 0.005 |
| Weight Decay | 0.001 |
| Batch Size | 16 |
| Epochs | 100 |
| Hidden Channels | 16 |
| Device | CPU |

Stratified 5-fold cross-validation is used to preserve the approximate class distribution in each fold.

The model is evaluated using out-of-fold predictions, ensuring that each participant is evaluated by a model that was not trained on that participant.

No separate validation set, early stopping, or hyperparameter optimization is used in this experiment.

## Model Evaluation

The model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Out-of-Fold Results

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

### Fold-Level Performance

The following table reports the mean and standard deviation across the five cross-validation folds.

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.6357 | 0.0929 |
| Precision | 0.6250 | 0.0954 |
| Recall | 0.7705 | 0.1600 |
| F1-score | 0.6789 | 0.0728 |
| ROC-AUC | 0.7268 | 0.1120 |

## Ablation Study

An ablation study was conducted to investigate the contribution of node features and edge weights to GCN performance.

Three model configurations were evaluated using the same five-fold stratified cross-validation setup.

### Experiment Configurations

**1. Full Model**

- Uses participant-specific node features.
- Uses wPLI edge weights.

**2. Node Features Only**

- Uses participant-specific node features.
- Does not use wPLI edge weights.

**3. Edge Weights Only**

- Uses identity node features instead of participant-specific node features.
- Uses wPLI edge weights.

The identity node features preserve node positions while removing participant-specific node feature values.

### Out-of-Fold Ablation Results

| Experiment | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Full Model | 0.6364 | 0.6104 | 0.7705 | 0.6812 | 0.6751 |
| Node Features Only | 0.6529 | 0.6267 | 0.7705 | 0.6912 | 0.6859 |
| Edge Weights Only | 0.4959 | 0.5000 | 0.5902 | 0.5414 | 0.5161 |

### Fold-Level Ablation Results

The following results represent mean and standard deviation across the five folds.

| Experiment | Metric | Mean | Standard Deviation |
|---|---|---:|---:|
| Full Model | Accuracy | 0.6357 | 0.0929 |
| Full Model | Precision | 0.6250 | 0.0954 |
| Full Model | Recall | 0.7705 | 0.1600 |
| Full Model | F1-score | 0.6789 | 0.0728 |
| Full Model | ROC-AUC | 0.7268 | 0.1120 |
| Node Features Only | Accuracy | 0.6523 | 0.0660 |
| Node Features Only | Precision | 0.6600 | 0.1269 |
| Node Features Only | Recall | 0.7705 | 0.2311 |
| Node Features Only | F1-score | 0.6823 | 0.0723 |
| Node Features Only | ROC-AUC | 0.7303 | 0.1162 |
| Edge Weights Only | Accuracy | 0.4960 | 0.0089 |
| Edge Weights Only | Precision | 0.3000 | 0.2739 |
| Edge Weights Only | Recall | 0.6000 | 0.5477 |
| Edge Weights Only | F1-score | 0.4000 | 0.3651 |
| Edge Weights Only | ROC-AUC | 0.5948 | 0.1298 |

### Ablation Study Interpretation

The results suggest that participant-specific node features contribute more to classification performance than edge weights alone in the current model configuration.

The Node Features Only model achieved slightly higher out-of-fold accuracy and F1-score than the Full Model. However, the differences are small, and no statistical significance testing was performed. Therefore, this result should not be interpreted as evidence of a robust improvement.

The Edge Weights Only model performed poorly, suggesting that connectivity weights alone were insufficient for effective classification under the current graph representation and model configuration.

These findings are exploratory and should be investigated further using additional experiments, validation strategies, and statistical analysis.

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
│   ├── inspect_data.py
│   ├── prepare_dataset.py
│   ├── train_gnn.py
│   ├── model_gnn.py
│   ├── model_gnn_fold_metrics.py
│   ├── model_gnn_ablation.py
│   ├── plot_gnn_results.py
│   ├── plot_gcn_results.py
│   └── channel_info.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/mehrbod442/EEG-ADHD-Classification-GCN.git
cd EEG-ADHD-Classification-GCN
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Important:** PyTorch is not included in `requirements.txt` because its installation depends on the operating system and hardware configuration.

Install a compatible PyTorch version before installing or using PyTorch Geometric.

Refer to the official installation instructions:

[PyTorch](https://pytorch.org/get-started/locally/)

[PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)

## Running the Project

### Step 1: Inspect the Dataset

Place the original MATLAB files in the following directories:

```text
data/
├── ADHD/
└── Control/
```

Run:

```bash
python src/inspect_data.py
```

### Step 2: Prepare the Dataset

```bash
python src/prepare_dataset.py
```

This step generates:

```text
X.npy
y.npy
```

### Step 3: Construct Graphs

```bash
python src/train_gnn.py
```

This script converts the connectivity matrices into PyTorch Geometric graph objects and saves:

```text
results/eeg_graphs.pt
```

### Step 4: Train and Evaluate the GCN

```bash
python src/model_gnn.py
```

### Step 5: Run the Ablation Study

```bash
python src/model_gnn_ablation.py
```

This experiment evaluates the Full Model, Node Features Only, and Edge Weights Only configurations.

The results are saved in:

```text
results/ablation/
```

### Step 6: Generate Evaluation Plots

```bash
python src/plot_gnn_results.py
```

The visualization scripts generate the evaluation figures stored in the `results/` directory.

## Limitations

This project has several limitations:

- The dataset contains only 121 participants.
- Raw EEG recordings are not available; the analysis is based on precomputed wPLI connectivity matrices.
- The experiment uses a single connectivity representation.
- The GCN architecture is relatively simple.
- No independent external test dataset is used.
- No separate validation set or early stopping is used.
- Hyperparameter optimization has not been performed.
- The ablation study does not include statistical significance testing.
- The reported classification results should not be interpreted as clinical diagnostic performance.

## Future Work

Potential directions for further research include:

- Evaluating other graph neural network architectures.
- Investigating different EEG functional connectivity measures.
- Comparing graph-based models with conventional machine learning approaches.
- Exploring frequency-specific connectivity representations.
- Improving model generalization through more rigorous validation.
- Evaluating the models on independent datasets.
- Investigating explainability methods for identifying informative EEG channels and connections.

## Technologies

- Python
- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- PyTorch Geometric

## Author

**Mehrbod Shadmehri**

GitHub: [mehrbod442](https://github.com/mehrbod442)

## License

This project is intended for research and educational purposes.

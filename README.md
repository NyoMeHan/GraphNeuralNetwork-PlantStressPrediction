# Plant Health Prediction using Temporal Graph Convolutional Networks (T-GCN)

A deep learning system for predicting plant stress levels using **Temporal Graph Convolutional Networks (T-GCN)**. This project combines spatial relationships between plants (via graph neural networks) with temporal sensor data patterns (via GRU) to classify plant health into three categories: Healthy, Moderate Stress, and High Stress.

## Features

- **Graph-Based Learning**: Constructs a similarity graph between plants based on sensor features
- **Temporal Modeling**: Uses GRU layers to capture time-series patterns in sensor data
- **Baseline Comparison**: Includes a from-scratch Decision Tree implementation for performance comparison
- **Self-Loops & Neighbor Aggregation**: Each plant learns from its own data and similar plants
- **Per-Node Predictions**: Individual health predictions for each plant
- **Comprehensive Visualizations**: Graph structure, training history, and confusion matrices
- **Regularization**: Dropout, weight decay, and early stopping to prevent overfitting

## Model Architecture

### T-GCN Components:
1. **Spatial Component**: 
   - 2 Graph Convolutional Layers (GCN)
   - Each layer aggregates features from self (via self-loops) and neighbors (via edges)
   - Batch normalization for training stability

2. **Temporal Component**:
   - GRU layer to model time-series patterns
   - Processes temporal sequences for each plant individually

3. **Classification Head**:
   - Fully connected layers for per-plant predictions
   - Output: 3 classes (Healthy, Moderate Stress, High Stress)

### Baseline Model:
- Decision Tree from scratch with regularization
- Used for performance comparison

## Requirements

- Python 3.12
- PyTorch
- NumPy
- Pandas
- scikit-learn
- Matplotlib
- Seaborn
- NetworkX
- SciPy

## Installation

1. **Download zip file and unzip it.**

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## Project Structure

```
PlantHealthPrediction_V5/
│
├── baseline_model/
│   └── BaselineDecisionTree.py      # Decision tree implementation
│
├── configs/
│   └── hyperparams.py                # Model hyperparameters
│
├── data/
│   └── plant_health_data.csv         # Plant sensor dataset
│
├── model/
│   ├── GCNLayer.py                   # Graph Convolutional Layer
│   ├── GraphConstructor.py           # Builds plant similarity graph
│   ├── TGCN.py                       # Temporal GCN model
│   └── TrainAndEvaluate.py          # Training and evaluation functions
│
├── preprocessor/
│   ├── PlantDataPreprocessor.py     # Data preprocessing
│   └── PlantTimeSeriesDataset.py    # PyTorch dataset for sequences
│
├── util/
│   └── Util.py                       # Utility functions
│
├── visualization/
│   ├── Visualization.py              # Visualization functions
│   └── [generated plots]             # Output visualizations
│
└── main.py                           # Main entry point
```

## Usage

### Basic Usage

Go to project solution path, open terminal. 
Run the complete pipeline:

```bash
  python main.py
```

This will:
1. Load and preprocess the plant health data
2. Construct a similarity graph between plants
3. Train the baseline Decision Tree model
4. Train the T-GCN model
5. Generate visualization graphs
6. Compare model performances

### Output Files

The script generates three visualization files in the `visualization/` folder:
- `plant_graph_visualization.png` - Graph structure and similarity matrix
- `tgcn_training_history.png` - Training loss and accuracy curves
- `comparison_confusion_matrices.png` - Confusion matrices for both models

## Configuration

```python
# Temporal settings
SEQ_LEN = 60              # Sequence length for time series

# Model architecture
GCN_HIDDEN = 64           # GCN hidden dimension
GRU_HIDDEN = 128          # GRU hidden dimension
N_CLASSES = 3             # Number of health classes
DROPOUT = 0.15            # Dropout rate

# Graph construction
TOP_K_NEIGHBORS = 3       # Number of neighbors per node
SIMILARITY_METHOD = 'correlation'  # 'correlation', 'euclidean', or 'cosine'

# Training settings
BATCH_SIZE = 8            # Batch size
EPOCHS = 100              # Maximum epochs
LEARNING_RATE = 0.0005    # Learning rate
WEIGHT_DECAY = 5e-5       # L2 regularization

# Advanced training
USE_LR_SCHEDULER = True   # Enable learning rate scheduling
PATIENCE = 20             # Early stopping patience
```

## How It Works

### 1. Data Preprocessing
- Loads plant sensor data (temperature, humidity, soil moisture, light, pH, etc.)
- Normalizes features using StandardScaler
- Creates temporal sequences with sliding windows

### 2. Graph Construction
- Calculates similarity between plants based on average sensor features
- Uses correlation, Euclidean distance, or cosine similarity
- Builds adjacency matrix with top-K neighbors
- **Critical**: Adds self-loops for each node (plant)

### 3. Model Training
- **Spatial Learning**: GCN layers aggregate features from self and neighbors
- **Temporal Learning**: GRU captures time-series patterns
- **Per-Node Classification**: Each plant gets individual prediction
- Uses class weights to handle imbalanced data
- Early stopping based on training accuracy

### 4. Evaluation
- Compares T-GCN with baseline Decision Tree
- Generates confusion matrices
- Reports per-class precision, recall, and F1-scores

## Key Concepts

### Graph Neural Networks (GNN)
- **Self-Loops**: Each plant retains its own sensor information
- **Neighbor Aggregation**: Plants learn from similar plants in the graph
- **Symmetric Normalization**: Balances influence from high/low degree nodes

### Temporal Graph Learning
- Combines spatial relationships (GCN) with temporal patterns (GRU)
- Each timestep: plants exchange information via graph
- GRU learns how health evolves over time

### Why T-GCN?
Traditional methods treat plants independently. T-GCN recognizes that:
1. Closer plants often experience similar feature conditions
2. Plant health patterns evolve over time
3. By combining spatial and temporal information, the model can predict stress level
   of groups of plants with similar characteristics rather than predicting each plant individually. 

## Expected Performance

Typical results:
- **Decision Tree**: ~85-90% test accuracy
- **T-GCN**: ~90-95% test accuracy
- **Improvement**: 5-10% absolute improvement over baseline

The model should achieve:
- Good generalization (train-test gap < 10%)
- Balanced per-class performance
- Robust predictions across different plant types

## Sample Output

```
================================================================================
FINAL MODEL COMPARISON
================================================================================

Model                     Train Acc    Test Acc     Gap         
------------------------------------------------------------------------------
Decision Tree             0.9120       0.8650       0.0470      
T-GCN                     0.9345       0.9120       0.0225      
------------------------------------------------------------------------------

Performance Analysis:
   T-GCN vs Decision Tree:    +0.0470 (+5.43%)
   T-GCN outperforms baseline by 5.43%

Generalization Comparison:
   Decision Tree Gap:  0.0470 ✓ (Good)
   T-GCN Gap:          0.0225 ✓ (Good)

Best Model: T-GCN (Test Accuracy: 0.9120)
================================================================================
```

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce `BATCH_SIZE` in hyperparams.py
2. **Poor performance**: Try adjusting `TOP_K_NEIGHBORS` or `SEQ_LEN`
3. **Overfitting**: Increase `DROPOUT` or `WEIGHT_DECAY`
4. **Underfitting**: Increase `GCN_HIDDEN` or `GRU_HIDDEN`
5. **T-GCN training being too slow in GPU**

### Data Requirements

- Dataset CSV file that contains 11 plant features
- At least 60 timesteps per plant (for SEQ_LEN=60)
- Balanced or weighted classes







## Acknowledgments

- Dataset source: https://www.kaggle.com/datasets
- Built with PyTorch and PyTorch Geometric concepts
- Inspired by temporal GNN research for time-series prediction

#### Author : Nyo Me Han




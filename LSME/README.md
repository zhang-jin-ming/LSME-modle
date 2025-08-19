          
# LSME: A Sequence Recommendation Model Based on Local Attention and Expert-Gated Networks

## Project Introduction
![LSME Model Architecture](images/model_architecture.png)

LSME (Lightweight Sequential Matching with Experts) is an efficient sequential recommendation model framework that combines lightweight attention mechanisms with Mixture-of-Experts models. It aims to provide accurate and efficient sequential recommendation services, particularly suitable for processing user behavior sequence data and capturing both dynamic changes and long-term preferences in user interests.

## Key Features
- **Lightweight Design**: Utilizes LightSANs (Lightweight Self-Attention) mechanism to reduce computational complexity
- **Mixture-of-Experts Model**: Enhances model expression capability through MoE (Mixture-of-Experts) gating mechanism
- **Multi-task Support**: Supports various loss functions including BPR Loss, Hinge Loss, and Binary Cross-Entropy
- **Rich Evaluation Metrics**: Built-in HR, Recall, MRR, NDCG, coverage, and diversity metrics
- **Flexible Dataset Support**: Includes processing tools for multiple commonly used recommendation datasets

## Directory Structure
├── LSME-main/           # Main program directory
│   └── LSME_movies_run.py  # Movie dataset running script
├── core/                # Core code directory
│   ├── evaluator/       # Evaluation tools
│   │   ├── assessment.py   # Implementation of evaluation metrics
│   │   └── evaluator.py    # Evaluator
│   ├── layers/          # Neural network layer definitions
│   │   ├── core.py         # Core layer implementations
│   │   └── adaptive_lightsans.py # Adaptive LightSANs implementation
│   └── models/          # Model definitions
│       ├── losses.py       # Loss function implementations
│       └── matching/       # Matching models
└── data/                # Data processing and storage
├── datasets/        # Dataset processing modules
├── beauty/          # Beauty dataset
├── books/           # Books dataset
├── games/           # Games dataset
├── ml-1m/           # MovieLens 1M dataset
└── STEAM/           # Steam dataset

## Environment Setup

1. Ensure Python 3.7+ and pip are installed
2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
source .venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

3. Install required dependencies:

```bash
pip install tensorflow abseil-py numpy pandas scikit-learn
```

## Quick Start

### Running the MovieLens 1M Example

```bash
cd LSME-main
python LSME_movies_run.py
```

This will automatically process the MovieLens 1M dataset, then train and evaluate the LSME model.

## Model Architecture

The core architecture of the LSME model includes the following components:

1. **Input Embedding Layer**: Converts item IDs in user behavior sequences into low-dimensional embedding vectors
2. **Positional Encoding**: Adds positional information to the sequence to help the model understand sequence order
3. **Transformer Encoder**: Captures long-distance dependencies in the sequence
4. **LightSANs Layer**: Uses lightweight attention mechanisms to reduce computational complexity and improve model efficiency
5. **MoE Gating Mechanism**: Enhances model expression capability by combining outputs from multiple expert networks through a gating network
6. **Output Layer**: Generates final recommendation results

### Core Component Details

#### 1. LightSANs (Lightweight Self-Attention)
LightSANs reduces the computational complexity of traditional self-attention mechanisms through local window attention and low-rank projection while maintaining comparable expressive power. Its main features include:
- Local window attention: Divides the sequence into multiple windows, where each position only pays attention to elements within its window
- Low-rank projection: Uses low-rank matrix approximation for full-rank transformation, reducing the number of parameters
- Sliding window mechanism: Covers the entire sequence through sliding windows to ensure global information capture

#### 2. MoE (Mixture-of-Experts)
MoE dynamically selects and combines outputs from multiple expert networks through a gating network, enabling the model to focus on different types of user-item interaction patterns. Its core components include:
- Multiple parallel expert networks: Each expert network focuses on different data patterns
- Gating network: Dynamically determines weights for each expert based on input
- Weighted fusion mechanism: Combines outputs from expert networks to generate final results

#### 3. Loss Functions
LSME supports multiple loss functions, allowing selection of appropriate ones based on different task requirements:
- **BPR Loss**: Bayesian Personalized Ranking loss, suitable for implicit feedback data
- **Hinge Loss**: Hinge loss, which has good robustness to outliers
- **Binary Cross-Entropy Loss**: Binary cross-entropy loss, suitable for explicit feedback data
- **Combined Loss**: Can combine multiple loss functions through weights

## Supported Datasets

The LSME framework includes built-in support for multiple commonly used recommendation datasets:

- **MovieLens 1M**: Movie rating dataset containing approximately 1 million rating records from over 6,000 users for more than 4,000 movies
- **Beauty**: Amazon Beauty product rating dataset containing user ratings for beauty products
- **Books**: Amazon Books product rating dataset containing user ratings for books
- **Games**: Amazon Video Games product rating dataset containing user ratings for electronic games
- **Steam**: Steam gaming platform user reviews and game data, containing user evaluations and interactions with games

Each dataset has been preprocessed into the format required for sequential recommendation tasks, including training, validation, and test sets.

## Parameter Configuration

In the `LSME_movies_run.py` file, you can adjust the following main parameters to optimize model performance:

```python
# Embedding dimension
self.embedding_dim = 64
# Number of Transformer blocks
self.num_blocks = 3
# Number of attention heads
self.num_heads = 2
# Feed-forward network hidden layer dimension
self.ffn_dim = 64
# Number of expert networks
self.num_experts = 4
# Dropout rate
self.dropout_rate = 0.1
# L2 regularization coefficient
self.l2_reg = 0.0001
# Learning rate
self.learning_rate = 0.001
# Number of training epochs
self.epochs = 20
# Batch size
self.batch_size = 512
```

## Evaluation Metrics

The LSME framework supports the following evaluation metrics to comprehensively measure model performance:

- **Hit Rate (HR)**: Measures the proportion of recommendation lists that contain items actually chosen by users
- **Recall**: Measures the proportion of users' actual interests covered by recommendation lists
- **Mean Reciprocal Rank (MRR)**: Measures the position of correct items in recommendation lists
- **Normalized Discounted Cumulative Gain (NDCG)**: Considers both relevance and position of recommended items
- **Coverage**: Measures the proportion of items covered by the recommendation system, reflecting system diversity
- **Diversity**: Measures the diversity of items in recommendation lists, reflecting system novelty

## Model Workflow

The typical workflow of the LSME model is as follows:

1. **Data Preprocessing**: Loads raw datasets, constructs user behavior sequences, and splits them into training, validation, and test sets
2. **Feature Extraction**: Converts user and item IDs into embedding vectors and adds positional encoding
3. **Model Training**: Computes prediction results through forward propagation, calculates loss using selected loss functions, and updates model parameters through backpropagation
4. **Model Evaluation**: Evaluates model performance on test sets and calculates various evaluation metrics
5. **Recommendation Generation**: Generates recommendation lists for each user

## Technical Highlights

1. **Efficiency**: Significantly reduces computational complexity through the LightSANs mechanism, enabling the model to handle longer user behavior sequences
2. **Expressive Power**: Enhances model expression capability by combining outputs from multiple expert networks through the MoE mechanism
3. **Flexibility**: Supports multiple loss functions and evaluation metrics, which can be adjusted according to different task requirements
4. **Scalability**: Modular design makes the model easy to extend and modify, allowing convenient addition of new components and functions

## Model Extension

You can extend or customize the model by modifying the following files:

- `core/models/matching/LSME.py`: Modify the main structure of the model
- `core/layers/core.py`: Add or modify neural network layers
- `core/layers/adaptive_lightsans.py`: Adjust the implementation of LightSANs
- `core/models/losses.py`: Implement new loss functions
- `core/evaluator/assessment.py`: Add new evaluation metrics

## Input Output Examples

#### Input Output Example
Input: User's historical behavior sequence
```python
# User ID and their historical interaction item ID sequence
user_id = 1
item_seq = [101, 102, 103, 104, 105]  # User 1 interacted with items 101, 102, 103, 104, 105 in sequence
```

Output: Recommended item list for the user
```python
# Top-N recommendation list generated by the model for the user
recommended_items = [106, 107, 108, 109, 110]  # Recommended items 106, 107, 108, 109, 110
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Citation

If you use this project in your research, please consider citing:
        
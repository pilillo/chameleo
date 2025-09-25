# Chameleo: Two-Tower Neural Networks for User-Content Relevance Prediction

A comprehensive PyTorch framework for building and benchmarking two-tower neural networks for user-content relevance prediction, with specialized support for conversion modeling from impression events.

## Features

### 🏗️ Two-Tower Architecture
- **User Tower**: Processes demographics (age, gender), device info, location (country, language), historical consumption, and session intent
- **Content Tower**: Processes content type, popularity, and recency
- **Similarity Functions**: Cosine similarity, dot product, Euclidean distance, and MLP-based similarity

### 🎯 Conversion Modeling
- **ConversionTwoTowerModel**: Specialized for conversion prediction from impressions
- **Focal Loss**: Handles class imbalance in conversion data
- **Temporal Features**: Context-aware modeling with time-based patterns

### 📊 Synthetic Data Generation
- **User Features**: Demographics (age, gender), device info, location (country, language), historical consumption, session intent
- **Content Features**: Type (categorical), popularity (0.0-1.0), recency (0.0-1.0)
- **Impression Events**: When users see content with context information
- **Conversion Events**: When users take action after seeing content

### 📈 Comprehensive Evaluation
- **Classification Metrics**: AUC-ROC, AUC-PR, Precision, Recall, F1-Score
- **Ranking Metrics**: NDCG@K, MAP@K, Precision@K, Recall@K, MRR
- **Conversion Metrics**: Conversion rate analysis, calibration metrics
- **Embedding Quality**: Similarity analysis, diversity metrics

### 🔬 Benchmarking
- **Model Comparison**: Side-by-side evaluation of different architectures
- **Training Utilities**: Automated training with early stopping and checkpointing
- **Visualization**: Training curves and performance comparisons

## Installation

```bash
# Install dependencies
pip install torch==1.13.1 numpy pandas scikit-learn tqdm

# Or install from pyproject.toml
pip install -e .
```

## Quick Start

### Basic Two-Tower Model

```python
from chameleo.models import TwoTowerModel

# Initialize model
model = TwoTowerModel({
    'embedding_dim': 128,
    'user_demographic_dim': 2,  # age, gender
    'device_info_dim': 3,       # device type, screen width, height
    'country_dim': 10,          # number of countries
    'language_dim': 8,          # number of languages
    'historical_content_dim': 64,
    'session_intent_dim': 32,
    'content_type_dim': 10,
    'content_feature_dim': 2,   # popularity, recency
    'similarity_function': 'cosine'
})

# Forward pass
user_features = {
    'demographics': torch.randn(batch_size, 2),      # age, gender
    'device_info': torch.randn(batch_size, 3),       # device type, screen width, height
    'country': torch.randn(batch_size, 10),          # one-hot encoded country
    'language': torch.randn(batch_size, 8),          # one-hot encoded language
    'historical_content': torch.randn(batch_size, 64),
    'session_intent': torch.randn(batch_size, 32)
}

content_features = {
    'content_type': torch.randn(batch_size, 10),     # one-hot encoded content type
    'features': torch.randn(batch_size, 2)           # popularity, recency
}

relevance_scores = model(user_features, content_features)
```

### Conversion Modeling

```python
from chameleo.models import ConversionTwoTowerModel

# Initialize conversion model
model = ConversionTwoTowerModel({
    'embedding_dim': 128,
    'user_demographic_dim': 2,  # age, gender
    'device_info_dim': 3,       # device type, screen width, height
    'country_dim': 10,          # number of countries
    'language_dim': 8,          # number of languages
    'historical_content_dim': 64,
    'session_intent_dim': 32,
    'conversion_history_dim': 16,
    'content_type_dim': 10,
    'content_feature_dim': 2,   # popularity, recency
    'use_focal_loss': True,
    'focal_alpha': 0.25,
    'focal_gamma': 2.0
})

# Forward pass for conversion prediction
conversion_probs = model(user_features, content_features)
```

### Synthetic Data Generation

```python
from chameleo.conversion import ConversionDataGenerator

# Generate synthetic conversion data
generator = ConversionDataGenerator({
    'n_users': 10000,
    'n_contents': 5000,
    'n_impressions': 100000,
    'conversion_rate': 0.05
})

users_df, contents_df, impressions_df, conversions_df, historical_data = generator.generate_complete_dataset()
```

### Complete Example

See `examples/conversion_modeling_example.py` for a comprehensive example that:
- Generates synthetic conversion data
- Trains both standard and conversion-optimized models
- Compares performance across multiple metrics
- Demonstrates the full workflow

## Model Architecture

### User Tower
The user tower processes multiple types of user information:
- **Demographics**: Age, gender, income, education
- **Context**: Time preferences, device type, location
- **Historical Content**: Averaged embeddings from past interactions
- **Conversion History**: Past conversion patterns and preferences

### Content Tower
The content tower processes content information:
- **Features**: Price, quality, popularity, recency
- **Metadata**: Category, type, language, source credibility
- **Attributes**: Visual appeal, emotional tone, complexity

### Similarity Computation
Multiple similarity functions are supported:
- **Cosine Similarity**: Normalized dot product
- **Dot Product**: Raw dot product
- **Euclidean Distance**: Negative distance for similarity
- **MLP Similarity**: Learned similarity function

## Conversion Modeling

The framework includes specialized support for conversion modeling:

### Key Features
- **Class Imbalance Handling**: Focal loss for imbalanced conversion data
- **Temporal Patterns**: Time-based feature processing
- **Context Awareness**: Device, location, and session context
- **Historical Integration**: Past conversion behavior modeling

### Data Structure
- **Impressions**: When users see content with context
- **Conversions**: When users take action after seeing content
- **Features**: Rich user and content feature sets
- **Temporal**: Time-based patterns and seasonality

## Evaluation Metrics

### Classification Metrics
- AUC-ROC, AUC-PR
- Precision, Recall, F1-Score
- Log Loss, Brier Score
- Expected Calibration Error

### Ranking Metrics
- NDCG@K, MAP@K
- Precision@K, Recall@K
- Hit Rate@K, MRR

### Conversion-Specific Metrics
- Conversion Rate Analysis
- Top-K Conversion Metrics
- Calibration Metrics
- Embedding Quality Scores

## Benchmarking

The framework includes comprehensive benchmarking utilities:

```python
from chameleo.benchmarks import BenchmarkRunner

# Compare multiple models
models = {
    'StandardTwoTower': standard_model,
    'ConversionTwoTower': conversion_model
}

benchmark = BenchmarkRunner(models)
results = benchmark.run_benchmark(
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    epochs=20
)

# Get best model
best_model = benchmark.get_best_model('auc_roc')
```

## Project Structure

```
chameleo/
├── models/
│   ├── base.py              # Base two-tower model class
│   ├── two_tower.py         # Standard two-tower implementation
│   └── conversion_two_tower.py  # Conversion-optimized model
├── conversion/
│   ├── data_generator.py    # Synthetic data generation
│   └── evaluator.py         # Conversion evaluation metrics
├── metrics/
│   ├── ranking_metrics.py   # Ranking evaluation metrics
│   └── similarity_metrics.py # Similarity-based metrics
├── benchmarks/
│   ├── trainer.py           # Training utilities
│   └── benchmark_runner.py  # Model comparison
├── data/
│   └── data_processor.py    # Data processing utilities
└── examples/
    └── conversion_modeling_example.py  # Complete example
```

## Requirements

- Python >= 3.8
- PyTorch == 1.13.1 (compatible with older Mac systems)
- NumPy >= 1.21.0
- Pandas >= 1.3.0
- Scikit-learn >= 1.0.0
- tqdm >= 4.62.0

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
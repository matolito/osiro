# Osiro

A simple and scalable recommender systems library for Python.

## Features

- **Simple API**: Clean and intuitive interface for building recommender systems
- **Flexible Data Handling**: Works with any DataFrame with user-item-rating structure
- **Baseline Models**: Random and Most Popular recommenders included
- **Extensible**: Easy to add new models through abstract base class
- **Evaluation Tools**: Built-in metrics for recommendation quality assessment
- **Dataset Utilities**: Pre-built loaders for MovieLens and CSV datasets

## Installation

### From PyPI (when published)

```bash
pip install osiro
```

### From GitHub (development)

```bash
# Install directly from GitHub
pip install git+https://github.com/yourusername/osiro.git

# Or clone and install in editable mode
git clone https://github.com/yourusername/osiro.git
cd osiro
pip install -e .

# With development dependencies
pip install -e ".[dev]"
```

### Using UV (recommended for development)

```bash
# Clone the repository
git clone https://github.com/yourusername/osiro.git
cd osiro

# Install dependencies using uv
uv sync
```

## Quick Start

### Basic Usage

```python
import pandas as pd
from osiro import Dataset, MostPopularModel
from osiro.evaluation import evaluate_model

# Create a simple dataset
df = pd.DataFrame({
    'user_id': [1, 1, 2, 2, 3, 3, 4],
    'item_id': [1, 2, 1, 3, 2, 3, 1],
    'rating': [5, 4, 5, 3, 4, 5, 3]
})

# Initialize dataset
dataset = Dataset(df, rating_range=(1, 5))

# Split into train/test
train, test = dataset.split_train_test(test_ratio=0.2, random_state=42)

# Train model
model = MostPopularModel(popularity_metric='count')
model.fit(train)

# Generate recommendations
recommendations = model.recommend(user_id=1, n_recommendations=5)
print(f"Top 5 recommendations: {recommendations}")

# Evaluate model
results = evaluate_model(model, test, k_values=[5, 10])
print(f"Evaluation results: {results}")
```

### Using MovieLens Datasets

```python
from osiro.data import load_movielens
from osiro import RandomModel, MostPopularModel
from osiro.evaluation import evaluate_model

# Load MovieLens 100k
dataset = load_movielens('path/to/ml-100k/u.data', variant='100k')

# Or load MovieLens 1M
# dataset = load_movielens('path/to/ml-1m/ratings.dat', variant='1m')

# Display dataset info
dataset.info()

# Split data
train, test = dataset.split_train_test(test_ratio=0.2, random_state=42)

# Compare models
models = {
    'Random': RandomModel(random_state=42),
    'MostPopular (Count)': MostPopularModel(popularity_metric='count'),
    'MostPopular (Average)': MostPopularModel(popularity_metric='average'),
}

for name, model in models.items():
    model.fit(train)
    results = evaluate_model(model, test, k_values=[5, 10, 20])
    print(f"\n{name}:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
```

## Available Models

### RandomModel

Generates random recommendations. Useful as a baseline.

```python
from osiro import RandomModel

model = RandomModel(random_state=42)
model.fit(train)
recommendations = model.recommend(user_id=1, n_recommendations=10)
```

### MostPopularModel

Recommends the most popular items based on interaction count or average rating.

```python
from osiro import MostPopularModel

# Based on interaction count
model = MostPopularModel(popularity_metric='count')

# Or based on average rating
model = MostPopularModel(popularity_metric='average')

model.fit(train)
recommendations = model.recommend(user_id=1, n_recommendations=10)
```

## Dataset API

### Creating a Dataset

```python
from osiro import Dataset
import pandas as pd

# From DataFrame
df = pd.DataFrame({
    'user_id': [1, 2, 3],
    'item_id': [10, 20, 30],
    'rating': [5, 4, 3]
})

dataset = Dataset(df, rating_range=(1, 5))

# With custom column names
df_custom = pd.DataFrame({
    'userId': [1, 2, 3],
    'movieId': [10, 20, 30],
    'stars': [5, 4, 3]
})

dataset = Dataset(
    df_custom,
    user_col='userId',
    item_col='movieId',
    rating_col='stars',
    rating_range=(1, 5)
)
```

### Dataset Properties

```python
# Basic statistics
print(f"Number of users: {dataset.n_users}")
print(f"Number of items: {dataset.n_items}")
print(f"Number of interactions: {dataset.n_interactions}")
print(f"Sparsity: {dataset.sparsity:.2%}")

# Get user/item information
user_items = dataset.get_user_items(user_id=1)
user_ratings = dataset.get_user_ratings(user_id=1)
item_users = dataset.get_item_users(item_id=10)

# Display info
dataset.info()
dataset.head()
```

### Splitting Data

```python
# Random split
train, test = dataset.split_train_test(test_ratio=0.2, random_state=42)

# Now you can use train for fitting and test for evaluation
```

## Evaluation Metrics

Osiro provides several evaluation metrics:

### Rating Prediction Metrics

```python
from osiro.evaluation import rmse, mae
import numpy as np

y_true = np.array([5, 4, 3])
y_pred = np.array([4.5, 4.2, 3.1])

print(f"RMSE: {rmse(y_true, y_pred):.4f}")
print(f"MAE: {mae(y_true, y_pred):.4f}")
```

### Ranking Metrics

```python
from osiro.evaluation import precision_at_k, recall_at_k, ndcg_at_k

recommendations = [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6)]
relevant_items = {1, 3, 5}

print(f"Precision@3: {precision_at_k(recommendations, relevant_items, k=3):.4f}")
print(f"Recall@3: {recall_at_k(recommendations, relevant_items, k=3):.4f}")
print(f"NDCG@3: {ndcg_at_k(recommendations, relevant_items, k=3):.4f}")
```

### Comprehensive Evaluation

```python
from osiro.evaluation import evaluate_model

# Evaluate on test set
results = evaluate_model(
    model=model,
    test_dataset=test,
    k_values=[5, 10, 20],
    rating_threshold=4.0  # Optional: only consider ratings >= 4.0 as relevant
)

# Results include: precision@k, recall@k, ndcg@k, rmse, mae
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")
```

## Creating Custom Models

Extend the `BaseModel` class to create your own recommender:

```python
from osiro import BaseModel, Dataset
from typing import List

class MyCustomModel(BaseModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Initialize your model parameters
        
    def fit(self, dataset: Dataset) -> "MyCustomModel":
        """Train your model."""
        # Implement training logic
        self.is_fitted = True
        return self
    
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for user-item pair."""
        self._validate_fitted()
        # Implement prediction logic
        return predicted_rating
    
    def recommend(
        self, 
        user_id: int, 
        n_recommendations: int = 10,
        exclude_seen: bool = True
    ) -> List[tuple[int, float]]:
        """Generate recommendations."""
        self._validate_fitted()
        # Implement recommendation logic
        return recommendations  # List of (item_id, score) tuples
```

## Data Loaders

### MovieLens

```python
from osiro.data import load_movielens

# MovieLens 100k (tab-separated)
dataset_100k = load_movielens('ml-100k/u.data', variant='100k')

# MovieLens 1M (double-colon separated)
dataset_1m = load_movielens('ml-1m/ratings.dat', variant='1m')
```

### CSV Files

```python
from osiro.data import load_csv_dataset

dataset = load_csv_dataset(
    'ratings.csv',
    user_col='userId',
    item_col='movieId',
    rating_col='rating',
    rating_range=(1, 5),
    sep=',',  # pandas kwargs
    header=0
)
```

## Running Tests

Test the library with MovieLens datasets:

```bash
# Run the MovieLens test script
python test_movielens.py

# Or with UV
uv run python test_movielens.py
```

This will:
- Download MovieLens 100K and 1M datasets automatically
- Store data in `movielens_data/` directory
- Train and evaluate Random and MostPopular models
- Display comprehensive performance metrics

## Project Structure

```
osiro/
├── __init__.py           # Main package interface
├── data/
│   ├── __init__.py
│   ├── dataset.py        # Dataset class
│   └── loaders.py        # Data loading utilities
├── models/
│   ├── __init__.py
│   ├── base.py           # Abstract base model
│   ├── random.py         # Random recommender
│   └── most_popular.py   # Most popular recommender
├── evaluation/
│   ├── __init__.py
│   └── metrics.py        # Evaluation metrics
├── pyproject.toml        # Project configuration
└── README.md             # This file
```

## Requirements

- Python >= 3.10
- numpy >= 2.2.6
- pandas >= 2.3.3
- scikit-learn >= 1.7.2

## Future Extensions

The library is designed to be easily extensible. Planned additions include:

- User-based and item-based collaborative filtering
- Matrix factorization models (SVD, NMF)
- Neural network models
- Content-based filtering
- Hybrid approaches
- More evaluation metrics
- Cross-validation utilities
- Hyperparameter tuning

## License

[Specify your license here]

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

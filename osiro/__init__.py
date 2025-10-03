"""Osiro: A simple and scalable recommender systems library.

Osiro provides a clean and extensible framework for building and evaluating
recommender systems. It supports both statistical and neural models with a
unified interface.

Example:
    >>> from osiro import Dataset, RandomModel, MostPopularModel
    >>> from osiro.evaluation import evaluate_model
    >>> import pandas as pd
    >>>
    >>> # Load data
    >>> df = pd.DataFrame({
    ...     'user_id': [1, 1, 2, 2, 3],
    ...     'item_id': [1, 2, 1, 3, 2],
    ...     'rating': [5, 4, 5, 3, 4]
    ... })
    >>>
    >>> # Create dataset
    >>> dataset = Dataset(df, rating_range=(1, 5))
    >>> train, test = dataset.split_train_test(test_ratio=0.2)
    >>>
    >>> # Train and evaluate model
    >>> model = MostPopularModel()
    >>> model.fit(train)
    >>> results = evaluate_model(model, test)
"""

__version__ = "0.1.0"

from .data import Dataset
from .models import BaseModel, RandomModel, MostPopularModel
from .evaluation import (
    rmse,
    mae,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    evaluate_model,
)

__all__ = [
    # Version
    "__version__",
    # Data
    "Dataset",
    # Models
    "BaseModel",
    "RandomModel",
    "MostPopularModel",
    # Evaluation
    "rmse",
    "mae",
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "evaluate_model",
]


"""Random recommendation model."""

import random
from typing import List, Dict, Any
import numpy as np
from .base import BaseModel
from ..data.dataset import Dataset


class RandomModel(BaseModel):
    """Random recommendation model.

    This model generates random recommendations by sampling items uniformly
    from the available item set. Useful as a baseline for comparison.
    """

    def __init__(self, random_state: int = None, **kwargs):
        """Initialize random model.

        Args:
            random_state: Random seed for reproducibility
            **kwargs: Additional hyperparameters (ignored)
        """
        super().__init__(**kwargs)
        self.random_state = random_state
        self.item_ids = None

        self._dataset = None

        if random_state is not None:
            random.seed(random_state)
            np.random.seed(random_state)

    def fit(self, dataset: Dataset) -> "RandomModel":
        """Fit the random model (just stores available items).

        Args:
            dataset: Training dataset

        Returns:
            Self for method chaining
        """
        self._dataset = dataset  # Store dataset reference for exclude_seen functionality
        self.item_ids = dataset.unique_items
        self.is_fitted = True
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict random rating for a user-item pair.

        Args:
            user_id: User identifier (ignored)
            item_id: Item identifier (ignored)

        Returns:
            Random rating between 0 and 1
        """
        self._validate_fitted()
        prediction = random.random() * (self._dataset.max_rating - self._dataset.min_rating) + self._dataset.min_rating
        return prediction

    def recommend(
        self, user_id: int, n_recommendations: int = 10, exclude_seen: bool = True
    ) -> List[tuple[int, float]]:
        """Generate random recommendations for a user.

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations to generate
            exclude_seen: Whether to exclude items the user has already interacted with

        Returns:
            List of (item_id, score) tuples sorted by score (descending)
        """
        self._validate_fitted()

        # Get available items
        available_items = self.item_ids.copy()

        # Remove seen items if requested
        if exclude_seen and hasattr(self, '_dataset'):
            seen_items = set(self._dataset.get_user_items(user_id))
            available_items = [item for item in available_items if item not in seen_items]

        # Sample random items
        n_available = len(available_items)
        n_sample = min(n_recommendations, n_available)

        if n_sample == 0:
            return []

        sampled_items = random.sample(available_items, n_sample)

        # Generate random scores
        recommendations = []
        for item_id in sampled_items:
            score = self.predict(user_id, item_id)
            recommendations.append((item_id, score))

        # Sort by score (descending)
        recommendations.sort(key=lambda x: x[1], reverse=True)

        return recommendations

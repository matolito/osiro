"""Most Popular recommendation model."""

from typing import List, Dict, Any
import numpy as np
from .base import BaseModel
from ..data.dataset import Dataset


class MostPopularModel(BaseModel):
    """Most Popular recommendation model.

    This model recommends the most popular items based on the number of interactions and 
    assings a rating that correspondsto the proportion of the most popular item. Useful 
    as a baseline for comparison.
    """

    def __init__(self, **kwargs):
        """Initialize most popular model.

        Args:
            **kwargs: Additional hyperparameters (ignored)
        """
        super().__init__(**kwargs)
        self.item_popularity = None
        self._dataset = None

    def fit(self, dataset: Dataset) -> "MostPopularModel":
        """Fit the most popular model by calculating item popularity.

        Args:
            dataset: Training dataset

        Returns:
            Self for method chaining
        """
        self._dataset = dataset
        
        # Calculate popularity scores (normalized interaction counts)
        popularity_counts = dataset.df.groupby(dataset.item_col).size()
        max_popularity = popularity_counts.max()
        
        # Normalize to rating range for consistent scoring
        self.item_popularity = (
            (popularity_counts / max_popularity) * 
            (dataset.max_rating - dataset.min_rating) + 
            dataset.min_rating
        ).to_dict()

        self.is_fitted = True
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict popularity score for a user-item pair.

        Args:
            user_id: User identifier (ignored)
            item_id: Item identifier

        Returns:
            Popularity score for the item
        """
        self._validate_fitted()
        return self.item_popularity.get(item_id, self._dataset.min_rating)

    def recommend(
        self, user_id: int, n_recommendations: int = 10, exclude_seen: bool = True
    ) -> List[tuple[int, float]]:
        """Generate most popular recommendations for a user.

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations to generate
            exclude_seen: Whether to exclude items the user has already interacted with

        Returns:
            List of (item_id, score) tuples sorted by popularity (descending)
        """
        self._validate_fitted()

        # Get all items with their popularity scores
        recommendations = list(self.item_popularity.items())

        # Remove seen items if requested
        if exclude_seen:
            seen_items = set(self._dataset.get_user_items(user_id))
            recommendations = [(item_id, score) for item_id, score in recommendations 
                             if item_id not in seen_items]

        # Sort by popularity (descending) and return top n
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

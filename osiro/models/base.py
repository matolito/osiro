"""Base model class for recommender systems."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
import numpy as np
from ..data.dataset import Dataset


class BaseModel(ABC):
    """Abstract base class for all recommender system models.

    This class provides a common interface for both statistical and neural models,
    ensuring scalability and consistency across different recommendation approaches.
    """

    def __init__(self, **kwargs):
        """Initialize the model with hyperparameters.

        Args:
            **kwargs: Model-specific hyperparameters
        """
        self.is_fitted = False
        self.hyperparams = kwargs

    @abstractmethod
    def fit(self, dataset: Dataset) -> "BaseModel":
        """Fit the model to the training data.

        Args:
            dataset: Training dataset containing interactions and optional metadata

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating/score for a user-item pair.

        Args:
            user_id: User identifier
            item_id: Item identifier

        Returns:
            Predicted rating/score
        """
        pass

    @abstractmethod
    def recommend(
        self, user_id: int, n_recommendations: int = 10, exclude_seen: bool = True
    ) -> List[tuple[int, float]]:
        """Generate recommendations for a user.

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations to generate
            exclude_seen: Whether to exclude items the user has already interacted with

        Returns:
            List of (item_id, score) tuples sorted by score (descending)
        """
        pass

    def batch_predict(self, user_ids: List[int], item_ids: List[int]) -> np.ndarray:
        """Predict ratings for multiple user-item pairs efficiently.

        Args:
            user_ids: List of user identifiers
            item_ids: List of item identifiers

        Returns:
            Array of predicted ratings
        """
        predictions = []
        for user_id, item_id in zip(user_ids, item_ids):
            predictions.append(self.predict(user_id, item_id))
        return np.array(predictions)

    def batch_recommend(
        self,
        user_ids: List[int],
        n_recommendations: int = 10,
        exclude_seen: bool = True,
    ) -> Dict[int, List[tuple[int, float]]]:
        """Generate recommendations for multiple users.

        Args:
            user_ids: List of user identifiers
            n_recommendations: Number of recommendations per user
            exclude_seen: Whether to exclude items users have already interacted with

        Returns:
            Dictionary mapping user_id to list of (item_id, score) tuples
        """
        recommendations = {}
        for user_id in user_ids:
            recommendations[user_id] = self.recommend(
                user_id, n_recommendations, exclude_seen
            )
        return recommendations

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and hyperparameters.

        Returns:
            Dictionary containing model information
        """
        return {
            "model_type": self.__class__.__name__,
            "is_fitted": self.is_fitted,
            "hyperparams": self.hyperparams,
        }

    def _validate_fitted(self):
        """Check if model is fitted before making predictions."""
        if not self.is_fitted:
            raise ValueError(
                "Model must be fitted before making predictions. Call fit() first."
            )

    def _get_user_items(self, dataset: Dataset, user_id: int) -> set:
        """Get items that a user has interacted with."""
        return set(dataset.get_user_items(user_id))

    def _get_all_items(self, dataset: Dataset) -> List[int]:
        """Get all available items in the dataset."""
        return dataset.unique_items

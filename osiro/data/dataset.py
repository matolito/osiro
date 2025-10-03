"""Core data structures for recommender systems."""

from typing import Dict, List, Optional, Union, Any, Tuple
import pandas as pd
import numpy as np
from collections import defaultdict


class Dataset:
    """Simplified dataset class for recommender systems.
    
    Works with a single DataFrame containing user_id, item_id, and rating columns.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        rating_range: Optional[Tuple[float, float]] = None,
        user_col: str = "user_id",
        item_col: str = "item_id", 
        rating_col: str = "rating"
    ):
        """Initialize dataset with a DataFrame.
        
        Args:
            df: DataFrame with user_id, item_id, and rating columns
            rating_range: Optional tuple (min_rating, max_rating) for validation
            user_col: Name of user column
            item_col: Name of item column
            rating_col: Name of rating column
        """
        self.df = df.copy()
        self.user_col = user_col
        self.item_col = item_col
        self.rating_col = rating_col

        # Validate rating range
        if rating_range is not None:
            assert rating_range[0] < rating_range[1], "min_rating must be less than max_rating"
            self.rating_range = rating_range
            self.min_rating = rating_range[0]
            self.max_rating = rating_range[1]
        
        # Validate required columns
        self._validate_columns()
        
        # Validate and clean data
        self._validate_data()
        
        # Create mappings for efficient access
        self._create_mappings()

    def _validate_columns(self):
        """Validate that required columns exist."""
        required_cols = [self.user_col, self.item_col, self.rating_col]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def _validate_data(self):
        """Validate data quality and rating range."""
        # Check for missing values
        if self.df[self.rating_col].isna().any():
            raise ValueError("Rating column contains missing values")
        
        if self.df[self.user_col].isna().any():
            raise ValueError("User column contains missing values")
            
        if self.df[self.item_col].isna().any():
            raise ValueError("Item column contains missing values")
        
        # Validate rating range
        if self.rating_range is not None:
            min_rating, max_rating = self.rating_range
            ratings = self.df[self.rating_col]
            
            if ratings.min() < min_rating or ratings.max() > max_rating:
                raise ValueError(
                    f"Ratings must be between {min_rating} and {max_rating}. "
                    f"Found range: [{ratings.min()}, {ratings.max()}]"
                )
        
        # Check for duplicate user-item pairs
        duplicates = self.df.duplicated(subset=[self.user_col, self.item_col]).sum()
        if duplicates > 0:
            print(f"Warning: Found {duplicates} duplicate user-item pairs. Keeping last occurrence.")
            self.df = self.df.drop_duplicates(subset=[self.user_col, self.item_col], keep='last')

    def _create_mappings(self):
        """Create efficient mappings for user and item access."""
        self.user_to_idx = {uid: idx for idx, uid in enumerate(self.unique_users)}
        self.item_to_idx = {iid: idx for idx, iid in enumerate(self.unique_items)}
        self.idx_to_user = {idx: uid for uid, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: iid for iid, idx in self.item_to_idx.items()}

    @property
    def unique_users(self) -> List[int]:
        """List of unique user IDs."""
        return sorted(self.df[self.user_col].unique().tolist())

    @property
    def unique_items(self) -> List[int]:
        """List of unique item IDs."""
        return sorted(self.df[self.item_col].unique().tolist())

    @property
    def n_users(self) -> int:
        """Number of unique users."""
        return len(self.unique_users)

    @property
    def n_items(self) -> int:
        """Number of unique items."""
        return len(self.unique_items)

    @property
    def n_interactions(self) -> int:
        """Number of interactions."""
        return len(self.df)

    @property
    def sparsity(self) -> float:
        """Dataset sparsity (1 - density)."""
        total_possible = self.n_users * self.n_items
        return 1.0 - (self.n_interactions / total_possible)

    def get_user_items(self, user_id: int) -> List[int]:
        """Get items interacted by a specific user."""
        return self.df[self.df[self.user_col] == user_id][self.item_col].tolist()

    def get_item_users(self, item_id: int) -> List[int]:
        """Get users who interacted with a specific item."""
        return self.df[self.df[self.item_col] == item_id][self.user_col].tolist()

    def get_user_ratings(self, user_id: int) -> Dict[int, float]:
        """Get ratings given by a specific user."""
        user_data = self.df[self.df[self.user_col] == user_id]
        return dict(zip(user_data[self.item_col], user_data[self.rating_col]))

    def get_user_item_matrix(self) -> np.ndarray:
        """Get user-item interaction matrix."""
        matrix = np.zeros((self.n_users, self.n_items))
        
        for _, row in self.df.iterrows():
            user_idx = self.user_to_idx[row[self.user_col]]
            item_idx = self.item_to_idx[row[self.item_col]]
            matrix[user_idx, item_idx] = row[self.rating_col]
        
        return matrix

    def split_train_test(
        self, test_ratio: float = 0.2, random_state: Optional[int] = None
    ) -> Tuple["Dataset", "Dataset"]:
        """Split dataset into train and test sets."""
        if random_state is not None:
            np.random.seed(random_state)

        # Shuffle the dataframe
        df_shuffled = self.df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        # Split
        n_test = int(len(df_shuffled) * test_ratio)
        train_df = df_shuffled.iloc[n_test:].reset_index(drop=True)
        test_df = df_shuffled.iloc[:n_test].reset_index(drop=True)
        
        # Create new datasets
        train_dataset = Dataset(
            train_df, 
            rating_range=self.rating_range,
            user_col=self.user_col,
            item_col=self.item_col,
            rating_col=self.rating_col
        )
        
        test_dataset = Dataset(
            test_df,
            rating_range=self.rating_range, 
            user_col=self.user_col,
            item_col=self.item_col,
            rating_col=self.rating_col
        )
        
        return train_dataset, test_dataset

    def head(self, n: int = 5) -> pd.DataFrame:
        """Show first n rows of the dataset."""
        return self.df.head(n)

    def info(self):
        """Print dataset information."""
        print(f"Dataset Info:")
        print(f"  Users: {self.n_users}")
        print(f"  Items: {self.n_items}")
        print(f"  Interactions: {self.n_interactions}")
        print(f"  Sparsity: {self.sparsity:.2%}")
        print(f"  Rating range: {self.rating_range}")
        
        # Show rating statistics
        ratings = self.df[self.rating_col]
        print(f"\nRating statistics:")
        print(f"  mean: {ratings.mean():.3f}")
        print(f"  std: {ratings.std():.3f}")
        print(f"  min: {ratings.min():.3f}")
        print(f"  max: {ratings.max():.3f}")
        print(f"  median: {ratings.median():.3f}")

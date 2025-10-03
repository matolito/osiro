"""Evaluation metrics for recommender systems."""

from typing import List, Dict, Tuple, Optional
import numpy as np
from ..models.base import BaseModel
from ..data.dataset import Dataset


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Square Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        MAE value
    """
    return np.mean(np.abs(y_true - y_pred))


def precision_at_k(
    recommendations: List[Tuple[int, float]], 
    relevant_items: set, 
    k: int
) -> float:
    """Calculate Precision@K.
    
    Args:
        recommendations: List of (item_id, score) tuples
        relevant_items: Set of relevant item IDs
        k: Number of top recommendations to consider
        
    Returns:
        Precision@K value
    """
    if k == 0 or not recommendations:
        return 0.0
    
    top_k_items = [item_id for item_id, _ in recommendations[:k]]
    relevant_in_top_k = sum(1 for item_id in top_k_items if item_id in relevant_items)
    
    return relevant_in_top_k / min(k, len(recommendations))


def recall_at_k(
    recommendations: List[Tuple[int, float]], 
    relevant_items: set, 
    k: int
) -> float:
    """Calculate Recall@K.
    
    Args:
        recommendations: List of (item_id, score) tuples
        relevant_items: Set of relevant item IDs
        k: Number of top recommendations to consider
        
    Returns:
        Recall@K value
    """
    if not relevant_items or not recommendations:
        return 0.0
    
    top_k_items = [item_id for item_id, _ in recommendations[:k]]
    relevant_in_top_k = sum(1 for item_id in top_k_items if item_id in relevant_items)
    
    return relevant_in_top_k / len(relevant_items)


def ndcg_at_k(
    recommendations: List[Tuple[int, float]], 
    relevant_items: set, 
    k: int
) -> float:
    """Calculate Normalized Discounted Cumulative Gain@K.
    
    Args:
        recommendations: List of (item_id, score) tuples
        relevant_items: Set of relevant item IDs
        k: Number of top recommendations to consider
        
    Returns:
        NDCG@K value
    """
    if k == 0 or not recommendations:
        return 0.0
    
    # Calculate DCG
    dcg = 0.0
    for i, (item_id, _) in enumerate(recommendations[:k]):
        if item_id in relevant_items:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
    
    # Calculate IDCG (ideal DCG)
    idcg = 0.0
    for i in range(min(k, len(relevant_items))):
        idcg += 1.0 / np.log2(i + 2)
    
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_ranking_metrics(
    model: BaseModel,
    test_dataset: Dataset,
    metrics: List[str],
    k_values: List[int] = [5, 10, 20],
    rating_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate ranking-based metrics for a recommender model.
    
    Args:
        model: Fitted recommender model
        test_dataset: Test dataset
        metrics: List of metric names to compute (e.g., ['precision', 'recall', 'ndcg'])
        k_values: List of k values for ranking metrics
        rating_threshold: Threshold for considering items as relevant (if None, all test items are relevant)
        
    Returns:
        Dictionary with evaluation metrics
        
    Example:
        >>> results = evaluate_ranking_metrics(
        ...     model=my_model,
        ...     test_dataset=test_data,
        ...     metrics=['precision', 'recall', 'ndcg'],
        ...     k_values=[5, 10, 20]
        ... )
    """
    if not model.is_fitted:
        raise ValueError("Model must be fitted before evaluation")
    
    # Available ranking metrics
    metric_functions = {
        'precision': precision_at_k,
        'recall': recall_at_k,
        'ndcg': ndcg_at_k,
    }
    
    # Validate metrics
    for metric in metrics:
        if metric not in metric_functions:
            raise ValueError(f"Unknown ranking metric: {metric}. Available: {list(metric_functions.keys())}")
    
    results = {}
    test_users = test_dataset.unique_users
    
    # For each k value, calculate requested metrics
    for k in k_values:
        # Initialize metric collectors
        metric_values = {metric: [] for metric in metrics}
        
        for user_id in test_users:
            # Get user's test items
            test_items = set(test_dataset.get_user_items(user_id))
            
            if not test_items:
                continue
            
            # Filter by rating threshold if provided
            if rating_threshold is not None:
                user_ratings = test_dataset.get_user_ratings(user_id)
                relevant_items = {item for item, rating in user_ratings.items() if rating >= rating_threshold}
            else:
                relevant_items = test_items
            
            if not relevant_items:
                continue
            
            # Get recommendations
            try:
                recommendations = model.recommend(user_id, n_recommendations=k, exclude_seen=True)
                
                # Calculate requested metrics
                for metric in metrics:
                    metric_func = metric_functions[metric]
                    metric_values[metric].append(metric_func(recommendations, relevant_items, k))
            except Exception:
                # Skip users that cause errors (e.g., cold start)
                continue
        
        # Store average metrics
        for metric in metrics:
            if metric_values[metric]:
                results[f'{metric}@{k}'] = np.mean(metric_values[metric])
    
    return results


def evaluate_rating_metrics(
    model: BaseModel,
    test_dataset: Dataset,
    metrics: List[str],
) -> Dict[str, float]:
    """Evaluate rating-based metrics for a recommender model.
    
    Args:
        model: Fitted recommender model
        test_dataset: Test dataset
        metrics: List of metric names to compute (e.g., ['rmse', 'mae'])
        
    Returns:
        Dictionary with evaluation metrics
        
    Example:
        >>> results = evaluate_rating_metrics(
        ...     model=my_model,
        ...     test_dataset=test_data,
        ...     metrics=['rmse', 'mae']
        ... )
    """
    if not model.is_fitted:
        raise ValueError("Model must be fitted before evaluation")
    
    # Available rating metrics
    metric_functions = {
        'rmse': rmse,
        'mae': mae,
    }
    
    # Validate metrics
    for metric in metrics:
        if metric not in metric_functions:
            raise ValueError(f"Unknown rating metric: {metric}. Available: {list(metric_functions.keys())}")
    
    # Collect predictions
    y_true = []
    y_pred = []
    
    for _, row in test_dataset.df.iterrows():
        user_id = row[test_dataset.user_col]
        item_id = row[test_dataset.item_col]
        true_rating = row[test_dataset.rating_col]
        
        try:
            pred_rating = model.predict(user_id, item_id)
            y_true.append(true_rating)
            y_pred.append(pred_rating)
        except Exception:
            continue
    
    results = {}
    
    if y_true:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Calculate requested metrics
        for metric in metrics:
            metric_func = metric_functions[metric]
            results[metric] = metric_func(y_true, y_pred)
    
    return results


def evaluate_model(
    model: BaseModel,
    test_dataset: Dataset,
    k_values: List[int] = [5, 10, 20],
    rating_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate a recommender model on a test dataset (all metrics).
    
    This is a convenience function that computes both ranking and rating metrics.
    For more control, use evaluate_ranking_metrics() and evaluate_rating_metrics() separately.
    
    Args:
        model: Fitted recommender model
        test_dataset: Test dataset
        k_values: List of k values for ranking metrics
        rating_threshold: Threshold for considering items as relevant (if None, all test items are relevant)
        
    Returns:
        Dictionary with evaluation metrics
    """
    results = {}
    
    # Evaluate ranking metrics
    ranking_results = evaluate_ranking_metrics(
        model=model,
        test_dataset=test_dataset,
        metrics=['precision', 'recall', 'ndcg'],
        k_values=k_values,
        rating_threshold=rating_threshold
    )
    results.update(ranking_results)
    
    # Evaluate rating metrics
    rating_results = evaluate_rating_metrics(
        model=model,
        test_dataset=test_dataset,
        metrics=['rmse', 'mae']
    )
    results.update(rating_results)
    
    return results
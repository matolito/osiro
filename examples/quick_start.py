"""
Quick start example for Osiro.

This demonstrates the basic usage of the library with a simple synthetic dataset.

Usage:
    uv run python examples/quick_start.py
"""

import pandas as pd
import sys
from pathlib import Path

from osiro.data import Dataset
from osiro.models import RandomModel, MostPopularModel
from osiro.evaluation import evaluate_model



def main():
    print("Osiro - Quick Start Example")
    print("=" * 60)
    
    # Create a simple dataset
    print("\n1. Creating synthetic dataset...")
    df = pd.DataFrame({
        'user_id': [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        'item_id': [1, 2, 3, 1, 3, 4, 2, 3, 1, 5, 2, 4, 3, 5, 1, 4],
        'rating': [5, 4, 3, 5, 4, 5, 4, 5, 3, 4, 5, 3, 4, 5, 5, 4]
    })
    
    dataset = Dataset(df, rating_range=(1, 5))
    print("   ✓ Dataset created")
    
    # Show dataset info
    print("\n2. Dataset Information:")
    dataset.info()
    
    # Split dataset
    print("\n3. Splitting dataset (80% train, 20% test)...")
    train, test = dataset.split_train_test(test_ratio=0.2, random_state=42)
    print(f"   Training: {train.n_interactions} interactions")
    print(f"   Test: {test.n_interactions} interactions")
    
    # Train models
    print("\n4. Training models...")
    
    # Random model
    random_model = RandomModel(random_state=42)
    random_model.fit(train)
    print("   ✓ Random model trained")
    
    # Most popular model (by count)
    popular_model = MostPopularModel(popularity_metric='count')
    popular_model.fit(train)
    print("   ✓ Most Popular model trained")
    
    # Generate recommendations for user 1
    print("\n5. Generating recommendations for User 1...")
    
    print("\n   Random Model:")
    random_recs = random_model.recommend(1, n_recommendations=5)
    for i, (item_id, score) in enumerate(random_recs, 1):
        print(f"     {i}. Item {item_id} - Score: {score:.3f}")
    
    print("\n   Most Popular Model:")
    popular_recs = popular_model.recommend(1, n_recommendations=5)
    for i, (item_id, score) in enumerate(popular_recs, 1):
        print(f"     {i}. Item {item_id} - Score: {score:.0f} interactions")
    
    # Evaluate models
    print("\n6. Evaluating models on test set...")
    
    print("\n   Random Model:")
    random_results = evaluate_model(random_model, test, k_values=[3, 5])
    for metric, value in sorted(random_results.items()):
        print(f"     {metric}: {value:.4f}")
    
    print("\n   Most Popular Model:")
    popular_results = evaluate_model(popular_model, test, k_values=[3, 5])
    for metric, value in sorted(popular_results.items()):
        print(f"     {metric}: {value:.4f}")
    
    print("\n" + "=" * 60)
    print("Quick start completed successfully!")
    print("\nNext steps:")
    print("  - Try with MovieLens datasets: python examples/test_movielens.py")
    print("  - Read the README.md for more examples")
    print("  - Create your own custom models by extending BaseModel")
    print("=" * 60)


if __name__ == "__main__":
    main()


"""Test script for OSIRO library using MovieLens datasets.

This script downloads, processes, and evaluates the library on MovieLens 100K and 1M datasets.

Usage:
    python test_movielens.py
"""

import os
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd
import numpy as np

from osiro.data.dataset import Dataset
from osiro.models.random import RandomModel
from osiro.models.most_popular import MostPopularModel
from osiro.evaluation.metrics import evaluate_model


def download_and_extract(url: str, download_dir: Path, extract_dir: Path):
    """Download and extract a dataset zip file.
    
    Args:
        url: URL to download from
        download_dir: Directory to save the zip file
        extract_dir: Directory to extract files to
    """
    # Create directories if they don't exist
    download_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    # Download file
    filename = url.split('/')[-1]
    zip_path = download_dir / filename
    
    if not zip_path.exists():
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, zip_path)
        print(f"✓ Downloaded to {zip_path}")
    else:
        print(f"✓ File {filename} already exists, skipping download.")
    
    # Extract zip file
    print(f"Extracting {filename}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print(f"✓ Extracted to {extract_dir}")


def load_movielens_100k(data_dir: Path) -> pd.DataFrame:
    """Load MovieLens 100K dataset.
    
    Args:
        data_dir: Directory containing the extracted dataset
        
    Returns:
        DataFrame with user_id, item_id, rating columns
    """
    # MovieLens 100K uses tab-separated values
    ratings_path = data_dir / 'ml-100k' / 'u.data'
    
    df = pd.read_csv(
        ratings_path,
        sep='\t',
        names=['user_id', 'item_id', 'rating', 'timestamp'],
        engine='python'
    )
    
    # Drop timestamp column
    df = df[['user_id', 'item_id', 'rating']]
    
    return df


def load_movielens_1m(data_dir: Path) -> pd.DataFrame:
    """Load MovieLens 1M dataset.
    
    Args:
        data_dir: Directory containing the extracted dataset
        
    Returns:
        DataFrame with user_id, item_id, rating columns
    """
    # MovieLens 1M uses :: as separator
    ratings_path = data_dir / 'ml-1m' / 'ratings.dat'
    
    df = pd.read_csv(
        ratings_path,
        sep='::',
        names=['user_id', 'item_id', 'rating', 'timestamp'],
        engine='python'
    )
    
    # Drop timestamp column
    df = df[['user_id', 'item_id', 'rating']]
    
    return df


def test_dataset(dataset_name: str, df: pd.DataFrame, test_ratio: float = 0.2):
    """Test models on a dataset.
    
    Args:
        dataset_name: Name of the dataset for display
        df: DataFrame with ratings
        test_ratio: Ratio of data to use for testing
    """
    print(f"\n{'='*80}")
    print(f"Testing on {dataset_name}")
    print(f"{'='*80}\n")
    
    # Create dataset
    print("Creating dataset...")
    dataset = Dataset(df, rating_range=(1.0, 5.0))
    dataset.info()
    
    # Split train/test
    print(f"\nSplitting dataset (test_ratio={test_ratio})...")
    train_dataset, test_dataset = dataset.split_train_test(
        test_ratio=test_ratio, 
        random_state=42
    )
    
    print(f"Train interactions: {train_dataset.n_interactions}")
    print(f"Test interactions: {test_dataset.n_interactions}")
    
    # Define models to test
    models = {
        'Random': RandomModel(random_state=42),
        'MostPopular': MostPopularModel()
    }
    
    # Test each model
    for model_name, model in models.items():
        print(f"\n{'-'*80}")
        print(f"Model: {model_name}")
        print(f"{'-'*80}")
        
        # Fit model
        print(f"Fitting {model_name} model...")
        model.fit(train_dataset)
        print("✓ Model fitted successfully!")
        
        # Evaluate model
        print(f"\nEvaluating {model_name} model...")
        results = evaluate_model(
            model=model,
            test_dataset=test_dataset,
            k_values=[5, 10, 20],
            rating_threshold=4.0  # Consider ratings >= 4.0 as relevant
        )
        
        # Print results
        print(f"\nResults for {model_name}:")
        print(f"  Rating Prediction Metrics:")
        if 'rmse' in results:
            print(f"    RMSE: {results['rmse']:.4f}")
        if 'mae' in results:
            print(f"    MAE:  {results['mae']:.4f}")
        
        print(f"\n  Ranking Metrics:")
        for k in [5, 10, 20]:
            print(f"    @ k={k}:")
            if f'precision@{k}' in results:
                print(f"      Precision: {results[f'precision@{k}']:.4f}")
            if f'recall@{k}' in results:
                print(f"      Recall:    {results[f'recall@{k}']:.4f}")
            if f'ndcg@{k}' in results:
                print(f"      NDCG:      {results[f'ndcg@{k}']:.4f}")
        
        # Generate sample recommendations
        print(f"\n  Sample Recommendations (User ID 1, k=10):")
        try:
            recommendations = model.recommend(user_id=1, n_recommendations=10, exclude_seen=True)
            for i, (item_id, score) in enumerate(recommendations[:5], 1):
                print(f"    {i}. Item {item_id}: {score:.4f}")
            if len(recommendations) > 5:
                print(f"    ... and {len(recommendations) - 5} more")
        except Exception as e:
            print(f"    Error generating recommendations: {e}")


def main():
    """Main function to run all tests."""
    # Setup paths
    project_dir = Path(__file__).parent.parent
    print(project_dir)
    data_dir = project_dir / 'examples' / 'datasets' / 'movielens'
    print(data_dir)
    download_dir = data_dir / 'downloads'
    extract_dir = data_dir
    
    # MovieLens dataset URLs
    datasets = {
        'MovieLens 100K': 'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
        'MovieLens 1M': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'
    }
    
    print("="*80)
    print("OSIRO Library Test - MovieLens Datasets")
    print("="*80)
    
    # Download and test MovieLens 100K
    print("\n[1/2] Processing MovieLens 100K...")
    try:
        download_and_extract(
            datasets['MovieLens 100K'],
            download_dir,
            extract_dir
        )
        df_100k = load_movielens_100k(extract_dir)
        test_dataset('MovieLens 100K', df_100k, test_ratio=0.2)
    except Exception as e:
        print(f"❌ Error processing MovieLens 100K: {e}")
        import traceback
        traceback.print_exc()
    
    # Download and test MovieLens 1M
    print("\n[2/2] Processing MovieLens 1M...")
    try:
        download_and_extract(
            datasets['MovieLens 1M'],
            download_dir,
            extract_dir
        )
        df_1m = load_movielens_1m(extract_dir)
        test_dataset('MovieLens 1M', df_1m, test_ratio=0.2)
    except Exception as e:
        print(f"❌ Error processing MovieLens 1M: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("✓ Testing Complete!")
    print("="*80)
    print(f"\nDatasets stored in: {data_dir}")
    print("\nTo clean up downloaded data, run: rm -rf movielens_data/")


if __name__ == "__main__":
    main()


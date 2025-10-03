"""Script to download, extract, and prepare MovieLens datasets.

This script handles the data preparation pipeline for MovieLens 100K and 1M datasets.
It downloads the datasets, extracts them, and provides functions to load them into DataFrames.

Usage:
    python prepare_movielens_data.py
"""

import os
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd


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


def main():
    """Main function to download and prepare MovieLens datasets."""
    # Setup paths
    project_dir = Path(__file__).parent.parent
    data_dir = project_dir / 'examples' / 'datasets' / 'movielens'
    download_dir = data_dir / 'downloads'
    extract_dir = data_dir
    
    # MovieLens dataset URLs
    datasets = {
        'MovieLens 100K': 'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
        'MovieLens 1M': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'
    }
    
    print("="*80)
    print("OSIRO Library - MovieLens Data Preparation")
    print("="*80)
    
    # Download and load MovieLens 100K
    print("\n[1/2] Processing MovieLens 100K...")
    try:
        download_and_extract(
            datasets['MovieLens 100K'],
            download_dir,
            extract_dir
        )
        df_100k = load_movielens_100k(extract_dir)
        print(f"✓ Loaded MovieLens 100K: {len(df_100k)} ratings")
        print(f"  - Users: {df_100k['user_id'].nunique()}")
        print(f"  - Items: {df_100k['item_id'].nunique()}")
    except Exception as e:
        print(f"❌ Error processing MovieLens 100K: {e}")
        import traceback
        traceback.print_exc()
    
    # Download and load MovieLens 1M
    print("\n[2/2] Processing MovieLens 1M...")
    try:
        download_and_extract(
            datasets['MovieLens 1M'],
            download_dir,
            extract_dir
        )
        df_1m = load_movielens_1m(extract_dir)
        print(f"✓ Loaded MovieLens 1M: {len(df_1m)} ratings")
        print(f"  - Users: {df_1m['user_id'].nunique()}")
        print(f"  - Items: {df_1m['item_id'].nunique()}")
    except Exception as e:
        print(f"❌ Error processing MovieLens 1M: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("✓ Data Preparation Complete!")
    print("="*80)
    print(f"\nDatasets stored in: {data_dir}")
    print("\nTo clean up downloaded data, run: rm -rf {data_dir}/downloads")
    
    return df_100k, df_1m


if __name__ == "__main__":
    main()


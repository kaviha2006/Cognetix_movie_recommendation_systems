import pandas as pd
import numpy as np
import os

def load_data(data_path):
    """
    Loads ratings and movies datasets.
    
    Args:
        data_path (str): Path to the data directory.
        
    Returns:
        tuple: (ratings_df, movies_df)
    """
    ratings_path = os.path.join(data_path, 'ratings.csv')
    movies_path = os.path.join(data_path, 'movies.csv')
    
    if not os.path.exists(ratings_path) or not os.path.exists(movies_path):
        raise FileNotFoundError("Dataset files not found. Please ensure 'ratings.csv' and 'movies.csv' are in the data directory.")

    # Using 'engine="python"' to avoid potential C parser errors with some datasets, though usually C is faster.
    # Specifying dtypes for memory optimization is a good practice for large datasets (MovieLens 20M is large).
    # ratings: userId (int), movieId (int), rating (float), timestamp (int)
    # movies: movieId (int), title (str), genres (str)
    
    print("Loading ratings data...")
    ratings = pd.read_csv(ratings_path)
    
    print("Loading movies data...")
    movies = pd.read_csv(movies_path)
    
    return ratings, movies

def clean_data(ratings, movies):
    """
    Performs data cleaning on ratings and movies dataframes.
    
    1. Removes duplicates.
    2. Handles missing values.
    3. Converts timestamps.
    """
    print("\n--- Data Cleaning Started ---")
    
    # 1. Deduplication
    initial_ratings_count = len(ratings)
    ratings.drop_duplicates(subset=['userId', 'movieId'], inplace=True)
    print(f"Removed {initial_ratings_count - len(ratings)} duplicate ratings.")
    
    # 2. Missing Values
    if ratings.isnull().sum().sum() > 0:
        print("Handling missing values in ratings...")
        ratings.dropna(inplace=True)
        
    if movies.isnull().sum().sum() > 0:
        print("Handling missing values in movies...")
        movies.dropna(inplace=True)

    # 3. Timestamp Conversion
    print("Converting timestamps to datetime...")
    ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
    
    print("--- Data Cleaning Completed ---\n")
    return ratings, movies

def get_data_stats(df, name="Dataset"):
    """
    Returns basic statistics of the dataframe.
    """
    print(f"\nStats for {name}:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("-" * 30)
    print(df.head())
    print("-" * 30)
    print(df.info())
    print("-" * 30)

if __name__ == "__main__":
    # Test script
    DATA_DIR = r"../data" # Relative path assumes running from src/
    
    try:
    # Adjust path if running directly from project root or src
        if os.path.exists("data"):
             DATA_DIR = "data"
        elif not os.path.exists(DATA_DIR):
             # Fallback or error
             print(f"Warning: 'data' directory not found at {DATA_DIR} or ./data")
             
        ratings_df, movies_df = load_data(DATA_DIR)
        get_data_stats(ratings_df, "Ratings")
        get_data_stats(movies_df, "Movies")
        
        ratings_df, movies_df = clean_data(ratings_df, movies_df)
        
        print("Final verification:")
        print(ratings_df.dtypes)
        
    except Exception as e:
        print(f"Error: {e}")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def merge_data(ratings, movies):
    """
    Merges ratings and movies dataframes.
    
    Args:
        ratings (pd.DataFrame): Cleaned ratings data.
        movies (pd.DataFrame): Movies data.
        
    Returns:
        pd.DataFrame: Merged master dataframe.
    """
    print("Merging ratings and movies...")
    master_df = pd.merge(ratings, movies, on='movieId', how='inner')
    print(f"Merged dataframe shape: {master_df.shape}")
    return master_df

def plot_rating_distribution(df, save_path=None):
    plt.figure(figsize=(8, 5))
    sns.countplot(x='rating', data=df, palette='viridis')
    plt.title('Distribution of Movie Ratings')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    if save_path:
        plt.savefig(os.path.join(save_path, 'rating_distribution.png'))
        print(f"Saved rating_distribution.png to {save_path}")
    else:
        plt.show()
    plt.close()

def plot_ratings_per_user(df, save_path=None):
    ratings_per_user = df.groupby('userId')['rating'].count()
    plt.figure(figsize=(10, 5))
    sns.histplot(ratings_per_user, bins=50, kde=True, color='blue')
    plt.title('Number of Ratings per User')
    plt.xlabel('Number of Ratings')
    plt.ylabel('Count of Users')
    if save_path:
        plt.savefig(os.path.join(save_path, 'ratings_per_user.png'))
    else:
        plt.show()
    plt.close()

def plot_ratings_per_movie(df, save_path=None):
    ratings_per_movie = df.groupby('movieId')['rating'].count()
    plt.figure(figsize=(10, 5))
    sns.histplot(ratings_per_movie, bins=50, kde=True, color='orange')
    plt.title('Number of Ratings per Movie')
    plt.xlabel('Number of Ratings')
    plt.ylabel('Count of Movies')
    if save_path:
        plt.savefig(os.path.join(save_path, 'ratings_per_movie.png'))
    else:
        plt.show()
    plt.close()

def plot_top_rated_movies(df, n=10, save_path=None):
    top_movies = df.groupby('title')['rating'].count().sort_values(ascending=False).head(n)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_movies.values, y=top_movies.index, palette='magma')
    plt.title(f'Top {n} Most Rated Movies')
    plt.xlabel('Number of Ratings')
    plt.ylabel('Movie Title')
    if save_path:
        plt.savefig(os.path.join(save_path, 'top_rated_movies.png'))
    else:
        plt.show()
    plt.close()

def plot_genre_popularity(df, save_path=None):
    # Genres are pipe-separated, e.g., "Adventure|Animation|Children"
    # We need to explode them
    genres = df['genres'].str.split('|').explode()
    genre_counts = genres.value_counts()
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x=genre_counts.values, y=genre_counts.index, palette='coolwarm')
    plt.title('Most Popular Genres')
    plt.xlabel('Count')
    plt.ylabel('Genre')
    if save_path:
        plt.savefig(os.path.join(save_path, 'genre_popularity.png'))
    else:
        plt.show()
    plt.close()

if __name__ == "__main__":
    # Test execution
    from data_cleaning import load_data, clean_data
    DATA_DIR = "../data"
    if os.path.exists("data"):
        DATA_DIR = "data"
    
    try:
        ratings, movies = load_data(DATA_DIR)
        ratings, movies = clean_data(ratings, movies) # Ensure clean before merge
        
        master_df = merge_data(ratings, movies)
        
        # Create a plots directory if it doesn't exist
        PLOTS_DIR = "plots"
        if not os.path.exists(PLOTS_DIR):
            os.makedirs(PLOTS_DIR)
            
        print("Generating plots...")
        plot_rating_distribution(master_df, PLOTS_DIR)
        plot_ratings_per_user(master_df, PLOTS_DIR)
        plot_ratings_per_movie(master_df, PLOTS_DIR)
        plot_top_rated_movies(master_df, n=10, save_path=PLOTS_DIR)
        plot_genre_popularity(master_df, save_path=PLOTS_DIR)
        print("EDA Completed.")
        
    except Exception as e:
        print(f"Error: {e}")

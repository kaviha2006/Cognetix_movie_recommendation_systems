import pandas as pd
import numpy as np
import sys
import os

# Add current directory to path if running as script
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from collaborative_filtering import CollaborativeFiltering
from content_based import ContentBasedFiltering
from matrix_factorization import MatrixFactorization
from cold_start import ColdStartRecommender
from data_cleaning import load_data, clean_data

class HybridRecommender:
    def __init__(self, ratings, movies):
        self.ratings = ratings
        self.movies = movies
        
        # Initialize Sub-Models
        self.cf_model = CollaborativeFiltering(ratings, movies)
        self.cb_model = ContentBasedFiltering(movies)
        self.svd_model = MatrixFactorization(ratings)
        self.cold_start_model = ColdStartRecommender(movies, ratings)
        
        # Standard Weights
        self.weights = {
            'svd': 0.5,
            'cf': 0.3, # User/Item Hybrid
            'cb': 0.2
        }

    def fit(self):
        """
        Trains all models.
        """
        print("Training Hybrid System...")
        
        print("[1/4] User-Item Matrix...")
        self.cf_model.create_user_item_matrix()
        self.cf_model.train_user_based_model()
        # Item-based might be too heavy for full Hybrid on-the-fly, fitting only if needed or offline.
        # self.cf_model.train_item_based_model() 
        
        print("[2/4] Content-Based TF-IDF...")
        self.cb_model.fit()
        
        print("[3/4] SVD Matrix Factorization...")
        self.svd_model.train_svd()
        
        print("[4/4] Cold Start Popularity...")
        self.cold_start_model.compute_popularity() # Already done in init but good to be explicit
        
        print("Hybrid Training Complete.")

    def recommend(self, user_id=None, distinct_genres=None, n=10):
        """
        Main recommendation function.
        Returns list of dicts: {'title': str, 'genres': str, 'score': float, 'explanation': str}
        """
        # Case 1: New User / Cold Start
        if user_id is None or user_id not in self.ratings['userId'].unique():
            print("User not found or ID not provided. Using Cold-Start Strategy.")
            if distinct_genres:
                titles = self.cold_start_model.recommend_by_genre(distinct_genres, n)
                return [{'title': t, 'genres': 'N/A', 'score': 'N/A', 'explanation': f'Popular in {distinct_genres}'} for t in titles]
            else:
                 titles = self.cold_start_model.recommend_popularity_based(n)
                 return [{'title': t, 'genres': 'N/A', 'score': 'N/A', 'explanation': 'Most Popular Movies'} for t in titles]

        # Case 2: Existing User - Hybrid Approach
        candidates = {} # Map movieId -> explanation
        
        # 1. CF Candidates
        cf_recs_titles = self.cf_model.recommend_user_based(user_id)
        # Map titles back to IDs
        cf_ids = self.movies[self.movies['title'].isin(cf_recs_titles)]['movieId'].tolist()
        for mid in cf_ids:
            candidates[mid] = "Based on similar users"
        
        # 2. Content Candidates
        user_hist = self.ratings[self.ratings['userId'] == user_id]
        if not user_hist.empty:
            top_movie_id = user_hist.sort_values('rating', ascending=False).iloc[0]['movieId']
            top_movie_title = self.movies[self.movies['movieId'] == top_movie_id]['title'].iloc[0]
            cb_recs_titles = self.cb_model.recommend(top_movie_title, n_recommendations=5)
            
            if isinstance(cb_recs_titles, list):
                 cb_ids = self.movies[self.movies['title'].isin(cb_recs_titles)]['movieId'].tolist()
                 for mid in cb_ids:
                     candidates[mid] = f"Because you watched '{top_movie_title}'"
        
        # 3. Popularity fallback if needed
        if len(candidates) < n:
             pop_ids = self.cold_start_model.popular_movies[:n]
             for mid in pop_ids:
                 if mid not in candidates:
                     candidates[mid] = "Popular on Platform"
             
        # Normalize and Score Candidates using SVD
        scored_candidates = []
        for mid, explanation in candidates.items():
            # Predict Rating
            # New Sklearn-based SVD wrapper has .predict(uid, mid) method directly
            pred = self.svd_model.predict(user_id, mid)
            scored_candidates.append({'movieId': mid, 'score': pred, 'explanation': explanation})
            
        scored_candidates.sort(key=lambda x: x['score'], reverse=True)
        top_items = scored_candidates[:n]
        
        results = []
        for item in top_items:
            movie_info = self.movies[self.movies['movieId'] == item['movieId']].iloc[0]
            results.append({
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'score': round(item['score'], 2),
                'explanation': item['explanation']
            })
            
        return results

if __name__ == "__main__":
    DATA_DIR = "../data"
    if os.path.exists("data"): DATA_DIR = "data"
    
    ratings, movies = load_data(DATA_DIR)
    
    # Filter for demo
    ratings_small = ratings.sample(n=100000, random_state=42)
    
    hybrid = HybridRecommender(ratings_small, movies)
    hybrid.fit()
    
    test_user = ratings_small['userId'].iloc[0]
    print(f"\nHybrid Recommendations for User {test_user}:")
    print(hybrid.recommend(user_id=test_user))
    
    print("\nCold Start Recommendations (Action):")
    print(hybrid.recommend(user_id=-1, distinct_genres=['Action']))

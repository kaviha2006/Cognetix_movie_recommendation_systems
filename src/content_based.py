import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import sys
import os

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from data_cleaning import load_data

class ContentBasedFiltering:
    def __init__(self, movies_df):
        self.movies = movies_df
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None

    def fit(self):
        """
        Computes TF-IDF matrix and Cosine Similarity matrix on genres.
        """
        print("Computing TF-IDF matrix...")
        # Replace pipes with spaces for TF-IDF
        self.movies['genres_str'] = self.movies['genres'].str.replace('|', ' ')
        
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.movies['genres_str'])
        
        print(f"TF-IDF Matrix Shape: {self.tfidf_matrix.shape}")
        
        # Compute Cosine Similarity
        # Note: For 27,000 movies, 27k * 27k matrix is large (729M floats ~ 5GB RAM).
        # We might need to compute on the fly or restrict to top popular movies for the app.
        # Check if we can hold it in memory. If not, we use nearest neighbors.
        # Let's try linear_kernel which is efficient.
        
        print("Computing Cosine Similarity Matrix...")
        try:
             self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        except MemoryError:
             print("MemoryError: Matrix too large. Switching to On-Demand correlation.")
             self.cosine_sim = None
        
        # Reverse mapping of indices
        self.indices = pd.Series(self.movies.index, index=self.movies['title']).drop_duplicates()

    def recommend(self, title, n_recommendations=10):
        """
        Recommends movies based on content similarity.
        """
        if title not in self.indices:
            return "Movie not found"

        idx = self.indices[title]
        
        if self.cosine_sim is not None:
            sim_scores = list(enumerate(self.cosine_sim[idx]))
        else:
            # On-demand calculation if matrix was too big
            cosine_sim_vector = linear_kernel(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
            sim_scores = list(enumerate(cosine_sim_vector))

        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:n_recommendations+1]
        
        movie_indices = [i[0] for i in sim_scores]
        return self.movies['title'].iloc[movie_indices].tolist()

if __name__ == "__main__":
    DATA_DIR = "../data"
    if os.path.exists("data"): DATA_DIR = "data"
    
    print("Loading Data for Content-Based...")
    ratings, movies = load_data(DATA_DIR)
    
    # Filter for speed/memory if needed
    # movies = movies.sample(10000, random_state=42) 
    
    cb = ContentBasedFiltering(movies)
    cb.fit()
    
    test_movie = movies.iloc[0]['title']
    print(f"Content-Based Recommendations for '{test_movie}':")
    print(cb.recommend(test_movie))

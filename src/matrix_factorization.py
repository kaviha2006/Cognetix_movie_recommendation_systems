import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import joblib
import sys
import os

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from data_cleaning import load_data

class MatrixFactorization:
    def __init__(self, ratings_df, n_components=20):
        self.ratings_df = ratings_df
        self.n_components = n_components
        self.model = None
        self.user_features = None # U matrix
        self.item_features = None # Sigma * Vt matrix components
        self.user_mapper = {}
        self.item_mapper = {}
        self.inverse_user_mapper = {}
        self.inverse_item_mapper = {}

    def prepare_data(self):
        """
        Creates sparse matrix for Sklearn SVD.
        """
        print("Creating Sparse Matrix for SVD...")
        
        # Create mappers
        users = sorted(self.ratings_df['userId'].unique())
        movies = sorted(self.ratings_df['movieId'].unique())
        
        self.user_mapper = {u: i for i, u in enumerate(users)}
        self.item_mapper = {m: i for i, m in enumerate(movies)}
        
        self.inverse_user_mapper = {i: u for u, i in self.user_mapper.items()}
        self.inverse_item_mapper = {i: m for m, i in self.item_mapper.items()}
        
        user_indices = self.ratings_df['userId'].map(self.user_mapper)
        movie_indices = self.ratings_df['movieId'].map(self.item_mapper)
        
        # Create CSR Matrix
        X = csr_matrix(
            (self.ratings_df['rating'], (user_indices, movie_indices)),
            shape=(len(users), len(movies))
        )
        return X

    def train_svd(self):
        """
        Trains TruncatedSVD (Sklearn).
        """
        X = self.prepare_data()
        
        print(f"Training TruncatedSVD (n_components={self.n_components})...")
        self.model = TruncatedSVD(n_components=self.n_components, random_state=42)
        self.user_features = self.model.fit_transform(X) # U * Sigma
        self.item_features = self.model.components_ # Vt
        
        print("SVD Training completed.")
        print(f"Explained Variance Ratio: {self.model.explained_variance_ratio_.sum()}")

    def predict(self, user_id, movie_id):
        """
        Predict rating dot product.
        """
        if user_id not in self.user_mapper or movie_id not in self.item_mapper:
            return 2.5 # Default average
        
        u_idx = self.user_mapper[user_id]
        m_idx = self.item_mapper[movie_id]
        
        # user_features[u_idx] is (1, n_components)
        # item_features[:, m_idx] is (n_components, 1) -- Wait, components is (n_comp, n_features)
        
        # Prediction = U . Vt
        # Specifically for one item: U[u] dot Vt[:, m]
        
        u_vec = self.user_features[u_idx]
        v_vec = self.item_features[:, m_idx]
        
        pred = np.dot(u_vec, v_vec)
        return pred

    def evaluate(self):
        """
        Simple evaluation on training data (Reconstruction Error) implicitly.
        For rigorous RMSE, we would need a holdout set and manual prediction loop,
        but for SVD class structure compatibility, we'll return a placeholder or simple metric.
        """
        return "N/A (Implicit Feedback SVD)"

    def recommend(self, user_id, movie_ids_to_predict, n_recommendations=10):
        # ... logic if needed ...
        pass
        
    def save_model(self, filepath='model.pkl'):
        # For sklearn, we pickle the whole class
        joblib.dump(self, filepath)

if __name__ == "__main__":
    DATA_DIR = "../data"
    if os.path.exists("data"): DATA_DIR = "data"
    
    ratings, movies = load_data(DATA_DIR)
    
    # Filter for demo
    ratings_small = ratings.sample(n=50000, random_state=42)
    
    mf = MatrixFactorization(ratings_small)
    mf.train_svd()
    
    test_user = ratings_small['userId'].iloc[0]
    test_movie = ratings_small['movieId'].iloc[0]
    
    print(f"Pred Rating: {mf.predict(test_user, test_movie)}")

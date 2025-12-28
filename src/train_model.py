import sys
import os
import joblib

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from data_cleaning import load_data
    from hybrid_model import HybridRecommender

def train_and_save():
    DATA_DIR = "../data"
    if os.path.exists("data"): DATA_DIR = "data"
    
    print("Loading Data...")
    ratings, movies = load_data(DATA_DIR)
    
    # Train on a substantial subset or full data
    # For user's machine, 20M might be heavy for memory dump (pickle).
    # We'll use a larger sample than the app.
    
    print("Training Hybrid Model...")
    subset_ratings = ratings.sample(n=200000, random_state=42)
    model = HybridRecommender(subset_ratings, movies)
    model.fit()
    
    print("Saving model to model.pkl...")
    # Saving specific components might be safer for versioning, but user asked for 'model.pkl'
    # Note: Pickling 'HybridRecommender' requires the class definition to be available when loading.
    
    # We will save the SVD inner model mostly, as that's the heavy part.
    # But joblib dump of the whole object is requested.
    joblib.dump(model, "model.pkl")
    print("Model saved successfully!")

if __name__ == "__main__":
    train_and_save()

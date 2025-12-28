import streamlit as st
import pandas as pd
import sys
import os
import joblib

# Add src to path robustly
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, "src")
if src_path not in sys.path:
    sys.path.append(src_path)

try:
    from data_cleaning import load_data
    from hybrid_model import HybridRecommender
except ImportError as e:
    st.error(f"Modules not found: {e}. Please ensure you are running from the project root and requirements are installed.")
    st.stop()

# Page Config
st.set_page_config(page_title="Movie Recommender System", layout="wide")

# Title
st.title("🎬 Intelligent Movie Recommendation System")
st.markdown("Returns personalized recommendations using Hybrid Filtering (SVD + Content + Collaborative).")

# Sidebar
st.sidebar.header("User Settings")

# Load Data (Cached)
@st.cache_data
def get_data():
    DATA_DIR = "data"
    if not os.path.exists(DATA_DIR):
        DATA_DIR = "../data" # Fallback
    ratings, movies = load_data(DATA_DIR)
    # Using a sample for speed in the app if necessary, but 20M is manageable for just lookups, 
    # but training SVD on 20M live is bad.
    # ideally we load a pre-trained model. We will implement "Train" button or load.
    return ratings, movies

try:
    ratings, movies = get_data()
    st.sidebar.success("Data Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Initialize/Load Model
# dealing with model persistence:
# For this demo, we can train on a small subset on startup or user request
@st.cache_resource
def get_model(_ratings, _movies):
    # To save time, we train on a smaller subset for the live demo
    # In production, load 'model.pkl'
    
    # Check if model exists
    # if os.path.exists("model.pkl"): return joblib.load("model.pkl")
    
    subset_ratings = _ratings.sample(n=50000, random_state=42)
    model = HybridRecommender(subset_ratings, _movies)
    model.fit()
    return model

if st.sidebar.button("Train/Reload Model"):
    st.cache_resource.clear()
    
model = get_model(ratings, movies)

# User Interface
user_type = st.radio("Are you a:", ("Existing User", "New User"))

if user_type == "Existing User":
    # User Selection
    # Get some valid user IDs
    valid_users = ratings['userId'].unique()[:100] # Show first 100 for dropdown
    user_id = st.selectbox("Select User ID", valid_users)
    
    # Show User History
    if st.checkbox("Show User History"):
        user_hist = ratings[ratings['userId'] == user_id].merge(movies, on='movieId').sort_values('rating', ascending=False)
        st.write(f"User {user_id} top rated movies:")
        st.dataframe(user_hist[['title', 'genres', 'rating']].head(5))

    if st.button("Get Recommendations"):
        with st.spinner("Generating Recommendations..."):
            recs = model.recommend(user_id=user_id, n=10)
            st.subheader(f"Top 10 Recommendations for User {user_id}")
            
            # Recs is a list of dicts
            for i, row in enumerate(recs):
                st.markdown(f"**{i+1}. {row['title']}** (Score: {row['score']})")
                st.caption(f"Genre: {row['genres']} | 💡 {row['explanation']}")
                st.markdown("---")
                
elif user_type == "New User":
    st.write("Welcome! select your favorite genres to get started.")
    all_genres = sorted(list(set(movies['genres'].str.split('|').explode())))
    selected_genres = st.multiselect("Select Genres", all_genres)
    
    if st.button("Get Recommendations"):
        if not selected_genres:
            st.warning("Please select at least one genre.")
        else:
            with st.spinner("Finding popular movies..."):
                recs_titles = model.cold_start_model.recommend_by_genre(selected_genres, n=10)
                st.subheader(f"Top Recommendations for {', '.join(selected_genres)}")
                
                for idx, item in enumerate(recs_titles):
                     # Cold start method now returns dicts too
                     title = item['title'] if isinstance(item, dict) else item
                     expl = item['explanation'] if isinstance(item, dict) else "Generic"
                     st.markdown(f"**{idx+1}. {title}**")
                     st.caption(f"💡 {expl}")

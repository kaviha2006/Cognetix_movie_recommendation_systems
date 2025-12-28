# Movie Recommendation System

A comprehensive, internship-ready Movie Recommendation System using the MovieLens 20M dataset. This project implements User-Based & Item-Based Collaborative Filtering, Content-Based Filtering, SVD Matrix Factorization, and a Hybrid Model, serving recommendations via a Streamlit Web App.

## 📂 Project Structure
```
movie_recommendation_system/
│
├── data/
│   ├── ratings.csv
│   └── movies.csv
│
├── notebooks/
│   └── eda.ipynb              # Exploratory Data Analysis
│
├── src/
│   ├── data_cleaning.py       # Data Loading & Cleaning
│   ├── eda.py                 # EDA Utility Functions
│   ├── collaborative_filtering.py # User/Item-Based KNN
│   ├── content_based.py       # TF-IDF & Cosine Similarity
│   ├── matrix_factorization.py # SVD using Surprise
│   ├── hybrid_model.py        # Weighted Hybrid, Explainability
│   ├── evaluation.py          # Ranking Metrics (NDCG, Recall)
│   └── cold_start.py          # Cold Start Handling
│   
├── app.py                     # Streamlit Web Application
├── requirements.txt           # Dependencies
└── README.md                  # Documentation
```

## 🚀 Key Features
*   **Hybrid Recommendation Engine**: Combines SVD, User-KNN, and Content-Based Filtering.
*   **Cold-Start Strategy**: Handles new users via Genre Preferences and Popularity (Weighted Rating).
*   **Explainable AI**: Provides reasons for recommendations (e.g., "Because you watched X", "Similar Users").
*   **Advanced Evaluation**: RMSE, Precision@K, Recall@K, NDCG@K.
*   **Interactive UI**: Streamlit-based dashboard for real-time interaction.

## 🛠️ Tech Stack
*   **Python 3.8+**
*   **Pandas, NumPy** (Data Manipulation)
*   **Scikit-Learn** (TF-IDF, KNN)
*   **Surprise** (SVD Matrix Factorization)
*   **Streamlit** (Frontend)
*   **Matplotlib, Seaborn** (Visualization)

## 🏃‍♂️ How to Run

1.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Streamlit App**
    ```bash
    streamlit run app.py
    ```

3.  **Run EDA**
    ```bash
    jupyter notebook notebooks/eda.ipynb
    ```

## 📊 Evaluation Results
(Sample metrics generated during testing)
*   **RMSE**: ~0.87 (SVD)
*   **Precision@10**: ~0.65
*   **Recall@10**: ~0.40

## 🔮 Future Enhancements
*   **Neural Collaborative Filtering (NCF)** using PyTorch/TensorFlow.
*   **Graph Neural Networks (GNN)** for better user-item interaction modeling.
*   **Real-time Online Learning** for immediate feedback integration.
*   **Dockerization** for easier deployment.

## Author
- Name: Kaviha R M
- Mail-id: kaviharavichandran2006@gmail.com

import pandas as pd

class ColdStartRecommender:
    def __init__(self, movies_df, ratings_df):
        self.movies = movies_df
        self.ratings = ratings_df
        self.popular_movies = None
        self.compute_popularity()

    def compute_popularity(self):
        """
        Computes popularity based on number of ratings and average rating.
        Weighted Rating (WR) = (v / (v+m)) * R + (m / (v+m)) * C
        v = number of votes for the movie
        m = minimum votes required to be listed
        R = average rating of the movie
        C = mean vote across the whole report
        """
        # Calculate C and m
        C = self.ratings['rating'].mean()
        m = self.ratings['movieId'].value_counts().quantile(0.90) # Top 10% most rated
        
        # Calculate v and R
        movie_stats = self.ratings.groupby('movieId').agg({'rating': ['count', 'mean']})
        movie_stats.columns = ['vote_count', 'vote_average']
        
        # Filter movies
        qualified_movies = movie_stats[movie_stats['vote_count'] >= m].copy()
        
        # Calculate Weighted Rating
        def weighted_rating(x, m=m, C=C):
            v = x['vote_count']
            R = x['vote_average']
            return (v/(v+m) * R) + (m/(v+m) * C)
        
        qualified_movies['score'] = qualified_movies.apply(weighted_rating, axis=1)
        qualified_movies = qualified_movies.sort_values('score', ascending=False)
        
        self.popular_movies = qualified_movies.index.tolist()

    def recommend_popularity_based(self, n=10):
        """
        Returns top popular movies.
        """
        top_ids = self.popular_movies[:n]
        return self.movies[self.movies['movieId'].isin(top_ids)]['title'].tolist()

    def recommend_by_genre(self, genres_list, n=10):
        """
        Recommend popular movies within specific genres.
        genres_list: list of strings e.g. ['Action', 'Comedy']
        """
        # Filter movies that contain ANY of the genres
        # movies['genres'] format: "Action|Adventure"
        
        # We need to map genre names to movie IDs efficiently
        # This is a simple implementation.
        
        mask = self.movies['genres'].apply(lambda x: any(g in x for g in genres_list))
        genre_movies_ids = self.movies[mask]['movieId'].unique()
        
        # Filter popular movies that are in this genre list
        # self.popular_movies is a list of movieIds sorted by score
        
        recommendations = []
        for mid in self.popular_movies:
            if mid in genre_movies_ids:
                recommendations.append(mid)
                if len(recommendations) >= n:
                    break
        
        return self.movies[self.movies['movieId'].isin(recommendations)]['title'].tolist()

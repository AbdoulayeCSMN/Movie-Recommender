from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

class ContentBasedRecommender:
    """Content-Based Filtering"""
    
    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
        self.feature_matrix = None
        self.movies = None
        self.similarity_matrix = None
        
    def fit(self, movies: pd.DataFrame):
        """Entraîne le modèle"""
        print("  Entraînement CB...")
        self.movies = movies
        
        # Utiliser la colonne content
        if 'content' not in movies.columns:
            movies['content'] = movies['genres'].fillna('') + ' ' + movies['title'].fillna('')
        
        self.feature_matrix = self.tfidf.fit_transform(movies['content'])
        self.similarity_matrix = cosine_similarity(self.feature_matrix)
    
    def get_similar_movies(self, movie_id: int, n_similar: int = 10) -> list:
        """Trouve les films similaires"""
        try:
            movie_idx = self.movies[self.movies['movieId'] == movie_id].index[0]
        except IndexError:
            return []
        
        similarities = self.similarity_matrix[movie_idx]
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        
        similar_movies = []
        for idx in similar_indices:
            similar_movies.append({
                'movieId': self.movies.iloc[idx]['movieId'],
                'title': self.movies.iloc[idx]['title'],
                'similarity': similarities[idx]
            })
        
        return similar_movies
    
    def recommend_for_user(self, user_ratings: pd.Series, n_recommendations: int = 10) -> list:
        """Recommande basé sur l'historique"""
        liked_movies = user_ratings[user_ratings >= 4.0].index.tolist()
        
        if not liked_movies:
            return []
        
        candidate_scores = {}
        
        for liked_id in liked_movies:
            similar = self.get_similar_movies(liked_id, n_similar=20)
            
            for movie in similar:
                mid = movie['movieId']
                sim = movie['similarity']
                
                if mid not in user_ratings[user_ratings > 0].index:
                    if mid not in candidate_scores:
                        candidate_scores[mid] = 0
                    candidate_scores[mid] += sim
        
        recs = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return recs[:n_recommendations]


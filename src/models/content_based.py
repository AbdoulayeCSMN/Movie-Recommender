from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

class ContentBasedRecommender:
    """Content-Based Filtering basé sur les features des films"""
    
    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=1000)
        self.feature_matrix = None
        self.movies = None
        self.similarity_matrix = None
        
    def fit(self, movies: pd.DataFrame):
        """Entraîne le modèle content-based"""
        self.movies = movies
        
        # Créer une description textuelle de chaque film
        movies['content'] = movies['genres'].fillna('') + ' ' + \
                           movies['title'].fillna('')
        
        # Calculer TF-IDF
        self.feature_matrix = self.tfidf.fit_transform(movies['content'])
        
        # Calculer la similarité cosinus entre films
        self.similarity_matrix = cosine_similarity(self.feature_matrix)
    
    def get_similar_movies(self, movie_id: int, n_similar: int = 10) -> list:
        """Trouve les films similaires à un film donné"""
        try:
            movie_idx = self.movies[self.movies['movieId'] == movie_id].index[0]
        except IndexError:
            return []
        
        # Similarités avec les autres films
        similarities = self.similarity_matrix[movie_idx]
        
        # Indices des films les plus similaires (exclure le film lui-même)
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
        """Recommande des films basés sur l'historique de l'utilisateur"""
        # Films aimés par l'utilisateur (rating >= 4)
        liked_movies = user_ratings[user_ratings >= 4.0].index.tolist()
        
        if not liked_movies:
            return []
        
        # Score cumulé pour chaque film candidat
        candidate_scores = {}
        
        for liked_movie_id in liked_movies:
            similar_movies = self.get_similar_movies(liked_movie_id, n_similar=20)
            
            for movie in similar_movies:
                movie_id = movie['movieId']
                similarity = movie['similarity']
                
                # Ne pas recommander des films déjà notés
                if movie_id not in user_ratings[user_ratings > 0].index:
                    if movie_id not in candidate_scores:
                        candidate_scores[movie_id] = 0
                    candidate_scores[movie_id] += similarity
        
        # Trier par score
        recommendations = sorted(
            candidate_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:n_recommendations]
        
        return recommendations

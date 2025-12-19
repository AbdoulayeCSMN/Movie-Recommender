import pandas as pd
from src.models.collaborative_filtering import CollaborativeFiltering
from src.models.content_based import ContentBasedRecommender


class HybridRecommender:
    """Système de recommandation hybride (CF + CB)"""
    
    def __init__(self, cf_weight=0.6, cb_weight=0.4, cf_method='user-based'):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.cf_model = CollaborativeFiltering(method=cf_method)
        self.cb_model = ContentBasedRecommender()
        self.user_item_matrix = None
        
    def fit(self, user_item_matrix: pd.DataFrame, movies: pd.DataFrame):
        """Entraîne les deux modèles"""
        self.user_item_matrix = user_item_matrix
        
        print("Entraînement du modèle Collaborative Filtering...")
        self.cf_model.fit(user_item_matrix)
        
        print("Entraînement du modèle Content-Based...")
        self.cb_model.fit(movies)
        
        print("Modèles entraînés avec succès!")
    
    def recommend(self, user_id: int, n_recommendations: int = 10) -> list:
        """Génère des recommandations hybrides"""
        # Recommendations CF
        cf_recommendations = self.cf_model.recommend(user_id, n_recommendations=50)
        cf_dict = {movie_id: score for movie_id, score in cf_recommendations}
        
        # Recommendations CB
        try:
            user_idx = list(self.user_item_matrix.index).index(user_id)
            user_ratings = self.user_item_matrix.iloc[user_idx]
            cb_recommendations = self.cb_model.recommend_for_user(user_ratings, n_recommendations=50)
            cb_dict = {movie_id: score for movie_id, score in cb_recommendations}
        except ValueError:
            cb_dict = {}
        
        # Combiner les scores
        all_movies = set(cf_dict.keys()) | set(cb_dict.keys())
        hybrid_scores = {}
        
        for movie_id in all_movies:
            cf_score = cf_dict.get(movie_id, 0)
            cb_score = cb_dict.get(movie_id, 0)
            
            # Normaliser les scores CB (0-5 range)
            if cb_score > 0:
                cb_score = cb_score * 5
            
            hybrid_scores[movie_id] = (self.cf_weight * cf_score + 
                                      self.cb_weight * cb_score)
        
        # Trier et retourner top N
        recommendations = sorted(
            hybrid_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:n_recommendations]
        
        return recommendations


import pandas as pd
from .collaborative_filtering import CollaborativeFiltering
from .content_based import ContentBasedRecommender

class HybridRecommender:
    """Hybride CF + CB"""
    
    def __init__(self, cf_weight=0.6, cb_weight=0.4, cf_method='user-based'):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.cf_model = CollaborativeFiltering(method=cf_method)
        self.cb_model = ContentBasedRecommender()
        self.user_item_matrix = None
 
    def fit(self, user_item_matrix: pd.DataFrame, movies: pd.DataFrame):
        """Entraîne les deux modèles"""
        print("  Entraînement Hybrid...")
        self.user_item_matrix = user_item_matrix
        self.cf_model.fit(user_item_matrix)
        self.cb_model.fit(movies)
        
    def recommend(self, user_id: int, n_recommendations: int = 10) -> list:
        """Recommandations hybrides"""
        # CF
        cf_recs = self.cf_model.recommend(user_id, self.user_item_matrix, 50)
        cf_dict = {mid: score for mid, score in cf_recs}
        
        # CB
        try:
            user_idx = list(self.user_item_matrix.index).index(user_id)
            user_ratings = self.user_item_matrix.iloc[user_idx]
            cb_recs = self.cb_model.recommend_for_user(user_ratings, 50)
            cb_dict = {mid: score for mid, score in cb_recs}
        except ValueError:
            cb_dict = {}
        
        # Combiner
        all_movies = set(cf_dict.keys()) | set(cb_dict.keys())
        hybrid_scores = {}
        
        for mid in all_movies:
            cf_score = cf_dict.get(mid, 0)
            cb_score = cb_dict.get(mid, 0)
            
            # Normaliser CB
            if cb_score > 0:
                cb_score = cb_score * 5
            
            hybrid_scores[mid] = (self.cf_weight * cf_score + 
                                 self.cb_weight * cb_score)
        
        recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return recs[:n_recommendations]


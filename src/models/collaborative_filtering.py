import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class CollaborativeFiltering:
    """Collaborative Filtering (User-based et Item-based)"""
    
    def __init__(self, method='user-based', k_neighbors=20):
        self.method = method
        self.k_neighbors = k_neighbors
        self.similarity_matrix = None
        self.user_item_matrix = None
        self.user_means = None
        
    def fit(self, user_item_matrix: pd.DataFrame):
        """Entraîne le modèle CF"""
        print(f"  Entraînement CF ({self.method})...")
        self.user_item_matrix = user_item_matrix
        
        # Moyennes des utilisateurs
        self.user_means = user_item_matrix.replace(0, np.nan).mean(axis=1)
        
        # Matrice de similarité
        if self.method == 'user-based':
            centered = user_item_matrix.sub(self.user_means, axis=0).fillna(0)
            self.similarity_matrix = cosine_similarity(centered)
        else:
            self.similarity_matrix = cosine_similarity(user_item_matrix.T)
    
    def predict(self, user_id: int, item_id: int) -> float:
        """Prédit un rating"""
        try:
            user_idx = list(self.user_item_matrix.index).index(user_id)
            item_idx = list(self.user_item_matrix.columns).index(item_id)
        except ValueError:
            return 3.0
        
        if self.method == 'user-based':
            similarities = self.similarity_matrix[user_idx]
            similarities[user_idx] = 0
            
            item_ratings = self.user_item_matrix.iloc[:, item_idx].values
            mask = item_ratings > 0
            
            similarities_masked = similarities * mask
            top_k = np.argsort(similarities_masked)[-self.k_neighbors:]
            
            top_sim = similarities[top_k]
            top_ratings = item_ratings[top_k]
            
            if top_sim.sum() == 0:
                return 3.0
            
            pred = np.sum(top_sim * top_ratings) / np.sum(np.abs(top_sim))
        else:
            user_ratings = self.user_item_matrix.iloc[user_idx].values
            item_sim = self.similarity_matrix[item_idx]
            
            mask = user_ratings > 0
            item_sim_masked = item_sim * mask
            top_k = np.argsort(item_sim_masked)[-self.k_neighbors:]
            
            top_sim = item_sim[top_k]
            top_ratings = user_ratings[top_k]
            
            if top_sim.sum() == 0:
                return 3.0
            
            pred = np.sum(top_sim * top_ratings) / np.sum(np.abs(top_sim))
        
        return np.clip(pred, 0.5, 5.0)
    
    def recommend(self, user_id: int, user_item_matrix=None, n_recommendations: int = 10) -> list:
        """Recommande n films"""
        if user_item_matrix is None:
            user_item_matrix = self.user_item_matrix
            
        try:
            user_idx = list(user_item_matrix.index).index(user_id)
        except ValueError:
            return []
        
        user_ratings = user_item_matrix.iloc[user_idx]
        unrated = user_ratings[user_ratings == 0].index.tolist()
        
        predictions = []
        for item_id in unrated:
            pred = self.predict(user_id, item_id)
            predictions.append((item_id, pred))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


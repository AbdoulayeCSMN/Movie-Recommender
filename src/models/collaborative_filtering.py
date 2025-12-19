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
        self.user_item_matrix = user_item_matrix
        
        # Calculer les moyennes des utilisateurs
        self.user_means = user_item_matrix.replace(0, np.nan).mean(axis=1)
        
        # Calculer la matrice de similarité
        if self.method == 'user-based':
            # Centrer les ratings
            centered_matrix = user_item_matrix.sub(self.user_means, axis=0)
            centered_matrix = centered_matrix.fillna(0)
            self.similarity_matrix = cosine_similarity(centered_matrix)
        else:  # item-based
            self.similarity_matrix = cosine_similarity(user_item_matrix.T)
    
    def predict_rating(self, user_id: int, item_id: int) -> float:
        """Prédit le rating d'un utilisateur pour un item"""
        if self.method == 'user-based':
            return self._predict_user_based(user_id, item_id)
        else:
            return self._predict_item_based(user_id, item_id)
    
    def _predict_user_based(self, user_id: int, item_id: int) -> float:
        """Prédiction user-based"""
        try:
            user_idx = list(self.user_item_matrix.index).index(user_id)
            item_idx = list(self.user_item_matrix.columns).index(item_id)
        except ValueError:
            return self.user_means.mean() if len(self.user_means) > 0 else 3.0
        
        # Trouver les k voisins les plus similaires
        similarities = self.similarity_matrix[user_idx]
        
        # Exclure l'utilisateur lui-même
        similarities[user_idx] = 0
        
        # Trouver les k meilleurs voisins qui ont noté cet item
        item_ratings = self.user_item_matrix.iloc[:, item_idx].values
        mask = item_ratings > 0
        
        similarities_masked = similarities * mask
        top_k_indices = np.argsort(similarities_masked)[-self.k_neighbors:]
        
        # Calculer la prédiction pondérée
        top_similarities = similarities[top_k_indices]
        top_ratings = item_ratings[top_k_indices]
        
        if top_similarities.sum() == 0:
            return self.user_means.iloc[user_idx] if user_idx < len(self.user_means) else 3.0
        
        weighted_sum = np.sum(top_similarities * top_ratings)
        sim_sum = np.sum(np.abs(top_similarities))
        
        prediction = weighted_sum / sim_sum if sim_sum > 0 else 3.0
        
        return np.clip(prediction, 0.5, 5.0)
    
    def _predict_item_based(self, user_id: int, item_id: int) -> float:
        """Prédiction item-based"""
        try:
            user_idx = list(self.user_item_matrix.index).index(user_id)
            item_idx = list(self.user_item_matrix.columns).index(item_id)
        except ValueError:
            return 3.0
        
        # Ratings de l'utilisateur
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Similarités avec les autres items
        item_similarities = self.similarity_matrix[item_idx]
        
        # Masquer les items non notés
        mask = user_ratings > 0
        item_similarities_masked = item_similarities * mask
        
        # Top k items similaires
        top_k_indices = np.argsort(item_similarities_masked)[-self.k_neighbors:]
        
        top_similarities = item_similarities[top_k_indices]
        top_ratings = user_ratings[top_k_indices]
        
        if top_similarities.sum() == 0:
            return 3.0
        
        weighted_sum = np.sum(top_similarities * top_ratings)
        sim_sum = np.sum(np.abs(top_similarities))
        
        prediction = weighted_sum / sim_sum if sim_sum > 0 else 3.0
        
        return np.clip(prediction, 0.5, 5.0)
    
    def recommend(self, user_id: int, n_recommendations: int = 10) -> list:
        """Recommande n films pour un utilisateur"""
        try:
            user_idx = list(self.user_item_matrix.index).index(user_id)
        except ValueError:
            return []
        
        # Items déjà notés par l'utilisateur
        user_ratings = self.user_item_matrix.iloc[user_idx]
        unrated_items = user_ratings[user_ratings == 0].index.tolist()
        
        # Prédire les ratings pour les items non notés
        predictions = []
        for item_id in unrated_items:
            pred_rating = self.predict_rating(user_id, item_id)
            predictions.append((item_id, pred_rating))
        
        # Trier par rating prédit
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]


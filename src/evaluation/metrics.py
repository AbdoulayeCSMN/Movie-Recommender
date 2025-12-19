import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

class RecommenderMetrics:
    """Métriques d'évaluation pour systèmes de recommandation"""
    
    @staticmethod
    def rmse(predictions: list, actuals: list) -> float:
        """Root Mean Squared Error"""
        return np.sqrt(mean_squared_error(actuals, predictions))
    
    @staticmethod
    def mae(predictions: list, actuals: list) -> float:
        """Mean Absolute Error"""
        return mean_absolute_error(actuals, predictions)
    
    @staticmethod
    def precision_at_k(recommended: list, relevant: list, k: int = 10) -> float:
        """Précision à k"""
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        recommended_set = set(recommended_k)
        
        if len(recommended_k) == 0:
            return 0.0
        
        return len(recommended_set & relevant_set) / len(recommended_k)
    
    @staticmethod
    def recall_at_k(recommended: list, relevant: list, k: int = 10) -> float:
        """Recall à k"""
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        recommended_set = set(recommended_k)
        
        if len(relevant) == 0:
            return 0.0
        
        return len(recommended_set & relevant_set) / len(relevant)
    
    @staticmethod
    def ndcg_at_k(recommended: list, relevant: list, k: int = 10) -> float:
        """Normalized Discounted Cumulative Gain à k"""
        dcg = 0.0
        for i, item in enumerate(recommended[:k]):
            if item in relevant:
                dcg += 1.0 / np.log2(i + 2)
        
        idcg = sum([1.0 / np.log2(i + 2) for i in range(min(len(relevant), k))])
        
        return dcg / idcg if idcg > 0 else 0.0
    
    @staticmethod
    def evaluate_model(model, test_data: pd.DataFrame, k: int = 10) -> dict:
        """Évalue le modèle sur plusieurs métriques"""
        predictions = []
        actuals = []
        
        for _, row in test_data.iterrows():
            user_id = row['userId']
            movie_id = row['movieId']
            actual_rating = row['rating']
            
            pred_rating = model.predict_rating(user_id, movie_id)
            
            predictions.append(pred_rating)
            actuals.append(actual_rating)
        
        metrics = {
            'RMSE': RecommenderMetrics.rmse(predictions, actuals),
            'MAE': RecommenderMetrics.mae(predictions, actuals)
        }
        
        return metrics


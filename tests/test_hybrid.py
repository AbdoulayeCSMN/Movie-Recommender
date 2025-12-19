import pytest
import pandas as pd
import sys
sys.path.append('..')

from src.models.hybrid_recommender import HybridRecommender


class TestHybridRecommender:
    
    @pytest.fixture
    def sample_data(self):
        """Crée des données de test"""
        movies_data = {
            'movieId': [1, 2, 3],
            'title': ['Movie A', 'Movie B', 'Movie C'],
            'genres': ['Action', 'Drama', 'Action|Drama']
        }
        
        ratings_data = {
            'userId': [1, 1, 2, 2],
            'movieId': [1, 2, 1, 3],
            'rating': [5, 4, 4, 5]
        }
        
        movies = pd.DataFrame(movies_data)
        ratings = pd.DataFrame(ratings_data)
        
        user_item_matrix = ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        
        return user_item_matrix, movies
    
    def test_fit(self, sample_data):
        """Test l'entraînement du modèle hybride"""
        user_item_matrix, movies = sample_data
        
        model = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
        model.fit(user_item_matrix, movies)
        
        assert model.cf_model.similarity_matrix is not None
        assert model.cb_model.similarity_matrix is not None
    
    def test_recommend(self, sample_data):
        """Test la génération de recommandations hybrides"""
        user_item_matrix, movies = sample_data
        
        model = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
        model.fit(user_item_matrix, movies)
        
        recommendations = model.recommend(1, n_recommendations=2)
        
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 2

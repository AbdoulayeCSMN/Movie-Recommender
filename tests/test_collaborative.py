import pytest
import numpy as np
import pandas as pd
import sys
sys.path.append('..')

from src.models.collaborative_filtering import CollaborativeFiltering


class TestCollaborativeFiltering:
    
    @pytest.fixture
    def sample_data(self):
        """Crée des données de test"""
        data = {
            'userId': [1, 1, 2, 2, 3, 3],
            'movieId': [1, 2, 1, 3, 2, 3],
            'rating': [5, 4, 4, 5, 5, 4]
        }
        ratings = pd.DataFrame(data)
        user_item_matrix = ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        return user_item_matrix
    
    def test_fit_user_based(self, sample_data):
        """Test l'entraînement du modèle user-based"""
        model = CollaborativeFiltering(method='user-based')
        model.fit(sample_data)
        
        assert model.similarity_matrix is not None
        assert model.similarity_matrix.shape[0] == len(sample_data)
    
    def test_fit_item_based(self, sample_data):
        """Test l'entraînement du modèle item-based"""
        model = CollaborativeFiltering(method='item-based')
        model.fit(sample_data)
        
        assert model.similarity_matrix is not None
        assert model.similarity_matrix.shape[0] == len(sample_data.columns)
    
    def test_predict_rating(self, sample_data):
        """Test la prédiction d'un rating"""
        model = CollaborativeFiltering(method='user-based')
        model.fit(sample_data)
        
        prediction = model.predict_rating(1, 3)
        
        assert isinstance(prediction, (int, float))
        assert 0 <= prediction <= 5
    
    def test_recommend(self, sample_data):
        """Test la génération de recommandations"""
        model = CollaborativeFiltering(method='user-based')
        model.fit(sample_data)
        
        recommendations = model.recommend(1, n_recommendations=2)
        
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 2
        
        if recommendations:
            movie_id, score = recommendations[0]
            assert isinstance(movie_id, (int, np.integer))
            assert isinstance(score, (int, float))


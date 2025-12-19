import pandas as pd
import numpy as np
import sys
import time
from typing import Dict, List, Tuple

# Import des modèles de base
sys.path.append('src')
from data.data_loader import DataLoader
from data.preprocessor import MoviePreprocessor
from models.collaborative_filtering import CollaborativeFiltering
from models.content_based import ContentBasedRecommender
from models.hybrid_recommender import HybridRecommender
from evaluation.metrics import RecommenderMetrics

# Import des modèles avancés
from models.advanced_models import (
    MatrixFactorizationSVD,
    SVDPlusPlus,
    NeuralCollaborativeFiltering,
    FactorizationMachines,
    ContextAwareRecommender,
    EnsembleRecommender,
    DiversityEnhancer
)


class AdvancedRecommenderSystem:
    """Système de recommandation avancé avec tous les modèles"""
    
    def __init__(self):
        self.movies = None
        self.ratings = None
        self.user_item_matrix = None
        self.models = {}
        self.performance = {}
    
    def load_and_preprocess_data(self, movies_path: str, ratings_path: str):
        """Charge et prétraite les données"""
        print("\n" + "="*70)
        print("CHARGEMENT ET PREPROCESSING DES DONNÉES")
        print("="*70)
        
        # Charger les données
        loader = DataLoader(movies_path, ratings_path)
        self.movies, self.ratings = loader.load_data()
        print(f"{len(self.movies)} films et {len(self.ratings)} ratings chargés")
        
        # Prétraiter les films
        preprocessor = MoviePreprocessor()
        self.movies = preprocessor.create_content_features(self.movies)
        preprocessor.get_statistics(self.movies)
        
        # Créer la matrice user-item
        self.user_item_matrix = loader.create_user_item_matrix(self.ratings)
        print(f"Matrice user-item: {self.user_item_matrix.shape}")
        
        return loader
    
    def train_baseline_models(self):
        """Entraîne les modèles de baseline"""
        print("\n" + "="*70)
        print("ENTRAÎNEMENT DES MODÈLES BASELINE")
        print("="*70)
        
        # 1. Collaborative Filtering
        print("\n1. Collaborative Filtering (User-based)...")
        cf_model = CollaborativeFiltering(method='user-based', k_neighbors=20)
        cf_model.fit(self.user_item_matrix)
        self.models['CF'] = cf_model
        print("   Entraîné")
        
        # 2. Content-Based
        print("\n2. Content-Based Filtering...")
        cb_model = ContentBasedRecommender()
        cb_model.fit(self.movies)
        self.models['CB'] = cb_model
        print("   Entraîné")
        
        # 3. Hybrid
        print("\n3. Hybrid Recommender...")
        hybrid_model = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
        hybrid_model.fit(self.user_item_matrix, self.movies)
        self.models['Hybrid'] = hybrid_model
        print("   Entraîné")
    
    def train_advanced_models(self):
        """Entraîne les modèles avancés"""
        print("\n" + "="*70)
        print("ENTRAÎNEMENT DES MODÈLES AVANCÉS")
        print("="*70)
        
        # 4. Matrix Factorization SVD
        print("\n4. Matrix Factorization (SVD avec SGD)...")
        svd_model = MatrixFactorizationSVD(
            n_factors=50, 
            n_epochs=10, 
            lr=0.005, 
            reg=0.02
        )
        svd_model.fit(self.user_item_matrix)
        self.models['SVD'] = svd_model
        print("   Entraîné")
        
        # 5. SVD++
        print("\n5. SVD++ (avec feedbacks implicites)...")
        svdpp_model = SVDPlusPlus(
            n_factors=50, 
            n_epochs=10, 
            lr=0.005, 
            reg=0.02
        )
        svdpp_model.fit(self.user_item_matrix)
        self.models['SVD++'] = svdpp_model
        print("   Entraîné")
        
        # 6. Neural Collaborative Filtering
        print("\n6. Neural Collaborative Filtering (Deep Learning)...")
        n_users = self.user_item_matrix.shape[0]
        n_items = self.user_item_matrix.shape[1]
        ncf_model = NeuralCollaborativeFiltering(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=32,
            hidden_layers=[64, 32, 16]
        )
        ncf_model.fit(self.user_item_matrix, n_epochs=5, lr=0.001)
        self.models['NCF'] = ncf_model
        print("   Entraîné")
    
    def create_ensemble_model(self):
        """Crée un modèle d'ensemble"""
        print("\n" + "="*70)
        print("CRÉATION DU MODÈLE D'ENSEMBLE")
        print("="*70)
        
        # Sélectionner les meilleurs modèles
        ensemble_models = [
            self.models['SVD'],
            self.models['SVD++'],
            self.models['Hybrid']
        ]
        
        # Poids optimisés (à ajuster selon les performances)
        weights = [0.35, 0.35, 0.30]
        
        ensemble = EnsembleRecommender(ensemble_models, weights)
        self.models['Ensemble'] = ensemble
        
        print(f"Ensemble créé avec {len(ensemble_models)} modèles")
        print(f"  Poids: SVD={weights[0]}, SVD++={weights[1]}, Hybrid={weights[2]}")
    
    def add_diversity_enhancement(self):
        """Ajoute l'amélioration de diversité"""
        print("\n" + "="*70)
        print("AJOUT DE L'AMÉLIORATION DE DIVERSITÉ")
        print("="*70)
        
        # Utiliser l'ensemble comme modèle de base
        base_model = self.models['Ensemble']
        diversity_model = DiversityEnhancer(base_model, diversity_weight=0.3)
        self.models['Diverse_Ensemble'] = diversity_model
        
        print(" Modèle avec diversité créé")
    
    def evaluate_models(self, test_data: pd.DataFrame):
        """Évalue tous les modèles"""
        print("\n" + "="*70)
        print("ÉVALUATION DES MODÈLES")
        print("="*70)
        
        metrics_calculator = RecommenderMetrics()
        
        for model_name in ['CF', 'Hybrid', 'SVD', 'SVD++', 'NCF', 'Ensemble']:
            if model_name not in self.models:
                continue
            
            print(f"\n{model_name}:")
            model = self.models[model_name]
            
            predictions = []
            actuals = []
            
            for _, row in test_data.iterrows():
                user_id = row['userId']
                movie_id = row['movieId']
                actual_rating = row['rating']
                
                try:
                    # Convertir les IDs en indices
                    if hasattr(model, 'predict'):
                        if model_name == 'NCF':
                            user_idx = list(self.user_item_matrix.index).index(user_id)
                            movie_idx = list(self.user_item_matrix.columns).index(movie_id)
                            pred_rating = model.predict(user_idx, movie_idx)
                        else:
                            pred_rating = model.predict(user_id, movie_id)
                        
                        predictions.append(pred_rating)
                        actuals.append(actual_rating)
                except:
                    continue
            
            if len(predictions) > 0:
                rmse = metrics_calculator.rmse(predictions, actuals)
                mae = metrics_calculator.mae(predictions, actuals)
                
                self.performance[model_name] = {
                    'RMSE': rmse,
                    'MAE': mae
                }
                
                print(f"  RMSE: {rmse:.4f}")
                print(f"  MAE:  {mae:.4f}")
    
    def demonstrate_recommendations(self, user_id: int = 1):
        """Démontre les recommandations de différents modèles"""
        print("\n" + "="*70)
        print(f"RECOMMANDATIONS POUR L'UTILISATEUR {user_id}")
        print("="*70)
        
        n_recs = 5
        
        # Afficher les films déjà notés
        if user_id in self.user_item_matrix.index:
            user_ratings = self.user_item_matrix.loc[user_id]
            rated_movies = user_ratings[user_ratings > 0]
            
            print(f"\nFilms déjà notés par l'utilisateur {user_id}:")
            print("-" * 70)
            for movie_id, rating in list(rated_movies.items())[:5]:
                movie_info = self.movies[self.movies['movieId'] == movie_id]
                if len(movie_info) > 0:
                    title = movie_info.iloc[0]['title']
                    print(f"  • {title}: {rating:.1f}")
        
        # Recommandations de chaque modèle
        models_to_test = ['CF', 'Hybrid', 'SVD', 'SVD++', 'Ensemble']
        
        for model_name in models_to_test:
            if model_name not in self.models:
                continue
            
            print(f"\nRecommandations - {model_name}:")
            print("-" * 70)
            
            model = self.models[model_name]
            
            try:
                if model_name == 'Ensemble':
                    recs = model.recommend(self.user_item_matrix, user_id, n_recs)
                else:
                    recs = model.recommend(user_id, self.user_item_matrix, n_recs)
                
                for i, (movie_id, score) in enumerate(recs, 1):
                    movie_info = self.movies[self.movies['movieId'] == movie_id]
                    if len(movie_info) > 0:
                        title = movie_info.iloc[0]['title']
                        genres = movie_info.iloc[0].get('genres', 'N/A')
                        print(f"  {i}. {title}")
                        print(f"     Genres: {genres} | Score: {score:.2f}")
            except Exception as e:
                print(f"  Erreur: {str(e)}")
        
        # Recommandations avec diversité
        if 'Diverse_Ensemble' in self.models:
            print(f"\nRecommandations - Ensemble avec Diversité:")
            print("-" * 70)
            
            diversity_model = self.models['Diverse_Ensemble']
            diverse_recs = diversity_model.recommend_with_diversity(
                user_id, 
                self.movies, 
                self.user_item_matrix, 
                n_recs
            )
            
            for i, (movie_id, score) in enumerate(diverse_recs, 1):
                movie_info = self.movies[self.movies['movieId'] == movie_id]
                if len(movie_info) > 0:
                    title = movie_info.iloc[0]['title']
                    genres = movie_info.iloc[0].get('genres', 'N/A')
                    print(f"  {i}. {title}")
                    print(f"     Genres: {genres} | Score: {score:.2f}")
    
    def show_performance_summary(self):
        """Affiche un résumé des performances"""
        print("\n" + "="*70)
        print("RÉSUMÉ DES PERFORMANCES")
        print("="*70)
        
        if not self.performance:
            print("Aucune évaluation disponible")
            return
        
        # Créer un DataFrame pour une meilleure visualisation
        perf_df = pd.DataFrame(self.performance).T
        perf_df = perf_df.sort_values('RMSE')
        
        print("\nClassement par RMSE (plus bas = meilleur):")
        print("-" * 70)
        for i, (model_name, row) in enumerate(perf_df.iterrows(), 1):
            print(f"{i}. {model_name:15} - RMSE: {row['RMSE']:.4f} | MAE: {row['MAE']:.4f}")
        
        # Meilleur modèle
        best_model = perf_df.index[0]
        print(f"\nMeilleur modèle: {best_model}")
        print(f"   RMSE: {perf_df.loc[best_model, 'RMSE']:.4f}")
        print(f"   MAE:  {perf_df.loc[best_model, 'MAE']:.4f}")


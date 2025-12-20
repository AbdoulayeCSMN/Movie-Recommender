import numpy as np
import pandas as pd
import sys
sys.path.append("C:/Users/pc/Downloads/movia-recommender/src")
from src.models.advanced_models import EnsembleRecommender, MatrixFactorizationSVD, SVDPlusPlus

class RecommenderSystem:
    """Système complet intégrant tous les modèles"""
    
    def __init__(self):
        self.movies = None
        self.ratings = None
        self.train_data = None
        self.test_data = None
        self.user_item_matrix = None
        self.models = {}
        self.performance = {}
        
    def load_and_prepare(self,
                         _loader,
                         _preprocessor,
                         movies_path: str, 
                         ratings_path: str, 
                         test_size: float = 0.2):
        """Charge et prépare toutes les données"""
        print("\n" + "="*70)
        print("CHARGEMENT ET PRÉPARATION DES DONNÉES")
        print("="*70)
        
        # 1. Charger
        loader = _loader(movies_path, ratings_path)
        self.movies, self.ratings = loader.load_data()
        
        # 2. Prétraiter les films
        preprocessor = _preprocessor()
        self.movies = preprocessor.create_content_features(self.movies)
        
        # 3. Split train/test
        self.train_data, self.test_data = loader.split_train_test(
            self.ratings, 
            test_size=test_size
        )
        
        # 4. Créer matrice user-item pour le train
        self.user_item_matrix = loader.create_user_item_matrix(self.train_data)
        
        print(f"\nDonnées prêtes:")
        print(f"  Films: {len(self.movies)}")
        print(f"  Train: {len(self.train_data):,} ratings")
        print(f"  Test: {len(self.test_data):,} ratings")
        print(f"  Matrice: {self.user_item_matrix.shape}")
        
        return loader
    
    def train_all_models(self, use_advanced=False):
        """Entraîne tous les modèles"""
        from .collaborative_filtering import CollaborativeFiltering
        from .content_based import ContentBasedRecommender
        from .hybrid_recommender import HybridRecommender
        
        print("\n" + "="*70)
        print("ENTRAÎNEMENT DES MODÈLES")
        print("="*70)
        
        # === BASELINE ===
        print("\n[BASELINE MODELS]")
        
        # CF
        print("\n1. Collaborative Filtering...")
        cf = CollaborativeFiltering(method='user-based', k_neighbors=20)
        cf.fit(self.user_item_matrix)
        self.models['CF'] = cf
        
        # CB
        print("\n2. Content-Based...")
        cb = ContentBasedRecommender()
        cb.fit(self.movies)
        self.models['CB'] = cb
        
        # Hybrid
        print("\n3. Hybrid...")
        hybrid = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
        hybrid.fit(self.user_item_matrix, self.movies)
        self.models['Hybrid'] = hybrid
        
        # === ADVANCED ===
        if use_advanced:
            print("\n[ADVANCED MODELS]")
            
            # SVD
            print("\n4. Matrix Factorization SVD...")
            svd = MatrixFactorizationSVD(n_factors=50, n_epochs=10)
            svd.fit(self.user_item_matrix)
            self.models['SVD'] = svd
            
            # SVD++
            print("\n5. SVD++...")
            svdpp = SVDPlusPlus(n_factors=50, n_epochs=10)
            svdpp.fit(self.user_item_matrix)
            self.models['SVD++'] = svdpp
            
            # Ensemble
            print("\n6. Ensemble (SVD + SVD++ + Hybrid)...")
            ensemble = EnsembleRecommender(
                models=[self.models['SVD'], self.models['SVD++'], self.models['Hybrid']],
                weights=[0.35, 0.35, 0.30]
            )
            self.models['Ensemble'] = ensemble
        
        print(f"\n{len(self.models)} modèles entraînés avec succès!")
    
    def evaluate_all(self, k=10):
        """Évalue tous les modèles"""
        from src.evaluation.metrics import RecommenderMetrics
        
        print("\n" + "="*70)
        print("ÉVALUATION DES MODÈLES")
        print("="*70)
        
        metrics = RecommenderMetrics()
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            try:
                # Choisir la bonne méthode d'évaluation
                if name in ['CF', 'SVD', 'SVD++']:
                    # Rating-based
                    results = metrics.evaluate_cf(model, self.test_data)
                    self.performance[name] = results
                    
                    if not np.isnan(results['RMSE']):
                        print(f"  RMSE: {results['RMSE']:.4f}")
                        print(f"  MAE:  {results['MAE']:.4f}")
                    print(f"  Coverage: {results['Coverage']*100:.1f}%")
                    
                elif name == 'CB':
                    # Ranking-based
                    results = metrics.evaluate_content_based(
                        model, self.user_item_matrix, self.test_data, k
                    )
                    self.performance[name] = results
                    print(f"  Precision@{k}: {results['Precision@K']:.4f}")
                    print(f"  Recall@{k}: {results['Recall@K']:.4f}")
                    print(f"  NDCG@{k}: {results['NDCG@K']:.4f}")
                    
                elif name in ['Hybrid', 'Ensemble']:
                    # Ranking-based
                    results = metrics.evaluate_hybrid(
                        model, self.user_item_matrix, self.test_data, k
                    )
                    self.performance[name] = results
                    print(f"  Precision@{k}: {results['Precision@K']:.4f}")
                    print(f"  Recall@{k}: {results['Recall@K']:.4f}")
                    print(f"  NDCG@{k}: {results['NDCG@K']:.4f}")
                    
            except Exception as e:
                print(f"  Erreur: {str(e)}")
    
    def demo_recommendations(self, user_id=1, n=5):
        """Démontre les recommandations"""
        print("\n" + "="*70)
        print(f"RECOMMANDATIONS POUR L'UTILISATEUR {user_id}")
        print("="*70)
        
        # Films déjà notés
        if user_id in self.user_item_matrix.index:
            user_ratings = self.user_item_matrix.loc[user_id]
            rated = user_ratings[user_ratings > 0]
            
            print(f"\nFilms déjà notés ({len(rated)}):")
            for mid, rating in list(rated.items())[:3]:
                movie = self.movies[self.movies['movieId'] == mid]
                if len(movie) > 0:
                    print(f"  • {movie.iloc[0]['title']}: {rating:.1f}★")
        
        # Recommandations de chaque modèle
        for name, model in self.models.items():
            print(f"\n{name}:")
            print("-" * 70)
            
            try:
                # Adapter l'appel selon le modèle
                if name == 'CB':
                    user_ratings = self.user_item_matrix.loc[user_id]
                    recs = model.recommend_for_user(user_ratings, n)
                elif name == 'Ensemble':
                    recs = model.recommend(self.user_item_matrix, user_id, n)
                elif hasattr(model, 'recommend'):
                    if 'user_item_matrix' in str(model.recommend.__code__.co_varnames):
                        recs = model.recommend(user_id, self.user_item_matrix, n)
                    else:
                        recs = model.recommend(user_id, n)
                else:
                    continue
                
                for i, (mid, score) in enumerate(recs, 1):
                    movie = self.movies[self.movies['movieId'] == mid]
                    if len(movie) > 0:
                        title = movie.iloc[0]['title']
                        genres = movie.iloc[0].get('genres', 'N/A')
                        print(f"  {i}. {title}")
                        print(f"     {genres} | Score: {score:.3f}")
                        
            except Exception as e:
                print(f"  Erreur: {str(e)}")
    
    def show_summary(self):
        """Résumé des performances"""
        print("\n" + "="*70)
        print("RÉSUMÉ DES PERFORMANCES")
        print("="*70)
        
        if not self.performance:
            print("Aucune évaluation disponible")
            return
        
        df = pd.DataFrame(self.performance).T
        
        # Rating-based
        if 'RMSE' in df.columns:
            rating_models = df.dropna(subset=['RMSE']).sort_values('RMSE')
            if len(rating_models) > 0:
                print("\nMODÈLES DE PRÉDICTION (Rating-based):")
                print("-" * 70)
                for i, (name, row) in enumerate(rating_models.iterrows(), 1):
                    print(f"{i}. {name:12} | RMSE: {row['RMSE']:.4f} | MAE: {row['MAE']:.4f}")
        
        # Ranking-based
        if 'NDCG@K' in df.columns:
            ranking_models = df.dropna(subset=['NDCG@K']).sort_values('NDCG@K', ascending=False)
            if len(ranking_models) > 0:
                print("\nMODÈLES DE RECOMMANDATION (Ranking-based):")
                print("-" * 70)
                for i, (name, row) in enumerate(ranking_models.iterrows(), 1):
                    print(f"{i}. {name:12} | P@K: {row['Precision@K']:.4f} | "
                          f"R@K: {row['Recall@K']:.4f} | NDCG: {row['NDCG@K']:.4f}")

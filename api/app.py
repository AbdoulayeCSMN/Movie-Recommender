from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os
sys.path.append('..')

from src.data.data_loader import DataLoader
from src.data.preprocessor import MoviePreprocessor
from src.models.hybrid_recommender import HybridRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative_filtering import CollaborativeFiltering

# Importer les modèles avancés
try:
    from src.models.advanced_recommender import (
        MatrixFactorizationSVD,
        SVDPlusPlus,
        NeuralCollaborativeFiltering,
        EnsembleRecommender,
        DiversityEnhancer
    )
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False
    print(" Modèles avancés non disponibles")

import pandas as pd
import numpy as np
from pathlib import Path

app = Flask(__name__)
CORS(app)

# Variables globales pour stocker les modèles
models = {}
movies = None
user_item_matrix = None
dataset_name = None


def detect_dataset():
    """Détecte automatiquement le dataset disponible"""
    processed_dir = Path('data/processed')
    
    if not processed_dir.exists():
        return None
    
    # Chercher les fichiers disponibles
    movie_files = list(processed_dir.glob('movies_*.csv'))
    
    if not movie_files:
        return None
    
    # Extraire le nom du dataset
    filename = movie_files[0].name
    dataset = filename.replace('movies_', '').replace('.csv', '')
    
    return dataset


def initialize_models():
    """Initialise et entraîne tous les modèles au démarrage"""
    global models, movies, user_item_matrix, dataset_name
    
    print("\n" + "="*70)
    print("INITIALISATION DE L'API")
    print("="*70)
    
    # Détecter le dataset
    dataset_name = detect_dataset()
    
    if dataset_name is None:
        print("\n Aucun dataset trouvé!")
        print(" Lancez d'abord: python quick_setup.py latest-small")
        return False
    
    print(f"\nDataset détecté: MovieLens {dataset_name.upper()}")
    
    # Chemins des fichiers
    movies_path = f'data/processed/movies_{dataset_name}.csv'
    ratings_path = f'data/processed/ratings_{dataset_name}.csv'
    
    try:
        # 1. Charger les données
        print(f"\n1. Chargement des données...")
        loader = DataLoader(movies_path, ratings_path)
        movies_df, ratings_df = loader.load_data()
        print(f"    {len(movies_df)} films, {len(ratings_df)} ratings")
        
        # 2. Prétraiter
        print(f"\n2. Prétraitement...")
        preprocessor = MoviePreprocessor()
        movies = preprocessor.create_content_features(movies_df)
        print(f"   Features créées")
        
        # 3. Créer la matrice
        print(f"\n3. Création de la matrice user-item...")
        user_item_matrix = loader.create_user_item_matrix(ratings_df)
        print(f"   Matrice: {user_item_matrix.shape}")
        
        # 4. Entraîner les modèles baseline
        print(f"\n4. Entraînement des modèles BASELINE...")
        
        # Collaborative Filtering
        print("   a) Collaborative Filtering...")
        cf_model = CollaborativeFiltering(method='user-based', k_neighbors=20)
        cf_model.fit(user_item_matrix)
        models['CF'] = cf_model
        print("      CF entraîné")
        
        # Content-Based
        print("   b) Content-Based...")
        cb_model = ContentBasedRecommender()
        cb_model.fit(movies)
        models['CB'] = cb_model
        print("      CB entraîné")
        
        # Hybrid
        print("   c) Hybrid...")
        hybrid_model = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
        hybrid_model.fit(user_item_matrix, movies)
        models['Hybrid'] = hybrid_model
        print("      Hybrid entraîné")
        
        # 5. Entraîner les modèles avancés (si disponibles)
        if ADVANCED_AVAILABLE:
            print(f"\n5. Entraînement des modèles AVANCÉS...")
            
            # SVD
            print("   a) Matrix Factorization SVD...")
            svd_model = MatrixFactorizationSVD(n_factors=50, n_epochs=10, lr=0.005, reg=0.02)
            svd_model.fit(user_item_matrix)
            models['SVD'] = svd_model
            print("      SVD entraîné")
            
            # SVD++
            print("   b) SVD++...")
            svdpp_model = SVDPlusPlus(n_factors=50, n_epochs=10, lr=0.005, reg=0.02)
            svdpp_model.fit(user_item_matrix)
            models['SVD++'] = svdpp_model
            print("      SVD++ entraîné")
            
            # NCF
            print("   c) Neural Collaborative Filtering...")
            n_users = user_item_matrix.shape[0]
            n_items = user_item_matrix.shape[1]
            ncf_model = NeuralCollaborativeFiltering(
                n_users=n_users,
                n_items=n_items,
                embedding_dim=32,
                hidden_layers=[64, 32, 16]
            )
            ncf_model.fit(user_item_matrix, n_epochs=5, lr=0.001)
            models['NCF'] = ncf_model
            print("      NCF entraîné")
            
            # Ensemble
            print("   d) Ensemble...")
            ensemble_model = EnsembleRecommender(
                models=[models['SVD'], models['SVD++'], models['Hybrid']],
                weights=[0.35, 0.35, 0.30]
            )
            models['Ensemble'] = ensemble_model
            print("      Ensemble créé")
            
            # Diversity
            print("   e) Diversity Enhancement...")
            diversity_model = DiversityEnhancer(models['Ensemble'], diversity_weight=0.3)
            models['Diverse'] = diversity_model
            print("      Diversity créé")
        
        print("\n" + "="*70)
        print(f"{len(models)} modèles initialisés avec succès!")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Erreur lors de l'initialisation: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


@app.route('/')
def home():
    """Page d'accueil de l'API"""
    available_models = list(models.keys())
    
    endpoints = {
        'info': {
            '/': 'GET - Informations sur l\'API',
            '/health': 'GET - État de l\'API',
            '/models': 'GET - Liste des modèles disponibles'
        },
        'movies': {
            '/movies': 'GET - Liste des films (pagination)',
            '/movie/<id>': 'GET - Détails d\'un film',
            '/user/<id>/ratings': 'GET - Ratings d\'un utilisateur'
        },
        'baseline': {
            '/recommend/hybrid': 'POST - Recommandations hybrides (CF + CB)',
            '/recommend/collaborative': 'POST - Recommandations CF',
            '/recommend/content-based': 'POST - Recommandations CB',
            '/collaborative/similar-users/<user_id>': 'GET - Utilisateurs similaires',
            '/collaborative/predict-rating': 'POST - Prédire un rating'
        },
        'advanced': {
            '/recommend/svd': 'POST - Recommandations SVD',
            '/recommend/svdpp': 'POST - Recommandations SVD++',
            '/recommend/ncf': 'POST - Recommandations NCF',
            '/recommend/ensemble': 'POST - Recommandations Ensemble',
            '/recommend/diverse': 'POST - Recommandations Diversifiées'
        },
        'comparison': {
            '/compare-models': 'POST - Compare tous les modèles',
            '/compare-baseline': 'POST - Compare CF, CB, Hybrid',
            '/compare-advanced': 'POST - Compare SVD, SVD++, NCF'
        }
    }
    
    return jsonify({
        'message': 'API de Recommandation de Films - Version Avancée',
        'version': '2.0.0',
        'dataset': f'MovieLens {dataset_name.upper()}' if dataset_name else 'Non chargé',
        'models_available': available_models,
        'n_models': len(available_models),
        'endpoints': endpoints,
        'status': 'ready' if models else 'not_initialized'
    })


@app.route('/health')
def health():
    """Vérifie l'état de l'API"""
    return jsonify({
        'status': 'healthy' if models else 'unhealthy',
        'models_loaded': len(models),
        'dataset': dataset_name,
        'movies_count': len(movies) if movies is not None else 0,
        'users_count': user_item_matrix.shape[0] if user_item_matrix is not None else 0
    })


@app.route('/models')
def get_models():
    """Liste des modèles disponibles"""
    model_info = {}
    
    for name, model in models.items():
        model_info[name] = {
            'type': model.__class__.__name__,
            'category': 'advanced' if name in ['SVD', 'SVD++', 'NCF', 'Ensemble', 'Diverse'] else 'baseline'
        }
    
    return jsonify({
        'models': model_info,
        'total': len(models)
    })


# ============================================================================
# ENDPOINTS BASELINE
# ============================================================================

@app.route('/recommend/hybrid', methods=['POST'])
def recommend_hybrid():
    """Recommandations hybrides"""
    data = request.get_json()
    
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        recommendations = models['Hybrid'].recommend(user_id, n_recommendations)
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'predicted_score': float(score),
                'method': 'hybrid'
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'Hybrid (CF: 60% + CB: 40%)',
            'n_recommendations': len(result),
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/recommend/collaborative', methods=['POST'])
def recommend_collaborative():
    """Recommandations CF"""
    data = request.get_json()
    
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        recommendations = models['CF'].recommend(user_id, user_item_matrix, n_recommendations)
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'predicted_score': float(score)
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'Collaborative Filtering',
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/recommend/content-based', methods=['POST'])
def recommend_content_based():
    """Recommandations CB"""
    data = request.get_json()
    
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        user_idx = list(user_item_matrix.index).index(user_id)
        user_ratings = user_item_matrix.iloc[user_idx]
        
        recommendations = models['CB'].recommend_for_user(user_ratings, n_recommendations)
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'similarity_score': float(score)
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'Content-Based Filtering',
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# ENDPOINTS AVANCÉS
# ============================================================================

@app.route('/recommend/svd', methods=['POST'])
def recommend_svd():
    """Recommandations SVD"""
    if 'SVD' not in models:
        return jsonify({'error': 'Modèle SVD non disponible'}), 404
    
    data = request.get_json()
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        recommendations = models['SVD'].recommend(user_id, user_item_matrix, n_recommendations)
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'predicted_score': float(score)
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'Matrix Factorization SVD',
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/recommend/svdpp', methods=['POST'])
def recommend_svdpp():
    """Recommandations SVD++"""
    if 'SVD++' not in models:
        return jsonify({'error': 'Modèle SVD++ non disponible'}), 404
    
    data = request.get_json()
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        # SVD++ utilise la même méthode que SVD
        recommendations = models['SVD++'].recommend(user_id, user_item_matrix, n_recommendations)
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'predicted_score': float(score)
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'SVD++ (with implicit feedback)',
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/recommend/ensemble', methods=['POST'])
def recommend_ensemble():
    """Recommandations Ensemble"""
    if 'Ensemble' not in models:
        return jsonify({'error': 'Modèle Ensemble non disponible'}), 404
    
    data = request.get_json()
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        recommendations = models['Ensemble'].recommend(user_item_matrix, user_id, n_recommendations)
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'predicted_score': float(score)
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'Ensemble (SVD + SVD++ + Hybrid)',
            'weights': 'SVD: 35%, SVD++: 35%, Hybrid: 30%',
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/recommend/diverse', methods=['POST'])
def recommend_diverse():
    """Recommandations avec diversité maximale"""
    if 'Diverse' not in models:
        return jsonify({'error': 'Modèle Diversity non disponible'}), 404
    
    data = request.get_json()
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recommendations = data.get('n_recommendations', 10)
    
    try:
        recommendations = models['Diverse'].recommend_with_diversity(
            user_id, 
            movies, 
            user_item_matrix, 
            n_recommendations
        )
        
        result = []
        for movie_id, score in recommendations:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'combined_score': float(score)
            })
        
        return jsonify({
            'user_id': user_id,
            'method': 'Diverse Recommendations (Ensemble + Diversity)',
            'diversity_weight': '30%',
            'recommendations': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# ENDPOINTS DE COMPARAISON
# ============================================================================

@app.route('/compare-models', methods=['POST'])
def compare_all_models():
    """Compare tous les modèles disponibles"""
    data = request.get_json()
    
    if not data or 'user_id' not in data:
        return jsonify({'error': 'user_id requis'}), 400
    
    user_id = data['user_id']
    n_recs = data.get('n_recommendations', 5)
    
    try:
        comparison = {
            'user_id': user_id,
            'baseline': {},
            'advanced': {}
        }
        
        # Baseline models
        for model_name in ['CF', 'CB', 'Hybrid']:
            if model_name in models:
                try:
                    if model_name == 'CB':
                        user_idx = list(user_item_matrix.index).index(user_id)
                        user_ratings = user_item_matrix.iloc[user_idx]
                        recs = models[model_name].recommend_for_user(user_ratings, n_recs)
                    else:
                        if model_name == 'CF':
                            recs = models[model_name].recommend(user_id, user_item_matrix, n_recs)
                        else:
                            recs = models[model_name].recommend(user_id, n_recs)
                    
                    comparison['baseline'][model_name] = [
                        {
                            'movie_id': int(mid),
                            'title': movies[movies['movieId'] == mid].iloc[0]['title'],
                            'score': float(score)
                        }
                        for mid, score in recs
                    ]
                except:
                    comparison['baseline'][model_name] = []
        
        # Advanced models
        for model_name in ['SVD', 'SVD++', 'Ensemble']:
            if model_name in models:
                try:
                    if model_name == 'Ensemble':
                        recs = models[model_name].recommend(user_item_matrix, user_id, n_recs)
                    else:
                        recs = models[model_name].recommend(user_id, user_item_matrix, n_recs)
                    
                    comparison['advanced'][model_name] = [
                        {
                            'movie_id': int(mid),
                            'title': movies[movies['movieId'] == mid].iloc[0]['title'],
                            'score': float(score)
                        }
                        for mid, score in recs
                    ]
                except:
                    comparison['advanced'][model_name] = []
        
        return jsonify(comparison)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# ENDPOINTS GÉNÉRAUX
# ============================================================================

@app.route('/movies', methods=['GET'])
def get_movies():
    """Liste des films avec pagination"""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    genre_filter = request.args.get('genre', None, type=str)
    
    try:
        if genre_filter:
            filtered_movies = movies[movies['genres'].str.contains(genre_filter, case=False, na=False)]
        else:
            filtered_movies = movies
        
        start = (page - 1) * per_page
        end = start + per_page
        
        movies_subset = filtered_movies[['movieId', 'title', 'genres']].iloc[start:end]
        
        return jsonify({
            'page': page,
            'per_page': per_page,
            'total': len(filtered_movies),
            'filter': genre_filter,
            'movies': movies_subset.to_dict('records')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/movie/<int:movie_id>', methods=['GET'])
def get_movie(movie_id):
    """Détails d'un film"""
    try:
        movie = movies[movies['movieId'] == movie_id]
        
        if movie.empty:
            return jsonify({'error': 'Film non trouvé'}), 404
        
        movie_info = movie.iloc[0]
        
        # Films similaires
        similar = []
        if 'CB' in models:
            try:
                similar = models['CB'].get_similar_movies(movie_id, n_similar=5)
            except:
                pass
        
        return jsonify({
            'movie_id': int(movie_id),
            'title': movie_info['title'],
            'genres': movie_info.get('genres', 'N/A'),
            'year': movie_info.get('year', 'N/A'),
            'similar_movies': similar
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/user/<int:user_id>/ratings', methods=['GET'])
def get_user_ratings(user_id):
    """Ratings d'un utilisateur"""
    try:
        user_idx = list(user_item_matrix.index).index(user_id)
        user_ratings = user_item_matrix.iloc[user_idx]
        rated_movies = user_ratings[user_ratings > 0]
        
        result = []
        for movie_id, rating in rated_movies.items():
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            result.append({
                'movie_id': int(movie_id),
                'title': movie_info['title'],
                'genres': movie_info.get('genres', 'N/A'),
                'rating': float(rating)
            })
        
        result = sorted(result, key=lambda x: x['rating'], reverse=True)
        
        ratings_array = [r['rating'] for r in result]
        stats = {
            'total_ratings': len(result),
            'average_rating': float(np.mean(ratings_array)) if ratings_array else 0,
            'max_rating': float(np.max(ratings_array)) if ratings_array else 0,
            'min_rating': float(np.min(ratings_array)) if ratings_array else 0
        }
        
        return jsonify({
            'user_id': user_id,
            'statistics': stats,
            'ratings': result
        })
    
    except ValueError:
        return jsonify({'error': 'Utilisateur non trouvé'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Initialiser les modèles
    success = initialize_models()
    
    if not success:
        print("\n Échec de l'initialisation. L'API ne démarrera pas.")
        print("Lancez d'abord: python quick_setup.py latest-small")
        exit(1)
    
    # Démarrer l'API
    print("\n" + "="*70)
    print("Démarrage de l'API...")
    print("="*70)
    print(f"\nURL: http://localhost:5000")
    print(f"Dataset: MovieLens {dataset_name.upper()}")
    print(f"Modèles: {len(models)}")
    print(f"\nTest: curl http://localhost:5000/")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
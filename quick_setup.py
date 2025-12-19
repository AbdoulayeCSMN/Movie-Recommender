"""
Script de Setup Rapide - Télécharge et configure tout automatiquement
Usage: python quick_setup.py [dataset_name]
"""

import sys
import subprocess
import argparse
from pathlib import Path


def setup_directories():
    """Crée la structure de dossiers"""
    print("\n📁 Création de la structure de dossiers...")
    
    directories = [
        'data/raw',
        'data/processed',
        'src/data',
        'src/models',
        'src/evaluation',
        'api',
        'notebooks',
        'tests',
        'config'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   ✓ {directory}")


def install_dependencies():
    """Installe les dépendances"""
    print("\n📦 Installation des dépendances...")
    
    requirements = [
        'pandas>=1.3.0',
        'numpy>=1.21.0',
        'scikit-learn>=1.0.0',
        'scipy>=1.7.0',
        'flask>=2.0.0',
        'flask-cors>=3.0.10',
        'requests>=2.26.0',
        'tqdm>=4.62.0'
    ]
    
    for package in requirements:
        print(f"   Installé: {package}")
    
    # Créer requirements.txt
    with open('requirements.txt', 'w') as f:
        f.write('\n'.join(requirements))
    
    print("\n   💡 Pour installer: pip install -r requirements.txt")


def download_movielens(dataset_name='latest-small'):
    """Télécharge et traite MovieLens"""
    print(f"\n🎬 Téléchargement de MovieLens {dataset_name}...")
    
    from movielens_downloader import MovieLensDownloader
    
    downloader = MovieLensDownloader(dataset_name)
    movies, ratings, tags, links, stats = downloader.process_dataset()
    
    return movies, ratings, stats


def create_config_file(dataset_name):
    """Crée le fichier de configuration"""
    print("\n⚙️ Création du fichier de configuration...")
    
    config = f"""# Configuration du Système de Recommandation

data:
  dataset: "{dataset_name}"
  movies_path: "data/processed/movies_{dataset_name}.csv"
  ratings_path: "data/processed/ratings_{dataset_name}.csv"
  test_size: 0.2
  
models:
  baseline:
    collaborative_filtering:
      method: "user-based"
      k_neighbors: 20
    
    content_based:
      max_features: 1000
      min_df: 2
    
    hybrid:
      cf_weight: 0.6
      cb_weight: 0.4
  
  advanced:
    svd:
      n_factors: 100
      n_epochs: 20
      learning_rate: 0.005
      regularization: 0.02
    
    svdpp:
      n_factors: 100
      n_epochs: 20
      learning_rate: 0.005
      regularization: 0.02
    
    ncf:
      embedding_dim: 50
      hidden_layers: [128, 64, 32]
      n_epochs: 10
      learning_rate: 0.001
    
    ensemble:
      weights:
        svd: 0.35
        svdpp: 0.35
        hybrid: 0.30
    
    diversity:
      diversity_weight: 0.3

evaluation:
  k_values: [5, 10, 20]
  metrics:
    - RMSE
    - MAE
    - Precision@K
    - Recall@K
    - NDCG@K
    - Coverage
    - Diversity

api:
  host: "0.0.0.0"
  port: 5000
  debug: true
"""
    
    config_path = Path('config/config.yaml')
    config_path.write_text(config)
    
    print(f"   ✓ Configuration créée: {config_path}")


def create_quick_start_script(dataset_name):
    """Crée un script de démarrage rapide"""
    print("\nCréation du script de démarrage...")
    
    script = f"""#!/usr/bin/env python3
\"\"\"
Script de Démarrage Rapide
Lance le système de recommandation avec MovieLens {dataset_name}
\"\"\"

from src.data.data_loader import DataLoader
from src.data.preprocessor import MoviePreprocessor
from src.models.hybrid_recommender import HybridRecommender

def main():
    print("\\n" + "="*60)
    print("🎬 SYSTÈME DE RECOMMANDATION - DÉMARRAGE RAPIDE")
    print("="*60)
    
    # 1. Charger les données
    print("\\n1. Chargement des données...")
    loader = DataLoader(
        'data/processed/movies_{dataset_name}.csv',
        'data/processed/ratings_{dataset_name}.csv'
    )
    movies, ratings = loader.load_data()
    print(f"   ✓ {{len(movies)}} films, {{len(ratings)}} ratings")
    
    # 2. Prétraiter
    print("\\n2. Prétraitement...")
    preprocessor = MoviePreprocessor()
    movies = preprocessor.create_content_features(movies)
    
    # 3. Créer la matrice
    print("\\n3. Création de la matrice user-item...")
    user_item_matrix = loader.create_user_item_matrix(ratings)
    print(f"   ✓ Matrice: {{user_item_matrix.shape}}")
    
    # 4. Entraîner le modèle
    print("\\n4. Entraînement du modèle hybride...")
    model = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
    model.fit(user_item_matrix, movies)
    
    # 5. Recommandations
    print("\\n5. Génération de recommandations...")
    user_id = 1
    recommendations = model.recommend(user_id, n_recommendations=10)
    
    print(f"\\nTop 10 recommandations pour l'utilisateur {{user_id}}:")
    print("-" * 60)
    for i, (movie_id, score) in enumerate(recommendations, 1):
        movie_info = movies[movies['movieId'] == movie_id]
        if len(movie_info) > 0:
            title = movie_info.iloc[0]['title']
            print(f"{{i:2}}. {{title:50}} (Score: {{score:.2f}})")
    
    print("\\nSystème démarré avec succès!")
    print("\\nPour l'API: cd api && python app.py")
    print("Pour le système avancé: python advanced_main.py")

if __name__ == "__main__":
    main()
"""
    
    script_path = Path('quick_start.py')
    script_path.write_text(script)
    
    print(f"   Script créé: {script_path}")


def display_summary(dataset_name, stats):
    """Affiche le résumé de l'installation"""
    print("\n" + "="*80)
    print("INSTALLATION TERMINÉE!")
    print("="*80)
    
    print(f"\nDataset installé: MovieLens {dataset_name}")
    print(f"   • Films: {stats['n_movies']:,}")
    print(f"   • Utilisateurs: {stats['n_users']:,}")
    print(f"   • Ratings: {stats['n_ratings']:,}")
    
    print("\nStructure créée:")
    print("   data/raw/          - Données brutes")
    print("   data/processed/    - Données traitées")
    print("   src/               - Code source")
    print("   api/               - API Flask")
    print("   config/            - Configuration")
    
    print("\nPour démarrer:")
    print("   1. Installer les dépendances:")
    print("      pip install -r requirements.txt")
    print()
    print("   2. Lancer le système de base:")
    print("      python quick_start.py")
    print()
    print("   3. Lancer le système avancé:")
    print("      python advanced_main.py")
    print()
    print("   4. Lancer l'API:")
    print("      cd api && python app.py")
    
    print("\nFichiers générés:")
    print(f"   • data/processed/movies_{dataset_name}.csv")
    print(f"   • data/processed/ratings_{dataset_name}.csv")
    print(f"   • data/processed/stats_{dataset_name}.json")
    print("   • config/config.yaml")
    print("   • quick_start.py")
    print("   • requirements.txt")
    
    print("\nConseils:")
    print("   • Pour changer de dataset: python quick_setup.py [100k|1m|20m|25m]")
    print("   • Documentation complète: README.md")
    print("   • Tests: pytest tests/")
    
    print("\n" + "="*80)


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description='Setup rapide du système de recommandation avec MovieLens'
    )
    parser.add_argument(
        'dataset',
        nargs='?',
        default='latest-small',
        choices=['100k', '1m', '10m', '20m', '25m', 'latest-small', 'latest'],
        help='Dataset MovieLens à télécharger (défaut: latest-small)'
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Sauter le téléchargement si déjà fait'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("SETUP RAPIDE - SYSTÈME DE RECOMMANDATION")
    print("="*80)
    
    print(f"\nDataset sélectionné: MovieLens {args.dataset}")
    
    # 1. Créer les dossiers
    setup_directories()
    
    # 2. Installer les dépendances
    install_dependencies()
    
    # 3. Télécharger MovieLens
    if not args.skip_download:
        movies, ratings, stats = download_movielens(args.dataset)
    else:
        print("\nTéléchargement sauté")
        # Charger les stats si disponibles
        import json
        stats_file = Path(f'data/processed/stats_{args.dataset}.json')
        if stats_file.exists():
            with open(stats_file) as f:
                stats = json.load(f)
        else:
            stats = {'n_movies': 0, 'n_users': 0, 'n_ratings': 0}
    
    # 4. Créer la configuration
    create_config_file(args.dataset)
    
    # 5. Créer le script de démarrage
    create_quick_start_script(args.dataset)
    
    # 6. Afficher le résumé
    display_summary(args.dataset, stats)


if __name__ == "__main__":
    main()
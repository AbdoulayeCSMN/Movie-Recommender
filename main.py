import time

from src.evaluation.metrics import update_system_with_fast_evaluation
from src.models.recommender_system import RecommenderSystem
from src.data.data_loader import MovieLensDataLoader
from src.data.preprocessor import MoviePreprocessor

def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print(" SYSTÈME COMPLET DE RECOMMANDATION MOVIELENS ")
    print("="*70)
    
    start_time = time.time()
    
    # Initialiser le système
    system = RecommenderSystem()
    update_system_with_fast_evaluation(system)
    system.evaluate_all_fast(k=10)
    
    # 1. Charger et préparer les données
    # OPTION 1: Fichiers .dat (MovieLens original)
    system.load_and_prepare(
        _loader = MovieLensDataLoader,
        _preprocessor = MoviePreprocessor,
        movies_path='data/processed/movies_1m.csv',
        ratings_path='data/processed/ratings_1m.csv',
        test_size=0.2
    )

    # 2. Entraîner tous les modèles
    system.train_all_models(use_advanced=False)
    
    # 3. Évaluer
    system.evaluate_all(k=10)
    
    # 4. Démonstration
    system.demo_recommendations(user_id=1, n=5)
    
    # 5. Résumé
    system.show_summary()
    
    # Temps total
    elapsed = time.time() - start_time
    print("\n" + "="*70)
    print(f"Temps total: {elapsed:.1f} secondes")
    print("="*70)
    
    return system


if __name__ == "__main__":
    system = main()
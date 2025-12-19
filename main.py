import time
from src.models.advanced_recommender import AdvancedRecommenderSystem


def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print(" SYSTÈME DE RECOMMANDATION AVANCÉ ")
    print("="*70)
    
    start_time = time.time()
    
    # Initialiser le système
    system = AdvancedRecommenderSystem()
    
    # 1. Charger et prétraiter les données
    loader = system.load_and_preprocess_data(
        'data/processed/movies_processed.csv',
        'data/processed/ratings_synthetic.csv'
    )
    
    # 2. Diviser en train/test
    train_data, test_data = loader.split_train_test(system.ratings, test_size=0.2)
    print(f"\nTrain: {len(train_data)} | Test: {len(test_data)}")
    
    # Recréer la matrice avec les données d'entraînement
    system.user_item_matrix = loader.create_user_item_matrix(train_data)
    
    # 3. Entraîner tous les modèles
    system.train_baseline_models()
    system.train_advanced_models()
    
    # 4. Créer l'ensemble et la diversité
    system.create_ensemble_model()
    system.add_diversity_enhancement()
    
    # 5. Évaluer les modèles
    system.evaluate_models(test_data)
    
    # 6. Démonstration des recommandations
    system.demonstrate_recommendations(user_id=1)
    
    # 7. Résumé des performances
    system.show_performance_summary()
    
    # Temps total
    elapsed_time = time.time() - start_time
    print("\n" + "="*70)
    print(f"  Temps d'exécution total: {elapsed_time:.2f} secondes")
    print("="*70)
    
    print("\n Système de recommandation avancé complété avec succès!")
    
    return system


if __name__ == "__main__":
    system = main()
import pandas as pd
import numpy as np
from typing import Tuple
import re

class MovieLensPreprocessor:
    """
    Prétraitement des données MovieLens pour les modèles de recommandation
    Compatible avec CF, CB et Hybrid models
    """
    
    def __init__(self):
        self.movies_df = None
        self.ratings_df = None
        self.users_df = None
        
    def load_movielens_data(self, movies_path: str, ratings_path: str, users_path: str = None):
        """
        Charge les données MovieLens depuis les fichiers .dat
        
        Args:
            movies_path: Chemin vers movies.dat
            ratings_path: Chemin vers ratings.dat
            users_path: Chemin vers users.dat (optionnel)
        """
        print("="*70)
        print("CHARGEMENT DES DONNÉES MOVIELENS")
        print("="*70)
        
        # Charger les films (MovieID::Title::Genres)
        print("\n1. Chargement des films...")
        self.movies_df = pd.read_csv(
            movies_path,
            sep='::',
            engine='python',
            names=['movieId', 'title', 'genres'],
            encoding='latin-1'
        )
        print(f"   {len(self.movies_df)} films chargés")
        
        # Charger les ratings (UserID::MovieID::Rating::Timestamp)
        print("\n2. Chargement des ratings...")
        self.ratings_df = pd.read_csv(
            ratings_path,
            sep='::',
            engine='python',
            names=['userId', 'movieId', 'rating', 'timestamp'],
            encoding='latin-1'
        )
        print(f"   {len(self.ratings_df)} ratings chargés")
        
        # Charger les utilisateurs (optionnel)
        if users_path:
            print("\n3. Chargement des utilisateurs...")
            self.users_df = pd.read_csv(
                users_path,
                sep='::',
                engine='python',
                names=['userId', 'gender', 'age', 'occupation', 'zipcode'],
                encoding='latin-1'
            )
            print(f"   {len(self.users_df)} utilisateurs chargés")
        
        return self.movies_df, self.ratings_df
    
    def process_movies(self):
        """
        Traite les données des films pour le Content-Based Filtering
        """
        print("\n" + "="*70)
        print("PRÉTRAITEMENT DES FILMS")
        print("="*70)
        
        # 1. Extraire l'année du titre
        print("\n1. Extraction de l'année...")
        self.movies_df['year'] = self.movies_df['title'].str.extract(r'\((\d{4})\)')[0]
        self.movies_df['year'] = pd.to_numeric(self.movies_df['year'], errors='coerce')
        
        # Nettoyer le titre (enlever l'année)
        self.movies_df['title_clean'] = self.movies_df['title'].str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True)
        
        print(f"   Années extraites: {self.movies_df['year'].notna().sum()} films")
        
        # 2. Traiter les genres
        print("\n2. Traitement des genres...")
        
        # Séparer les genres (format: "Action|Adventure|Sci-Fi")
        self.movies_df['genres_list'] = self.movies_df['genres'].str.split('|')
        
        # Créer une colonne pour le Content-Based (espace au lieu de pipe)
        self.movies_df['genres'] = self.movies_df['genres'].str.replace('|', ' ')
        
        # One-hot encoding des genres
        all_genres = set()
        for genres in self.movies_df['genres_list']:
            if isinstance(genres, list):
                all_genres.update(genres)
        
        print(f"   {len(all_genres)} genres trouvés: {sorted(all_genres)}")
        
        for genre in all_genres:
            self.movies_df[f'genre_{genre}'] = self.movies_df['genres_list'].apply(
                lambda x: 1 if isinstance(x, list) and genre in x else 0
            )
        
        # 3. Créer des features pour le Content-Based
        print("\n3. Création des features textuelles...")
        
        # Combiner titre et genres pour la similarité
        self.movies_df['content'] = (
            self.movies_df['title_clean'].fillna('') + ' ' +
            self.movies_df['genres'].fillna('')
        )
        
        print("   Features textuelles créées")
        
        # 4. Statistiques
        print("\n4. Statistiques des films:")
        print(f"   - Nombre de films: {len(self.movies_df)}")
        print(f"   - Période: {self.movies_df['year'].min():.0f} - {self.movies_df['year'].max():.0f}")
        print(f"   - Films sans année: {self.movies_df['year'].isna().sum()}")
        
        return self.movies_df
    
    def process_ratings(self):
        """
        Traite les ratings pour le Collaborative Filtering
        """
        print("\n" + "="*70)
        print("PRÉTRAITEMENT DES RATINGS")
        print("="*70)
        
        # Statistiques initiales
        print("\n1. Statistiques des ratings:")
        print(f"   - Nombre de ratings: {len(self.ratings_df)}")
        print(f"   - Nombre d'utilisateurs: {self.ratings_df['userId'].nunique()}")
        print(f"   - Nombre de films notés: {self.ratings_df['movieId'].nunique()}")
        print(f"   - Rating moyen: {self.ratings_df['rating'].mean():.2f}")
        print(f"   - Distribution des ratings:")
        for rating in sorted(self.ratings_df['rating'].unique()):
            count = (self.ratings_df['rating'] == rating).sum()
            pct = count / len(self.ratings_df) * 100
            print(f"     {rating}: {count:,} ({pct:.1f}%)")
        
        # Filtrer les films qui ne sont pas dans movies_df
        print("\n2. Filtrage des données...")
        initial_count = len(self.ratings_df)
        self.ratings_df = self.ratings_df[
            self.ratings_df['movieId'].isin(self.movies_df['movieId'])
        ]
        filtered = initial_count - len(self.ratings_df)
        if filtered > 0:
            print(f"   {filtered} ratings supprimés (films inexistants)")
        
        # Sparsité de la matrice
        n_users = self.ratings_df['userId'].nunique()
        n_movies = self.ratings_df['movieId'].nunique()
        sparsity = 1 - (len(self.ratings_df) / (n_users * n_movies))
        print(f"\n3. Sparsité de la matrice: {sparsity*100:.2f}%")
        
        return self.ratings_df
    
    def create_user_item_matrix(self):
        """
        Crée la matrice user-item pour le Collaborative Filtering
        """
        print("\n" + "="*70)
        print("CRÉATION DE LA MATRICE USER-ITEM")
        print("="*70)
        
        # Créer la matrice pivot
        user_item_matrix = self.ratings_df.pivot_table(
            index='userId',
            columns='movieId',
            values='rating',
            fill_value=0
        )
        
        print(f"\nDimensions de la matrice: {user_item_matrix.shape}")
        print(f"  - Utilisateurs: {user_item_matrix.shape[0]}")
        print(f"  - Films: {user_item_matrix.shape[1]}")
        print(f"  - Valeurs non-nulles: {(user_item_matrix > 0).sum().sum():,}")
        
        return user_item_matrix
    
    def split_train_test(self, test_size: float = 0.2, random_state: int = 42):
        """
        Divise les ratings en train/test
        
        Args:
            test_size: Proportion du test set (0.2 = 20%)
            random_state: Seed pour la reproductibilité
        """
        print("\n" + "="*70)
        print("DIVISION TRAIN/TEST")
        print("="*70)
        
        # Mélanger et diviser
        ratings_shuffled = self.ratings_df.sample(
            frac=1, 
            random_state=random_state
        ).reset_index(drop=True)
        
        split_idx = int(len(ratings_shuffled) * (1 - test_size))
        
        train_data = ratings_shuffled[:split_idx]
        test_data = ratings_shuffled[split_idx:]
        
        print(f"\nTrain set: {len(train_data):,} ratings ({(1-test_size)*100:.0f}%)")
        print(f"Test set:  {len(test_data):,} ratings ({test_size*100:.0f}%)")
        
        # Créer la matrice user-item du train
        train_matrix = train_data.pivot_table(
            index='userId',
            columns='movieId',
            values='rating',
            fill_value=0
        )
        
        return train_data, test_data, train_matrix
    
    def get_statistics(self):
        """
        Affiche des statistiques complètes
        """
        print("\n" + "="*70)
        print("STATISTIQUES COMPLÈTES")
        print("="*70)
        
        if self.movies_df is not None:
            print("\n FILMS:")
            print(f"  - Total: {len(self.movies_df)}")
            print(f"  - Genres uniques: {self.movies_df['genres'].nunique()}")
            
        if self.ratings_df is not None:
            print("\n RATINGS:")
            print(f"  - Total: {len(self.ratings_df):,}")
            print(f"  - Utilisateurs: {self.ratings_df['userId'].nunique():,}")
            print(f"  - Films notés: {self.ratings_df['movieId'].nunique():,}")
            print(f"  - Moyenne: {self.ratings_df['rating'].mean():.2f}/5.0")
            
            # Ratings par utilisateur
            ratings_per_user = self.ratings_df.groupby('userId').size()
            print(f"\n Ratings par utilisateur:")
            print(f"  - Minimum: {ratings_per_user.min()}")
            print(f"  - Médiane: {ratings_per_user.median():.0f}")
            print(f"  - Maximum: {ratings_per_user.max()}")
            
            # Ratings par film
            ratings_per_movie = self.ratings_df.groupby('movieId').size()
            print(f"\n Ratings par film:")
            print(f"  - Minimum: {ratings_per_movie.min()}")
            print(f"  - Médiane: {ratings_per_movie.median():.0f}")
            print(f"  - Maximum: {ratings_per_movie.max()}")
        
        if self.users_df is not None:
            print("\n UTILISATEURS:")
            print(f"  - Total: {len(self.users_df)}")
            print(f"  - Genres: {self.users_df['gender'].value_counts().to_dict()}")
    
    def save_processed_data(self, movies_output: str, ratings_output: str):
        """
        Sauvegarde les données traitées au format CSV
        """
        print("\n" + "="*70)
        print("SAUVEGARDE DES DONNÉES")
        print("="*70)
        
        # Sauvegarder les films
        if self.movies_df is not None:
            self.movies_df.to_csv(movies_output, index=False)
            print(f"\n Films sauvegardés: {movies_output}")
            print(f"  - {len(self.movies_df)} lignes")
            print(f"  - {len(self.movies_df.columns)} colonnes")
        
        # Sauvegarder les ratings
        if self.ratings_df is not None:
            self.ratings_df.to_csv(ratings_output, index=False)
            print(f"\n Ratings sauvegardés: {ratings_output}")
            print(f"  - {len(self.ratings_df):,} lignes")
            print(f"  - {len(self.ratings_df.columns)} colonnes")
    
    def process_all(self, 
                   movies_path: str,
                   ratings_path: str,
                   users_path: str = None,
                   output_movies: str = 'data/processed/movies_processed.csv',
                   output_ratings: str = 'data/processed/ratings_processed.csv') -> Tuple:
        """
        Pipeline complet de preprocessing
        
        Returns:
            movies_df, ratings_df, user_item_matrix
        """
        print("\n" + "="*70)
        print("PIPELINE COMPLET DE PREPROCESSING")
        print("="*70)
        
        # 1. Charger les données
        self.load_movielens_data(movies_path, ratings_path, users_path)
        
        # 2. Traiter les films
        self.process_movies()
        
        # 3. Traiter les ratings
        self.process_ratings()
        
        # 4. Créer la matrice user-item
        user_item_matrix = self.create_user_item_matrix()
        
        # 5. Statistiques
        self.get_statistics()
        
        # 6. Sauvegarder
        self.save_processed_data(output_movies, output_ratings)
        
        print("\n" + "="*70)
        print("PREPROCESSING TERMINÉ AVEC SUCCÈS!")
        print("="*70)
        
        return self.movies_df, self.ratings_df, user_item_matrix


# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

def main():
    """Exemple d'utilisation du preprocessor"""
    
    # Initialiser le preprocessor
    preprocessor = MovieLensPreprocessor()
    
    # Pipeline complet
    movies_df, ratings_df, user_item_matrix = preprocessor.process_all(
        movies_path='data/raw/movies.dat',
        ratings_path='data/raw/ratings.dat',
        users_path='data/raw/users.dat',  # Optionnel
        output_movies='data/processed/movies_processed.csv',
        output_ratings='data/processed/ratings_processed.csv'
    )
    
    # Diviser en train/test
    train_data, test_data, train_matrix = preprocessor.split_train_test(
        test_size=0.2,
        random_state=42
    )
    
    print("\n DONNÉES PRÊTES POUR L'ENTRAÎNEMENT:")
    print(f"  - movies_df: {movies_df.shape}")
    print(f"  - train_data: {len(train_data):,} ratings")
    print(f"  - test_data: {len(test_data):,} ratings")
    print(f"  - train_matrix: {train_matrix.shape}")
    
    return movies_df, train_data, test_data, train_matrix


if __name__ == "__main__":
    main()
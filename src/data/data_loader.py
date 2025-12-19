import pandas as pd
import numpy as np
from typing import Tuple, Dict

class DataLoader:
    """Charge et prépare les données pour le système de recommandation"""
    
    def __init__(self, movies_path: str, ratings_path: str):
        self.movies_path = movies_path
        self.ratings_path = ratings_path
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Charge les fichiers movies et ratings"""
        movies = pd.read_csv(self.movies_path)
        ratings = pd.read_csv(self.ratings_path)
        
        # Standardiser les noms de colonnes
        movies = self._standardize_movie_columns(movies)
        ratings = self._standardize_rating_columns(ratings)
        
        return movies, ratings
    
    def _standardize_movie_columns(self, movies: pd.DataFrame) -> pd.DataFrame:
        """Standardise les noms de colonnes des films"""
        # Mapping des noms possibles vers les noms standards
        column_mapping = {
            # ID du film
            'id': 'movieId',
            'movie_id': 'movieId',
            'film_id': 'movieId',
            
            # Titre
            'title': 'title',
            'movie_title': 'title',
            'name': 'title',
            
            # Genres (peut être string ou déjà splitté)
            'genres': 'genres',
            'genre': 'genres',
            'categories': 'genres',
            'genres_str': 'genres',
            
            # Année
            'year': 'year',
            'release_year': 'year',
            'production_year': 'year',
            
            # Date de sortie
            'release_date': 'release_date',
            'date': 'release_date',
            
            # Notes
            'vote_average': 'rating',
            'rating': 'rating',
            'average_rating': 'rating',
            'score': 'rating',
            
            # Popularité
            'popularity': 'popularity',
            'popular': 'popularity',
            
            # Budget et Revenue
            'budget': 'budget',
            'revenue': 'revenue',
            'box_office': 'revenue',
            
            # Runtime
            'runtime': 'runtime',
            'duration': 'runtime',
            'length': 'runtime',
            
            # Overview
            'overview': 'overview',
            'description': 'overview',
            'summary': 'overview',
            
            # Keywords
            'keywords': 'keywords',
            'tags': 'keywords',
            
            # Cast
            'cast': 'cast',
            'actors': 'cast',
            
            # Director
            'director': 'director',
            'director_name': 'director'
        }
        
        # Appliquer le mapping
        movies_renamed = movies.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in movies_renamed.columns and old_name != new_name:
                movies_renamed.rename(columns={old_name: new_name}, inplace=True)
        
        # S'assurer que movieId existe
        if 'movieId' not in movies_renamed.columns:
            if movies_renamed.index.name in ['id', 'movieId']:
                movies_renamed.reset_index(inplace=True)
                movies_renamed.rename(columns={movies_renamed.columns[0]: 'movieId'}, inplace=True)
            else:
                # Créer un ID si aucun n'existe
                movies_renamed['movieId'] = range(1, len(movies_renamed) + 1)
        
        return movies_renamed
    
    def _standardize_rating_columns(self, ratings: pd.DataFrame) -> pd.DataFrame:
        """Standardise les noms de colonnes des ratings"""
        column_mapping = {
            'user_id': 'userId',
            'userid': 'userId',
            'user': 'userId',
            
            'movie_id': 'movieId',
            'movieid': 'movieId',
            'film_id': 'movieId',
            'item_id': 'movieId',
            
            'rating': 'rating',
            'score': 'rating',
            'rate': 'rating'
        }
        
        ratings_renamed = ratings.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in ratings_renamed.columns and old_name != new_name:
                ratings_renamed.rename(columns={old_name: new_name}, inplace=True)
        
        return ratings_renamed
    
    def create_user_item_matrix(self, ratings: pd.DataFrame) -> pd.DataFrame:
        """Crée la matrice utilisateur-item"""
        user_item_matrix = ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        )
        return user_item_matrix.fillna(0)
    
    def split_train_test(self, ratings: pd.DataFrame, test_size: float = 0.2):
        """Divise les données en train/test"""
        from sklearn.model_selection import train_test_split
        
        train, test = train_test_split(
            ratings, 
            test_size=test_size, 
            random_state=42
        )
        return train, test


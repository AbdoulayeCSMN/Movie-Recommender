import json
import ast

import numpy as np
import pandas as pd

class MoviePreprocessor:
    """Prétraite les données des films - Compatible avec différents formats"""
    
    def __init__(self):
        self.genre_columns = []
    
    def extract_genres(self, movies: pd.DataFrame) -> pd.DataFrame:
        """Extrait et encode les genres des films - Gère plusieurs formats"""
        
        if 'genres' not in movies.columns:
            print("Colonne 'genres' non trouvée")
            return movies
        
        # Déterminer le format de la colonne genres
        sample = str(movies['genres'].iloc[0])
        
        if '[' in sample or '{' in sample:
            # Format JSON/Dict: [{"name": "Action"}, {"name": "Drama"}]
            print("   Format détecté: JSON")
            movies['genres_list'] = movies['genres'].apply(self._parse_json_genres)
        
        elif '|' in sample:
            # Format pipe-separated: "Action|Drama|Sci-Fi"
            print("   Format détecté: Pipe-separated")
            movies['genres_list'] = movies['genres'].str.split('|')
        
        elif ' ' in sample and not any(sep in sample for sep in ['|', ',', ';']):
            # Format space-separated: "Action Drama Sci-Fi"
            print("   Format détecté: Space-separated")
            movies['genres_list'] = movies['genres'].str.split()
        
        elif ',' in sample:
            # Format comma-separated: "Action, Drama, Sci-Fi"
            print("   Format détecté: Comma-separated")
            movies['genres_list'] = movies['genres'].str.split(',')
            movies['genres_list'] = movies['genres_list'].apply(
                lambda x: [g.strip() for g in x] if isinstance(x, list) else []
            )
        
        else:
            # Single genre ou format inconnu
            print("   Format détecté: Single genre")
            movies['genres_list'] = movies['genres'].apply(lambda x: [str(x)] if pd.notna(x) else [])
        
        # Nettoyer la liste des genres
        movies['genres_list'] = movies['genres_list'].apply(
            lambda x: [g.strip() for g in x if g and g.strip()] if isinstance(x, list) else []
        )
        
        # One-hot encoding des genres
        all_genres = set()
        for genres in movies['genres_list']:
            if isinstance(genres, list):
                all_genres.update(genres)
        
        # Nettoyer les genres vides
        all_genres = {g for g in all_genres if g and g.strip() and g != 'nan'}
        
        print(f"   Genres trouvés: {len(all_genres)}")
        if len(all_genres) > 0:
            print(f"   Exemples: {list(all_genres)[:5]}")
        
        for genre in all_genres:
            movies[f'genre_{genre}'] = movies['genres_list'].apply(
                lambda x: 1 if isinstance(x, list) and genre in x else 0
            )
        
        self.genre_columns = [col for col in movies.columns if col.startswith('genre_')]
        
        return movies
    
    def _parse_json_genres(self, x):
        """Parse les genres depuis format JSON/Dict"""
        try:
            if pd.isna(x) or x == '':
                return []
            
            # Convertir string en structure Python
            if isinstance(x, str):
                # Remplacer single quotes par double quotes pour JSON valide
                x = x.replace("'", '"')
                try:
                    data = json.loads(x)
                except json.JSONDecodeError:
                    # Essayer avec ast.literal_eval
                    x = x.replace('"', "'")
                    data = ast.literal_eval(x)
            else:
                data = x
            
            # Extraire les noms
            if isinstance(data, list):
                genres = []
                for item in data:
                    if isinstance(item, dict):
                        if 'name' in item:
                            genres.append(item['name'])
                        elif 'genre' in item:
                            genres.append(item['genre'])
                    elif isinstance(item, str):
                        genres.append(item)
                return genres
            
            return []
        except Exception as e:
            return []
    
    def extract_year(self, movies: pd.DataFrame) -> pd.DataFrame:
        """Extrait l'année depuis différentes sources"""
        
        if 'year' not in movies.columns:
            # Essayer d'extraire depuis release_date
            if 'release_date' in movies.columns:
                print("   Extraction de l'année depuis 'release_date'...")
                movies['release_date_parsed'] = pd.to_datetime(
                    movies['release_date'], 
                    errors='coerce'
                )
                movies['year'] = movies['release_date_parsed'].dt.year
            
            # Essayer d'extraire depuis le titre (ex: "Avatar (2009)")
            elif 'title' in movies.columns:
                print("   Tentative d'extraction de l'année depuis le titre...")
                movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')[0]
                movies['year'] = pd.to_numeric(movies['year'], errors='coerce')
            
            else:
                print("   Impossible d'extraire l'année")
                movies['year'] = np.nan
        
        return movies
    
    def create_content_features(self, movies: pd.DataFrame) -> pd.DataFrame:
        """Crée des features pour content-based filtering"""
        
        print("\nCréation des features content-based...")
        
        # Extraire les genres
        print("1. Extraction des genres...")
        movies = self.extract_genres(movies)
        
        # Extraire l'année
        print("2. Extraction de l'année...")
        movies = self.extract_year(movies)
        
        # Normaliser l'année si disponible
        if 'year' in movies.columns:
            year_valid = movies[movies['year'].notna()]['year']
            if len(year_valid) > 0:
                min_year = year_valid.min()
                max_year = year_valid.max()
                if max_year > min_year:
                    movies['year_normalized'] = (movies['year'] - min_year) / (max_year - min_year)
                else:
                    movies['year_normalized'] = 0.5
                print(f"   Années: {min_year:.0f} - {max_year:.0f}")
        
        # Créer une feature textuelle combinée pour TF-IDF
        print("3. Création de la feature 'content'...")
        content_parts = []
        
        # Ajouter les genres
        if 'genres_list' in movies.columns:
            movies['genres_str'] = movies['genres_list'].apply(
                lambda x: ' '.join(x) if isinstance(x, list) else ''
            )
            content_parts.append('genres_str')
        
        # Ajouter le titre
        if 'title' in movies.columns:
            movies['title_clean'] = movies['title'].fillna('').str.lower()
            content_parts.append('title_clean')
        
        # Ajouter l'overview/description
        if 'overview' in movies.columns:
            movies['overview_clean'] = movies['overview'].fillna('')
            content_parts.append('overview_clean')
        
        # Ajouter keywords si disponible
        if 'keywords' in movies.columns:
            movies['keywords_clean'] = movies['keywords'].apply(
                lambda x: ' '.join(self._parse_json_genres(x)) if pd.notna(x) else ''
            )
            content_parts.append('keywords_clean')
        
        # Combiner toutes les parties
        if content_parts:
            movies['content'] = movies[content_parts[0]].astype(str)
            for part in content_parts[1:]:
                movies['content'] = movies['content'] + ' ' + movies[part].astype(str)
            print(f"   Feature 'content' créée à partir de: {', '.join(content_parts)}")
        
        print("\nPreprocessing terminé")
        
        return movies
    
    def get_statistics(self, movies: pd.DataFrame):
        """Affiche des statistiques sur les données"""
        print("\n" + "="*60)
        print("STATISTIQUES DES DONNÉES")
        print("="*60)
        
        print(f"Nombre de films: {len(movies)}")
        
        if 'genres_list' in movies.columns:
            all_genres = set()
            for genres in movies['genres_list']:
                if isinstance(genres, list):
                    all_genres.update(genres)
            print(f"Genres uniques: {len(all_genres)}")
            
            # Top 10 genres
            genre_counts = {}
            for genres in movies['genres_list']:
                if isinstance(genres, list):
                    for genre in genres:
                        genre_counts[genre] = genre_counts.get(genre, 0) + 1
            
            if genre_counts:
                top_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                print("\nTop 10 Genres:")
                for genre, count in top_genres:
                    print(f"  - {genre}: {count}")
        
        if 'year' in movies.columns:
            year_valid = movies[movies['year'].notna()]
            if len(year_valid) > 0:
                print(f"\nPériode: {year_valid['year'].min():.0f} - {year_valid['year'].max():.0f}")
        
        if 'rating' in movies.columns:
            rating_valid = movies[movies['rating'].notna()]
            if len(rating_valid) > 0:
                print(f"Note moyenne: {rating_valid['rating'].mean():.2f}")
        
        print("="*60)
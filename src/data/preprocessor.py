import pandas as pd


class MoviePreprocessor:
    """Préprocesseur pour les films MovieLens"""
    
    @staticmethod
    def create_content_features(movies: pd.DataFrame):
        """Crée les features pour content-based"""
        print("\nCréation des features...")
        
        # Extraire l'année si pas déjà fait
        if 'year' not in movies.columns and 'title' in movies.columns:
            movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')[0]
            movies['year'] = pd.to_numeric(movies['year'], errors='coerce')
            movies['title_clean'] = movies['title'].str.replace(
                r'\s*\(\d{4}\)\s*$', '', regex=True
            )
        
        # Nettoyer les genres si nécessaire
        if 'genres' in movies.columns:
            # Si format avec pipe
            if movies['genres'].iloc[0] and '|' in str(movies['genres'].iloc[0]):
                movies['genres'] = movies['genres'].str.replace('|', ' ')
        
        # Créer la colonne content pour TF-IDF
        if 'content' not in movies.columns:
            title_col = 'title_clean' if 'title_clean' in movies.columns else 'title'
            movies['content'] = (
                movies[title_col].fillna('') + ' ' + 
                movies['genres'].fillna('')
            )
        
        print(f"  Features créées pour {len(movies)} films")
        return movies

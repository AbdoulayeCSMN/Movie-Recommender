import pandas as pd
import numpy as np
import json
import ast
from typing import List, Dict
import re

class MovieDataPreprocessor:
    """Prétraitement complet des données de films"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.movies_df = None
        
    def load_data(self):
        """Charge les données depuis le CSV"""
        print("Chargement des données...")
        self.movies_df = pd.read_csv(self.filepath)
        print(f"{len(self.movies_df)} films chargés")
        print(f"Colonnes: {list(self.movies_df.columns)}")
        return self.movies_df
    
    def clean_basic_info(self):
        """Nettoie les informations de base"""
        print("\n1. Nettoyage des informations de base...")
        
        # Supprimer les lignes sans titre
        initial_count = len(self.movies_df)
        self.movies_df = self.movies_df.dropna(subset=['title'])
        print(f"   - Films sans titre supprimés: {initial_count - len(self.movies_df)}")
        
        # Nettoyer le budget et revenue
        self.movies_df['budget'] = pd.to_numeric(self.movies_df['budget'], errors='coerce').fillna(0)
        self.movies_df['revenue'] = pd.to_numeric(self.movies_df['revenue'], errors='coerce').fillna(0)
        
        # Nettoyer popularity et vote_average
        self.movies_df['popularity'] = pd.to_numeric(self.movies_df['popularity'], errors='coerce').fillna(0)
        self.movies_df['vote_average'] = pd.to_numeric(self.movies_df['vote_average'], errors='coerce').fillna(0)
        self.movies_df['vote_count'] = pd.to_numeric(self.movies_df['vote_count'], errors='coerce').fillna(0)
        
        # Nettoyer runtime
        self.movies_df['runtime'] = pd.to_numeric(self.movies_df['runtime'], errors='coerce').fillna(0)
        
        # Extraire l'année de release_date
        self.movies_df['release_date'] = pd.to_datetime(self.movies_df['release_date'], errors='coerce')
        self.movies_df['year'] = self.movies_df['release_date'].dt.year
        
        print("   Informations de base nettoyées")
    
    def parse_json_column(self, column_name: str, key: str = 'name') -> List[str]:
        """Parse une colonne JSON et extrait les valeurs"""
        def safe_parse(x):
            try:
                if pd.isna(x) or x == '':
                    return []
                # Remplacer les guillemets simples par doubles pour JSON valide
                x = str(x).replace("'", '"')
                data = json.loads(x)
                if isinstance(data, list):
                    return [item.get(key, '') for item in data if isinstance(item, dict)]
                return []
            except:
                return []
        
        return self.movies_df[column_name].apply(safe_parse)
    
    def process_genres(self):
        """Traite la colonne genres"""
        print("\n2. Traitement des genres...")
        
        # Parser les genres depuis le format JSON/dict
        if 'genres' in self.movies_df.columns:
            # Si c'est déjà une string simple (ex: "Action Adventure")
            if self.movies_df['genres'].dtype == 'object':
                # Vérifier le format
                sample = str(self.movies_df['genres'].iloc[0])
                
                if '[' in sample or '{' in sample:
                    # Format JSON
                    self.movies_df['genres_list'] = self.parse_json_column('genres', 'name')
                else:
                    # Format simple avec espaces
                    self.movies_df['genres_list'] = self.movies_df['genres'].apply(
                        lambda x: str(x).split() if pd.notna(x) else []
                    )
            
            # Créer une version string pour TF-IDF
            self.movies_df['genres_str'] = self.movies_df['genres_list'].apply(
                lambda x: ' '.join(x) if isinstance(x, list) else ''
            )
            
            # One-hot encoding des genres
            all_genres = set()
            for genres in self.movies_df['genres_list']:
                if isinstance(genres, list):
                    all_genres.update(genres)
            
            for genre in all_genres:
                if genre:  # Éviter les genres vides
                    self.movies_df[f'genre_{genre}'] = self.movies_df['genres_list'].apply(
                        lambda x: 1 if isinstance(x, list) and genre in x else 0
                    )
            
            print(f"   {len(all_genres)} genres uniques extraits")
    
    def process_keywords(self):
        """Traite la colonne keywords"""
        print("\n3. Traitement des keywords...")
        
        if 'keywords' in self.movies_df.columns:
            # Si keywords est une string simple (ex: "ocean drug abuse")
            sample = str(self.movies_df['keywords'].iloc[0])
            
            if '[' in sample or '{' in sample:
                # Format JSON
                self.movies_df['keywords_list'] = self.parse_json_column('keywords', 'name')
            else:
                # Format simple avec espaces
                self.movies_df['keywords_list'] = self.movies_df['keywords'].apply(
                    lambda x: str(x).split() if pd.notna(x) else []
                )
            
            # Créer string pour TF-IDF
            self.movies_df['keywords_str'] = self.movies_df['keywords_list'].apply(
                lambda x: ' '.join(x) if isinstance(x, list) else ''
            )
            
            print(f"   Keywords extraits")
    
    def process_cast(self):
        """Traite la colonne cast"""
        print("\n4. Traitement du cast...")
        
        if 'cast' in self.movies_df.columns:
            sample = str(self.movies_df['cast'].iloc[0])
            
            if '[' in sample or '{' in sample:
                # Format JSON avec structure complexe
                def parse_cast(x):
                    try:
                        if pd.isna(x) or x == '':
                            return []
                        x = str(x).replace("'", '"')
                        data = json.loads(x)
                        if isinstance(data, list):
                            return [item.get('name', '') for item in data[:5]]  # Top 5 acteurs
                        return []
                    except:
                        return []
                
                self.movies_df['cast_list'] = self.movies_df['cast'].apply(parse_cast)
            else:
                # Format simple avec espaces
                self.movies_df['cast_list'] = self.movies_df['cast'].apply(
                    lambda x: str(x).split()[:5] if pd.notna(x) else []
                )
            
            # Créer string pour TF-IDF
            self.movies_df['cast_str'] = self.movies_df['cast_list'].apply(
                lambda x: ' '.join(x).replace(' ', '_') if isinstance(x, list) else ''
            )
            
            print(f"   Cast extrait (top 5 acteurs)")
    
    def process_crew(self):
        """Traite la colonne crew pour extraire le réalisateur"""
        print("\n5. Traitement du crew (réalisateur)...")
        
        if 'director' in self.movies_df.columns:
            # Si director est déjà une colonne
            self.movies_df['director_name'] = self.movies_df['director'].fillna('')
            print(f"   Réalisateurs extraits de la colonne 'director'")
        
        elif 'crew' in self.movies_df.columns:
            # Extraire le réalisateur depuis crew
            def extract_director(x):
                try:
                    if pd.isna(x) or x == '':
                        return ''
                    x = str(x).replace("'", '"')
                    data = json.loads(x)
                    if isinstance(data, list):
                        for person in data:
                            if isinstance(person, dict) and person.get('job') == 'Director':
                                return person.get('name', '')
                    return ''
                except:
                    return ''
            
            self.movies_df['director_name'] = self.movies_df['crew'].apply(extract_director)
            print(f"   Réalisateurs extraits de 'crew'")
    
    def process_production_companies(self):
        """Traite les compagnies de production"""
        print("\n6. Traitement des compagnies de production...")
        
        if 'production_companies' in self.movies_df.columns:
            self.movies_df['production_companies_list'] = self.parse_json_column(
                'production_companies', 'name'
            )
            
            # Extraire la principale (première)
            self.movies_df['main_production_company'] = self.movies_df['production_companies_list'].apply(
                lambda x: x[0] if isinstance(x, list) and len(x) > 0 else ''
            )
            
            print(f"   Compagnies de production extraites")
    
    def create_combined_features(self):
        """Crée des features combinées pour le content-based filtering"""
        print("\n7. Création des features combinées...")
        
        # Combiner toutes les features textuelles
        text_features = []
        
        if 'genres_str' in self.movies_df.columns:
            text_features.append(self.movies_df['genres_str'])
        
        if 'keywords_str' in self.movies_df.columns:
            text_features.append(self.movies_df['keywords_str'])
        
        if 'cast_str' in self.movies_df.columns:
            text_features.append(self.movies_df['cast_str'])
        
        if 'director_name' in self.movies_df.columns:
            text_features.append(self.movies_df['director_name'].apply(
                lambda x: str(x).replace(' ', '_')
            ))
        
        # Combiner en une seule string
        if text_features:
            self.movies_df['combined_features'] = text_features[0]
            for feature in text_features[1:]:
                self.movies_df['combined_features'] = (
                    self.movies_df['combined_features'] + ' ' + feature
                )
            
            print(f"   Features combinées créées")
    
    def create_numerical_features(self):
        """Crée des features numériques supplémentaires"""
        print("\n8. Création des features numériques...")
        
        # ROI (Return on Investment)
        self.movies_df['roi'] = self.movies_df.apply(
            lambda row: (row['revenue'] - row['budget']) / row['budget'] 
            if row['budget'] > 0 else 0,
            axis=1
        )
        
        # Popularité normalisée
        if self.movies_df['popularity'].max() > 0:
            self.movies_df['popularity_normalized'] = (
                self.movies_df['popularity'] / self.movies_df['popularity'].max()
            )
        
        # Score pondéré (vote_average * vote_count)
        self.movies_df['weighted_rating'] = (
            self.movies_df['vote_average'] * 
            np.log1p(self.movies_df['vote_count'])
        )
        
        # Décennie
        self.movies_df['decade'] = (self.movies_df['year'] // 10) * 10
        
        print(f"   Features numériques créées")
    
    def filter_and_clean(self):
        """Filtre final des données"""
        print("\n9. Filtrage final...")
        
        initial_count = len(self.movies_df)
        
        # Garder uniquement les films avec un minimum d'informations
        self.movies_df = self.movies_df[
            (self.movies_df['vote_count'] >= 10) &  # Au moins 10 votes
            (self.movies_df['runtime'] > 0) &        # Runtime valide
            (self.movies_df['year'] >= 1900)         # Année valide
        ]
        
        print(f"   - Films filtrés: {initial_count - len(self.movies_df)}")
        print(f"   {len(self.movies_df)} films restants")
    
    def save_processed_data(self, output_path: str):
        """Sauvegarde les données traitées"""
        print(f"\n10. Sauvegarde des données dans {output_path}...")
        
        # Sélectionner les colonnes importantes
        important_cols = [
            'id', 'title', 'original_title', 'year', 'runtime',
            'budget', 'revenue', 'roi',
            'popularity', 'vote_average', 'vote_count', 'weighted_rating',
            'genres_str', 'keywords_str', 'cast_str', 'director_name',
            'combined_features', 'overview', 'tagline',
            'original_language', 'status'
        ]
        
        # Ajouter les colonnes one-hot des genres
        genre_cols = [col for col in self.movies_df.columns if col.startswith('genre_')]
        important_cols.extend(genre_cols)

        # Changer genres_str en genres
        self.movies_df['genres'] = self.movies_df['genres_str']
        
        # Filtrer les colonnes qui existent
        existing_cols = [col for col in important_cols if col in self.movies_df.columns]

        # Sauvegarder
        self.movies_df[existing_cols].to_csv(output_path, index=False)
        print(f"   Données sauvegardées: {len(existing_cols)} colonnes")
    
    def get_statistics(self):
        """Affiche des statistiques sur les données"""
        print("\n" + "="*60)
        print("STATISTIQUES DES DONNÉES")
        print("="*60)
        
        print(f"\nNombre total de films: {len(self.movies_df)}")
        
        if 'year' in self.movies_df.columns:
            print(f"Période: {self.movies_df['year'].min():.0f} - {self.movies_df['year'].max():.0f}")
        
        if 'genres_list' in self.movies_df.columns:
            all_genres = set()
            for genres in self.movies_df['genres_list']:
                if isinstance(genres, list):
                    all_genres.update(genres)
            print(f"Nombre de genres uniques: {len(all_genres)}")
            print(f"Top 5 genres: {list(all_genres)[:5]}")
        
        if 'vote_average' in self.movies_df.columns:
            print(f"\nNote moyenne: {self.movies_df['vote_average'].mean():.2f}")
            print(f"Votes moyens: {self.movies_df['vote_count'].mean():.0f}")
        
        if 'budget' in self.movies_df.columns:
            films_avec_budget = self.movies_df[self.movies_df['budget'] > 0]
            print(f"\nBudget moyen: ${films_avec_budget['budget'].mean():,.0f}")
            print(f"Revenue moyen: ${films_avec_budget['revenue'].mean():,.0f}")
        
        print("\nColonnes disponibles:", len(self.movies_df.columns))
        print("="*60)
    
    def process_all(self, output_path: str = 'data/processed/movies_processed.csv'):
        """Exécute tout le pipeline de preprocessing"""
        print("="*60)
        print("DÉBUT DU PREPROCESSING")
        print("="*60)
        
        self.load_data()
        self.clean_basic_info()
        self.process_genres()
        self.process_keywords()
        self.process_cast()
        self.process_crew()
        self.process_production_companies()
        self.create_combined_features()
        self.create_numerical_features()
        self.filter_and_clean()
        self.save_processed_data(output_path)
        self.get_statistics()
        
        print("\n" + "="*60)
        print("PREPROCESSING TERMINÉ AVEC SUCCÈS!")
        print("="*60)
        
        return self.movies_df


# ============================================================================
# FONCTION POUR CRÉER DES RATINGS SYNTHÉTIQUES
# ============================================================================

def create_synthetic_ratings(movies_df: pd.DataFrame, 
                            n_users: int = 100,
                            ratings_per_user: tuple = (10, 50)):
    """
    Crée des ratings synthétiques basés sur les films
    
    Args:
        movies_df: DataFrame des films
        n_users: Nombre d'utilisateurs à créer
        ratings_per_user: (min, max) nombre de ratings par utilisateur
    """
    print("\nCréation de ratings synthétiques...")
    
    ratings_data = []
    movie_ids = movies_df['id'].tolist()
    
    for user_id in range(1, n_users + 1):
        # Nombre aléatoire de films notés
        n_ratings = np.random.randint(ratings_per_user[0], ratings_per_user[1])
        
        # Sélectionner des films aléatoires
        rated_movies = np.random.choice(movie_ids, size=n_ratings, replace=False)
        
        for movie_id in rated_movies:
            # Générer un rating basé sur la note moyenne du film (avec du bruit)
            movie_avg = movies_df[movies_df['id'] == movie_id]['vote_average'].values[0]
            
            # Ajouter du bruit gaussien
            rating = movie_avg / 2  # Convertir de 0-10 à 0-5
            rating = rating + np.random.normal(0, 0.5)
            rating = np.clip(rating, 0.5, 5.0)  # Limiter entre 0.5 et 5
            rating = round(rating * 2) / 2  # Arrondir à 0.5
            
            ratings_data.append({
                'userId': user_id,
                'movieId': movie_id,
                'rating': rating
            })
    
    ratings_df = pd.DataFrame(ratings_data)
    
    print(f"{len(ratings_df)} ratings créés pour {n_users} utilisateurs")
    print(f"Moyenne de {len(ratings_df) / n_users:.1f} ratings par utilisateur")
    
    return ratings_df


# ============================================================================
# SCRIPT PRINCIPAL
# ============================================================================

def main():
    """Script principal"""
    
    # Chemins des fichiers
    input_file = 'data/raw/movies.csv'
    output_movies = 'data/processed/movies_processed.csv'
    output_ratings = 'data/processed/ratings_synthetic.csv'
    
    # Preprocessing des films
    preprocessor = MovieDataPreprocessor(input_file)
    movies_df = preprocessor.process_all(output_movies)
    
    # Créer des ratings synthétiques
    print("\n" + "="*60)
    ratings_df = create_synthetic_ratings(
        movies_df, 
        n_users=200,  # 200 utilisateurs
        ratings_per_user=(20, 100)  # Entre 20 et 100 films notés
    )
    
    # Sauvegarder les ratings
    ratings_df.to_csv(output_ratings, index=False)
    print(f"Ratings sauvegardés dans {output_ratings}")
    print("="*60)
    
    print("\nDonnées prêtes pour le système de recommandation!")
    print(f"   - Films: {output_movies}")
    print(f"   - Ratings: {output_ratings}")


if __name__ == "__main__":
    main()
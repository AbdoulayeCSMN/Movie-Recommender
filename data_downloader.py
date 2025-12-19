import os
import requests
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm
import json


class MovieLensDownloader:
    """Télécharge et traite les datasets MovieLens"""
    
    # URLs des différents datasets
    DATASETS = {
        '100k': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
            'size': '5 MB',
            'ratings': '100,000',
            'movies': '1,682',
            'users': '943'
        },
        '1m': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
            'size': '6 MB',
            'ratings': '1,000,209',
            'movies': '3,883',
            'users': '6,040'
        },
        '10m': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-10m.zip',
            'size': '63 MB',
            'ratings': '10,000,054',
            'movies': '10,681',
            'users': '71,567'
        },
        '20m': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-20m.zip',
            'size': '190 MB',
            'ratings': '20,000,263',
            'movies': '27,278',
            'users': '138,493'
        },
        '25m': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-25m.zip',
            'size': '250 MB',
            'ratings': '25,000,095',
            'movies': '62,423',
            'users': '162,541'
        },
        'latest-small': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip',
            'size': '1 MB',
            'ratings': '~100,000',
            'movies': '~9,000',
            'users': '~600'
        },
        'latest': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-latest.zip',
            'size': '~265 MB',
            'ratings': '~27M',
            'movies': '~58,000',
            'users': '~280,000'
        }
    }
    
    def __init__(self, dataset_name='latest-small'):
        """
        Args:
            dataset_name: '100k', '1m', '10m', '20m', '25m', 'latest-small', 'latest'
        """
        if dataset_name not in self.DATASETS:
            raise ValueError(f"Dataset {dataset_name} non supporté. Choisir parmi: {list(self.DATASETS.keys())}")
        
        self.dataset_name = dataset_name
        self.dataset_info = self.DATASETS[dataset_name]
        self.raw_dir = Path('data/raw')
        self.processed_dir = Path('data/processed')
        
        # Créer les dossiers
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def show_available_datasets(self):
        """Affiche les datasets disponibles"""
        print("\n" + "="*80)
        print("DATASETS MOVIELENS DISPONIBLES")
        print("="*80)
        
        for name, info in self.DATASETS.items():
            print(f"\n{name.upper()}")
            print(f"   Taille: {info['size']}")
            print(f"   Ratings: {info['ratings']}")
            print(f"   Films: {info['movies']}")
            print(f"   Utilisateurs: {info['users']}")
        
        print("\n" + "="*80)
    
    def download_dataset(self):
        """Télécharge le dataset depuis GroupLens"""
        url = self.dataset_info['url']
        filename = url.split('/')[-1]
        filepath = self.raw_dir / filename
        
        print(f"\n Téléchargement de MovieLens {self.dataset_name.upper()}...")
        print(f"   URL: {url}")
        print(f"   Taille: {self.dataset_info['size']}")
        
        # Vérifier si déjà téléchargé
        if filepath.exists():
            print(f"   Fichier déjà téléchargé: {filepath}")
            return filepath
        
        # Télécharger avec barre de progression
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f, tqdm(
            desc=filename,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        
        print(f"   Téléchargement terminé: {filepath}")
        return filepath
    
    def extract_dataset(self, zip_path):
        """Extrait le dataset"""
        extract_dir = self.raw_dir / f"ml-{self.dataset_name}"
        
        print(f"\n Extraction du dataset...")
        
        if extract_dir.exists():
            print(f"   Déjà extrait: {extract_dir}")
            return extract_dir
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.raw_dir)
        
        print(f"    Extraction terminée: {extract_dir}")
        return extract_dir
    
    def load_movies(self, extract_dir):
        """Charge le fichier movies"""
        print(f"\n  Chargement des films...")
        
        # Différents formats selon la version
        if self.dataset_name == '100k':
            # Format: movie_id|title|release_date|video_release_date|IMDb_URL|genres
            movies_file = extract_dir / 'u.item'
            
            # Colonnes de genres (19 colonnes binaires)
            genre_cols = ['unknown', 'Action', 'Adventure', 'Animation', 'Children',
                         'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
                         'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance',
                         'Sci-Fi', 'Thriller', 'War', 'Western']
            
            movies = pd.read_csv(
                movies_file,
                sep='|',
                encoding='latin-1',
                names=['movieId', 'title', 'release_date', 'video_release_date', 'imdb_url'] + genre_cols,
                index_col=False
            )
            
            # Extraire les genres
            movies['genres'] = movies[genre_cols].apply(
                lambda x: '|'.join([genre_cols[i] for i in range(len(genre_cols)) if x[i] == 1]),
                axis=1
            )
            
            # Extraire l'année du titre
            movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')[0]
            
            movies = movies[['movieId', 'title', 'genres', 'year']]
        
        elif self.dataset_name == '1m':
            # Format: MovieID::Title::Genres
            movies_file = extract_dir / 'movies.dat'
            movies = pd.read_csv(
                movies_file,
                sep='::',
                encoding='latin-1',
                names=['movieId', 'title', 'genres'],
                engine='python'
            )
            
            # Extraire l'année
            movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')[0]
        
        else:
            # Format CSV standard pour les versions récentes
            movies_file = extract_dir / 'movies.csv'
            movies = pd.read_csv(movies_file)
            
            # Standardiser les noms
            if 'movieId' not in movies.columns and 'movie_id' in movies.columns:
                movies.rename(columns={'movie_id': 'movieId'}, inplace=True)
            
            # Extraire l'année si pas présente
            if 'year' not in movies.columns:
                movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')[0]
        
        print(f"   {len(movies)} films chargés")
        return movies
    
    def load_ratings(self, extract_dir):
        """Charge le fichier ratings"""
        print(f"\nChargement des ratings...")
        
        if self.dataset_name == '100k':
            # Format: user_id\titem_id\trating\ttimestamp
            ratings_file = extract_dir / 'u.data'
            ratings = pd.read_csv(
                ratings_file,
                sep='\t',
                names=['userId', 'movieId', 'rating', 'timestamp']
            )
        
        elif self.dataset_name == '1m':
            # Format: UserID::MovieID::Rating::Timestamp
            ratings_file = extract_dir / 'ratings.dat'
            ratings = pd.read_csv(
                ratings_file,
                sep='::',
                names=['userId', 'movieId', 'rating', 'timestamp'],
                engine='python'
            )
        
        else:
            # Format CSV standard
            ratings_file = extract_dir / 'ratings.csv'
            ratings = pd.read_csv(ratings_file)
            
            # Standardiser les noms
            if 'userId' not in ratings.columns:
                if 'user_id' in ratings.columns:
                    ratings.rename(columns={'user_id': 'userId'}, inplace=True)
            if 'movieId' not in ratings.columns:
                if 'movie_id' in ratings.columns:
                    ratings.rename(columns={'movie_id': 'movieId'}, inplace=True)
        
        print(f"   {len(ratings)} ratings chargés")
        return ratings
    
    def load_tags(self, extract_dir):
        """Charge le fichier tags (si disponible)"""
        tags_file = extract_dir / 'tags.csv'
        
        if not tags_file.exists():
            print(f"   Fichier tags non disponible pour {self.dataset_name}")
            return None
        
        print(f"\nChargement des tags...")
        tags = pd.read_csv(tags_file)
        
        # Standardiser
        if 'userId' not in tags.columns and 'user_id' in tags.columns:
            tags.rename(columns={'user_id': 'userId'}, inplace=True)
        if 'movieId' not in tags.columns and 'movie_id' in tags.columns:
            tags.rename(columns={'movie_id': 'movieId'}, inplace=True)
        
        print(f"   {len(tags)} tags chargés")
        return tags
    
    def load_links(self, extract_dir):
        """Charge le fichier links (IMDb, TMDb)"""
        links_file = extract_dir / 'links.csv'
        
        if not links_file.exists():
            print(f"   Fichier links non disponible pour {self.dataset_name}")
            return None
        
        print(f"\nChargement des links...")
        links = pd.read_csv(links_file)
        
        # Standardiser
        if 'movieId' not in links.columns and 'movie_id' in links.columns:
            links.rename(columns={'movie_id': 'movieId'}, inplace=True)
        
        print(f"   {len(links)} links chargés")
        return links
    
    def enrich_movies_with_tags(self, movies, tags):
        """Enrichit les films avec les tags"""
        if tags is None:
            return movies
        
        print(f"\nEnrichissement avec les tags...")
        
        # Agréger les tags par film
        movie_tags = tags.groupby('movieId')['tag'].apply(
            lambda x: '|'.join(x.astype(str).str.lower())
        ).reset_index()
        movie_tags.rename(columns={'tag': 'tags'}, inplace=True)
        
        # Merger
        movies = movies.merge(movie_tags, on='movieId', how='left')
        movies['tags'] = movies['tags'].fillna('')
        
        print(f"   Tags ajoutés pour {movie_tags.shape[0]} films")
        return movies
    
    def create_statistics(self, movies, ratings, tags=None):
        """Crée des statistiques sur le dataset"""
        print(f"\nCalcul des statistiques...")
        
        # Stats basiques
        stats = {
            'dataset': self.dataset_name,
            'n_movies': len(movies),
            'n_users': ratings['userId'].nunique(),
            'n_ratings': len(ratings),
            'sparsity': 1 - (len(ratings) / (len(movies) * ratings['userId'].nunique())),
            'avg_rating': ratings['rating'].mean(),
            'std_rating': ratings['rating'].std(),
            'min_rating': ratings['rating'].min(),
            'max_rating': ratings['rating'].max()
        }
        
        # Ratings par utilisateur
        ratings_per_user = ratings.groupby('userId').size()
        stats['avg_ratings_per_user'] = ratings_per_user.mean()
        stats['median_ratings_per_user'] = ratings_per_user.median()
        
        # Ratings par film
        ratings_per_movie = ratings.groupby('movieId').size()
        stats['avg_ratings_per_movie'] = ratings_per_movie.mean()
        stats['median_ratings_per_movie'] = ratings_per_movie.median()
        
        # Genres
        all_genres = []
        for genres_str in movies['genres']:
            if pd.notna(genres_str) and genres_str:
                all_genres.extend(genres_str.split('|'))
        
        genre_counts = pd.Series(all_genres).value_counts()
        stats['n_genres'] = len(genre_counts)
        stats['top_5_genres'] = genre_counts.head(5).to_dict()
        
        # Tags
        if tags is not None:
            stats['n_tags'] = len(tags)
            stats['n_unique_tags'] = tags['tag'].nunique()
        
        return stats
    
    def save_processed_data(self, movies, ratings, tags=None, links=None, stats=None):
        """Sauvegarde les données traitées"""
        print(f"\nSauvegarde des données traitées...")
        
        # Sauvegarder movies
        movies_path = self.processed_dir / f'movies_{self.dataset_name}.csv'
        movies.to_csv(movies_path, index=False)
        print(f"   Films sauvegardés: {movies_path}")
        
        # Sauvegarder ratings
        ratings_path = self.processed_dir / f'ratings_{self.dataset_name}.csv'
        ratings.to_csv(ratings_path, index=False)
        print(f"   Ratings sauvegardés: {ratings_path}")
        
        # Sauvegarder tags
        if tags is not None:
            tags_path = self.processed_dir / f'tags_{self.dataset_name}.csv'
            tags.to_csv(tags_path, index=False)
            print(f"   Tags sauvegardés: {tags_path}")
        
        # Sauvegarder links
        if links is not None:
            links_path = self.processed_dir / f'links_{self.dataset_name}.csv'
            links.to_csv(links_path, index=False)
            print(f"   Links sauvegardés: {links_path}")
        
        # Sauvegarder statistiques
        if stats is not None:
            stats_path = self.processed_dir / f'stats_{self.dataset_name}.json'
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2)
            print(f"   Statistiques sauvegardées: {stats_path}")
    
    def display_statistics(self, stats):
        """Affiche les statistiques"""
        print("\n" + "="*80)
        print(f"STATISTIQUES - MOVIELENS {self.dataset_name.upper()}")
        print("="*80)
        
        print(f"\nDonnées générales:")
        print(f"   Films: {stats['n_movies']:,}")
        print(f"   Utilisateurs: {stats['n_users']:,}")
        print(f"   Ratings: {stats['n_ratings']:,}")
        print(f"   Sparsité: {stats['sparsity']:.2%}")
        
        print(f"\nRatings:")
        print(f"   Moyenne: {stats['avg_rating']:.2f}")
        print(f"   Écart-type: {stats['std_rating']:.2f}")
        print(f"   Min-Max: {stats['min_rating']:.1f} - {stats['max_rating']:.1f}")
        
        print(f"\nPar utilisateur:")
        print(f"   Moyenne: {stats['avg_ratings_per_user']:.1f} ratings")
        print(f"   Médiane: {stats['median_ratings_per_user']:.0f} ratings")
        
        print(f"\nPar film:")
        print(f"   Moyenne: {stats['avg_ratings_per_movie']:.1f} ratings")
        print(f"   Médiane: {stats['median_ratings_per_movie']:.0f} ratings")
        
        print(f"\nGenres:")
        print(f"   Nombre de genres: {stats['n_genres']}")
        print(f"   Top 5:")
        for genre, count in stats['top_5_genres'].items():
            print(f"      • {genre}: {count:,}")
        
        if 'n_tags' in stats:
            print(f"  Tags:")
            print(f"   Nombre total: {stats['n_tags']:,}")
            print(f"   Tags uniques: {stats['n_unique_tags']:,}")
        
        print("\n" + "="*80)
    
    def process_dataset(self):
        """Pipeline complet de traitement"""
        print("\n" + "="*80)
        print(f"TRAITEMENT MOVIELENS {self.dataset_name.upper()}")
        print("="*80)
        
        # 1. Télécharger
        zip_path = self.download_dataset()
        
        # 2. Extraire
        extract_dir = self.extract_dataset(zip_path)
        
        # 3. Charger les données
        movies = self.load_movies(extract_dir)
        ratings = self.load_ratings(extract_dir)
        tags = self.load_tags(extract_dir)
        links = self.load_links(extract_dir)
        
        # 4. Enrichir
        if tags is not None:
            movies = self.enrich_movies_with_tags(movies, tags)
        
        # 5. Statistiques
        stats = self.create_statistics(movies, ratings, tags)
        
        # 6. Sauvegarder
        self.save_processed_data(movies, ratings, tags, links, stats)
        
        # 7. Afficher
        self.display_statistics(stats)
        
        print("\nTraitement terminé avec succès!")
        
        return movies, ratings, tags, links, stats


def main():
    """Fonction principale interactive"""
    print("\n" + "="*80)
    print("TÉLÉCHARGEUR DE DATASETS MOVIELENS")
    print("="*80)
    
    # Afficher les datasets disponibles
    downloader = MovieLensDownloader()
    downloader.show_available_datasets()
    
    # Demander à l'utilisateur
    print("\nQuel dataset voulez-vous télécharger?")
    print("\nRecommandations:")
    print("   • Pour tests rapides: 'latest-small' ou '100k'")
    print("   • Pour production: '1m' ou '20m'")
    print("   • Pour recherche: '25m' ou 'latest'")
    
    dataset_choice = input("\n Votre choix (défaut: latest-small): ").strip().lower()
    
    if not dataset_choice:
        dataset_choice = 'latest-small'
    
    if dataset_choice not in MovieLensDownloader.DATASETS:
        print(f"\nDataset '{dataset_choice}' non valide!")
        return
    
    # Traiter le dataset
    downloader = MovieLensDownloader(dataset_choice)
    movies, ratings, tags, links, stats = downloader.process_dataset()
    
    print(f"\nFichiers disponibles dans data/processed/:")

    print(f"   • movies_{dataset_choice}.csv")
    print(f"   • ratings_{dataset_choice}.csv")
    if tags is not None:
        print(f"   • tags_{dataset_choice}.csv")
    if links is not None:
        print(f"   • links_{dataset_choice}.csv")
    print(f"   • stats_{dataset_choice}.json")
    
    print("\nPour utiliser ces données:")
    print(f"   from src.data.data_loader import DataLoader")
    print(f"   loader = DataLoader(")
    print(f"       'data/processed/movies_{dataset_choice}.csv',")
    print(f"       'data/processed/ratings_{dataset_choice}.csv'")
    print(f"   )")
    print(f"   movies, ratings = loader.load_data()")


if __name__ == "__main__":
    main()
"""
MovieLens Dataset Downloader avec CLI
Fichier: download_movielens.py

Usage:
    python download_movielens.py --dataset 1m
    python download_movielens.py --dataset latest-small --raw-dir custom/raw --processed-dir custom/processed
    python download_movielens.py --list
"""

import os
import requests
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm
import json
import argparse
import sys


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
    
    def __init__(self, dataset_name='latest-small', raw_dir='data/raw', processed_dir='data/processed'):
        """
        Args:
            dataset_name: '100k', '1m', '10m', '20m', '25m', 'latest-small', 'latest'
            raw_dir: Chemin vers le dossier raw (défaut: 'data/raw')
            processed_dir: Chemin vers le dossier processed (défaut: 'data/processed')
        """
        if dataset_name not in self.DATASETS:
            raise ValueError(
                f"Dataset '{dataset_name}' non supporté. "
                f"Choisir parmi: {', '.join(self.DATASETS.keys())}"
            )
        
        self.dataset_name = dataset_name
        self.dataset_info = self.DATASETS[dataset_name]
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        
        # Créer les dossiers
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n📂 Dossiers configurés:")
        print(f"   Raw: {self.raw_dir.absolute()}")
        print(f"   Processed: {self.processed_dir.absolute()}")
    
    @staticmethod
    def show_available_datasets():
        """Affiche les datasets disponibles"""
        print("\n" + "="*80)
        print("DATASETS MOVIELENS DISPONIBLES")
        print("="*80)
        
        print("\n{:<15} {:<10} {:<15} {:<10} {:<10}".format(
            "Dataset", "Taille", "Ratings", "Films", "Users"
        ))
        print("-" * 80)
        
        for name, info in MovieLensDownloader.DATASETS.items():
            print("{:<15} {:<10} {:<15} {:<10} {:<10}".format(
                name,
                info['size'],
                info['ratings'],
                info['movies'],
                info['users']
            ))
        
        print("\n" + "="*80)
        print("\n💡 Recommandations:")
        print("   • Tests rapides:     100k, latest-small")
        print("   • Production:        1m, 20m")
        print("   • Recherche:         25m, latest")
        print("="*80)
    
    def download_dataset(self):
        """Télécharge le dataset depuis GroupLens"""
        url = self.dataset_info['url']
        filename = url.split('/')[-1]
        filepath = self.raw_dir / filename
        
        print(f"\n📥 Téléchargement de MovieLens {self.dataset_name.upper()}...")
        print(f"   URL: {url}")
        print(f"   Taille: {self.dataset_info['size']}")
        print(f"   Destination: {filepath}")
        
        # Vérifier si déjà téléchargé
        if filepath.exists():
            print(f"   ✓ Fichier déjà téléchargé")
            return filepath
        
        try:
            # Télécharger avec barre de progression
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f, tqdm(
                desc="Téléchargement",
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
            
            print(f"   ✓ Téléchargement terminé")
            return filepath
            
        except requests.exceptions.RequestException as e:
            print(f"   ✗ Erreur lors du téléchargement: {e}")
            if filepath.exists():
                filepath.unlink()
            raise
    
    def extract_dataset(self, zip_path):
        """Extrait le dataset"""
        # Déterminer le nom du dossier extrait
        if self.dataset_name == '100k':
            extract_dir = self.raw_dir / 'ml-100k'
        elif self.dataset_name == '1m':
            extract_dir = self.raw_dir / 'ml-1m'
        elif self.dataset_name == '10m':
            extract_dir = self.raw_dir / 'ml-10M100K'
        elif self.dataset_name == '20m':
            extract_dir = self.raw_dir / 'ml-20m'
        elif self.dataset_name == '25m':
            extract_dir = self.raw_dir / 'ml-25m'
        elif self.dataset_name == 'latest-small':
            extract_dir = self.raw_dir / 'ml-latest-small'
        elif self.dataset_name == 'latest':
            extract_dir = self.raw_dir / 'ml-latest'
        else:
            extract_dir = self.raw_dir / f'ml-{self.dataset_name}'
        
        print(f"\n📦 Extraction du dataset...")
        
        if extract_dir.exists():
            print(f"   ✓ Déjà extrait: {extract_dir}")
            return extract_dir

        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.raw_dir)
            
            print(f"   ✓ Extraction terminée: {extract_dir}")
            return extract_dir
            
        except zipfile.BadZipFile as e:
            print(f"   ✗ Erreur: fichier ZIP corrompu")
            raise
    
    def load_movies(self, extract_dir):
        """Charge le fichier movies"""
        print(f"\n🎬 Chargement des films...")
        
        try:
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
            
            print(f"   ✓ {len(movies):,} films chargés")
            return movies
            
        except Exception as e:
            print(f"   ✗ Erreur lors du chargement des films: {e}")
            raise
    
    def load_ratings(self, extract_dir):
        """Charge le fichier ratings"""
        print(f"\n⭐ Chargement des ratings...")
        
        try:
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
            
            print(f"   ✓ {len(ratings):,} ratings chargés")
            return ratings
            
        except Exception as e:
            print(f"   ✗ Erreur lors du chargement des ratings: {e}")
            raise
    
    def load_tags(self, extract_dir):
        """Charge le fichier tags (si disponible)"""
        tags_file = extract_dir / 'tags.csv'
        
        if not tags_file.exists():
            print(f"\n🏷️  Tags non disponibles pour {self.dataset_name}")
            return None
        
        print(f"\n🏷️  Chargement des tags...")
        
        try:
            tags = pd.read_csv(tags_file)
            
            # Standardiser
            if 'userId' not in tags.columns and 'user_id' in tags.columns:
                tags.rename(columns={'user_id': 'userId'}, inplace=True)
            if 'movieId' not in tags.columns and 'movie_id' in tags.columns:
                tags.rename(columns={'movie_id': 'movieId'}, inplace=True)
            
            print(f"   ✓ {len(tags):,} tags chargés")
            return tags
            
        except Exception as e:
            print(f"   ⚠️  Erreur lors du chargement des tags: {e}")
            return None
    
    def load_links(self, extract_dir):
        """Charge le fichier links (IMDb, TMDb)"""
        links_file = extract_dir / 'links.csv'
        
        if not links_file.exists():
            print(f"\n🔗 Links non disponibles pour {self.dataset_name}")
            return None
        
        print(f"\n🔗 Chargement des links...")
        
        try:
            links = pd.read_csv(links_file)
            
            # Standardiser
            if 'movieId' not in links.columns and 'movie_id' in links.columns:
                links.rename(columns={'movie_id': 'movieId'}, inplace=True)

            print(f"   ✓ {len(links):,} links chargés")
            return links
            
        except Exception as e:
            print(f"   ⚠️  Erreur lors du chargement des links: {e}")
            return None

    def enrich_movies_with_tags(self, movies, tags):
        """Enrichit les films avec les tags"""
        if tags is None:
            return movies

        print(f"\n🎨 Enrichissement avec les tags...")

        try:
            # Agréger les tags par film
            movie_tags = tags.groupby('movieId')['tag'].apply(
                lambda x: '|'.join(x.astype(str).str.lower())
            ).reset_index()
            movie_tags.rename(columns={'tag': 'tags'}, inplace=True)

            # Merger
            movies = movies.merge(movie_tags, on='movieId', how='left')
            movies['tags'] = movies['tags'].fillna('')

            print(f"   ✓ Tags ajoutés pour {movie_tags.shape[0]:,} films")
            return movies
            
        except Exception as e:
            print(f"   Erreur lors de l'enrichissement: {e}")
            return movies

    def create_statistics(self, movies, ratings, tags=None):
        """Calcule les statistiques du dataset"""
        print(f"\nCalcul des statistiques...")

        try:
            ratings_per_user = ratings.groupby('userId').size()
            ratings_per_movie = ratings.groupby('movieId').size()

            # Genres
            all_genres = []
            for genres_str in movies['genres']:
                if pd.notna(genres_str) and genres_str:
                    all_genres.extend(genres_str.split('|'))

            genre_counts = pd.Series(all_genres).value_counts()

            stats = {
                'dataset': self.dataset_name,
                'n_movies': int(len(movies)),
                'n_users': int(ratings['userId'].nunique()),
                'n_ratings': int(len(ratings)),
                'sparsity': float(1 - (len(ratings) / (len(movies) * ratings['userId'].nunique()))),

                'avg_rating': float(ratings['rating'].mean()),
                'std_rating': float(ratings['rating'].std()),
                'min_rating': float(ratings['rating'].min()),
                'max_rating': float(ratings['rating'].max()),

                'avg_ratings_per_user': float(ratings_per_user.mean()),
                'median_ratings_per_user': float(ratings_per_user.median()),

                'avg_ratings_per_movie': float(ratings_per_movie.mean()),
                'median_ratings_per_movie': float(ratings_per_movie.median()),

                'n_genres': int(len(genre_counts)),
                'top_5_genres': {k: int(v) for k, v in genre_counts.head(5).items()}
            }

            if tags is not None:
                stats['n_tags'] = int(len(tags))
                stats['n_unique_tags'] = int(tags['tag'].nunique())

            print(f"   ✓ Statistiques calculées")
            return stats
            
        except Exception as e:
            print(f"   ⚠️  Erreur lors du calcul des statistiques: {e}")
            return None

    def save_processed_data(self, movies, ratings, tags=None, links=None, stats=None):
        """Sauvegarde les données traitées"""
        print(f"\n💾 Sauvegarde des données traitées...")
        
        saved_files = []
        
        try:
            # Sauvegarder movies
            movies_path = self.processed_dir / f'movies_{self.dataset_name}.csv'
            movies.to_csv(movies_path, index=False)
            print(f"   ✓ Films: {movies_path.name}")
            saved_files.append(movies_path)
            
            # Sauvegarder ratings
            ratings_path = self.processed_dir / f'ratings_{self.dataset_name}.csv'
            ratings.to_csv(ratings_path, index=False)
            print(f"   ✓ Ratings: {ratings_path.name}")
            saved_files.append(ratings_path)

            # Sauvegarder tags
            if tags is not None:
                tags_path = self.processed_dir / f'tags_{self.dataset_name}.csv'
                tags.to_csv(tags_path, index=False)
                print(f"   ✓ Tags: {tags_path.name}")
                saved_files.append(tags_path)

            # Sauvegarder links
            if links is not None:
                links_path = self.processed_dir / f'links_{self.dataset_name}.csv'
                links.to_csv(links_path, index=False)
                print(f"   ✓ Links: {links_path.name}")
                saved_files.append(links_path)

            # Sauvegarder statistiques
            if stats is not None:
                stats_path = self.processed_dir / f'stats_{self.dataset_name}.json'
                with open(stats_path, 'w') as f:
                    json.dump(stats, f, indent=2)
                print(f"   ✓ Stats: {stats_path.name}")
                saved_files.append(stats_path)
            
            return saved_files
            
        except Exception as e:
            print(f"   ✗ Erreur lors de la sauvegarde: {e}")
            raise

    def display_statistics(self, stats):
        """Affiche les statistiques"""
        if stats is None:
            print("\n⚠️  Pas de statistiques disponibles")
            return
        
        print("\n" + "="*80)
        print(f"📊 STATISTIQUES - MOVIELENS {self.dataset_name.upper()}")
        print("="*80)

        print(f"\n🎬 Données générales:")
        print(f"   Films:        {stats['n_movies']:>12,}")
        print(f"   Utilisateurs: {stats['n_users']:>12,}")
        print(f"   Ratings:      {stats['n_ratings']:>12,}")
        print(f"   Sparsité:     {stats['sparsity']:>11.2%}")

        print(f"\n⭐ Ratings:")
        print(f"   Moyenne:      {stats['avg_rating']:>12.2f}")
        print(f"   Écart-type:   {stats['std_rating']:>12.2f}")
        print(f"   Min-Max:      {stats['min_rating']:>6.1f} - {stats['max_rating']:.1f}")

        print(f"\n👥 Par utilisateur:")
        print(f"   Moyenne:      {stats['avg_ratings_per_user']:>12.1f} ratings")
        print(f"   Médiane:      {stats['median_ratings_per_user']:>12.0f} ratings")

        print(f"\n🎞️  Par film:")
        print(f"   Moyenne:      {stats['avg_ratings_per_movie']:>12.1f} ratings")
        print(f"   Médiane:      {stats['median_ratings_per_movie']:>12.0f} ratings")

        print(f"\n🎭 Genres:")
        print(f"   Nombre:       {stats['n_genres']:>12}")
        print(f"   Top 5:")
        for genre, count in stats['top_5_genres'].items():
            print(f"      • {genre:<20} {count:>10,}")
        
        if 'n_tags' in stats:
            print(f"\n🏷️  Tags:")
            print(f"   Total:        {stats['n_tags']:>12,}")
            print(f"   Uniques:      {stats['n_unique_tags']:>12,}")
        
        print("\n" + "="*80)
    
    def process_dataset(self):
        """Pipeline complet de traitement"""
        print("\n" + "="*80)
        print(f"🚀 TRAITEMENT MOVIELENS {self.dataset_name.upper()}")
        print("="*80)
        
        try:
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
            saved_files = self.save_processed_data(movies, ratings, tags, links, stats)
            
            # 7. Afficher
            self.display_statistics(stats)
            
            print("\n" + "="*80)
            print("✅ TRAITEMENT TERMINÉ AVEC SUCCÈS!")
            print("="*80)
            
            print(f"\n📁 Fichiers sauvegardés dans: {self.processed_dir.absolute()}")
            for file_path in saved_files:
                print(f"   • {file_path.name}")
            
            print(f"\n💡 Pour utiliser ces données:")
            print(f"   from complete_system import CompleteRecommenderSystem")
            print(f"   system = CompleteRecommenderSystem()")
            print(f"   system.load_and_prepare(")
            print(f"       'data/processed/movies_{self.dataset_name}.csv',")
            print(f"       'data/processed/ratings_{self.dataset_name}.csv'")
            print(f"   )")
            
            return movies, ratings, tags, links, stats
            
        except Exception as e:
            print(f"\n❌ ERREUR: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


def parse_arguments():
    """Parse les arguments de la ligne de commande"""
    parser = argparse.ArgumentParser(
        description='Télécharge et traite les datasets MovieLens',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  %(prog)s --dataset 1m
  %(prog)s --dataset latest-small --raw-dir custom/raw
  %(prog)s --list
  %(prog)s --dataset 100k --raw-dir data/raw --processed-dir data/processed
        """
    )
    
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        choices=list(MovieLensDownloader.DATASETS.keys()),
        help='Dataset à télécharger (ex: 1m, latest-small)'
    )
    
    parser.add_argument(
        '--raw-dir',
        type=str,
        default='data/raw',
        help='Dossier pour les fichiers bruts (défaut: data/raw)'
    )
    
    parser.add_argument(
        '--processed-dir',
        type=str,
        default='data/processed',
        help='Dossier pour les fichiers traités (défaut: data/processed)'
    )
    
    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='Affiche la liste des datasets disponibles'
    )
    
    return parser.parse_args()


def main():
    """Fonction principale avec CLI"""
    args = parse_arguments()
    
    # Afficher la liste des datasets
    if args.list:
        MovieLensDownloader.show_available_datasets()
        return
    
    # Vérifier qu'un dataset est spécifié
    if not args.dataset:
        print("Erreur: --dataset requis (ou utilisez --list pour voir les options)")
        print("\nExemple: python download_movielens.py --dataset 1m")
        sys.exit(1)
    
    # Traiter le dataset
    try:
        downloader = MovieLensDownloader(
            dataset_name=args.dataset,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir
        )
        
        movies, ratings, tags, links, stats = downloader.process_dataset()
        
    except KeyboardInterrupt:
        print("\nInterruption par l'utilisateur")
        sys.exit(1)
    except Exception as e:
        print(f"\nErreur fatale: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
import pandas as pd


class MovieLensDataLoader:
    """Chargeur de données MovieLens optimisé"""
    
    def __init__(self, movies_path: str, ratings_path: str):
        self.movies_path = movies_path
        self.ratings_path = ratings_path
        
    def load_data(self):
        """Charge les données depuis les fichiers .dat ou .csv"""
        print("Chargement des données...")
        
        # Déterminer le format
        is_dat = self.movies_path.endswith('.dat')
        
        if is_dat:
            # Format .dat (MovieLens original)
            movies = pd.read_csv(
                self.movies_path,
                sep='::',
                engine='python',
                names=['movieId', 'title', 'genres'],
                encoding='latin-1'
            )
            
            ratings = pd.read_csv(
                self.ratings_path,
                sep='::',
                engine='python',
                names=['userId', 'movieId', 'rating', 'timestamp'],
                encoding='latin-1'
            )
        else:
            # Format .csv (preprocessed)
            movies = pd.read_csv(self.movies_path)
            ratings = pd.read_csv(self.ratings_path)
        
        print(f"  {len(movies)} films")
        print(f"  {len(ratings)} ratings")
        
        return movies, ratings
    
    def create_user_item_matrix(self, ratings: pd.DataFrame):
        """Crée la matrice user-item"""
        print("Création de la matrice user-item...")
        
        user_item_matrix = ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating',
            fill_value=0
        )
        
        print(f"  Matrice: {user_item_matrix.shape}")
        return user_item_matrix
    
    def split_train_test(self, ratings: pd.DataFrame, test_size: float = 0.2, 
                        random_state: int = 42):
        """Divise en train/test"""
        print(f"\nDivision train/test ({int((1-test_size)*100)}%/{int(test_size*100)}%)...")
        
        ratings_shuffled = ratings.sample(frac=1, random_state=random_state)
        split_idx = int(len(ratings_shuffled) * (1 - test_size))
        
        train = ratings_shuffled[:split_idx].reset_index(drop=True)
        test = ratings_shuffled[split_idx:].reset_index(drop=True)
        
        print(f"  Train: {len(train):,} ratings")
        print(f"  Test:  {len(test):,} ratings")
        
        return train, test
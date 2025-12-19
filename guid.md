# 🎬 Guide d'Utilisation - MovieLens Datasets

Guide complet pour télécharger et utiliser les datasets MovieLens dans votre système de recommandation.

---

## 🚀 Installation Ultra-Rapide (Recommandé)

### Option 1: Setup Automatique (1 commande)

```bash
# Télécharge et configure tout automatiquement
python quick_setup.py latest-small

# Puis démarrer
python quick_start.py
```

C'est tout ! Le système est prêt. ✨

---

### Option 2: Installation Manuelle

```bash
# 1. Télécharger MovieLens
python movielens_downloader.py

# 2. Choisir le dataset quand demandé
# Recommandé pour débuter: latest-small

# 3. Les données sont dans data/processed/
```

---

## 📊 Datasets Disponibles

| Dataset | Taille | Films | Utilisateurs | Ratings | Recommandé pour |
|---------|--------|-------|--------------|---------|-----------------|
| **100k** | 5 MB | 1,682 | 943 | 100K | Tests ultra-rapides |
| **1m** | 6 MB | 3,883 | 6,040 | 1M | Développement |
| **latest-small** | 1 MB | ~9,000 | ~600 | ~100K | **Débutants** ⭐ |
| **10m** | 63 MB | 10,681 | 71,567 | 10M | Production légère |
| **20m** | 190 MB | 27,278 | 138,493 | 20M | **Production** ⭐ |
| **25m** | 250 MB | 62,423 | 162,541 | 25M | Recherche |
| **latest** | ~265 MB | ~58,000 | ~280,000 | ~27M | Recherche avancée |

### 💡 Quelle version choisir ?

**Pour apprendre et tester:**
```bash
python quick_setup.py latest-small
# ✓ Rapide (< 1 min)
# ✓ Léger en mémoire
# ✓ Parfait pour débuter
```

**Pour un projet réel:**
```bash
python quick_setup.py 20m
# ✓ Données riches
# ✓ Performances réalistes
# ✓ Production-ready
```

**Pour la recherche:**
```bash
python quick_setup.py 25m
# ✓ Dataset le plus complet
# ✓ Tags et métadonnées
# ✓ État de l'art
```

---

## 📂 Structure des Données

### Après téléchargement:

```
data/
├── raw/
│   └── ml-latest-small/        # Dataset brut extrait
│       ├── movies.csv
│       ├── ratings.csv
│       ├── tags.csv
│       └── links.csv
│
└── processed/
    ├── movies_latest-small.csv      # ✅ Films nettoyés
    ├── ratings_latest-small.csv     # ✅ Ratings standardisés
    ├── tags_latest-small.csv        # ✅ Tags (si disponible)
    ├── links_latest-small.csv       # ✅ Liens IMDb/TMDb
    └── stats_latest-small.json      # ✅ Statistiques
```

### Format des fichiers traités:

**movies_*.csv**
```csv
movieId,title,genres,year,tags
1,Toy Story (1995),Adventure|Animation|Children|Comedy|Fantasy,1995,pixar animation
2,Jumanji (1995),Adventure|Children|Fantasy,1995,
```

**ratings_*.csv**
```csv
userId,movieId,rating,timestamp
1,1,4.0,964982703
1,3,4.0,964981247
```

**tags_*.csv** (si disponible)
```csv
userId,movieId,tag,timestamp
2,60756,funny,1445714994
2,60756,Highly quotable,1445714996
```

---

## 💻 Utilisation dans le Code

### 1. Chargement Simple

```python
from src.data.data_loader import DataLoader

# Charger les données
loader = DataLoader(
    'data/processed/movies_latest-small.csv',
    'data/processed/ratings_latest-small.csv'
)

movies, ratings = loader.load_data()

print(f"✓ {len(movies)} films")
print(f"✓ {len(ratings)} ratings")
```

### 2. Avec Preprocessing

```python
from src.data.data_loader import DataLoader
from src.data.preprocessor import MoviePreprocessor

# Charger
loader = DataLoader(
    'data/processed/movies_latest-small.csv',
    'data/processed/ratings_latest-small.csv'
)
movies, ratings = loader.load_data()

# Prétraiter
preprocessor = MoviePreprocessor()
movies = preprocessor.create_content_features(movies)

# Créer la matrice
user_item_matrix = loader.create_user_item_matrix(ratings)
```

### 3. Utilisation Complète

```python
from src.data.data_loader import DataLoader
from src.data.preprocessor import MoviePreprocessor
from src.models.hybrid_recommender import HybridRecommender

# Pipeline complet
loader = DataLoader(
    'data/processed/movies_latest-small.csv',
    'data/processed/ratings_latest-small.csv'
)

movies, ratings = loader.load_data()

preprocessor = MoviePreprocessor()
movies = preprocessor.create_content_features(movies)

user_item_matrix = loader.create_user_item_matrix(ratings)

# Entraîner
model = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
model.fit(user_item_matrix, movies)

# Recommander
recommendations = model.recommend(user_id=1, n_recommendations=10)

for movie_id, score in recommendations:
    movie = movies[movies['movieId'] == movie_id].iloc[0]
    print(f"{movie['title']}: {score:.2f}")
```

---

## 🔄 Changer de Dataset

### Télécharger un autre dataset:

```bash
# Télécharger MovieLens 20M
python movielens_downloader.py
# Choisir: 20m

# Ou directement:
python quick_setup.py 20m
```

### Utiliser dans le code:

```python
# Changer juste les chemins
loader = DataLoader(
    'data/processed/movies_20m.csv',      # ← Changé
    'data/processed/ratings_20m.csv'       # ← Changé
)
```

---

## 📊 Statistiques des Datasets

### Voir les stats après téléchargement:

```python
import json

# Charger les statistiques
with open('data/processed/stats_latest-small.json') as f:
    stats = json.load(f)

print(f"Films: {stats['n_movies']:,}")
print(f"Utilisateurs: {stats['n_users']:,}")
print(f"Ratings: {stats['n_ratings']:,}")
print(f"Sparsité: {stats['sparsity']:.2%}")
print(f"Note moyenne: {stats['avg_rating']:.2f}")
```

### Exemple de sortie:

```
Films: 9,742
Utilisateurs: 610
Ratings: 100,836
Sparsité: 98.31%
Note moyenne: 3.50
Top 5 genres:
  • Drama: 4,361
  • Comedy: 3,756
  • Thriller: 1,894
  • Romance: 1,596
  • Action: 1,545
```

---

## 🛠️ Commandes Utiles

### Télécharger tous les datasets (pour comparer):

```bash
# Télécharger plusieurs datasets
for dataset in latest-small 1m 20m; do
    python movielens_downloader.py <<< $dataset
done
```

### Comparer les performances:

```python
datasets = ['latest-small', '1m', '20m']

for dataset in datasets:
    loader = DataLoader(
        f'data/processed/movies_{dataset}.csv',
        f'data/processed/ratings_{dataset}.csv'
    )
    
    movies, ratings = loader.load_data()
    
    # Entraîner et évaluer...
    print(f"{dataset}: RMSE = {rmse:.4f}")
```

---

## 🎯 Cas d'Usage

### 1. Projet Universitaire

```bash
# Dataset léger et rapide
python quick_setup.py latest-small

# Entraîner tous les modèles
python advanced_main.py
```

**Avantages:**
- ✓ Téléchargement rapide (< 1 min)
- ✓ Entraînement rapide (< 5 min)
- ✓ Assez de données pour démontrer

---

### 2. Prototype Startup

```bash
# Dataset production-ready
python quick_setup.py 20m

# Démarrer l'API
cd api && python app.py
```

**Avantages:**
- ✓ Données réalistes
- ✓ Performance représentative
- ✓ Scalable

---

### 3. Recherche Académique

```bash
# Dataset le plus complet
python quick_setup.py 25m

# Expérimentations avancées
python advanced_main.py
```

**Avantages:**
- ✓ Maximum de données
- ✓ Tags et métadonnées
- ✓ Résultats publiables

---

## 🔍 Analyse Exploratoire

### Script d'analyse rapide:

```python
import pandas as pd
import matplotlib.pyplot as plt

# Charger
movies = pd.read_csv('data/processed/movies_latest-small.csv')
ratings = pd.read_csv('data/processed/ratings_latest-small.csv')

# Distribution des ratings
plt.figure(figsize=(10, 6))
ratings['rating'].hist(bins=10)
plt.title('Distribution des Ratings')
plt.xlabel('Rating')
plt.ylabel('Fréquence')
plt.savefig('ratings_distribution.png')

# Films les plus notés
top_movies = ratings.groupby('movieId').size().sort_values(ascending=False).head(10)
movie_titles = movies.set_index('movieId')['title']

plt.figure(figsize=(12, 6))
top_movies.plot(kind='bar')
plt.title('Top 10 Films les Plus Notés')
plt.xticks(range(10), [movie_titles[mid] for mid in top_movies.index], rotation=45)
plt.tight_layout()
plt.savefig('top_movies.png')

print("✓ Graphiques générés")
```

---

## ⚠️ Problèmes Courants

### Erreur: "File not found"

```bash
# Solution: Retélécharger
rm -rf data/raw/*
python movielens_downloader.py
```

### Erreur: "Memory Error" avec gros datasets

```python
# Solution: Charger par chunks
for chunk in pd.read_csv('ratings_25m.csv', chunksize=100000):
    # Traiter chunk par chunk
    process(chunk)
```

### Téléchargement interrompu

```bash
# Solution: Reprendre où on était
python movielens_downloader.py
# Le script détecte les fichiers existants
```

---

## 📚 Ressources

### Documentation Officielle
- [MovieLens Datasets](https://grouplens.org/datasets/movielens/)
- [README MovieLens](https://files.grouplens.org/datasets/movielens/ml-25m-README.html)

### Papers
- Harper, F. M., & Konstan, J. A. (2015). "The MovieLens Datasets: History and Context"
- [Netflix Prize](https://www.netflixprize.com/)

### Outils
- [Surprise](http://surpriselib.com/) - Library de recommandation
- [LightFM](https://github.com/lyst/lightfm) - Hybrid recommender

---

## 💡 Tips & Astuces

### 1. Commencer petit, scaler progressivement

```bash
# Phase 1: Développement
python quick_setup.py latest-small

# Phase 2: Tests
python quick_setup.py 1m

# Phase 3: Production
python quick_setup.py 20m
```

### 2. Utiliser les tags pour améliorer les recommandations

```python
# Si tags disponibles
tags = pd.read_csv('data/processed/tags_latest-small.csv')

# Agréger par film
movie_tags = tags.groupby('movieId')['tag'].apply(' '.join)

# Ajouter aux features
movies = movies.merge(movie_tags, on='movieId', how='left')
```

### 3. Cache pour accélérer

```python
import pickle

# Sauvegarder la matrice calculée
with open('user_item_matrix.pkl', 'wb') as f:
    pickle.dump(user_item_matrix, f)

# Charger rapidement
with open('user_item_matrix.pkl', 'rb') as f:
    user_item_matrix = pickle.load(f)
```

---

## 🎓 Citation

Si vous utilisez MovieLens dans vos travaux:

```bibtex
@article{harper2015movielens,
  title={The movielens datasets: History and context},
  author={Harper, F. Maxwell and Konstan, Joseph A},
  journal={ACM Transactions on Interactive Intelligent Systems (TiiS)},
  volume={5},
  number={4},
  pages={1--19},
  year={2015},
  publisher={ACM New York, NY, USA}
}
```

---

**🎬 Bon développement avec MovieLens !**

*Pour toute question: Consultez le README.md principal*
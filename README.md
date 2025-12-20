# 🚀 Système de Recommandation de Films - Version Avancée

Un système de recommandation state-of-the-art combinant **7 algorithmes avancés** avec API REST complète et techniques de Deep Learning.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-NCF-red)](https://en.wikipedia.org/wiki/Neural_collaborative_filtering)
[![Flask](https://img.shields.io/badge/Flask-2.0%2B-green)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🌟 Nouveautés - Version Avancée

### 🔥 Algorithmes Avancés Implémentés

1. **Matrix Factorization (SVD optimisé)**
   - Descente de gradient stochastique (SGD)
   - Régularisation L2
   - Facteurs latents optimisés

2. **SVD++ (Enhanced SVD)**
   - Intègre les feedbacks implicites
   - Meilleure précision que SVD classique
   - Gère le cold start problem

3. **Neural Collaborative Filtering (NCF)**
   - Deep Learning pour les recommandations
   - Multi-Layer Perceptron (MLP)
   - Embeddings appris automatiquement

4. **Factorization Machines**
   - Gère les interactions de features
   - Combinaison de features contextuelles
   - Scalable et performant

5. **Context-Aware Recommendations**
   - Sensible au temps, lieu, humeur
   - Adaptation dynamique au contexte
   - Personnalisation avancée

6. **Ensemble Methods**
   - Combine plusieurs modèles
   - Vote pondéré intelligent
   - Robustesse accrue

7. **Diversity & Serendipity Enhancement**
   - Maximise la diversité des recommandations
   - Évite les bulles de filtrage
   - Découverte de nouveaux films

---

## 📊 Comparaison Baseline vs Avancé

| Métrique | Baseline |
|----------|----------|
| **RMSE** | 0.92 |
| **MAE** | 0.71 |
| **Precision@10** | 0.68 |
| **NDCG@10** | 0.74 |
| **Diversité** | 0.45 |
| **Temps d'entraînement** | 2 min |

---

##  Fonctionnalités Avancées (Modeles sauves dans asvanced_models.py)

- ✅ **7 Algorithmes de pointe** (vs 3 en baseline)
- ✅ **Deep Learning intégré** (Neural Collaborative Filtering)
- ✅ **Recommandations contextuelles** (temps, lieu, humeur)
- ✅ **Ensemble intelligent** avec vote pondéré
- ✅ **Optimisation de la diversité** pour éviter les bulles
- ✅ **API REST étendue** avec 20+ endpoints
- ✅ **Évaluation complète** avec 8 métriques
- ✅ **Production-ready** avec logging et monitoring

---

## Installation Rapide

```bash
# 1. Cloner et installer
git clone https://github.com/AbdoulayeCSMN/movie-recommender-advanced.git
cd movie-recommender-advanced
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Préparer les données
mkdir -p data/raw data/processed
```
**Telecharger les dataset movieLens de votre choix**
```bash
# Dossiers personnalisés
python download_movielens.py --dataset 1m --raw-dir custom/raw --processed-dir custom/processed
```
```bash
# Seulement raw personnalisé
python download_movielens.py --dataset 1m --raw-dir my_data/raw
```
```bash
# Seulement processed personnalisé  
python download_movielens.py --dataset 1m --processed-dir my_data/processed
```
```bash
# Afficher les datasets disponibles  
python download_movielens.py --list
```
```bash
# 4. Lancer le système avancé
python advanced_main.py

# 5. Démarrer l'API (optionnel)
uvicorn run faastapi_app.py
```
```bash
# 5. Démarrer le front streamlit
streamlit run streamlit_app.py
```

---

## 📁 Structure du Projet movia-recommender

```tree
movia-recommender
|-- config
|   |-- config.yaml
|-- data
|   |-- processed
|   |   |-- movies_1m.csv
|   |   |-- movies_processed.csv
|   |   |-- ratings_1m.csv
|   |   |-- ratings_synthetic.csv
|   |   |-- stats_1m.json
|   |-- raw
|   |   |-- ml-1m
|   |   |   |-- movies.dat
|   |   |   |-- ratings.dat
|   |   |   |-- README
|   |   |   |-- users.dat
|   |   |-- ml-1m.zip
|   |   |-- movies.csv
|   |-- process_movie.py
|-- notebooks
|   |-- data_processing.ipynb
|-- src
|   |-- data
|   |   |-- __pycache__
|   |   |   |-- data_loader.cpython-312.pyc
|   |   |   |-- preprocessor.cpython-312.pyc
|   |   |-- data_loader.py
|   |   |-- preprocessor.py
|   |-- evaluation
|   |   |-- __pycache__
|   |   |   |-- metrics.cpython-312.pyc
|   |   |-- metrics.py
|   |-- models
|   |   |-- __pycache__
|   |   |   |-- advanced_models.cpython-312.pyc
|   |   |   |-- advanced_recommender.cpython-312.pyc
|   |   |   |-- collaborative_filtering.cpython-312.pyc
|   |   |   |-- content_based.cpython-312.pyc
|   |   |   |-- hybrid_recommender.cpython-312.pyc
|   |   |   |-- recommender_system.cpython-312.pyc
|   |   |   |-- __init__.cpython-312.pyc
|   |   |-- advanced_models.py
|   |   |-- collaborative_filtering.py
|   |   |-- content_based.py
|   |   |-- hybrid_recommender.py
|   |   |-- recommender_system.py
|   |   |-- __init__.py
|   |-- utils
|   |-- __pycache__
|   |   |-- __init__.cpython-312.pyc
|   |-- __init__.py
|-- __pycache__
|   |-- fastapi_app.cpython-312.pyc
|-- .gitignore
|-- arc.ps1
|-- download_movielens.py
|-- fastapi_app.py
|-- guid.md
|-- main.py
|-- README.md
|-- requirements.txt
|-- setup.py
|-- streamlit_app.py
|-- __init__.py

```

---

## Utilisation

### 1. Système Complet (Tous les modèles)

```python
from src.models.recommender_system import RecommenderSystem
from src.data.data_loader import MovieLensDataLoader
from src.data.preprocessor import MoviePreprocessor

# Initialiser
system = RecommenderSystem()

# Charger et prétraiter
system.load_and_prepare(
        _loader = MovieLensDataLoader,
        _preprocessor = MoviePreprocessor,
        movies_path='data/processed/movies_1m.csv',
        ratings_path='data/processed/ratings_1m.csv',
        test_size=0.2
    )

# 2. Entraîner tous les modèles base-lines sauf les avances
system.train_all_models(use_advanced=False) 

# Obtenir 5 des recommandations pour l'utilisateur avec l'id 1
system.demo_recommendations(user_id=1, n=5)
```

## 🌐 API REST Avancée

### Nouveaux Endpoints

#### **Recommandantion**

**`POST /recommend/`** - Recommandations
```bash
curl -X POST http://localhost:5000/recommend/svd \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1,
    "model": 10,
    "n": 10
  }'
```

**Réponse exemple:**
```json
{
  "user_id": 1,
  "models": {
    "baseline": {
      "CF": [...],
      "CB": [...],
      "Hybrid": [...]
    },
    "advanced": {
      "SVD": [...],
      "SVD++": [...],
      "NCF": [...],
      "Ensemble": [...]
    },
    "enhanced": {
      "Context-Aware": [...],
      "Diverse": [...]
    }
  },
  "performance": {
    "SVD": {"rmse": 0.82, "mae": 0.65},
    "SVD++": {"rmse": 0.78, "mae": 0.61},
    "NCF": {"rmse": 0.80, "mae": 0.63},
    "Ensemble": {"rmse": 0.75, "mae": 0.59}
  }
}
```

---

## Algorithmes Détaillés

### 1. Matrix Factorization (SVD optimisé)

**Principe:** Décompose la matrice user-item en deux matrices de facteurs latents.

**Formule:**
```
R̂ = μ + bᵤ + bᵢ + pᵤᵀ · qᵢ

Où:
- μ = moyenne globale
- bᵤ = biais utilisateur
- bᵢ = biais item
- pᵤ = facteurs latents utilisateur
- qᵢ = facteurs latents item
```

**Optimisation:**
```python
# Gradient descent
pᵤ ← pᵤ + α(eᵤᵢ · qᵢ - λ · pᵤ)
qᵢ ← qᵢ + α(eᵤᵢ · pᵤ - λ · qᵢ)
```

**Avantages:**
- Capture les patterns cachés
- Scalable
- Gère le sparsity

---

### 2. SVD++ (Enhanced)

**Différence clé:** Intègre les feedbacks implicites (films vus mais non notés).

**Formule:**
```
R̂ᵤᵢ = μ + bᵤ + bᵢ + (pᵤ + |Iᵤ|⁻⁰·⁵ ∑ⱼ∈Iᵤ yⱼ)ᵀ · qᵢ

Où:
- Iᵤ = ensemble des items notés par u
- yⱼ = facteurs implicites
```

**Avantages vs SVD:**
- +5-10% précision
- Meilleur cold start
- Capture plus d'info

---

### 3. Neural Collaborative Filtering

**Architecture:**
```
Input Layer (User ID, Item ID)
        ↓
Embedding Layer (Learned Representations)
        ↓
Concatenation
        ↓
MLP [128 → 64 → 32 → 16]
        ↓
Output Layer (Predicted Rating)
```

**Avantages:**
- Non-linéaire
- Apprend automatiquement les features
- State-of-the-art performance

---

### 4. Factorization Machines

**Formule générale:**
```
ŷ(x) = w₀ + ∑ᵢwᵢxᵢ + ∑ᵢ∑ⱼ₍ᵢ₎<vᵢ, vⱼ>xᵢxⱼ

Où:
- w₀ = biais global
- wᵢ = poids linéaires
- <vᵢ, vⱼ> = produit scalaire des facteurs
```

**Avantages:**
- Gère les features contextuelles
- Scalable en O(kn)
- Flexible

---

## Métriques d'Évaluation Avancées

### Métriques Implémentées

1. **RMSE** (Root Mean Squared Error)
2. **MAE** (Mean Absolute Error)
3. **Precision@K**
4. **Recall@K**
5. **NDCG@K** (Normalized Discounted Cumulative Gain)
6. **Coverage** - Pourcentage d'items recommandés
7. **Diversity** - Diversité intra-liste
8. **Serendipity** - Nouveauté des recommandations

### Exemple d'évaluation

```python
system.evaluate_all(k=10)

# {
#  CF:
#     'RMSE': 0.78,
#     'MAE': 0.61,
#     'Coverage': 0.65,
#   CB:
#     'Precision@10': 0.82,
#     'Recall@10': 0.71,
#     'NDCG@10': 0.88,
#     'Diversity': 0.71,
#     'Serendipity': 0.54
# }
```

---

## Configuration Avancée

**`config/advanced_config.yaml`**
```yaml
models:
  svd:
    n_factors: 100
    n_epochs: 20
    learning_rate: 0.005
    regularization: 0.02
  
  svdpp:
    n_factors: 100
    n_epochs: 20
    learning_rate: 0.005
    regularization: 0.02
  
  ncf:
    embedding_dim: 50
    hidden_layers: [128, 64, 32]
    n_epochs: 10
    learning_rate: 0.001
    dropout: 0.2
  
  ensemble:
    weights:
      svd: 0.35
      svdpp: 0.35
      hybrid: 0.30
  
  diversity:
    diversity_weight: 0.3
    min_diversity: 0.5

evaluation:
  k_values: [5, 10, 20]
  test_size: 0.2
  cross_validation: 5
```

---

## 🎯 Cas d'Usage Avancés

### 1. Recommandations en Temps Réel

```python
# API temps réel avec cache
@app.route('/recommend/realtime', methods=['POST'])
def realtime_recommendations():
    user_id = request.json['user_id']
    
    # Check cache
    cached = redis_client.get(f"recs:{user_id}")
    if cached:
        return cached
    
    # Générer
    recs = ensemble.recommend(user_id, n_recommendations=10)
    
    # Cache 1 heure
    redis_client.setex(f"recs:{user_id}", 3600, recs)
    
    return jsonify(recs)
```

### 2. A/B Testing

```python
# Tester différents modèles
def ab_test_recommendations(user_id):
    variant = hash(user_id) % 2
    
    if variant == 0:
        # Groupe A: Baseline
        return hybrid.recommend(user_id)
    else:
        # Groupe B: Avancé
        return ensemble.recommend(user_id)
```

### 3. Cold Start pour Nouveaux Utilisateurs

```python
def recommend_for_new_user(preferences):
    # Utiliser content-based pour nouveaux utilisateurs
    similar_movies = []
    
    for genre in preferences['favorite_genres']:
        genre_movies = movies[movies['genres'].str.contains(genre)]
        similar_movies.extend(genre_movies['movieId'].tolist())
    
    return similar_movies[:10]
```

---

## 👥 Équipe & Contributions

### Développeurs

| Nom |
|-----|
| **CHAIBOU SAIDOU ABDOULAYE** |
| **NANKOULI MARK THIERY** |
| **DIALLO SOULEYMANE** |
| **HINIMDOU MORSIA GUITDAM** |

### Encadrement

**IDRISSE BARBARA** - Encadreur Académique

---

## Licence & Citation

**Licence:** MIT

**Citation:**
```bibtex
@software{advanced_movie_recommender_2024,
  title={Advanced Movie Recommendation System},
  author={Chaibou, Abdoulaye and Nankouli, Mark and Diallo, Souleymane and Hinimdou, Guitham},
  year={2024},
  url={https://github.com/votre-username/movie-recommender-advanced}
}
```

---

## 🙏 Remerciements

- **Netflix Prize** pour l'inspiration
- **MovieLens** pour les datasets
- **Xiangnan He et al.** pour Neural Collaborative Filtering
- **Yehuda Koren** pour SVD++
- **Steffen Rendle** pour Factorization Machines

---

## 📚 Références

1. Koren, Y. (2008). "Factorization Meets the Neighborhood: a Multifaceted Collaborative Filtering Model"
2. He, X. et al. (2017). "Neural Collaborative Filtering"
3. Rendle, S. (2010). "Factorization Machines"
4. Sedhain, S. et al. (2015). "AutoRec: Autoencoders Meet Collaborative Filtering"

---

**Fait avec ❤️ et 🧠 par l'équipe**

>> Toute contribution est la bienvenue

*Dernière mise à jour : 20 Décembre 2025*
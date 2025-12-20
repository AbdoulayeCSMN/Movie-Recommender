from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
import time
import warnings
from src.data.data_loader import MovieLensDataLoader
from src.data.preprocessor import MoviePreprocessor
warnings.filterwarnings('ignore')

# Import des modèles
from src.models.recommender_system import (
    RecommenderSystem,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global system, initialization_time

    print("Initialisation de l'API FastAPI MovieLens...")
    start = time.time()

    success = initialize_system()
    if not success:
        raise RuntimeError("Échec de l'initialisation du système")

    initialization_time = time.time() - start
    print(f"Système prêt en {initialization_time:.1f}s")

    yield

    print("Arrêt de l'API FastAPI MovieLens...")


# =======================
# INITIALISATION FASTAPI
# =======================
app = FastAPI(
    title="MovieLens Recommender API",
    version="1.0.0",
    description="API FastAPI pour le système de recommandation MovieLens",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales
system: RecommenderSystem = None
initialization_time: float = None

# =======================
# MODELES DE DONNEES
# =======================
class RecommendRequest(BaseModel):
    user_id: int
    model: str = "hybrid"
    n: int = 10

class RecommendBatchRequest(BaseModel):
    user_ids: list[int]
    model: str = "hybrid"
    n: int = 5

class CompareRequest(BaseModel):
    user_id: int
    n: int = 5

# =======================
# INITIALISATION DU SYSTEME
# =======================
def initialize_system():
    global system, initialization_time
    start = time.time()
    try:
        raw_dir = Path("data/raw/ml-1m")
        processed_dir = Path("data/processed")

        movies_path = None
        ratings_path = None

        # Chercher fichiers traités
        if processed_dir.exists():
            movies_files = list(processed_dir.glob("movies*.csv"))
            ratings_files = list(processed_dir.glob("ratings*.csv"))
            if movies_files and ratings_files:
                movies_path = str(movies_files[0])
                ratings_path = str(ratings_files[0])

        # Sinon raw
        if not movies_path and raw_dir.exists():
            if (raw_dir / "movies.dat").exists() and (raw_dir / "ratings.dat").exists():
                movies_path = str(raw_dir / "movies.dat")
                ratings_path = str(raw_dir / "ratings.dat")

        if not movies_path:
            print("Aucun fichier de données trouvé!")
            return False

        # Initialiser système
        system = RecommenderSystem()
        system.load_and_prepare(
            MovieLensDataLoader,
            MoviePreprocessor,
            movies_path, 
            ratings_path, test_size=0.2)
        system.train_all_models(use_advanced=False)
        initialization_time = time.time() - start
        print(f"Système initialisé en {initialization_time:.1f}s")
        return True

    except Exception as e:
        print(f"Erreur: {e}")
        import traceback
        traceback.print_exc()
        return False

# =======================
# ENDPOINTS INFO
# =======================
@app.get("/")
def home():
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    return {
        "service": "MovieLens Recommender API",
        "version": "1.0.0",
        "status": "ready",
        "stats": {
            "movies": len(system.movies),
            "users": system.user_item_matrix.shape[0],
            "models": list(system.models.keys()),
            "initialization_time": f"{initialization_time:.1f}s"
        },
        "endpoints": {
            "info": ["/", "/health", "/stats"],
            "movies": ["/movies", "/movie/{id}", "/search"],
            "recommendations": ["/recommend", "/recommend/batch", "/compare"],
            "user": ["/user/{id}/ratings", "/user/{id}/profile"]
        }
    }

@app.get("/health")
def health():
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    return {
        "status": "healthy",
        "uptime": f"{initialization_time:.1f}s",
        "models_loaded": len(system.models),
        "ready": True
    }

@app.get("/stats")
def stats():
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")

    genres_count = {}
    if "genres" in system.movies.columns:
        for genres_str in system.movies["genres"].dropna():
            for genre in str(genres_str).split():
                genres_count[genre] = genres_count.get(genre, 0) + 1

    top_genres = sorted(genres_count.items(), key=lambda x: x[1], reverse=True)[:10]
    ratings_per_user = system.user_item_matrix.astype(bool).sum(axis=1)

    return {
        "movies": {
            "total": len(system.movies),
            "with_year": int(system.movies["year"].notna().sum())
            if "year" in system.movies.columns else 0,
            "top_genres": [{"genre": g, "count": c} for g, c in top_genres]
        },
        "users": {
            "total": system.user_item_matrix.shape[0],
            "avg_ratings": float(ratings_per_user.mean()),
            "max_ratings": int(ratings_per_user.max()),
            "min_ratings": int(ratings_per_user.min())
        },
        "models": list(system.models.keys())
    }

# =======================
# ENDPOINTS MOVIES
# =======================
@app.get("/movies")
def get_movies(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1),
    genre: str = None,
    year: int = None
):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    movies = system.movies.copy()
    if genre:
        movies = movies[movies["genres"].str.contains(genre, case=False, na=False)]
    if year and "year" in movies.columns:
        movies = movies[movies["year"] == year]
    total = len(movies)
    start = (page - 1) * per_page
    end = start + per_page
    result = movies[["movieId", "title", "genres"]].iloc[start:end]
    if "year" in movies.columns:
        result = movies[["movieId", "title", "genres", "year"]].iloc[start:end]
    return {
        "page": page,
        "per_page": per_page,
        "total": total,
        "total_pages": (total + per_page - 1) // per_page,
        "movies": result.to_dict("records")
    }

@app.get("/movie/{movie_id}")
def get_movie(movie_id: int):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    movie = system.movies[system.movies["movieId"] == movie_id]
    if movie.empty:
        raise HTTPException(status_code=404, detail="Film non trouvé")
    movie_info = movie.iloc[0].to_dict()
    similar = []
    if "CB" in system.models:
        try:
            similar = system.models["CB"].get_similar_movies(movie_id, n_similar=5)
        except:
            pass
    return {"movie": movie_info, "similar_movies": similar}

@app.get("/search")
def search_movies(query: str = Query(...), limit: int = 10):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    matches = system.movies[system.movies["title"].str.contains(query, case=False, na=False)].head(limit)
    return {"query": query, "count": len(matches), "results": matches[["movieId", "title", "genres"]].to_dict("records")}

# =======================
# ENDPOINTS RECOMMENDATIONS
# =======================
@app.post("/recommend")
def recommend(req: RecommendRequest):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    user_id = req.user_id
    model_name = req.model.upper()
    n = req.n
    if model_name not in system.models:
        raise HTTPException(status_code=404, detail=f"Modèle {model_name} non disponible")
    model = system.models[model_name]

    # Recommandations selon modèle
    if model_name == "CB":
        if user_id not in system.user_item_matrix.index:
            raise HTTPException(status_code=404, detail="Utilisateur non trouvé")
        user_ratings = system.user_item_matrix.loc[user_id]
        recs = model.recommend_for_user(user_ratings, n)
    else:
        recs = model.recommend(user_id, system.user_item_matrix, n)

    recommendations = []
    for movie_id, score in recs:
        movie = system.movies[system.movies["movieId"] == movie_id]
        if not movie.empty:
            movie_info = movie.iloc[0]
            recommendations.append({
                "movie_id": int(movie_id),
                "title": movie_info["title"],
                "genres": movie_info.get("genres", "N/A"),
                "year": int(movie_info["year"]) if "year" in movie_info and pd.notna(movie_info["year"]) else None,
                "score": float(score)
            })
    return {"user_id": user_id, "model": model_name, "n_recommendations": len(recommendations), "recommendations": recommendations}

@app.post("/recommend/batch")
def recommend_batch(req: RecommendBatchRequest):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    user_ids = req.user_ids
    model_name = req.model.upper()
    n = req.n
    results = {}
    for user_id in user_ids:
        try:
            model = system.models[model_name]
            if model_name == "CB":
                user_ratings = system.user_item_matrix.loc[user_id]
                recs = model.recommend_for_user(user_ratings, n)
            else:
                recs = model.recommend(user_id, system.user_item_matrix, n)
            results[user_id] = [
                {"movie_id": int(mid), "title": system.movies[system.movies["movieId"] == mid].iloc[0]["title"], "score": float(score)}
                for mid, score in recs
            ]
        except:
            results[user_id] = []
    return {"model": model_name, "n_recommendations": n, "results": results}

@app.post("/compare")
def compare_models(req: CompareRequest):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    user_id = req.user_id
    n = req.n
    comparison = {}
    for model_name, model in system.models.items():
        try:
            if model_name == "CB":
                user_ratings = system.user_item_matrix.loc[user_id]
                recs = model.recommend_for_user(user_ratings, n)
            else:
                recs = model.recommend(user_id, system.user_item_matrix, n)
            comparison[model_name] = [
                {"movie_id": int(mid), "title": system.movies[system.movies["movieId"] == mid].iloc[0]["title"], "score": float(score)}
                for mid, score in recs
            ]
        except:
            comparison[model_name] = []
    return {"user_id": user_id, "n_recommendations": n, "models": comparison}

# =======================
# ENDPOINTS USER
# =======================
@app.get("/user/{user_id}/ratings")
def get_user_ratings(user_id: int):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    if user_id not in system.user_item_matrix.index:
        raise HTTPException(status_code=404, detail="Utilisateur non trouvé")
    user_ratings = system.user_item_matrix.loc[user_id]
    rated = user_ratings[user_ratings > 0]
    ratings = []
    for movie_id, rating in rated.items():
        movie = system.movies[system.movies["movieId"] == movie_id]
        if not movie.empty:
            movie_info = movie.iloc[0]
            ratings.append({
                "movie_id": int(movie_id),
                "title": movie_info["title"],
                "genres": movie_info.get("genres", "N/A"),
                "rating": float(rating)
            })
    ratings.sort(key=lambda x: x["rating"], reverse=True)
    return {"user_id": user_id, "total_ratings": len(ratings), "average_rating": float(rated.mean()), "ratings": ratings}

@app.get("/user/{user_id}/profile")
def get_user_profile(user_id: int):
    if system is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")
    if user_id not in system.user_item_matrix.index:
        raise HTTPException(status_code=404, detail="Utilisateur non trouvé")
    user_ratings = system.user_item_matrix.loc[user_id]
    rated = user_ratings[user_ratings > 0]

    genre_scores = {}
    for movie_id, rating in rated.items():
        movie = system.movies[system.movies["movieId"] == movie_id]
        if not movie.empty:
            genres_str = movie.iloc[0].get("genres", "")
            for genre in str(genres_str).split():
                if genre:
                    genre_scores[genre] = genre_scores.get(genre, []) + [rating]

    favorite_genres = [{"genre": g, "avg_rating": float(np.mean(ratings)), "count": len(ratings)}
                       for g, ratings in genre_scores.items()]
    favorite_genres.sort(key=lambda x: x["avg_rating"], reverse=True)

    top_rated = [{"movie_id": int(mid), "title": system.movies[system.movies["movieId"] == mid].iloc[0]["title"], "rating": float(rating)}
                 for mid, rating in rated.nlargest(5).items()]

    return {"user_id": user_id, "total_ratings": len(rated), "average_rating": float(rated.mean()),
            "favorite_genres": favorite_genres[:5], "top_rated": top_rated}


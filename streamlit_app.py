import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from src.data.data_loader import MovieLensDataLoader
from src.data.preprocessor import MoviePreprocessor
from src.models.recommender_system import RecommenderSystem
from src.evaluation.metrics import OptimizedRecommenderMetrics, update_system_with_fast_evaluation

# Configuration de la page
st.set_page_config(
    page_title="MovieLens Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    .movie-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)


# ============================================================================
# FONCTIONS D'INITIALISATION
# ============================================================================

@st.cache_resource
def load_system():
    """Charge et initialise le système (cached)"""
    with st.spinner("Initialisation du système..."):
        system = RecommenderSystem()
        
        # Détection automatique des fichiers
        raw_dir = Path('data/raw')
        processed_dir = Path('data/processed')
        
        movies_path = None
        ratings_path = None
        
        if processed_dir.exists():
            movies_files = list(processed_dir.glob('movies*.csv'))
            ratings_files = list(processed_dir.glob('ratings*.csv'))
            if movies_files and ratings_files:
                movies_path = str(movies_files[0])
                ratings_path = str(ratings_files[0])
        
        if not movies_path and raw_dir.exists():
            if (raw_dir / 'movies.dat').exists():
                movies_path = 'data/raw/movies.dat'
                ratings_path = 'data/raw/ratings.dat'
        
        if not movies_path:
            st.error("Aucun fichier de données trouvé!")
            st.stop()
        
        # Charger
        system.load_and_prepare(
            MovieLensDataLoader,
            MoviePreprocessor,
            movies_path,
            ratings_path, test_size=0.2)
        
        # Entraîner les modèles
        system.train_all_models(use_advanced=False)
        
        # Ajouter évaluation rapide
        update_system_with_fast_evaluation(system)
        
    return system


# ============================================================================
# SIDEBAR
# ============================================================================

def render_sidebar(system):
    """Affiche la sidebar"""
    with st.sidebar:
        st.title("🎬 MovieLens")
        st.markdown("---")
        
        # Stats système
        st.subheader("📊 Statistiques")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Films", f"{len(system.movies):,}")
            st.metric("Modèles", len(system.models))
        with col2:
            st.metric("Users", f"{system.user_item_matrix.shape[0]:,}")
            ratings_count = (system.user_item_matrix > 0).sum().sum()
            st.metric("Ratings", f"{ratings_count:,}")
        
        st.markdown("---")
        
        # Navigation
        st.subheader("🧭 Navigation")
        page = st.radio(
            "Choisir une page:",
            ["🏠 Accueil", "🔍 Explorer", "🎯 Recommandations", 
             "👤 Profil Utilisateur", "📈 Évaluation", "⚙️ Paramètres"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Modèles disponibles
        with st.expander("Modèles disponibles"):
            for model_name in system.models.keys():
                st.write(f"{model_name}")
        
        st.markdown("---")
        st.caption("Made using Streamlit")
        
    return page


# ============================================================================
# PAGE: ACCUEIL
# ============================================================================

def page_home(system):
    """Page d'accueil"""
    st.title("🎬 Système de Recommandation MovieLens")
    
    st.markdown("""
    ### Bienvenue !
    
    Cette application vous permet d'explorer un système de recommandation de films 
    basé sur le célèbre dataset **MovieLens**.
    """)
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "📽️ Films", 
            f"{len(system.movies):,}",
            help="Nombre total de films dans la base"
        )
    
    with col2:
        st.metric(
            "👥 Utilisateurs", 
            f"{system.user_item_matrix.shape[0]:,}",
            help="Nombre d'utilisateurs"
        )
    
    with col3:
        ratings_count = (system.user_item_matrix > 0).sum().sum()
        st.metric(
            "⭐ Ratings", 
            f"{ratings_count:,}",
            help="Nombre total de notes"
        )
    
    with col4:
        st.metric(
            "Modèles", 
            len(system.models),
            help="Nombre de modèles entraînés"
        )
    
    st.markdown("---")
    
    # Graphiques
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution des Genres")
        
        # Compter les genres
        genre_counts = {}
        for genres_str in system.movies['genres'].dropna():
            for genre in str(genres_str).split():
                if genre:
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        genre_df = pd.DataFrame([
            {'Genre': g, 'Count': c} 
            for g, c in sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        ])
        
        fig = px.bar(
            genre_df, 
            x='Count', 
            y='Genre', 
            orientation='h',
            color='Count',
            color_continuous_scale='viridis'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Films par Année")
        
        if 'year' in system.movies.columns:
            year_counts = system.movies['year'].value_counts().sort_index()
            year_df = pd.DataFrame({
                'Année': year_counts.index,
                'Nombre de films': year_counts.values
            })
            
            fig = px.line(
                year_df, 
                x='Année', 
                y='Nombre de films',
                markers=True
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Modèles disponibles
    st.subheader("Modèles Entraînés")
    
    model_info = {
        'CF': {'name': 'Collaborative Filtering', 'desc': 'Basé sur les similarités entre utilisateurs', 'emoji': '👥'},
        'CB': {'name': 'Content-Based', 'desc': 'Basé sur les caractéristiques des films', 'emoji': '🎭'},
        'Hybrid': {'name': 'Hybrid', 'desc': 'Combine CF et CB (60-40)', 'emoji': '🔀'},
        'SVD': {'name': 'Matrix Factorization', 'desc': 'Factorisation matricielle avec SGD', 'emoji': '🧮'},
        'SVD++': {'name': 'SVD++', 'desc': 'SVD avec feedback implicite', 'emoji': '⚡'},
        'Ensemble': {'name': 'Ensemble', 'desc': 'Combinaison de plusieurs modèles', 'emoji': '🎯'}
    }
    
    cols = st.columns(3)
    for idx, (key, model) in enumerate(system.models.items()):
        with cols[idx % 3]:
            info = model_info.get(key, {'name': key, 'desc': '', 'emoji': '🤖'})
            st.markdown(f"""
            <div class="movie-card">
                <h3>{info['emoji']} {info['name']}</h3>
                <p>{info['desc']}</p>
            </div>
            """, unsafe_allow_html=True)


# ============================================================================
# PAGE: EXPLORER
# ============================================================================

def page_explore(system):
    """Page d'exploration des films"""
    st.title("Explorer les Films")
    
    # Filtres
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Recherche par titre
        search_query = st.text_input("Rechercher un film", "")
    
    with col2:
        # Filtre par genre
        all_genres = set()
        for genres_str in system.movies['genres'].dropna():
            all_genres.update(str(genres_str).split())
        genre_filter = st.selectbox("Genre", ["Tous"] + sorted(list(all_genres)))
    
    with col3:
        # Filtre par année
        if 'year' in system.movies.columns:
            years = sorted(system.movies['year'].dropna().unique())
            year_filter = st.selectbox("Année", ["Toutes"] + [int(y) for y in years])
        else:
            year_filter = "Toutes"
    
    # Appliquer les filtres
    filtered_movies = system.movies.copy()
    
    if search_query:
        filtered_movies = filtered_movies[
            filtered_movies['title'].str.contains(search_query, case=False, na=False)
        ]
    
    if genre_filter != "Tous":
        filtered_movies = filtered_movies[
            filtered_movies['genres'].str.contains(genre_filter, case=False, na=False)
        ]
    
    if year_filter != "Toutes" and 'year' in filtered_movies.columns:
        filtered_movies = filtered_movies[filtered_movies['year'] == year_filter]
    
    # Affichage
    st.markdown(f"**{len(filtered_movies)}** films trouvés")
    
    # Pagination
    items_per_page = 20
    total_pages = (len(filtered_movies) + items_per_page - 1) // items_per_page
    
    page = st.number_input("Page", min_value=1, max_value=max(1, total_pages), value=1)
    
    start_idx = (page - 1) * items_per_page
    end_idx = start_idx + items_per_page
    
    # Afficher les films
    for idx, row in filtered_movies.iloc[start_idx:end_idx].iterrows():
        with st.expander(f"{row['title']}"):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.write(f"**Genres:** {row.get('genres', 'N/A')}")
                if 'year' in row and pd.notna(row['year']):
                    st.write(f"**Année:** {int(row['year'])}")
                st.write(f"**ID:** {row['movieId']}")
            
            with col2:
                if st.button(f"Films similaires", key=f"similar_{row['movieId']}"):
                    if 'CB' in system.models:
                        similar = system.models['CB'].get_similar_movies(row['movieId'], n_similar=5)
                        st.write("**Films similaires:**")
                        for sim_movie in similar:
                            st.write(f"• {sim_movie['title']} ({sim_movie['similarity']:.2f})")


# ============================================================================
# PAGE: RECOMMANDATIONS
# ============================================================================

def page_recommendations(system):
    """Page de recommandations"""
    st.title("Recommandations Personnalisées")
    
    # Sélection utilisateur
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        user_id = st.number_input(
            "ID Utilisateur",
            min_value=1,
            max_value=int(system.user_item_matrix.index.max()),
            value=1
        )
    
    with col2:
        model_choice = st.selectbox(
            "Modèle",
            list(system.models.keys()),
            index=list(system.models.keys()).index('Hybrid') if 'Hybrid' in system.models else 0
        )
    
    with col3:
        n_recs = st.slider("Nombre", 5, 20, 10)
    
    if st.button("Générer les recommandations", type="primary", use_container_width=True):
        with st.spinner("Génération en cours..."):
            try:
                # Vérifier si l'utilisateur existe
                if user_id not in system.user_item_matrix.index:
                    st.error(f"Utilisateur {user_id} non trouvé!")
                    return
                
                # Générer recommandations
                model = system.models[model_choice]
                
                if model_choice == 'CB':
                    user_ratings = system.user_item_matrix.loc[user_id]
                    recs = model.recommend_for_user(user_ratings, n_recs)
                elif hasattr(model, 'recommend'):
                    if 'user_item_matrix' in str(model.recommend.__code__.co_varnames):
                        recs = model.recommend(user_id, system.user_item_matrix, n_recs)
                    else:
                        recs = model.recommend(user_id, n_recs)
                else:
                    st.error("Modèle ne supporte pas les recommandations")
                    return
                
                # Afficher l'historique de l'utilisateur
                st.subheader("Historique de l'utilisateur")
                user_ratings = system.user_item_matrix.loc[user_id]
                rated = user_ratings[user_ratings > 0].sort_values(ascending=False)
                
                cols = st.columns(5)
                for idx, (movie_id, rating) in enumerate(list(rated.items())[:5]):
                    movie = system.movies[system.movies['movieId'] == movie_id]
                    if not movie.empty:
                        with cols[idx]:
                            st.markdown(f"""
                            <div class="movie-card">
                                <strong>{movie.iloc[0]['title'][:30]}...</strong><br>
                                {'⭐' * int(rating)}
                            </div>
                            """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Afficher recommandations
                st.subheader(f"Top {len(recs)} Recommandations ({model_choice})")
                
                for idx, (movie_id, score) in enumerate(recs, 1):
                    movie = system.movies[system.movies['movieId'] == movie_id]
                    if not movie.empty:
                        movie_info = movie.iloc[0]
                        
                        col1, col2, col3 = st.columns([1, 6, 2])
                        
                        with col1:
                            st.markdown(f"### {idx}")
                        
                        with col2:
                            st.markdown(f"**{movie_info['title']}**")
                            st.caption(f"{movie_info.get('genres', 'N/A')}")
                        
                        with col3:
                            st.metric("Score", f"{score:.3f}")
                
            except Exception as e:
                st.error(f"Erreur: {str(e)}")
    
    st.markdown("---")
    
    # Comparaison de modèles
    if st.checkbox("Comparer tous les modèles"):
        st.subheader("Comparaison des Modèles")
        
        with st.spinner("Comparaison en cours..."):
            comparison = {}
            
            for model_name, model in system.models.items():
                try:
                    if model_name == 'CB':
                        user_ratings = system.user_item_matrix.loc[user_id]
                        recs = model.recommend_for_user(user_ratings, 5)
                    else:
                        recs = model.recommend(user_id, system.user_item_matrix, 5)
                    
                    comparison[model_name] = recs
                except:
                    comparison[model_name] = []
            
            # Afficher sous forme de tableau
            cols = st.columns(len(comparison))
            
            for idx, (model_name, recs) in enumerate(comparison.items()):
                with cols[idx]:
                    st.markdown(f"**{model_name}**")
                    for rank, (mid, score) in enumerate(recs, 1):
                        movie = system.movies[system.movies['movieId'] == mid]
                        if not movie.empty:
                            title = movie.iloc[0]['title']
                            st.write(f"{rank}. {title[:25]}...")


# ============================================================================
# PAGE: PROFIL UTILISATEUR
# ============================================================================

def page_user_profile(system):
    """Page profil utilisateur"""
    st.title("Profil Utilisateur")
    
    user_id = st.number_input(
        "ID Utilisateur",
        min_value=1,
        max_value=int(system.user_item_matrix.index.max()),
        value=1
    )
    
    if user_id not in system.user_item_matrix.index:
        st.error(f"Utilisateur {user_id} non trouvé!")
        return
    
    user_ratings = system.user_item_matrix.loc[user_id]
    rated = user_ratings[user_ratings > 0]
    
    # Métriques
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("ilms notés", len(rated))
    with col2:
        st.metric("Note moyenne", f"{rated.mean():.2f}")
    with col3:
        st.metric("Note max", f"{rated.max():.1f}")
    with col4:
        st.metric("Note min", f"{rated.min():.1f}")
    
    st.markdown("---")
    
    # Genres préférés
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Genres Préférés")
        
        genre_scores = {}
        for movie_id, rating in rated.items():
            movie = system.movies[system.movies['movieId'] == movie_id]
            if not movie.empty:
                genres_str = movie.iloc[0].get('genres', '')
                for genre in str(genres_str).split():
                    if genre:
                        if genre not in genre_scores:
                            genre_scores[genre] = []
                        genre_scores[genre].append(rating)
        
        genre_avg = {g: np.mean(ratings) for g, ratings in genre_scores.items()}
        genre_df = pd.DataFrame([
            {'Genre': g, 'Note moyenne': score, 'Nombre': len(genre_scores[g])}
            for g, score in sorted(genre_avg.items(), key=lambda x: x[1], reverse=True)[:10]
        ])
        
        fig = px.bar(genre_df, x='Note moyenne', y='Genre', orientation='h', color='Note moyenne')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Distribution des Notes")
        
        rating_counts = rated.value_counts().sort_index()
        fig = px.bar(x=rating_counts.index, y=rating_counts.values, labels={'x': 'Note', 'y': 'Nombre'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Top films
    st.subheader("Top 10 Films")
    
    top_rated = rated.nlargest(10)
    
    for rank, (movie_id, rating) in enumerate(top_rated.items(), 1):
        movie = system.movies[system.movies['movieId'] == movie_id]
        if not movie.empty:
            movie_info = movie.iloc[0]
            
            col1, col2, col3 = st.columns([1, 7, 2])
            
            with col1:
                st.markdown(f"**{rank}**")
            with col2:
                st.write(f"**{movie_info['title']}**")
                st.caption(movie_info.get('genres', 'N/A'))
            with col3:
                st.metric("Note", f"{rating:.1f}/5.0")


# ============================================================================
# PAGE: ÉVALUATION
# ============================================================================

def page_evaluation(system):
    """Page d'évaluation des modèles"""
    st.title("Évaluation des Modèles")
    
    st.markdown("""
    Cette page permet d'évaluer les performances de tous les modèles entraînés
    sur l'ensemble de test.
    """)
    
    if st.button("Lancer l'évaluation", type="primary"):
        with st.spinner("Évaluation en cours... (peut prendre quelques minutes)"):
            # Évaluer
            system.evaluate_all_fast(k=10)
            
            # Afficher résultats
            if system.performance:
                st.success("Évaluation terminée!")
                
                # Créer DataFrame
                perf_df = pd.DataFrame(system.performance).T
                
                st.subheader("Résultats")
                
                # Rating-based models
                if 'RMSE' in perf_df.columns:
                    st.markdown("### Modèles de Prédiction (Rating-based)")
                    
                    rating_models = perf_df.dropna(subset=['RMSE']).sort_values('RMSE')
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.dataframe(rating_models[['RMSE', 'MAE', 'Coverage']], use_container_width=True)
                    
                    with col2:
                        fig = px.bar(
                            rating_models.reset_index(),
                            x='index',
                            y='RMSE',
                            color='RMSE',
                            labels={'index': 'Modèle', 'RMSE': 'RMSE'}
                        )
                        st.plotly_chart(fig, use_container_width=True)
                
                # Ranking-based models
                if 'NDCG@K' in perf_df.columns:
                    st.markdown("### Modèles de Recommandation (Ranking-based)")
                    
                    ranking_models = perf_df.dropna(subset=['NDCG@K']).sort_values('NDCG@K', ascending=False)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.dataframe(ranking_models[['Precision@K', 'Recall@K', 'NDCG@K']], use_container_width=True)
                    
                    with col2:
                        fig = px.bar(
                            ranking_models.reset_index(),
                            x='index',
                            y='NDCG@K',
                            color='NDCG@K',
                            labels={'index': 'Modèle', 'NDCG@K': 'NDCG@10'}
                        )
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Aucun résultat d'évaluation disponible")


# ============================================================================
# PAGE: PARAMÈTRES
# ============================================================================

def page_settings(system):
    """Page de paramètres"""
    st.title("Paramètres & Configuration")
    
    st.subheader("Dataset")
    st.info(f"""
    - **Films:** {len(system.movies):,}
    - **Utilisateurs:** {system.user_item_matrix.shape[0]:,}
    - **Ratings:** {(system.user_item_matrix > 0).sum().sum():,}
    - **Train:** {len(system.train_data):,}
    - **Test:** {len(system.test_data):,}
    """)
    
    st.markdown("---")
    
    st.subheader("Modèles")
    
    for model_name, model in system.models.items():
        with st.expander(f"{model_name} - {model.__class__.__name__}"):
            st.write(f"Type: {type(model).__name__}")
            st.write(f"Module: {type(model).__module__}")
            
            # Afficher les paramètres si disponibles
            if hasattr(model, '__dict__'):
                params = {k: v for k, v in model.__dict__.items() 
                         if not k.startswith('_') and not callable(v)}
                if params:
                    st.json(params, expanded=False)
    
    st.markdown("---")
    
    st.subheader("Export")
    
    if st.button("Télécharger les résultats d'évaluation"):
        if system.performance:
            perf_df = pd.DataFrame(system.performance).T
            csv = perf_df.to_csv()
            st.download_button(
                "Télécharger CSV",
                csv,
                "evaluation_results.csv",
                "text/csv"
            )
        else:
            st.warning("Aucun résultat d'évaluation disponible. Lancez d'abord l'évaluation.")


def main():
    """Application principale"""
    
    # Charger le système
    try:
        system = load_system()
    except Exception as e:
        st.error(f"❌Erreur lors du chargement: {str(e)}")
        st.stop()
    
    # Sidebar et navigation
    page = render_sidebar(system)
    
    # Router
    if page == "Accueil":
        page_home(system)
    elif page == "Explorer":
        page_explore(system)
    elif page == "Recommandations":
        page_recommendations(system)
    elif page == "Profil Utilisateur":
        page_user_profile(system)
    elif page == "Évaluation":
        page_evaluation(system)
    elif page == "Paramètres":
        page_settings(system)


if __name__ == "__main__":
    main()
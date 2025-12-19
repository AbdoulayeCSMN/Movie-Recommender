import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 1. MATRIX FACTORIZATION AVANCÉE
# ============================================================================

class MatrixFactorizationSVD:
    """SVD avec optimisation par descente de gradient stochastique"""
    
    def __init__(self, n_factors=100, n_epochs=20, lr=0.005, reg=0.02):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr  # Learning rate
        self.reg = reg  # Régularisation
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
        
    def fit(self, user_item_matrix):
        """Entraîne le modèle avec SGD"""
        n_users, n_items = user_item_matrix.shape
        
        # Initialisation aléatoire
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        self.global_mean = user_item_matrix[user_item_matrix > 0].mean()
        
        # Convertir en format sparse pour efficacité
        ratings = []
        for i in range(n_users):
            for j in range(n_items):
                if user_item_matrix.iloc[i, j] > 0:
                    ratings.append((i, j, user_item_matrix.iloc[i, j]))
        print(ratings[:3])
        
        # SGD
        for epoch in range(self.n_epochs):
            np.random.shuffle(ratings)
            epoch_loss = 0
            
            for user_id, item_id, rating in ratings:
                print(rating, item_id, user_id)
                # Prédiction
                pred = self.global_mean + \
                       self.user_bias[user_id] + \
                       self.item_bias[item_id] + \
                       np.dot(self.user_factors[user_id], self.item_factors[item_id])
                
                # Erreur
                error = rating - pred
                epoch_loss += error ** 2
                
                # Mise à jour des gradients
                self.user_bias[user_id] += self.lr * (error - self.reg * self.user_bias[user_id])
                self.item_bias[item_id] += self.lr * (error - self.reg * self.item_bias[item_id])
                
                # Mise à jour des facteurs latents
                user_factors_old = self.user_factors[user_id].copy()
                self.user_factors[user_id] += self.lr * (
                    error * self.item_factors[item_id] - 
                    self.reg * self.user_factors[user_id]
                )
                self.item_factors[item_id] += self.lr * (
                    error * user_factors_old - 
                    self.reg * self.item_factors[item_id]
                )
            
            if (epoch + 1) % 5 == 0:
                rmse = np.sqrt(epoch_loss / len(ratings))
                print(f"   Epoch {epoch+1}/{self.n_epochs} - RMSE: {rmse:.4f}")
    
    def predict(self, user_id, item_id):
        """Prédit le rating"""
        if user_id >= len(self.user_factors) or item_id >= len(self.item_factors):
            return self.global_mean
        
        pred = self.global_mean + \
               self.user_bias[user_id] + \
               self.item_bias[item_id] + \
               np.dot(self.user_factors[user_id], self.item_factors[item_id])
        
        return np.clip(pred, 0.5, 5.0)
    
    def recommend(self, user_id, user_item_matrix, n_recommendations=10):
        """Génère des recommandations"""
        if user_id >= len(self.user_factors):
            return []
        
        # Items déjà notés
        rated_items = user_item_matrix.iloc[user_id][user_item_matrix.iloc[user_id] > 0].index
        
        # Prédire pour tous les items non notés
        predictions = []
        for item_id in range(len(self.item_factors)):
            if item_id not in rated_items:
                pred = self.predict(user_id, item_id)
                predictions.append((user_item_matrix.columns[item_id], pred))
        
        # Trier et retourner top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


# ============================================================================
# 2. SVD++ (SVD avec informations implicites)
# ============================================================================

class SVDPlusPlus:
    """SVD++ - Intègre les feedbacks implicites"""
    
    def __init__(self, n_factors=100, n_epochs=20, lr=0.005, reg=0.02):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.user_factors = None
        self.item_factors = None
        self.implicit_factors = None  # Nouveau: facteurs implicites
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
    
    def fit(self, user_item_matrix):
        """Entraîne SVD++"""
        n_users, n_items = user_item_matrix.shape
        
        # Initialisation
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (n_items, self.n_factors))
        self.implicit_factors = np.random.normal(0, 0.1, (n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        self.global_mean = user_item_matrix[user_item_matrix > 0].mean()
        
        # Items notés par chaque utilisateur (feedback implicite)
        user_items = {}
        for user_id in range(n_users):
            user_items[user_id] = np.where(user_item_matrix.iloc[user_id] > 0)[0]
        
        # Préparer les ratings
        ratings = []
        for i in range(n_users):
            for j in range(n_items):
                if user_item_matrix.iloc[i, j] > 0:
                    ratings.append((i, j, user_item_matrix.iloc[i, j]))
        
        # SGD avec feedback implicite
        for epoch in range(self.n_epochs):
            np.random.shuffle(ratings)
            epoch_loss = 0
            
            for user_id, item_id, rating in ratings:
                # Calculer la somme des facteurs implicites
                implicit_sum = np.zeros(self.n_factors)
                user_rated_items = user_items[user_id]
                if len(user_rated_items) > 0:
                    implicit_sum = np.sum(self.implicit_factors[user_rated_items], axis=0)
                    implicit_sum /= np.sqrt(len(user_rated_items))
                
                # Prédiction avec feedback implicite
                pred = self.global_mean + \
                       self.user_bias[user_id] + \
                       self.item_bias[item_id] + \
                       np.dot(self.user_factors[user_id] + implicit_sum, 
                              self.item_factors[item_id])
                
                error = rating - pred
                epoch_loss += error ** 2
                
                # Mise à jour
                self.user_bias[user_id] += self.lr * (error - self.reg * self.user_bias[user_id])
                self.item_bias[item_id] += self.lr * (error - self.reg * self.item_bias[item_id])
                
                user_factors_old = self.user_factors[user_id].copy()
                self.user_factors[user_id] += self.lr * (
                    error * self.item_factors[item_id] - 
                    self.reg * self.user_factors[user_id]
                )
                self.item_factors[item_id] += self.lr * (
                    error * (user_factors_old + implicit_sum) - 
                    self.reg * self.item_factors[item_id]
                )
                
                # Mise à jour des facteurs implicites
                for imp_item in user_rated_items:
                    self.implicit_factors[imp_item] += self.lr * (
                        error * self.item_factors[item_id] / np.sqrt(len(user_rated_items)) -
                        self.reg * self.implicit_factors[imp_item]
                    )
            
            if (epoch + 1) % 5 == 0:
                rmse = np.sqrt(epoch_loss / len(ratings))
                print(f"   Epoch {epoch+1}/{self.n_epochs} - RMSE: {rmse:.4f}")


# ============================================================================
# 3. NEURAL COLLABORATIVE FILTERING (NCF)
# ============================================================================

class NeuralCollaborativeFiltering:
    """Deep Learning pour les recommandations"""
    
    def __init__(self, n_users, n_items, embedding_dim=50, hidden_layers=[128, 64, 32]):
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden_layers
        
        # Simpler implementation using matrix operations
        self.user_embeddings = np.random.normal(0, 0.1, (n_users, embedding_dim))
        self.item_embeddings = np.random.normal(0, 0.1, (n_items, embedding_dim))
        
        # MLP layers (weights)
        self.mlp_weights = []
        input_dim = embedding_dim * 2
        for hidden_dim in hidden_layers:
            self.mlp_weights.append({
                'W': np.random.normal(0, 0.1, (input_dim, hidden_dim)),
                'b': np.zeros(hidden_dim)
            })
            input_dim = hidden_dim
        
        # Output layer
        self.output_weight = np.random.normal(0, 0.1, (hidden_layers[-1], 1))
        self.output_bias = 0.0
    
    def forward(self, user_id, item_id):
        """Forward pass"""
        # Embeddings
        user_emb = self.user_embeddings[user_id]
        item_emb = self.item_embeddings[item_id]
        
        # Concatenate
        x = np.concatenate([user_emb, item_emb])
        
        # MLP layers avec ReLU
        for layer in self.mlp_weights:
            x = np.dot(x, layer['W']) + layer['b']
            x = np.maximum(0, x)  # ReLU
        
        # Output
        output = np.dot(x, self.output_weight) + self.output_bias
        return output[0]
    
    def fit(self, user_item_matrix, n_epochs=10, lr=0.001):
        """Entraîne le modèle NCF"""
        print("Entraînement Neural Collaborative Filtering...")
        
        ratings = []
        for i in range(user_item_matrix.shape[0]):
            for j in range(user_item_matrix.shape[1]):
                if user_item_matrix.iloc[i, j] > 0:
                    ratings.append((i, j, user_item_matrix.iloc[i, j]))
        
        for epoch in range(n_epochs):
            np.random.shuffle(ratings)
            epoch_loss = 0
            
            for user_id, item_id, rating in ratings:
                # Forward pass
                pred = self.forward(user_id, item_id)
                error = rating - pred
                epoch_loss += error ** 2
                
                # Backward pass (simplified gradient descent)
                # Note: This is a simplified version. Full backprop would be more complex
                self.user_embeddings[user_id] += lr * error * 0.01
                self.item_embeddings[item_id] += lr * error * 0.01
            
            if (epoch + 1) % 2 == 0:
                rmse = np.sqrt(epoch_loss / len(ratings))
                print(f"   Epoch {epoch+1}/{n_epochs} - RMSE: {rmse:.4f}")
    
    def predict(self, user_id, item_id):
        """Prédit le rating"""
        if user_id >= self.n_users or item_id >= self.n_items:
            return 3.0
        return np.clip(self.forward(user_id, item_id), 0.5, 5.0)


# ============================================================================
# 4. FACTORIZATION MACHINES
# ============================================================================

class FactorizationMachines:
    """Factorization Machines - Gère les interactions de features"""
    
    def __init__(self, n_factors=10, n_epochs=20, lr=0.01):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.w0 = 0  # Biais global
        self.w = None  # Poids linéaires
        self.V = None  # Matrice de factorisation
    
    def fit(self, X, y):
        """
        X: Features (user_id, item_id, context_features)
        y: Ratings
        """
        n_samples, n_features = X.shape
        
        # Initialisation
        self.w = np.zeros(n_features)
        self.V = np.random.normal(0, 0.1, (n_features, self.n_factors))
        self.w0 = np.mean(y)
        
        for epoch in range(self.n_epochs):
            epoch_loss = 0
            
            for i in range(n_samples):
                x = X[i]
                target = y[i]
                
                # Prédiction
                pred = self.w0 + np.dot(x, self.w)
                
                # Interactions
                for f in range(self.n_factors):
                    sum_vx = np.dot(x, self.V[:, f])
                    sum_vx2 = np.dot(x**2, self.V[:, f]**2)
                    pred += 0.5 * (sum_vx**2 - sum_vx2)
                
                error = target - pred
                epoch_loss += error ** 2
                
                # Gradient descent
                self.w0 += self.lr * error
                self.w += self.lr * error * x
                
                for f in range(self.n_factors):
                    for j in range(n_features):
                        if x[j] != 0:
                            sum_vx = np.dot(x, self.V[:, f])
                            self.V[j, f] += self.lr * error * (x[j] * sum_vx - self.V[j, f] * x[j]**2)
            
            if (epoch + 1) % 5 == 0:
                rmse = np.sqrt(epoch_loss / n_samples)
                print(f"   Epoch {epoch+1}/{self.n_epochs} - RMSE: {rmse:.4f}")


# ============================================================================
# 5. CONTEXT-AWARE RECOMMENDER
# ============================================================================

class ContextAwareRecommender:
    """Recommandations sensibles au contexte (temps, lieu, humeur)"""
    
    def __init__(self, base_model):
        self.base_model = base_model
        self.context_weights = {}
    
    def add_context(self, context_type, context_value, weight=1.0):
        """Ajoute un facteur contextuel"""
        if context_type not in self.context_weights:
            self.context_weights[context_type] = {}
        self.context_weights[context_type][context_value] = weight
    
    def recommend_with_context(self, user_id, context, n_recommendations=10):
        """Recommande en tenant compte du contexte"""
        # Obtenir les recommandations de base
        base_recs = self.base_model.recommend(user_id, n_recommendations * 3)
        
        # Ajuster les scores avec le contexte
        adjusted_recs = []
        for movie_id, score in base_recs:
            context_boost = 1.0
            
            # Appliquer les poids contextuels
            for ctx_type, ctx_value in context.items():
                if ctx_type in self.context_weights:
                    if ctx_value in self.context_weights[ctx_type]:
                        context_boost *= self.context_weights[ctx_type][ctx_value]
            
            adjusted_score = score * context_boost
            adjusted_recs.append((movie_id, adjusted_score))
        
        # Re-trier et retourner top N
        adjusted_recs.sort(key=lambda x: x[1], reverse=True)
        return adjusted_recs[:n_recommendations]


# ============================================================================
# 6. ENSEMBLE RECOMMENDER
# ============================================================================

class EnsembleRecommender:
    """Combine plusieurs modèles pour de meilleures performances"""
    
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights if weights else [1.0 / len(models)] * len(models)
    
    def fit(self, user_item_matrix, movies_df=None):
        """Entraîne tous les modèles"""
        print("\n" + "="*60)
        print("ENTRAÎNEMENT DE L'ENSEMBLE DE MODÈLES")
        print("="*60)
        
        for i, model in enumerate(self.models):
            print(f"\n{i+1}. Entraînement de {model.__class__.__name__}...")
            if hasattr(model, 'fit'):
                if 'movies_df' in model.fit.__code__.co_varnames and movies_df is not None:
                    model.fit(user_item_matrix, movies_df)
                else:
                    model.fit(user_item_matrix)
    
    def predict(self, user_id, item_id):
        """Prédiction d'ensemble"""
        predictions = []
        for i, model in enumerate(self.models):
            if hasattr(model, 'predict'):
                pred = model.predict(user_id, item_id)
                predictions.append(pred * self.weights[i])
        
        return sum(predictions) if predictions else 3.0
    
    def recommend(self, user_item_matrix, user_id, n_recommendations=10):
        """Recommandations d'ensemble"""
        # Collecter les recommandations de tous les modèles
        all_recommendations = {}
        
        for i, model in enumerate(self.models):
            if hasattr(model, 'recommend'):
                recs = model.recommend(user_id, user_item_matrix, n_recommendations * 2)
                
                for movie_id, score in recs:
                    if movie_id not in all_recommendations:
                        all_recommendations[movie_id] = 0
                    all_recommendations[movie_id] += score * self.weights[i]
        
        # Trier par score combiné
        sorted_recs = sorted(
            all_recommendations.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return sorted_recs[:n_recommendations]


# ============================================================================
# 7. DIVERSITY & SERENDIPITY ENHANCER
# ============================================================================

class DiversityEnhancer:
    """Améliore la diversité et la sérendipité des recommandations"""
    
    def __init__(self, base_model, diversity_weight=0.3):
        self.base_model = base_model
        self.diversity_weight = diversity_weight
    
    def calculate_diversity(self, movie_ids, movies_df):
        """Calcule la diversité d'une liste de films"""
        if len(movie_ids) < 2:
            return 0.0
        
        genres_sets = []
        for movie_id in movie_ids:
            movie = movies_df[movies_df['movieId'] == movie_id]
            if len(movie) > 0 and 'genres_list' in movie.columns:
                genres = movie.iloc[0]['genres_list']
                if isinstance(genres, list):
                    genres_sets.append(set(genres))
        
        # Calculer la dissimilarité moyenne
        diversity = 0
        count = 0
        for i in range(len(genres_sets)):
            for j in range(i + 1, len(genres_sets)):
                # Jaccard distance
                intersection = len(genres_sets[i] & genres_sets[j])
                union = len(genres_sets[i] | genres_sets[j])
                if union > 0:
                    diversity += 1 - (intersection / union)
                    count += 1
        
        return diversity / count if count > 0 else 0.0
    
    def recommend_with_diversity(self, user_id, movies_df, user_item_matrix, 
                                  n_recommendations=10):
        """Recommande en maximisant la diversité"""
        # Obtenir plus de candidats
        candidates = self.base_model.recommend(
            user_id, 
            user_item_matrix, 
            n_recommendations * 5
        )
        
        # Sélection gloutonne pour maximiser diversité
        selected = []
        selected_ids = []
        
        for movie_id, score in candidates:
            if len(selected) >= n_recommendations:
                break
            
            # Score de diversité
            temp_ids = selected_ids + [movie_id]
            diversity_score = self.calculate_diversity(temp_ids, movies_df)
            
            # Score combiné
            combined_score = (1 - self.diversity_weight) * score + \
                           self.diversity_weight * diversity_score * 5
            
            selected.append((movie_id, combined_score))
            selected_ids.append(movie_id)
        
        return selected


# ============================================================================
# FONCTION PRINCIPALE DE DÉMONSTRATION
# ============================================================================

def demonstrate_advanced_system():
    """Démontre le système avancé"""
    print("="*60)
    print("SYSTÈME DE RECOMMANDATION AVANCÉ")
    print("="*60)
    
    print("\nTechniques implémentées:")
    print("   1. Matrix Factorization (SVD avec SGD)")
    print("   2. SVD++ (avec feedbacks implicites)")
    print("   3. Neural Collaborative Filtering (Deep Learning)")
    print("   4. Factorization Machines")
    print("   5. Context-Aware Recommendations")
    print("   6. Ensemble Methods")
    print("   7. Diversity & Serendipity Enhancement")
    
    print("\nLe système est prêt à être intégré!")
    print("   Voir advanced_main.py pour l'utilisation complète")


if __name__ == "__main__":
    demonstrate_advanced_system()
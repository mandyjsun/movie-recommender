import ast
import datetime
import json
import logging
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import (
    csr_matrix,
    hstack,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Constants ──────────────────────────────────────────────────────────────────

RANDOM_STATE: int = 42

MOVIES_PATH: str = "data/processed/movies_metadata_cleaned.csv"
RATINGS_PATH: str = "data/processed/ratings_cleaned.csv"

TFIDF_VECTORIZER_PATH: str = "data/models/tfidf_vectorizer.pkl"
TFIDF_MATRIX_PATH: str = "data/models/tfidf_matrix.pkl"
MOVIE_INDEX_PATH: str = "data/models/cb_movie_index.pkl"
METRICS_PATH: str = "output/cb_metrics.json"

TOP_CAST_COUNT: int = 5
RATING_THRESHOLD: float = 3.5
DEFAULT_TOP_N: int = 10
N_NEGATIVE_SAMPLES: int = 999

# Tweak 6: per-feature weights for the multi-vectorizer approach
FEATURE_WEIGHTS: dict[str, float] = {
    "genres": 1.5,
    "director": 2.0,
    "cast": 1.5,
    "keywords": 1.5,
    "overview": 1.0,
    "decade": 0.5,
}

# Tweak 4: min_df=1 so unique director/cast tokens survive
TFIDF_MIN_DF: int = 1

# Per-feature vectorizer settings (tweaks 2, 3)
FEATURE_CONFIG: dict[str, dict] = {
    "genres": {"max_features": 100, "max_df": 0.8, "ngram_range": (1, 1)},
    "director": {"max_features": 5000, "max_df": 0.5, "ngram_range": (1, 1)},
    "cast": {"max_features": 5000, "max_df": 0.5, "ngram_range": (1, 1)},
    "keywords": {"max_features": 5000, "max_df": 0.7, "ngram_range": (1, 1)},
    "overview": {
        "max_features": 5000, "max_df": 0.7, "ngram_range": (1, 2), "stop_words": "english",
    },
    "decade": {"max_features": 50, "max_df": 0.9, "ngram_range": (1, 1)},
}


# ── Private Functions ──────────────────────────────────────────────────────────


def _setup_logging() -> logging.Logger:
    """Configure logging to file and console using CLAUDE.md format."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"content_based_{timestamp}.log"

    logger = logging.getLogger("content_based")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s"
        )
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def _parse_list_column(
    value: str,
) -> list[str]:
    """Parse a string-repr Python list into an actual list of strings."""
    if pd.isna(value) or not isinstance(value, str) or value.strip() == "":
        return []
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        return []
    except (ValueError, SyntaxError):
        return []


def _compute_decade(
    year: int | float,
) -> str:
    """Convert a year to a decade bucket string like 'decade_2000s'."""
    if pd.isna(year) or year <= 0:
        return ""
    decade = int(year) // 10 * 10
    return f"decade_{decade}s"


def _build_genre_text(
    row: pd.Series,
) -> str:
    """Extract genre tokens from a movie row."""
    genres = _parse_list_column(row.get("genres", ""))
    return " ".join(g.lower().replace(" ", "_") for g in genres)


def _build_director_text(
    row: pd.Series,
) -> str:
    """Extract director tokens from a movie row."""
    directors = _parse_list_column(row.get("director", ""))
    return " ".join(d.lower().replace(" ", "_") for d in directors)


def _build_cast_text(
    row: pd.Series,
) -> str:
    """Extract top-N cast tokens from a movie row."""
    cast = _parse_list_column(row.get("cast", ""))
    return " ".join(a.lower().replace(" ", "_") for a in cast[:TOP_CAST_COUNT])


def _build_keyword_text(
    row: pd.Series,
) -> str:
    """Extract keyword tokens from a movie row."""
    keywords = _parse_list_column(row.get("keywords", ""))
    return " ".join(kw.lower().replace(" ", "_").replace(",", "") for kw in keywords)


def _build_overview_text(
    row: pd.Series,
) -> str:
    """Extract overview text from a movie row."""
    overview = row.get("overview", "")
    if pd.notna(overview) and isinstance(overview, str):
        return overview.lower()
    return ""


def _build_decade_text(
    row: pd.Series,
) -> str:
    """Extract decade bucket token from a movie row."""
    return _compute_decade(row.get("year", 0))


def _validate_movie_id(
    movie_id: int,
    movie_id_to_idx: dict[int, int],
) -> int:
    """Validate and return the matrix index for a movie ID."""
    if movie_id not in movie_id_to_idx:
        raise ValueError(f"Movie ID {movie_id} not found in index.")
    return movie_id_to_idx[movie_id]


def _build_genre_matrix(
    tfidf_matrix: csr_matrix,
    feature_names: np.ndarray,
) -> csr_matrix:
    """Extract genre-only columns from the TF-IDF matrix."""
    genre_indices = [
        i for i, name in enumerate(feature_names)
        if str(name).startswith("genres:")
    ]
    return tfidf_matrix[:, genre_indices]


def _compute_diversity(
    rec_pairs: list[tuple[int, int]],
    genre_matrix: csr_matrix,
    sample_size: int = 1000,
) -> float:
    """Compute average intra-list diversity (1 - genre cosine similarity) across rec lists."""
    if len(rec_pairs) < 2:
        return 0.0

    random.seed(RANDOM_STATE)
    user_recs: dict[int, list[int]] = {}
    for uid, idx in rec_pairs:
        user_recs.setdefault(uid, []).append(idx)

    diversities: list[float] = []
    users = list(user_recs.keys())
    if len(users) > sample_size:
        users = random.sample(users, sample_size)

    for uid in users:
        indices = user_recs[uid]
        if len(indices) < 2:
            continue
        rec_matrix = genre_matrix[indices]
        sim = cosine_similarity(rec_matrix)
        n = len(indices)
        upper_sum = (sim.sum() - np.trace(sim)) / 2
        n_pairs = n * (n - 1) / 2
        avg_sim = upper_sum / n_pairs if n_pairs > 0 else 0.0
        diversities.append(1.0 - avg_sim)

    return float(np.mean(diversities)) if diversities else 0.0


def _compute_ndcg_cb(
    recommended: list[int],
    relevant: set[int],
) -> float:
    """Compute NDCG@K for a single user's recommendation list."""
    dcg = 0.0
    for i, mid in enumerate(recommended):
        if mid in relevant:
            dcg += 1.0 / np.log2(i + 2)

    ideal_hits = min(len(relevant), len(recommended))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))

    return dcg / idcg if idcg > 0 else 0.0


# ── Public Functions ───────────────────────────────────────────────────────────


def load_movies(
    path: str = MOVIES_PATH,
) -> pd.DataFrame:
    """Load movies metadata CSV from disk."""
    df = pd.read_csv(path)
    return df


def build_feature_matrix(
    movies: pd.DataFrame,
    feature_weights: dict[str, float] = FEATURE_WEIGHTS,
    feature_config: dict[str, dict] = FEATURE_CONFIG,
    min_df: int = TFIDF_MIN_DF,
) -> tuple[csr_matrix, np.ndarray, dict[str, TfidfVectorizer], dict[int, int], dict[int, int]]:
    """Build weighted multi-vectorizer TF-IDF feature matrix from movie metadata.

    Each feature type (genres, director, cast, keywords, overview, decade) is
    vectorized separately with its own TfidfVectorizer, scaled by its weight,
    then horizontally stacked into a single sparse matrix.

    Returns:
        tuple of (tfidf_matrix, feature_names, vectorizers, movie_id_to_idx, idx_to_movie_id)
    """
    text_builders: dict[str, callable] = {
        "genres": _build_genre_text,
        "director": _build_director_text,
        "cast": _build_cast_text,
        "keywords": _build_keyword_text,
        "overview": _build_overview_text,
        "decade": _build_decade_text,
    }

    vectorizers: dict[str, TfidfVectorizer] = {}
    matrices: list[csr_matrix] = []
    all_feature_names: list[str] = []

    for name in feature_weights:
        texts = movies.apply(text_builders[name], axis=1)
        config = feature_config.get(name, {})

        vec = TfidfVectorizer(
            min_df=min_df,
            sublinear_tf=True,  # Tweak 5: log(1+tf) instead of raw tf
            **config,
        )

        # Guard against empty vocabulary (all texts empty)
        if texts.str.strip().eq("").all():
            continue

        mat = vec.fit_transform(texts)
        weight = feature_weights[name]
        mat = mat * weight

        vectorizers[name] = vec
        matrices.append(mat)

        for feat_name in vec.get_feature_names_out():
            all_feature_names.append(f"{name}:{feat_name}")

    combined_matrix = hstack(matrices, format="csr")
    feature_names = np.array(all_feature_names)

    movie_ids = movies["movieId"].tolist()
    movie_id_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
    idx_to_movie_id = {idx: mid for idx, mid in enumerate(movie_ids)}

    return combined_matrix, feature_names, vectorizers, movie_id_to_idx, idx_to_movie_id


def compute_similar_movies(
    movie_idx: int,
    tfidf_matrix: csr_matrix,
    top_n: int = DEFAULT_TOP_N,
) -> list[tuple[int, float]]:
    """Compute cosine similarity for one movie against all others.

    Returns:
        list of (matrix_index, similarity_score) tuples, descending by score.
    """
    movie_vector = tfidf_matrix[movie_idx]
    similarities = cosine_similarity(movie_vector, tfidf_matrix).flatten()
    # Exclude self (index movie_idx)
    similarities[movie_idx] = -1.0
    top_indices = np.argsort(similarities)[::-1][:top_n]
    return [(int(idx), float(similarities[idx])) for idx in top_indices]


def recommend_similar_to_movie(
    movie_id: int,
    tfidf_matrix: csr_matrix,
    movie_id_to_idx: dict[int, int],
    idx_to_movie_id: dict[int, int],
    movies: pd.DataFrame,
    top_n: int = DEFAULT_TOP_N,
) -> pd.DataFrame:
    """Recommend movies similar to a given seed movie ('more like this').

    Returns:
        DataFrame with columns: movieId, title, year, genres, similarity_score
    """
    seed_idx = _validate_movie_id(movie_id, movie_id_to_idx)
    similar = compute_similar_movies(seed_idx, tfidf_matrix, top_n)

    results = []
    for idx, score in similar:
        mid = idx_to_movie_id[idx]
        movie_row = movies[movies["movieId"] == mid].iloc[0]
        results.append({
            "movieId": mid,
            "title": movie_row["title"],
            "year": movie_row.get("year", None),
            "genres": movie_row.get("genres", ""),
            "similarity_score": round(score, 4),
        })

    return pd.DataFrame(results)


def recommend_for_user(
    user_id: int,
    ratings_df: pd.DataFrame,
    tfidf_matrix: csr_matrix,
    movie_id_to_idx: dict[int, int],
    idx_to_movie_id: dict[int, int],
    movies: pd.DataFrame,
    rating_threshold: float = RATING_THRESHOLD,
    top_n: int = DEFAULT_TOP_N,
) -> pd.DataFrame:
    """Recommend movies for a user based on content similarity to their liked movies.

    Aggregates cosine similarity weighted by user's ratings for movies
    rated >= rating_threshold.

    Returns:
        DataFrame with columns: movieId, title, year, genres, content_score
    """
    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    liked = user_ratings[user_ratings["rating"] >= rating_threshold]

    if liked.empty:
        return pd.DataFrame(columns=["movieId", "title", "year", "genres", "content_score"])

    # Filter to movies that exist in our index
    liked_items = []
    for _, row in liked.iterrows():
        mid = int(row["movieId"])
        if mid in movie_id_to_idx:
            liked_items.append((movie_id_to_idx[mid], row["rating"]))

    if not liked_items:
        return pd.DataFrame(columns=["movieId", "title", "year", "genres", "content_score"])

    # Build weighted user profile vector
    liked_indices = [item[0] for item in liked_items]
    liked_weights = np.array([item[1] for item in liked_items])
    liked_weights = liked_weights / liked_weights.sum()

    liked_vectors = tfidf_matrix[liked_indices]
    user_profile = np.asarray(liked_weights @ liked_vectors).flatten()

    # Compute similarity of user profile against all movies
    similarities = cosine_similarity(
        user_profile.reshape(1, -1),
        tfidf_matrix,
    ).flatten()

    # Exclude already-rated movies
    rated_movie_ids = set(user_ratings["movieId"].tolist())
    for mid in rated_movie_ids:
        if mid in movie_id_to_idx:
            similarities[movie_id_to_idx[mid]] = -1.0

    top_indices = np.argsort(similarities)[::-1][:top_n]

    results = []
    for idx in top_indices:
        mid = idx_to_movie_id[int(idx)]
        movie_row = movies[movies["movieId"] == mid].iloc[0]
        results.append({
            "movieId": mid,
            "title": movie_row["title"],
            "year": movie_row.get("year", None),
            "genres": movie_row.get("genres", ""),
            "content_score": round(float(similarities[idx]), 4),
        })

    return pd.DataFrame(results)


def explain_recommendation(
    seed_movie_id: int,
    rec_movie_id: int,
    tfidf_matrix: csr_matrix,
    feature_names: np.ndarray,
    movie_id_to_idx: dict[int, int],
    top_features: int = 10,
) -> dict:
    """Identify top shared TF-IDF features between two movies for explainability.

    Returns:
        dict with keys: seed_movie_id, rec_movie_id, similarity_score, shared_features
    """
    seed_idx = _validate_movie_id(seed_movie_id, movie_id_to_idx)
    rec_idx = _validate_movie_id(rec_movie_id, movie_id_to_idx)

    seed_vec = tfidf_matrix[seed_idx].toarray().flatten()
    rec_vec = tfidf_matrix[rec_idx].toarray().flatten()

    # Element-wise product highlights shared features
    shared_scores = seed_vec * rec_vec

    top_idx = np.argsort(shared_scores)[::-1][:top_features]
    shared_features = [
        {"feature": feature_names[i], "score": round(float(shared_scores[i]), 4)}
        for i in top_idx
        if shared_scores[i] > 0
    ]

    sim_score = float(cosine_similarity(
        tfidf_matrix[seed_idx],
        tfidf_matrix[rec_idx],
    )[0, 0])

    return {
        "seed_movie_id": seed_movie_id,
        "rec_movie_id": rec_movie_id,
        "similarity_score": round(sim_score, 4),
        "shared_features": shared_features,
    }


def evaluate_content_based(
    ratings_df: pd.DataFrame,
    tfidf_matrix: csr_matrix,
    movie_id_to_idx: dict[int, int],
    idx_to_movie_id: dict[int, int],
    feature_names: np.ndarray,
    sample_users: int = 500,
    top_n: int = DEFAULT_TOP_N,
    rating_threshold: float = RATING_THRESHOLD,
    n_negative_samples: int = N_NEGATIVE_SAMPLES,
    logger: logging.Logger | None = None,
) -> dict:
    """Evaluate content-based recommendations on held-out ratings.

    Splits each user's ratings 80/20, builds profile from train, evaluates
    on test items + sampled negatives.

    Returns:
        dict with precision_at_k, recall_at_k, ndcg_at_k, coverage, diversity, novelty
    """
    random.seed(RANDOM_STATE)

    all_user_ids = ratings_df["userId"].unique().tolist()
    if len(all_user_ids) > sample_users:
        eval_users = random.sample(all_user_ids, sample_users)
    else:
        eval_users = all_user_ids

    genre_matrix = _build_genre_matrix(tfidf_matrix, feature_names)

    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    all_recommended: set[int] = set()
    all_rec_pairs: list[tuple[int, int]] = []

    # Popularity for novelty: log of inverse popularity
    movie_rating_counts = ratings_df["movieId"].value_counts()

    n_movies_total = len(movie_id_to_idx)
    skipped = 0

    for i, uid in enumerate(eval_users):
        user_ratings = ratings_df[ratings_df["userId"] == uid]

        # Need at least 5 ratings to split meaningfully
        if len(user_ratings) < 5:
            skipped += 1
            continue

        # 80/20 split
        shuffled = user_ratings.sample(frac=1, random_state=RANDOM_STATE)
        split_point = max(1, int(len(shuffled) * 0.8))
        train_ratings = shuffled.iloc[:split_point]
        test_ratings = shuffled.iloc[split_point:]

        # Ground truth: movies rated >= threshold in test set
        test_relevant = set(
            test_ratings[test_ratings["rating"] >= rating_threshold]["movieId"].tolist()
        )
        if not test_relevant:
            skipped += 1
            continue

        # Build profile from train ratings only
        liked_train = train_ratings[train_ratings["rating"] >= rating_threshold]
        liked_items = []
        for _, row in liked_train.iterrows():
            mid = int(row["movieId"])
            if mid in movie_id_to_idx:
                liked_items.append((movie_id_to_idx[mid], row["rating"]))

        if not liked_items:
            skipped += 1
            continue

        liked_indices = [item[0] for item in liked_items]
        liked_weights = np.array([item[1] for item in liked_items])
        liked_weights = liked_weights / liked_weights.sum()

        liked_vectors = tfidf_matrix[liked_indices]
        user_profile = np.asarray(liked_weights @ liked_vectors).flatten()

        # Build candidate set: test items + sampled negatives
        train_movie_ids = set(train_ratings["movieId"].tolist())
        test_movie_ids = set(test_ratings["movieId"].tolist())
        all_movie_ids = list(movie_id_to_idx.keys())

        available_negatives = [
            mid for mid in all_movie_ids
            if mid not in train_movie_ids and mid not in test_movie_ids
        ]
        n_neg = min(n_negative_samples, len(available_negatives))
        sampled_negatives = random.sample(available_negatives, n_neg)

        candidate_movie_ids = [
            mid for mid in list(test_movie_ids) + sampled_negatives
            if mid in movie_id_to_idx
        ]
        candidate_indices = [movie_id_to_idx[mid] for mid in candidate_movie_ids]

        candidate_matrix = tfidf_matrix[candidate_indices]
        similarities = cosine_similarity(
            user_profile.reshape(1, -1),
            candidate_matrix,
        ).flatten()

        top_idx = np.argsort(similarities)[::-1][:top_n]
        rec_movie_ids = [candidate_movie_ids[j] for j in top_idx]

        # Precision@K, Recall@K, NDCG@K
        hits = set(rec_movie_ids) & test_relevant
        precision = len(hits) / top_n if top_n > 0 else 0.0
        recall = len(hits) / len(test_relevant) if test_relevant else 0.0
        ndcg = _compute_ndcg_cb(rec_movie_ids, test_relevant)

        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)
        all_recommended.update(rec_movie_ids)

        for j in top_idx:
            all_rec_pairs.append((uid, candidate_indices[j]))

        if logger and (i + 1) % 100 == 0:
            logger.info(f"Evaluated {i + 1}/{len(eval_users)} users")

    # Aggregate metrics
    mean_precision = float(np.mean(precisions)) if precisions else 0.0
    mean_recall = float(np.mean(recalls)) if recalls else 0.0
    mean_ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0

    # Coverage: fraction of all movies that appear in recommendations
    coverage = len(all_recommended) / n_movies_total if n_movies_total > 0 else 0.0

    # Diversity: average pairwise distance among recommended items
    diversity = _compute_diversity(all_rec_pairs, genre_matrix, sample_size=1000)

    # Novelty: average negative log popularity of recommended items
    novelty_scores: list[float] = []
    total_ratings = len(ratings_df)
    for mid in all_recommended:
        pop = movie_rating_counts.get(mid, 1) / total_ratings
        novelty_scores.append(-np.log2(pop))
    mean_novelty = float(np.mean(novelty_scores)) if novelty_scores else 0.0

    return {
        "precision_at_k": round(mean_precision, 4),
        "recall_at_k": round(mean_recall, 4),
        "ndcg_at_k": round(mean_ndcg, 4),
        "coverage": round(coverage, 4),
        "diversity": round(diversity, 4),
        "novelty": round(mean_novelty, 4),
        "k": top_n,
        "n_users_evaluated": len(precisions),
        "n_users_skipped": skipped,
    }


def save_artifacts(
    vectorizers: dict[str, TfidfVectorizer],
    tfidf_matrix: csr_matrix,
    feature_names: np.ndarray,
    movie_id_to_idx: dict[int, int],
    idx_to_movie_id: dict[int, int],
) -> None:
    """Save TF-IDF vectorizers, matrix, feature names, and index mappings to disk."""
    models_dir = Path("data/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizers, TFIDF_VECTORIZER_PATH)
    joblib.dump(tfidf_matrix, TFIDF_MATRIX_PATH)
    joblib.dump(
        {
            "movie_id_to_idx": movie_id_to_idx,
            "idx_to_movie_id": idx_to_movie_id,
            "feature_names": feature_names,
        },
        MOVIE_INDEX_PATH,
    )


def save_metrics(
    metrics: dict,
    path: str = METRICS_PATH,
) -> None:
    """Save evaluation metrics to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def main() -> None:
    """Orchestrate the full content-based filtering pipeline."""
    logger = _setup_logging()

    logger.info("=== Content-Based Filtering Pipeline ===")

    # Load data
    logger.info(f"Loading movies from {MOVIES_PATH}")
    movies = load_movies(MOVIES_PATH)
    logger.info(f"Loaded {len(movies)} movies")

    logger.info(f"Loading ratings from {RATINGS_PATH}")
    ratings = pd.read_csv(RATINGS_PATH)
    logger.info(f"Loaded {len(ratings)} ratings")

    # Build feature matrix
    logger.info("Building weighted multi-vectorizer TF-IDF feature matrix")
    tfidf_matrix, feature_names, vectorizers, movie_id_to_idx, idx_to_movie_id = (
        build_feature_matrix(movies)
    )
    logger.info(f"Combined TF-IDF matrix shape: {tfidf_matrix.shape}")
    for name, vec in vectorizers.items():
        logger.info(f"  {name}: {len(vec.vocabulary_)} features (weight={FEATURE_WEIGHTS[name]})")

    # Save artifacts
    logger.info("Saving model artifacts")
    save_artifacts(vectorizers, tfidf_matrix, feature_names, movie_id_to_idx, idx_to_movie_id)
    logger.info(
        f"Saved: {TFIDF_VECTORIZER_PATH}, {TFIDF_MATRIX_PATH}, {MOVIE_INDEX_PATH}"
    )

    # Demo: similar movies (exact title match)
    demo_titles = ["Inception", "The Dark Knight", "Finding Nemo"]
    for title in demo_titles:
        match = movies[movies["title"] == title]
        if match.empty:
            match = movies[movies["title"].str.contains(title, case=False, na=False)]
        if match.empty:
            logger.info(f"Demo: '{title}' not found in dataset")
            continue
        demo_id = int(match.iloc[0]["movieId"])
        logger.info(f"Demo: Top 5 similar to '{match.iloc[0]['title']}' (ID={demo_id})")
        recs = recommend_similar_to_movie(
            demo_id, tfidf_matrix, movie_id_to_idx, idx_to_movie_id, movies, top_n=5
        )
        for _, row in recs.iterrows():
            logger.info(f"  {row['title']} ({row['year']}) — score={row['similarity_score']}")

    # Explainability demo
    inception_match = movies[movies["title"] == "Inception"]
    if not inception_match.empty:
        inception_id = int(inception_match.iloc[0]["movieId"])
        recs = recommend_similar_to_movie(
            inception_id, tfidf_matrix, movie_id_to_idx, idx_to_movie_id, movies, top_n=1
        )
        if not recs.empty:
            top_rec_id = int(recs.iloc[0]["movieId"])
            explanation = explain_recommendation(
                inception_id, top_rec_id, tfidf_matrix, feature_names, movie_id_to_idx
            )
            logger.info(
                f"Explanation (Inception → {recs.iloc[0]['title']}):\n"
                f"{json.dumps(explanation, indent=2, default=str)}"
            )

    # Evaluate
    logger.info("Evaluating content-based recommendations (500 sampled users)")
    metrics = evaluate_content_based(
        ratings_df=ratings,
        tfidf_matrix=tfidf_matrix,
        movie_id_to_idx=movie_id_to_idx,
        idx_to_movie_id=idx_to_movie_id,
        sample_users=500,
        logger=logger,
    )
    logger.info(f"Evaluation metrics:\n{json.dumps(metrics, indent=2, default=str)}")

    # Save metrics
    logger.info(f"Saving metrics to {METRICS_PATH}")
    save_metrics(metrics)

    logger.info("=== Pipeline complete ===")


if __name__ == "__main__":
    main()

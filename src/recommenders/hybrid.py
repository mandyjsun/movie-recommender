import datetime
import json
import logging
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.recommenders.content_based import (
    recommend_similar_to_movie as cb_recommend_similar_to_movie,
)

# ── Constants ──────────────────────────────────────────────────────────────────

RANDOM_STATE: int = 42
DEFAULT_ALPHA: float = 0.6
MIN_RATINGS_FOR_CF: int = 5
COLD_START_ALPHA: float = 0.2
RATING_THRESHOLD: float = 3.5
DEFAULT_TOP_N: int = 10
SAMPLE_USERS: int = 500
N_NEGATIVE_SAMPLES: int = 999

SVD_MODEL_PATH: str = "data/models/svd_model.pkl"
TFIDF_MATRIX_PATH: str = "data/models/tfidf_matrix.pkl"
MOVIE_INDEX_PATH: str = "data/models/cb_movie_index.pkl"
MOVIES_PATH: str = "data/processed/movies_metadata_cleaned.csv"
RATINGS_PATH: str = "data/processed/ratings_cleaned.csv"
METRICS_PATH: str = "output/hybrid_metrics.json"


# ── Private Functions ──────────────────────────────────────────────────────────


def _setup_logging() -> logging.Logger:
    """Configure logging to file and console using CLAUDE.md format."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"hybrid_{timestamp}.log"

    logger = logging.getLogger("hybrid")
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


def _normalize_scores(
    scores: np.ndarray,
) -> np.ndarray:
    """Min-max normalize scores to [0, 1]."""
    min_val = scores.min()
    max_val = scores.max()
    if max_val - min_val < 1e-10:
        return np.zeros_like(scores)
    return (scores - min_val) / (max_val - min_val)


def _get_cf_scores(
    algo: object,
    user_id: int,
    candidate_movie_ids: list[int],
) -> np.ndarray:
    """Get SVD predicted ratings for candidate movies.

    Returns an array of predicted ratings for each candidate movie.
    Handles unknown users gracefully (Surprise returns global mean).
    """
    scores = np.array([
        algo.predict(user_id, mid).est for mid in candidate_movie_ids
    ])
    return scores


def _get_cb_scores(
    user_id: int,
    ratings_df: pd.DataFrame,
    tfidf_matrix: csr_matrix,
    movie_id_to_idx: dict[int, int],
    candidate_indices: list[int],
    rating_threshold: float = RATING_THRESHOLD,
) -> np.ndarray:
    """Build user profile from liked movies and compute cosine similarity for candidates.

    Returns an array of content similarity scores for each candidate index.
    """
    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    liked = user_ratings[user_ratings["rating"] >= rating_threshold]

    if liked.empty:
        return np.zeros(len(candidate_indices))

    liked_items = []
    for _, row in liked.iterrows():
        mid = int(row["movieId"])
        if mid in movie_id_to_idx:
            liked_items.append((movie_id_to_idx[mid], row["rating"]))

    if not liked_items:
        return np.zeros(len(candidate_indices))

    liked_indices = [item[0] for item in liked_items]
    liked_weights = np.array([item[1] for item in liked_items])
    liked_weights = liked_weights / liked_weights.sum()

    liked_vectors = tfidf_matrix[liked_indices]
    user_profile = np.asarray(liked_weights @ liked_vectors).flatten()

    candidate_matrix = tfidf_matrix[candidate_indices]
    similarities = cosine_similarity(
        user_profile.reshape(1, -1),
        candidate_matrix,
    ).flatten()

    return similarities


def _determine_alpha(
    user_id: int,
    ratings_df: pd.DataFrame,
    default_alpha: float = DEFAULT_ALPHA,
    min_ratings: int = MIN_RATINGS_FOR_CF,
    cold_start_alpha: float = COLD_START_ALPHA,
) -> float:
    """Determine adaptive alpha based on user's rating count.

    Users with fewer than min_ratings get cold_start_alpha (CB-favored).
    Otherwise, default_alpha (CF-favored).
    """
    user_count = len(ratings_df[ratings_df["userId"] == user_id])
    if user_count < min_ratings:
        return cold_start_alpha
    return default_alpha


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


def _compute_ndcg(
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


def load_artifacts() -> dict:
    """Load all artifacts needed for hybrid recommendations.

    Returns:
        dict with keys: algo, tfidf_matrix, movie_id_to_idx, idx_to_movie_id,
                        feature_names, movies_df, ratings_df
    """
    algo = joblib.load(SVD_MODEL_PATH)

    tfidf_matrix = joblib.load(TFIDF_MATRIX_PATH)

    cb_index = joblib.load(MOVIE_INDEX_PATH)
    movie_id_to_idx = cb_index["movie_id_to_idx"]
    idx_to_movie_id = cb_index["idx_to_movie_id"]
    feature_names = cb_index["feature_names"]

    movies_df = pd.read_csv(MOVIES_PATH)
    ratings_df = pd.read_csv(RATINGS_PATH)

    genre_matrix = _build_genre_matrix(tfidf_matrix, feature_names)

    return {
        "algo": algo,
        "tfidf_matrix": tfidf_matrix,
        "genre_matrix": genre_matrix,
        "movie_id_to_idx": movie_id_to_idx,
        "idx_to_movie_id": idx_to_movie_id,
        "feature_names": feature_names,
        "movies_df": movies_df,
        "ratings_df": ratings_df,
    }


def recommend_for_user(
    user_id: int,
    artifacts: dict,
    alpha: float | None = None,
    top_n: int = DEFAULT_TOP_N,
) -> pd.DataFrame:
    """Generate hybrid recommendations blending CF and CB scores.

    Args:
        user_id: target user ID
        artifacts: dict from load_artifacts()
        alpha: blend weight (None = adaptive). Higher alpha favors CF.
        top_n: number of recommendations

    Returns:
        DataFrame with columns: movieId, title, year, genres, hybrid_score, cf_score, cb_score
    """
    algo = artifacts["algo"]
    tfidf_matrix = artifacts["tfidf_matrix"]
    movie_id_to_idx = artifacts["movie_id_to_idx"]
    movies_df = artifacts["movies_df"]
    ratings_df = artifacts["ratings_df"]

    if alpha is None:
        alpha = _determine_alpha(user_id, ratings_df)

    # Candidate movies: all movies in index minus already-rated ones
    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    rated_movie_ids = set(user_ratings["movieId"].tolist())

    all_movie_ids = list(movie_id_to_idx.keys())
    candidate_movie_ids = [mid for mid in all_movie_ids if mid not in rated_movie_ids]
    candidate_indices = [movie_id_to_idx[mid] for mid in candidate_movie_ids]

    if not candidate_movie_ids:
        return pd.DataFrame(
            columns=["movieId", "title", "year", "genres", "hybrid_score", "cf_score", "cb_score"]
        )

    # Get raw scores from both engines
    cf_raw = _get_cf_scores(algo, user_id, candidate_movie_ids)
    cb_raw = _get_cb_scores(
        user_id, ratings_df, tfidf_matrix, movie_id_to_idx, candidate_indices
    )

    # Normalize to [0, 1]
    cf_norm = _normalize_scores(cf_raw)
    cb_norm = _normalize_scores(cb_raw)

    # Blend
    hybrid_scores = alpha * cf_norm + (1 - alpha) * cb_norm

    # Sort and pick top-N
    top_idx = np.argsort(hybrid_scores)[::-1][:top_n]

    results = []
    movies_indexed = movies_df.set_index("movieId")
    for i in top_idx:
        mid = candidate_movie_ids[i]
        if mid in movies_indexed.index:
            movie_row = movies_indexed.loc[mid]
            results.append({
                "movieId": mid,
                "title": movie_row["title"],
                "year": movie_row.get("year", None),
                "genres": movie_row.get("genres", ""),
                "hybrid_score": round(float(hybrid_scores[i]), 4),
                "cf_score": round(float(cf_norm[i]), 4),
                "cb_score": round(float(cb_norm[i]), 4),
            })

    return pd.DataFrame(results)


def recommend_similar_to_movie(
    movie_id: int,
    artifacts: dict,
    top_n: int = DEFAULT_TOP_N,
) -> pd.DataFrame:
    """Recommend movies similar to a given movie (purely content-based).

    Delegates to content_based.recommend_similar_to_movie().
    """
    return cb_recommend_similar_to_movie(
        movie_id=movie_id,
        tfidf_matrix=artifacts["tfidf_matrix"],
        movie_id_to_idx=artifacts["movie_id_to_idx"],
        idx_to_movie_id=artifacts["idx_to_movie_id"],
        movies=artifacts["movies_df"],
        top_n=top_n,
    )


def explain_recommendation(
    user_id: int,
    movie_id: int,
    artifacts: dict,
) -> dict:
    """Explain why a movie is recommended for a user.

    Returns:
        dict with cf_predicted_rating, cb_similarity, hybrid_score, alpha_used,
        and top shared CB features.
    """
    algo = artifacts["algo"]
    tfidf_matrix = artifacts["tfidf_matrix"]
    movie_id_to_idx = artifacts["movie_id_to_idx"]
    ratings_df = artifacts["ratings_df"]
    feature_names = artifacts["feature_names"]

    alpha = _determine_alpha(user_id, ratings_df)

    # CF predicted rating
    cf_pred = algo.predict(user_id, movie_id).est

    # CB similarity
    cb_scores = _get_cb_scores(
        user_id, ratings_df, tfidf_matrix, movie_id_to_idx,
        [movie_id_to_idx[movie_id]] if movie_id in movie_id_to_idx else [],
    )
    cb_sim = float(cb_scores[0]) if len(cb_scores) > 0 else 0.0

    # Top shared features between user profile and movie
    shared_features = []
    if movie_id in movie_id_to_idx:
        user_ratings = ratings_df[ratings_df["userId"] == user_id]
        liked = user_ratings[user_ratings["rating"] >= RATING_THRESHOLD]
        liked_items = []
        for _, row in liked.iterrows():
            mid = int(row["movieId"])
            if mid in movie_id_to_idx:
                liked_items.append((movie_id_to_idx[mid], row["rating"]))

        if liked_items:
            liked_indices = [item[0] for item in liked_items]
            liked_weights = np.array([item[1] for item in liked_items])
            liked_weights = liked_weights / liked_weights.sum()
            liked_vectors = tfidf_matrix[liked_indices]
            user_profile = np.asarray(liked_weights @ liked_vectors).flatten()

            movie_vec = tfidf_matrix[movie_id_to_idx[movie_id]].toarray().flatten()
            product = user_profile * movie_vec
            top_feat_idx = np.argsort(product)[::-1][:10]
            shared_features = [
                {"feature": str(feature_names[i]), "score": round(float(product[i]), 4)}
                for i in top_feat_idx
                if product[i] > 0
            ]

    return {
        "user_id": user_id,
        "movie_id": movie_id,
        "cf_predicted_rating": round(float(cf_pred), 4),
        "cb_similarity": round(cb_sim, 4),
        "alpha_used": alpha,
        "hybrid_score": round(alpha * cf_pred / 5.0 + (1 - alpha) * cb_sim, 4),
        "shared_features": shared_features,
    }


def evaluate_hybrid(
    artifacts: dict,
    alpha: float = DEFAULT_ALPHA,
    sample_users: int = SAMPLE_USERS,
    top_n: int = DEFAULT_TOP_N,
    n_negative_samples: int = N_NEGATIVE_SAMPLES,
    logger: logging.Logger | None = None,
) -> dict:
    """Evaluate hybrid recommendations on held-out ratings.

    Uses per-user 80/20 split with sampled negatives (test items + N random
    unrated movies as candidates). Computes Precision@K, Recall@K, NDCG@K,
    Coverage, and Diversity.
    """
    random.seed(RANDOM_STATE)

    algo = artifacts["algo"]
    tfidf_matrix = artifacts["tfidf_matrix"]
    genre_matrix = artifacts["genre_matrix"]
    movie_id_to_idx = artifacts["movie_id_to_idx"]
    ratings_df = artifacts["ratings_df"]

    all_user_ids = ratings_df["userId"].unique().tolist()
    if len(all_user_ids) > sample_users:
        eval_users = random.sample(all_user_ids, sample_users)
    else:
        eval_users = all_user_ids

    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    all_recommended: set[int] = set()
    all_rec_pairs: list[tuple[int, int]] = []

    n_movies_total = len(movie_id_to_idx)
    skipped = 0

    for i, uid in enumerate(eval_users):
        user_ratings = ratings_df[ratings_df["userId"] == uid]

        if len(user_ratings) < 5:
            skipped += 1
            continue

        shuffled = user_ratings.sample(frac=1, random_state=RANDOM_STATE)
        split_point = max(1, int(len(shuffled) * 0.8))
        train_ratings = shuffled.iloc[:split_point]
        test_ratings = shuffled.iloc[split_point:]

        test_relevant = set(
            test_ratings[test_ratings["rating"] >= RATING_THRESHOLD]["movieId"].tolist()
        )
        if not test_relevant:
            skipped += 1
            continue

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

        if not candidate_movie_ids:
            skipped += 1
            continue

        # CF scores
        cf_raw = _get_cf_scores(algo, uid, candidate_movie_ids)

        # CB scores from train ratings only
        cb_raw = _get_cb_scores(
            uid, train_ratings, tfidf_matrix, movie_id_to_idx, candidate_indices
        )

        cf_norm = _normalize_scores(cf_raw)
        cb_norm = _normalize_scores(cb_raw)

        # Use adaptive alpha
        user_alpha = _determine_alpha(uid, train_ratings, alpha)
        hybrid_scores = user_alpha * cf_norm + (1 - user_alpha) * cb_norm

        top_idx = np.argsort(hybrid_scores)[::-1][:top_n]
        rec_movie_ids = [candidate_movie_ids[j] for j in top_idx]

        # Precision@K and Recall@K
        hits = set(rec_movie_ids) & test_relevant
        precision = len(hits) / top_n if top_n > 0 else 0.0
        recall = len(hits) / len(test_relevant) if test_relevant else 0.0
        ndcg = _compute_ndcg(rec_movie_ids, test_relevant)

        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)
        all_recommended.update(rec_movie_ids)

        for j in top_idx:
            idx = candidate_indices[j]
            all_rec_pairs.append((uid, idx))

        if logger and (i + 1) % 100 == 0:
            logger.info(f"Evaluated {i + 1}/{len(eval_users)} users")

    mean_precision = float(np.mean(precisions)) if precisions else 0.0
    mean_recall = float(np.mean(recalls)) if recalls else 0.0
    mean_ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
    coverage = len(all_recommended) / n_movies_total if n_movies_total > 0 else 0.0
    diversity = _compute_diversity(all_rec_pairs, genre_matrix, sample_size=1000)

    return {
        "precision_at_k": round(mean_precision, 4),
        "recall_at_k": round(mean_recall, 4),
        "ndcg_at_k": round(mean_ndcg, 4),
        "coverage": round(coverage, 4),
        "diversity": round(diversity, 4),
        "alpha": alpha,
        "k": top_n,
        "n_users_evaluated": len(precisions),
        "n_users_skipped": skipped,
    }


def run_alpha_sweep(
    artifacts: dict,
    alphas: list[float] | None = None,
    sample_users: int = SAMPLE_USERS,
    top_n: int = DEFAULT_TOP_N,
    n_negative_samples: int = N_NEGATIVE_SAMPLES,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Sweep alpha from 0.0 to 1.0 and return metrics at each alpha.

    Returns:
        DataFrame with columns: alpha, precision_at_k, recall_at_k, ndcg_at_k, coverage, diversity
    """
    if alphas is None:
        alphas = [round(a * 0.1, 1) for a in range(11)]

    results = []
    for a in alphas:
        if logger:
            logger.info(f"Evaluating alpha={a:.1f}")
        metrics = evaluate_hybrid(
            artifacts=artifacts,
            alpha=a,
            sample_users=sample_users,
            top_n=top_n,
            n_negative_samples=n_negative_samples,
            logger=None,
        )
        metrics["alpha"] = a
        results.append(metrics)

    return pd.DataFrame(results)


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
    """Orchestrate the full hybrid recommendation pipeline."""
    logger = _setup_logging()

    logger.info("=== Hybrid Recommendation Pipeline ===")

    # Load artifacts
    logger.info("Loading artifacts")
    artifacts = load_artifacts()
    logger.info(
        f"Loaded: SVD model, TF-IDF matrix {artifacts['tfidf_matrix'].shape}, "
        f"{len(artifacts['movies_df'])} movies, {len(artifacts['ratings_df'])} ratings"
    )

    # Alpha sweep
    logger.info("Running alpha sweep (0.0 to 1.0)")
    sweep_df = run_alpha_sweep(artifacts, sample_users=SAMPLE_USERS, logger=logger)
    logger.info(f"Alpha sweep results:\n{sweep_df.to_string(index=False)}")

    # Pick best alpha by Precision@K
    best_row = sweep_df.loc[sweep_df["precision_at_k"].idxmax()]
    best_alpha = float(best_row["alpha"])
    logger.info(
        f"Best alpha: {best_alpha} "
        f"(Precision@K={best_row['precision_at_k']:.4f})"
    )

    # Full evaluation at best alpha
    logger.info(f"Running full evaluation at alpha={best_alpha}")
    metrics = evaluate_hybrid(
        artifacts=artifacts,
        alpha=best_alpha,
        sample_users=SAMPLE_USERS,
        logger=logger,
    )
    logger.info(f"Evaluation metrics:\n{json.dumps(metrics, indent=2, default=str)}")

    # Demo recommendations
    demo_user_ids = artifacts["ratings_df"]["userId"].unique()[:3].tolist()
    for uid in demo_user_ids:
        recs = recommend_for_user(uid, artifacts, alpha=best_alpha, top_n=5)
        logger.info(f"\nHybrid recs for user {uid} (alpha={best_alpha}):")
        for _, row in recs.iterrows():
            logger.info(
                f"  {row['title']} — hybrid={row['hybrid_score']:.4f} "
                f"(cf={row['cf_score']:.4f}, cb={row['cb_score']:.4f})"
            )

    # Cold-start demo
    user_rating_counts = artifacts["ratings_df"].groupby("userId").size()
    cold_users = user_rating_counts[user_rating_counts < MIN_RATINGS_FOR_CF].index.tolist()
    if cold_users:
        cold_uid = cold_users[0]
        cold_alpha = _determine_alpha(cold_uid, artifacts["ratings_df"])
        logger.info(
            f"\nCold-start user {cold_uid} "
            f"({user_rating_counts[cold_uid]} ratings, alpha={cold_alpha}):"
        )
        cold_recs = recommend_for_user(cold_uid, artifacts, top_n=5)
        for _, row in cold_recs.iterrows():
            logger.info(
                f"  {row['title']} — hybrid={row['hybrid_score']:.4f} "
                f"(cf={row['cf_score']:.4f}, cb={row['cb_score']:.4f})"
            )

    # Explainability demo
    if not recs.empty:
        demo_mid = int(recs.iloc[0]["movieId"])
        explanation = explain_recommendation(demo_user_ids[0], demo_mid, artifacts)
        logger.info(
            f"\nExplanation for user {demo_user_ids[0]} → movie {demo_mid}:\n"
            f"{json.dumps(explanation, indent=2, default=str)}"
        )

    # Save metrics
    logger.info(f"Saving metrics to {METRICS_PATH}")
    save_metrics(metrics)

    # 3-way comparison
    cf_metrics_path = Path("output/cf_metrics.json")
    cb_metrics_path = Path("output/cb_metrics.json")
    if cf_metrics_path.exists() and cb_metrics_path.exists():
        with open(cf_metrics_path) as f:
            cf_metrics = json.load(f)
        with open(cb_metrics_path) as f:
            cb_metrics = json.load(f)
        logger.info(
            "\n=== 3-Way Comparison ===\n"
            f"CF:     RMSE={cf_metrics.get('rmse', 'N/A')}, MAE={cf_metrics.get('mae', 'N/A')}\n"
            f"CB:     P@10={cb_metrics.get('precision_at_k', 'N/A')}, "
            f"R@10={cb_metrics.get('recall_at_k', 'N/A')}\n"
            f"Hybrid: P@10={metrics['precision_at_k']}, "
            f"R@10={metrics['recall_at_k']}, "
            f"NDCG@10={metrics['ndcg_at_k']}"
        )

    logger.info("=== Pipeline complete ===")


if __name__ == "__main__":
    main()

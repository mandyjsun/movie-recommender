"""
Tests for the hybrid recommendation system.

Run with: uv run pytest src/tests/test_hybrid.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.recommenders.hybrid import (
    COLD_START_ALPHA,
    DEFAULT_ALPHA,
    MIN_RATINGS_FOR_CF,
    _build_genre_matrix,
    _determine_alpha,
    _get_cb_scores,
    _get_cf_scores,
    _normalize_scores,
    evaluate_hybrid,
    explain_recommendation,
    load_artifacts,
    recommend_for_user,
    recommend_similar_to_movie,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def artifacts():
    """Load artifacts once for all tests in this module."""
    return load_artifacts()


@pytest.fixture(scope="module")
def active_user_id(artifacts):
    """Find a user with many ratings for testing."""
    ratings_df = artifacts["ratings_df"]
    counts = ratings_df.groupby("userId").size()
    return counts[counts >= 50].index[0]


@pytest.fixture(scope="module")
def cold_start_user_id(artifacts):
    """Find a user with few ratings (cold start) for testing."""
    ratings_df = artifacts["ratings_df"]
    counts = ratings_df.groupby("userId").size()
    cold_users = counts[(counts >= 1) & (counts < MIN_RATINGS_FOR_CF)]
    if cold_users.empty:
        pytest.skip("No cold-start users found in dataset")
    return cold_users.index[0]


@pytest.fixture(scope="module")
def sample_movie_id(artifacts):
    """Get a popular movie ID for testing."""
    ratings_df = artifacts["ratings_df"]
    movie_id_to_idx = artifacts["movie_id_to_idx"]
    popular = ratings_df["movieId"].value_counts().head(100).index.tolist()
    for mid in popular:
        if mid in movie_id_to_idx:
            return mid
    pytest.skip("No suitable movie found")


# ── Unit Tests: Helper Functions ──────────────────────────────────────────────


class TestNormalizeScores:
    """Tests for _normalize_scores function."""

    def test_normalizes_to_0_1_range(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        normalized = _normalize_scores(scores)
        assert normalized.min() == pytest.approx(0.0)
        assert normalized.max() == pytest.approx(1.0)

    def test_preserves_relative_order(self):
        scores = np.array([10.0, 20.0, 30.0])
        normalized = _normalize_scores(scores)
        assert normalized[0] < normalized[1] < normalized[2]

    def test_handles_constant_scores(self):
        scores = np.array([5.0, 5.0, 5.0])
        normalized = _normalize_scores(scores)
        assert np.all(normalized == 0.0)

    def test_handles_negative_scores(self):
        scores = np.array([-10.0, 0.0, 10.0])
        normalized = _normalize_scores(scores)
        assert normalized.min() == pytest.approx(0.0)
        assert normalized.max() == pytest.approx(1.0)


class TestDetermineAlpha:
    """Tests for _determine_alpha function."""

    def test_cold_start_user_gets_low_alpha(self, artifacts, cold_start_user_id):
        ratings_df = artifacts["ratings_df"]
        alpha = _determine_alpha(cold_start_user_id, ratings_df)
        assert alpha == COLD_START_ALPHA

    def test_active_user_gets_default_alpha(self, artifacts, active_user_id):
        ratings_df = artifacts["ratings_df"]
        alpha = _determine_alpha(active_user_id, ratings_df)
        assert alpha == DEFAULT_ALPHA

    def test_respects_custom_default(self, artifacts, active_user_id):
        ratings_df = artifacts["ratings_df"]
        alpha = _determine_alpha(active_user_id, ratings_df, default_alpha=0.9)
        assert alpha == 0.9


class TestBuildGenreMatrix:
    """Tests for _build_genre_matrix function."""

    def test_extracts_genre_columns(self, artifacts):
        tfidf_matrix = artifacts["tfidf_matrix"]
        feature_names = artifacts["feature_names"]
        genre_matrix = _build_genre_matrix(tfidf_matrix, feature_names)

        assert genre_matrix.shape[0] == tfidf_matrix.shape[0]
        assert genre_matrix.shape[1] < tfidf_matrix.shape[1]
        assert genre_matrix.shape[1] > 0


# ── Unit Tests: Scoring Functions ─────────────────────────────────────────────


class TestGetCFScores:
    """Tests for _get_cf_scores function."""

    def test_returns_array_of_correct_length(self, artifacts, active_user_id):
        algo = artifacts["algo"]
        movie_ids = list(artifacts["movie_id_to_idx"].keys())[:100]
        scores = _get_cf_scores(algo, active_user_id, movie_ids)

        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(movie_ids)

    def test_scores_are_in_rating_range(self, artifacts, active_user_id):
        algo = artifacts["algo"]
        movie_ids = list(artifacts["movie_id_to_idx"].keys())[:100]
        scores = _get_cf_scores(algo, active_user_id, movie_ids)

        assert scores.min() >= 0.5
        assert scores.max() <= 5.5


class TestGetCBScores:
    """Tests for _get_cb_scores function."""

    def test_returns_array_of_correct_length(self, artifacts, active_user_id):
        ratings_df = artifacts["ratings_df"]
        tfidf_matrix = artifacts["tfidf_matrix"]
        movie_id_to_idx = artifacts["movie_id_to_idx"]

        movie_ids = list(movie_id_to_idx.keys())[:100]
        candidate_indices = [movie_id_to_idx[mid] for mid in movie_ids]

        scores = _get_cb_scores(
            active_user_id, ratings_df, tfidf_matrix,
            movie_id_to_idx, candidate_indices
        )

        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(candidate_indices)

    def test_scores_are_similarity_values(self, artifacts, active_user_id):
        ratings_df = artifacts["ratings_df"]
        tfidf_matrix = artifacts["tfidf_matrix"]
        movie_id_to_idx = artifacts["movie_id_to_idx"]

        movie_ids = list(movie_id_to_idx.keys())[:100]
        candidate_indices = [movie_id_to_idx[mid] for mid in movie_ids]

        scores = _get_cb_scores(
            active_user_id, ratings_df, tfidf_matrix,
            movie_id_to_idx, candidate_indices
        )

        assert scores.min() >= -0.01
        assert scores.max() <= 1.01


# ── Integration Tests: Recommendation Functions ───────────────────────────────


class TestRecommendForUser:
    """Tests for recommend_for_user function."""

    def test_returns_dataframe_with_expected_columns(self, artifacts, active_user_id):
        recs = recommend_for_user(active_user_id, artifacts)

        assert isinstance(recs, pd.DataFrame)
        expected_cols = ["movieId", "title", "hybrid_score", "cf_score", "cb_score"]
        for col in expected_cols:
            assert col in recs.columns

    def test_returns_correct_number_of_recommendations(self, artifacts, active_user_id):
        recs = recommend_for_user(active_user_id, artifacts, top_n=5)
        assert len(recs) == 5

        recs = recommend_for_user(active_user_id, artifacts, top_n=20)
        assert len(recs) == 20

    def test_recommendations_are_sorted_by_hybrid_score(self, artifacts, active_user_id):
        recs = recommend_for_user(active_user_id, artifacts)
        scores = recs["hybrid_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_does_not_recommend_already_rated_movies(self, artifacts, active_user_id):
        ratings_df = artifacts["ratings_df"]
        user_ratings = ratings_df[ratings_df["userId"] == active_user_id]
        rated_movies = set(user_ratings["movieId"].tolist())

        recs = recommend_for_user(active_user_id, artifacts)
        recommended_movies = set(recs["movieId"].tolist())

        assert rated_movies.isdisjoint(recommended_movies)

    def test_uses_adaptive_alpha_when_none_provided(self, artifacts, cold_start_user_id):
        recs = recommend_for_user(cold_start_user_id, artifacts, alpha=None)
        assert not recs.empty
        assert recs["cb_score"].mean() > 0

    def test_respects_explicit_alpha(self, artifacts, active_user_id):
        recs_cf_heavy = recommend_for_user(active_user_id, artifacts, alpha=0.9)
        recs_cb_heavy = recommend_for_user(active_user_id, artifacts, alpha=0.1)

        assert not recs_cf_heavy.equals(recs_cb_heavy)


class TestRecommendSimilarToMovie:
    """Tests for recommend_similar_to_movie function."""

    def test_returns_dataframe(self, artifacts, sample_movie_id):
        recs = recommend_similar_to_movie(sample_movie_id, artifacts)
        assert isinstance(recs, pd.DataFrame)
        assert len(recs) > 0

    def test_does_not_include_anchor_movie(self, artifacts, sample_movie_id):
        recs = recommend_similar_to_movie(sample_movie_id, artifacts)
        assert sample_movie_id not in recs["movieId"].tolist()


class TestExplainRecommendation:
    """Tests for explain_recommendation function."""

    def test_returns_dict_with_expected_keys(self, artifacts, active_user_id, sample_movie_id):
        explanation = explain_recommendation(active_user_id, sample_movie_id, artifacts)

        assert isinstance(explanation, dict)
        expected_keys = [
            "user_id", "movie_id", "cf_predicted_rating",
            "cb_similarity", "alpha_used", "hybrid_score", "shared_features"
        ]
        for key in expected_keys:
            assert key in explanation

    def test_cf_predicted_rating_in_valid_range(self, artifacts, active_user_id, sample_movie_id):
        explanation = explain_recommendation(active_user_id, sample_movie_id, artifacts)
        assert 0.5 <= explanation["cf_predicted_rating"] <= 5.5

    def test_cb_similarity_in_valid_range(self, artifacts, active_user_id, sample_movie_id):
        explanation = explain_recommendation(active_user_id, sample_movie_id, artifacts)
        assert 0.0 <= explanation["cb_similarity"] <= 1.0

    def test_shared_features_is_list(self, artifacts, active_user_id, sample_movie_id):
        explanation = explain_recommendation(active_user_id, sample_movie_id, artifacts)
        assert isinstance(explanation["shared_features"], list)


# ── Integration Tests: Evaluation ─────────────────────────────────────────────


class TestEvaluateHybrid:
    """Tests for evaluate_hybrid function."""

    def test_returns_dict_with_expected_metrics(self, artifacts):
        metrics = evaluate_hybrid(artifacts, sample_users=50, n_negative_samples=99)

        expected_keys = [
            "precision_at_k", "recall_at_k", "ndcg_at_k",
            "coverage", "diversity", "alpha", "k",
            "n_users_evaluated", "n_users_skipped"
        ]
        for key in expected_keys:
            assert key in metrics

    def test_metrics_are_in_valid_ranges(self, artifacts):
        metrics = evaluate_hybrid(artifacts, sample_users=50, n_negative_samples=99)

        assert 0.0 <= metrics["precision_at_k"] <= 1.0
        assert 0.0 <= metrics["recall_at_k"] <= 1.0
        assert 0.0 <= metrics["ndcg_at_k"] <= 1.0
        assert 0.0 <= metrics["coverage"] <= 1.0
        assert 0.0 <= metrics["diversity"] <= 1.0

    def test_respects_sample_users_parameter(self, artifacts):
        metrics = evaluate_hybrid(artifacts, sample_users=20, n_negative_samples=99)
        total = metrics["n_users_evaluated"] + metrics["n_users_skipped"]
        assert total <= 20


# ── Load Test ─────────────────────────────────────────────────────────────────


class TestLoadArtifacts:
    """Tests for load_artifacts function."""

    def test_loads_all_expected_keys(self, artifacts):
        expected_keys = [
            "algo", "tfidf_matrix", "genre_matrix", "movie_id_to_idx",
            "idx_to_movie_id", "feature_names", "movies_df", "ratings_df"
        ]
        for key in expected_keys:
            assert key in artifacts

    def test_tfidf_matrix_shape_matches_movies(self, artifacts):
        tfidf_matrix = artifacts["tfidf_matrix"]
        movie_id_to_idx = artifacts["movie_id_to_idx"]
        assert tfidf_matrix.shape[0] == len(movie_id_to_idx)

    def test_genre_matrix_has_fewer_columns(self, artifacts):
        tfidf_matrix = artifacts["tfidf_matrix"]
        genre_matrix = artifacts["genre_matrix"]
        assert genre_matrix.shape[1] < tfidf_matrix.shape[1]
        assert genre_matrix.shape[0] == tfidf_matrix.shape[0]

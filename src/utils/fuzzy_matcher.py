"""Fuzzy title matching for movie lookup using rapidfuzz."""

import logging

import pandas as pd
from rapidfuzz import (
    fuzz,
    process,
)

# ── Constants ──────────────────────────────────────────────────────────────────

DEFAULT_THRESHOLD: int = 70
MAX_CANDIDATES: int = 5

logger: logging.Logger = logging.getLogger("utils.fuzzy_matcher")


# ── Private Functions ──────────────────────────────────────────────────────────


def _build_title_map(
    movies_df: pd.DataFrame,
) -> dict[str, int]:
    """Build a lowercase title → movieId mapping."""
    title_map: dict[str, int] = {}
    for _, row in movies_df.iterrows():
        title = str(row["title"]).strip()
        title_map[title.lower()] = int(row["movieId"])
    return title_map


# ── Public Functions ───────────────────────────────────────────────────────────


def exact_match_title(
    query: str,
    movies_df: pd.DataFrame,
) -> tuple[bool, int | None, str | None]:
    """Case-insensitive exact match for a movie title.

    Args:
        query: The user's title query.
        movies_df: DataFrame with 'title' and 'movieId' columns.

    Returns:
        (found, movie_id_or_none, matched_title_or_none)
    """
    query_lower = query.strip().lower()
    for _, row in movies_df.iterrows():
        if str(row["title"]).strip().lower() == query_lower:
            return True, int(row["movieId"]), str(row["title"])
    return False, None, None


def fuzzy_match_title(
    query: str,
    movies_df: pd.DataFrame,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[tuple[str, int, float]]:
    """Fuzzy match a query against movie titles.

    Args:
        query: The user's title query.
        movies_df: DataFrame with 'title' and 'movieId' columns.
        threshold: Minimum similarity score (0-100).

    Returns:
        List of (title, movie_id, score) tuples sorted by score descending.
    """
    titles = movies_df["title"].astype(str).tolist()
    movie_ids = movies_df["movieId"].tolist()

    title_to_id = {
        str(t): int(mid) for t, mid in zip(titles, movie_ids)
    }

    results = process.extract(
        query,
        titles,
        scorer=fuzz.WRatio,
        limit=MAX_CANDIDATES,
        score_cutoff=threshold,
    )

    # Boost titles that contain the query as a substring
    query_lower = query.strip().lower()
    candidates = []
    for title, score, _idx in results:
        mid = title_to_id.get(str(title))
        if mid is not None:
            boosted = score
            if query_lower in str(title).lower():
                boosted = min(score + 10, 100.0)
            candidates.append((str(title), mid, float(boosted)))

    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates


def match_title_with_fallback(
    query: str,
    movies_df: pd.DataFrame,
    threshold: int = DEFAULT_THRESHOLD,
) -> tuple[bool, int | None, str | None, list[tuple[str, int, float]], str]:
    """Match a title with exact match first, then fuzzy fallback.

    Args:
        query: The user's title query.
        movies_df: DataFrame with 'title' and 'movieId' columns.
        threshold: Minimum fuzzy match score.

    Returns:
        (found, movie_id, matched_title, candidates, match_type)
        match_type is one of: 'exact', 'fuzzy', 'none'
    """
    # Fast path: exact match
    found, movie_id, matched_title = exact_match_title(query, movies_df)
    if found:
        logger.info("Exact match: '%s' → movieId=%d", matched_title, movie_id)
        return True, movie_id, matched_title, [], "exact"

    # Fuzzy fallback
    candidates = fuzzy_match_title(query, movies_df, threshold)
    if candidates:
        best_title, best_id, best_score = candidates[0]
        logger.info(
            "Fuzzy match: '%s' → '%s' (score=%.1f, movieId=%d)",
            query,
            best_title,
            best_score,
            best_id,
        )
        return True, best_id, best_title, candidates, "fuzzy"

    logger.warning("No match found for: '%s'", query)
    return False, None, None, [], "none"

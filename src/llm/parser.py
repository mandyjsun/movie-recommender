"""Rule-based natural language parser for movie recommendation queries.

Parses free-text queries into structured QuerySpec objects using regex patterns.
This replaces an LLM call with deterministic extraction — the LLM-ready
architecture is preserved in prompt_generator.py for easy swap-in.
"""

import logging
import re

from src.llm.schema import (
    VALID_GENRES,
    QueryIntent,
    QuerySpec,
)

# ── Constants ──────────────────────────────────────────────────────────────────

DEFAULT_TOP_N: int = 10

logger: logging.Logger = logging.getLogger("llm.parser")

# Pre-compile genre patterns for performance
_GENRE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(rf"\b{re.escape(g)}\b", re.IGNORECASE), g)
    for g in VALID_GENRES
]

# Also match common shorthand
_GENRE_ALIASES: dict[str, str] = {
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
    "sci fi": "Science Fiction",
}

_ALIAS_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE), genre)
    for alias, genre in _GENRE_ALIASES.items()
]


# ── Private Functions ──────────────────────────────────────────────────────────


def _extract_user_id(
    query: str,
) -> int | None:
    """Extract user ID from patterns like 'user 42', 'user #42', 'uid: 42'."""
    patterns = [
        r"user\s*#?\s*(\d+)",
        r"uid[:\s]+(\d+)",
        r"user_id[:\s=]+(\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _extract_top_n(
    query: str,
) -> int | None:
    """Extract top-N from patterns like 'top 15', '15 recommendations', 'show 10'."""
    patterns = [
        r"top\s+(\d+)",
        r"(\d+)\s+recommend",
        r"show\s+(\d+)",
        r"give\s+(?:me\s+)?(\d+)",
        r"(\d+)\s+movies",
        r"(\d+)\s+results",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            n = int(match.group(1))
            if 1 <= n <= 50:
                return n
    return None


def _extract_alpha(
    query: str,
) -> float | None:
    """Extract alpha blend weight from patterns like 'alpha=0.7', 'blend: 0.5'."""
    patterns = [
        r"alpha\s*[=:]\s*([\d.]+)",
        r"blend\s*[=:]\s*([\d.]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            val = float(match.group(1))
            if 0.0 <= val <= 1.0:
                return val
    return None


def _extract_year_range(
    query: str,
) -> tuple[int | None, int | None]:
    """Extract year range from patterns like 'from 2010 to 2020', '2010-2020', 'after 2015'."""
    # Range: "from 2010 to 2020" or "between 2010 and 2020"
    match = re.search(
        r"(?:from|between)\s+(\d{4})\s+(?:to|and|-)\s+(\d{4})",
        query,
        re.IGNORECASE,
    )
    if match:
        return int(match.group(1)), int(match.group(2))

    # Range: "2010-2020" or "2010 to 2020"
    match = re.search(r"(\d{4})\s*[-–]\s*(\d{4})", query)
    if match:
        return int(match.group(1)), int(match.group(2))

    # After: "after 2015" or "since 2015"
    match = re.search(r"(?:after|since)\s+(\d{4})", query, re.IGNORECASE)
    if match:
        return int(match.group(1)), None

    # Before: "before 2000"
    match = re.search(r"before\s+(\d{4})", query, re.IGNORECASE)
    if match:
        return None, int(match.group(1))

    return None, None


def _extract_genres(
    query: str,
) -> list[str] | None:
    """Extract genre names by matching against VALID_GENRES (case-insensitive)."""
    found: list[str] = []

    # Check aliases first
    for pattern, genre in _ALIAS_PATTERNS:
        if pattern.search(query) and genre not in found:
            found.append(genre)

    # Check canonical genre names
    for pattern, genre in _GENRE_PATTERNS:
        if pattern.search(query) and genre not in found:
            found.append(genre)

    return found if found else None


def _extract_movie_title(
    query: str,
) -> str | None:
    """Extract movie title from patterns like 'like <title>', 'similar to <title>'."""
    # More specific patterns first to avoid false matches on bare "like"
    patterns = [
        r"movies?\s+like\s+[\"'](.+?)[\"']",
        r"movies?\s+like\s+(.+?)(?:\s*,|\s+show|\s+top|\s+\d+|$)",
        r"similar\s+to\s+[\"'](.+?)[\"']",
        r"similar\s+to\s+(.+?)(?:\s*,|\s+show|\s+top|\s+\d+|$)",
        r"resembling\s+[\"'](.+?)[\"']",
        r"resembling\s+(.+?)(?:\s*,|\s+show|\s+top|\s+\d+|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            title = match.group(1).strip()
            # Don't return if it's just a genre or very short
            if len(title) > 1 and title.lower() not in {g.lower() for g in VALID_GENRES}:
                return title
    return None


def _determine_intent(
    query: str,
    user_id: int | None,
    anchor_title: str | None,
) -> QueryIntent:
    """Determine the query intent from keywords and extracted fields."""
    query_lower = query.lower()

    # Keyword-based detection
    similarity_keywords = ["similar", "like", "resembl", "movies like"]
    user_keywords = ["recommend", "for user", "suggest", "user"]

    has_similarity = any(kw in query_lower for kw in similarity_keywords)
    has_user = any(kw in query_lower for kw in user_keywords)

    # If explicit anchor title found, lean toward similar_movies
    if anchor_title and not user_id:
        return QueryIntent.SIMILAR_MOVIES

    # If user_id found without anchor, lean toward recommend_for_user
    if user_id and not anchor_title:
        return QueryIntent.RECOMMEND_FOR_USER

    # Both present — use keywords
    if has_similarity and not has_user:
        return QueryIntent.SIMILAR_MOVIES
    if has_user and not has_similarity:
        return QueryIntent.RECOMMEND_FOR_USER

    # Default: if user_id present, recommend_for_user; else similar_movies
    if user_id:
        return QueryIntent.RECOMMEND_FOR_USER
    if anchor_title:
        return QueryIntent.SIMILAR_MOVIES

    # Final fallback
    return QueryIntent.RECOMMEND_FOR_USER


# ── Public Functions ───────────────────────────────────────────────────────────


def parse_natural_language_query(
    query: str,
) -> tuple[bool, QuerySpec | None, str]:
    """Parse a free-text query into a structured QuerySpec.

    Args:
        query: The user's natural language query string.

    Returns:
        (success, query_spec_or_none, error_message)
    """
    query = query.strip()
    if not query:
        return False, None, "Empty query"

    logger.info("Parsing NL query: %s", query)

    user_id = _extract_user_id(query)
    top_n = _extract_top_n(query)
    alpha = _extract_alpha(query)
    year_min, year_max = _extract_year_range(query)
    genres = _extract_genres(query)
    anchor_title = _extract_movie_title(query)
    intent = _determine_intent(query, user_id, anchor_title)

    try:
        spec = QuerySpec(
            intent=intent,
            user_id=user_id,
            anchor_title=anchor_title,
            genres=genres,
            year_min=year_min,
            year_max=year_max,
            top_n=top_n or DEFAULT_TOP_N,
            alpha=alpha,
        )
    except Exception as e:
        logger.warning("Failed to build QuerySpec: %s", e)
        return False, None, f"Could not parse query: {e}"

    is_valid, error = spec.validate_completeness()
    if not is_valid:
        return False, spec, error

    logger.info("Parsed query: %s", spec.model_dump())
    return True, spec, ""


def parse_structured_query(
    intent: str,
    user_id: int | None = None,
    anchor_title: str | None = None,
    genres: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    top_n: int = DEFAULT_TOP_N,
    alpha: float | None = None,
) -> tuple[bool, QuerySpec | None, str]:
    """Build a QuerySpec from structured inputs (used by Tabs 1 and 2).

    Args:
        intent: One of 'recommend_for_user' or 'similar_movies'.
        user_id: Target user ID.
        anchor_title: Movie title for similarity queries.
        genres: Genre filter list.
        year_min: Minimum year filter.
        year_max: Maximum year filter.
        top_n: Number of results.
        alpha: Blend weight.

    Returns:
        (success, query_spec_or_none, error_message)
    """
    try:
        spec = QuerySpec(
            intent=QueryIntent(intent),
            user_id=user_id,
            anchor_title=anchor_title,
            genres=genres,
            year_min=year_min,
            year_max=year_max,
            top_n=top_n,
            alpha=alpha,
        )
    except Exception as e:
        return False, None, f"Invalid input: {e}"

    is_valid, error = spec.validate_completeness()
    if not is_valid:
        return False, spec, error

    return True, spec, ""

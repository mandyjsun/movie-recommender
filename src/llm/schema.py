"""Pydantic models for structured query representation."""

from enum import Enum

from pydantic import (
    BaseModel,
    Field,
    field_validator,
)

# ── Constants ──────────────────────────────────────────────────────────────────

DEFAULT_TOP_N: int = 10
MAX_TOP_N: int = 50

VALID_GENRES: list[str] = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
]


# ── Enum ───────────────────────────────────────────────────────────────────────


class QueryIntent(str, Enum):
    """Supported query intents."""

    RECOMMEND_FOR_USER = "recommend_for_user"
    SIMILAR_MOVIES = "similar_movies"


# ── Model ──────────────────────────────────────────────────────────────────────


class QuerySpec(BaseModel):
    """Structured representation of a user query for the recommender."""

    intent: QueryIntent
    user_id: int | None = None
    anchor_title: str | None = None
    genres: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    popularity_min: float | None = None
    top_n: int = Field(default=DEFAULT_TOP_N, ge=1, le=MAX_TOP_N)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("genres", mode="before")
    @classmethod
    def _normalize_genres(
        cls,
        v: list[str] | None,
    ) -> list[str] | None:
        if v is None:
            return None
        genre_lower_map = {g.lower(): g for g in VALID_GENRES}
        normalized = []
        for g in v:
            key = g.strip().lower()
            if key in genre_lower_map:
                normalized.append(genre_lower_map[key])
        return normalized if normalized else None

    def validate_completeness(self) -> tuple[bool, str]:
        """Check that required fields are present for the given intent.

        Returns:
            (is_valid, error_message) tuple.
        """
        if self.intent == QueryIntent.RECOMMEND_FOR_USER and self.user_id is None:
            return False, "user_id is required for recommend_for_user intent"
        if self.intent == QueryIntent.SIMILAR_MOVIES and self.anchor_title is None:
            return False, "anchor_title is required for similar_movies intent"
        return True, ""

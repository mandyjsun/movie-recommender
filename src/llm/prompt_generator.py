"""LLM prompt templates for natural language query parsing.

This module is a portfolio architecture piece showing an LLM-ready abstraction.
At runtime the rule-based parser in parser.py is used instead, but swapping in
an LLM backend only requires calling build_prompt_for_query() and piping the
response through validate_llm_response().
"""

import json
import logging

from src.llm.schema import (
    VALID_GENRES,
    QuerySpec,
)

# ── Constants ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT: str = """You are a movie recommendation assistant. Parse the user's
natural language query into a structured JSON object with these fields:

- intent: "recommend_for_user" or "similar_movies"
- user_id: integer or null
- anchor_title: string or null (movie title for similarity queries)
- genres: list of strings or null (from: {genres})
- year_min: integer or null
- year_max: integer or null
- popularity_min: float or null
- top_n: integer 1-50 (default 10)
- alpha: float 0.0-1.0 or null (blend weight, higher = more collaborative filtering)

Respond ONLY with valid JSON. No markdown, no explanation.""".format(
    genres=", ".join(VALID_GENRES)
)

logger: logging.Logger = logging.getLogger("llm.prompt_generator")


# ── Private Functions ──────────────────────────────────────────────────────────


def _format_example(
    query: str,
    response: dict,
) -> dict[str, str]:
    """Format a single few-shot example as a dict."""
    return {
        "query": query,
        "expected_response": json.dumps(response, indent=2),
    }


# ── Public Functions ───────────────────────────────────────────────────────────


def build_prompt_for_query(
    query: str,
) -> dict[str, str]:
    """Build system + user prompt for an LLM to parse a natural language query.

    Args:
        query: The user's free-text query.

    Returns:
        dict with 'system' and 'user' keys.
    """
    examples = build_few_shot_examples()
    examples_text = "\n\n".join(
        f"Query: {ex['query']}\nResponse: {ex['expected_response']}"
        for ex in examples
    )

    user_prompt = (
        f"Here are some examples:\n\n{examples_text}\n\n"
        f"Now parse this query:\nQuery: {query}\nResponse:"
    )

    return {
        "system": SYSTEM_PROMPT,
        "user": user_prompt,
    }


def build_few_shot_examples() -> list[dict[str, str]]:
    """Build few-shot examples for the LLM prompt.

    Returns:
        List of dicts with 'query' and 'expected_response' keys.
    """
    return [
        _format_example(
            "recommend movies for user 42",
            {
                "intent": "recommend_for_user",
                "user_id": 42,
                "anchor_title": None,
                "genres": None,
                "year_min": None,
                "year_max": None,
                "popularity_min": None,
                "top_n": 10,
                "alpha": None,
            },
        ),
        _format_example(
            "movies like Inception",
            {
                "intent": "similar_movies",
                "user_id": None,
                "anchor_title": "Inception",
                "genres": None,
                "year_min": None,
                "year_max": None,
                "popularity_min": None,
                "top_n": 10,
                "alpha": None,
            },
        ),
        _format_example(
            "top 5 sci-fi movies from 2010 to 2020 for user 100",
            {
                "intent": "recommend_for_user",
                "user_id": 100,
                "anchor_title": None,
                "genres": ["Science Fiction"],
                "year_min": 2010,
                "year_max": 2020,
                "popularity_min": None,
                "top_n": 5,
                "alpha": None,
            },
        ),
        _format_example(
            "similar to The Dark Knight, show 15",
            {
                "intent": "similar_movies",
                "user_id": None,
                "anchor_title": "The Dark Knight",
                "genres": None,
                "year_min": None,
                "year_max": None,
                "popularity_min": None,
                "top_n": 15,
                "alpha": None,
            },
        ),
    ]


def validate_llm_response(
    response_json: dict,
) -> tuple[bool, QuerySpec | None, str]:
    """Validate and parse an LLM JSON response into a QuerySpec.

    Args:
        response_json: The parsed JSON dict from the LLM.

    Returns:
        (success, query_spec_or_none, error_message)
    """
    try:
        spec = QuerySpec(**response_json)
    except Exception as e:
        logger.warning("LLM response validation failed: %s", e)
        return False, None, f"Invalid response format: {e}"

    is_valid, error = spec.validate_completeness()
    if not is_valid:
        logger.warning("LLM response incomplete: %s", error)
        return False, None, error

    return True, spec, ""

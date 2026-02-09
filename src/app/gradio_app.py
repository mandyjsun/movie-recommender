"""Gradio web UI for the hybrid movie recommender.

Three tabs:
  1. Recommend for User — collaborative + content hybrid
  2. Movies Like... — content-based similarity with fuzzy title matching
  3. Chat — natural language query parsing and routing
"""

import ast
import datetime
import json
import logging
import traceback
from pathlib import Path

import gradio as gr
import pandas as pd

from src.llm.parser import parse_natural_language_query
from src.llm.schema import QueryIntent
from src.recommenders.hybrid import (
    explain_recommendation,
    load_artifacts,
    recommend_for_user,
    recommend_similar_to_movie,
)
from src.utils.fuzzy_matcher import match_title_with_fallback

# ── Constants ──────────────────────────────────────────────────────────────────

APP_TITLE: str = "Movie Recommender"
SERVER_PORT: int = 7860

ARTIFACTS: dict = {}

# ── Logging ────────────────────────────────────────────────────────────────────

log_dir: Path = Path("logs")
log_dir.mkdir(exist_ok=True)
timestamp: str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_file: Path = log_dir / f"gradio_app_{timestamp}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(),
    ],
)

logger: logging.Logger = logging.getLogger("app.gradio")


# ── Private Functions ──────────────────────────────────────────────────────────


def _load_global_artifacts() -> None:
    """Load recommender artifacts into the module-level ARTIFACTS dict."""
    global ARTIFACTS
    logger.info("Loading recommender artifacts...")
    ARTIFACTS = load_artifacts()
    n_movies = len(ARTIFACTS["movies_df"])
    n_ratings = len(ARTIFACTS["ratings_df"])
    logger.info("Loaded %d movies, %d ratings", n_movies, n_ratings)


def _format_recs_table(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Format a recommendations DataFrame for display."""
    if df.empty:
        return pd.DataFrame(columns=["#", "Title", "Year", "Genres", "Score"])

    display = pd.DataFrame()
    display["#"] = range(1, len(df) + 1)
    display["Title"] = df["title"].values
    display["Year"] = df["year"].values if "year" in df.columns else ""
    display["Genres"] = df["genres"].apply(_format_genres).values

    if "hybrid_score" in df.columns:
        display["Score"] = df["hybrid_score"].values
    elif "similarity_score" in df.columns:
        display["Score"] = df["similarity_score"].values
    else:
        display["Score"] = ""

    return display


def _format_genres(
    genres_val: str | list | None,
) -> str:
    """Convert genres value to a readable string."""
    if genres_val is None:
        return ""
    if isinstance(genres_val, list):
        return ", ".join(genres_val)
    try:
        parsed = ast.literal_eval(str(genres_val))
        if isinstance(parsed, list):
            return ", ".join(str(g) for g in parsed)
    except (ValueError, SyntaxError):
        pass
    return str(genres_val)


def _filter_results(
    df: pd.DataFrame,
    genres: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
) -> pd.DataFrame:
    """Apply post-filters for genre and year range."""
    if df.empty:
        return df

    result = df.copy()

    if genres:
        genres_lower = {g.lower() for g in genres}

        def _has_genre(row_genres: str | list | None) -> bool:
            if row_genres is None:
                return False
            try:
                parsed = ast.literal_eval(str(row_genres))
                if isinstance(parsed, list):
                    return any(str(g).lower() in genres_lower for g in parsed)
            except (ValueError, SyntaxError):
                pass
            return any(g in str(row_genres).lower() for g in genres_lower)

        result = result[result["genres"].apply(_has_genre)]

    if year_min is not None and "year" in result.columns:
        result = result[pd.to_numeric(result["year"], errors="coerce") >= year_min]

    if year_max is not None and "year" in result.columns:
        result = result[pd.to_numeric(result["year"], errors="coerce") <= year_max]

    return result


def _handle_user_recommend(
    user_id: int,
    top_n: int,
    alpha: float,
    use_adaptive: bool,
) -> pd.DataFrame:
    """Handle Tab 1: Recommend for User."""
    if not ARTIFACTS:
        return pd.DataFrame({"Error": ["Artifacts not loaded. Please restart the app."]})

    try:
        user_id = int(user_id)
    except (ValueError, TypeError):
        return pd.DataFrame({"Error": ["Please enter a valid user ID (integer)."]})

    ratings_df = ARTIFACTS["ratings_df"]
    if user_id not in ratings_df["userId"].values:
        return pd.DataFrame({"Error": [f"User {user_id} not found in dataset."]})

    actual_alpha = None if use_adaptive else alpha
    logger.info(
        "Tab 1: user_id=%d, top_n=%d, alpha=%s",
        user_id,
        top_n,
        "adaptive" if use_adaptive else alpha,
    )

    try:
        recs = recommend_for_user(user_id, ARTIFACTS, alpha=actual_alpha, top_n=int(top_n))
    except Exception:
        logger.error("Error in recommend_for_user:\n%s", traceback.format_exc())
        return pd.DataFrame({"Error": ["An error occurred generating recommendations."]})

    if recs.empty:
        return pd.DataFrame({"Info": ["No recommendations found for this user."]})

    return _format_recs_table(recs)


def _handle_explain(
    user_id: int,
    row_number: int,
    top_n: int,
    alpha: float,
    use_adaptive: bool,
) -> str:
    """Handle the Explain button in Tab 1."""
    if not ARTIFACTS:
        return "Artifacts not loaded."

    try:
        user_id = int(user_id)
        row_number = int(row_number)
    except (ValueError, TypeError):
        return "Please enter valid user ID and row number."

    actual_alpha = None if use_adaptive else alpha

    try:
        recs = recommend_for_user(user_id, ARTIFACTS, alpha=actual_alpha, top_n=int(top_n))
    except Exception:
        logger.error("Error generating recs for explain:\n%s", traceback.format_exc())
        return "Error generating recommendations."

    if recs.empty or row_number < 1 or row_number > len(recs):
        return f"Invalid row number. Please enter 1–{len(recs)}."

    movie_row = recs.iloc[row_number - 1]
    movie_id = int(movie_row["movieId"])

    try:
        explanation = explain_recommendation(user_id, movie_id, ARTIFACTS)
    except Exception:
        logger.error("Error in explain_recommendation:\n%s", traceback.format_exc())
        return "Error generating explanation."

    title = movie_row["title"]
    md = f"### Explanation: {title}\n\n"
    md += f"- **CF Predicted Rating:** {explanation['cf_predicted_rating']}\n"
    md += f"- **CB Similarity:** {explanation['cb_similarity']}\n"
    md += f"- **Hybrid Score:** {explanation['hybrid_score']}\n"
    md += f"- **Alpha Used:** {explanation['alpha_used']}\n\n"

    if explanation.get("shared_features"):
        md += "**Top Shared Features:**\n\n"
        for feat in explanation["shared_features"][:10]:
            md += f"- `{feat['feature']}`: {feat['score']}\n"

    return md


def _handle_similar_movies(
    movie_title: str,
    top_n: int,
) -> tuple[str, pd.DataFrame]:
    """Handle Tab 2: Movies Like..."""
    if not ARTIFACTS:
        return "Artifacts not loaded.", pd.DataFrame()

    movie_title = movie_title.strip()
    if not movie_title:
        return "Please enter a movie title.", pd.DataFrame()

    movies_df = ARTIFACTS["movies_df"]
    logger.info("Tab 2: title='%s', top_n=%d", movie_title, top_n)

    found, movie_id, matched_title, candidates, match_type = match_title_with_fallback(
        movie_title, movies_df
    )

    if not found:
        return f"No match found for '{movie_title}'. Try a different title.", pd.DataFrame()

    # Build match info message
    if match_type == "exact":
        info = f"**Exact match:** {matched_title}"
    else:
        info = f"**Fuzzy match:** {matched_title}\n\n"
        if len(candidates) > 1:
            info += "Other candidates:\n"
            for title, _mid, score in candidates[1:]:
                info += f"- {title} (score: {score:.0f})\n"

    try:
        recs = recommend_similar_to_movie(movie_id, ARTIFACTS, top_n=int(top_n))
    except Exception:
        logger.error("Error in recommend_similar_to_movie:\n%s", traceback.format_exc())
        return "An error occurred finding similar movies.", pd.DataFrame()

    if recs.empty:
        return info + "\n\nNo similar movies found.", pd.DataFrame()

    return info, _format_recs_table(recs)


def _handle_chat(
    query: str,
) -> tuple[str, pd.DataFrame]:
    """Handle Tab 3: Chat with NL parsing."""
    if not ARTIFACTS:
        return "Artifacts not loaded.", pd.DataFrame()

    query = query.strip()
    if not query:
        return "Please enter a query.", pd.DataFrame()

    logger.info("Tab 3: query='%s'", query)

    success, spec, error = parse_natural_language_query(query)

    if not success:
        if spec is not None:
            # Partially parsed but incomplete
            parsed_info = json.dumps(spec.model_dump(), indent=2, default=str)
            return (
                f"Could not fully parse your query: {error}\n\n"
                f"**Parsed so far:**\n```json\n{parsed_info}\n```\n\n"
                "Try something like:\n"
                "- 'recommend for user 42'\n"
                "- 'movies like Inception'\n"
                "- 'top 5 sci-fi movies for user 100'",
                pd.DataFrame(),
            )
        return (
            f"Could not parse your query: {error}\n\n"
            "Try something like:\n"
            "- 'recommend for user 42'\n"
            "- 'movies like Inception'\n"
            "- 'top 5 sci-fi movies for user 100'",
            pd.DataFrame(),
        )

    # Show parsed interpretation
    parsed_info = json.dumps(spec.model_dump(), indent=2, default=str)
    info = f"**Parsed Query:**\n```json\n{parsed_info}\n```\n\n"

    movies_df = ARTIFACTS["movies_df"]

    if spec.intent == QueryIntent.RECOMMEND_FOR_USER:
        ratings_df = ARTIFACTS["ratings_df"]
        if spec.user_id not in ratings_df["userId"].values:
            return info + f"User {spec.user_id} not found in dataset.", pd.DataFrame()

        try:
            recs = recommend_for_user(
                spec.user_id,
                ARTIFACTS,
                alpha=spec.alpha,
                top_n=spec.top_n,
            )
        except Exception:
            logger.error("Error in chat recommend_for_user:\n%s", traceback.format_exc())
            return info + "An error occurred generating recommendations.", pd.DataFrame()

    elif spec.intent == QueryIntent.SIMILAR_MOVIES:
        found, movie_id, matched_title, candidates, match_type = match_title_with_fallback(
            spec.anchor_title, movies_df
        )

        if not found:
            return (
                info + f"No match found for '{spec.anchor_title}'. Try a different title.",
                pd.DataFrame(),
            )

        if match_type == "fuzzy":
            info += f"**Matched:** {matched_title}\n\n"

        try:
            recs = recommend_similar_to_movie(movie_id, ARTIFACTS, top_n=spec.top_n)
        except Exception:
            logger.error("Error in chat similar_movies:\n%s", traceback.format_exc())
            return info + "An error occurred finding similar movies.", pd.DataFrame()
    else:
        return info + "Unknown intent.", pd.DataFrame()

    # Apply post-filters
    recs = _filter_results(recs, genres=spec.genres, year_min=spec.year_min, year_max=spec.year_max)

    if recs.empty:
        return info + "No recommendations found matching your criteria.", pd.DataFrame()

    return info, _format_recs_table(recs)


# ── Public Functions ───────────────────────────────────────────────────────────


def build_app() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    with gr.Blocks(title=APP_TITLE) as app:
        gr.Markdown(f"# {APP_TITLE}")
        gr.Markdown(
            "A hybrid recommendation system combining collaborative"
            " and content-based filtering."
        )

        # ── Tab 1: Recommend for User ──────────────────────────────────────
        with gr.Tab("Recommend for User"):
            with gr.Row():
                with gr.Column(scale=1):
                    user_id_input = gr.Number(
                        label="User ID",
                        value=1,
                        precision=0,
                    )
                    top_n_slider = gr.Slider(
                        label="Number of Recommendations",
                        minimum=5,
                        maximum=50,
                        value=10,
                        step=1,
                    )
                    alpha_slider = gr.Slider(
                        label="Alpha (CF weight)",
                        minimum=0.0,
                        maximum=1.0,
                        value=0.6,
                        step=0.05,
                    )
                    use_adaptive_cb = gr.Checkbox(
                        label="Use Adaptive Alpha",
                        value=True,
                    )
                    rec_button = gr.Button("Get Recommendations", variant="primary")

                with gr.Column(scale=2):
                    rec_table = gr.Dataframe(
                        label="Recommendations",
                        interactive=False,
                    )

            with gr.Accordion("Explain a Recommendation", open=False):
                with gr.Row():
                    explain_row_input = gr.Number(
                        label="Row # to Explain",
                        value=1,
                        precision=0,
                    )
                    explain_button = gr.Button("Explain")
                explain_output = gr.Markdown(label="Explanation")

            rec_button.click(
                fn=_handle_user_recommend,
                inputs=[user_id_input, top_n_slider, alpha_slider, use_adaptive_cb],
                outputs=[rec_table],
            )

            explain_button.click(
                fn=_handle_explain,
                inputs=[
                    user_id_input, explain_row_input, top_n_slider,
                    alpha_slider, use_adaptive_cb,
                ],
                outputs=[explain_output],
            )

        # ── Tab 2: Movies Like... ──────────────────────────────────────────
        with gr.Tab("Movies Like..."):
            with gr.Row():
                with gr.Column(scale=1):
                    movie_title_input = gr.Textbox(
                        label="Movie Title",
                        placeholder="e.g. The Dark Knight",
                    )
                    similar_top_n = gr.Slider(
                        label="Number of Results",
                        minimum=5,
                        maximum=50,
                        value=10,
                        step=1,
                    )
                    similar_button = gr.Button("Find Similar Movies", variant="primary")

                with gr.Column(scale=2):
                    match_info = gr.Markdown(label="Match Info")
                    similar_table = gr.Dataframe(
                        label="Similar Movies",
                        interactive=False,
                    )

            similar_button.click(
                fn=_handle_similar_movies,
                inputs=[movie_title_input, similar_top_n],
                outputs=[match_info, similar_table],
            )

        # ── Tab 3: Chat ────────────────────────────────────────────────────
        with gr.Tab("Chat"):
            gr.Markdown(
                "Ask in natural language! Examples:\n"
                "- *recommend for user 42*\n"
                "- *movies like Inception*\n"
                "- *top 5 sci-fi movies from 2010 to 2020 for user 100*\n"
                "- *similar to The Dark Knight, show 15*"
            )
            with gr.Row():
                with gr.Column(scale=1):
                    chat_input = gr.Textbox(
                        label="Your Query",
                        placeholder="e.g. recommend sci-fi movies for user 42",
                        lines=2,
                    )
                    chat_button = gr.Button("Submit Query", variant="primary")

                with gr.Column(scale=2):
                    chat_info = gr.Markdown(label="Parsed Query & Info")
                    chat_table = gr.Dataframe(
                        label="Results",
                        interactive=False,
                    )

            chat_button.click(
                fn=_handle_chat,
                inputs=[chat_input],
                outputs=[chat_info, chat_table],
            )

    return app


def main() -> None:
    """Load artifacts and launch the Gradio app."""
    _load_global_artifacts()
    app = build_app()
    logger.info("Launching Gradio app on port %d", SERVER_PORT)
    app.launch(server_port=SERVER_PORT)


if __name__ == "__main__":
    main()
